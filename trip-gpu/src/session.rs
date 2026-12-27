//! Search sessions (Phase 4a): multi-pattern GPU search loop with
//! CSV/TXT session save + resume, exactly per spec §7.
//!
//! This module is the engine the Phase 4b Tauri GUI will call; here
//! it is driven through the `search` CLI subcommand and the
//! `test-multi` / `test-session` self-test modes.
//!
//! Layout decision: the session engine lives in the `trip-gpu`
//! crate (next to the OpenCL host code it drives) rather than a new
//! crate, because it needs the `Gpu` host type and the Phase 2/3
//! harness shares the same binary. Pure pattern work stays in
//! `trip_core::pattern`.
//!
//! Session directory contents (spec §7):
//! - `target.txt`   pattern list as given, one per line
//! - `session.csv`  one appended row per checkpoint (see
//!   [`SESSION_HEADER`]); a trailing partial row (power loss
//!   mid-append) is detected and repaired on load
//! - `status.txt`   human snapshot incl. the full config; rewritten
//!   atomically (temp file + rename) at every checkpoint. Resume
//!   reads `start_counter` / `end_counter` back from it.
//! - `hits.csv`     one appended row per (counter, pattern) hit
//! - `hits.txt`     `#key ◆trip` lines, mty `log.txt` style
//!
//! Ordering inside a chunk: kernel -> verify + append hits ->
//! checkpoint. A hit is therefore never checkpointed as consumed
//! before it is on disk. (A hard kill in the narrow window between
//! the hits append and the checkpoint append could re-report that
//! chunk's hits after resume; a Ctrl-C stop always checkpoints
//! first, so the supported stop path is exact.)

use crate::{FlatPatterns, GpuResult};
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use trip_core::keymap::{counter_to_key, CHARSET};
use trip_core::keyspace::{KeySpace, SJIS_ORDER_NAME};
use trip_core::pattern::{
    compile_all, parse_target_text, pattern_list_hash, CompiledPattern, SchemeKind,
    MAX_PATTERNS,
};
use trip_core::sjis_text::sjis_to_string_lossy;
use trip_core::{generate, Trip};

pub const SESSION_HEADER: &str = "datetime,board,scheme,pattern_hash,charset,key_length,next_counter,total_trials,elapsed_secs,instant_speed,avg_speed";
pub const HITS_HEADER: &str = "datetime,board,scheme,key,trip,pattern";
pub const BOARD_5CH: &str = "5ch";
pub const CHARSET_NAME: &str = "alnum62";

type BoxErr = Box<dyn std::error::Error>;

/// Which search backend a session runs under (Phase 11).
/// Recorded in status.txt; see the [`ChunkBackend`] docs for
/// the resume semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Gpu,
    Cpu,
}

impl EngineKind {
    /// The status.txt / CLI spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            EngineKind::Gpu => "gpu",
            EngineKind::Cpu => "cpu",
        }
    }

    pub fn parse(s: &str) -> Option<EngineKind> {
        match s.trim() {
            "gpu" => Some(EngineKind::Gpu),
            "cpu" => Some(EngineKind::Cpu),
            _ => None,
        }
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, BoxErr> {
    let s: String = msg.into();
    Err(s.into())
}

/// A chunk-search backend for the session loop (Phase 6 split).
///
/// The session engine is deliberately engine-agnostic: it owns
/// the config, the checkpoints, hit recording + CPU verification,
/// and resume validation, and asks a backend only to search one
/// chunk of counters. Two implementations exist:
///
/// - [`crate::Gpu`] — the OpenCL kernels (Phase 2/3/4a), and
/// - [`crate::cpu_engine::CpuEngine`] — the native CPU engine
///   (Phase 6: bitslice DES + multithreaded SHA-1).
///
/// The engine choice started out as a runtime property only
/// (Phase 6), but since Phase 11 it is recorded in status.txt
/// (`engine: gpu|cpu`) and [`Session::resume`] refuses a
/// mismatched engine when a record exists — the GUI exposes the
/// engine as a user-visible search setting, so silently mixing
/// engines inside one session directory would be a footgun.
/// Sessions written before Phase 11 carry no engine record and
/// may still be resumed under either engine (the Phase 5
/// cross-machine resume relied on that separation for devices).
/// The CPU thread count is recorded for information only and
/// may differ on resume.
///
/// Return contract (same as the Phase 4a kernel methods):
/// `(hits, total_reported, wall_time)` where `hits` are
/// `(counter, pattern index)` pairs; `total_reported` must equal
/// `hits.len()` — the session treats a larger total as a lost-hit
/// hard error.
pub trait ChunkBackend {
    /// Search `n` counters starting at `start` in the given key
    /// space (Phase 13: `space` replaced the old `key_len` —
    /// `KeySpace::Alnum62` carries the key length, `KeySpace::Sjis`
    /// carries the shape decomposition; counters are global in
    /// both modes).
    fn search_b_multi(
        &self,
        start: u64,
        n: usize,
        space: &KeySpace,
        flat: &FlatPatterns,
        compiled: &[CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, Duration), BoxErr>;
    fn search_a_multi(
        &self,
        start: u64,
        n: usize,
        space: &KeySpace,
        flat: &FlatPatterns,
        compiled: &[CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, Duration), BoxErr>;
}

/// UTC ISO-8601 timestamp for CSV rows (no external time crate).
pub fn now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_iso8601(secs)
}

fn format_iso8601(secs: u64) -> String {
    let days = (secs / 86400) as i64;
    let sod = secs % 86400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        sod / 3600,
        (sod / 60) % 60,
        sod % 60
    )
}

/// Howard Hinnant's civil-from-days algorithm.
fn civil_from_days(z_in: i64) -> (i64, u32, u32) {
    let z = z_in + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

// ---------------------------------------------------------------------
// Checkpoints (session.csv)
// ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    pub datetime: String,
    pub board: String,
    pub scheme: String,
    pub pattern_hash: String,
    pub charset: String,
    pub key_length: usize,
    pub next_counter: u64,
    pub total_trials: u64,
    pub elapsed_secs: f64,
    pub instant_speed: u64,
    pub avg_speed: u64,
}

impl Checkpoint {
    pub fn to_csv(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{:.3},{},{}",
            self.datetime,
            self.board,
            self.scheme,
            self.pattern_hash,
            self.charset,
            self.key_length,
            self.next_counter,
            self.total_trials,
            self.elapsed_secs,
            self.instant_speed,
            self.avg_speed
        )
    }

    /// Parse one session.csv row; `None` if the row is malformed
    /// (e.g. torn by a power loss mid-append).
    pub fn from_csv(line: &str) -> Option<Checkpoint> {
        let f: Vec<&str> = line.trim_end().split(',').collect();
        if f.len() != 11 {
            return None;
        }
        Some(Checkpoint {
            datetime: f[0].to_string(),
            board: f[1].to_string(),
            scheme: f[2].to_string(),
            pattern_hash: f[3].to_string(),
            charset: f[4].to_string(),
            key_length: f[5].parse().ok()?,
            next_counter: f[6].parse().ok()?,
            total_trials: f[7].parse().ok()?,
            elapsed_secs: f[8].parse().ok()?,
            instant_speed: f[9].parse().ok()?,
            avg_speed: f[10].parse().ok()?,
        })
    }
}

/// Load the last valid checkpoint from a session.csv file.
/// Returns `(checkpoint, repaired)` where `repaired` is true when a
/// malformed trailing row was found (and the file has been rewritten
/// without it, via temp file + rename). A malformed row anywhere but
/// at the end is a hard error.
pub fn load_last_checkpoint(path: &Path) -> Result<(Option<Checkpoint>, bool), BoxErr> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header = lines.next().unwrap_or("");
    if header != SESSION_HEADER {
        return err(format!("{}: unexpected session.csv header", path.display()));
    }
    let rows: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).collect();
    let mut last: Option<Checkpoint> = None;
    let mut valid_rows: Vec<&str> = Vec::new();
    let mut repaired = false;
    for (i, row) in rows.iter().enumerate() {
        match Checkpoint::from_csv(row) {
            Some(cp) => {
                valid_rows.push(row);
                last = Some(cp);
            }
            None => {
                if i == rows.len() - 1 {
                    repaired = true; // torn tail: drop it
                } else {
                    return err(format!(
                        "{}: malformed session.csv row {} in the middle of the file",
                        path.display(),
                        i + 2
                    ));
                }
            }
        }
    }
    if repaired {
        let mut out = String::from(SESSION_HEADER);
        out.push('\n');
        for r in &valid_rows {
            out.push_str(r);
            out.push('\n');
        }
        atomic_write(path, out.as_bytes())?;
    }
    Ok((last, repaired))
}

/// Write `bytes` to `path` atomically (temp file in the same
/// directory + rename over the target).
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), BoxErr> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn append_line(path: &Path, line: &str) -> Result<(), BoxErr> {
    append_bytes(path, line.as_bytes())
}

/// Append one line of raw bytes plus a newline. Hit lines are
/// written through this (Phase 13): SJIS keys are raw Shift_JIS
/// bytes, not necessarily valid UTF-8, so hits.csv / hits.txt
/// are byte files.
fn append_bytes(path: &Path, bytes: &[u8]) -> Result<(), BoxErr> {
    let mut f = OpenOptions::new().append(true).open(path)?;
    f.write_all(bytes)?;
    f.write_all(b"\n")?;
    f.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub digits: u32, // 10 -> scheme A, 12 -> scheme B
    pub patterns: Vec<String>,
    pub charset_name: String,
    pub key_len: usize,
    pub start: u64,
    /// Exclusive end counter; u64::MAX means "no explicit end".
    pub end: u64,
    /// Counters per GPU enqueue; 0 = per-scheme default.
    pub chunk_size: u64,
    /// Test hook: stop cleanly (with checkpoint) after this many
    /// chunks in this run segment.
    pub stop_after_chunks: Option<u64>,
    /// Backend the session runs under (Phase 11). Recorded in
    /// status.txt and enforced on resume when a record exists.
    pub engine: EngineKind,
    /// CPU worker count when `engine` is Cpu. Informational
    /// (recorded in status.txt); may differ on resume.
    pub cpu_threads: Option<usize>,
}

impl SearchConfig {
    pub fn scheme(&self) -> SchemeKind {
        if self.digits == 10 {
            SchemeKind::A
        } else {
            SchemeKind::B
        }
    }
    fn default_chunk(&self) -> u64 {
        match self.scheme() {
            SchemeKind::B => 1 << 28,
            SchemeKind::A => 1 << 26,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunEnd {
    Completed,
    Interrupted,
}

/// Progress snapshot handed to the GUI progress callback
/// (Phase 4b). Speeds are in trials/sec; `instant_speed` is the
/// trailing 5-second moving average and `eta_secs` is derived from
/// the average speed only (spec §8.1). `eta_secs` / `progress_ratio`
/// are `None` when the search has no explicit end counter.
#[derive(Debug, Clone)]
pub struct Progress {
    pub state: String,
    pub next_counter: u64,
    pub total_trials: u64,
    pub total_hits: u64,
    pub instant_speed: f64,
    pub avg_speed: f64,
    pub peak_speed: f64,
    pub elapsed_secs: f64,
    pub eta_secs: Option<f64>,
    pub progress_ratio: Option<f64>,
}

/// One verified hit, handed to the GUI hit callback as it is
/// recorded. `key` is the raw key WITHOUT the leading `#`.
#[derive(Debug, Clone)]
pub struct HitRecord {
    pub counter: u64,
    pub key: String,
    pub trip: String,
    pub pattern: String,
}

/// Static view of an existing session directory, for the GUI's
/// resume flow (Phase 4b). Read from status.txt + session.csv +
/// target.txt; nothing is modified.
#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub board: String,
    pub scheme: String,
    pub digits: u32,
    pub patterns: Vec<String>,
    pub previews: Vec<String>,
    pub pattern_hash: String,
    pub charset: String,
    pub key_length: usize,
    pub start_counter: u64,
    pub end_counter: Option<u64>,
    pub next_counter: u64,
    pub total_trials: u64,
    pub total_hits: u64,
    pub elapsed_secs: f64,
    pub state: String,
    pub resumable: bool,
    /// Engine recorded in status.txt (Phase 11); `None` for
    /// legacy sessions written before the record existed.
    pub engine: Option<String>,
    /// CPU thread count recorded in status.txt, when present.
    pub cpu_threads: Option<usize>,
    /// Total key-space size as a decimal string (Phase 13; the
    /// SJIS totals exceed u64, so this is a string, u128-based).
    pub space_total: String,
    /// SJIS enumeration order recorded in status.txt
    /// (Phase 13b); `None` for alnum62 sessions and for Phase 13
    /// SJIS sessions written before the stamp existed.
    pub key_order: Option<String>,
}

pub struct Session {
    dir: PathBuf,
    scheme: SchemeKind,
    patterns: Vec<String>,
    compiled: Vec<CompiledPattern>,
    flat: FlatPatterns,
    pattern_hash: String,
    charset_name: String,
    key_len: usize,
    /// The key space derived from (charset, digits, key_len)
    /// (Phase 13). For `alnum62` this is `KeySpace::Alnum62`;
    /// for `sjis` it carries the shape decomposition, and
    /// `key_len` equals the enumerated byte length.
    space: KeySpace,
    start: u64,
    end: u64,
    chunk_size: u64,
    stop_after_chunks: Option<u64>,
    engine: EngineKind,
    cpu_threads: Option<usize>,
    next_counter: u64,
    total_trials: u64,
    total_hits: u64,
    elapsed_base: f64,
    seg_start: Instant,
    samples: VecDeque<(Instant, u64)>,
    last_chunk_rate: f64,
    chunks_this_run: u64,
    pub verbose: bool,
    peak_speed: f64,
    on_progress: Option<Box<dyn FnMut(&Progress) + Send>>,
    on_hit: Option<Box<dyn FnMut(&HitRecord) + Send>>,
}

impl Session {
    fn build(
        dir: &Path,
        cfg: &SearchConfig,
        compiled: Vec<CompiledPattern>,
    ) -> Result<Session, BoxErr> {
        let scheme = cfg.scheme();
        let flat = FlatPatterns::from_compiled(&compiled);
        let space = match KeySpace::from_config(&cfg.charset_name, cfg.digits, cfg.key_len) {
            Some(s) => s,
            None => {
                return err(format!(
                    "charset '{}' is not supported (expected 'alnum62', 'sjis' or 'symbols')",
                    cfg.charset_name
                ))
            }
        };
        Ok(Session {
            dir: dir.to_path_buf(),
            scheme,
            patterns: cfg.patterns.clone(),
            compiled,
            flat,
            pattern_hash: pattern_list_hash(&cfg.patterns),
            charset_name: cfg.charset_name.clone(),
            key_len: cfg.key_len,
            space,
            start: cfg.start,
            end: cfg.end,
            chunk_size: if cfg.chunk_size == 0 {
                cfg.default_chunk()
            } else {
                cfg.chunk_size
            },
            stop_after_chunks: cfg.stop_after_chunks,
            engine: cfg.engine,
            cpu_threads: cfg.cpu_threads,
            next_counter: cfg.start,
            total_trials: 0,
            total_hits: 0,
            elapsed_base: 0.0,
            seg_start: Instant::now(),
            samples: VecDeque::new(),
            last_chunk_rate: 0.0,
            chunks_this_run: 0,
            verbose: true,
            peak_speed: 0.0,
            on_progress: None,
            on_hit: None,
        })
    }

    /// Create a fresh session directory and write the initial files
    /// (target.txt, empty hits files, session.csv header + the
    /// initial checkpoint, status.txt).
    pub fn create(dir: &Path, cfg: &SearchConfig) -> Result<Session, BoxErr> {
        validate_config(cfg)?;
        if dir.join("session.csv").exists() {
            return err(format!(
                "{} already contains a session; use --resume to continue it",
                dir.display()
            ));
        }
        fs::create_dir_all(dir)?;
        let compiled = compile_all(&cfg.patterns, cfg.scheme())
            .map_err(|e| format!("pattern error: {}", e))?;
        // target.txt: the pattern list exactly as given, one per line.
        let mut target = String::new();
        for p in &cfg.patterns {
            target.push_str(p);
            target.push('\n');
        }
        atomic_write(&dir.join("target.txt"), target.as_bytes())?;
        fs::write(dir.join("hits.csv"), format!("{}\n", HITS_HEADER))?;
        fs::write(dir.join("hits.txt"), "")?;
        fs::write(dir.join("session.csv"), format!("{}\n", SESSION_HEADER))?;
        let mut session = Session::build(dir, cfg, compiled)?;
        session.checkpoint("created")?;
        Ok(session)
    }

    /// Resume an existing session directory. The saved configuration
    /// (session.csv last checkpoint + target.txt + status.txt) is
    /// authoritative; any override that disagrees with it is a hard
    /// error, never a silent mix (spec §7).
    pub fn resume(
        dir: &Path,
        digits: Option<u32>,
        patterns_override: Option<Vec<String>>,
        key_len_override: Option<usize>,
        charset_override: Option<String>,
        chunk_size: u64,
        stop_after_chunks: Option<u64>,
        engine_req: Option<EngineKind>,
        cpu_threads: Option<usize>,
    ) -> Result<Session, BoxErr> {
        let target_text = fs::read_to_string(dir.join("target.txt"))?;
        let patterns = parse_target_text(&target_text);
        if patterns.is_empty() {
            return err(format!("{}: target.txt has no patterns", dir.display()));
        }
        let (cp, repaired) = load_last_checkpoint(&dir.join("session.csv"))?;
        let cp = match cp {
            Some(cp) => cp,
            None => {
                return err(format!(
                    "{}: session.csv has no checkpoint to resume from",
                    dir.display()
                ))
            }
        };
        if repaired {
            eprintln!("note: repaired a torn trailing row in session.csv");
        }
        if cp.board != BOARD_5CH {
            return err(format!("session board '{}' is not supported", cp.board));
        }
        let scheme = match cp.scheme.as_str() {
            "A" => SchemeKind::A,
            "B" => SchemeKind::B,
            other => return err(format!("session scheme '{}' is unknown", other)),
        };
        if let Some(d) = digits {
            let want = if d == 10 { SchemeKind::A } else { SchemeKind::B };
            if want != scheme {
                return err(format!(
                    "resume mismatch: --digits {} conflicts with the session scheme {}",
                    d, cp.scheme
                ));
            }
        }
        let hash = pattern_list_hash(&patterns);
        if hash != cp.pattern_hash {
            return err(
                "resume mismatch: target.txt pattern list does not match the \
                 pattern hash recorded in session.csv (patterns were changed)",
            );
        }
        if let Some(p) = &patterns_override {
            if pattern_list_hash(p) != cp.pattern_hash {
                return err(
                    "resume mismatch: the patterns given on the command line differ \
                     from the session's target.txt",
                );
            }
        }
        if let Some(k) = key_len_override {
            if k != cp.key_length {
                return err(format!(
                    "resume mismatch: --key-len {} conflicts with the session key length {}",
                    k, cp.key_length
                ));
            }
        }
        let charset = charset_override.unwrap_or_else(|| cp.charset.clone());
        if charset != cp.charset {
            return err(format!(
                "resume mismatch: charset '{}' conflicts with the session charset '{}'",
                charset, cp.charset
            ));
        }
        // start / end come from status.txt (the full-config snapshot).
        let status = fs::read_to_string(dir.join("status.txt"))?;
        // Keyspace order (Phase 13b): SJIS sessions record the
        // enumeration order in status.txt. Phase 13 sessions
        // predate the stamp — they walked the shape-major order,
        // under which the same counter names a different key —
        // so they are refused like any other identity mismatch
        // instead of silently mis-resuming. (The alnum62 order
        // never changed, so 62-mode sessions need no stamp.)
        if cp.charset == "sjis" {
            let recorded_order = status_str(&status, "key_order");
            if recorded_order.as_deref() != Some(SJIS_ORDER_NAME) {
                return err(format!(
                    "resume mismatch: this SJIS session uses keyspace order '{}' but this \
                     build enumerates '{}' (Phase 13b changed the SJIS enumeration order; \
                     sessions written before the change cannot be resumed — start a new session)",
                    recorded_order
                        .as_deref()
                        .unwrap_or("shape-major (Phase 13, unstamped)"),
                    SJIS_ORDER_NAME
                ));
            }
        }
        // Engine (Phase 11): recorded in status.txt by Phase 11+
        // sessions. A recorded engine is binding — resuming under
        // the other engine is refused like any other config
        // mismatch. Legacy sessions have no record and accept
        // either engine; they adopt the resuming engine from this
        // run on. The CPU thread count is informational only and
        // may change between runs.
        let recorded_engine =
            status_str(&status, "engine").and_then(|s| EngineKind::parse(&s));
        if let (Some(rec), Some(want)) = (recorded_engine, engine_req) {
            if rec != want {
                return err(format!(
                    "resume mismatch: engine '{}' conflicts with the session engine '{}' \
                     (resume with the engine recorded in status.txt)",
                    want.as_str(),
                    rec.as_str()
                ));
            }
        }
        let engine = engine_req.or(recorded_engine).unwrap_or(EngineKind::Gpu);
        let recorded_threads = status_u64(&status, "cpu_threads").map(|v| v as usize);
        let start = status_u64(&status, "start_counter")
            .ok_or("status.txt is missing start_counter")?;
        let end = status_u64(&status, "end_counter").unwrap_or(u64::MAX);
        // Hits so far: hits.csv rows minus the header. Counted
        // at the byte level (Phase 13): SJIS hit keys are raw
        // Shift_JIS bytes and may not be valid UTF-8; every
        // appended row ends with a newline byte.
        let hits_bytes = fs::read(dir.join("hits.csv")).unwrap_or_default();
        let total_hits = (hits_bytes.iter().filter(|&&b| b == b'\n').count() as u64)
            .saturating_sub(1);

        let cfg = SearchConfig {
            digits: if scheme == SchemeKind::A { 10 } else { 12 },
            patterns,
            charset_name: cp.charset.clone(),
            key_len: cp.key_length,
            start,
            end,
            chunk_size,
            stop_after_chunks,
            engine,
            cpu_threads: if engine == EngineKind::Cpu {
                cpu_threads.or(recorded_threads)
            } else {
                None
            },
        };
        validate_config(&cfg)?;
        let compiled = compile_all(&cfg.patterns, scheme)
            .map_err(|e| format!("pattern error: {}", e))?;
        let mut session = Session::build(dir, &cfg, compiled)?;
        session.next_counter = cp.next_counter;
        session.total_trials = cp.total_trials;
        session.elapsed_base = cp.elapsed_secs;
        session.total_hits = total_hits;
        Ok(session)
    }

    pub fn engine(&self) -> EngineKind {
        self.engine
    }
    pub fn next_counter(&self) -> u64 {
        self.next_counter
    }
    pub fn total_trials(&self) -> u64 {
        self.total_trials
    }
    pub fn total_hits(&self) -> u64 {
        self.total_hits
    }

    /// Register a progress callback (Phase 4b GUI). Called after
    /// every checkpoint with a fresh [`Progress`] snapshot.
    pub fn set_progress_callback(&mut self, cb: Box<dyn FnMut(&Progress) + Send>) {
        self.on_progress = Some(cb);
    }

    /// Register a hit callback (Phase 4b GUI). Called for every
    /// hit right after it has been CPU-verified and written to
    /// hits.csv / hits.txt.
    pub fn set_hit_callback(&mut self, cb: Box<dyn FnMut(&HitRecord) + Send>) {
        self.on_hit = Some(cb);
    }

    /// Current progress as a [`Progress`] value (spec §8.1:
    /// ETA and progress are average-speed / range based).
    pub fn progress_snapshot(&self, state: &str) -> Progress {
        let avg = self.avg_speed();
        let (eta, ratio) = if self.end != u64::MAX && self.end > self.start {
            let eta = if avg > 0.0 {
                Some((self.end.saturating_sub(self.next_counter)) as f64 / avg)
            } else {
                None
            };
            let ratio = (self.next_counter - self.start) as f64 / (self.end - self.start) as f64;
            (eta, Some(ratio.clamp(0.0, 1.0)))
        } else {
            (None, None)
        };
        Progress {
            state: state.to_string(),
            next_counter: self.next_counter,
            total_trials: self.total_trials,
            total_hits: self.total_hits,
            instant_speed: self.instant_speed(),
            avg_speed: avg,
            peak_speed: self.peak_speed,
            elapsed_secs: self.elapsed(),
            eta_secs: eta,
            progress_ratio: ratio,
        }
    }

    fn emit_progress(&mut self, state: &str) {
        if self.on_progress.is_some() {
            let p = self.progress_snapshot(state);
            let cb = self.on_progress.as_mut().unwrap();
            cb(&p);
        }
    }
    pub fn end(&self) -> u64 {
        self.end
    }
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn elapsed(&self) -> f64 {
        self.elapsed_base + self.seg_start.elapsed().as_secs_f64()
    }

    fn avg_speed(&self) -> f64 {
        let e = self.elapsed();
        if e > 0.0 {
            self.total_trials as f64 / e
        } else {
            0.0
        }
    }

    /// Instantaneous speed: trials/sec over the trailing 5-second
    /// window of chunk samples (spec §8.1), falling back to the last
    /// chunk's rate before the window fills.
    fn instant_speed(&self) -> f64 {
        if let (Some(&(t0, tr0)), Some(&(t1, tr1))) =
            (self.samples.front(), self.samples.back())
        {
            let dt = t1.duration_since(t0).as_secs_f64();
            if self.samples.len() >= 2 && dt > 0.0 {
                return (tr1 - tr0) as f64 / dt;
            }
        }
        self.last_chunk_rate
    }

    fn checkpoint(&mut self, state: &str) -> Result<(), BoxErr> {
        let cp = Checkpoint {
            datetime: now_iso8601(),
            board: BOARD_5CH.to_string(),
            scheme: self.scheme.csv_name().to_string(),
            pattern_hash: self.pattern_hash.clone(),
            charset: self.charset_name.clone(),
            key_length: self.key_len,
            next_counter: self.next_counter,
            total_trials: self.total_trials,
            elapsed_secs: self.elapsed(),
            instant_speed: self.instant_speed() as u64,
            avg_speed: self.avg_speed() as u64,
        };
        append_line(&self.dir.join("session.csv"), &cp.to_csv())?;
        self.write_status(state, &cp)?;
        Ok(())
    }

    fn write_status(&self, state: &str, cp: &Checkpoint) -> Result<(), BoxErr> {
        let progress = if self.end != u64::MAX && self.end > self.start {
            (self.next_counter - self.start) as f64 / (self.end - self.start) as f64 * 100.0
        } else {
            f64::NAN
        };
        let eta = if self.end != u64::MAX && self.avg_speed() > 0.0 {
            (self.end.saturating_sub(self.next_counter)) as f64 / self.avg_speed()
        } else {
            f64::NAN
        };
        let previews: Vec<String> = self.compiled.iter().map(|c| c.preview()).collect();
        let engine_lines = match (self.engine, self.cpu_threads) {
            (EngineKind::Cpu, Some(t)) => format!("engine: cpu\ncpu_threads: {}\n", t),
            (e, _) => format!("engine: {}\n", e.as_str()),
        };
        // Key-space record (Phase 13): the mode is part of the
        // session identity — session.csv's charset column already
        // binds resume to it, and these lines make the shape
        // space auditable from status.txt alone.
        let space_lines = match &self.space {
            KeySpace::Alnum62 { .. } => "key_mode: alnum62\n".to_string(),
            KeySpace::Sjis(sp) => format!(
                "key_mode: sjis\nkey_bytes: {}\nshapes: {}\nspace_total: {}\nkey_order: {}\n",
                sp.byte_len,
                sp.shapes.len(),
                sp.total,
                SJIS_ORDER_NAME
            ),
            KeySpace::Symbols(sp) => format!(
                "key_mode: symbols\nkey_bytes: {}\nspace_total: {}\n",
                sp.byte_len, sp.total
            ),
        };
        let text = format!(
            "GPU trip search session\n\
             state: {state}\n\
             board: {board}\n\
             scheme: {scheme} ({digits} digits)\n\
             patterns: {patterns}\n\
             previews: {previews}\n\
             pattern_hash: {hash}\n\
             charset: {charset}\n\
             {space_lines}\
             {engine_lines}\
             key_length: {key_len}\n\
             start_counter: {start}\n\
             end_counter: {end}\n\
             next_counter: {next}\n\
             total_trials: {trials}\n\
             progress_percent: {progress}\n\
             elapsed_secs: {elapsed:.3}\n\
             instant_speed: {instant}\n\
             avg_speed: {avg}\n\
             eta_secs: {eta}\n\
             hits: {hits}\n\
             updated: {now}\n",
            state = state,
            board = BOARD_5CH,
            scheme = cp.scheme,
            digits = if self.scheme == SchemeKind::A { 10 } else { 12 },
            patterns = self.patterns.join(", "),
            previews = previews.join(", "),
            hash = self.pattern_hash,
            charset = self.charset_name,
            key_len = self.key_len,
            start = self.start,
            end = if self.end == u64::MAX {
                "none".to_string()
            } else {
                self.end.to_string()
            },
            next = self.next_counter,
            trials = self.total_trials,
            progress = if progress.is_nan() {
                "n/a".to_string()
            } else {
                format!("{:.2}", progress)
            },
            elapsed = cp.elapsed_secs,
            instant = cp.instant_speed,
            avg = cp.avg_speed,
            eta = if eta.is_nan() {
                "n/a".to_string()
            } else {
                format!("{:.1}", eta)
            },
            hits = self.total_hits,
            now = cp.datetime,
        );
        atomic_write(&self.dir.join("status.txt"), text.as_bytes())
    }

    /// Verify one GPU hit on the CPU (trip-core generation + the
    /// compiled CPU matcher) and append it to hits.csv / hits.txt.
    /// A verification failure is a hard error: the caller stops.
    fn record_hit(&mut self, counter: u64, pat_idx: u32) -> Result<(), BoxErr> {
        let key = match self.space.key_at(counter) {
            Some(k) => k,
            None => {
                return err(format!(
                    "counter {} is outside the key space",
                    counter
                ))
            }
        };
        let trip = match (self.scheme, generate(&key)) {
            (SchemeKind::A, Trip::SchemeA(t)) => t,
            (SchemeKind::B, Trip::SchemeB(t)) => t,
            (_, other) => {
                return err(format!(
                    "CPU verification failed for counter {}: unexpected classification {:?}",
                    counter, other
                ))
            }
        };
        let pat = &self.compiled[pat_idx as usize];
        if !pat.matches(trip.as_bytes()) {
            return err(format!(
                "CPU verification failed for counter {}: trip {} does not match pattern {}",
                counter, trip, pat.source
            ));
        }
        // Display form: SJIS keys decode to Unicode for the GUI;
        // the files below keep the raw key bytes (Phase 13).
        let key_str = if self.space.is_sjis() {
            sjis_to_string_lossy(&key)
        } else {
            String::from_utf8_lossy(&key).into_owned()
        };
        let dt = now_iso8601();
        let mut csv = format!(
            "{},{},{},#",
            dt,
            BOARD_5CH,
            self.scheme.csv_name()
        )
        .into_bytes();
        csv.extend_from_slice(&key);
        csv.extend_from_slice(format!(",{},{}", trip, pat.source).as_bytes());
        append_bytes(&self.dir.join("hits.csv"), &csv)?;
        let mut txt = b"#".to_vec();
        txt.extend_from_slice(&key);
        txt.extend_from_slice(format!(" ◆{}", trip).as_bytes());
        append_bytes(&self.dir.join("hits.txt"), &txt)?;
        self.total_hits += 1;
        if let Some(cb) = self.on_hit.as_mut() {
            cb(&HitRecord {
                counter,
                key: key_str,
                trip: trip.clone(),
                pattern: pat.source.clone(),
            });
        }
        Ok(())
    }

    /// The search loop. Runs chunked backend searches until the
    /// end counter, a stop request (Ctrl-C flag), or the
    /// stop-after-chunks test hook. Checkpoints after every chunk,
    /// on hits, and on exit (spec §7: the 60 s rule is subsumed —
    /// chunks complete in well under a second at production sizes
    /// on the GPU; CPU-engine chunk defaults are chosen in the CLI
    /// to keep the same cadence).
    pub fn run(&mut self, backend: &dyn ChunkBackend, stop: &AtomicBool) -> Result<RunEnd, BoxErr> {
        let mut last_print = Instant::now();
        loop {
            if self.next_counter >= self.end {
                self.checkpoint("completed")?;
                self.emit_progress("completed");
                if self.verbose {
                    println!(
                        "SEARCH_COMPLETED next={} trials={} hits={}",
                        self.next_counter, self.total_trials, self.total_hits
                    );
                }
                return Ok(RunEnd::Completed);
            }
            if stop.load(Ordering::Relaxed)
                || matches!(self.stop_after_chunks, Some(m) if self.chunks_this_run >= m)
            {
                self.checkpoint("interrupted")?;
                self.emit_progress("interrupted");
                if self.verbose {
                    println!(
                        "SEARCH_INTERRUPTED next={} trials={} hits={}",
                        self.next_counter, self.total_trials, self.total_hits
                    );
                }
                return Ok(RunEnd::Interrupted);
            }
            let remaining = self.end - self.next_counter;
            let cur = self.chunk_size.min(remaining);
            let (mut hits, total, dur) = match self.scheme {
                SchemeKind::B => backend.search_b_multi(
                    self.next_counter,
                    cur as usize,
                    &self.space,
                    &self.flat,
                    &self.compiled,
                )?,
                SchemeKind::A => backend.search_a_multi(
                    self.next_counter,
                    cur as usize,
                    &self.space,
                    &self.flat,
                    &self.compiled,
                )?,
            };
            if total as usize != hits.len() {
                return err(format!(
                    "kernel reported {} hits but only {} fit the hit buffer; \
                     refusing to continue (hits would be lost)",
                    total,
                    hits.len()
                ));
            }
            hits.sort_unstable();
            let had_hits = !hits.is_empty();
            for &(counter, pat) in &hits {
                self.record_hit(counter, pat)?;
            }
            self.next_counter += cur;
            self.total_trials += cur;
            self.chunks_this_run += 1;
            if dur.as_secs_f64() > 0.0 {
                self.last_chunk_rate = cur as f64 / dur.as_secs_f64();
            }
            let now = Instant::now();
            self.samples.push_back((now, self.total_trials));
            while let Some(&(t, _)) = self.samples.front() {
                if now.duration_since(t).as_secs_f64() > 5.0 && self.samples.len() > 2 {
                    self.samples.pop_front();
                } else {
                    break;
                }
            }
            let inst = self.instant_speed();
            if inst > self.peak_speed {
                self.peak_speed = inst;
            }
            self.checkpoint(if had_hits { "running (hit)" } else { "running" })?;
            self.emit_progress("running");
            if self.verbose && (had_hits || last_print.elapsed().as_secs_f64() >= 2.0) {
                println!(
                    "PROGRESS next={} trials={} instant={:.1}M/s avg={:.1}M/s hits={}",
                    self.next_counter,
                    self.total_trials,
                    self.instant_speed() / 1e6,
                    self.avg_speed() / 1e6,
                    self.total_hits
                );
                last_print = Instant::now();
            }
        }
    }
}

fn validate_config(cfg: &SearchConfig) -> Result<(), BoxErr> {
    if cfg.digits != 10 && cfg.digits != 12 {
        return err(format!("digits must be 10 or 12, got {}", cfg.digits));
    }
    if cfg.patterns.is_empty() {
        return err("at least one pattern is required");
    }
    if cfg.patterns.len() > MAX_PATTERNS {
        return err(format!(
            "too many patterns: {} (max {})",
            cfg.patterns.len(),
            MAX_PATTERNS
        ));
    }
    let space = match KeySpace::from_config(&cfg.charset_name, cfg.digits, cfg.key_len) {
        Some(s) => s,
        None => {
            return err(format!(
                "charset '{}' is not supported (expected 'alnum62', 'sjis' or 'symbols')",
                cfg.charset_name
            ))
        }
    };
    match (&space, cfg.scheme()) {
        (KeySpace::Alnum62 { .. }, SchemeKind::A) => {
            if cfg.key_len != 8 {
                return err(format!(
                    "scheme A key length must be 8 (longer keys are truncated by DES crypt), got {}",
                    cfg.key_len
                ));
            }
        }
        (KeySpace::Alnum62 { .. }, SchemeKind::B) => {
            if cfg.key_len < 12 {
                return err(format!(
                    "scheme B key length must be >= 12, got {}",
                    cfg.key_len
                ));
            }
        }
        (KeySpace::Sjis(sp), scheme) => {
            if cfg.key_len != sp.byte_len {
                return err(format!(
                    "sjis mode: key_length must be {} for scheme {} (the enumerated \
                     byte length is fixed by the scheme), got {}",
                    sp.byte_len,
                    scheme.csv_name(),
                    cfg.key_len
                ));
            }
        }
        (KeySpace::Symbols(_), SchemeKind::A) => {
            if cfg.key_len != 8 {
                return err(format!(
                    "symbols mode: scheme A key length must be 8 (longer keys are \
                     truncated by DES crypt), got {}",
                    cfg.key_len
                ));
            }
        }
        (KeySpace::Symbols(_), SchemeKind::B) => {
            if cfg.key_len < 12 {
                return err(format!(
                    "symbols mode: scheme B key length must be >= 12, got {}",
                    cfg.key_len
                ));
            }
        }
    }
    if cfg.end <= cfg.start {
        return err("end counter must be greater than the start counter");
    }
    Ok(())
}

/// Read a `key: value` line from status.txt as u64. The value
/// `none` (used for end_counter) yields None.
fn status_u64(status: &str, key: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(&format!("{}:", key)) {
            return rest.trim().parse().ok();
        }
    }
    None
}

// ---------------------------------------------------------------------
// Read-only session inspection (Phase 4b GUI)
// ---------------------------------------------------------------------

fn status_str(status: &str, key: &str) -> Option<String> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(&format!("{}:", key)) {
            return Some(rest.trim().to_string());
        }
    }
    None
}

/// Read an existing session directory's configuration and progress
/// without modifying anything. Used by the GUI resume flow.
pub fn session_info(dir: &Path) -> Result<SessionInfo, BoxErr> {
    let status_path = dir.join("status.txt");
    if !status_path.exists() {
        return err(format!("{}: no status.txt (not a session directory)", dir.display()));
    }
    let status = fs::read_to_string(&status_path)?;
    let (cp, _repaired) = load_last_checkpoint(&dir.join("session.csv"))?;
    let cp = cp.ok_or_else(|| format!("{}: session.csv has no checkpoint", dir.display()))?;
    let patterns = parse_target_text(&fs::read_to_string(dir.join("target.txt"))?);
    let scheme = match cp.scheme.as_str() {
        "A" => SchemeKind::A,
        "B" => SchemeKind::B,
        other => return err(format!("session scheme '{}' is unknown", other)),
    };
    let compiled = compile_all(&patterns, scheme)
        .map_err(|e| format!("pattern error: {}", e))?;
    let space = KeySpace::from_config(&cp.charset, if scheme == SchemeKind::A { 10 } else { 12 }, cp.key_length);
    let state = status_str(&status, "state").unwrap_or_else(|| "unknown".to_string());
    let end_counter = status_u64(&status, "end_counter");
    let resumable = state != "completed"
        && match end_counter {
            Some(e) => cp.next_counter < e,
            None => true,
        };
    Ok(SessionInfo {
        board: cp.board.clone(),
        scheme: cp.scheme.clone(),
        digits: if scheme == SchemeKind::A { 10 } else { 12 },
        previews: compiled.iter().map(|c| c.preview()).collect(),
        patterns,
        pattern_hash: cp.pattern_hash.clone(),
        charset: cp.charset.clone(),
        key_length: cp.key_length,
        start_counter: status_u64(&status, "start_counter").unwrap_or(0),
        end_counter,
        next_counter: cp.next_counter,
        total_trials: cp.total_trials,
        total_hits: match &space {
            Some(sp) => read_hits(dir, sp).map(|h| h.len() as u64).unwrap_or(0),
            None => 0,
        },
        elapsed_secs: cp.elapsed_secs,
        state,
        resumable,
        engine: status_str(&status, "engine"),
        cpu_threads: status_u64(&status, "cpu_threads").map(|v| v as usize),
        space_total: space.map(|s| s.total().to_string()).unwrap_or_default(),
        key_order: status_str(&status, "key_order"),
    })
}

// ---------------------------------------------------------------------
// Session archiving (Phase 20)
// ---------------------------------------------------------------------

/// Files that make up a session directory (see the module docs).
/// [`Session::create`] refuses to start over a directory that
/// contains `session.csv`; the GUI archive flow moves exactly
/// this set (plus any temp files below) out of the way.
pub const SESSION_FILES: [&str; 5] = [
    "target.txt",
    "session.csv",
    "status.txt",
    "hits.csv",
    "hits.txt",
];

/// Transient files [`atomic_write`] may leave behind when a write
/// is interrupted mid-way (temp file + rename). They belong to
/// the session too and are archived along with [`SESSION_FILES`]
/// when present.
const SESSION_TEMP_FILES: [&str; 2] = ["target.tmp", "status.tmp"];

/// Subfolder of a session directory that holds archived sessions
/// (Phase 20). It is never itself a session marker: detection
/// only looks for `session.csv` directly inside a directory, so
/// an `_archive` folder sitting in a session directory does not
/// make the parent look occupied, and repeated archives simply
/// accumulate inside it.
pub const ARCHIVE_DIR_NAME: &str = "_archive";

/// Validate an archive folder stamp (`YYYYMMDD-HHMMSS`). Only
/// ASCII digits and '-' are accepted, so a stamp can never
/// escape the archive directory or collide with path syntax.
fn validate_archive_stamp(stamp: &str) -> Result<(), BoxErr> {
    if stamp.is_empty()
        || stamp.len() > 32
        || !stamp.bytes().all(|b| b.is_ascii_digit() || b == b'-')
    {
        return err(format!(
            "invalid archive stamp '{}' (expected YYYYMMDD-HHMMSS)",
            stamp
        ));
    }
    Ok(())
}

/// Move `files` (names relative to `dir`) into `dest`, skipping
/// names that do not exist, and return the names actually moved.
/// On the first failed move, every file already moved is renamed
/// back (best effort, reverse order) and the error is returned,
/// so a failed archive leaves the source session in place.
fn move_files_with_rollback(
    dir: &Path,
    dest: &Path,
    files: &[&str],
) -> Result<Vec<String>, BoxErr> {
    let mut moved: Vec<String> = Vec::new();
    for name in files {
        let src = dir.join(name);
        if !src.exists() {
            continue;
        }
        if let Err(e) = fs::rename(&src, dest.join(name)) {
            for done in moved.iter().rev() {
                let _ = fs::rename(dest.join(done), dir.join(done));
            }
            return err(format!(
                "failed to archive {} ({}); archiving was rolled back",
                name, e
            ));
        }
        moved.push((*name).to_string());
    }
    Ok(moved)
}

/// Archive the session in `dir` into `dir/_archive/<stamp>/`
/// (Phase 20): every session file is moved there with a
/// same-volume rename, freeing `dir` for a fresh
/// [`Session::create`]. On a name collision `-2`, `-3`, … is
/// appended until the name is free. Nothing is ever deleted —
/// the archived directory is a complete session of its own, and
/// [`session_info`] / [`Session::resume`] work on it unchanged.
/// If any move fails, the files already moved are rolled back
/// and the (then empty) archive directory is removed, so the
/// original session stays intact.
///
/// `stamp` is a `YYYYMMDD-HHMMSS` label supplied by the caller
/// (the GUI passes the user's local time; the core itself stays
/// clock-agnostic). Returns the archive directory created.
pub fn archive_session(dir: &Path, stamp: &str) -> Result<PathBuf, BoxErr> {
    validate_archive_stamp(stamp)?;
    if !dir.join("session.csv").exists() {
        return err(format!(
            "{} does not contain a session to archive",
            dir.display()
        ));
    }
    let archive_root = dir.join(ARCHIVE_DIR_NAME);
    fs::create_dir_all(&archive_root)?;
    let mut dest = archive_root.join(stamp);
    let mut suffix = 2;
    while dest.exists() {
        dest = archive_root.join(format!("{}-{}", stamp, suffix));
        suffix += 1;
    }
    fs::create_dir(&dest)?;
    let mut files: Vec<&str> = SESSION_FILES.to_vec();
    files.extend(SESSION_TEMP_FILES.iter().copied());
    match move_files_with_rollback(dir, &dest, &files) {
        Ok(_) => Ok(dest),
        Err(e) => {
            // The rollback inside move_files_with_rollback has
            // already restored what it could; drop the (normally
            // empty) archive directory created above.
            let _ = fs::remove_dir(&dest);
            Err(e)
        }
    }
}

/// Read the recorded hits of a session (hits.csv order =
/// chronological). hits.csv does not store the counter, but the
/// counter is recovered exactly from the stored key bytes via
/// the session's key space (`KeySpace::key_to_counter`; 0 only
/// if a stored key is somehow outside the space).
///
/// Parsing is byte-level (Phase 13): SJIS keys are raw
/// Shift_JIS bytes, not necessarily valid UTF-8. The split is
/// still safe: no key byte in either mode can be ',' (the SJIS
/// singles exclude 0x2C, pair trails start at 0x40) or a newline.
/// The pattern is the last field; a pattern cannot contain ','
/// either, but trailing fields are re-joined defensively.
pub fn read_hits(dir: &Path, space: &KeySpace) -> Result<Vec<HitRecord>, BoxErr> {
    let path = dir.join("hits.csv");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let bytes = fs::read(&path)?;
    let mut out = Vec::new();
    for (i, line) in bytes.split(|&b| b == b'\n').enumerate() {
        if i == 0 || line.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        let f: Vec<&[u8]> = line.split(|&b| b == b',').collect();
        if f.len() < 6 {
            continue;
        }
        let key_field = f[3];
        let key_bytes = key_field.strip_prefix(b"#").unwrap_or(key_field);
        let counter = space.key_to_counter(key_bytes).unwrap_or(0);
        let key = if space.is_sjis() {
            sjis_to_string_lossy(key_bytes)
        } else {
            String::from_utf8_lossy(key_bytes).into_owned()
        };
        out.push(HitRecord {
            counter,
            key,
            trip: String::from_utf8_lossy(f[4]).into_owned(),
            pattern: f[5..]
                .iter()
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .collect::<Vec<_>>()
                .join(","),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------

struct CliArgs {
    resume_dir: Option<PathBuf>,
    session_dir: Option<PathBuf>,
    digits: Option<u32>,
    patterns: Vec<String>,
    targets_file: Option<PathBuf>,
    start: u64,
    end: Option<u64>,
    max_trials: Option<u64>,
    chunk_size: u64,
    key_len: Option<usize>,
    charset: Option<String>,
    symbols: bool,
    board: Option<String>,
    stop_after_chunks: Option<u64>,
    engine: Option<String>,
    threads: Option<usize>,
}

fn parse_u64(flag: &str, v: &str) -> Result<u64, BoxErr> {
    v.parse::<u64>()
        .map_err(|_| format!("{}: '{}' is not a valid unsigned integer", flag, v).into())
}

fn parse_cli(args: &[String]) -> Result<CliArgs, BoxErr> {
    let mut out = CliArgs {
        resume_dir: None,
        session_dir: None,
        digits: None,
        patterns: Vec::new(),
        targets_file: None,
        start: 0,
        end: None,
        max_trials: None,
        chunk_size: 0,
        key_len: None,
        charset: None,
        symbols: false,
        board: None,
        stop_after_chunks: None,
        engine: None,
        threads: None,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let mut value = |i: &mut usize| -> Result<String, BoxErr> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{} requires a value", flag).into())
        };
        match flag {
            "--resume" => out.resume_dir = Some(PathBuf::from(value(&mut i)?)),
            "--session" => out.session_dir = Some(PathBuf::from(value(&mut i)?)),
            "--digits" => {
                out.digits = Some(parse_u64(flag, &value(&mut i)?)? as u32);
            }
            "--pattern" => out.patterns.push(value(&mut i)?),
            "--targets" => out.targets_file = Some(PathBuf::from(value(&mut i)?)),
            "--start" => out.start = parse_u64(flag, &value(&mut i)?)?,
            "--end" => out.end = Some(parse_u64(flag, &value(&mut i)?)?),
            "--max-trials" => out.max_trials = Some(parse_u64(flag, &value(&mut i)?)?),
            "--chunk-size" => out.chunk_size = parse_u64(flag, &value(&mut i)?)?,
            "--key-len" => {
                out.key_len = Some(parse_u64(flag, &value(&mut i)?)? as usize);
            }
            "--charset" => out.charset = Some(value(&mut i)?),
            "--board" => out.board = Some(value(&mut i)?),
            "--symbols" => out.symbols = true,
            "--stop-after-chunks" => {
                out.stop_after_chunks = Some(parse_u64(flag, &value(&mut i)?)?)
            }
            "--engine" => out.engine = Some(value(&mut i)?),
            "--threads" => {
                out.threads = Some(parse_u64(flag, &value(&mut i)?)? as usize);
            }
            other => return err(format!("unknown search flag '{}'", other)),
        }
        i += 1;
    }
    Ok(out)
}

/// Chunk size used for the CPU engine when the caller did not
/// pick one. Scheme A is 2^25 since Phase 12-1-lite: the
/// Phase 12-0 diagnostics measured the per-chunk session cost
/// (checkpoint + barrier tail) at the old 2^21 default as
/// -8.4% at 16 threads (-17.4% at 8), and 2^25 (~0.86 s per
/// chunk at 5700X speeds) recovers it to -0.6% while staying
/// far inside the 60 s checkpoint rule and keeping Ctrl-C
/// responsive. Scheme B keeps 2^22 (its per-chunk cost was not
/// part of the Phase 12-0 measurement). Chunk size is a pure
/// run-time granularity: it is recorded nowhere in the session
/// files, so changing it never affects resume compatibility.
/// (The GPU defaults in [`SearchConfig::default_chunk`] are
/// 2^28 / 2^26.)
pub fn cpu_default_chunk(digits: u32) -> u64 {
    if digits == 10 {
        1 << 25
    } else {
        1 << 22
    }
}

/// Entry point for the `search` CLI subcommand: selects the
/// search backend, then runs a fresh or resumed session.
///
/// Backend selection (Phase 6): `--engine cpu|opencl` wins, then
/// the `TRIP_ENGINE` environment variable, then the default
/// `opencl` (so ykdesk behaviour is unchanged). The CPU engine
/// never touches OpenCL — no `Gpu` is constructed on that path.
/// Thread count for the CPU engine: `--threads`, then
/// `TRIP_THREADS`, then the physical core count.
pub fn run_cli_dispatch() -> GpuResult<()> {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let cli = parse_cli(&args)?;
    let engine = cli
        .engine
        .clone()
        .or_else(|| std::env::var("TRIP_ENGINE").ok())
        .unwrap_or_else(|| "opencl".to_string());
    let mut cpu_threads: Option<usize> = None;
    let (backend, kind): (Box<dyn ChunkBackend>, EngineKind) = match engine.as_str() {
        "cpu" => {
            let threads = cli
                .threads
                .or_else(|| {
                    std::env::var("TRIP_THREADS")
                        .ok()
                        .and_then(|v| v.parse().ok())
                })
                .unwrap_or_else(crate::cpu_engine::default_threads);
            println!("ENGINE cpu threads={}", threads);
            cpu_threads = Some(threads);
            (
                Box::new(crate::cpu_engine::CpuEngine::new(threads)),
                EngineKind::Cpu,
            )
        }
        "opencl" => {
            let pref = std::env::var("TRIP_DEVICE").ok();
            let (gpu, device_name) = crate::Gpu::new_select(pref.as_deref())?;
            println!("ENGINE opencl device={}", device_name);
            (Box::new(gpu), EngineKind::Gpu)
        }
        other => {
            return err(format!(
                "unknown engine '{}' (expected 'cpu' or 'opencl')",
                other
            ))
        }
    };
    run_cli_with(&cli, &*backend, kind, cpu_threads)
}

fn run_cli_with(
    cli: &CliArgs,
    backend: &dyn ChunkBackend,
    kind: EngineKind,
    cpu_threads: Option<usize>,
) -> GpuResult<()> {
    let is_cpu = kind == EngineKind::Cpu;
    if let Some(b) = &cli.board {
        if b != BOARD_5CH {
            return err(format!("board '{}' is not supported (only 5ch)", b));
        }
    }
    // --symbols selects the symbols charset (Phase 16); it may
    // accompany --charset symbols but not another charset name.
    let cli_charset: Option<String> = if cli.symbols {
        match &cli.charset {
            Some(c) if c != "symbols" => {
                return err(format!("--symbols conflicts with --charset '{}'", c))
            }
            _ => Some("symbols".to_string()),
        }
    } else {
        cli.charset.clone()
    };
    // Ctrl-C: finish the current chunk, checkpoint, exit cleanly.
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    {
        let f = stop.clone();
        ctrlc::set_handler(move || f.store(true, Ordering::Relaxed))
            .map_err(|e| format!("failed to install Ctrl-C handler: {}", e))?;
    }

    if let Some(dir) = &cli.resume_dir {
        // For a CPU resume without an explicit chunk size, pick
        // the CPU default for the session's own scheme.
        let chunk_size = if is_cpu && cli.chunk_size == 0 {
            match session_info(dir) {
                Ok(info) => cpu_default_chunk(info.digits),
                Err(_) => cli.chunk_size,
            }
        } else {
            cli.chunk_size
        };
        let mut session = Session::resume(
            dir,
            cli.digits,
            if cli.patterns.is_empty() && cli.targets_file.is_none() {
                None
            } else {
                let mut pats = cli.patterns.clone();
                if let Some(tf) = &cli.targets_file {
                    pats.extend(parse_target_text(&fs::read_to_string(tf)?));
                }
                Some(pats)
            },
            cli.key_len,
            cli_charset.clone(),
            chunk_size,
            cli.stop_after_chunks,
            Some(kind),
            cpu_threads,
        )?;
        println!(
            "RESUME dir={} next={} trials={} hits={}",
            dir.display(),
            session.next_counter(),
            session.total_trials(),
            session.total_hits()
        );
        let end = session.run(backend, &stop)?;
        println!("SESSION_END state={:?}", end);
        return Ok(());
    }

    let dir = cli
        .session_dir
        .clone()
        .ok_or("--session <dir> is required for a new search (or --resume <dir>)")?;
    let digits = cli.digits.unwrap_or(12);
    let mut patterns = cli.patterns.clone();
    if let Some(tf) = &cli.targets_file {
        patterns.extend(parse_target_text(&fs::read_to_string(tf)?));
    }
    if patterns.is_empty() {
        return err("no patterns given (use --pattern and/or --targets)");
    }
    let key_len = cli.key_len.unwrap_or(if digits == 10 { 8 } else { 12 });
    let end = match (cli.end, cli.max_trials) {
        (Some(e), _) => e,
        (None, Some(m)) => cli.start + m,
        (None, None) => u64::MAX,
    };
    let cfg = SearchConfig {
        digits,
        patterns,
        charset_name: cli_charset.clone().unwrap_or_else(|| CHARSET_NAME.to_string()),
        key_len,
        start: cli.start,
        end,
        chunk_size: if is_cpu && cli.chunk_size == 0 {
            cpu_default_chunk(digits)
        } else {
            cli.chunk_size
        },
        stop_after_chunks: cli.stop_after_chunks,
        engine: kind,
        cpu_threads: if is_cpu { cpu_threads } else { None },
    };
    // Show the compiled interpretation before burning compute time.
    let compiled = compile_all(&cfg.patterns, cfg.scheme())
        .map_err(|e| format!("pattern error: {}", e))?;
    for c in &compiled {
        println!(
            "PATTERN {} preview={} expected_trials={:.0}",
            c.source,
            c.preview(),
            c.expected_trials()
        );
        for w in &c.warnings {
            println!("PATTERN_WARNING {}: {}", c.source, w);
        }
    }
    let mut session = Session::create(&dir, &cfg)?;
    let end = session.run(backend, &stop)?;
    println!(
        "SESSION_END state={:?} trials={} hits={}",
        end,
        session.total_trials(),
        session.total_hits()
    );
    Ok(())
}

// ---------------------------------------------------------------------
// Self-test modes (GPU): multi-pattern equivalence + session/resume
// ---------------------------------------------------------------------

fn cpu_trip_for(scheme: SchemeKind, counter: u64, key_len: usize) -> String {
    let key = counter_to_key(counter, CHARSET, key_len);
    match (scheme, generate(&key)) {
        (SchemeKind::A, Trip::SchemeA(t)) => t,
        (SchemeKind::B, Trip::SchemeB(t)) => t,
        (_, other) => panic!("unexpected classification {:?}", other),
    }
}

/// For both schemes: GPU multi-pattern search over a range must
/// produce exactly the set of (counter, pattern) pairs the CPU
/// matcher finds by brute force over the same range.
pub fn test_multi(gpu: &crate::Gpu) -> GpuResult<()> {
    let cases: Vec<(SchemeKind, Vec<&str>, u64, usize)> = vec![
        (
            SchemeKind::B,
            vec!["^SHUN", "SHUN", "jvYW$", "[Ss]HUN", "^0000"],
            1 << 21,
            12,
        ),
        (
            SchemeKind::A,
            vec!["^SH", "SH", "mI$", "[Ss]HUN", "^0000"],
            1 << 18,
            8,
        ),
    ];
    for (scheme, sources, range, key_len) in cases {
        let srcs: Vec<String> = sources.iter().map(|s| s.to_string()).collect();
        let compiled = compile_all(&srcs, scheme).map_err(|e| e.to_string())?;
        let flat = FlatPatterns::from_compiled(&compiled);
        let (mut gpu_hits, total, _) = match scheme {
            SchemeKind::B => gpu.search_b_multi(0, range as usize, key_len as u32, &flat, Some(256))?,
            SchemeKind::A => gpu.search_a_fast_multi(0, range as usize, &flat, Some(64))?,
        };
        assert_eq!(total as usize, gpu_hits.len(), "hit buffer overflow");
        gpu_hits.sort_unstable();
        let mut cpu_hits: Vec<(u64, u32)> = Vec::new();
        for c in 0..range {
            let trip = cpu_trip_for(scheme, c, key_len);
            for (pi, pat) in compiled.iter().enumerate() {
                if pat.matches(trip.as_bytes()) {
                    cpu_hits.push((c, pi as u32));
                }
            }
        }
        cpu_hits.sort_unstable();
        println!(
            "MULTI_{}_CHECK range={} patterns={} gpu_hits={} cpu_hits={} equal={}",
            scheme.csv_name(),
            range,
            srcs.len(),
            gpu_hits.len(),
            cpu_hits.len(),
            gpu_hits == cpu_hits
        );
        if gpu_hits != cpu_hits {
            let only_gpu: Vec<_> = gpu_hits.iter().filter(|h| !cpu_hits.contains(h)).take(5).collect();
            let only_cpu: Vec<_> = cpu_hits.iter().filter(|h| !gpu_hits.contains(h)).take(5).collect();
            return err(format!(
                "multi-pattern mismatch for scheme {}: only_gpu={:?} only_cpu={:?}",
                scheme.csv_name(),
                only_gpu,
                only_cpu
            ));
        }
        println!("MULTI_{}_OK", scheme.csv_name());
    }
    Ok(())
}

/// Hit rows of a session as raw bytes (Phase 13: SJIS keys are
/// not UTF-8), minus the datetime column (two runs of the same
/// search differ only there), sorted for set comparison.
fn read_hit_rows(dir: &Path) -> Vec<Vec<u8>> {
    let bytes = fs::read(dir.join("hits.csv")).unwrap_or_default();
    let mut rows: Vec<Vec<u8>> = bytes
        .split(|&b| b == b'\n')
        .skip(1)
        .filter(|l| !l.is_empty())
        .map(|l| l.splitn(2, |&b| b == b',').nth(1).unwrap_or(b"").to_vec())
        .collect();
    rows.sort();
    rows
}

fn fresh_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "trip-session-test-{}-{}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn run_session(
    backend: &dyn ChunkBackend,
    dir: &Path,
    cfg: &SearchConfig,
) -> Result<(RunEnd, u64, u64), BoxErr> {
    let stop = AtomicBool::new(false);
    let mut s = Session::create(dir, cfg)?;
    s.verbose = false;
    let end = s.run(backend, &stop)?;
    Ok((end, s.next_counter(), s.total_trials()))
}

fn resume_session(
    backend: &dyn ChunkBackend,
    engine: EngineKind,
    dir: &Path,
    chunk_size: u64,
) -> Result<(RunEnd, u64), BoxErr> {
    let stop = AtomicBool::new(false);
    let mut s = Session::resume(dir, None, None, None, None, chunk_size, None, Some(engine), None)?;
    s.verbose = false;
    let end = s.run(backend, &stop)?;
    Ok((end, s.next_counter()))
}

/// Session + resume equivalence and the end-to-end oracles,
/// against the OpenCL backend. `oracle_dir`, when given, receives
/// the scheme B ^SHUN oracle session directory (for later
/// inspection).
pub fn test_session(gpu: &crate::Gpu, oracle_dir: Option<PathBuf>) -> GpuResult<()> {
    test_session_impl(gpu, EngineKind::Gpu, oracle_dir)
}

/// The same suite against the native CPU backend (Phase 6).
pub fn test_session_cpu(threads: usize) -> GpuResult<()> {
    let engine = crate::cpu_engine::CpuEngine::new(threads);
    test_session_impl(&engine, EngineKind::Cpu, None)
}

fn test_session_impl(
    backend: &dyn ChunkBackend,
    kind: EngineKind,
    oracle_dir: Option<PathBuf>,
) -> GpuResult<()> {
    // --- Scheme B resume equivalence: ^SHU over 0..20,000,000 ---
    let chunk = 1_048_576u64;
    let cfg_b = SearchConfig {
        digits: 12,
        patterns: vec!["^SHU".to_string()],
        charset_name: CHARSET_NAME.to_string(),
        key_len: 12,
        start: 0,
        end: 20_000_000,
        chunk_size: chunk,
        stop_after_chunks: None,
        engine: kind,
        cpu_threads: None,
    };
    let d1 = fresh_dir("b-full");
    let (end1, next1, _) = run_session(backend, &d1, &cfg_b)?;
    assert_eq!(end1, RunEnd::Completed);
    assert_eq!(next1, 20_000_000);
    let h1 = read_hit_rows(&d1);
    println!("SESSION_B_FULL hits={} next={}", h1.len(), next1);

    let d2 = fresh_dir("b-split");
    let mut cfg_b2 = cfg_b.clone();
    cfg_b2.stop_after_chunks = Some(5);
    let (end2, next2, _) = run_session(backend, &d2, &cfg_b2)?;
    assert_eq!(end2, RunEnd::Interrupted);
    assert_eq!(next2, 5 * chunk);
    let (end3, next3) = resume_session(backend, kind, &d2, chunk)?;
    assert_eq!(end3, RunEnd::Completed);
    assert_eq!(next3, 20_000_000);
    let h2 = read_hit_rows(&d2);
    println!(
        "SESSION_B_RESUME_EQ hits_full={} hits_split={} equal={}",
        h1.len(),
        h2.len(),
        h1 == h2
    );
    if h1 != h2 {
        return err("scheme B resume equivalence failed: hit sets differ");
    }
    println!("SESSION_B_RESUME_OK");

    // --- Scheme A resume equivalence: ^SHU over 0..2,000,000 ---
    let chunk_a = 262_144u64;
    let cfg_a = SearchConfig {
        digits: 10,
        patterns: vec!["^SHU".to_string()],
        charset_name: CHARSET_NAME.to_string(),
        key_len: 8,
        start: 0,
        end: 2_000_000,
        chunk_size: chunk_a,
        stop_after_chunks: None,
        engine: kind,
        cpu_threads: None,
    };
    let da1 = fresh_dir("a-full");
    let (enda1, nexta1, _) = run_session(backend, &da1, &cfg_a)?;
    assert_eq!(enda1, RunEnd::Completed);
    assert_eq!(nexta1, 2_000_000);
    let ha1 = read_hit_rows(&da1);
    let da2 = fresh_dir("a-split");
    let mut cfg_a2 = cfg_a.clone();
    cfg_a2.stop_after_chunks = Some(3);
    let (enda2, nexta2, _) = run_session(backend, &da2, &cfg_a2)?;
    assert_eq!(enda2, RunEnd::Interrupted);
    assert_eq!(nexta2, 3 * chunk_a);
    let (enda3, nexta3) = resume_session(backend, kind, &da2, chunk_a)?;
    assert_eq!(enda3, RunEnd::Completed);
    assert_eq!(nexta3, 2_000_000);
    let ha2 = read_hit_rows(&da2);
    println!(
        "SESSION_A_RESUME_EQ hits_full={} hits_split={} equal={}",
        ha1.len(),
        ha2.len(),
        ha1 == ha2
    );
    if ha1 != ha2 {
        return err("scheme A resume equivalence failed: hit sets differ");
    }
    println!("SESSION_A_RESUME_OK");

    // --- Resume mismatch must be refused ---
    let mismatch = Session::resume(
        &d1,
        None,
        Some(vec!["^XXX".to_string()]),
        None,
        None,
        0,
        None,
        None,
        None,
    );
    match mismatch {
        Ok(_) => return err("resume with different patterns was NOT refused"),
        Err(e) => println!("RESUME_MISMATCH_OK ({})", e),
    }

    // --- Engine mismatch must be refused (Phase 11) ---
    let other = match kind {
        EngineKind::Gpu => EngineKind::Cpu,
        EngineKind::Cpu => EngineKind::Gpu,
    };
    let engine_mismatch = Session::resume(&d1, None, None, None, None, 0, None, Some(other), None);
    match engine_mismatch {
        Ok(_) => return err("resume with a different engine was NOT refused"),
        Err(e) => println!("ENGINE_MISMATCH_OK ({})", e),
    }

    // --- Oracle B: ^SHUN from 0 must find the Phase 2 hit ---
    let dob = oracle_dir.clone().unwrap_or_else(|| fresh_dir("b-oracle"));
    if oracle_dir.is_some() {
        let _ = fs::remove_dir_all(&dob);
    }
    let cfg_ob = SearchConfig {
        digits: 12,
        patterns: vec!["^SHUN".to_string()],
        charset_name: CHARSET_NAME.to_string(),
        key_len: 12,
        start: 0,
        end: 30_000_000,
        chunk_size: 0,
        stop_after_chunks: None,
        engine: kind,
        cpu_threads: None,
    };
    let (endo, _, _) = run_session(backend, &dob, &cfg_ob)?;
    assert_eq!(endo, RunEnd::Completed);
    let rows = read_hit_rows(&dob);
    let oracle_row = "5ch,B,#00000001zNaM,SHUNbIPDjvYW,^SHUN";
    if !rows.iter().any(|r| r == oracle_row.as_bytes()) {
        return err(format!(
            "oracle B failed: hits.csv does not contain '{}' (rows: {:?})",
            oracle_row, rows
        ));
    }
    let hits_txt = fs::read_to_string(dob.join("hits.txt"))?;
    if !hits_txt.contains("#00000001zNaM ◆SHUNbIPDjvYW") {
        return err("oracle B failed: hits.txt is missing the oracle line");
    }
    println!("ORACLE_B_OK dir={}", dob.display());

    // --- Oracle A: ^SHUN from 0 must find the Phase 3 hit ---
    let doa = fresh_dir("a-oracle");
    let cfg_oa = SearchConfig {
        digits: 10,
        patterns: vec!["^SHUN".to_string()],
        charset_name: CHARSET_NAME.to_string(),
        key_len: 8,
        start: 0,
        end: 8_000_000,
        chunk_size: 0,
        stop_after_chunks: None,
        engine: kind,
        cpu_threads: None,
    };
    let (endoa, _, _) = run_session(backend, &doa, &cfg_oa)?;
    assert_eq!(endoa, RunEnd::Completed);
    let rows_a = read_hit_rows(&doa);
    let oracle_row_a = "5ch,A,#0000U4Ot,SHUNTRrymI,^SHUN";
    if !rows_a.iter().any(|r| r == oracle_row_a.as_bytes()) {
        return err(format!(
            "oracle A failed: hits.csv does not contain '{}' (rows: {:?})",
            oracle_row_a, rows_a
        ));
    }
    println!("ORACLE_A_OK");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_csv_roundtrip() {
        let cp = Checkpoint {
            datetime: "2026-12-25T12:00:00Z".to_string(),
            board: "5ch".to_string(),
            scheme: "B".to_string(),
            pattern_hash: "ab12".to_string(),
            charset: "alnum62".to_string(),
            key_length: 12,
            next_counter: 123_456,
            total_trials: 123_456,
            elapsed_secs: 1.25,
            instant_speed: 1_000_000,
            avg_speed: 900_000,
        };
        let line = cp.to_csv();
        assert_eq!(Checkpoint::from_csv(&line), Some(cp));
        assert_eq!(Checkpoint::from_csv("2026-12-25T12:00:00Z,5ch,B"), None);
        assert_eq!(Checkpoint::from_csv("garbage"), None);
    }

    #[test]
    fn engine_recorded_and_enforced_on_resume() {
        let dir = std::env::temp_dir().join(format!(
            "trip-engine-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let cfg = SearchConfig {
            digits: 10,
            patterns: vec!["^SHU".to_string()],
            charset_name: CHARSET_NAME.to_string(),
            key_len: 8,
            start: 0,
            end: 1000,
            chunk_size: 0,
            stop_after_chunks: None,
            engine: EngineKind::Cpu,
            cpu_threads: Some(8),
        };
        let s = Session::create(&dir, &cfg).unwrap();
        assert_eq!(s.engine(), EngineKind::Cpu);
        drop(s);
        let status = fs::read_to_string(dir.join("status.txt")).unwrap();
        assert!(status.contains("engine: cpu"), "status.txt: {}", status);
        assert!(status.contains("cpu_threads: 8"), "status.txt: {}", status);
        let info = session_info(&dir).unwrap();
        assert_eq!(info.engine.as_deref(), Some("cpu"));
        assert_eq!(info.cpu_threads, Some(8));
        // The other engine is refused with a clear mismatch error.
        let bad = Session::resume(
            &dir,
            None,
            None,
            None,
            None,
            0,
            None,
            Some(EngineKind::Gpu),
            None,
        );
        match bad {
            Ok(_) => panic!("CPU session resumed under GPU was NOT refused"),
            Err(e) => assert!(
                e.to_string().contains("engine"),
                "error should name the engine: {}",
                e
            ),
        }
        // Same engine resumes; the thread count may differ.
        let s2 = Session::resume(
            &dir,
            None,
            None,
            None,
            None,
            0,
            None,
            Some(EngineKind::Cpu),
            Some(4),
        )
        .unwrap();
        assert_eq!(s2.engine(), EngineKind::Cpu);
        drop(s2);
        // Legacy session (no engine record): either engine may
        // resume, and session_info reports no engine.
        let stripped: Vec<&str> = status
            .lines()
            .filter(|l| !l.starts_with("engine:") && !l.starts_with("cpu_threads:"))
            .collect();
        fs::write(dir.join("status.txt"), stripped.join("\n")).unwrap();
        let info2 = session_info(&dir).unwrap();
        assert_eq!(info2.engine, None);
        assert!(Session::resume(
            &dir,
            None,
            None,
            None,
            None,
            0,
            None,
            Some(EngineKind::Gpu),
            None
        )
        .is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn iso8601_known_values() {
        assert_eq!(format_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_iso8601(1_766_620_800), "2025-12-25T00:00:00Z");
    }

    #[test]
    fn load_last_checkpoint_repairs_torn_tail() {
        let dir = std::env::temp_dir().join(format!(
            "trip-cp-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("session.csv");
        let cp = Checkpoint {
            datetime: "2026-12-25T12:00:00Z".to_string(),
            board: "5ch".to_string(),
            scheme: "B".to_string(),
            pattern_hash: "ab12".to_string(),
            charset: "alnum62".to_string(),
            key_length: 12,
            next_counter: 42,
            total_trials: 42,
            elapsed_secs: 0.5,
            instant_speed: 10,
            avg_speed: 10,
        };
        fs::write(
            &path,
            format!("{}\n{}\n2026-12-25T12:00:01Z,5ch,B,partial", SESSION_HEADER, cp.to_csv()),
        )
        .unwrap();
        let (loaded, repaired) = load_last_checkpoint(&path).unwrap();
        assert!(repaired);
        assert_eq!(loaded, Some(cp));
        // The repaired file now ends cleanly.
        let (loaded2, repaired2) = load_last_checkpoint(&path).unwrap();
        assert!(!repaired2);
        assert_eq!(loaded2, loaded);
        let _ = fs::remove_dir_all(&dir);
    }

    fn archive_test_cfg(patterns: &[&str]) -> SearchConfig {
        SearchConfig {
            digits: 12,
            patterns: patterns.iter().map(|s| s.to_string()).collect(),
            charset_name: CHARSET_NAME.to_string(),
            key_len: 12,
            start: 0,
            end: 1_000_000,
            chunk_size: 0,
            stop_after_chunks: None,
            engine: EngineKind::Cpu,
            cpu_threads: Some(2),
        }
    }

    fn archive_test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "trip-archive-{}-{}",
            name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    // Phase 20: archiving moves every session file into
    // _archive/<stamp>/, frees the folder for a fresh session,
    // and the archived copy stays a fully valid session.
    #[test]
    fn archive_session_moves_everything_and_stays_loadable() {
        let dir = archive_test_dir("basic");
        let cfg = archive_test_cfg(&["^TRIP"]);
        let s = Session::create(&dir, &cfg).unwrap();
        drop(s);
        for name in SESSION_FILES {
            assert!(dir.join(name).exists(), "{} should exist", name);
        }
        // A stale atomic_write temp file is a session artefact
        // too and must be archived along.
        fs::write(dir.join("status.tmp"), b"partial").unwrap();
        let before = session_info(&dir).unwrap();

        let dest = archive_session(&dir, "20261227-101500").unwrap();
        assert_eq!(dest, dir.join(ARCHIVE_DIR_NAME).join("20261227-101500"));
        for name in SESSION_FILES {
            assert!(!dir.join(name).exists(), "{} should be moved out", name);
            assert!(dest.join(name).exists(), "{} should be archived", name);
        }
        assert!(dest.join("status.tmp").exists());
        // The parent no longer reads as a session...
        assert!(session_info(&dir).is_err());
        // ...but the archived copy is one, with the same identity.
        let after = session_info(&dest).unwrap();
        assert_eq!(after.patterns, before.patterns);
        assert_eq!(after.pattern_hash, before.pattern_hash);
        assert_eq!(after.next_counter, before.next_counter);
        assert_eq!(after.digits, before.digits);
        assert_eq!(after.charset, before.charset);
        let resumed = Session::resume(&dest, None, None, None, None, 0, None, None, None)
            .expect("archived session must resume");
        drop(resumed);
        // And the freed folder accepts a fresh, different session.
        let cfg2 = archive_test_cfg(&["XYZ$"]);
        let s2 = Session::create(&dir, &cfg2).unwrap();
        drop(s2);
        assert_eq!(session_info(&dir).unwrap().patterns, vec!["XYZ$".to_string()]);
        let _ = fs::remove_dir_all(&dir);
    }

    // Phase 20: repeated archives with the same stamp accumulate
    // under -2, -3, … and never overwrite each other.
    #[test]
    fn archive_session_collision_appends_suffix() {
        let dir = archive_test_dir("collision");
        for want in ["20261227-120000", "20261227-120000-2", "20261227-120000-3"] {
            let s = Session::create(&dir, &archive_test_cfg(&["^TRIP"])).unwrap();
            drop(s);
            let dest = archive_session(&dir, "20261227-120000").unwrap();
            assert_eq!(dest, dir.join(ARCHIVE_DIR_NAME).join(want));
            assert!(dest.join("session.csv").exists());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // Phase 20: archiving a folder without a session, or with a
    // bad stamp, fails without touching anything.
    #[test]
    fn archive_session_requires_a_session_and_a_clean_stamp() {
        let dir = archive_test_dir("empty");
        fs::create_dir_all(&dir).unwrap();
        assert!(archive_session(&dir, "20261227-120000").is_err());
        assert!(!dir.join(ARCHIVE_DIR_NAME).exists());

        let s = Session::create(&dir, &archive_test_cfg(&["^TRIP"])).unwrap();
        drop(s);
        for bad in ["", "../escape", "2026/12/27", "12 00", "a\\b", "stamp!"] {
            assert!(
                archive_session(&dir, bad).is_err(),
                "stamp {:?} must be rejected",
                bad
            );
        }
        // Nothing was moved or created by the rejected attempts.
        for name in SESSION_FILES {
            assert!(dir.join(name).exists(), "{} must stay in place", name);
        }
        assert!(!dir.join(ARCHIVE_DIR_NAME).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    // Phase 20: when a move fails midway, the files already moved
    // are rolled back into place.
    #[test]
    fn archive_move_failure_rolls_back() {
        let dir = archive_test_dir("rollback-src");
        let dest = archive_test_dir("rollback-dst");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(&dest).unwrap();
        fs::write(dir.join("target.txt"), b"^TRIP\n").unwrap();
        fs::write(dir.join("status.txt"), b"state: interrupted\n").unwrap();
        // Block the second move: a non-empty directory already
        // sits at the destination name, so renaming the file
        // onto it fails.
        let blocker = dest.join("status.txt");
        fs::create_dir_all(&blocker).unwrap();
        fs::write(blocker.join("keep"), b"x").unwrap();

        let r = move_files_with_rollback(&dir, &dest, &["target.txt", "status.txt"]);
        assert!(r.is_err(), "the blocked move must fail");
        // target.txt was moved first and must have been restored.
        assert!(dir.join("target.txt").exists(), "rollback must restore target.txt");
        assert!(!dest.join("target.txt").exists());
        assert!(dir.join("status.txt").exists());
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dest);
    }
}

// ---------------------------------------------------------------------
// Phase 13: SJIS-mode session suite + tiny-space brute force.
// Mirrors test_session_impl's structure: resume equivalence in
// both schemes, the independently computed SJIS oracles
// (phase13-vector-gen.py; see files/test-vectors.md), and a
// charset-mismatch resume refusal. The brute-force check walks a
// small custom-table space with trip_core::generate and compares
// the backend's hit set exactly — it validates the mixed-radix
// counter mapping end to end on whichever backend runs it.
// ---------------------------------------------------------------------

pub fn test_session_sjis(gpu: &crate::Gpu) -> GpuResult<()> {
    test_session_sjis_impl(gpu, EngineKind::Gpu)
}

pub fn test_session_sjis_cpu(threads: usize) -> GpuResult<()> {
    let engine = crate::cpu_engine::CpuEngine::new(threads);
    test_session_sjis_impl(&engine, EngineKind::Cpu)
}

fn sjis_cfg(digits: u32, patterns: Vec<String>, start: u64, end: u64, chunk: u64, kind: EngineKind) -> SearchConfig {
    SearchConfig {
        digits,
        patterns,
        charset_name: "sjis".to_string(),
        key_len: if digits == 10 { 8 } else { 12 },
        start,
        end,
        chunk_size: chunk,
        stop_after_chunks: None,
        engine: kind,
        cpu_threads: None,
    }
}

fn test_session_sjis_impl(backend: &dyn ChunkBackend, kind: EngineKind) -> GpuResult<()> {
    let chunk = 262_144u64;
    // --- Scheme B resume equivalence: ^SHU over 0..2,000,000 ---
    let cfg_b = sjis_cfg(12, vec!["^SHU".to_string()], 0, 2_000_000, chunk, kind);
    let d1 = fresh_dir("sjis-b-full");
    let (end1, next1, _) = run_session(backend, &d1, &cfg_b)?;
    assert_eq!(end1, RunEnd::Completed);
    assert_eq!(next1, 2_000_000);
    let h1 = read_hit_rows(&d1);
    let d2 = fresh_dir("sjis-b-split");
    let mut cfg_b2 = cfg_b.clone();
    cfg_b2.stop_after_chunks = Some(3);
    let (end2, next2, _) = run_session(backend, &d2, &cfg_b2)?;
    assert_eq!(end2, RunEnd::Interrupted);
    assert_eq!(next2, 3 * chunk);
    let (end3, next3) = resume_session(backend, kind, &d2, chunk)?;
    assert_eq!(end3, RunEnd::Completed);
    assert_eq!(next3, 2_000_000);
    let h2 = read_hit_rows(&d2);
    println!(
        "SJIS_SESSION_B_RESUME_EQ hits_full={} hits_split={} equal={}",
        h1.len(),
        h2.len(),
        h1 == h2
    );
    if h1 != h2 {
        return err("SJIS scheme B resume equivalence failed: hit sets differ");
    }
    println!("SJIS_SESSION_B_RESUME_OK");

    // --- Scheme A resume equivalence: ^SHU over 0..1,000,000 ---
    let cfg_a = sjis_cfg(10, vec!["^SHU".to_string()], 0, 1_000_000, chunk, kind);
    let da1 = fresh_dir("sjis-a-full");
    let (enda1, nexta1, _) = run_session(backend, &da1, &cfg_a)?;
    assert_eq!(enda1, RunEnd::Completed);
    assert_eq!(nexta1, 1_000_000);
    let ha1 = read_hit_rows(&da1);
    let da2 = fresh_dir("sjis-a-split");
    let mut cfg_a2 = cfg_a.clone();
    cfg_a2.stop_after_chunks = Some(2);
    let (enda2, nexta2, _) = run_session(backend, &da2, &cfg_a2)?;
    assert_eq!(enda2, RunEnd::Interrupted);
    assert_eq!(nexta2, 2 * chunk);
    let (enda3, nexta3) = resume_session(backend, kind, &da2, chunk)?;
    assert_eq!(enda3, RunEnd::Completed);
    assert_eq!(nexta3, 1_000_000);
    let ha2 = read_hit_rows(&da2);
    println!(
        "SJIS_SESSION_A_RESUME_EQ hits_full={} hits_split={} equal={}",
        ha1.len(),
        ha2.len(),
        ha1 == ha2
    );
    if ha1 != ha2 {
        return err("SJIS scheme A resume equivalence failed: hit sets differ");
    }
    println!("SJIS_SESSION_A_RESUME_OK");

    // --- SJIS oracle B: key "!!!!!" + halfwidth ｱｲｳｴｵｶｷ ---
    // (bytes 21 21 21 21 21 B1 B2 B3 B4 B5 B6 B7) -> trip
    // DDzBeZCwLlOq, computed independently with Python
    // hashlib/base64 over the raw SJIS bytes. The key sits in
    // the all-singles shape at local counter 1581221434992379.
    // Its Phase 13 (shape-major) global counter was the local
    // one; under the Phase 13b interleave the global counter is
    // whatever key_to_counter reports — the point search below
    // at [c_b, c_b+1) is the actual verification.
    let space_b = KeySpace::from_config("sjis", 12, 12).expect("sjis B space");
    let oracle_key_b: Vec<u8> = vec![
        0x21, 0x21, 0x21, 0x21, 0x21, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
    ];
    assert_eq!(oracle_key_b.len(), 12);
    let c_b = space_b
        .key_to_counter(&oracle_key_b)
        .expect("oracle B key must be in the space");
    let dob = fresh_dir("sjis-b-oracle");
    let cfg_ob = sjis_cfg(
        12,
        vec!["^DDzBeZCwLlOq".to_string()],
        c_b,
        c_b + 1,
        0,
        kind,
    );
    let (endo, _, _) = run_session(backend, &dob, &cfg_ob)?;
    assert_eq!(endo, RunEnd::Completed);
    let rows = read_hit_rows(&dob);
    let mut want_row: Vec<u8> = b"5ch,B,#".to_vec();
    want_row.extend_from_slice(&oracle_key_b);
    want_row.extend_from_slice(b",DDzBeZCwLlOq,^DDzBeZCwLlOq");
    if !rows.iter().any(|r| r == &want_row) {
        return err(format!(
            "SJIS oracle B failed at counter {}: hits.csv rows {:?} do not contain the oracle row",
            c_b, rows
        ));
    }
    let hits_txt = fs::read(&dob.join("hits.txt"))?;
    let mut want_txt: Vec<u8> = b"#".to_vec();
    want_txt.extend_from_slice(&oracle_key_b);
    want_txt.extend_from_slice(" ◆DDzBeZCwLlOq".as_bytes());
    if !hits_txt.windows(want_txt.len()).any(|w| w == want_txt.as_slice()) {
        return err("SJIS oracle B failed: hits.txt is missing the oracle line");
    }
    println!("SJIS_ORACLE_B_OK counter={}", c_b);

    // --- SJIS oracle A: key (0x82,0xA0)x4 -> trip PZGoP0V9Oo ---
    let space_a = KeySpace::from_config("sjis", 10, 8).expect("sjis A space");
    let oracle_key_a: Vec<u8> = [0x82u8, 0xA0].repeat(4);
    let c_a = space_a
        .key_to_counter(&oracle_key_a)
        .expect("oracle A key must be in the space");
    let doa = fresh_dir("sjis-a-oracle");
    let cfg_oa = sjis_cfg(10, vec!["^PZGoP0V9Oo".to_string()], c_a, c_a + 1, 0, kind);
    let (endoa, _, _) = run_session(backend, &doa, &cfg_oa)?;
    assert_eq!(endoa, RunEnd::Completed);
    let rows_a = read_hit_rows(&doa);
    let mut want_row_a: Vec<u8> = b"5ch,A,#".to_vec();
    want_row_a.extend_from_slice(&oracle_key_a);
    want_row_a.extend_from_slice(b",PZGoP0V9Oo,^PZGoP0V9Oo");
    if !rows_a.iter().any(|r| r == &want_row_a) {
        return err(format!(
            "SJIS oracle A failed at counter {}: hits.csv rows {:?} do not contain the oracle row",
            c_a, rows_a
        ));
    }
    println!("SJIS_ORACLE_A_OK counter={}", c_a);

    // --- Interleave reachability proof (Phase 13b) ---
    // Key (0x81,0x40) x6 — the all-pairs shape (index 232, the
    // last shape), local counter 0 -> trip FClUYTZfUuom,
    // computed independently with Python hashlib/base64 over
    // the raw bytes (2026-12-26). Under the Phase 13
    // shape-major order its global counter was ~1.03e23,
    // outside the u64-reachable prefix; under the interleave
    // it is the last counter of round 0: every earlier shape
    // contributes min(quantum, space) = 2^20, so the expected
    // position is 232 * 2^20 = 243,269,632. The search over
    // [0, expected+1) must find exactly this one hit, there.
    {
        use trip_core::keyspace::SjisSpace;
        let sp_b = SjisSpace::for_scheme(SchemeKind::B);
        let key_2byte: Vec<u8> = [0x81u8, 0x40].repeat(6);
        let last_shape = sp_b.shapes.len() - 1;
        assert_eq!(sp_b.shapes[last_shape].widths, vec![2u8; 6]);
        let expected: u128 = (0..last_shape)
            .map(|i| (sp_b.quantum as u128).min(sp_b.shapes[i].space))
            .sum();
        assert_eq!(expected, 232 * (1u128 << 20));
        assert_eq!(sp_b.key_at(expected as u64).as_deref(), Some(key_2byte.as_slice()));
        assert_eq!(sp_b.key_to_counter(&key_2byte), Some(expected as u64));
        let compiled_i = compile_all(&["^FClUYTZfUuom".to_string()], SchemeKind::B)
            .map_err(|e| format!("pattern error: {}", e))?;
        let flat_i = FlatPatterns::from_compiled(&compiled_i);
        let ks_b = KeySpace::Sjis(sp_b);
        let mut found: Vec<(u64, u32)> = Vec::new();
        let mut s = 0u64;
        let stop = expected as u64 + 1;
        while s < stop {
            let n = (1u64 << 24).min(stop - s);
            let (h, _rep, _dur) =
                backend.search_b_multi(s, n as usize, &ks_b, &flat_i, &compiled_i)?;
            found.extend(h);
            s += n;
        }
        if found != vec![(expected as u64, 0u32)] {
            return err(format!(
                "SJIS interleave proof failed: hits {:?}, expected exactly [({}, 0)]",
                found, expected
            ));
        }
        println!("SJIS_INTERLEAVE_B_OK counter={}", expected);
    }

    // --- Old-order (Phase 13) SJIS sessions are refused ---
    // Copy the completed B session, then (a) strip the
    // key_order stamp (exactly what a Phase 13 status.txt
    // looks like) and (b) stamp a foreign order value; both
    // must be refused with the order named in the message.
    fn copy_session_dir(src: &Path, dst: &Path) -> GpuResult<()> {
        fs::create_dir_all(dst)?;
        for f in ["target.txt", "session.csv", "status.txt", "hits.csv", "hits.txt"] {
            fs::copy(src.join(f), dst.join(f))?;
        }
        Ok(())
    }
    for (tag, strip) in [("nostamp", true), ("foreign", false)] {
        let dcopy = fresh_dir(&format!("sjis-b-{}", tag));
        copy_session_dir(&d1, &dcopy)?;
        let status_path = dcopy.join("status.txt");
        let status = fs::read_to_string(&status_path)?;
        let edited: String = if strip {
            status
                .lines()
                .filter(|l| !l.starts_with("key_order:"))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            status.replace(
                &format!("key_order: {}", SJIS_ORDER_NAME),
                "key_order: shape-major-v0",
            )
        };
        assert_ne!(edited, status, "test setup: status.txt must change");
        fs::write(&status_path, edited)?;
        let refused = Session::resume(&dcopy, None, None, None, None, 0, None, None, None);
        match refused {
            Ok(_) => {
                return err(format!(
                    "resume of a {} SJIS session was NOT refused",
                    if strip { "stamp-less (Phase 13)" } else { "foreign-order" }
                ))
            }
            Err(e) => {
                let msg = format!("{}", e);
                if !msg.contains("keyspace order") {
                    return err(format!("old-order refusal message does not name the order: {}", msg));
                }
                println!("SJIS_OLD_ORDER_REJECTED_{} ({})", tag.to_uppercase(), msg);
            }
        }
    }

    // --- Charset mismatch on resume must be refused ---
    let mismatch = Session::resume(
        &d1,
        None,
        None,
        None,
        Some("alnum62".to_string()),
        0,
        None,
        None,
        None,
    );
    match mismatch {
        Ok(_) => return err("resume of an SJIS session with charset alnum62 was NOT refused"),
        Err(e) => println!("SJIS_CHARSET_MISMATCH_OK ({})", e),
    }
    Ok(())
}

/// Brute-force equivalence over small custom-table SJIS spaces:
/// the expected hit set is computed by walking every counter
/// with `trip_core::generate` and the compiled CPU matcher; the
/// backend must return exactly that set. Runs on whichever
/// backend the caller passes (CPU or GPU).
pub fn test_sjis_bruteforce(backend: &dyn ChunkBackend) -> GpuResult<()> {
    use trip_core::keyspace::{SjisSpace, SjisTables};
    use trip_core::pattern::Pattern;

    let tables = SjisTables {
        singles_first: vec![b'a', b'b'],
        singles: vec![b'a', b'b'],
        pairs: vec![[b'A', b'B'], [b'C', b'D']],
        leads: vec![b'A', b'C'],
    };
    for (digits, byte_len, lone) in [(12u32, 12usize, false), (10, 8, true)] {
        // Small interleave quantum (Phase 13b): the walk below
        // covers the whole space, so the backend must reproduce
        // the same hit SET through the interleaved segment
        // decomposition — this doubles as the gate-2 equality
        // check against the direct per-counter walk.
        let space = SjisSpace::with_tables_q(tables.clone(), byte_len, lone, 64);
        let ks = KeySpace::Sjis(space.clone());
        let scheme = if digits == 10 {
            SchemeKind::A
        } else {
            SchemeKind::B
        };
        // Scheme A's last trip position admits only 16
        // characters (.26AEIMQUYcgkosw), so the suffix pattern
        // differs per scheme.
        let srcs: [&str; 2] = if digits == 10 { ["^A", "w$"] } else { ["^A", "9$"] };
        let compiled: Vec<CompiledPattern> = srcs
            .iter()
            .map(|s| {
                Pattern::parse(s)
                    .and_then(|p| p.compile(scheme))
                    .map_err(|e| format!("pattern {}: {}", s, e))
            })
            .collect::<Result<_, _>>()?;
        let flat = FlatPatterns::from_compiled(&compiled);
        let total = space.total as u64;
        let mut expected: Vec<(u64, u32)> = Vec::new();
        for c in 0..total {
            let key = space.key_at(c).expect("counter in tiny space");
            let trip = match (scheme, generate(&key)) {
                (SchemeKind::A, Trip::SchemeA(t)) => t,
                (SchemeKind::B, Trip::SchemeB(t)) => t,
                (_, other) => {
                    return err(format!(
                        "tiny-space key {:?} classified as {:?}, expected scheme {:?}",
                        key, other, scheme
                    ))
                }
            };
            for (pi, pat) in compiled.iter().enumerate() {
                if pat.matches(trip.as_bytes()) {
                    expected.push((c, pi as u32));
                }
            }
        }
        let (mut got, reported, _dur) = match scheme {
            SchemeKind::B => backend.search_b_multi(0, total as usize, &ks, &flat, &compiled)?,
            SchemeKind::A => backend.search_a_multi(0, total as usize, &ks, &flat, &compiled)?,
        };
        if reported as usize != got.len() {
            return err(format!(
                "SJIS brute force (digits {}): backend reported {} hits, returned {}",
                digits,
                reported,
                got.len()
            ));
        }
        got.sort_unstable();
        expected.sort_unstable();
        if got != expected {
            return err(format!(
                "SJIS brute force (digits {}) mismatch: backend {} hits, brute force {} hits",
                digits,
                got.len(),
                expected.len()
            ));
        }
        println!(
            "SJIS_BRUTEFORCE_OK digits={} total={} hits={}",
            digits,
            total,
            expected.len()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Phase 16 self-test: symbol-mode sessions. Mirrors the SJIS
// suite: (1) symbol-mode resume equivalence over B ^SHU
// [0, 2M) and A ^SHU [0, 1M) (one-shot == stop-after-2 +
// resume, same hits.csv bytes, next counter and total trials);
// (2) the point-search oracles for both schemes (keys, trips
// and counters computed independently of this codebase —
// Python model + perl/passlib and hashlib/Digest::SHA routes,
// see hidden_files/phase16-vector-gen.py); (3) charset
// mismatch refusals on resume; (4) status.txt carries the
// symbols key-space record.
// ---------------------------------------------------------------------

pub fn test_session_symbols(gpu: &crate::Gpu) -> GpuResult<()> {
    test_session_symbols_impl(gpu, EngineKind::Gpu)
}

pub fn test_session_symbols_cpu(threads: usize) -> GpuResult<()> {
    let engine = crate::cpu_engine::CpuEngine::new(threads.max(1));
    test_session_symbols_impl(&engine, EngineKind::Cpu)
}

fn symbols_cfg(
    digits: u32,
    patterns: &[&str],
    end: u64,
    kind: EngineKind,
) -> SearchConfig {
    SearchConfig {
        digits,
        patterns: patterns.iter().map(|s| s.to_string()).collect(),
        charset_name: "symbols".to_string(),
        key_len: if digits == 10 { 8 } else { 12 },
        start: 0,
        end,
        chunk_size: 262_144,
        stop_after_chunks: None,
        engine: kind,
        cpu_threads: if kind == EngineKind::Cpu {
            Some(crate::cpu_engine::default_threads())
        } else {
            None
        },
    }
}

fn test_session_symbols_impl(backend: &dyn ChunkBackend, kind: EngineKind) -> GpuResult<()> {
    let root = std::env::temp_dir().join(format!(
        "trip-gpu-symbols-test-{}-{}",
        std::process::id(),
        kind.as_str()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root)?;
    let stop = AtomicBool::new(false);
    let result = (|| -> GpuResult<()> {
        for (digits, pattern, end) in
            [(12u32, "^SHU", 2_000_000u64), (10, "^SHU", 1_000_000)]
        {
            let full_dir = root.join(format!("sym{}-full", digits));
            let part_dir = root.join(format!("sym{}-part", digits));
            let mut cfg = symbols_cfg(digits, &[pattern], end, kind);
            let mut s = Session::create(&full_dir, &cfg)?;
            s.run(backend, &stop)?;
            let full_rows = read_hit_rows(&full_dir);
            let full_next = s.next_counter();
            let full_trials = s.total_trials();
            if full_next != end {
                return err(format!(
                    "symbols digits {}: one-shot run stopped at {} (expected {})",
                    digits, full_next, end
                ));
            }
            cfg.stop_after_chunks = Some(2);
            let mut s = Session::create(&part_dir, &cfg)?;
            let state = s.run(backend, &stop)?;
            if state != RunEnd::Interrupted {
                return err(format!(
                    "symbols digits {}: partial run ended {:?}, expected Interrupted",
                    digits, state
                ));
            }
            let mid_status = fs::read_to_string(part_dir.join("status.txt"))?;
            if !mid_status.contains("key_mode: symbols") {
                return err(format!(
                    "symbols digits {}: status.txt lacks the symbols key-space record",
                    digits
                ));
            }
            let mut s = Session::resume(
                &part_dir,
                None,
                None,
                None,
                None,
                cfg.chunk_size,
                None,
                Some(kind),
                cfg.cpu_threads,
            )?;
            s.run(backend, &stop)?;
            let part_rows = read_hit_rows(&part_dir);
            if part_rows != full_rows {
                return err(format!(
                    "symbols digits {}: resume hit rows differ from the one-shot run",
                    digits
                ));
            }
            if s.next_counter() != full_next || s.total_trials() != full_trials {
                return err(format!(
                    "symbols digits {}: resume counters differ (next {} vs {}, trials {} vs {})",
                    digits,
                    s.next_counter(),
                    full_next,
                    s.total_trials(),
                    full_trials
                ));
            }
            println!(
                "SYMBOLS_RESUME_EQUIV_OK digits={} hits={}",
                digits,
                full_rows.len()
            );

            // Charset mismatch on resume is refused.
            for wrong in ["alnum62", "sjis"] {
                match Session::resume(
                    &part_dir,
                    None,
                    None,
                    None,
                    Some(wrong.to_string()),
                    cfg.chunk_size,
                    None,
                    Some(kind),
                    cfg.cpu_threads,
                ) {
                    Ok(_) => {
                        return err(format!(
                            "resume of a symbols session with charset {} was NOT refused",
                            wrong
                        ))
                    }
                    Err(_) => {}
                }
            }
            println!("SYMBOLS_RESUME_REFUSAL_OK digits={}", digits);
        }

        // Point-search oracles (independent counters/trips).
        for (digits, key, trip, counter) in [
            (
                12u32,
                &b"000!cdefghij"[..],
                "lU5qYKBxWkUA",
                349_252_699_294_308_138u64,
            ),
            (10, &b"a!bcdefg"[..], "BRmEyvjVOU", 2_206_496_804_575_107),
        ] {
            let space = KeySpace::from_config("symbols", digits, key.len())
                .ok_or("symbols space")?;
            match space.key_to_counter(key) {
                Some(c) if c == counter => {}
                other => {
                    return err(format!(
                        "symbols oracle digits {}: key_to_counter({:?}) = {:?}, expected {}",
                        digits, key, other, counter
                    ))
                }
            }
            let dir = root.join(format!("sym{}-oracle", digits));
            let pat = format!("^{}$", trip);
            let mut cfg = symbols_cfg(digits, &[pat.as_str()], counter + 1, kind);
            cfg.start = counter;
            let mut s = Session::create(&dir, &cfg)?;
            s.run(backend, &stop)?;
            let csv = fs::read_to_string(dir.join("hits.csv"))?;
            let want_key = String::from_utf8_lossy(key).into_owned();
            let rows: Vec<&str> = csv.lines().skip(1).collect();
            if rows.len() != 1 || !rows[0].contains(&want_key) || !rows[0].contains(trip) {
                return err(format!(
                    "symbols oracle digits {}: expected exactly the {} hit row, got {} rows: {}",
                    digits,
                    want_key,
                    rows.len(),
                    rows.join(" | ")
                ));
            }
            println!(
                "SYMBOLS_ORACLE_OK digits={} key={} counter={}",
                digits, want_key, counter
            );
        }
        Ok(())
    })();
    let _ = fs::remove_dir_all(&root);
    result
}

/// Phase 16 gate: brute-force equality of the backend's
/// symbol-mode hit set against a direct per-counter walk over
/// a prefix of the PRODUCTION symbol spaces (the flat shape is
/// exercised end to end: mixed-radix mapping, odometer, engine
/// segments and the GPU tables). The range starts at counter 0,
/// whose keys begin with '0' — inside the scheme B reachable
/// prefix and clear of the position-0 '#'/'$' exclusion.
pub fn test_symbols_bruteforce(backend: &dyn ChunkBackend) -> GpuResult<()> {
    use trip_core::pattern::Pattern;

    for (digits, total, srcs) in [
        (12u32, 262_144u64, ["^A", "9$"]),
        (10, 131_072, ["^A", "w$"]),
    ] {
        let key_len = if digits == 10 { 8 } else { 12 };
        let ks = KeySpace::from_config("symbols", digits, key_len).ok_or("symbols space")?;
        let scheme = if digits == 10 {
            SchemeKind::A
        } else {
            SchemeKind::B
        };
        let compiled: Vec<CompiledPattern> = srcs
            .iter()
            .map(|s| {
                Pattern::parse(s)
                    .and_then(|p| p.compile(scheme))
                    .map_err(|e| format!("pattern {}: {}", s, e))
            })
            .collect::<Result<_, _>>()?;
        let flat = FlatPatterns::from_compiled(&compiled);
        let mut expected: Vec<(u64, u32)> = Vec::new();
        for c in 0..total {
            let key = ks.key_at(c).expect("counter in range");
            let trip = match (scheme, generate(&key)) {
                (SchemeKind::A, Trip::SchemeA(t)) => t,
                (SchemeKind::B, Trip::SchemeB(t)) => t,
                (_, other) => {
                    return err(format!(
                        "symbol key {:?} classified as {:?}, expected scheme {:?}",
                        key, other, scheme
                    ))
                }
            };
            for (pi, pat) in compiled.iter().enumerate() {
                if pat.matches(trip.as_bytes()) {
                    expected.push((c, pi as u32));
                }
            }
        }
        let (mut got, reported, _dur) = match scheme {
            SchemeKind::B => backend.search_b_multi(0, total as usize, &ks, &flat, &compiled)?,
            SchemeKind::A => backend.search_a_multi(0, total as usize, &ks, &flat, &compiled)?,
        };
        if reported as usize != got.len() {
            return err(format!(
                "symbols brute force (digits {}): backend reported {} hits, returned {}",
                digits,
                reported,
                got.len()
            ));
        }
        got.sort_unstable();
        expected.sort_unstable();
        if got != expected {
            return err(format!(
                "symbols brute force (digits {}) mismatch: backend {} hits, brute force {} hits",
                digits,
                got.len(),
                expected.len()
            ));
        }
        println!(
            "SYMBOLS_BRUTEFORCE_OK digits={} total={} hits={}",
            digits,
            total,
            expected.len()
        );
    }
    Ok(())
}
