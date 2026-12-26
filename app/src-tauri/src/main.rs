// Prevents an extra console window on Windows in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Tauri 2 backend for the GPU trip search GUI (Phase 4b).
//!
//! This crate is a thin shell: pattern validation goes through
//! `trip_core::pattern`, and searching runs the Phase 4a session
//! engine (`trip_gpu::session`) on a background thread. No search
//! logic is duplicated here.
//!
//! Commands:
//! - `validate_patterns(patterns, digits)` -> per-pattern reports
//! - `start_search(req)` / `resume_search(session_dir)` -> spawn a
//!   worker thread; progress is pushed via `progress` events
//!   (throttled to ~1 s), hits via `hit` events, and the end of a
//!   run via one `finished` event.
//! - `stop_search()` -> graceful stop (finish chunk, checkpoint).
//! - `get_session_info(session_dir)` -> saved config + progress +
//!   recorded hits of an existing session (resume flow).
//!
//! Headless check: `trip-search-app --headless-oracle` runs the
//! same job functions the commands use (no window), records the
//! known ^SHUN hits for both schemes into fresh session dirs, and
//! exits 0/1. Used for build verification without a desktop.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager, State};
use trip_core::pattern::{Pattern, PatternError, SchemeKind};
use trip_gpu::session::{
    session_info, HitRecord, Progress, RunEnd, SearchConfig, Session, CHARSET_NAME,
};
use trip_gpu::Gpu;

// ---------------------------------------------------------------------
// DTOs
// ---------------------------------------------------------------------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PatternReport {
    source: String,
    ok: bool,
    error: Option<String>,
    preview: Option<String>,
    warnings: Vec<String>,
    expected_trials: Option<f64>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct ProgressDto {
    state: String,
    next_counter: u64,
    total_trials: u64,
    total_hits: u64,
    instant_speed: f64,
    avg_speed: f64,
    peak_speed: f64,
    elapsed_secs: f64,
    eta_secs: Option<f64>,
    /// Fraction of [start, end) covered; None when no end is set.
    progress_ratio: Option<f64>,
    /// next_counter / 62^key_len (whole key space), for the
    /// progress bar when no explicit end is configured.
    key_space_ratio: f64,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
struct HitDto {
    counter: u64,
    key: String,
    trip: String,
    pattern: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct FinishedDto {
    /// "completed" | "interrupted" | "error"
    state: String,
    error: Option<String>,
    total_trials: u64,
    total_hits: u64,
    next_counter: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SessionInfoDto {
    board: String,
    scheme: String,
    digits: u32,
    patterns: Vec<String>,
    previews: Vec<String>,
    charset: String,
    key_length: usize,
    start_counter: u64,
    end_counter: Option<u64>,
    next_counter: u64,
    total_trials: u64,
    total_hits: u64,
    elapsed_secs: f64,
    state: String,
    resumable: bool,
    hits: Vec<HitDto>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartRequest {
    digits: u32,
    patterns: Vec<String>,
    session_dir: String,
    max_trials: Option<u64>,
    end_counter: Option<u64>,
}

fn hit_dto(h: &HitRecord) -> HitDto {
    HitDto {
        counter: h.counter,
        key: h.key.clone(),
        trip: h.trip.clone(),
        pattern: h.pattern.clone(),
    }
}

fn progress_dto(p: &Progress, key_len: usize) -> ProgressDto {
    let space = 62f64.powi(key_len as i32);
    ProgressDto {
        state: p.state.clone(),
        next_counter: p.next_counter,
        total_trials: p.total_trials,
        total_hits: p.total_hits,
        instant_speed: p.instant_speed,
        avg_speed: p.avg_speed,
        peak_speed: p.peak_speed,
        elapsed_secs: p.elapsed_secs,
        eta_secs: p.eta_secs,
        progress_ratio: p.progress_ratio,
        key_space_ratio: (p.next_counter as f64 / space).clamp(0.0, 1.0),
    }
}

// ---------------------------------------------------------------------
// Pattern validation (trip-core does the work; errors are localised)
// ---------------------------------------------------------------------

fn scheme_of(digits: u32) -> Result<SchemeKind, String> {
    match digits {
        10 => Ok(SchemeKind::A),
        12 => Ok(SchemeKind::B),
        other => Err(format!("桁数は 10 または 12 を指定してください（{}）", other)),
    }
}

fn localise_error(e: &PatternError) -> String {
    match e {
        PatternError::EmptyPattern => "パターンが空です".to_string(),
        PatternError::UnclosedClass { .. } => {
            "文字クラス '[' が閉じられていません".to_string()
        }
        PatternError::EmptyClass { .. } => "文字クラスが空です".to_string(),
        PatternError::InvalidChar { ch, .. } => format!(
            "使用できない文字 '{}' が含まれています（使える文字: ./0-9A-Za-z）",
            ch
        ),
        PatternError::MisplacedAnchor { ch, .. } => {
            if *ch == '^' {
                "'^' はパターンの先頭にのみ置けます".to_string()
            } else {
                "'$' はパターンの末尾にのみ置けます".to_string()
            }
        }
        PatternError::TooLong { len, trip_len } => format!(
            "パターン長 {} がトリップ長 {} を超えています",
            len, trip_len
        ),
        PatternError::BothAnchorsLengthMismatch { len, trip_len } => format!(
            "両端アンカー（^...$）のパターン長 {} はトリップ長 {} と一致が必要です",
            len, trip_len
        ),
        PatternError::UnreachableLastPosition { .. } => {
            "到達可能性なし: 10桁トリップの末尾（10文字目）は .26AEIMQUYcgkosw の16文字のみです"
                .to_string()
        }
    }
}

fn localise_warning(w: &str) -> String {
    if w.contains("placements") {
        "警告: 一部の配置では末尾（10文字目）の文字制限により一致しません".to_string()
    } else if w.contains("position 10") {
        "警告: 末尾（10文字目）は .26AEIMQUYcgkosw の一部しか現れません".to_string()
    } else {
        w.to_string()
    }
}

#[tauri::command]
fn validate_patterns(patterns: Vec<String>, digits: u32) -> Vec<PatternReport> {
    let scheme = match scheme_of(digits) {
        Ok(s) => s,
        Err(msg) => {
            return patterns
                .into_iter()
                .map(|source| PatternReport {
                    source,
                    ok: false,
                    error: Some(msg.clone()),
                    preview: None,
                    warnings: Vec::new(),
                    expected_trials: None,
                })
                .collect()
        }
    };
    patterns
        .into_iter()
        .map(|source| {
            let parsed = Pattern::parse(&source).and_then(|p| p.compile(scheme));
            match parsed {
                Ok(c) => PatternReport {
                    preview: Some(c.preview()),
                    warnings: c.warnings.iter().map(|w| localise_warning(w)).collect(),
                    expected_trials: Some(c.expected_trials()),
                    source,
                    ok: true,
                    error: None,
                },
                Err(e) => PatternReport {
                    source,
                    ok: false,
                    error: Some(localise_error(&e)),
                    preview: None,
                    warnings: Vec::new(),
                    expected_trials: None,
                },
            }
        })
        .collect()
}

// ---------------------------------------------------------------------
// Search job plumbing (shared by the Tauri commands and the
// headless oracle check)
// ---------------------------------------------------------------------

struct EngineSlot {
    gpu: Option<Gpu>,
    stop: Option<Arc<AtomicBool>>,
    running: bool,
}

struct AppState(Mutex<EngineSlot>);

enum JobKind {
    Fresh(SearchConfig, PathBuf),
    Resume(PathBuf),
}

/// Wire a session's callbacks to progress/hit sinks, converting to
/// DTOs. Progress is throttled to about one event per second
/// (except the final snapshot, which Session emits at run end and
/// we always forward).
fn wire_callbacks(
    session: &mut Session,
    key_len: usize,
    mut on_progress: impl FnMut(&ProgressDto) + Send + 'static,
    mut on_hit: impl FnMut(&HitDto) + Send + 'static,
) {
    let last: Mutex<Option<Instant>> = Mutex::new(None);
    session.set_progress_callback(Box::new(move |p: &Progress| {
        let terminal = p.state == "completed" || p.state == "interrupted";
        let mut last = last.lock().unwrap();
        let due = match *last {
            None => true,
            Some(t) => t.elapsed().as_secs_f64() >= 1.0,
        };
        if terminal || due {
            *last = Some(Instant::now());
            on_progress(&progress_dto(p, key_len));
        }
    }));
    session.set_hit_callback(Box::new(move |h: &HitRecord| {
        on_hit(&hit_dto(h));
    }));
}

/// Run one job against `gpu` and report the outcome. All engine
/// errors are returned as `FinishedDto` with state "error" instead
/// of propagating, so the UI always reaches a visible end state.
fn run_job(
    gpu: &Gpu,
    kind: JobKind,
    stop: &AtomicBool,
    on_progress: impl FnMut(&ProgressDto) + Send + 'static,
    on_hit: impl FnMut(&HitDto) + Send + 'static,
) -> FinishedDto {
    let fail = |e: Box<dyn std::error::Error>| FinishedDto {
        state: "error".to_string(),
        error: Some(e.to_string()),
        total_trials: 0,
        total_hits: 0,
        next_counter: 0,
    };
    let mut session = match kind {
        JobKind::Fresh(cfg, dir) => match Session::create(&dir, &cfg) {
            Ok(s) => s,
            Err(e) => return fail(e),
        },
        JobKind::Resume(dir) => match Session::resume(&dir, None, None, None, None, 0, None) {
            Ok(s) => s,
            Err(e) => return fail(e),
        },
    };
    session.verbose = false;
    let key_len = session_info_key_len(&session);
    wire_callbacks(&mut session, key_len, on_progress, on_hit);
    match session.run(gpu, stop) {
        Ok(end) => FinishedDto {
            state: match end {
                RunEnd::Completed => "completed",
                RunEnd::Interrupted => "interrupted",
            }
            .to_string(),
            error: None,
            total_trials: session.total_trials(),
            total_hits: session.total_hits(),
            next_counter: session.next_counter(),
        },
        Err(e) => FinishedDto {
            state: "error".to_string(),
            error: Some(e.to_string()),
            total_trials: session.total_trials(),
            total_hits: session.total_hits(),
            next_counter: session.next_counter(),
        },
    }
}

fn session_info_key_len(session: &Session) -> usize {
    // Key length is determined by the session's scheme config:
    // scheme A sessions are always 8 (engine-enforced), scheme B
    // defaults to 12. The DTO only needs it for the key-space
    // ratio; read it back from the session directory's status.
    let info = session_info(session.dir());
    match info {
        Ok(i) => i.key_length,
        Err(_) => 12,
    }
}

/// Spawn the worker thread for a job; emits `progress`, `hit` and
/// finally `finished` events. Returns an error string synchronously
/// if a job is already running.
fn spawn_job(app: AppHandle, state: &State<'_, AppState>, kind: JobKind) -> Result<(), String> {
    let stop = Arc::new(AtomicBool::new(false));
    {
        let mut slot = state.0.lock().unwrap();
        if slot.running {
            return Err("すでに検索が実行中です".to_string());
        }
        slot.running = true;
        slot.stop = Some(stop.clone());
    }
    let app2 = app.clone();
    std::thread::spawn(move || {
        let gpu = {
            let st = app2.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.gpu.take()
        };
        let gpu = match gpu {
            Some(g) => Some(g),
            None => match Gpu::new() {
                Ok((g, _name)) => Some(g),
                Err(e) => {
                    let dto = FinishedDto {
                        state: "error".to_string(),
                        error: Some(format!("GPU (OpenCL) の初期化に失敗しました: {}", e)),
                        total_trials: 0,
                        total_hits: 0,
                        next_counter: 0,
                    };
                    let st = app2.state::<AppState>();
                    {
                        let mut slot = st.0.lock().unwrap();
                        slot.running = false;
                        slot.stop = None;
                    }
                    let _ = app2.emit("finished", dto);
                    return;
                }
            },
        };
        let gpu = gpu.unwrap();
        let app_p = app2.clone();
        let app_h = app2.clone();
        let finished = run_job(
            &gpu,
            kind,
            &stop,
            move |p| {
                let _ = app_p.emit("progress", p.clone());
            },
            move |h| {
                let _ = app_h.emit("hit", h.clone());
            },
        );
        {
            let st = app2.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.gpu = Some(gpu);
            slot.running = false;
            slot.stop = None;
        }
        let _ = app2.emit("finished", finished);
    });
    Ok(())
}

#[tauri::command]
fn start_search(app: AppHandle, state: State<'_, AppState>, req: StartRequest) -> Result<(), String> {
    scheme_of(req.digits)?;
    if req.patterns.is_empty() {
        return Err("パターンを1件以上入力してください".to_string());
    }
    if req.session_dir.trim().is_empty() {
        return Err("セッションフォルダを指定してください".to_string());
    }
    let key_len = if req.digits == 10 { 8 } else { 12 };
    let end = match (req.end_counter, req.max_trials) {
        (Some(e), _) => e,
        (None, Some(m)) => m, // start is always 0 for a fresh GUI search
        (None, None) => u64::MAX,
    };
    let cfg = SearchConfig {
        digits: req.digits,
        patterns: req.patterns,
        charset_name: CHARSET_NAME.to_string(),
        key_len,
        start: 0,
        end,
        chunk_size: 0,
        stop_after_chunks: None,
    };
    spawn_job(app, &state, JobKind::Fresh(cfg, PathBuf::from(req.session_dir)))
}

#[tauri::command]
fn resume_search(app: AppHandle, state: State<'_, AppState>, session_dir: String) -> Result<(), String> {
    // Fail fast (and inline in the UI) on a bad session directory or
    // a config problem the engine's resume validation would reject.
    session_info(Path::new(&session_dir)).map_err(|e| e.to_string())?;
    spawn_job(app, &state, JobKind::Resume(PathBuf::from(session_dir)))
}

#[tauri::command]
fn stop_search(state: State<'_, AppState>) -> bool {
    let slot = state.0.lock().unwrap();
    if let Some(stop) = &slot.stop {
        stop.store(true, Ordering::Relaxed);
        true
    } else {
        false
    }
}

#[tauri::command]
fn get_session_info(session_dir: String) -> Result<SessionInfoDto, String> {
    let dir = Path::new(&session_dir);
    let info = session_info(dir).map_err(|e| e.to_string())?;
    let hits = trip_gpu::session::read_hits(dir, info.key_length)
        .map_err(|e| e.to_string())?
        .iter()
        .map(hit_dto)
        .collect();
    Ok(SessionInfoDto {
        board: info.board,
        scheme: info.scheme,
        digits: info.digits,
        patterns: info.patterns,
        previews: info.previews,
        charset: info.charset,
        key_length: info.key_length,
        start_counter: info.start_counter,
        end_counter: info.end_counter,
        next_counter: info.next_counter,
        total_trials: info.total_trials,
        total_hits: info.total_hits,
        elapsed_secs: info.elapsed_secs,
        state: info.state,
        resumable: info.resumable,
        hits,
    })
}

// ---------------------------------------------------------------------
// Headless oracle check (no window): proves the app's own job code
// path records the known ^SHUN hits for both schemes.
// ---------------------------------------------------------------------

fn headless_oracle() -> i32 {
    let (gpu, name) = match Gpu::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("HEADLESS_FAIL gpu init: {}", e);
            return 1;
        }
    };
    println!("HEADLESS_DEVICE {}", name);
    let cases: [(u32, u64, &str, &str, u64); 2] = [
        (12, 30_000_000, "00000001zNaM", "SHUNbIPDjvYW", 29_405_010),
        (10, 8_000_000, "0000U4Ot", "SHUNTRrymI", 7_166_759),
    ];
    for (digits, end, want_key, want_trip, want_counter) in cases {
        let dir = std::env::temp_dir().join(format!("trip-gui-oracle-{}", digits));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = SearchConfig {
            digits,
            patterns: vec!["^SHUN".to_string()],
            charset_name: CHARSET_NAME.to_string(),
            key_len: if digits == 10 { 8 } else { 12 },
            start: 0,
            end,
            chunk_size: 0,
            stop_after_chunks: None,
        };
        let stop = AtomicBool::new(false);
        let seen: Arc<Mutex<Vec<HitDto>>> = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let finished = run_job(
            &gpu,
            JobKind::Fresh(cfg, dir.clone()),
            &stop,
            move |p| {
                println!(
                    "HEADLESS_PROGRESS digits={} next={} trials={} hits={} avg={:.0}",
                    digits, p.next_counter, p.total_trials, p.total_hits, p.avg_speed
                );
            },
            move |h| {
                println!("HEADLESS_HIT counter={} key=#{} trip={}", h.counter, h.key, h.trip);
                seen2.lock().unwrap().push(h.clone());
            },
        );
        if finished.state != "completed" {
            eprintln!("HEADLESS_FAIL digits={} finished={:?} error={:?}", digits, finished.state, finished.error);
            return 1;
        }
        let hits = seen.lock().unwrap();
        let found = hits
            .iter()
            .any(|h| h.counter == want_counter && h.key == want_key && h.trip == want_trip);
        if !found {
            eprintln!(
                "HEADLESS_FAIL digits={} expected hit counter={} key={} trip={} not in {:?}",
                digits, want_counter, want_key, want_trip, *hits
            );
            return 1;
        }
        // The durable record must agree: session_info + hits.csv.
        let info = match session_info(&dir) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("HEADLESS_FAIL digits={} session_info: {}", digits, e);
                return 1;
            }
        };
        let disk_hits = trip_gpu::session::read_hits(&dir, info.key_length).unwrap_or_default();
        let on_disk = disk_hits
            .iter()
            .any(|h| h.counter == want_counter && h.key == want_key && h.trip == want_trip);
        if !on_disk {
            eprintln!("HEADLESS_FAIL digits={} hit not recovered from hits.csv", digits);
            return 1;
        }
        println!(
            "HEADLESS_ORACLE_OK digits={} counter={} key=#{} trip=◆{} trials={}",
            digits, want_counter, want_key, want_trip, finished.total_trials
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
    println!("HEADLESS_ORACLE_ALL_OK");
    0
}

// ---------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "--headless-oracle" {
        std::process::exit(headless_oracle());
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState(Mutex::new(EngineSlot {
            gpu: None,
            stop: None,
            running: false,
        })))
        .invoke_handler(tauri::generate_handler![
            validate_patterns,
            start_search,
            resume_search,
            stop_search,
            get_session_info
        ])
        .run(tauri::generate_context!())
        .expect("error while running the trip search app");
}
