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
//! - `start_search(req)` / `resume_search(session_dir, engine,
//!   threads)` -> spawn a worker thread; progress is pushed via
//!   `progress` events (throttled to ~1 s), hits via `hit`
//!   events, and the end of a run via one `finished` event.
//! - `stop_search()` -> graceful stop (finish chunk, checkpoint).
//! - `get_session_info(session_dir)` -> saved config + progress +
//!   recorded hits of an existing session (resume flow).
//! - `archive_session(session_dir, stamp)` -> move an existing
//!   session into `<dir>/_archive/<stamp>/` (Phase 20), freeing
//!   the folder for a fresh start. `start_search` reports an
//!   occupied folder synchronously with a `SESSION_EXISTS`-tagged
//!   error so the UI can offer that choice.
//! - `start_benchmark(threads)` / `stop_benchmark()` -> GPU and
//!   CPU benchmark (Phase 9/11).
//!
//! Phase 11: searches run on the OpenCL GPU or the native CPU
//! engine (`trip_gpu::cpu_engine`), chosen per search in the
//! UI; the engine is recorded in the session and enforced on
//! resume (see `trip_gpu::session`).
//!
//! Headless checks: `trip-search-app --headless-oracle` runs the
//! same job functions the commands use (no window), records the
//! known ^SHUN hits for both schemes into fresh session dirs, and
//! exits 0/1. `--headless-cpu` does the same for the CPU engine
//! plus resume equivalence and the engine-mismatch refusal.
//! Used for build verification without a desktop.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager, State};
use trip_core::pattern::{Pattern, PatternError, SchemeKind};
use trip_gpu::bench::{
    cpu_bench_chunk, gpu_bench_chunk, run_benchmark, BenchResult, BENCH_CAP, BENCH_TARGET,
};
use trip_gpu::cpu_engine::CpuEngine;
use trip_core::keyspace::KeySpace;
use trip_gpu::session::{
    cpu_default_chunk, session_info, ChunkBackend, EngineKind, HitRecord, Progress, RunEnd,
    SearchConfig, Session, CHARSET_NAME,
};
use trip_gpu::Gpu;

/// CPU thread count used when the UI does not specify one
/// (Phase 11 default: 8 of 16 logical cores on the target
/// machine — ~90% of the 16-thread scheme A rate per the
/// Phase 10 sweep, and a conservative sustained load while
/// ykdesk is under WHEA observation).
const DEFAULT_CPU_THREADS: usize = 8;

/// Tag prefix of the error `start_search` returns when the
/// chosen folder already contains a session (Phase 20). The
/// frontend matches on this prefix and offers to archive the old
/// session instead of showing the raw message.
const SESSION_EXISTS_TAG: &str = "SESSION_EXISTS";

fn parse_engine(s: &str) -> Result<EngineKind, String> {
    EngineKind::parse(s)
        .ok_or_else(|| format!("エンジン指定 '{}' が不正です（gpu / cpu）", s))
}

fn clamp_threads(t: Option<usize>) -> usize {
    t.unwrap_or(DEFAULT_CPU_THREADS).clamp(1, 64)
}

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
    /// next_counter / key-space total (62^key_len, or the SJIS
    /// space total as f64), for the progress bar when no
    /// explicit end is configured.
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
    /// Engine recorded in the session (Phase 11); null for
    /// legacy sessions written before the record existed.
    engine: Option<String>,
    cpu_threads: Option<usize>,
    /// Total key-space size, decimal string (Phase 13).
    space_total: String,
    hits: Vec<HitDto>,
}

/// Key-space summary for the UI's key-settings card (Phase 13).
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SpaceInfoDto {
    /// Enumerated byte length (fixed per scheme in SJIS mode).
    byte_length: usize,
    /// Character-count range across shapes (SJIS) or the fixed
    /// key length (alnum62).
    char_min: usize,
    char_max: usize,
    /// Number of shapes (1 for alnum62).
    shapes: usize,
    /// Total space size as a decimal string (u128; the SJIS B
    /// total exceeds u64).
    total: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct BenchProgressDto {
    /// "gpu" | "cpu"
    engine: String,
    /// Display label: the OpenCL device name, or the CPU
    /// thread label.
    label: String,
    digits: u32,
    counters: u64,
    elapsed_secs: f64,
    rate: f64,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct BenchResultDto {
    engine: String,
    label: String,
    digits: u32,
    counters: u64,
    elapsed_secs: f64,
    avg_speed: f64,
    hits: u32,
    cancelled: bool,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct BenchFinishedDto {
    results: Vec<BenchResultDto>,
    cancelled: bool,
    error: Option<String>,
}

fn bench_result_dto(engine: &str, label: &str, r: &BenchResult) -> BenchResultDto {
    BenchResultDto {
        engine: engine.to_string(),
        label: label.to_string(),
        digits: r.digits,
        counters: r.counters,
        elapsed_secs: r.elapsed_secs,
        avg_speed: r.trips_per_sec(),
        hits: r.hits,
        cancelled: r.cancelled,
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartRequest {
    digits: u32,
    patterns: Vec<String>,
    session_dir: String,
    max_trials: Option<u64>,
    end_counter: Option<u64>,
    /// "gpu" | "cpu" (Phase 11).
    engine: String,
    /// CPU worker count when engine == "cpu".
    threads: Option<usize>,
    /// Key mode (Phase 13/16): "alnum62" | "sjis" | "symbols". Absent = alnum62.
    #[serde(default = "default_charset")]
    charset: String,
}

fn default_charset() -> String {
    "alnum62".to_string()
}

fn hit_dto(h: &HitRecord) -> HitDto {
    HitDto {
        counter: h.counter,
        key: h.key.clone(),
        trip: h.trip.clone(),
        pattern: h.pattern.clone(),
    }
}

fn progress_dto(p: &Progress, space_total: f64) -> ProgressDto {
    let space = space_total;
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

// Phase 19 (F2): commands that validate, read session files or
// set up a job are `async` so Tauri runs them off the UI/main
// thread; the blocking file I/O in get_session_info /
// resume_search runs inside spawn_blocking.
#[tauri::command]
async fn validate_patterns(patterns: Vec<String>, digits: u32) -> Vec<PatternReport> {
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
    bench_stop: Option<Arc<AtomicBool>>,
    device_name: Option<String>,
    running: bool,
}

struct AppState(Mutex<EngineSlot>);

enum JobKind {
    Fresh(SearchConfig, PathBuf),
    /// Directory, engine to resume under, CPU threads (Cpu only).
    Resume(PathBuf, EngineKind, Option<usize>),
}

fn kind_engine(kind: &JobKind) -> EngineKind {
    match kind {
        JobKind::Fresh(cfg, _) => cfg.engine,
        JobKind::Resume(_, e, _) => *e,
    }
}

/// Wire a session's callbacks to progress/hit sinks, converting to
/// DTOs. Progress is throttled to about one event per second
/// (except the final snapshot, which Session emits at run end and
/// we always forward).
fn wire_callbacks(
    session: &mut Session,
    space_total: f64,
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
            on_progress(&progress_dto(p, space_total));
        }
    }));
    session.set_hit_callback(Box::new(move |h: &HitRecord| {
        on_hit(&hit_dto(h));
    }));
}

/// Run one job against `backend` (GPU or CPU engine) and report
/// the outcome. All engine errors are returned as `FinishedDto`
/// with state "error" instead of propagating, so the UI always
/// reaches a visible end state.
fn run_job(
    backend: &dyn ChunkBackend,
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
        JobKind::Resume(dir, engine, threads) => {
            // CPU resumes use the CPU session chunk default for
            // the session's own scheme (the GPU default chunk
            // would make checkpoints minutes apart at CPU
            // speeds); GPU resumes keep the session default.
            let chunk_size = if engine == EngineKind::Cpu {
                session_info(&dir)
                    .map(|i| cpu_default_chunk(i.digits))
                    .unwrap_or(0)
            } else {
                0
            };
            match Session::resume(
                &dir,
                None,
                None,
                None,
                None,
                chunk_size,
                None,
                Some(engine),
                threads,
            ) {
                Ok(s) => s,
                Err(e) => return fail(e),
            }
        }
    };
    session.verbose = false;
    let space_total = session_space_total(&session);
    wire_callbacks(&mut session, space_total, on_progress, on_hit);
    match session.run(backend, stop) {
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

fn session_space_total(session: &Session) -> f64 {
    // The key-space total for the progress ratio, read back from
    // the session directory (Phase 13: SessionInfo carries it as
    // a decimal string — the SJIS totals exceed u64). Falls back
    // to 62^12 if the info cannot be read.
    match session_info(session.dir()) {
        Ok(i) => i.space_total.parse::<f64>().unwrap_or(62f64.powi(12)),
        Err(_) => 62f64.powi(12),
    }
}

/// Run a job on the worker thread with its progress/hit events
/// wired to the UI, and return the final report.
fn execute_job(
    app: &AppHandle,
    backend: &dyn ChunkBackend,
    kind: JobKind,
    stop: &AtomicBool,
) -> FinishedDto {
    let app_p = app.clone();
    let app_h = app.clone();
    run_job(
        backend,
        kind,
        stop,
        move |p| {
            let _ = app_p.emit("progress", p.clone());
        },
        move |h| {
            let _ = app_h.emit("hit", h.clone());
        },
    )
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
        let clear_slot = |app: &AppHandle| {
            let st = app.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.running = false;
            slot.stop = None;
        };
        // CPU engine: constructed per job, no shared handle.
        if kind_engine(&kind) == EngineKind::Cpu {
            let threads = clamp_threads(match &kind {
                JobKind::Fresh(cfg, _) => cfg.cpu_threads,
                JobKind::Resume(_, _, t) => *t,
            });
            let cpu = CpuEngine::new(threads);
            let finished = execute_job(&app2, &cpu, kind, &stop);
            clear_slot(&app2);
            let _ = app2.emit("finished", finished);
            return;
        }
        let gpu = {
            let st = app2.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.gpu.take()
        };
        let gpu = match gpu {
            Some(g) => Some(g),
            None => match Gpu::new() {
                Ok((g, name)) => {
                    let st = app2.state::<AppState>();
                    st.0.lock().unwrap().device_name = Some(name);
                    Some(g)
                }
                Err(e) => {
                    let dto = FinishedDto {
                        state: "error".to_string(),
                        error: Some(format!("GPU (OpenCL) の初期化に失敗しました: {}", e)),
                        total_trials: 0,
                        total_hits: 0,
                        next_counter: 0,
                    };
                    clear_slot(&app2);
                    let _ = app2.emit("finished", dto);
                    return;
                }
            },
        };
        let gpu = gpu.unwrap();
        let finished = execute_job(&app2, &gpu, kind, &stop);
        {
            let st = app2.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.gpu = Some(gpu);
        }
        clear_slot(&app2);
        let _ = app2.emit("finished", finished);
    });
    Ok(())
}

/// Spawn the benchmark worker: GPU scheme B (12桁) then A
/// (10桁), then the same pair on the CPU engine at the
/// selected thread count (Phase 11), ~3 s of kernel/engine
/// time each, emitting `bench_progress` per chunk and one
/// final `bench_finished`. Shares the single job slot with
/// search, so the two can never run at once. The benchmark
/// writes no session files.
fn spawn_bench(app: AppHandle, state: &State<'_, AppState>, threads: usize) -> Result<(), String> {
    let stop = Arc::new(AtomicBool::new(false));
    {
        let mut slot = state.0.lock().unwrap();
        if slot.running {
            return Err("すでに検索またはベンチマークが実行中です".to_string());
        }
        slot.running = true;
        slot.bench_stop = Some(stop.clone());
    }
    let app2 = app.clone();
    std::thread::spawn(move || {
        let finish = |app: &AppHandle, dto: BenchFinishedDto| {
            let _ = app.emit("bench_finished", dto);
        };
        let clear_slot = |app: &AppHandle| {
            let st = app.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.running = false;
            slot.bench_stop = None;
        };
        let (gpu, device) = {
            let st = app2.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            match slot.gpu.take() {
                Some(g) => (Some(g), slot.device_name.clone().unwrap_or_default()),
                None => (None, String::new()),
            }
        };
        let (gpu, device) = match gpu {
            Some(g) => (g, device),
            None => match Gpu::new() {
                Ok((g, name)) => {
                    let st = app2.state::<AppState>();
                    st.0.lock().unwrap().device_name = Some(name.clone());
                    (g, name)
                }
                Err(e) => {
                    clear_slot(&app2);
                    finish(
                        &app2,
                        BenchFinishedDto {
                            results: Vec::new(),
                            cancelled: false,
                            error: Some(format!(
                                "GPU (OpenCL) の初期化に失敗しました: {}",
                                e
                            )),
                        },
                    );
                    return;
                }
            },
        };
        let cpu = CpuEngine::new(threads);
        let cpu_label = format!("CPU（{}スレッド）", threads);
        // (engine, label, backend, chunk) in measurement order:
        // GPU B, GPU A, CPU B, CPU A.
        let plan: [(&str, &str, &dyn ChunkBackend, usize); 4] = [
            ("gpu", device.as_str(), &gpu, gpu_bench_chunk(12)),
            ("gpu", device.as_str(), &gpu, gpu_bench_chunk(10)),
            ("cpu", cpu_label.as_str(), &cpu, cpu_bench_chunk(12)),
            ("cpu", cpu_label.as_str(), &cpu, cpu_bench_chunk(10)),
        ];
        let digits_plan = [12u32, 10, 12, 10];
        let mut results: Vec<BenchResultDto> = Vec::new();
        let mut cancelled = false;
        let mut error: Option<String> = None;
        for (i, (engine, label, backend, chunk)) in plan.into_iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let digits = digits_plan[i];
            let app_p = app2.clone();
            let eng = engine.to_string();
            let lab = label.to_string();
            let r = run_benchmark(
                backend,
                digits,
                chunk,
                BENCH_TARGET,
                BENCH_CAP,
                &stop,
                move |p| {
                    let _ = app_p.emit(
                        "bench_progress",
                        BenchProgressDto {
                            engine: eng.clone(),
                            label: lab.clone(),
                            digits: p.digits,
                            counters: p.counters,
                            elapsed_secs: p.elapsed_secs,
                            rate: p.rate,
                        },
                    );
                },
            );
            match r {
                Ok(res) => {
                    if res.cancelled {
                        cancelled = true;
                    }
                    results.push(bench_result_dto(engine, label, &res));
                    if cancelled {
                        break;
                    }
                }
                Err(e) => {
                    error = Some(format!("ベンチマークに失敗しました: {}", e));
                    break;
                }
            }
        }
        {
            let st = app2.state::<AppState>();
            let mut slot = st.0.lock().unwrap();
            slot.gpu = Some(gpu);
        }
        clear_slot(&app2);
        finish(
            &app2,
            BenchFinishedDto {
                results,
                cancelled,
                error,
            },
        );
    });
    Ok(())
}

#[tauri::command]
fn start_benchmark(
    app: AppHandle,
    state: State<'_, AppState>,
    threads: Option<usize>,
) -> Result<(), String> {
    spawn_bench(app, &state, clamp_threads(threads))
}

#[tauri::command]
fn stop_benchmark(state: State<'_, AppState>) -> bool {
    let slot = state.0.lock().unwrap();
    if let Some(stop) = &slot.bench_stop {
        stop.store(true, Ordering::Relaxed);
        true
    } else {
        false
    }
}

#[tauri::command]
async fn start_search(
    app: AppHandle,
    state: State<'_, AppState>,
    req: StartRequest,
) -> Result<(), String> {
    scheme_of(req.digits)?;
    let engine = parse_engine(&req.engine)?;
    if req.patterns.is_empty() {
        return Err("パターンを1件以上入力してください".to_string());
    }
    if req.session_dir.trim().is_empty() {
        return Err("セッションフォルダを指定してください".to_string());
    }
    // Phase 20: an occupied folder is a UI decision now, not a
    // raw engine error surfacing after the job spawns. Report it
    // synchronously with a tagged message so the frontend can
    // offer to archive the old session and retry; Session::create
    // keeps the same check as a backstop (and the CLI keeps the
    // old behaviour).
    if Path::new(&req.session_dir).join("session.csv").exists() {
        return Err(format!(
            "{}: このフォルダには既存のセッションがあります",
            SESSION_EXISTS_TAG
        ));
    }
    if req.charset != "alnum62" && req.charset != "sjis" && req.charset != "symbols" {
        return Err(format!(
            "文字種 '{}' は未対応です（alnum62 / sjis / symbols のいずれかを指定してください）",
            req.charset
        ));
    }
    let key_len = if req.digits == 10 { 8 } else { 12 };
    let end = match (req.end_counter, req.max_trials) {
        (Some(e), _) => e,
        (None, Some(m)) => m, // start is always 0 for a fresh GUI search
        (None, None) => u64::MAX,
    };
    let threads = clamp_threads(req.threads);
    let cfg = SearchConfig {
        digits: req.digits,
        patterns: req.patterns,
        charset_name: req.charset.clone(),
        key_len,
        start: 0,
        end,
        chunk_size: if engine == EngineKind::Cpu {
            cpu_default_chunk(req.digits)
        } else {
            0
        },
        stop_after_chunks: None,
        engine,
        cpu_threads: if engine == EngineKind::Cpu {
            Some(threads)
        } else {
            None
        },
    };
    spawn_job(app, &state, JobKind::Fresh(cfg, PathBuf::from(req.session_dir)))
}

#[tauri::command]
async fn resume_search(
    app: AppHandle,
    state: State<'_, AppState>,
    session_dir: String,
    engine: String,
    threads: Option<usize>,
) -> Result<(), String> {
    let engine = parse_engine(&engine)?;
    // Fail fast (and inline in the UI) on a bad session directory or
    // a config problem the engine's resume validation would reject.
    // The probe reads session files (blocking I/O), so it runs on
    // the blocking pool (Phase 19, F2).
    let probe_dir = PathBuf::from(&session_dir);
    // The error is mapped to String inside the closure:
    // session_info's Box<dyn Error> is not Send, so it cannot
    // cross the spawn_blocking boundary as-is.
    let info = tauri::async_runtime::spawn_blocking(move || {
        session_info(&probe_dir).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    if let Some(rec) = &info.engine {
        if rec != engine.as_str() {
            return Err(format!(
                "このセッションは {} エンジンで作成されています。検索エンジンを {} に切り替えてから再開してください",
                rec.to_uppercase(),
                rec.to_uppercase()
            ));
        }
    }
    spawn_job(
        app,
        &state,
        JobKind::Resume(
            PathBuf::from(session_dir),
            engine,
            Some(clamp_threads(threads)),
        ),
    )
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
async fn get_session_info(session_dir: String) -> Result<SessionInfoDto, String> {
    // Reading status.txt / hits.csv is blocking file I/O (and the
    // folder may live in a sync tree); keep it off the UI thread
    // and off the async runtime's worker threads (Phase 19, F2).
    tauri::async_runtime::spawn_blocking(move || session_info_dto(&session_dir))
        .await
        .map_err(|e| e.to_string())?
}

/// Phase 23: the header's device label. Returns the name of the
/// OpenCL device the engine selects — the same string the
/// benchmark panel shows — or `None` when no device answers.
/// Fast path: a search/benchmark already initialised the GPU and
/// recorded the name in the slot. Otherwise enumerate only (no
/// context or kernel build) via `trip_gpu::default_device_name`,
/// on the blocking pool (Phase 19, F2).
#[tauri::command]
async fn get_device_name(state: State<'_, AppState>) -> Result<Option<String>, String> {
    if let Some(name) = state.0.lock().unwrap().device_name.clone() {
        return Ok(Some(name));
    }
    let name = tauri::async_runtime::spawn_blocking(|| trip_gpu::default_device_name().ok())
        .await
        .map_err(|e| e.to_string())?;
    Ok(name)
}

/// Phase 24: machine CPU topology for the thread slider —
/// physical cores (the initial value, from the same
/// `default_threads()` source the CLI uses) and logical
/// processors (the slider maximum). Cheap OS queries, run on
/// the blocking pool like the other probes (Phase 19, F2).
#[derive(Serialize)]
struct ThreadTopology {
    physical: usize,
    logical: usize,
}

#[tauri::command]
async fn get_thread_topology() -> Result<ThreadTopology, String> {
    let (physical, logical) = tauri::async_runtime::spawn_blocking(trip_gpu::cpu_topology)
        .await
        .map_err(|e| e.to_string())?;
    Ok(ThreadTopology { physical, logical })
}

/// Archive the session in `session_dir` into
/// `<session_dir>/_archive/<stamp>/` (Phase 20), freeing the
/// folder for a fresh start. `stamp` is a `YYYYMMDD-HHMMSS`
/// local-time label generated by the frontend; the core
/// validates it and resolves name collisions (`-2`, `-3`, …).
/// Returns the archive directory created. The moves are blocking
/// file I/O, so they run on the blocking pool (Phase 19, F2).
#[tauri::command]
async fn archive_session(session_dir: String, stamp: String) -> Result<String, String> {
    let dest = tauri::async_runtime::spawn_blocking(move || {
        trip_gpu::session::archive_session(Path::new(&session_dir), &stamp)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(dest.to_string_lossy().into_owned())
}

fn session_info_dto(session_dir: &str) -> Result<SessionInfoDto, String> {
    let dir = Path::new(session_dir);
    let info = session_info(dir).map_err(|e| e.to_string())?;
    let space = KeySpace::from_config(&info.charset, info.digits, info.key_length)
        .ok_or_else(|| format!("文字種 '{}' のキー空間を構築できません", info.charset))?;
    let hits = trip_gpu::session::read_hits(dir, &space)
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
        engine: info.engine,
        cpu_threads: info.cpu_threads,
        space_total: info.space_total,
        hits,
    })
}

/// Key-space summary for a (charset, digits) pair (Phase 13):
/// the UI shows the fixed byte length, the character range, the
/// shape count and the total space in SJIS mode.
#[tauri::command]
async fn get_space_info(charset: String, digits: u32) -> Result<SpaceInfoDto, String> {
    let key_len = if digits == 10 { 8 } else { 12 };
    let space = KeySpace::from_config(&charset, digits, key_len)
        .ok_or_else(|| format!("文字種 '{}' は未対応です", charset))?;
    Ok(match &space {
        KeySpace::Alnum62 { key_len } => SpaceInfoDto {
            byte_length: *key_len,
            char_min: *key_len,
            char_max: *key_len,
            shapes: 1,
            total: space.total().to_string(),
        },
        KeySpace::Sjis(sp) => {
            let (lo, hi) = sp.char_count_range();
            SpaceInfoDto {
                byte_length: sp.byte_len,
                char_min: lo,
                char_max: hi,
                shapes: sp.shapes.len(),
                total: space.total().to_string(),
            }
        }
        KeySpace::Symbols(sp) => SpaceInfoDto {
            byte_length: sp.byte_len,
            char_min: sp.byte_len,
            char_max: sp.byte_len,
            shapes: sp.shapes.len(),
            total: space.total().to_string(),
        },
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
            engine: EngineKind::Gpu,
            cpu_threads: None,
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
        let space = KeySpace::from_config(&info.charset, info.digits, info.key_length);
        let disk_hits = space
            .as_ref()
            .and_then(|sp| trip_gpu::session::read_hits(&dir, sp).ok())
            .unwrap_or_default();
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

/// Headless benchmark check: runs the same library benchmark
/// the GUI's benchmark mode uses and prints one line per scheme.
/// Exits 1 if either scheme errors or reports hits (the bench
/// pattern must stay hit-free, or the timing is suspect).
fn headless_bench() -> i32 {
    let (gpu, name) = match Gpu::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("HEADLESS_FAIL gpu init: {}", e);
            return 1;
        }
    };
    println!("HEADLESS_DEVICE {}", name);
    let stop = AtomicBool::new(false);
    for digits in [12u32, 10] {
        match run_benchmark(
            &gpu,
            digits,
            gpu_bench_chunk(digits),
            BENCH_TARGET,
            BENCH_CAP,
            &stop,
            |p| {
                println!(
                    "HEADLESS_BENCH_PROGRESS digits={} counters={} rate={:.1}",
                    p.digits,
                    p.counters,
                    p.rate / 1e6
                );
            },
        ) {
            Ok(r) => {
                println!(
                    "HEADLESS_BENCH digits={} counters={} secs={:.3} mtrips={:.1} hits={} cancelled={}",
                    r.digits,
                    r.counters,
                    r.elapsed_secs,
                    r.trips_per_sec() / 1e6,
                    r.hits,
                    r.cancelled
                );
                if r.hits != 0 || r.cancelled {
                    eprintln!(
                        "HEADLESS_FAIL digits={} hits={} cancelled={}",
                        r.digits, r.hits, r.cancelled
                    );
                    return 1;
                }
            }
            Err(e) => {
                eprintln!("HEADLESS_FAIL digits={} bench: {}", digits, e);
                return 1;
            }
        }
    }
    // CPU section (Phase 11): same loop, CPU engine at the GUI
    // default thread count, CPU-sized chunks.
    let cpu = CpuEngine::new(DEFAULT_CPU_THREADS);
    for digits in [12u32, 10] {
        match run_benchmark(
            &cpu,
            digits,
            cpu_bench_chunk(digits),
            BENCH_TARGET,
            BENCH_CAP,
            &stop,
            |_| {},
        ) {
            Ok(r) => {
                println!(
                    "HEADLESS_BENCH_CPU digits={} counters={} secs={:.3} mtrips={:.1} hits={} cancelled={}",
                    r.digits,
                    r.counters,
                    r.elapsed_secs,
                    r.trips_per_sec() / 1e6,
                    r.hits,
                    r.cancelled
                );
                if r.hits != 0 || r.cancelled {
                    eprintln!(
                        "HEADLESS_FAIL cpu digits={} hits={} cancelled={}",
                        r.digits, r.hits, r.cancelled
                    );
                    return 1;
                }
            }
            Err(e) => {
                eprintln!("HEADLESS_FAIL cpu digits={} bench: {}", digits, e);
                return 1;
            }
        }
    }
    println!("HEADLESS_BENCH_ALL_OK");
    0
}

/// Sorted (counter, key, trip, pattern) tuples of a session's
/// recorded hits, for equivalence comparison.
fn hit_tuples(dir: &Path, key_len: usize) -> Vec<(u64, String, String, String)> {
    // Headless checks use alnum62 sessions only (Phase 13 made
    // read_hits take the key space).
    let space = KeySpace::Alnum62 { key_len };
    let mut v: Vec<(u64, String, String, String)> = trip_gpu::session::read_hits(dir, &space)
        .unwrap_or_default()
        .iter()
        .map(|h| (h.counter, h.key.clone(), h.trip.clone(), h.pattern.clone()))
        .collect();
    v.sort();
    v
}

/// Headless CPU check (Phase 11, no window): proves the CPU
/// engine through the app's own code paths —
/// 1. both ^SHUN oracles via `run_job` (the Tauri command path)
///    with a CPU `SearchConfig`;
/// 2. interrupted + resumed CPU sessions reproduce the CLI's
///    resume-equivalence hit sets (A ^SHU 2M = 9, B ^SHU 20M =
///    83), via the same Session API the commands drive;
/// 3. resuming a CPU session under the GPU engine is refused
///    with the engine-mismatch error.
fn headless_cpu() -> i32 {
    let threads = DEFAULT_CPU_THREADS;
    let cpu = CpuEngine::new(threads);
    println!("HEADLESS_CPU threads={}", threads);

    // --- 1. Oracles through run_job ---
    let cases: [(u32, u64, &str, &str, u64); 2] = [
        (12, 30_000_000, "00000001zNaM", "SHUNbIPDjvYW", 29_405_010),
        (10, 8_000_000, "0000U4Ot", "SHUNTRrymI", 7_166_759),
    ];
    for (digits, end, want_key, want_trip, want_counter) in cases {
        let dir = std::env::temp_dir().join(format!("trip-gui-cpu-oracle-{}", digits));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = SearchConfig {
            digits,
            patterns: vec!["^SHUN".to_string()],
            charset_name: CHARSET_NAME.to_string(),
            key_len: if digits == 10 { 8 } else { 12 },
            start: 0,
            end,
            chunk_size: cpu_default_chunk(digits),
            stop_after_chunks: None,
            engine: EngineKind::Cpu,
            cpu_threads: Some(threads),
        };
        let stop = AtomicBool::new(false);
        let seen: Arc<Mutex<Vec<HitDto>>> = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let finished = run_job(
            &cpu,
            JobKind::Fresh(cfg, dir.clone()),
            &stop,
            move |p| {
                println!(
                    "HEADLESS_CPU_PROGRESS digits={} next={} trials={} hits={} avg={:.0}",
                    digits, p.next_counter, p.total_trials, p.total_hits, p.avg_speed
                );
            },
            move |h| {
                println!(
                    "HEADLESS_CPU_HIT counter={} key=#{} trip={}",
                    h.counter, h.key, h.trip
                );
                seen2.lock().unwrap().push(h.clone());
            },
        );
        if finished.state != "completed" {
            eprintln!(
                "HEADLESS_FAIL cpu digits={} finished={} error={:?}",
                digits, finished.state, finished.error
            );
            return 1;
        }
        let hits = seen.lock().unwrap();
        let found = hits
            .iter()
            .any(|h| h.counter == want_counter && h.key == want_key && h.trip == want_trip);
        if !found {
            eprintln!(
                "HEADLESS_FAIL cpu digits={} oracle hit counter={} not in {:?}",
                digits, want_counter, *hits
            );
            return 1;
        }
        let info = match session_info(&dir) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("HEADLESS_FAIL cpu digits={} session_info: {}", digits, e);
                return 1;
            }
        };
        if info.engine.as_deref() != Some("cpu") {
            eprintln!(
                "HEADLESS_FAIL cpu digits={} session engine record is {:?}, expected cpu",
                digits, info.engine
            );
            return 1;
        }
        println!(
            "HEADLESS_CPU_ORACLE_OK digits={} counter={} key=#{} trip=◆{} trials={}",
            digits, want_counter, want_key, want_trip, finished.total_trials
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- 2+3. Resume equivalence + engine mismatch ---
    // (digits, range end, chunk, stop-after-chunks, expected hits)
    let eq_cases: [(u32, u64, u64, u64, usize); 2] = [
        (10, 2_000_000, 262_144, 3, 9),
        (12, 20_000_000, 1_048_576, 5, 83),
    ];
    for (digits, end, chunk, stop_after, want_hits) in eq_cases {
        let key_len = if digits == 10 { 8 } else { 12 };
        let mk_cfg = |stop_after_chunks: Option<u64>| SearchConfig {
            digits,
            patterns: vec!["^SHU".to_string()],
            charset_name: CHARSET_NAME.to_string(),
            key_len,
            start: 0,
            end,
            chunk_size: chunk,
            stop_after_chunks,
            engine: EngineKind::Cpu,
            cpu_threads: Some(threads),
        };
        let stop = AtomicBool::new(false);
        // Uninterrupted run.
        let dfull = std::env::temp_dir().join(format!("trip-gui-cpu-eq-full-{}", digits));
        let _ = std::fs::remove_dir_all(&dfull);
        let mut s = match Session::create(&dfull, &mk_cfg(None)) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("HEADLESS_FAIL cpu eq digits={} create: {}", digits, e);
                return 1;
            }
        };
        s.verbose = false;
        match s.run(&cpu, &stop) {
            Ok(RunEnd::Completed) => {}
            other => {
                eprintln!("HEADLESS_FAIL cpu eq digits={} full run: {:?}", digits, other);
                return 1;
            }
        }
        let full_hits = hit_tuples(&dfull, key_len);
        // Interrupted run.
        let dsplit = std::env::temp_dir().join(format!("trip-gui-cpu-eq-split-{}", digits));
        let _ = std::fs::remove_dir_all(&dsplit);
        let mut s = match Session::create(&dsplit, &mk_cfg(Some(stop_after))) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("HEADLESS_FAIL cpu eq digits={} create split: {}", digits, e);
                return 1;
            }
        };
        s.verbose = false;
        match s.run(&cpu, &stop) {
            Ok(RunEnd::Interrupted) => {}
            other => {
                eprintln!(
                    "HEADLESS_FAIL cpu eq digits={} split run: {:?}",
                    digits, other
                );
                return 1;
            }
        }
        // Engine mismatch: resuming this CPU session as GPU must
        // be refused with the engine error.
        match Session::resume(
            &dsplit,
            None,
            None,
            None,
            None,
            chunk,
            None,
            Some(EngineKind::Gpu),
            None,
        ) {
            Ok(_) => {
                eprintln!(
                    "HEADLESS_FAIL cpu eq digits={} engine mismatch was NOT refused",
                    digits
                );
                return 1;
            }
            Err(e) => {
                if !e.to_string().contains("engine") {
                    eprintln!(
                        "HEADLESS_FAIL cpu eq digits={} unexpected mismatch error: {}",
                        digits, e
                    );
                    return 1;
                }
                println!("HEADLESS_CPU_ENGINE_MISMATCH_OK digits={} ({})", digits, e);
            }
        }
        // Resume under CPU and finish.
        let mut s2 = match Session::resume(
            &dsplit,
            None,
            None,
            None,
            None,
            chunk,
            None,
            Some(EngineKind::Cpu),
            Some(threads),
        ) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("HEADLESS_FAIL cpu eq digits={} resume: {}", digits, e);
                return 1;
            }
        };
        s2.verbose = false;
        match s2.run(&cpu, &stop) {
            Ok(RunEnd::Completed) => {}
            other => {
                eprintln!(
                    "HEADLESS_FAIL cpu eq digits={} resumed run: {:?}",
                    digits, other
                );
                return 1;
            }
        }
        let split_hits = hit_tuples(&dsplit, key_len);
        if split_hits != full_hits || full_hits.len() != want_hits {
            eprintln!(
                "HEADLESS_FAIL cpu eq digits={} full={} split={} want={}",
                digits,
                full_hits.len(),
                split_hits.len(),
                want_hits
            );
            return 1;
        }
        println!(
            "HEADLESS_CPU_RESUME_OK digits={} hits={} (full == interrupted+resumed)",
            digits, full_hits.len()
        );
        let _ = std::fs::remove_dir_all(&dfull);
        let _ = std::fs::remove_dir_all(&dsplit);
    }
    println!("HEADLESS_CPU_ALL_OK");
    0
}

// ---------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "--headless-oracle" {
        std::process::exit(headless_oracle());
    }
    if args.len() >= 2 && args[1] == "--headless-bench" {
        std::process::exit(headless_bench());
    }
    if args.len() >= 2 && args[1] == "--headless-cpu" {
        std::process::exit(headless_cpu());
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState(Mutex::new(EngineSlot {
            gpu: None,
            stop: None,
            bench_stop: None,
            device_name: None,
            running: false,
        })))
        .invoke_handler(tauri::generate_handler![
            validate_patterns,
            start_search,
            resume_search,
            stop_search,
            get_session_info,
            get_device_name,
            get_thread_topology,
            archive_session,
            get_space_info,
            start_benchmark,
            stop_benchmark
        ])
        .run(tauri::generate_context!())
        .expect("error while running the trip search app");
}
