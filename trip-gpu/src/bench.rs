//! Benchmark mode (Phase 9): time both schemes through the
//! same multi-pattern kernels and chunk-backend path the session
//! engine drives, over a fixed pattern that produces no hits.
//! Nothing here touches session files — this is a measurement
//! only, used by the GUI's benchmark mode.
//!
//! Phase 11: the entry point takes any [`ChunkBackend`], so the
//! GUI benchmark measures the native CPU engine through the
//! exact same loop (with CPU-sized chunks) next to the GPU.
//!
//! Workload shape (mirrors the CLI benches in `main.rs`):
//! - one warm-up chunk per scheme, excluded from the numbers
//!   (driver lazy setup lands there);
//! - timed chunks of the session defaults (B: 2^28, A: 2^26)
//!   until ~`target` of kernel time accumulated, with a hard
//!   wall-clock `cap` so a slow device cannot stretch the GPU
//!   burst;
//! - the reported rate uses summed kernel wall times, the CLI
//!   bench convention.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use trip_core::pattern::{Pattern, SchemeKind};

use crate::session::ChunkBackend;
use crate::{FlatPatterns, GpuResult};

/// The pattern timed by the benchmark: eight 'z' characters,
/// substring match. A run of eight identical tail-alphabet
/// characters is so improbable (expected trials ~64^8 per
/// placement) that hit appends never distort the timing; the
/// Phase 9 verification run confirmed zero hits over the full
/// benchmark ranges on the target GPU. A test below pins the
/// expected-trials magnitude so a grammar change cannot quietly
/// turn this into a hit-producing pattern.
pub const BENCH_PATTERN: &str = "zzzzzzzz";

/// Timed kernel time aimed for per scheme.
pub const BENCH_TARGET: Duration = Duration::from_secs(3);
/// Hard wall-clock cap per scheme.
pub const BENCH_CAP: Duration = Duration::from_secs(10);

#[derive(Debug, Clone)]
pub struct BenchProgress {
    pub digits: u32,
    /// Counters covered by timed chunks so far (warm-up excluded).
    pub counters: u64,
    /// Summed kernel wall time of the timed chunks so far.
    pub elapsed_secs: f64,
    /// counters / elapsed_secs at this point.
    pub rate: f64,
}

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub digits: u32,
    /// Counters covered by timed chunks (warm-up excluded).
    pub counters: u64,
    /// Summed kernel wall time of the timed chunks.
    pub elapsed_secs: f64,
    /// Total hits the kernel reported (expected to be 0).
    pub hits: u32,
    /// True when the stop flag ended the run early.
    pub cancelled: bool,
}

impl BenchResult {
    pub fn trips_per_sec(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.counters as f64 / self.elapsed_secs
        } else {
            0.0
        }
    }
}

/// Counters per enqueue on the GPU; identical to the session
/// engine's per-scheme defaults (`SearchConfig::default_chunk`).
pub fn gpu_bench_chunk(digits: u32) -> usize {
    if digits == 10 {
        1 << 26
    } else {
        1 << 28
    }
}

/// Counters per chunk on the CPU engine: the CLI's CPU session
/// chunk defaults, small enough that the ~3 s target is hit
/// with fine granularity at CPU speeds.
pub fn cpu_bench_chunk(digits: u32) -> usize {
    crate::session::cpu_default_chunk(digits) as usize
}

/// Time one scheme (digits 10 = A, 12 = B) on `backend`, in
/// chunks of `chunk` counters. Runs from counter 0 every time
/// so runs are comparable. `on_progress` fires after each
/// timed chunk. Stops between chunks when `stop` is set,
/// returning the partial result with `cancelled: true`.
pub fn run_benchmark(
    backend: &dyn ChunkBackend,
    digits: u32,
    chunk: usize,
    target: Duration,
    cap: Duration,
    stop: &AtomicBool,
    mut on_progress: impl FnMut(BenchProgress),
) -> GpuResult<BenchResult> {
    let scheme = if digits == 10 {
        SchemeKind::A
    } else {
        SchemeKind::B
    };
    let compiled = vec![Pattern::parse(BENCH_PATTERN)
        .and_then(|p| p.compile(scheme))
        .map_err(|e| format!("benchmark pattern {:?} does not compile: {:?}", BENCH_PATTERN, e))?];
    let flat = FlatPatterns::from_compiled(&compiled);

    let search = |start: u64| -> GpuResult<(u32, Duration)> {
        let (_pairs, total, dur) = match scheme {
            SchemeKind::B => {
                ChunkBackend::search_b_multi(backend, start, chunk, &trip_core::keyspace::KeySpace::Alnum62 { key_len: crate::KEY_LEN }, &flat, &compiled)?
            }
            SchemeKind::A => {
                ChunkBackend::search_a_multi(backend, start, chunk, &trip_core::keyspace::KeySpace::Alnum62 { key_len: 8 }, &flat, &compiled)?
            }
        };
        Ok((total, dur))
    };

    let mut next: u64 = 0;
    // Warm-up chunk: absorbs first-enqueue lazy setup; its time
    // and counters are excluded from the result.
    if !stop.load(Ordering::Relaxed) {
        let _ = search(next)?;
        next += chunk as u64;
    }

    let wall = Instant::now();
    let mut counters: u64 = 0;
    let mut kernel_secs = 0f64;
    let mut hits: u32 = 0;
    let mut cancelled = false;
    loop {
        if stop.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let (total, dur) = search(next)?;
        next += chunk as u64;
        counters += chunk as u64;
        kernel_secs += dur.as_secs_f64();
        hits += total;
        on_progress(BenchProgress {
            digits,
            counters,
            elapsed_secs: kernel_secs,
            rate: if kernel_secs > 0.0 {
                counters as f64 / kernel_secs
            } else {
                0.0
            },
        });
        if kernel_secs >= target.as_secs_f64() || wall.elapsed() >= cap {
            break;
        }
    }

    Ok(BenchResult {
        digits,
        counters,
        elapsed_secs: kernel_secs,
        hits,
        cancelled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_pattern_compiles_for_both_schemes() {
        for scheme in [SchemeKind::A, SchemeKind::B] {
            let c = Pattern::parse(BENCH_PATTERN)
                .and_then(|p| p.compile(scheme))
                .expect("bench pattern must compile");
            // Hit-free in practice: one hit is expected only after
            // vastly more trials than any benchmark run covers
            // (a full run is ~10^10 counters).
            assert!(
                c.expected_trials() > 1e12,
                "bench pattern expected_trials {} too small for {:?}",
                c.expected_trials(),
                scheme
            );
        }
    }

    #[test]
    fn bench_chunks_match_session_defaults() {
        assert_eq!(gpu_bench_chunk(12), 1 << 28);
        assert_eq!(gpu_bench_chunk(10), 1 << 26);
        assert_eq!(cpu_bench_chunk(12), 1 << 22);
        // Phase 12-1-lite: the scheme A CPU default grew to
        // 2^25 (Phase 12-0 chunk-cost measurement).
        assert_eq!(cpu_bench_chunk(10), 1 << 25);
    }

    #[test]
    fn trips_per_sec_math() {
        let r = BenchResult {
            digits: 12,
            counters: 6_000_000_000,
            elapsed_secs: 3.0,
            hits: 0,
            cancelled: false,
        };
        assert_eq!(r.trips_per_sec(), 2.0e9);
        let zero = BenchResult {
            elapsed_secs: 0.0,
            ..r
        };
        assert_eq!(zero.trips_per_sec(), 0.0);
    }
}
