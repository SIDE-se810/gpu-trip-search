//! Native CPU search backend (Phase 6): the third implementation
//! of the session [`ChunkBackend`] trait, next to the OpenCL
//! kernels. It exists for the machines whose GPUs cannot run the
//! kernels usefully (Mint notebook / muse-node, Phase 5) — and it
//! never touches OpenCL: selecting this engine constructs no
//! [`crate::Gpu`].
//!
//! - Scheme A (10-digit DES): bitsliced DES with the
//!   division-free [`KeyOdometer`] key walk and per-candidate
//!   salts from the reference `scheme_a_salt`. Two batch widths
//!   exist (Phase 7): the Phase 6 scalar batch
//!   ([`trip_core::des_bitslice`], 64 candidates) and the
//!   SIMD-wide batch ([`trip_core::des_bitslice_simd`], 256
//!   candidates on AVX2 / 128 on NEON), selected by [`AMode`] —
//!   environment `TRIP_CPU_A=scalar|simd` wins; the platform
//!   default is SIMD on AVX2 x86_64 but scalar on aarch64,
//!   where the NEON path measured slower (see
//!   [`platform_default_a_mode`]). Phase 8 adds the fused
//!   batch path ([`trip_core::des_search`]): key planes are
//!   synthesised from the counter digits, the (batch-uniform)
//!   salt is folded into the E wiring, and a plane-form
//!   pattern prefilter skips extraction for lanes that cannot
//!   match. Batches straddling a salt boundary — and every
//!   batch when `TRIP_CPU_A_LEGACY=1` — use the Phase 6/7
//!   byte-key path above; both paths are gated to identical
//!   hit lists.
//! - Scheme B (12-digit SHA-1): the `sha1` crate (with its `asm`
//!   hardware path enabled on non-Windows targets — see
//!   trip-core's Cargo.toml), one digest per candidate, the trip
//!   built directly from the first 9 digest bytes (the first 12
//!   Base64 chars depend on nothing else).
//!
//! Both paths match candidates with the same compiled-pattern
//! CPU matcher the session uses for verification
//! ([`CompiledPattern::matches`]), and hits are returned in the
//! `(counter, pattern index)` form the session records (and then
//! re-verifies through `trip_core::generate`, like GPU hits).
//!
//! Parallelism: a chunk is split into `threads` contiguous
//! subranges, one `std::thread` each (scoped threads; no
//! work-stealing — the per-counter cost is uniform, so static
//! partitioning is balanced). Hit order across subranges is
//! range-ordered; the session sorts before recording anyway.

use crate::session::ChunkBackend;
use crate::FlatPatterns;
use sha1::{Digest, Sha1};
use std::time::{Duration, Instant};
use trip_core::des_bitslice::crypt_batch_64;
use trip_core::des_bitslice_simd::{crypt_batch_simd, simd_usable, SIMD_LANES};
use trip_core::des_search::{fused_search_64, fused_search_simd, Prefilter};
use trip_core::keymap::{KeyOdometer, CHARSET};
use trip_core::pattern::{compile_all, CompiledPattern, SchemeKind};
use trip_core::scheme_a_salt;

type BoxErr = Box<dyn std::error::Error>;

/// Which DES batch implementation the CPU engine's scheme A
/// path uses (Phase 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AMode {
    /// Phase 6 scalar bitslice: 64 candidates per batch.
    Scalar,
    /// SIMD-wide bitslice: 256 candidates per batch (AVX2) or
    /// 128 (NEON). Only in effect where [`simd_usable`] holds;
    /// requesting it elsewhere degrades to `Scalar`.
    Simd,
}

impl AMode {
    /// Short label for logs and bench output.
    pub fn label(&self) -> String {
        match self {
            AMode::Scalar => "scalar".to_string(),
            AMode::Simd => format!("simd{}", SIMD_LANES),
        }
    }

    /// Default resolution: the `TRIP_CPU_A` environment variable
    /// (`scalar` / `simd`) wins; otherwise the per-platform
    /// default below.
    pub fn resolved() -> AMode {
        match std::env::var("TRIP_CPU_A").ok().as_deref() {
            Some("scalar") => return AMode::Scalar,
            Some("simd") if simd_usable() => return AMode::Simd,
            Some("simd") => return AMode::Scalar,
            _ => {}
        }
        platform_default_a_mode()
    }
}

/// Per-platform default DES batch, from the Phase 7
/// measurements (see `hidden_files/phase7-log.md`):
///
/// - x86_64 with AVX2: SIMD — 3.17M vs 1.67M trips/s (Mint,
///   2 threads, AVX2 build), a clear ~1.9-2.3x win.
/// - aarch64: **scalar**, deliberately. The NEON path is
///   correct (it passes every gate) but MEASURED SLOWER than
///   scalar on the Cortex-A55 (0.34M vs 0.38-0.43M trips/s,
///   4 threads, two bench runs): the A55's NEON datapath is
///   64 bits wide, so 128-bit NEON ops are double-pumped and
///   cost the same cycles per candidate as scalar u64 ops,
///   while the wider batch's transposition overhead is pure
///   loss. `TRIP_CPU_A=simd` still selects it explicitly.
/// - Anything else: scalar.
fn platform_default_a_mode() -> AMode {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_usable() {
            return AMode::Simd;
        }
    }
    AMode::Scalar
}

/// The CPU search backend. `threads` is the worker count used for
/// every chunk search; `a_mode` selects the scheme A DES batch.
/// `fused` enables the Phase 8 fused scheme A path
/// ([`trip_core::des_search`]); it defaults on and is disabled
/// by `TRIP_CPU_A_LEGACY=1` (kept for ablation measurement and
/// as a kill switch).
pub struct CpuEngine {
    threads: usize,
    a_mode: AMode,
    fused: bool,
}

impl CpuEngine {
    pub fn new(threads: usize) -> CpuEngine {
        CpuEngine::with_a_mode(threads, AMode::resolved())
    }

    pub fn with_a_mode(threads: usize, a_mode: AMode) -> CpuEngine {
        // A Simd request on a machine without the CPU feature
        // degrades to Scalar rather than failing.
        let a_mode = match a_mode {
            AMode::Simd if !simd_usable() => AMode::Scalar,
            m => m,
        };
        CpuEngine {
            threads: threads.max(1),
            a_mode,
            fused: std::env::var("TRIP_CPU_A_LEGACY").ok().as_deref() != Some("1"),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn a_mode(&self) -> AMode {
        self.a_mode
    }
}

/// Default worker count: the machine's PHYSICAL core count
/// (2 on the Mint notebook, 4 on muse-node), falling back to
/// `available_parallelism` (logical count) where the physical
/// count cannot be determined. On Linux the physical count is
/// read from /proc/cpuinfo ("cpu cores" × distinct physical ids,
/// x86 style); ARM cpuinfo has neither field, and there the
/// logical count IS the physical count.
pub fn default_threads() -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Some(n) = linux_physical_cores() {
            return n.max(1);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut cores_per_package: Option<usize> = None;
    let mut packages = std::collections::HashSet::new();
    for line in text.lines() {
        // Note: no `?` in this loop — cpuinfo contains lines
        // without a ':' (blank separators), which must be skipped,
        // not treated as failure.
        let mut parts = line.splitn(2, ':');
        let (Some(key), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        match key.trim() {
            "cpu cores" => cores_per_package = value.trim().parse().ok(),
            "physical id" => {
                packages.insert(value.trim().to_string());
            }
            _ => {}
        }
    }
    match (cores_per_package, packages.len()) {
        (Some(c), n) if n > 0 => Some(c * n),
        _ => None,
    }
}

const B64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Scheme B trip bytes for one key: SHA-1 over the key, Base64 of
/// the raw digest, first 12 chars, `+` -> `.` — exactly
/// `trip_core::trip_sha1::trip_sha1`, but allocation-free and
/// reading only the first 9 digest bytes (12 Base64 chars x 6
/// bits = 72 bits).
fn trip_b_bytes(key: &[u8]) -> [u8; 12] {
    let digest = Sha1::digest(key);
    let mut out = [0u8; 12];
    // 12 Base64 chars = 3 groups of (3 bytes -> 4 chars).
    for g in 0..3 {
        let v = ((digest[3 * g] as u32) << 16)
            | ((digest[3 * g + 1] as u32) << 8)
            | digest[3 * g + 2] as u32;
        for (m, shift) in [18, 12, 6, 0].iter().enumerate() {
            let c = B64_ALPHABET[((v >> shift) & 63) as usize];
            out[4 * g + m] = if c == b'+' { b'.' } else { c };
        }
    }
    out
}

fn search_b_range(
    start: u64,
    n: usize,
    key_len: usize,
    compiled: &[CompiledPattern],
) -> Vec<(u64, u32)> {
    let mut hits = Vec::new();
    let mut odo = KeyOdometer::new(CHARSET, key_len);
    odo.seek(start);
    for i in 0..n {
        let trip = trip_b_bytes(odo.key());
        for (pi, pat) in compiled.iter().enumerate() {
            if pat.matches(&trip) {
                hits.push((start + i as u64, pi as u32));
            }
        }
        odo.increment();
    }
    hits
}

/// Run one filled batch of keys/salts through the DES batch
/// selected by `mode`. `keys.len()` is the mode's batch width
/// (64 for scalar, [`SIMD_LANES`] for SIMD); if a SIMD call
/// unexpectedly declines (feature check raced), the filled
/// buffer is processed in scalar 64-lane chunks instead — the
/// results are identical either way.
fn crypt_a_batch(mode: AMode, keys: &[[u8; 8]], salts: &[[u8; 2]]) -> Vec<[u8; 11]> {
    debug_assert_eq!(keys.len(), salts.len());
    debug_assert_eq!(keys.len() % 64, 0);
    if mode == AMode::Simd {
        if let Some(v) = crypt_batch_simd(keys, salts) {
            return v;
        }
    }
    let mut out = Vec::with_capacity(keys.len());
    for (kc, sc) in keys.chunks(64).zip(salts.chunks(64)) {
        let mut k = [[0u8; 8]; 64];
        let mut s = [[0u8; 2]; 64];
        k.copy_from_slice(kc);
        s.copy_from_slice(sc);
        out.extend_from_slice(&crypt_batch_64(&k, &s));
    }
    out
}

fn search_a_range(
    start: u64,
    n: usize,
    compiled: &[CompiledPattern],
    mode: AMode,
    fused: bool,
    prefilter: Option<&Prefilter>,
) -> Vec<(u64, u32)> {
    let mut hits = Vec::new();
    let mut odo = KeyOdometer::new(CHARSET, 8);
    odo.seek(start);
    let batch_max = match mode {
        AMode::Scalar => 64,
        AMode::Simd => SIMD_LANES.max(64),
    };
    let mut keys = vec![[0u8; 8]; batch_max];
    let mut salts = vec![[0u8; 2]; batch_max];
    let mut done = 0usize;
    while done < n {
        let batch = (n - done).min(batch_max);
        let batch_start = start + done as u64;
        // Phase 8 fused path: digit key planes + uniform-salt
        // wiring + prefilter, no byte keys at all. Declines
        // (None) only when the batch straddles a salt
        // boundary; the byte-key path below then handles this
        // batch (its odometer is re-seeked, since fused
        // batches never advanced it).
        if fused {
            let fused_hits = match mode {
                AMode::Scalar => fused_search_64(batch_start, batch, compiled, prefilter),
                AMode::Simd => fused_search_simd(batch_start, batch, compiled, prefilter),
            };
            if let Some(h) = fused_hits {
                hits.extend(h);
                done += batch;
                continue;
            }
            odo.seek(batch_start);
        }
        for l in 0..batch_max {
            if l < batch {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            } else {
                // Pad lanes with the last real candidate; their
                // outputs are discarded below.
                keys[l] = keys[batch - 1];
                salts[l] = salts[batch - 1];
            }
        }
        let enc = crypt_a_batch(mode, &keys, &salts);
        for l in 0..batch {
            let trip = &enc[l][1..11];
            for (pi, pat) in compiled.iter().enumerate() {
                if pat.matches(trip) {
                    hits.push((start + (done + l) as u64, pi as u32));
                }
            }
        }
        done += batch;
    }
    hits
}

/// Split `[0, n)` into `threads` contiguous parts and run `f`
/// over each on its own scoped thread, concatenating the results
/// in range order.
fn parallel<F>(n: usize, threads: usize, f: F) -> Vec<(u64, u32)>
where
    F: Fn(u64, usize) -> Vec<(u64, u32)> + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let threads = threads.max(1).min(n);
    let base = n / threads;
    let rem = n % threads;
    let mut ranges = Vec::with_capacity(threads);
    let mut offset = 0usize;
    for t in 0..threads {
        let count = base + usize::from(t < rem);
        ranges.push((offset, count));
        offset += count;
    }
    let mut out = Vec::new();
    let f = &f;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranges.len());
        for (off, count) in ranges {
            handles.push(scope.spawn(move || f(off as u64, count)));
        }
        for h in handles {
            out.extend(h.join().expect("CPU search worker panicked"));
        }
    });
    out
}

impl ChunkBackend for CpuEngine {
    fn search_b_multi(
        &self,
        start: u64,
        n: usize,
        key_len: u32,
        _flat: &FlatPatterns,
        compiled: &[CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, Duration), BoxErr> {
        let t0 = Instant::now();
        let hits = parallel(n, self.threads, |off, count| {
            search_b_range(start + off, count, key_len as usize, compiled)
        });
        let total = hits.len() as u32;
        Ok((hits, total, t0.elapsed()))
    }

    fn search_a_multi(
        &self,
        start: u64,
        n: usize,
        _flat: &FlatPatterns,
        compiled: &[CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, Duration), BoxErr> {
        let t0 = Instant::now();
        let mode = self.a_mode;
        let fused = self.fused;
        // One prefilter per search call, shared by all
        // workers (it is read-only). Declines (None) for
        // pattern sets with no narrow position; the fused
        // path then extracts every lane.
        let prefilter = if fused {
            Prefilter::new(compiled)
        } else {
            None
        };
        let hits = parallel(n, self.threads, move |off, count| {
            search_a_range(start + off, count, compiled, mode, fused, prefilter.as_ref())
        });
        let total = hits.len() as u32;
        Ok((hits, total, t0.elapsed()))
    }
}

/// `bench-cpu` mode: measure both schemes through the session's
/// backend interface at the default thread count and at the
/// logical CPU count. Each run probes with 2^20 counters, then
/// scales the range to target ~3 s (bounded to [2^20, 2^27]).
/// Scheme A is measured twice per thread count (Phase 7): once
/// with the dispatched DES batch and once with the scalar batch
/// forced, so the SIMD-vs-scalar comparison is same-binary,
/// same-session.
pub fn bench_cpu() -> Result<(), BoxErr> {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut thread_counts = vec![default_threads()];
    if logical != thread_counts[0] {
        thread_counts.push(logical);
    }
    println!(
        "BENCH_CPU_INFO simd_usable={} simd_lanes={} dispatched_a={}",
        simd_usable(),
        SIMD_LANES,
        AMode::resolved().label()
    );
    let pat_b = compile_all(&["^SHUN".to_string()], SchemeKind::B)
        .map_err(|e| format!("pattern error: {}", e))?;
    let pat_a = compile_all(&["^SHUN".to_string()], SchemeKind::A)
        .map_err(|e| format!("pattern error: {}", e))?;
    let flat_b = FlatPatterns::from_compiled(&pat_b);
    let flat_a = FlatPatterns::from_compiled(&pat_a);
    let probe = 1usize << 20;
    for &threads in &thread_counts {
        // Scheme B (DES batch choice does not apply).
        let engine = CpuEngine::new(threads);
        let run_b = |n: usize| -> Result<f64, BoxErr> {
            let t0 = Instant::now();
            engine.search_b_multi(0, n, 12, &flat_b, &pat_b)?;
            Ok(t0.elapsed().as_secs_f64())
        };
        let probe_rate = probe as f64 / run_b(probe)?;
        let target = ((probe_rate * 3.0) as usize).clamp(1 << 20, 1 << 27);
        let secs = run_b(target)?;
        let rate = target as f64 / secs;
        println!(
            "BENCH_CPU_{} threads={} range={} secs={:.3} trips_per_sec={:.0} mtrips={:.2}",
            SchemeKind::B.csv_name(),
            threads,
            target,
            secs,
            rate,
            rate / 1e6
        );
        // Scheme A: the dispatched mode first, then the other
        // mode as well whenever a usable SIMD path exists, so
        // the comparison stays visible on every platform (on
        // aarch64 the dispatched default is scalar and the
        // NEON line is the comparison).
        let mut a_modes = vec![engine.a_mode()];
        if simd_usable() {
            for m in [AMode::Simd, AMode::Scalar] {
                if !a_modes.contains(&m) {
                    a_modes.push(m);
                }
            }
        }
        for mode in a_modes {
            let engine_a = CpuEngine::with_a_mode(threads, mode);
            let run_a = |n: usize| -> Result<f64, BoxErr> {
                let t0 = Instant::now();
                engine_a.search_a_multi(0, n, &flat_a, &pat_a)?;
                Ok(t0.elapsed().as_secs_f64())
            };
            let probe_rate = probe as f64 / run_a(probe)?;
            let target = ((probe_rate * 3.0) as usize).clamp(1 << 20, 1 << 27);
            let secs = run_a(target)?;
            let rate = target as f64 / secs;
            println!(
                "BENCH_CPU_{} threads={} amode={} range={} secs={:.3} trips_per_sec={:.0} mtrips={:.2}",
                SchemeKind::A.csv_name(),
                threads,
                mode.label(),
                target,
                secs,
                rate,
                rate / 1e6
            );
        }
    }
    Ok(())
}

/// `profile-a` mode (Phase 8): stage-by-stage timing of the
/// scheme A batch pipeline, single-threaded, so optimisation
/// work follows measurements rather than assumptions. Stages,
/// all reported in ns/candidate:
///
/// - `fill`: the engine's per-batch input preparation exactly
///   as [`search_a_range`] does it (odometer walk, key copy,
///   `scheme_a_salt` per lane).
/// - `crypt`: the full batch crypt entry (`crypt_batch_256` /
///   `crypt_batch_64`): conversion, transposes, schedule, core,
///   extraction.
/// - `enc25`: `des_encrypt_batch_*` with 25 passes over
///   pre-converted u64 inputs (transposes + salt planes +
///   schedule + core + transpose-out, no conversion/extraction).
/// - `enc0`: the same with 0 passes, so `core ~ enc25 - enc0`
///   and `transpose+schedule+saltplanes ~ enc0`.
/// - `extract`: the encoded-char extraction loop of
///   `crypt_batch_v`, timed on its own over enc25 outputs, so
///   `conversion ~ crypt - enc25 - extract`.
/// - `match`: `CompiledPattern::matches` for the bench pattern
///   (`^SHUN`) over the extracted trips.
/// - `engine1t`: the real single-thread engine rate through
///   `search_a_multi`, for reference.
pub fn profile_a() -> Result<(), BoxErr> {
    use std::hint::black_box;
    use trip_core::des_bitslice::crypt_batch_64;
    #[cfg(target_arch = "x86_64")]
    use trip_core::des_bitslice_simd::des_encrypt_batch_256;
    use trip_core::des_crypt::ALPHABET;

    let pat_a = compile_all(&["^SHUN".to_string()], SchemeKind::A)
        .map_err(|e| format!("pattern error: {}", e))?;
    let flat_a = FlatPatterns::from_compiled(&pat_a);

    // Time `f` over `batches` repetitions of a `lanes`-wide
    // stage; returns ns per candidate.
    fn time_stage<F: FnMut()>(lanes: usize, batches: usize, mut f: F) -> f64 {
        // Warm up, then measure.
        for _ in 0..3 {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..batches {
            f();
        }
        t0.elapsed().as_nanos() as f64 / (lanes * batches) as f64
    }

    // ---- 256-wide (AVX2) stages ----
    #[cfg(target_arch = "x86_64")]
    if simd_usable() {
        const L: usize = 256;
        let batches = 400usize;
        let mut keys = vec![[0u8; 8]; L];
        let mut salts = vec![[0u8; 2]; L];
        let fill = time_stage(L, batches, || {
            let mut odo = KeyOdometer::new(CHARSET, 8);
            odo.seek(1_234_567);
            for l in 0..L {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            }
            black_box(&keys);
            black_box(&salts);
        });
        let mut k256 = [[0u8; 8]; L];
        let mut s256 = [[0u8; 2]; L];
        k256.copy_from_slice(&keys);
        s256.copy_from_slice(&salts);
        let crypt = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe {
                trip_core::des_bitslice_simd::crypt_batch_256(&k256, &s256)
            };
            black_box(&out);
        });
        let mut key64s = [0u64; L];
        let mut salt_values = [0u32; L];
        let mut rng: u64 = 0x9E3779B97F4A7C15;
        for l in 0..L {
            // Varied, realistic key material (odometer keys are
            // charset bytes; any u64 exercises the same paths).
            key64s[l] = rng;
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            salt_values[l] = trip_core::des_crypt::salt_value(salts[l]);
        }
        let blocks = [0u64; L];
        // Phase 8 refinement probes: passes=0 with zero blocks
        // makes transpose-out ~free (the output is the zero
        // block), isolating transpose-in + salt planes +
        // schedule; passes=0 with random blocks adds the full
        // transpose-out back.
        let enc0_zb = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 0) };
            black_box(&out);
        });
        let mut rand_blocks = [0u64; L];
        for b in rand_blocks.iter_mut() {
            *b = rng;
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
        }
        let enc0_rb = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out =
                unsafe { des_encrypt_batch_256(&key64s, &rand_blocks, &salt_values, 0) };
            black_box(&out);
        });
        let enc25 = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 25) };
            black_box(&out);
        });
        let enc0 = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 0) };
            black_box(&out);
        });
        // Extraction over real enc25 outputs.
        // SAFETY: simd_usable() checked above.
        let results = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 25) };
        let mut enc_out = vec![[0u8; 11]; L];
        let extract = time_stage(L, batches, || {
            for (l, &result) in results.iter().enumerate() {
                for j in 0..10 {
                    enc_out[l][j] = ALPHABET[((result >> (58 - 6 * j)) & 63) as usize];
                }
                enc_out[l][10] = ALPHABET[((result & 0xF) << 2) as usize];
            }
            black_box(&enc_out);
        });
        let mat = time_stage(L, batches, || {
            let mut n = 0usize;
            for l in 0..L {
                for pat in pat_a.iter() {
                    if pat.matches(&enc_out[l][1..11]) {
                        n += 1;
                    }
                }
            }
            black_box(n);
        });
        let engine = CpuEngine::with_a_mode(1, AMode::Simd);
        let n = 1usize << 20;
        let t0 = Instant::now();
        engine.search_a_multi(0, n, &flat_a, &pat_a)?;
        let engine_ns = t0.elapsed().as_nanos() as f64 / n as f64;
        println!(
            "PROFILE_A width=256 fill={:.1} crypt={:.1} enc25={:.1} enc0={:.1} enc0_zeroblock={:.1} enc0_randblock={:.1} core~{:.1} conv~{:.1} extract={:.1} match={:.1} engine1t_ns={:.1} (ns/candidate)",
            fill,
            crypt,
            enc25,
            enc0,
            enc0_zb,
            enc0_rb,
            enc25 - enc0,
            crypt - enc25 - extract,
            extract,
            mat,
            engine_ns
        );
    }

    // ---- 64-wide (scalar) stages ----
    {
        const L: usize = 64;
        let batches = 1600usize;
        let mut keys = vec![[0u8; 8]; L];
        let mut salts = vec![[0u8; 2]; L];
        let fill = time_stage(L, batches, || {
            let mut odo = KeyOdometer::new(CHARSET, 8);
            odo.seek(1_234_567);
            for l in 0..L {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            }
            black_box(&keys);
            black_box(&salts);
        });
        let mut k64 = [[0u8; 8]; L];
        let mut s64 = [[0u8; 2]; L];
        k64.copy_from_slice(&keys);
        s64.copy_from_slice(&salts);
        let crypt = time_stage(L, batches, || {
            let out = crypt_batch_64(&k64, &s64);
            black_box(&out);
        });
        let engine = CpuEngine::with_a_mode(1, AMode::Scalar);
        let n = 1usize << 20;
        let t0 = Instant::now();
        engine.search_a_multi(0, n, &flat_a, &pat_a)?;
        let engine_ns = t0.elapsed().as_nanos() as f64 / n as f64;
        println!(
            "PROFILE_A width=64 fill={:.1} crypt={:.1} engine1t_ns={:.1} (ns/candidate)",
            fill, crypt, engine_ns
        );
    }
    Ok(())
}

/// `test-des-simd` mode: cross-check the platform SIMD bitslice
/// path against the Phase 6 scalar bitslice ON THIS MACHINE —
/// 25,600 random key/salt cases plus the full 65,536-pair salt
/// sweep. This is the on-device correctness gate for builds
/// that cannot run the trip-core test suite (muse-node, where
/// nothing is compiled). Returns Err on the first mismatch.
pub fn test_des_simd() -> Result<(), BoxErr> {
    use trip_core::des_crypt::ALPHABET;
    if !simd_usable() {
        println!("DES_SIMD_TEST usable=false (no SIMD path on this machine/build)");
        return Ok(());
    }
    let width = SIMD_LANES;
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }
    let mut rng = Lcg(0x243F6A8885A308D3);
    // Random cases: 25,600 total (a whole number of batches at
    // both widths: 100 x 256 = 200 x 128).
    let random_total = 25_600usize;
    let mut checked = 0usize;
    for _ in 0..random_total / width {
        let mut keys = vec![[0u8; 8]; width];
        let mut salts = vec![[0u8; 2]; width];
        for l in 0..width {
            for b in keys[l].iter_mut() {
                *b = rng.next() as u8;
            }
            salts[l] = [
                ALPHABET[(rng.next() % 64) as usize],
                ALPHABET[(rng.next() % 64) as usize],
            ];
        }
        let simd = crypt_batch_simd(&keys, &salts)
            .ok_or("crypt_batch_simd declined despite simd_usable")?;
        for (kc, sc) in keys.chunks(64).zip(salts.chunks(64)) {
            let mut k = [[0u8; 8]; 64];
            let mut s = [[0u8; 2]; 64];
            k.copy_from_slice(kc);
            s.copy_from_slice(sc);
            let scalar = crypt_batch_64(&k, &s);
            for l in 0..64 {
                if simd[checked % width] != scalar[l] {
                    return Err(format!(
                        "DES SIMD mismatch at random case {} key {:02x?}",
                        checked,
                        keys[checked % width]
                    )
                    .into());
                }
                checked += 1;
            }
        }
    }
    // Salt sweep: the Phase 3 construction, all 65,536 pairs.
    let mut sweep_checked = 0usize;
    for chunk in 0..65_536u32 / width as u32 {
        let mut keys = vec![[0u8; 8]; width];
        let mut salts = vec![[0u8; 2]; width];
        for l in 0..width {
            let n = chunk * width as u32 + l as u32;
            let key = [
                b'K',
                (n >> 8) as u8,
                (n & 0xFF) as u8,
                b'3',
                b'x',
                b'9',
                b'Q',
                b'z',
            ];
            keys[l] = key;
            salts[l] = scheme_a_salt(&key);
        }
        let simd = crypt_batch_simd(&keys, &salts)
            .ok_or("crypt_batch_simd declined despite simd_usable")?;
        for (kc, sc) in keys.chunks(64).zip(salts.chunks(64)) {
            let mut k = [[0u8; 8]; 64];
            let mut s = [[0u8; 2]; 64];
            k.copy_from_slice(kc);
            s.copy_from_slice(sc);
            let scalar = crypt_batch_64(&k, &s);
            for l in 0..64 {
                if simd[sweep_checked % width] != scalar[l] {
                    return Err(format!(
                        "DES SIMD mismatch at sweep key {:02x?}",
                        keys[sweep_checked % width]
                    )
                    .into());
                }
                sweep_checked += 1;
            }
        }
    }
    println!(
        "DES_SIMD_TEST lanes={} random_checked={} sweep_checked={} mismatches=0",
        width, checked, sweep_checked
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use trip_core::keymap::counter_to_key;
    use trip_core::trip_sha1::trip_sha1;
    use trip_core::{generate, Trip};

    #[test]
    fn trip_b_bytes_matches_reference() {
        let mut state: u64 = 0x0123456789ABCDEF;
        for c in 0..5000u64 {
            let counter = c * 7919 + 13;
            let key = counter_to_key(counter, CHARSET, 12);
            let want = trip_sha1(&key);
            let got = trip_b_bytes(&key);
            assert_eq!(&got[..], want.as_bytes(), "counter {}", counter);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        }
        let _ = state;
    }

    #[test]
    fn cpu_engine_finds_oracle_hits() {
        // Scheme A over the oracle counter, single- and
        // multi-threaded, must return exactly the oracle hit.
        let pat_a = compile_all(&["^SHUN".to_string()], SchemeKind::A).unwrap();
        let flat_a = FlatPatterns::from_compiled(&pat_a);
        for threads in [1usize, 4] {
            let engine = CpuEngine::new(threads);
            let (hits, total, _) = engine
                .search_a_multi(7_000_000, 200_000, &flat_a, &pat_a)
                .unwrap();
            assert_eq!(total as usize, hits.len());
            assert!(
                hits.contains(&(7_166_759, 0)),
                "threads {} hits {:?}",
                threads,
                hits
            );
            for &(counter, _) in &hits {
                let key = counter_to_key(counter, CHARSET, 8);
                match generate(&key) {
                    Trip::SchemeA(t) => assert!(t.starts_with("SHUN")),
                    other => panic!("unexpected {:?}", other),
                }
            }
        }
        // Scheme B oracle, same idea.
        let pat_b = compile_all(&["^SHUN".to_string()], SchemeKind::B).unwrap();
        let flat_b = FlatPatterns::from_compiled(&pat_b);
        let engine = CpuEngine::new(4);
        let (hits, _, _) = engine
            .search_b_multi(29_000_000, 1_000_000, 12, &flat_b, &pat_b)
            .unwrap();
        assert!(hits.contains(&(29_405_010, 0)), "hits {:?}", hits);
    }

    /// Phase 7 tail-batch gate, brute force: an awkward range
    /// (start 999, length 5,003 — not a multiple of 64, 128 or
    /// 256, and split across 3 threads) searched by both DES
    /// modes must reproduce exactly the hits a per-counter
    /// `generate()` walk finds. No hit may be duplicated or lost
    /// at batch or subrange boundaries.
    #[test]
    fn cpu_engine_a_awkward_range_matches_bruteforce() {
        let pats = compile_all(
            &["SH".to_string(), "^SHU".to_string(), "[Ss]HUN".to_string()],
            SchemeKind::A,
        )
        .unwrap();
        let flat = FlatPatterns::from_compiled(&pats);
        let (start, n) = (999u64, 5_003usize);
        let mut want: Vec<(u64, u32)> = Vec::new();
        for c in start..start + n as u64 {
            let key = counter_to_key(c, CHARSET, 8);
            if let Trip::SchemeA(t) = generate(&key) {
                for (pi, pat) in pats.iter().enumerate() {
                    if pat.matches(t.as_bytes()) {
                        want.push((c, pi as u32));
                    }
                }
            }
        }
        assert!(!want.is_empty(), "brute force found no hits to compare");
        let mut modes = vec![AMode::Scalar];
        if simd_usable() {
            modes.push(AMode::Simd);
        }
        for mode in modes {
            let engine = CpuEngine::with_a_mode(3, mode);
            let (hits, total, _) = engine.search_a_multi(start, n, &flat, &pats).unwrap();
            assert_eq!(total as usize, hits.len());
            assert_eq!(hits, want, "mode {}", mode.label());
        }
    }

    /// Phase 8 gate: the fused path (digit planes + uniform
    /// salt + prefilter) must produce hit lists identical to
    /// the legacy byte-key path, in both DES modes, over an
    /// awkward range, a range straddling the 62^5 salt
    /// boundary (where fused batches decline and the two
    /// paths interleave), and the oracle neighbourhood.
    #[test]
    fn cpu_engine_a_fused_matches_legacy() {
        let pats = compile_all(
            &["SH".to_string(), "^SHU".to_string(), "[Ss]HUN".to_string()],
            SchemeKind::A,
        )
        .unwrap();
        let flat = FlatPatterns::from_compiled(&pats);
        let ranges = [
            (999u64, 5_003usize),
            (62u64.pow(5) - 100_000, 200_011usize),
            (7_000_003, 200_011),
        ];
        let mut modes = vec![AMode::Scalar];
        if simd_usable() {
            modes.push(AMode::Simd);
        }
        for mode in modes {
            for &(start, n) in &ranges {
                let legacy = CpuEngine {
                    threads: 3,
                    a_mode: mode,
                    fused: false,
                };
                let fused_e = CpuEngine {
                    threads: 3,
                    a_mode: mode,
                    fused: true,
                };
                let (h_legacy, _, _) =
                    legacy.search_a_multi(start, n, &flat, &pats).unwrap();
                let (h_fused, _, _) =
                    fused_e.search_a_multi(start, n, &flat, &pats).unwrap();
                assert_eq!(
                    h_fused, h_legacy,
                    "mode {} range {}+{}",
                    mode.label(),
                    start,
                    n
                );
            }
        }
    }

    /// Phase 7 tail-batch gate, larger range: over an awkward
    /// 200,011-counter range the SIMD engine's hit set must equal
    /// the scalar engine's exactly (both at 3 threads).
    #[test]
    fn cpu_engine_a_modes_agree_on_awkward_range() {
        let pats = compile_all(
            &["SH".to_string(), "^SHU".to_string()],
            SchemeKind::A,
        )
        .unwrap();
        let flat = FlatPatterns::from_compiled(&pats);
        let scalar = CpuEngine::with_a_mode(3, AMode::Scalar);
        let (h_scalar, _, _) = scalar
            .search_a_multi(7_000_003, 200_011, &flat, &pats)
            .unwrap();
        assert!(!h_scalar.is_empty());
        if simd_usable() {
            let simd = CpuEngine::with_a_mode(3, AMode::Simd);
            let (h_simd, _, _) = simd
                .search_a_multi(7_000_003, 200_011, &flat, &pats)
                .unwrap();
            assert_eq!(h_scalar, h_simd);
        }
    }
}
