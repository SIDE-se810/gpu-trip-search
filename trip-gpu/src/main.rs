//! Host harness for the scheme B (Phase 2) and scheme A (Phase 3)
//! OpenCL kernels.
//!
//! Modes (default: all):
//!   verify       - scheme B dump cross-check + search tests
//!   bench        - scheme B short ^SHUN benchmark
//!   verify-a     - scheme A (straight port) dump cross-check incl. a
//!                  full salt-byte sweep, plus search tests
//!   verify-a-fast- same checks against the SP-table kernel variant
//!   bench-a      - scheme A ^SHUN benchmark, straight then fast
//!   all-a        - verify-a + verify-a-fast + bench-a
//!   search       - Phase 4a session search (see session.rs):
//!                  trip-gpu search --session <dir> --pattern ^SHUN ...
//!                  trip-gpu search --resume <dir>
//!                  Phase 6: `--engine cpu|opencl` (or TRIP_ENGINE)
//!                  selects the backend; the CPU engine needs no
//!                  OpenCL device. `--threads N` / TRIP_THREADS set
//!                  the CPU worker count.
//!   test-multi   - Phase 4a: GPU multi-pattern search vs CPU matcher
//!   test-session - Phase 4a: session/resume equivalence + oracles;
//!                  optional arg = where to keep the scheme B oracle
//!                  session directory
//!   test-session-cpu - Phase 6: the test-session suite against
//!                  the native CPU engine; optional arg = threads
//!   bench-cpu    - Phase 6: CPU engine benchmark, both schemes,
//!                  at the default and logical thread counts.
//!                  Phase 7: scheme A is measured with the
//!                  dispatched DES batch and with scalar forced
//!   bench-patterns - Phase 21: pattern-count sweep (1/4/16
//!                  same-shape patterns, both schemes) plus the
//!                  scheme A prefilter on/off ablation;
//!                  measurement only, no behaviour change.
//!                  Phase 22: BENCH_PATTERNS_SECS long-run knob
//!   test-match-index - Phase 22: exactness gate for the
//!                  indexed scheme B matcher (indexed vs linear
//!                  full hit vectors, both B modes + SJIS)
//!   test-des-simd - Phase 7: on-device cross-check of the SIMD
//!                  bitslice DES path vs the scalar bitslice
//!                  (random cases + full salt sweep); runs
//!                  without OpenCL, used on muse-node
//!   profile-a    - Phase 8: stage-by-stage timing of the
//!                  scheme A CPU batch pipeline (fill / crypt /
//!                  core / transpose+schedule / extraction /
//!                  matching), single-threaded
//!
//! WHEA safety: ykdesk is under GPU stability observation, so the
//! benchmarks keep the cumulative GPU load well under ~60 seconds
//! and never loop indefinitely.

use trip_gpu::session;
use trip_gpu::{FlatPatterns, Gpu, GpuResult, KEY_LEN, KEY_LEN_A};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use trip_core::keymap::{counter_to_key, CHARSET};
use trip_core::trip_sha1::trip_sha1;
use trip_core::{generate, Trip};

fn cpu_trip(counter: u64) -> String {
    let key = counter_to_key(counter, CHARSET, KEY_LEN);
    trip_sha1(&key)
}

fn shun_pattern() -> ([u8; 12], [u8; 12]) {
    let mut expected = *b"SHUN........";
    let mut mask = [0u8; 12];
    mask[..4].copy_from_slice(&[1, 1, 1, 1]);
    expected[4..].copy_from_slice(b"........");
    (expected, mask)
}

fn verify(gpu: &Gpu) -> GpuResult<()> {
    // --- dump cross-check: first 10,000 counters + boundary spread ---
    let mut counters: Vec<u64> = (0..10_000).collect();
    let p62 = |e: u32| 62u64.pow(e);
    counters.extend([
        61,
        62,
        63,
        p62(2) - 1,
        p62(2),
        p62(2) + 1,
        p62(3),
        p62(5) + 7,
        p62(8) + 12_345,
        p62(10) + 999,
        123_456_789,
        999_999_937,
        1 << 32,
        (1 << 40) + 3,
        // 62^11 and 62^12 exceed the u64 counter domain, so
        // they cannot be counters. Entries for them were
        // here before, but pow() wrapped silently in
        // release builds (and would panic in debug), so
        // they cross-checked arbitrary wrapped values
        // instead of the intended boundaries; 62^10 above
        // is the largest in-domain power boundary.
    ]);
    let gpu_trips = gpu.dump(&counters)?;
    let mut mismatches = 0;
    for (i, &c) in counters.iter().enumerate() {
        let cpu = cpu_trip(c);
        if gpu_trips[i] != cpu {
            mismatches += 1;
            if mismatches <= 5 {
                println!(
                    "MISMATCH counter={} gpu={} cpu={}",
                    c, gpu_trips[i], cpu
                );
            }
        }
    }
    println!(
        "DUMP_CHECK compared={} mismatches={}",
        counters.len(),
        mismatches
    );
    if mismatches > 0 {
        return Err(format!("dump cross-check failed: {} mismatches", mismatches).into());
    }

    // --- search: full-mask target outside the searched range -> 0 hits ---
    let target_counter = 5_000_000u64;
    let target_trip = cpu_trip(target_counter);
    let mut expected = [0u8; 12];
    expected.copy_from_slice(target_trip.as_bytes());
    let full_mask = [1u8; 12];
    let (hits, total, _) = gpu.search(0, 1_048_576, &expected, &full_mask, Some(256))?;
    println!(
        "SEARCH_NEGATIVE range=0..1048576 target_counter={} hits={} total={}",
        target_counter,
        hits.len(),
        total
    );
    if total != 0 {
        return Err("negative search unexpectedly reported hits".into());
    }

    // --- search: range containing the target -> exactly that hit ---
    let (hits, total, _) = gpu.search(4_999_000, 2_048, &expected, &full_mask, Some(256))?;
    println!(
        "SEARCH_POSITIVE hits={:?} total={}",
        hits, total
    );
    if hits != vec![target_counter] {
        return Err("positive search did not return exactly the target counter".into());
    }

    // --- search: ^SHUN over the first 1M counters (hits unlikely) ---
    let (expected, mask) = shun_pattern();
    let (hits, total, _) = gpu.search(0, 1_048_576, &expected, &mask, Some(256))?;
    println!("SEARCH_SHUN_1M hits={} total={}", hits.len(), total);
    for &h in &hits {
        let trip = cpu_trip(h);
        let key = counter_to_key(h, CHARSET, KEY_LEN);
        println!(
            "SEARCH_SHUN_1M_HIT counter={} key={} trip={} cpu_verified={}",
            h,
            String::from_utf8_lossy(&key),
            trip,
            trip.starts_with("SHUN")
        );
    }
    Ok(())
}

fn bench(gpu: &Gpu) -> GpuResult<()> {
    let (expected, mask) = shun_pattern();
    let mut gpu_seconds = 0f64;

    // Work-group size probe: 2^23 counters each.
    let probe_n = 1usize << 23;
    let mut best_wg = 256usize;
    let mut best_rate = 0f64;
    for wg in [64usize, 128, 256, 512] {
        let (_, _, t) = match gpu.search(0, probe_n, &expected, &mask, Some(wg)) {
            Ok(r) => r,
            Err(e) => {
                // e.g. wg=512 exceeds this kernel's max work-group size
                // on gfx1101 (CL_INVALID_WORK_GROUP_SIZE); skip it.
                println!("WG_PROBE wg={} skipped: {}", wg, e);
                continue;
            }
        };
        gpu_seconds += t.as_secs_f64();
        let rate = probe_n as f64 / t.as_secs_f64();
        println!(
            "WG_PROBE wg={} n={} secs={:.3} mtrips={:.1}",
            wg,
            probe_n,
            t.as_secs_f64(),
            rate / 1e6
        );
        if rate > best_rate {
            best_rate = rate;
            best_wg = wg;
        }
    }
    println!("WG_BEST wg={} mtrips={:.1}", best_wg, best_rate / 1e6);

    // Main bench: aim for ~12 s of GPU time, but keep the cumulative
    // total (probes included) under ~50 s. The run is chunked into
    // 2^30-counter enqueues: a single global size above the device
    // limit is rejected (CL_INVALID_GLOBAL_WORK_SIZE), and short
    // chunks also stay well clear of the Windows TDR watchdog.
    let budget = (50.0 - gpu_seconds).max(5.0);
    let target_secs = 12.0f64.min(budget);
    let mut n = ((best_rate * target_secs) as usize).max(1 << 24);
    n = n.min(1usize << 34);
    n -= n % best_wg;
    let chunk = 1usize << 30;
    let mut hits: Vec<u64> = Vec::new();
    let mut total: u32 = 0;
    let mut kernel_secs = 0f64;
    let mut done = 0usize;
    while done < n {
        let cur = chunk.min(n - done);
        let (h, tot, t) = gpu.search(done as u64, cur, &expected, &mask, Some(best_wg))?;
        hits.extend(h);
        total += tot;
        kernel_secs += t.as_secs_f64();
        gpu_seconds += t.as_secs_f64();
        done += cur;
        if gpu_seconds > 50.0 {
            println!("BENCH_STOP budget exceeded after {} counters", done);
            n = done;
            break;
        }
    }
    let rate = n as f64 / kernel_secs;
    println!(
        "BENCH wg={} range={} chunks={} secs={:.3} mtrips={:.1} total_gpu_secs={:.1}",
        best_wg,
        n,
        (n + chunk - 1) / chunk,
        kernel_secs,
        rate / 1e6,
        gpu_seconds
    );
    println!("BENCH_HITS stored={} total={}", hits.len(), total);
    // CPU-verify EVERY reported hit with trip-core before trusting it.
    let mut verify_failures = 0;
    for &h in &hits {
        if !cpu_trip(h).starts_with("SHUN") {
            verify_failures += 1;
        }
    }
    println!(
        "BENCH_HITS_CPU_VERIFIED checked={} failures={}",
        hits.len(),
        verify_failures
    );
    let mut sorted = hits.clone();
    sorted.sort_unstable();
    for &h in sorted.iter().take(10) {
        let trip = cpu_trip(h);
        let key = counter_to_key(h, CHARSET, KEY_LEN);
        println!(
            "BENCH_HIT counter={} key={} trip={} cpu_verified={}",
            h,
            String::from_utf8_lossy(&key),
            trip,
            trip.starts_with("SHUN")
        );
    }
    if let Some(&first) = sorted.first() {
        let trip = cpu_trip(first);
        let key = counter_to_key(first, CHARSET, KEY_LEN);
        println!(
            "FIRST_SHUN_HIT counter={} key={} trip={}",
            first,
            String::from_utf8_lossy(&key),
            trip
        );
    }
    Ok(())
}

fn cpu_trip_a(counter: u64) -> String {
    let key = counter_to_key(counter, CHARSET, KEY_LEN_A);
    cpu_trip_a_key(&key)
}

fn cpu_trip_a_key(key: &[u8]) -> String {
    match generate(key) {
        Trip::SchemeA(t) => t,
        other => panic!("expected SchemeA for key {:?}, got {:?}", key, other),
    }
}

fn shun_pattern_a() -> ([u8; 10], [u8; 10]) {
    let expected = *b"SHUN......";
    let mut mask = [0u8; 10];
    mask[..4].copy_from_slice(&[1, 1, 1, 1]);
    (expected, mask)
}

fn verify_a(gpu: &Gpu, fast: bool) -> GpuResult<()> {
    let label = if fast { "A_FAST" } else { "A" };

    // --- dump cross-check: first 10,000 counters + boundary spread ---
    let mut counters: Vec<u64> = (0..10_000).collect();
    let p62 = |e: u32| 62u64.pow(e);
    counters.extend([
        61,
        62,
        63,
        p62(2) - 1,
        p62(2),
        p62(2) + 1,
        p62(3),
        p62(4) + 7,
        p62(5) + 12_345,
        p62(6) + 999,
        p62(7) - 1,
        p62(7),
        p62(7) + 54_321,
        123_456_789,
        999_999_937,
        1 << 32,
        (1 << 40) + 3,
        p62(8) - 1,
    ]);
    let gpu_trips = gpu.dump_a(&counters, fast)?;
    let mut mismatches = 0;
    for (i, &c) in counters.iter().enumerate() {
        let cpu = cpu_trip_a(c);
        if gpu_trips[i] != cpu {
            mismatches += 1;
            if mismatches <= 5 {
                println!(
                    "{}_MISMATCH counter={} gpu={} cpu={}",
                    label, c, gpu_trips[i], cpu
                );
            }
        }
    }
    println!(
        "{}_DUMP_CHECK compared={} mismatches={}",
        label,
        counters.len(),
        mismatches
    );
    if mismatches > 0 {
        return Err(format!("{} dump cross-check failed", label).into());
    }

    // --- known-answer checks via the explicit-key path (Phase 0
    // published anchors; "Wikipedia" is 9 bytes and truncates to its
    // first 8 bytes, "istrip" is NUL-padded) ---
    let kats: [(&[u8], &str); 3] = [
        (b"istrip\0\0", "/WG5qp963c"),
        (b"password", "ozOtJW9BFA"),
        (b"Wikipedi", "Ig9vRBfuyA"),
    ];
    let mut kat_keys: Vec<u8> = Vec::new();
    for (k, _) in &kats {
        kat_keys.extend_from_slice(k);
    }
    let kat_gpu = gpu.dump_a_keys(&kat_keys, fast)?;
    for (i, (k, expected)) in kats.iter().enumerate() {
        let cpu = cpu_trip_a_key(k);
        println!(
            "{}_KAT key={:?} gpu={} cpu={} expected={} ok={}",
            label,
            String::from_utf8_lossy(k),
            kat_gpu[i],
            cpu,
            expected,
            kat_gpu[i] == *expected && cpu == *expected
        );
        if kat_gpu[i] != *expected {
            return Err(format!("{} KAT failed for key {:?}", label, k).into());
        }
    }

    // --- salt sweep: EVERY (byte1, byte2) pair at key positions 1..2
    // with a fixed filler, plus 4096 fully random keys. The counter
    // charset can never produce the salt-normalisation edge bytes
    // (':'..'@', '['..'`', out-of-range), so they are swept here
    // through the explicit-key path. ---
    let mut keys: Vec<u8> = Vec::new();
    for b1 in 0..=255u16 {
        for b2 in 0..=255u16 {
            keys.extend_from_slice(&[b'K', b1 as u8, b2 as u8, b'3', b'x', b'9', b'Q', b'z']);
        }
    }
    let mut state: u64 = 0x243F6A8885A308D3;
    for _ in 0..4096 {
        for _ in 0..8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            keys.push((state >> 33) as u8);
        }
    }
    let n_keys = keys.len() / KEY_LEN_A;
    let gpu_trips = gpu.dump_a_keys(&keys, fast)?;
    let mut mismatches = 0;
    for i in 0..n_keys {
        let key = &keys[i * KEY_LEN_A..(i + 1) * KEY_LEN_A];
        let cpu = cpu_trip_a_key(key);
        if gpu_trips[i] != cpu {
            mismatches += 1;
            if mismatches <= 5 {
                println!(
                    "{}_SALT_MISMATCH key={:02x?} gpu={} cpu={}",
                    label, key, gpu_trips[i], cpu
                );
            }
        }
    }
    println!(
        "{}_SALT_SWEEP compared={} mismatches={}",
        label, n_keys, mismatches
    );
    if mismatches > 0 {
        return Err(format!("{} salt sweep failed", label).into());
    }

    // --- search: full-mask target outside the searched range -> 0 hits ---
    let target_counter = 3_000_000u64;
    let target_trip = cpu_trip_a(target_counter);
    let mut expected = [0u8; 10];
    expected.copy_from_slice(target_trip.as_bytes());
    let full_mask = [1u8; 10];
    let (hits, total, _) = gpu.search_a(0, 1_048_576, &expected, &full_mask, Some(256), fast)?;
    println!(
        "{}_SEARCH_NEGATIVE range=0..1048576 target_counter={} hits={} total={}",
        label,
        target_counter,
        hits.len(),
        total
    );
    if total != 0 {
        return Err("negative search unexpectedly reported hits".into());
    }

    // --- search: range containing the target -> exactly that hit ---
    let (hits, total, _) = gpu.search_a(2_999_000, 2_048, &expected, &full_mask, Some(256), fast)?;
    println!("{}_SEARCH_POSITIVE hits={:?} total={}", label, hits, total);
    if hits != vec![target_counter] {
        return Err("positive search did not return exactly the target counter".into());
    }

    // --- search: ^SHUN over the first 1M counters (hits unlikely) ---
    let (expected, mask) = shun_pattern_a();
    let (hits, total, _) = gpu.search_a(0, 1_048_576, &expected, &mask, Some(256), fast)?;
    println!("{}_SEARCH_SHUN_1M hits={} total={}", label, hits.len(), total);
    for &h in &hits {
        let trip = cpu_trip_a(h);
        let key = counter_to_key(h, CHARSET, KEY_LEN_A);
        println!(
            "{}_SEARCH_SHUN_1M_HIT counter={} key={} trip={} cpu_verified={}",
            label,
            h,
            String::from_utf8_lossy(&key),
            trip,
            trip.starts_with("SHUN")
        );
        if !trip.starts_with("SHUN") {
            return Err("SHUN search hit failed CPU verification".into());
        }
    }
    Ok(())
}

fn bench_a_variant(
    gpu: &Gpu,
    fast: bool,
    gpu_seconds_so_far: f64,
) -> GpuResult<f64> {
    let label = if fast { "A_FAST" } else { "A" };
    let (expected, mask) = shun_pattern_a();
    let mut gpu_seconds = gpu_seconds_so_far;

    // Work-group size probe: 2^20 counters each (DES is far slower
    // than SHA-1, so keep probes small).
    let probe_n = 1usize << 20;
    let mut best_wg = 256usize;
    let mut best_rate = 0f64;
    for wg in [64usize, 128, 256] {
        let (_, _, t) = gpu.search_a(0, probe_n, &expected, &mask, Some(wg), fast)?;
        gpu_seconds += t.as_secs_f64();
        let rate = probe_n as f64 / t.as_secs_f64();
        println!(
            "{}_WG_PROBE wg={} n={} secs={:.3} mtrips={:.2}",
            label,
            wg,
            probe_n,
            t.as_secs_f64(),
            rate / 1e6
        );
        if rate > best_rate {
            best_rate = rate;
            best_wg = wg;
        }
    }
    println!("{}_WG_BEST wg={} mtrips={:.2}", label, best_wg, best_rate / 1e6);

    // Main bench: ~6 s of kernel time for this variant, chunked into
    // 2^30-counter enqueues (same TDR hygiene as scheme B).
    let target_secs = 6.0f64;
    let mut n = ((best_rate * target_secs) as usize).max(1 << 24);
    n = n.min(1usize << 33);
    n -= n % best_wg;
    let chunk = 1usize << 30;
    let mut hits: Vec<u64> = Vec::new();
    let mut total: u32 = 0;
    let mut kernel_secs = 0f64;
    let mut done = 0usize;
    while done < n {
        let cur = chunk.min(n - done);
        let (h, tot, t) = gpu.search_a(done as u64, cur, &expected, &mask, Some(best_wg), fast)?;
        hits.extend(h);
        total += tot;
        kernel_secs += t.as_secs_f64();
        gpu_seconds += t.as_secs_f64();
        done += cur;
        if gpu_seconds > 45.0 {
            println!("{}_BENCH_STOP budget exceeded after {} counters", label, done);
            n = done;
            break;
        }
    }
    let rate = n as f64 / kernel_secs;
    println!(
        "{}_BENCH wg={} range={} chunks={} secs={:.3} mtrips={:.2} total_gpu_secs={:.1}",
        label,
        best_wg,
        n,
        (n + chunk - 1) / chunk,
        kernel_secs,
        rate / 1e6,
        gpu_seconds
    );
    println!("{}_BENCH_HITS stored={} total={}", label, hits.len(), total);
    // CPU-verify EVERY reported hit with trip-core before trusting it.
    let mut verify_failures = 0;
    for &h in &hits {
        if !cpu_trip_a(h).starts_with("SHUN") {
            verify_failures += 1;
        }
    }
    println!(
        "{}_BENCH_HITS_CPU_VERIFIED checked={} failures={}",
        label,
        hits.len(),
        verify_failures
    );
    if verify_failures > 0 {
        return Err(format!("{} bench hits failed CPU verification", label).into());
    }
    let mut sorted = hits.clone();
    sorted.sort_unstable();
    for &h in sorted.iter().take(10) {
        let trip = cpu_trip_a(h);
        let key = counter_to_key(h, CHARSET, KEY_LEN_A);
        println!(
            "{}_BENCH_HIT counter={} key={} trip={}",
            label,
            h,
            String::from_utf8_lossy(&key),
            trip
        );
    }
    if let Some(&first) = sorted.first() {
        let trip = cpu_trip_a(first);
        let key = counter_to_key(first, CHARSET, KEY_LEN_A);
        println!(
            "{}_FIRST_SHUN_HIT counter={} key={} trip={}",
            label,
            first,
            String::from_utf8_lossy(&key),
            trip
        );
    }
    Ok(gpu_seconds)
}

fn bench_a(gpu: &Gpu) -> GpuResult<()> {
    let used = bench_a_variant(gpu, false, 0.0)?;
    bench_a_variant(gpu, true, used)?;
    Ok(())
}

/// Phase 13 performance gate: SJIS-mode throughput vs 62-mode,
/// same pattern (`zzzzzzzz`, hit-free), same backends, measured
/// back to back. GPU chunks mirror bench.rs (B 2^28, A 2^26);
/// CPU chunks are the CPU session defaults. One warm-up chunk
/// per line, excluded from the numbers.
fn bench_space(
    backend: &dyn session::ChunkBackend,
    scheme: trip_core::pattern::SchemeKind,
    space: &trip_core::keyspace::KeySpace,
    chunk: usize,
    chunks: usize,
) -> GpuResult<f64> {
    use trip_core::pattern::{Pattern, SchemeKind};
    let compiled = vec![Pattern::parse("zzzzzzzz")
        .and_then(|p| p.compile(scheme))
        .map_err(|e| format!("bench pattern: {}", e))?];
    let flat = FlatPatterns::from_compiled(&compiled);
    let mut counters = 0u64;
    let mut secs = 0f64;
    for i in 0..=chunks {
        let start = i as u64 * chunk as u64;
        let (_, total, dur) = match scheme {
            SchemeKind::B => backend.search_b_multi(start, chunk, space, &flat, &compiled)?,
            SchemeKind::A => backend.search_a_multi(start, chunk, space, &flat, &compiled)?,
        };
        if total != 0 {
            return Err("sjis-bench pattern produced hits; refusing to report a rate".into());
        }
        if i > 0 {
            counters += chunk as u64;
            secs += dur.as_secs_f64();
        }
    }
    Ok(counters as f64 / secs)
}

fn sjis_bench(gpu: &Gpu) -> GpuResult<()> {
    use trip_core::keyspace::KeySpace;
    use trip_core::pattern::SchemeKind;
    let alnum_b = KeySpace::Alnum62 { key_len: 12 };
    let alnum_a = KeySpace::Alnum62 { key_len: 8 };
    let sjis_b = KeySpace::from_config("sjis", 12, 12).ok_or("sjis B space")?;
    let sjis_a = KeySpace::from_config("sjis", 10, 8).ok_or("sjis A space")?;

    let gb62 = bench_space(gpu, SchemeKind::B, &alnum_b, 1 << 28, 2)?;
    let gbsj = bench_space(gpu, SchemeKind::B, &sjis_b, 1 << 28, 2)?;
    let ga62 = bench_space(gpu, SchemeKind::A, &alnum_a, 1 << 26, 2)?;
    let gasj = bench_space(gpu, SchemeKind::A, &sjis_a, 1 << 26, 2)?;
    println!("SJIS_BENCH GPU_B_62 {:.1} M/s", gb62 / 1e6);
    println!("SJIS_BENCH GPU_B_SJIS {:.1} M/s", gbsj / 1e6);
    println!("SJIS_BENCH GPU_A_62 {:.1} M/s", ga62 / 1e6);
    println!("SJIS_BENCH GPU_A_SJIS {:.1} M/s", gasj / 1e6);

    let cpu = trip_gpu::cpu_engine::CpuEngine::new(16);
    let cb62 = bench_space(&cpu, SchemeKind::B, &alnum_b, 1 << 22, 3)?;
    let cbsj = bench_space(&cpu, SchemeKind::B, &sjis_b, 1 << 22, 3)?;
    let ca62 = bench_space(&cpu, SchemeKind::A, &alnum_a, 1 << 25, 1)?;
    let casj = bench_space(&cpu, SchemeKind::A, &sjis_a, 1 << 25, 1)?;
    println!("SJIS_BENCH CPU_B_62 {:.2} M/s", cb62 / 1e6);
    println!("SJIS_BENCH CPU_B_SJIS {:.2} M/s", cbsj / 1e6);
    println!("SJIS_BENCH CPU_A_62 {:.2} M/s", ca62 / 1e6);
    println!("SJIS_BENCH CPU_A_SJIS {:.2} M/s", casj / 1e6);
    Ok(())
}

/// Phase 16 performance gate: symbol-mode throughput vs
/// 62-mode, same harness as [`sjis_bench`].
fn symbols_bench(gpu: &Gpu) -> GpuResult<()> {
    use trip_core::keyspace::KeySpace;
    use trip_core::pattern::SchemeKind;
    let alnum_b = KeySpace::Alnum62 { key_len: 12 };
    let alnum_a = KeySpace::Alnum62 { key_len: 8 };
    let sym_b = KeySpace::from_config("symbols", 12, 12).ok_or("symbols B space")?;
    let sym_a = KeySpace::from_config("symbols", 10, 8).ok_or("symbols A space")?;

    let gb62 = bench_space(gpu, SchemeKind::B, &alnum_b, 1 << 28, 2)?;
    let gbsy = bench_space(gpu, SchemeKind::B, &sym_b, 1 << 28, 2)?;
    let ga62 = bench_space(gpu, SchemeKind::A, &alnum_a, 1 << 26, 2)?;
    let gasy = bench_space(gpu, SchemeKind::A, &sym_a, 1 << 26, 2)?;
    println!("SYMBOLS_BENCH GPU_B_62 {:.1} M/s", gb62 / 1e6);
    println!("SYMBOLS_BENCH GPU_B_SYM {:.1} M/s", gbsy / 1e6);
    println!("SYMBOLS_BENCH GPU_A_62 {:.1} M/s", ga62 / 1e6);
    println!("SYMBOLS_BENCH GPU_A_SYM {:.1} M/s", gasy / 1e6);

    let cpu = trip_gpu::cpu_engine::CpuEngine::new(16);
    let cb62 = bench_space(&cpu, SchemeKind::B, &alnum_b, 1 << 22, 3)?;
    let cbsy = bench_space(&cpu, SchemeKind::B, &sym_b, 1 << 22, 3)?;
    let ca62 = bench_space(&cpu, SchemeKind::A, &alnum_a, 1 << 25, 1)?;
    let casy = bench_space(&cpu, SchemeKind::A, &sym_a, 1 << 25, 1)?;
    println!("SYMBOLS_BENCH CPU_B_62 {:.2} M/s", cb62 / 1e6);
    println!("SYMBOLS_BENCH CPU_B_SYM {:.2} M/s", cbsy / 1e6);
    println!("SYMBOLS_BENCH CPU_A_62 {:.2} M/s", ca62 / 1e6);
    println!("SYMBOLS_BENCH CPU_A_SYM {:.2} M/s", casy / 1e6);
    Ok(())
}

fn main() -> GpuResult<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    // Modes that must be able to run WITHOUT an OpenCL device are
    // dispatched before the Gpu is constructed (Phase 6): the
    // session CLI selects its backend itself (OpenCL only when
    // the engine says so), and the CPU self-test / benchmark never
    // touch OpenCL.
    if mode == "search" {
        return session::run_cli_dispatch();
    }
    if mode == "test-sjis-cpu" {
        let threads = std::env::args()
            .nth(2)
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(trip_gpu::cpu_engine::default_threads);
        println!("SJIS_CPU_TEST threads={}", threads);
        let engine = trip_gpu::cpu_engine::CpuEngine::new(threads);
        session::test_sjis_bruteforce(&engine)?;
        return session::test_session_sjis_cpu(threads);
    }
    if mode == "test-symbols-cpu" {
        let threads = std::env::args()
            .nth(2)
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(trip_gpu::cpu_engine::default_threads);
        println!("SYMBOLS_CPU_TEST threads={}", threads);
        let engine = trip_gpu::cpu_engine::CpuEngine::new(threads);
        session::test_symbols_bruteforce(&engine)?;
        return session::test_session_symbols_cpu(threads);
    }
    if mode == "test-session-cpu" {
        let threads = std::env::args()
            .nth(2)
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(trip_gpu::cpu_engine::default_threads);
        println!("CPU_SESSION_TEST threads={}", threads);
        println!(
            "CPU_A_MODE {}",
            trip_gpu::cpu_engine::CpuEngine::new(threads).a_mode().label()
        );
        return session::test_session_cpu(threads);
    }
    if mode == "bench-cpu" {
        return trip_gpu::cpu_engine::bench_cpu();
    }
    if mode == "bench-patterns" {
        return trip_gpu::cpu_engine::bench_patterns();
    }
    if mode == "test-match-index" {
        return trip_gpu::cpu_engine::test_match_index();
    }
    if mode == "test-des-simd" {
        return trip_gpu::cpu_engine::test_des_simd();
    }
    if mode == "test-sha1-simd" {
        return trip_gpu::cpu_engine::test_sha1_simd();
    }
    if mode == "test-sha1-fused" {
        return trip_gpu::cpu_engine::test_sha1_fused();
    }
    if mode == "profile-a" {
        return trip_gpu::cpu_engine::profile_a();
    }
    if mode == "profile-b" {
        return trip_gpu::cpu_engine::profile_b();
    }
    // Device preference (Phase 5 port): TRIP_DEVICE=cpu|gpu|<name
    // substring>; unset = first device of the default platform.
    // Linux runs on Mint / muse-node use TRIP_DEVICE=cpu (POCL).
    let pref = std::env::var("TRIP_DEVICE").ok();
    let (gpu, device_name) = Gpu::new_select(pref.as_deref())?;
    println!("DEVICE {}", device_name);
    if mode == "test-multi" {
        return session::test_multi(&gpu);
    }
    if mode == "test-session" {
        let out = std::env::args().nth(2).map(PathBuf::from);
        return session::test_session(&gpu, out);
    }
    if mode == "test-sjis-gpu" {
        session::test_sjis_bruteforce(&gpu)?;
        return session::test_session_sjis(&gpu);
    }
    if mode == "test-symbols-gpu" {
        session::test_symbols_bruteforce(&gpu)?;
        return session::test_session_symbols(&gpu);
    }
    if mode == "sjis-bench" {
        return sjis_bench(&gpu);
    }
    if mode == "symbols-bench" {
        return symbols_bench(&gpu);
    }
    if mode == "verify" || mode == "all" {
        verify(&gpu)?;
    }
    if mode == "bench" || mode == "all" {
        bench(&gpu)?;
    }
    if mode == "verify-a" || mode == "all-a" {
        verify_a(&gpu, false)?;
    }
    if mode == "verify-a-fast" || mode == "all-a" {
        verify_a(&gpu, true)?;
    }
    if mode == "bench-a" || mode == "all-a" {
        bench_a(&gpu)?;
    }
    println!("DONE mode={}", mode);
    Ok(())
}
