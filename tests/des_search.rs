//! Phase 8 gates for the fused counter-range search
//! (`trip_core::des_search`): the fused batch core (digit
//! key planes + uniform-salt wiring + plane extraction) is
//! compared lane-for-lane against the Phase 6 scalar bitslice
//! and, for the salt sweep, directly against the Phase 1
//! scalar reference. The prefilter is proven a pure
//! optimisation: hit sets with it, without it, and from the
//! legacy byte-key path are identical.

use trip_core::des_bitslice::crypt_batch_64;
use trip_core::des_crypt;
use trip_core::des_search::{
    fused_search_128, fused_search_256, fused_search_64, fused_trips_128, fused_trips_256,
    fused_trips_64, uniform_salt, Prefilter,
};
use trip_core::keymap::{counter_to_key, KeyOdometer, CHARSET};
use trip_core::pattern::{compile_all, CompiledPattern, SchemeKind};
use trip_core::scheme_a_salt;

/// Deterministic PRNG (same LCG family as the other suites).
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

const P5: u64 = 916_132_832; // 62^5, the salt place value

/// Legacy byte-key trips for `[start, start + count)` via
/// the Phase 6 scalar bitslice, in lane order.
fn legacy_trips(start: u64, count: usize) -> Vec<[u8; 10]> {
    let mut out = Vec::with_capacity(count);
    let mut done = 0usize;
    while done < count {
        let batch = (count - done).min(64);
        let mut keys = [[0u8; 8]; 64];
        let mut salts = [[0u8; 2]; 64];
        let mut odo = KeyOdometer::new(CHARSET, 8);
        odo.seek(start + done as u64);
        for l in 0..64 {
            if l < batch {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            } else {
                keys[l] = keys[batch - 1];
                salts[l] = salts[batch - 1];
            }
        }
        let enc = crypt_batch_64(&keys, &salts);
        for l in 0..batch {
            let mut trip = [0u8; 10];
            trip.copy_from_slice(&enc[l][1..11]);
            out.push(trip);
        }
        done += batch;
    }
    out
}

/// Assert the fused trips at one start equal the legacy
/// trips; returns false when the start is (correctly)
/// rejected for a non-uniform salt.
fn check_fused_64(start: u64, count: usize) -> bool {
    match fused_trips_64(start, count) {
        None => {
            // Rejection is only legitimate for a straddling
            // window.
            assert_ne!(
                start / P5,
                (start + 63) / P5,
                "start {} rejected but salt is uniform",
                start
            );
            false
        }
        Some(trips) => {
            assert_eq!(trips, legacy_trips(start, count), "start {}", start);
            true
        }
    }
}

#[test]
fn fused_trips_64_match_legacy_102400() {
    // Directed starts: zero, digit boundaries, the salt
    // boundary approached from both sides, the top of the
    // key space.
    let mut starts: Vec<u64> = vec![0, 1, 61, 62, 63, P5 - 64, P5, P5 + 1, 62u64.pow(8) - 64];
    for k in 1..8u32 {
        let b = 62u64.pow(k);
        // saturating_sub: at k = 1 the boundary 62 has no
        // start a full 64-wide batch below it (plain
        // subtraction underflowed and panicked in debug
        // builds). Start 0 stands in for it: its batch
        // covers the 62 boundary from inside the window.
        starts.extend([b.saturating_sub(64), b, b + 64]);
    }
    let mut checked = 0usize;
    for &s in &starts {
        if check_fused_64(s, 64) {
            checked += 64;
        }
    }
    // Random starts until 102,400 lanes have been compared.
    let mut rng = Lcg(0x243F6A8885A308D3);
    let space = 62u64.pow(8);
    while checked < 102_400 {
        let s = rng.next() % (space - 512);
        if check_fused_64(s, 64) {
            checked += 64;
        }
    }
    assert!(checked >= 102_400);
}

#[test]
fn fused_trips_128_match_legacy_102400() {
    let mut rng = Lcg(0xA5A5A5A55A5A5A5A);
    let space = 62u64.pow(8);
    let mut checked = 0usize;
    while checked < 102_400 {
        let s = rng.next() % (space - 512);
        match fused_trips_128(s, 128) {
            None => assert_ne!(s / P5, (s + 127) / P5),
            Some(trips) => {
                assert_eq!(trips, legacy_trips(s, 128), "start {}", s);
                checked += 128;
            }
        }
    }
}

#[test]
fn fused_trips_256_match_legacy_102400() {
    // On machines without AVX2 the 256-wide entry declines;
    // the width is then covered by the 64/128 gates and the
    // on-device test-des-simd gate. On AVX2 machines the full
    // 102,400-case comparison runs.
    if fused_trips_256(0, 256).is_none() && uniform_salt(0, 256).is_some() {
        return;
    }
    let mut rng = Lcg(0x1122334455667788);
    let space = 62u64.pow(8);
    let mut checked = 0usize;
    while checked < 102_400 {
        let s = rng.next() % (space - 512);
        match fused_trips_256(s, 256) {
            None => assert_ne!(s / P5, (s + 255) / P5),
            Some(trips) => {
                assert_eq!(trips, legacy_trips(s, 256), "start {}", s);
                checked += 256;
            }
        }
    }
}

/// Every salt the fused path can ever see: all 62x62 digit
/// pairs at key positions 1 and 2. Each window is compared
/// against the scalar bitslice, and lane 0 directly against
/// the Phase 1 scalar reference.
#[test]
fn fused_salt_sweep_all_digit_pairs() {
    let p6 = 62u64.pow(6);
    for d1 in 0..62u64 {
        for d2 in 0..62u64 {
            let start = d1 * p6 + d2 * P5 + 12_345;
            let trips = fused_trips_64(start, 64)
                .unwrap_or_else(|| panic!("digits {} {} rejected", d1, d2));
            assert_eq!(trips, legacy_trips(start, 64), "digits {} {}", d1, d2);
            let key = counter_to_key(start, CHARSET, 8);
            let full = des_crypt::crypt(&key, scheme_a_salt(&key));
            assert_eq!(
                &trips[0][..],
                &full.as_bytes()[3..13],
                "digits {} {} vs des_crypt",
                d1,
                d2
            );
        }
    }
}

/// Manual legacy hits (byte-key batch + CPU matcher) for a
/// window, in (lane, pattern) order.
fn legacy_hits(start: u64, count: usize, pats: &[CompiledPattern]) -> Vec<(u64, u32)> {
    let trips = legacy_trips(start, count);
    let mut hits = Vec::new();
    for (l, trip) in trips.iter().enumerate() {
        for (pi, pat) in pats.iter().enumerate() {
            if pat.matches(trip) {
                hits.push((start + l as u64, pi as u32));
            }
        }
    }
    hits
}

fn check_search_equivalence(texts: &[&str], expect_prefilter: bool) {
    let pats = compile_all(&texts.iter().map(|s| s.to_string()).collect::<Vec<_>>(), SchemeKind::A)
        .unwrap();
    let pf = Prefilter::new(&pats);
    assert_eq!(pf.is_some(), expect_prefilter, "patterns {:?}", texts);
    let mut rng = Lcg(0xDEADBEEFCAFEF00D);
    let space = 62u64.pow(8);
    for _ in 0..120 {
        let s = rng.next() % (space - 512);
        let want = legacy_hits(s, 64, &pats);
        let no_pf = fused_search_64(s, 64, &pats, None);
        let with_pf = fused_search_64(s, 64, &pats, pf.as_ref());
        match (no_pf, with_pf) {
            (Some(a), Some(b)) => {
                assert_eq!(a, want, "no-prefilter start {}", s);
                assert_eq!(b, want, "prefilter start {}", s);
            }
            (None, None) => {
                assert_ne!(s / P5, (s + 63) / P5, "start {}", s);
            }
            _ => panic!("fused paths disagree on rejection at {}", s),
        }
        // The 128-wide path must agree too.
        if let Some(h128) = fused_search_128(s, 64, &pats, pf.as_ref()) {
            assert_eq!(h128, want, "128-wide start {}", s);
        }
    }
}

#[test]
fn prefilter_equivalence_prefix() {
    check_search_equivalence(&["^SHUN"], true);
}

#[test]
fn prefilter_equivalence_substring_and_mixed() {
    check_search_equivalence(&["SHUN"], true);
    check_search_equivalence(&["HU2$", "^S", "[Ss]HUN", "U[0123456789]", "z"], true);
    check_search_equivalence(&["^SHUNabcXYc$"], true);
    check_search_equivalence(&["Q[./]", "[ABC][0123456789]c$"], true);
}

#[test]
fn prefilter_declines_wide_patterns() {
    // A 40-char class at every position: no position has
    // popcount <= 16, so the prefilter must decline — and the
    // unfiltered fused search must still be exact.
    check_search_equivalence(
        &["[0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcd]"],
        false,
    );
}

#[test]
fn fused_search_256_matches_legacy() {
    if fused_trips_256(0, 256).is_none() && uniform_salt(0, 256).is_some() {
        return; // no AVX2 on this machine
    }
    let pats = compile_all(&["^SHU".to_string(), "HUN".to_string()], SchemeKind::A).unwrap();
    let pf = Prefilter::new(&pats).expect("prefilter");
    let mut rng = Lcg(0x0F0F0F0F0F0F0F0F);
    let space = 62u64.pow(8);
    for _ in 0..60 {
        let s = rng.next() % (space - 512);
        if let Some(hits) = fused_search_256(s, 256, &pats, Some(&pf)) {
            assert_eq!(hits, legacy_hits(s, 256, &pats), "start {}", s);
        }
    }
}
