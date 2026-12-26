//! Fused counter-range DES search (Phase 8): scheme A batches
//! whose candidates are `LANES` consecutive counters, evaluated
//! without ever materialising byte keys.
//!
//! The Phase 7 profile (see `hidden_files/phase8-log.md`)
//! showed the batch pipeline spending ~22% of its time in the
//! two bit transpositions + salt-plane construction and ~9% in
//! the engine's per-candidate fill (odometer walk + key copy +
//! `scheme_a_salt`, which heap-allocates per candidate). This
//! module removes those stages for the search's actual input
//! distribution:
//!
//! - **Key planes from digits.** A counter's key is its base-62
//!   digit expansion over [`CHARSET`]. Within one batch, digit
//!   `i` is a step function of the lane index (constant runs of
//!   `62^(7-i)`), so each key bit plane is a handful of masked
//!   constant segments — or, for the units digit, one entry of
//!   a 62-entry table. No transpose-in, no `key_to_u64`.
//! - **Uniform salt as wiring.** The scheme A salt is key bytes
//!   1 and 2 (charset bytes are never altered by
//!   [`crate::scheme_a_salt`]'s normalisation — none of
//!   `0-9A-Za-z` falls in its replacement ranges), i.e. digits
//!   1 and 2, whose place values are `62^6` and `62^5`. A batch
//!   that does not straddle a multiple of `62^5` therefore has
//!   ONE salt for all lanes; the crypt salt perturbation is
//!   then a fixed permutation of the E expansion and folds
//!   into the wiring ([`crate::des_bitslice_simd::e_src_for_salt`]).
//!   Straddling batches (one per ~3.6M batches of 256) make the
//!   fused entry points return `None`; the caller falls back
//!   to the Phase 6/7 byte-key path for that batch.
//! - **Zero block.** Crypt encrypts the zero block, so the
//!   core starts from the zero state — no block transpose.
//! - **Plane-form prefilter + survivor extraction.** Instead
//!   of transposing all results out and matching every lane,
//!   a [`Prefilter`] built from the compiled patterns evaluates
//!   the most-constrained pattern positions directly on the
//!   output planes, producing a surviving-lane mask; only
//!   survivors get their trip extracted and run through the
//!   full [`CompiledPattern::matches`]. The prefilter is a
//!   proven necessary condition (see [`Prefilter`]), so hit
//!   sets are identical with and without it.
//!
//! Everything here is gated lane-for-lane against
//! [`crate::des_bitslice::crypt_batch_64`] and the Phase 1
//! scalar reference in `tests/des_search.rs`.

use crate::des_bitslice_simd::{crypt_planes_from_key_planes, e_src_for_salt, Plane};
use crate::des_crypt::{salt_value, ALPHABET};
use crate::keymap::CHARSET;
use crate::pattern::{CompiledPattern, SchemeKind};
use std::sync::OnceLock;
use wide::{u64x2, u64x4};

/// Place values of the 8 key digits: `PLACES[i] = 62^(7-i)`.
const PLACES: [u64; 8] = {
    let mut p = [0u64; 8];
    let mut i = 0usize;
    while i < 8 {
        p[i] = 62u64.pow(7 - i as u32);
        i += 1;
    }
    p
};

/// Digit `i` (0 = most significant) of `counter` in base 62 —
/// exactly the digit [`crate::keymap::counter_to_key`] places
/// at key position `i`.
fn digit_at(counter: u64, i: usize) -> u64 {
    (counter / PLACES[i]) % 62
}

/// The salt value shared by all `lanes` counters starting at
/// `start`, or `None` if the window straddles a multiple of
/// `62^5` (where digit 2, hence the salt, changes). The salt
/// bytes are `CHARSET[digit 1]` and `CHARSET[digit 2]`: for
/// charset keys [`crate::scheme_a_salt`] returns key bytes 1
/// and 2 unchanged (see module docs).
pub fn uniform_salt(start: u64, lanes: usize) -> Option<u32> {
    if lanes == 0 {
        return None;
    }
    let last = start + (lanes - 1) as u64;
    if start / PLACES[2] != last / PLACES[2] {
        return None;
    }
    let b1 = CHARSET[digit_at(start, 1) as usize];
    let b2 = CHARSET[digit_at(start, 2) as usize];
    Some(salt_value([b1, b2]))
}

/// Plane words for the units digit (key byte 7): `T7[s][k]` is
/// the 64-lane word of key-plane `8*7 + k` (character bit `6-k`
/// of the key byte) for a word group whose first counter has
/// units digit `s`. Lane `l` of the group has digit
/// `(s + l) % 62`, so the whole word is a table lookup.
fn t7_table() -> &'static [[u64; 7]; 62] {
    static TABLE: OnceLock<[[u64; 7]; 62]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0u64; 7]; 62];
        for (s, row) in t.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                let mut word = 0u64;
                for l in 0..64usize {
                    let ch = CHARSET[(s + l) % 62];
                    if (ch >> (6 - k)) & 1 == 1 {
                        word |= 1 << l;
                    }
                }
                *cell = word;
            }
        }
        t
    })
}

/// Key bit planes for the `V::LANES` consecutive counters
/// starting at `start`, in exactly the layout
/// [`crate::des_bitslice::crypt_batch_64`] builds by
/// transposing `key_to_u64` outputs: plane `8*i + k`
/// (`k = 0..7`) is character bit `6 - k` of key byte `i`
/// across lanes, and plane `8*i + 7` (the DES parity slot) is
/// zero.
pub fn key_planes_from_start<V: Plane>(start: u64) -> [V; 64] {
    let mut words = [[0u64; 4]; 64];
    for w in 0..V::WORDS {
        let c0 = start + (64 * w) as u64;
        for i in 0..8usize {
            if i == 7 {
                let table = t7_table();
                let s = (c0 % 62) as usize;
                for k in 0..7 {
                    words[8 * i + k][w] = table[s][k];
                }
            } else {
                // Digit i is a step function with runs of
                // PLACES[i]; walk its (at most 3) segments
                // inside this 64-lane word.
                let p = PLACES[i];
                let mut seg = [0u64; 7];
                let mut l = 0usize;
                while l < 64 {
                    let c = c0 + l as u64;
                    let d = ((c / p) % 62) as usize;
                    let rem = c % p;
                    let run = if rem == 0 { p } else { p - rem };
                    let run = run.min((64 - l) as u64) as usize;
                    let mask = if run == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << run) - 1) << l
                    };
                    let ch = CHARSET[d];
                    for (k, word) in seg.iter_mut().enumerate() {
                        if (ch >> (6 - k)) & 1 == 1 {
                            *word |= mask;
                        }
                    }
                    l += run;
                }
                for k in 0..7 {
                    words[8 * i + k][w] = seg[k];
                }
            }
        }
    }
    let mut planes = [V::default(); 64];
    for (i, pl) in planes.iter_mut().enumerate() {
        *pl = V::from_words(&words[i][..V::WORDS]);
    }
    planes
}

/// One bit source of an encoded character: either a result bit
/// plane or a constant zero. (Encoded char 10 of the crypt
/// output — trip position 9 — has its two low bits hard-wired
/// to zero, because the encoding is `(result & 0xF) << 2`.)
#[derive(Debug, Clone, Copy)]
enum Src {
    Plane(usize),
    Zero,
}

/// The 6 bit sources of trip position `pos`, in value-bit
/// order (source `t` carries value bit `5 - t`). Trip position
/// `p` is encoded char `p + 1`; encoded char `j`'s value bit
/// `5 - t` is result bit `63 - 6*j - t`, i.e. plane
/// `6*j + t`.
fn char_sources(pos: usize) -> [Src; 6] {
    if pos < 9 {
        let j = pos + 1;
        let mut s = [Src::Zero; 6];
        for (t, src) in s.iter_mut().enumerate() {
            *src = Src::Plane(6 * j + t);
        }
        s
    } else {
        [
            Src::Plane(60),
            Src::Plane(61),
            Src::Plane(62),
            Src::Plane(63),
            Src::Zero,
            Src::Zero,
        ]
    }
}

/// Extract lane `lane`'s 10-char scheme A trip from the
/// output planes — the per-lane equivalent of the encoded
/// output's chars `[1..11]`.
pub fn extract_trip<V: Plane>(planes: &[V; 64], lane: usize) -> [u8; 10] {
    let w = lane / 64;
    let b = lane % 64;
    let mut trip = [0u8; 10];
    for (p, ch) in trip.iter_mut().enumerate() {
        let sources = char_sources(p);
        let mut v = 0usize;
        for (t, src) in sources.iter().enumerate() {
            let bit = match src {
                Src::Plane(idx) => (planes[*idx].word(w) >> b) & 1,
                Src::Zero => 0,
            };
            v |= (bit as usize) << (5 - t);
        }
        *ch = ALPHABET[v];
    }
    trip
}

/// Membership word: bit `l` of the result is set iff lane
/// `64*w + l`'s character at the position described by
/// `sources` has its 6-bit value in `mask` (bit `v` of `mask`
/// = value `v` allowed). This is the exact boolean function
/// "char in set", evaluated on planes.
fn membership<V: Plane>(planes: &[V; 64], sources: &[Src; 6], mask: u64, w: usize) -> u64 {
    let mut pos = [0u64; 6];
    let mut neg = [0u64; 6];
    for (t, src) in sources.iter().enumerate() {
        if let Src::Plane(idx) = src {
            pos[t] = planes[*idx].word(w);
            neg[t] = !pos[t];
        }
    }
    let mut acc = 0u64;
    let mut m = mask;
    while m != 0 {
        let v = m.trailing_zeros();
        let mut term = u64::MAX;
        for (t, src) in sources.iter().enumerate() {
            let bit = (v >> (5 - t)) & 1;
            match src {
                Src::Zero => {
                    if bit == 1 {
                        term = 0;
                        break;
                    }
                }
                Src::Plane(_) => {
                    term &= if bit == 1 { pos[t] } else { neg[t] };
                }
            }
        }
        acc |= term;
        m &= m - 1;
    }
    acc
}

/// A plane-form necessary-condition filter over a pattern
/// set, used to skip extraction + full matching for lanes
/// that cannot possibly match (Phase 8).
///
/// Construction picks, per pattern, the (up to) two positions
/// with the smallest allowed-set masks (popcount 1..=16) and
/// records, for every legal offset of the pattern, those
/// positions' trip coordinates. A lane survives iff for some
/// pattern and some legal offset, ALL recorded positions at
/// that offset contain an allowed character. Soundness: a
/// lane matching the pattern at offset `o` satisfies every
/// position at `o`, in particular the recorded ones — so no
/// matching lane is ever rejected, for any anchor kind
/// (substring included: the recorded conditions are evaluated
/// at EVERY legal offset and OR-ed). The full
/// [`CompiledPattern::matches`] still runs on every survivor,
/// so the prefilter can only ever change speed, never results.
///
/// [`Prefilter::new`] returns `None` — prefilter disabled,
/// every lane extracted — when any pattern is not scheme A,
/// has no position with popcount <= 16, or the total
/// membership work estimate exceeds the budget below. That is
/// the documented restriction: patterns whose every position
/// allows more than 16 characters get no prefiltering.
pub struct Prefilter {
    /// Per pattern: per legal offset: 1-2 `(trip position,
    /// allowed mask)` conditions (AND within an offset).
    patterns: Vec<Vec<Vec<(usize, u64)>>>,
}

/// Total membership-work budget for [`Prefilter::new`]:
/// sum over patterns of (offsets x chosen positions'
/// popcounts). Keeps pathological pattern sets (many wide
/// substring patterns) from making the prefilter itself the
/// bottleneck; above it the caller extracts every lane.
const PREFILTER_BUDGET: usize = 1024;

impl Prefilter {
    pub fn new(patterns: &[CompiledPattern]) -> Option<Prefilter> {
        let mut out = Vec::with_capacity(patterns.len());
        let mut budget = 0usize;
        for pat in patterns {
            if pat.scheme != SchemeKind::A || pat.trip_len != 10 {
                return None;
            }
            let mut qual: Vec<(u32, usize)> = pat
                .masks
                .iter()
                .enumerate()
                .map(|(j, &m)| (m.count_ones(), j))
                .filter(|&(pc, _)| (1..=16).contains(&pc))
                .collect();
            if qual.is_empty() {
                return None;
            }
            qual.sort_unstable();
            let chosen: Vec<usize> = qual.iter().take(2).map(|&(_, j)| j).collect();
            let offsets = pat.offsets(pat.trip_len);
            budget += offsets.len()
                * chosen
                    .iter()
                    .map(|&j| pat.masks[j].count_ones() as usize)
                    .sum::<usize>();
            if budget > PREFILTER_BUDGET {
                return None;
            }
            let groups: Vec<Vec<(usize, u64)>> = offsets
                .iter()
                .map(|&o| chosen.iter().map(|&j| (o + j, pat.masks[j])).collect())
                .collect();
            out.push(groups);
        }
        Some(Prefilter { patterns: out })
    }

    /// Surviving-lane mask, one u64 per plane word: bit `l` of
    /// word `w` is set iff lane `64*w + l` passes at least one
    /// pattern's necessary condition.
    pub fn survivors<V: Plane>(&self, planes: &[V; 64]) -> Vec<u64> {
        let mut out = vec![0u64; V::WORDS];
        for groups in &self.patterns {
            for group in groups {
                for w in 0..V::WORDS {
                    let mut word = u64::MAX;
                    for &(pos, mask) in group {
                        word &= membership::<V>(planes, &char_sources(pos), mask, w);
                        if word == 0 {
                            break;
                        }
                    }
                    out[w] |= word;
                }
            }
        }
        out
    }
}

/// The fused core: output planes for the batch of `V::LANES`
/// counters starting at `start`. `None` iff the batch's salt
/// is not uniform (caller falls back to the byte-key path).
fn fused_planes<V: Plane>(start: u64) -> Option<[V; 64]> {
    let salt = uniform_salt(start, V::LANES)?;
    let key_planes = key_planes_from_start::<V>(start);
    let e_src = e_src_for_salt(salt);
    Some(crypt_planes_from_key_planes::<V>(&key_planes, &e_src))
}

/// Trips of the first `count` counters from `start`
/// (`count <= V::LANES`), extracted from the fused planes.
/// `None` iff the batch's salt is not uniform.
fn fused_trips_v<V: Plane>(start: u64, count: usize) -> Option<Vec<[u8; 10]>> {
    debug_assert!(count <= V::LANES);
    let planes = fused_planes::<V>(start)?;
    let mut out = Vec::with_capacity(count);
    for l in 0..count {
        out.push(extract_trip::<V>(&planes, l));
    }
    Some(out)
}

/// Pattern hits over the first `count` counters from `start`
/// as `(counter, pattern index)` pairs — the same form and
/// order (lane order, then pattern order) the CPU engine's
/// byte-key path produces. With a [`Prefilter`], only
/// surviving lanes are extracted and fully matched; without
/// one, every lane is. `None` iff the batch's salt is not
/// uniform.
fn fused_search_v<V: Plane>(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    debug_assert!(count <= V::LANES);
    let planes = fused_planes::<V>(start)?;
    let mut hits = Vec::new();
    let check_lane = |l: usize, hits: &mut Vec<(u64, u32)>| {
        let trip = extract_trip::<V>(&planes, l);
        for (pi, pat) in patterns.iter().enumerate() {
            if pat.matches(&trip) {
                hits.push((start + l as u64, pi as u32));
            }
        }
    };
    match prefilter {
        Some(pf) => {
            let surv = pf.survivors::<V>(&planes);
            for (w, &sword) in surv.iter().enumerate() {
                let mut word = sword;
                while word != 0 {
                    let l = w * 64 + word.trailing_zeros() as usize;
                    word &= word - 1;
                    if l < count {
                        check_lane(l, &mut hits);
                    }
                }
            }
        }
        None => {
            for l in 0..count {
                check_lane(l, &mut hits);
            }
        }
    }
    Some(hits)
}

/// [`fused_trips_v`] at the scalar width (64 lanes).
pub fn fused_trips_64(start: u64, count: usize) -> Option<Vec<[u8; 10]>> {
    fused_trips_v::<u64>(start, count)
}

/// [`fused_trips_v`] at the 128-wide (NEON) width.
pub fn fused_trips_128(start: u64, count: usize) -> Option<Vec<[u8; 10]>> {
    fused_trips_v::<u64x2>(start, count)
}

/// [`fused_search_v`] at the scalar width (64 lanes).
pub fn fused_search_64(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    fused_search_v::<u64>(start, count, patterns, prefilter)
}

/// [`fused_search_v`] at the 128-wide (NEON) width.
pub fn fused_search_128(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    fused_search_v::<u64x2>(start, count, patterns, prefilter)
}

/// [`fused_trips_v`] at the AVX2 width (256 lanes). `None`
/// also when AVX2 is unavailable at runtime.
///
/// # Safety
/// The caller must ensure the CPU supports AVX2 (the safe
/// wrapper below checks); this inner function is compiled
/// with AVX2 as its target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fused_trips_256_inner(start: u64, count: usize) -> Option<Vec<[u8; 10]>> {
    fused_trips_v::<u64x4>(start, count)
}

/// [`fused_trips_v`] at the AVX2 width (256 lanes), with the
/// runtime feature check included.
#[cfg(target_arch = "x86_64")]
pub fn fused_trips_256(start: u64, count: usize) -> Option<Vec<[u8; 10]>> {
    if !crate::des_bitslice_simd::avx2_available() {
        return None;
    }
    // SAFETY: AVX2 availability was just checked.
    unsafe { fused_trips_256_inner(start, count) }
}

/// [`fused_search_v`] at the AVX2 width (256 lanes).
///
/// # Safety
/// Same AVX2 requirement as [`fused_trips_256_inner`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fused_search_256_inner(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    fused_search_v::<u64x4>(start, count, patterns, prefilter)
}

/// [`fused_search_v`] at the AVX2 width (256 lanes), with
/// the runtime feature check included.
#[cfg(target_arch = "x86_64")]
pub fn fused_search_256(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    if !crate::des_bitslice_simd::avx2_available() {
        return None;
    }
    // SAFETY: AVX2 availability was just checked.
    unsafe { fused_search_256_inner(start, count, patterns, prefilter) }
}

/// The platform SIMD width's fused search (256 on x86_64,
/// 128 on aarch64, unavailable elsewhere) — the CPU engine's
/// `AMode::Simd` entry point.
#[cfg(target_arch = "x86_64")]
pub fn fused_search_simd(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    fused_search_256(start, count, patterns, prefilter)
}

/// The platform SIMD width's fused search (aarch64 version).
#[cfg(target_arch = "aarch64")]
pub fn fused_search_simd(
    start: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    fused_search_128(start, count, patterns, prefilter)
}

/// The platform SIMD width's fused search (no SIMD width on
/// this architecture).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn fused_search_simd(
    _start: u64,
    _count: usize,
    _patterns: &[CompiledPattern],
    _prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_salt_boundaries() {
        let p5 = PLACES[2];
        // Window fully below the boundary: uniform.
        assert!(uniform_salt(0, 256).is_some());
        assert!(uniform_salt(p5 - 256, 256).is_some());
        // Window straddling the boundary: not uniform.
        assert!(uniform_salt(p5 - 128, 256).is_none());
        assert!(uniform_salt(p5 - 1, 64).is_none());
        // Window starting exactly at the boundary: uniform.
        assert!(uniform_salt(p5, 256).is_some());
        // The salt equals the reference derivation for the
        // first key of the window.
        let start = 7_166_000u64;
        let key = crate::keymap::counter_to_key(start, CHARSET, 8);
        let want = salt_value(crate::scheme_a_salt(&key));
        assert_eq!(uniform_salt(start, 64), Some(want));
    }

    #[test]
    fn digit_at_matches_counter_to_key() {
        let mut state: u64 = 0x0123456789ABCDEF;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        for _ in 0..2000 {
            let c = next() % 62u64.pow(8);
            let key = crate::keymap::counter_to_key(c, CHARSET, 8);
            for i in 0..8 {
                assert_eq!(key[i], CHARSET[digit_at(c, i) as usize], "counter {} digit {}", c, i);
            }
        }
    }
}
