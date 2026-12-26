//! Fused counter-range DES search over SJIS shapes (Phase 13):
//! the generalisation of [`crate::des_search`] from the base-62
//! odometer to the mixed-radix shapes of [`crate::keyspace`].
//!
//! The two Phase 8 fusions carry over per shape:
//!
//! - **Key planes from digits.** Within one shape, token `i`'s
//!   digit is a step function of the local counter with runs of
//!   `shape.places[i]`, so each key bit plane is a handful of
//!   masked constant segments. No byte keys are materialised.
//! - **Uniform salt as wiring.** The scheme A salt is key bytes
//!   1 and 2 after [`crate::scheme_a_salt`]. Every token up to
//!   and including the last one touching bytes 1–2 is constant
//!   across a window iff the window does not cross a multiple
//!   of that token's place value; then one salt serves all
//!   lanes and folds into the E wiring. Non-uniform windows
//!   return `None`; the caller falls back to the byte-key path
//!   for that batch (the Phase 8 straddle rule, generalised).
//!
//! Shapes are processed as separate uniform batches — that is
//! the point of the shape decomposition — so no per-candidate
//! branching appears inside a batch.

use crate::des_bitslice_simd::{crypt_planes_from_key_planes, e_src_for_salt, Plane};
use crate::des_crypt::salt_value;
use crate::des_search::{extract_trip, Prefilter};
use crate::keyspace::SjisSpace;
use crate::pattern::CompiledPattern;
use crate::scheme_a_salt;
use wide::{u64x2, u64x4};

/// The salt value shared by all `lanes` local counters of shape
/// `shape_idx` starting at `local_start`, or `None` if the
/// window crosses a place-value boundary of the last token
/// touching key bytes 1–2 (so the salt is not uniform).
pub fn sjis_uniform_salt(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    lanes: usize,
) -> Option<u32> {
    if lanes == 0 {
        return None;
    }
    let shape = &space.shapes[shape_idx];
    // Last token whose byte range includes byte 1 or 2: tokens
    // tile the key bytes in order, so it is the last token with
    // byte offset <= 2.
    let mut k = 0usize;
    for (i, &off) in shape.byte_offsets.iter().enumerate() {
        if off <= 2 {
            k = i;
        } else {
            break;
        }
    }
    let place = shape.places[k];
    let first = local_start as u128 / place;
    let last = (local_start as u128 + (lanes - 1) as u128) / place;
    if first != last {
        return None;
    }
    let key = shape.key_at(&space.tables, local_start);
    Some(salt_value(scheme_a_salt(&key)))
}

/// Key bit planes for the `V::LANES` consecutive local counters
/// of a shape starting at `local_start`, in the same layout as
/// [`crate::des_search::key_planes_from_start`]: plane `8*i + k`
/// is character bit `6 - k` of key byte `i`; parity planes are
/// zero. Bytes beyond the shape's byte length (never in
/// production: scheme A shapes are exactly 8 bytes) stay zero,
/// matching the reference's zero padding.
pub fn sjis_key_planes_from_start<V: Plane>(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
) -> [V; 64] {
    let shape = &space.shapes[shape_idx];
    let mut words = [[0u64; 4]; 64];
    for w in 0..V::WORDS {
        let c0 = local_start as u128 + (64 * w) as u128;
        for (pos, &width) in shape.widths.iter().enumerate() {
            let place = shape.places[pos];
            let radix = shape.radices[pos] as u128;
            let byte_off = shape.byte_offsets[pos];
            let mut l = 0usize;
            while l < 64 {
                let c = c0 + l as u128;
                let digit = ((c / place) % radix) as u32;
                let rem = c % place;
                let run = if rem == 0 { place } else { place - rem };
                let run = run.min((64 - l) as u128) as usize;
                let mask = if run == 64 {
                    u64::MAX
                } else {
                    ((1u64 << run) - 1) << l
                };
                let bytes = space.tables.token_bytes(pos, width, digit);
                for (h, &byte) in bytes.iter().enumerate() {
                    let plane0 = 8 * (byte_off + h);
                    for (k, word) in words.iter_mut().enumerate().skip(plane0).take(7) {
                        if (byte >> (6 - (k - plane0))) & 1 == 1 {
                            word[w] |= mask;
                        }
                    }
                }
                l += run;
            }
        }
    }
    let mut planes = [V::default(); 64];
    for (i, pl) in planes.iter_mut().enumerate() {
        *pl = V::from_words(&words[i][..V::WORDS]);
    }
    planes
}

/// The fused core for one shape window: output planes, or
/// `None` iff the window's salt is not uniform.
fn sjis_fused_planes<V: Plane>(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
) -> Option<[V; 64]> {
    let salt = sjis_uniform_salt(space, shape_idx, local_start, V::LANES)?;
    let key_planes = sjis_key_planes_from_start::<V>(space, shape_idx, local_start);
    let e_src = e_src_for_salt(salt);
    Some(crypt_planes_from_key_planes::<V>(&key_planes, &e_src))
}

/// Pattern hits over the first `count` local counters of a
/// shape window, as `(global counter, pattern index)` pairs
/// (`global_base` = the global counter of local counter 0's
/// window start's shape offset + local_start). Same lane-then-
/// pattern order as [`crate::des_search`]. `None` iff the
/// window's salt is not uniform.
fn sjis_fused_search_v<V: Plane>(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    debug_assert!(count <= V::LANES);
    let planes = sjis_fused_planes::<V>(space, shape_idx, local_start)?;
    let mut hits = Vec::new();
    let check_lane = |l: usize, hits: &mut Vec<(u64, u32)>| {
        let trip = extract_trip::<V>(&planes, l);
        for (pi, pat) in patterns.iter().enumerate() {
            if pat.matches(&trip) {
                hits.push((global_base + l as u64, pi as u32));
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

/// Trips of the first `count` local counters of a shape window
/// (testing / verification entry point).
fn sjis_fused_trips_v<V: Plane>(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    count: usize,
) -> Option<Vec<[u8; 10]>> {
    debug_assert!(count <= V::LANES);
    let planes = sjis_fused_planes::<V>(space, shape_idx, local_start)?;
    let mut out = Vec::with_capacity(count);
    for l in 0..count {
        out.push(extract_trip::<V>(&planes, l));
    }
    Some(out)
}

/// [`sjis_fused_search_v`] at the scalar width (64 lanes).
#[allow(clippy::too_many_arguments)]
pub fn sjis_fused_search_64(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    sjis_fused_search_v::<u64>(
        space,
        shape_idx,
        local_start,
        global_base,
        count,
        patterns,
        prefilter,
    )
}

/// [`sjis_fused_search_v`] at the 128-wide (NEON) width.
#[allow(clippy::too_many_arguments)]
pub fn sjis_fused_search_128(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    sjis_fused_search_v::<u64x2>(
        space,
        shape_idx,
        local_start,
        global_base,
        count,
        patterns,
        prefilter,
    )
}

/// [`sjis_fused_trips_v`] at the scalar width (64 lanes).
pub fn sjis_fused_trips_64(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    count: usize,
) -> Option<Vec<[u8; 10]>> {
    sjis_fused_trips_v::<u64>(space, shape_idx, local_start, count)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sjis_fused_search_256_inner(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    sjis_fused_search_v::<u64x4>(
        space,
        shape_idx,
        local_start,
        global_base,
        count,
        patterns,
        prefilter,
    )
}

/// [`sjis_fused_search_v`] at the AVX2 width (256 lanes), with
/// the runtime feature check included.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn sjis_fused_search_256(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    if !crate::des_bitslice_simd::avx2_available() {
        return None;
    }
    // SAFETY: AVX2 availability was just checked.
    unsafe {
        sjis_fused_search_256_inner(
            space,
            shape_idx,
            local_start,
            global_base,
            count,
            patterns,
            prefilter,
        )
    }
}

/// The platform SIMD width's fused SJIS search (256 on x86_64,
/// 128 on aarch64, unavailable elsewhere) — the CPU engine's
/// entry point, mirroring [`crate::des_search::fused_search_simd`].
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn sjis_fused_search_simd(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    sjis_fused_search_256(
        space,
        shape_idx,
        local_start,
        global_base,
        count,
        patterns,
        prefilter,
    )
}

/// The platform SIMD width's fused SJIS search (aarch64).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn sjis_fused_search_simd(
    space: &SjisSpace,
    shape_idx: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
    patterns: &[CompiledPattern],
    prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    sjis_fused_search_128(
        space,
        shape_idx,
        local_start,
        global_base,
        count,
        patterns,
        prefilter,
    )
}

/// The platform SIMD width's fused SJIS search (no SIMD width
/// on this architecture).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[allow(clippy::too_many_arguments)]
pub fn sjis_fused_search_simd(
    _space: &SjisSpace,
    _shape_idx: usize,
    _local_start: u64,
    _global_base: u64,
    _count: usize,
    _patterns: &[CompiledPattern],
    _prefilter: Option<&Prefilter>,
) -> Option<Vec<(u64, u32)>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::des_bitslice::crypt_batch_64;
    use crate::keyspace::SjisTables;
    use crate::pattern::SchemeKind;

    /// Reference trips for one window, via the byte-key path:
    /// materialise keys, zero-pad to 8 bytes, batch crypt.
    fn reference_trips(space: &SjisSpace, shape_idx: usize, start: u64, count: usize) -> Vec<[u8; 10]> {
        let shape = &space.shapes[shape_idx];
        let mut keys = Vec::with_capacity(count);
        let mut salts = Vec::with_capacity(count);
        for i in 0..count {
            let key = shape.key_at(&space.tables, start + i as u64);
            salts.push(scheme_a_salt(&key));
            let mut k8 = [0u8; 8];
            k8[..key.len()].copy_from_slice(&key);
            keys.push(k8);
        }
        let keys64: &[[u8; 8]; 64] = keys.first_chunk().expect("count == 64 in tests");
        let salts64: &[[u8; 2]; 64] = salts.first_chunk().expect("count == 64 in tests");
        crypt_batch_64(keys64, salts64)
            .iter()
            .map(|enc| {
                let mut t = [0u8; 10];
                t.copy_from_slice(&enc[1..11]);
                t
            })
            .collect()
    }

    fn tiny_a_space() -> SjisSpace {
        let tables = SjisTables::custom(
            vec![b'a', b'b', b'c'],
            vec![b'a', b'b', b'c'],
            vec![[b'A', b'B'], [b'C', b'D'], [b'E', b'F']],
            vec![b'A', b'C', b'E'],
        );
        SjisSpace::with_tables(tables, 8, true)
    }

    #[test]
    fn fused_matches_reference_on_tiny_space() {
        let space = tiny_a_space();
        let mut checked = 0usize;
        let mut nonuniform = 0usize;
        for (idx, shape) in space.shapes.iter().enumerate() {
            let space_n = shape.space as u64;
            let mut start = 0u64;
            while start < space_n {
                let count = ((space_n - start) as usize).min(64);
                if count == 64 {
                    match sjis_fused_trips_64(&space, idx, start, 64) {
                        Some(trips) => {
                            let want = reference_trips(&space, idx, start, 64);
                            assert_eq!(trips, want, "shape {idx} start {start}");
                            checked += 1;
                        }
                        None => {
                            // Must genuinely be non-uniform.
                            assert!(sjis_uniform_salt(&space, idx, start, 64).is_none());
                            nonuniform += 1;
                        }
                    }
                }
                start += 64;
            }
        }
        assert!(checked > 100, "checked {checked}");
        assert!(nonuniform > 0, "expected some straddling windows");
    }

    #[test]
    fn fused_matches_reference_on_canonical_space() {
        let space = SjisSpace::for_scheme(SchemeKind::A);
        // A deterministic xorshift for window selection.
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0usize;
        for _ in 0..48 {
            let idx = (next() as usize) % space.shapes.len();
            let shape = &space.shapes[idx];
            let start = next() % (shape.space as u64).saturating_sub(64).max(1);
            if let Some(trips) = sjis_fused_trips_64(&space, idx, start, 64) {
                let want = reference_trips(&space, idx, start, 64);
                assert_eq!(trips, want, "shape {idx} start {start}");
                checked += 1;
            }
        }
        assert!(checked > 24, "checked {checked}");
    }
}
