//! SIMD-wide bitslice DES crypt (Phase 7): the exact algorithm
//! of [`crate::des_bitslice`], re-expressed over vector bit
//! planes so one batch covers 128 (NEON `u64x2`) or 256 (AVX2
//! `u64x4`) candidates instead of 64.
//!
//! Route choice: the **`wide` crate** plus one generic
//! implementation over the [`Plane`] trait below. The DES logic
//! — permutations as wiring, Matthew Kwan's S-box boolean
//! circuits, the per-lane salt conditional swaps, the bitsliced
//! key schedule — is written ONCE, generic over the plane type,
//! and instantiated for `u64` (64 lanes, bit-identical layout to
//! the scalar module), `wide::u64x2` (128 lanes) and
//! `wide::u64x4` (256 lanes). Conventions are unchanged from the
//! scalar module: plane index = FIPS bit position counted from
//! the MSB, lane `l` of a batch lives in word `l / 64`, bit
//! `l % 64`, and the encoded output is produced per lane by the
//! same scalar extraction as [`crate::des_bitslice::crypt_batch_64`].
//! The scalar module is NOT modified by this phase; it remains
//! the reference this module is gated against.
//!
//! Why `wide` and not raw intrinsics: one generic body serves
//! both target architectures, so the exhaustive gates exercise
//! the same code that ships on x86_64 and aarch64; only the
//! `Plane` impls (array <-> vector conversion) are
//! platform-shaped. The alternative (two hand-written intrinsic
//! ports, `__m256i` and `uint64x2_t`) doubles the transcription
//! surface for the ~500 lines of S-box circuits.
//!
//! Codegen note (verified empirically on the Mint notebook,
//! Haswell): `wide`'s `u64x4` is backed by a true `__m256i`
//! only when the `wide` crate itself is compiled with AVX2
//! enabled. The shipped Mint binary is therefore built with
//! `RUSTFLAGS="-C target-feature=+avx2"` (documented in the
//! Phase 7 log); the AVX2 entry points are additionally
//! `#[target_feature(enable = "avx2")]`-gated and only called
//! after a runtime `is_x86_feature_detected!("avx2")` check, so
//! a build WITHOUT the flag (e.g. a source build on ykdesk)
//! still runs correctly — its `u64x4` falls back to pairs of
//! 128-bit ops. On aarch64, NEON is in the baseline ISA, so the
//! `u64x2` path needs no flags at all.
//!
//! S-box circuits: Matthew Kwan's, same source and licence as
//! the scalar module (see [`crate::des_bitslice`]); the bodies
//! below were produced by a mechanical `u64 -> V` transform of
//! the scalar functions and are verified exhaustively against
//! the FIPS tables by this module's tests.

use crate::des_crypt::{self, ALPHABET, E_TABLE, FP, IP, P_TABLE, PC1, PC2, ROTATIONS};
use std::ops::{BitAnd, BitOr, BitXor, BitXorAssign, Not};
use wide::{u64x2, u64x4};

/// One DES bit plane across a whole batch: bit `l` of word
/// `l / 64` is that bit position's value for candidate `l`.
/// Only the operations the bitslice circuits need are required:
/// AND / OR / XOR / NOT / XOR-assign, plus word-level access for
/// transposition.
pub trait Plane:
    Copy
    + Default
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + BitXorAssign
{
    /// Number of u64 words per plane (1, 2 or 4).
    const WORDS: usize;
    /// Candidates per batch (`WORDS * 64`).
    const LANES: usize;
    /// Build a plane from its `WORDS` words.
    fn from_words(words: &[u64]) -> Self;
    /// Word `idx` of the plane.
    fn word(&self, idx: usize) -> u64;
}

impl Plane for u64 {
    const WORDS: usize = 1;
    const LANES: usize = 64;
    fn from_words(words: &[u64]) -> Self {
        words[0]
    }
    fn word(&self, _idx: usize) -> u64 {
        *self
    }
}

impl Plane for u64x2 {
    const WORDS: usize = 2;
    const LANES: usize = 128;
    fn from_words(words: &[u64]) -> Self {
        u64x2::from([words[0], words[1]])
    }
    fn word(&self, idx: usize) -> u64 {
        self.to_array()[idx]
    }
}

impl Plane for u64x4 {
    const WORDS: usize = 4;
    const LANES: usize = 256;
    fn from_words(words: &[u64]) -> Self {
        u64x4::from([words[0], words[1], words[2], words[3]])
    }
    fn word(&self, idx: usize) -> u64 {
        self.to_array()[idx]
    }
}

/// Candidates per batch of the 128-wide path.
pub const LANES128: usize = 128;
/// Candidates per batch of the AVX2 path.
#[cfg(target_arch = "x86_64")]
pub const LANES256: usize = 256;

/// Batch width of this platform's SIMD path (256 on x86_64,
/// 128 on aarch64, 0 where no SIMD path exists). On x86_64 the
/// path additionally needs the runtime AVX2 check —
/// [`simd_usable`] / [`crypt_batch_simd`] handle that.
#[cfg(target_arch = "x86_64")]
pub const SIMD_LANES: usize = LANES256;
/// Batch width of this platform's SIMD path (see x86_64 note).
#[cfg(target_arch = "aarch64")]
pub const SIMD_LANES: usize = LANES128;
/// Batch width of this platform's SIMD path (0 = none).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub const SIMD_LANES: usize = 0;

/// Whether the platform SIMD path can actually run here:
/// always true on aarch64 (NEON is baseline), a runtime feature
/// check on x86_64, false elsewhere.
pub fn simd_usable() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2_available()
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Runtime AVX2 detection (x86_64 only).
#[cfg(target_arch = "x86_64")]
pub fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Transpose `V::LANES` words into bit planes: word `w`,
/// bit `l` of `planes[i]` is FIPS bit `i + 1` (from the MSB)
/// of `values[64 * w + l]`. Same layout as the scalar module,
/// per word group.
#[inline(always)]
fn transpose_in_v<V: Plane>(values: &[u64]) -> [V; 64] {
    debug_assert_eq!(values.len(), V::LANES);
    let mut words = [[0u64; 4]; 64];
    for w in 0..V::WORDS {
        for l in 0..64 {
            let v = values[w * 64 + l];
            for (i, word) in words.iter_mut().enumerate() {
                word[w] |= ((v >> (63 - i)) & 1) << l;
            }
        }
    }
    let mut planes = [V::default(); 64];
    for (i, p) in planes.iter_mut().enumerate() {
        *p = V::from_words(&words[i][..V::WORDS]);
    }
    planes
}

/// Inverse of [`transpose_in_v`].
#[inline(always)]
fn transpose_out_v<V: Plane>(planes: &[V; 64]) -> Vec<u64> {
    let mut values = vec![0u64; V::LANES];
    for (i, p) in planes.iter().enumerate() {
        for w in 0..V::WORDS {
            let word = p.word(w);
            if word == 0 {
                continue;
            }
            for l in 0..64 {
                values[w * 64 + l] |= ((word >> l) & 1) << (63 - i);
            }
        }
    }
    values
}

/// Generic version of the scalar `subkey_planes`: pure wiring.
#[inline(always)]
pub(crate) fn subkey_planes_v<V: Plane>(key_planes: &[V; 64]) -> [[V; 48]; 16] {
    let mut c = [V::default(); 28];
    let mut d = [V::default(); 28];
    for k in 0..28 {
        c[k] = key_planes[(PC1[k] - 1) as usize];
        d[k] = key_planes[(PC1[28 + k] - 1) as usize];
    }
    let mut subs = [[V::default(); 48]; 16];
    let mut rot = 0usize;
    for (r, sub) in subs.iter_mut().enumerate() {
        rot += ROTATIONS[r] as usize;
        let mut cd = [V::default(); 56];
        for k in 0..28 {
            cd[k] = c[(k + rot) % 28];
            cd[28 + k] = d[(k + rot) % 28];
        }
        for k in 0..48 {
            sub[k] = cd[(PC2[k] - 1) as usize];
        }
    }
    subs
}

/// Generic version of the scalar `feistel`: E expansion
/// (wiring), per-lane salt conditional swaps, subkey XOR, the
/// eight S-box circuits, P permutation (wiring).
#[inline(always)]
fn feistel_v<V: Plane>(
    r: &[V; 32],
    subkey: &[V; 48],
    salt_planes: &[V; 24],
    active_salt_bits: u32,
) -> [V; 32] {
    let mut e = [V::default(); 48];
    for k in 0..48 {
        e[k] = r[(E_TABLE[k] - 1) as usize];
    }
    for i in 0..24usize {
        if (active_salt_bits >> i) & 1 == 1 {
            let s = salt_planes[i];
            let t = s & (e[i] ^ e[i + 24]);
            e[i] ^= t;
            e[i + 24] ^= t;
        }
    }
    let mut x = [V::default(); 48];
    for k in 0..48 {
        x[k] = e[k] ^ subkey[k];
    }
    let mut s = [V::default(); 32];
    s[0..4].copy_from_slice(&s1(x[0], x[1], x[2], x[3], x[4], x[5]));
    s[4..8].copy_from_slice(&s2(x[6], x[7], x[8], x[9], x[10], x[11]));
    s[8..12].copy_from_slice(&s3(x[12], x[13], x[14], x[15], x[16], x[17]));
    s[12..16].copy_from_slice(&s4(x[18], x[19], x[20], x[21], x[22], x[23]));
    s[16..20].copy_from_slice(&s5(x[24], x[25], x[26], x[27], x[28], x[29]));
    s[20..24].copy_from_slice(&s6(x[30], x[31], x[32], x[33], x[34], x[35]));
    s[24..28].copy_from_slice(&s7(x[36], x[37], x[38], x[39], x[40], x[41]));
    s[28..32].copy_from_slice(&s8(x[42], x[43], x[44], x[45], x[46], x[47]));
    let mut out = [V::default(); 32];
    for k in 0..32 {
        out[k] = s[(P_TABLE[k] - 1) as usize];
    }
    out
}

/// The E-expansion source table for a batch whose lanes all
/// share one salt value (Phase 8): `feistel_v` applies the
/// crypt salt perturbation by swapping E-output planes `i` and
/// `i + 24` wherever salt bit `i` is set. With a uniform salt
/// that swap is a fixed permutation of the E wiring itself, so
/// it can be folded into the source indices once per batch:
/// `e_src[k] = E_TABLE[sigma(k)] - 1`, where `sigma` swaps
/// `k <-> k + 24` for every set salt bit below 24. The result
/// is bit-identical to running [`feistel_v`] with salt planes
/// built from `salt` in every lane.
pub(crate) fn e_src_for_salt(salt: u32) -> [u8; 48] {
    let mut e_src = [0u8; 48];
    for (k, src) in e_src.iter_mut().enumerate() {
        let j = if k < 24 {
            if (salt >> k) & 1 == 1 {
                k + 24
            } else {
                k
            }
        } else if (salt >> (k - 24)) & 1 == 1 {
            k - 24
        } else {
            k
        };
        *src = E_TABLE[j] - 1;
    }
    e_src
}

/// [`feistel_v`] with the E expansion (including a uniform
/// salt's perturbation) pre-folded into the source index table
/// `e_src` — see [`e_src_for_salt`]. No salt planes are needed
/// and no per-round swap work remains.
#[inline(always)]
pub(crate) fn feistel_v_wired<V: Plane>(
    r: &[V; 32],
    subkey: &[V; 48],
    e_src: &[u8; 48],
) -> [V; 32] {
    let mut e = [V::default(); 48];
    for k in 0..48 {
        e[k] = r[e_src[k] as usize];
    }
    let mut x = [V::default(); 48];
    for k in 0..48 {
        x[k] = e[k] ^ subkey[k];
    }
    let mut s = [V::default(); 32];
    s[0..4].copy_from_slice(&s1(x[0], x[1], x[2], x[3], x[4], x[5]));
    s[4..8].copy_from_slice(&s2(x[6], x[7], x[8], x[9], x[10], x[11]));
    s[8..12].copy_from_slice(&s3(x[12], x[13], x[14], x[15], x[16], x[17]));
    s[12..16].copy_from_slice(&s4(x[18], x[19], x[20], x[21], x[22], x[23]));
    s[16..20].copy_from_slice(&s5(x[24], x[25], x[26], x[27], x[28], x[29]));
    s[20..24].copy_from_slice(&s6(x[30], x[31], x[32], x[33], x[34], x[35]));
    s[24..28].copy_from_slice(&s7(x[36], x[37], x[38], x[39], x[40], x[41]));
    s[28..32].copy_from_slice(&s8(x[42], x[43], x[44], x[45], x[46], x[47]));
    let mut out = [V::default(); 32];
    for k in 0..32 {
        out[k] = s[(P_TABLE[k] - 1) as usize];
    }
    out
}

/// The crypt core (25 passes over the zero block) starting
/// from key bit planes and a uniform-salt E table, returning
/// the final (post-FP) bit planes instead of transposed
/// values (Phase 8). Bit-identical to the corresponding
/// [`des_encrypt_batch_v`] call with all-zero blocks and the
/// same salt in every lane, minus the two transpositions:
/// the zero block's IP wiring is the zero state, so the
/// Feistel network starts from `l = r = 0`.
pub(crate) fn crypt_planes_from_key_planes<V: Plane>(
    key_planes: &[V; 64],
    e_src: &[u8; 48],
) -> [V; 64] {
    let subs = subkey_planes_v(key_planes);
    let mut l = [V::default(); 32];
    let mut r = [V::default(); 32];
    for pass in 0..25 {
        for sub in &subs {
            let f = feistel_v_wired(&r, sub, e_src);
            let mut nr = [V::default(); 32];
            for k in 0..32 {
                nr[k] = l[k] ^ f[k];
            }
            l = r;
            r = nr;
        }
        if pass + 1 != 25 {
            std::mem::swap(&mut l, &mut r);
        }
    }
    let mut pre = [V::default(); 64];
    pre[..32].copy_from_slice(&r);
    pre[32..].copy_from_slice(&l);
    let mut outp = [V::default(); 64];
    for k in 0..64 {
        outp[k] = pre[(FP[k] - 1) as usize];
    }
    outp
}

/// Generic version of [`crate::des_bitslice::des_encrypt_batch_64`]
/// over any plane width. All three slices must have exactly
/// `V::LANES` elements.
#[inline(always)]
pub fn des_encrypt_batch_v<V: Plane>(
    key64s: &[u64],
    blocks: &[u64],
    salts: &[u32],
    passes: usize,
) -> Vec<u64> {
    assert_eq!(key64s.len(), V::LANES);
    assert_eq!(blocks.len(), V::LANES);
    assert_eq!(salts.len(), V::LANES);
    let subs = subkey_planes_v(&transpose_in_v::<V>(key64s));
    let mut salt_planes = [V::default(); 24];
    let mut salt_or = 0u32;
    for (i, plane) in salt_planes.iter_mut().enumerate() {
        let mut ws = [0u64; 4];
        for (l, &sv) in salts.iter().enumerate() {
            ws[l / 64] |= (((sv >> i) & 1) as u64) << (l % 64);
        }
        *plane = V::from_words(&ws[..V::WORDS]);
    }
    for &sv in salts {
        salt_or |= sv;
    }
    let block_planes = transpose_in_v::<V>(blocks);
    let mut l = [V::default(); 32];
    let mut r = [V::default(); 32];
    for k in 0..64 {
        let p = block_planes[(IP[k] - 1) as usize];
        if k < 32 {
            l[k] = p;
        } else {
            r[k - 32] = p;
        }
    }
    for pass in 0..passes {
        for sub in &subs {
            let f = feistel_v(&r, sub, &salt_planes, salt_or);
            let mut nr = [V::default(); 32];
            for k in 0..32 {
                nr[k] = l[k] ^ f[k];
            }
            l = r;
            r = nr;
        }
        if pass + 1 != passes {
            std::mem::swap(&mut l, &mut r);
        }
    }
    let mut pre = [V::default(); 64];
    pre[..32].copy_from_slice(&r);
    pre[32..].copy_from_slice(&l);
    let mut outp = [V::default(); 64];
    for k in 0..64 {
        outp[k] = pre[(FP[k] - 1) as usize];
    }
    transpose_out_v(&outp)
}

/// Generic version of [`crate::des_bitslice::crypt_batch_64`]
/// over any plane width. Slices must have exactly `V::LANES`
/// elements.
#[inline(always)]
pub fn crypt_batch_v<V: Plane>(keys: &[[u8; 8]], salts: &[[u8; 2]]) -> Vec<[u8; 11]> {
    assert_eq!(keys.len(), V::LANES);
    assert_eq!(salts.len(), V::LANES);
    let mut key64s = vec![0u64; V::LANES];
    let mut salt_values = vec![0u32; V::LANES];
    for l in 0..V::LANES {
        key64s[l] = des_crypt::key_to_u64(&keys[l]);
        salt_values[l] = des_crypt::salt_value(salts[l]);
    }
    let results = des_encrypt_batch_v::<V>(&key64s, &vec![0u64; V::LANES], &salt_values, 25);
    let mut out = vec![[0u8; 11]; V::LANES];
    for (l, &result) in results.iter().enumerate() {
        for j in 0..10 {
            out[l][j] = ALPHABET[((result >> (58 - 6 * j)) & 63) as usize];
        }
        out[l][10] = ALPHABET[((result & 0xF) << 2) as usize];
    }
    out
}

/// 128-candidate bitslice DES crypt over `u64x2` planes (the
/// NEON path on aarch64; SSE2-backed elsewhere). Same contract
/// as [`crate::des_bitslice::crypt_batch_64`].
pub fn crypt_batch_128(
    keys: &[[u8; 8]; LANES128],
    salts: &[[u8; 2]; LANES128],
) -> [[u8; 11]; LANES128] {
    let v = crypt_batch_v::<u64x2>(keys, salts);
    let mut out = [[0u8; 11]; LANES128];
    out.copy_from_slice(&v);
    out
}

/// 128-candidate bitsliced single-block DES, the
/// [`crate::des_bitslice::des_encrypt_batch_64`] analogue for
/// the `u64x2` path.
pub fn des_encrypt_batch_128(
    key64s: &[u64; LANES128],
    blocks: &[u64; LANES128],
    salts: &[u32; LANES128],
    passes: usize,
) -> [u64; LANES128] {
    let v = des_encrypt_batch_v::<u64x2>(key64s, blocks, salts, passes);
    let mut out = [0u64; LANES128];
    out.copy_from_slice(&v);
    out
}

/// 256-candidate bitslice DES crypt over `u64x4` planes (the
/// AVX2 path). Same contract as
/// [`crate::des_bitslice::crypt_batch_64`].
///
/// # Safety
/// The caller must ensure the CPU supports AVX2 (check
/// [`avx2_available`]); the function is compiled with AVX2 as
/// its target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn crypt_batch_256(
    keys: &[[u8; 8]; LANES256],
    salts: &[[u8; 2]; LANES256],
) -> [[u8; 11]; LANES256] {
    let v = crypt_batch_v::<u64x4>(keys, salts);
    let mut out = [[0u8; 11]; LANES256];
    out.copy_from_slice(&v);
    out
}

/// 256-candidate bitsliced single-block DES (AVX2 path).
///
/// # Safety
/// Same AVX2 requirement as [`crypt_batch_256`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn des_encrypt_batch_256(
    key64s: &[u64; LANES256],
    blocks: &[u64; LANES256],
    salts: &[u32; LANES256],
    passes: usize,
) -> [u64; LANES256] {
    let v = des_encrypt_batch_v::<u64x4>(key64s, blocks, salts, passes);
    let mut out = [0u64; LANES256];
    out.copy_from_slice(&v);
    out
}

/// Slice-based entry to the platform SIMD path, for callers
/// (the CPU search engine) that work with runtime-sized
/// batches. Returns `None` when the slice length is not the
/// platform batch width or the required CPU feature is missing;
/// the caller then falls back to the scalar batch.
#[cfg(target_arch = "x86_64")]
pub fn crypt_batch_simd(keys: &[[u8; 8]], salts: &[[u8; 2]]) -> Option<Vec<[u8; 11]>> {
    if keys.len() != LANES256 || salts.len() != LANES256 || !avx2_available() {
        return None;
    }
    let mut k = [[0u8; 8]; LANES256];
    let mut s = [[0u8; 2]; LANES256];
    k.copy_from_slice(keys);
    s.copy_from_slice(salts);
    // SAFETY: AVX2 availability was just checked.
    let out = unsafe { crypt_batch_256(&k, &s) };
    Some(out.to_vec())
}

/// Slice-based entry to the platform SIMD path (aarch64/NEON
/// version; NEON is baseline so no feature check is needed).
#[cfg(target_arch = "aarch64")]
pub fn crypt_batch_simd(keys: &[[u8; 8]], salts: &[[u8; 2]]) -> Option<Vec<[u8; 11]>> {
    if keys.len() != LANES128 || salts.len() != LANES128 {
        return None;
    }
    let mut k = [[0u8; 8]; LANES128];
    let mut s = [[0u8; 2]; LANES128];
    k.copy_from_slice(keys);
    s.copy_from_slice(salts);
    let out = crypt_batch_128(&k, &s);
    Some(out.to_vec())
}

/// Slice-based entry to the platform SIMD path (no SIMD path
/// exists on this architecture).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn crypt_batch_simd(_keys: &[[u8; 8]], _salts: &[[u8; 2]]) -> Option<Vec<[u8; 11]>> {
    None
}

// ---------------------------------------------------------------------
// S-box circuits by Matthew Kwan (see the scalar module header
// for the source and licence), mechanically transformed from
// the scalar functions in des_bitslice.rs (u64 -> V) by script;
// the transform was verified by the exhaustive FIPS-table test
// in this module. Kwan's XOR-accumulation convention is kept:
// each function returns [out1, out2, out3, out4] accumulated
// from zero.
// ---------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn s1<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a4;
    let x2 = !a1;
    let x3 = a4 ^ a3;
    let x4 = x3 ^ x2;
    let x5 = a3 | x2;
    let x6 = x5 & x1;
    let x7 = a6 | x6;
    let x8 = x4 ^ x7;
    let x9 = x1 | x2;
    let x10 = a6 & x9;
    let x11 = x7 ^ x10;
    let x12 = a2 | x11;
    let x13 = x8 ^ x12;
    let x14 = x9 ^ x13;
    let x15 = a6 | x14;
    let x16 = x1 ^ x15;
    let x17 = !x14;
    let x18 = x17 & x3;
    let x19 = a2 | x18;
    let x20 = x16 ^ x19;
    let x21 = a5 | x20;
    let x22 = x13 ^ x21;
    out[3] ^= x22;
    let x23 = a3 | x4;
    let x24 = !x23;
    let x25 = a6 | x24;
    let x26 = x6 ^ x25;
    let x27 = x1 & x8;
    let x28 = a2 | x27;
    let x29 = x26 ^ x28;
    let x30 = x1 | x8;
    let x31 = x30 ^ x6;
    let x32 = x5 & x14;
    let x33 = x32 ^ x8;
    let x34 = a2 & x33;
    let x35 = x31 ^ x34;
    let x36 = a5 | x35;
    let x37 = x29 ^ x36;
    out[0] ^= x37;
    let x38 = a3 & x10;
    let x39 = x38 | x4;
    let x40 = a3 & x33;
    let x41 = x40 ^ x25;
    let x42 = a2 | x41;
    let x43 = x39 ^ x42;
    let x44 = a3 | x26;
    let x45 = x44 ^ x14;
    let x46 = a1 | x8;
    let x47 = x46 ^ x20;
    let x48 = a2 | x47;
    let x49 = x45 ^ x48;
    let x50 = a5 & x49;
    let x51 = x43 ^ x50;
    out[1] ^= x51;
    let x52 = x8 ^ x40;
    let x53 = a3 ^ x11;
    let x54 = x53 & x5;
    let x55 = a2 | x54;
    let x56 = x52 ^ x55;
    let x57 = a6 | x4;
    let x58 = x57 ^ x38;
    let x59 = x13 & x56;
    let x60 = a2 & x59;
    let x61 = x58 ^ x60;
    let x62 = a5 & x61;
    let x63 = x56 ^ x62;
    out[2] ^= x63;
    out
}

fn s2<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a5;
    let x2 = !a1;
    let x3 = a5 ^ a6;
    let x4 = x3 ^ x2;
    let x5 = x4 ^ a2;
    let x6 = a6 | x1;
    let x7 = x6 | x2;
    let x8 = a2 & x7;
    let x9 = a6 ^ x8;
    let x10 = a3 & x9;
    let x11 = x5 ^ x10;
    let x12 = a2 & x9;
    let x13 = a5 ^ x6;
    let x14 = a3 | x13;
    let x15 = x12 ^ x14;
    let x16 = a4 & x15;
    let x17 = x11 ^ x16;
    out[1] ^= x17;
    let x18 = a5 | a1;
    let x19 = a6 | x18;
    let x20 = x13 ^ x19;
    let x21 = x20 ^ a2;
    let x22 = a6 | x4;
    let x23 = x22 & x17;
    let x24 = a3 | x23;
    let x25 = x21 ^ x24;
    let x26 = a6 | x2;
    let x27 = a5 & x2;
    let x28 = a2 | x27;
    let x29 = x26 ^ x28;
    let x30 = x3 ^ x27;
    let x31 = x2 ^ x19;
    let x32 = a2 & x31;
    let x33 = x30 ^ x32;
    let x34 = a3 & x33;
    let x35 = x29 ^ x34;
    let x36 = a4 | x35;
    let x37 = x25 ^ x36;
    out[2] ^= x37;
    let x38 = x21 & x32;
    let x39 = x38 ^ x5;
    let x40 = a1 | x15;
    let x41 = x40 ^ x13;
    let x42 = a3 | x41;
    let x43 = x39 ^ x42;
    let x44 = x28 | x41;
    let x45 = a4 & x44;
    let x46 = x43 ^ x45;
    out[0] ^= x46;
    let x47 = x19 & x21;
    let x48 = x47 ^ x26;
    let x49 = a2 & x33;
    let x50 = x49 ^ x21;
    let x51 = a3 & x50;
    let x52 = x48 ^ x51;
    let x53 = x18 & x28;
    let x54 = x53 & x50;
    let x55 = a4 | x54;
    let x56 = x52 ^ x55;
    out[3] ^= x56;
    out
}

fn s3<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a5;
    let x2 = !a6;
    let x3 = a5 & a3;
    let x4 = x3 ^ a6;
    let x5 = a4 & x1;
    let x6 = x4 ^ x5;
    let x7 = x6 ^ a2;
    let x8 = a3 & x1;
    let x9 = a5 ^ x2;
    let x10 = a4 | x9;
    let x11 = x8 ^ x10;
    let x12 = x7 & x11;
    let x13 = a5 ^ x11;
    let x14 = x13 | x7;
    let x15 = a4 & x14;
    let x16 = x12 ^ x15;
    let x17 = a2 & x16;
    let x18 = x11 ^ x17;
    let x19 = a1 & x18;
    let x20 = x7 ^ x19;
    out[3] ^= x20;
    let x21 = a3 ^ a4;
    let x22 = x21 ^ x9;
    let x23 = x2 | x4;
    let x24 = x23 ^ x8;
    let x25 = a2 | x24;
    let x26 = x22 ^ x25;
    let x27 = a6 ^ x23;
    let x28 = x27 | a4;
    let x29 = a3 ^ x15;
    let x30 = x29 | x5;
    let x31 = a2 | x30;
    let x32 = x28 ^ x31;
    let x33 = a1 | x32;
    let x34 = x26 ^ x33;
    out[0] ^= x34;
    let x35 = a3 ^ x9;
    let x36 = x35 | x5;
    let x37 = x4 | x29;
    let x38 = x37 ^ a4;
    let x39 = a2 | x38;
    let x40 = x36 ^ x39;
    let x41 = a6 & x11;
    let x42 = x41 | x6;
    let x43 = x34 ^ x38;
    let x44 = x43 ^ x41;
    let x45 = a2 & x44;
    let x46 = x42 ^ x45;
    let x47 = a1 | x46;
    let x48 = x40 ^ x47;
    out[2] ^= x48;
    let x49 = x2 | x38;
    let x50 = x49 ^ x13;
    let x51 = x27 ^ x28;
    let x52 = a2 | x51;
    let x53 = x50 ^ x52;
    let x54 = x12 & x23;
    let x55 = x54 & x52;
    let x56 = a1 | x55;
    let x57 = x53 ^ x56;
    out[1] ^= x57;
    out
}

fn s4<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a1;
    let x2 = !a3;
    let x3 = a1 | a3;
    let x4 = a5 & x3;
    let x5 = x1 ^ x4;
    let x6 = a2 | a3;
    let x7 = x5 ^ x6;
    let x8 = a1 & a5;
    let x9 = x8 ^ x3;
    let x10 = a2 & x9;
    let x11 = a5 ^ x10;
    let x12 = a4 & x11;
    let x13 = x7 ^ x12;
    let x14 = x2 ^ x4;
    let x15 = a2 & x14;
    let x16 = x9 ^ x15;
    let x17 = x5 & x14;
    let x18 = a5 ^ x2;
    let x19 = a2 | x18;
    let x20 = x17 ^ x19;
    let x21 = a4 | x20;
    let x22 = x16 ^ x21;
    let x23 = a6 & x22;
    let x24 = x13 ^ x23;
    out[1] ^= x24;
    let x25 = !x13;
    let x26 = a6 | x22;
    let x27 = x25 ^ x26;
    out[0] ^= x27;
    let x28 = a2 & x11;
    let x29 = x28 ^ x17;
    let x30 = a3 ^ x10;
    let x31 = x30 ^ x19;
    let x32 = a4 & x31;
    let x33 = x29 ^ x32;
    let x34 = x25 ^ x33;
    let x35 = a2 & x34;
    let x36 = x24 ^ x35;
    let x37 = a4 | x34;
    let x38 = x36 ^ x37;
    let x39 = a6 & x38;
    let x40 = x33 ^ x39;
    out[3] ^= x40;
    let x41 = x26 ^ x38;
    let x42 = x41 ^ x40;
    out[2] ^= x42;
    out
}

fn s5<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a6;
    let x2 = !a3;
    let x3 = x1 | x2;
    let x4 = x3 ^ a4;
    let x5 = a1 & x3;
    let x6 = x4 ^ x5;
    let x7 = a6 | a4;
    let x8 = x7 ^ a3;
    let x9 = a3 | x7;
    let x10 = a1 | x9;
    let x11 = x8 ^ x10;
    let x12 = a5 & x11;
    let x13 = x6 ^ x12;
    let x14 = !x4;
    let x15 = x14 & a6;
    let x16 = a1 | x15;
    let x17 = x8 ^ x16;
    let x18 = a5 | x17;
    let x19 = x10 ^ x18;
    let x20 = a2 | x19;
    let x21 = x13 ^ x20;
    out[2] ^= x21;
    let x22 = x2 | x15;
    let x23 = x22 ^ a6;
    let x24 = a4 ^ x22;
    let x25 = a1 & x24;
    let x26 = x23 ^ x25;
    let x27 = a1 ^ x11;
    let x28 = x27 & x22;
    let x29 = a5 | x28;
    let x30 = x26 ^ x29;
    let x31 = a4 | x27;
    let x32 = !x31;
    let x33 = a2 | x32;
    let x34 = x30 ^ x33;
    out[1] ^= x34;
    let x35 = x2 ^ x15;
    let x36 = a1 & x35;
    let x37 = x14 ^ x36;
    let x38 = x5 ^ x7;
    let x39 = x38 & x34;
    let x40 = a5 | x39;
    let x41 = x37 ^ x40;
    let x42 = x2 ^ x5;
    let x43 = x42 & x16;
    let x44 = x4 & x27;
    let x45 = a5 & x44;
    let x46 = x43 ^ x45;
    let x47 = a2 | x46;
    let x48 = x41 ^ x47;
    out[0] ^= x48;
    let x49 = x24 & x48;
    let x50 = x49 ^ x5;
    let x51 = x11 ^ x30;
    let x52 = x51 | x50;
    let x53 = a5 & x52;
    let x54 = x50 ^ x53;
    let x55 = x14 ^ x19;
    let x56 = x55 ^ x34;
    let x57 = x4 ^ x16;
    let x58 = x57 & x30;
    let x59 = a5 & x58;
    let x60 = x56 ^ x59;
    let x61 = a2 | x60;
    let x62 = x54 ^ x61;
    out[3] ^= x62;
    out
}

fn s6<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a2;
    let x2 = !a5;
    let x3 = a2 ^ a6;
    let x4 = x3 ^ x2;
    let x5 = x4 ^ a1;
    let x6 = a5 & a6;
    let x7 = x6 | x1;
    let x8 = a5 & x5;
    let x9 = a1 & x8;
    let x10 = x7 ^ x9;
    let x11 = a4 & x10;
    let x12 = x5 ^ x11;
    let x13 = a6 ^ x10;
    let x14 = x13 & a1;
    let x15 = a2 & a6;
    let x16 = x15 ^ a5;
    let x17 = a1 & x16;
    let x18 = x2 ^ x17;
    let x19 = a4 | x18;
    let x20 = x14 ^ x19;
    let x21 = a3 & x20;
    let x22 = x12 ^ x21;
    out[1] ^= x22;
    let x23 = a6 ^ x18;
    let x24 = a1 & x23;
    let x25 = a5 ^ x24;
    let x26 = a2 ^ x17;
    let x27 = x26 | x6;
    let x28 = a4 & x27;
    let x29 = x25 ^ x28;
    let x30 = !x26;
    let x31 = a6 | x29;
    let x32 = !x31;
    let x33 = a4 & x32;
    let x34 = x30 ^ x33;
    let x35 = a3 & x34;
    let x36 = x29 ^ x35;
    out[3] ^= x36;
    let x37 = x6 ^ x34;
    let x38 = a5 & x23;
    let x39 = x38 ^ x5;
    let x40 = a4 | x39;
    let x41 = x37 ^ x40;
    let x42 = x16 | x24;
    let x43 = x42 ^ x1;
    let x44 = x15 ^ x24;
    let x45 = x44 ^ x31;
    let x46 = a4 | x45;
    let x47 = x43 ^ x46;
    let x48 = a3 | x47;
    let x49 = x41 ^ x48;
    out[0] ^= x49;
    let x50 = x5 | x38;
    let x51 = x50 ^ x6;
    let x52 = x8 & x31;
    let x53 = a4 | x52;
    let x54 = x51 ^ x53;
    let x55 = x30 & x43;
    let x56 = a3 | x55;
    let x57 = x54 ^ x56;
    out[2] ^= x57;
    out
}

fn s7<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a2;
    let x2 = !a5;
    let x3 = a2 & a4;
    let x4 = x3 ^ a5;
    let x5 = x4 ^ a3;
    let x6 = a4 & x4;
    let x7 = x6 ^ a2;
    let x8 = a3 & x7;
    let x9 = a1 ^ x8;
    let x10 = a6 | x9;
    let x11 = x5 ^ x10;
    let x12 = a4 & x2;
    let x13 = x12 | a2;
    let x14 = a2 | x2;
    let x15 = a3 & x14;
    let x16 = x13 ^ x15;
    let x17 = x6 ^ x11;
    let x18 = a6 | x17;
    let x19 = x16 ^ x18;
    let x20 = a1 & x19;
    let x21 = x11 ^ x20;
    out[0] ^= x21;
    let x22 = a2 | x21;
    let x23 = x22 ^ x6;
    let x24 = x23 ^ x15;
    let x25 = x5 ^ x6;
    let x26 = x25 | x12;
    let x27 = a6 | x26;
    let x28 = x24 ^ x27;
    let x29 = x1 & x19;
    let x30 = x23 & x26;
    let x31 = a6 & x30;
    let x32 = x29 ^ x31;
    let x33 = a1 | x32;
    let x34 = x28 ^ x33;
    out[3] ^= x34;
    let x35 = a4 & x16;
    let x36 = x35 | x1;
    let x37 = a6 & x36;
    let x38 = x11 ^ x37;
    let x39 = a4 & x13;
    let x40 = a3 | x7;
    let x41 = x39 ^ x40;
    let x42 = x1 | x24;
    let x43 = a6 | x42;
    let x44 = x41 ^ x43;
    let x45 = a1 | x44;
    let x46 = x38 ^ x45;
    out[1] ^= x46;
    let x47 = x8 ^ x44;
    let x48 = x6 ^ x15;
    let x49 = a6 | x48;
    let x50 = x47 ^ x49;
    let x51 = x19 ^ x44;
    let x52 = a4 ^ x25;
    let x53 = x52 & x46;
    let x54 = a6 & x53;
    let x55 = x51 ^ x54;
    let x56 = a1 | x55;
    let x57 = x50 ^ x56;
    out[2] ^= x57;
    out
}

fn s8<V: Plane>(a1: V, a2: V, a3: V, a4: V, a5: V, a6: V) -> [V; 4] {
    let mut out = [V::default(); 4];
    let x1 = !a1;
    let x2 = !a4;
    let x3 = a3 ^ x1;
    let x4 = a3 | x1;
    let x5 = x4 ^ x2;
    let x6 = a5 | x5;
    let x7 = x3 ^ x6;
    let x8 = x1 | x5;
    let x9 = x2 ^ x8;
    let x10 = a5 & x9;
    let x11 = x8 ^ x10;
    let x12 = a2 & x11;
    let x13 = x7 ^ x12;
    let x14 = x6 ^ x9;
    let x15 = x3 & x9;
    let x16 = a5 & x8;
    let x17 = x15 ^ x16;
    let x18 = a2 | x17;
    let x19 = x14 ^ x18;
    let x20 = a6 | x19;
    let x21 = x13 ^ x20;
    out[0] ^= x21;
    let x22 = a5 | x3;
    let x23 = x22 & x2;
    let x24 = !a3;
    let x25 = x24 & x8;
    let x26 = a5 & x4;
    let x27 = x25 ^ x26;
    let x28 = a2 | x27;
    let x29 = x23 ^ x28;
    let x30 = a6 & x29;
    let x31 = x13 ^ x30;
    out[3] ^= x31;
    let x32 = x5 ^ x6;
    let x33 = x32 ^ x22;
    let x34 = a4 | x13;
    let x35 = a2 & x34;
    let x36 = x33 ^ x35;
    let x37 = a1 & x33;
    let x38 = x37 ^ x8;
    let x39 = a1 ^ x23;
    let x40 = x39 & x7;
    let x41 = a2 & x40;
    let x42 = x38 ^ x41;
    let x43 = a6 | x42;
    let x44 = x36 ^ x43;
    out[2] ^= x44;
    let x45 = a1 ^ x10;
    let x46 = x45 ^ x22;
    let x47 = !x7;
    let x48 = x47 & x8;
    let x49 = a2 | x48;
    let x50 = x46 ^ x49;
    let x51 = x19 ^ x29;
    let x52 = x51 | x38;
    let x53 = a6 & x52;
    let x54 = x50 ^ x53;
    out[1] ^= x54;
    out
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::des_bitslice::crypt_batch_64;
    use crate::des_crypt::SBOX;

    /// Deterministic PRNG (same LCG family as the scalar tests).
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

    /// Run a 256-case batch through the widest SIMD path this
    /// build/machine offers: the dispatched slice API where it
    /// applies (AVX2 on x86_64), else the generic `u64x4`
    /// instantiation directly (same code, portable codegen).
    fn run_256(keys: &[[u8; 8]], salts: &[[u8; 2]]) -> Vec<[u8; 11]> {
        assert_eq!(keys.len(), 256);
        if let Some(out) = crypt_batch_simd(keys, salts) {
            return out;
        }
        crypt_batch_v::<u64x4>(keys, salts)
    }

    fn check_sboxes_v<V: Plane>() {
        // Input planes: every word group replicates the scalar
        // pattern — bit l of plane p = bit (5 - p) of l — so each
        // word checks all 64 inputs against the FIPS table.
        let mut scalar_planes = [0u64; 6];
        for (p, plane) in scalar_planes.iter_mut().enumerate() {
            for l in 0..64u64 {
                if (l >> (5 - p)) & 1 == 1 {
                    *plane |= 1 << l;
                }
            }
        }
        let mut planes = [V::default(); 6];
        for (p, plane) in planes.iter_mut().enumerate() {
            let ws = [scalar_planes[p]; 4];
            *plane = V::from_words(&ws[..V::WORDS]);
        }
        let fns: [fn(V, V, V, V, V, V) -> [V; 4]; 8] = [
            s1::<V>,
            s2::<V>,
            s3::<V>,
            s4::<V>,
            s5::<V>,
            s6::<V>,
            s7::<V>,
            s8::<V>,
        ];
        for (i, f) in fns.iter().enumerate() {
            let out = f(planes[0], planes[1], planes[2], planes[3], planes[4], planes[5]);
            for w in 0..V::WORDS {
                for v in 0..64usize {
                    let row = (((v & 0x20) >> 4) | (v & 1)) as usize;
                    let col = ((v >> 1) & 0xF) as usize;
                    let expected = SBOX[i][row * 16 + col];
                    for m in 0..4 {
                        let got = ((out[m].word(w) >> v) & 1) as u8;
                        let want = (expected >> (3 - m)) & 1;
                        assert_eq!(
                            got, want,
                            "S{} word {} input {:06b} output bit {}: got {}, want {}",
                            i + 1,
                            w,
                            v,
                            m,
                            got,
                            want
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sboxes_match_fips_tables_exhaustively_simd() {
        check_sboxes_v::<u64x2>();
        check_sboxes_v::<u64x4>();
    }

    #[test]
    fn fips_des_vector_via_simd() {
        let keys = [0x133457799BBCDFF1u64; LANES128];
        let blocks = [0x0123456789ABCDEFu64; LANES128];
        let out = des_encrypt_batch_128(&keys, &blocks, &[0u32; LANES128], 1);
        assert!(out.iter().all(|&v| v == 0x85E813540F0AB405));
        #[cfg(target_arch = "x86_64")]
        if avx2_available() {
            let keys = [0x133457799BBCDFF1u64; LANES256];
            let blocks = [0x0123456789ABCDEFu64; LANES256];
            // SAFETY: AVX2 checked immediately above.
            let out = unsafe {
                des_encrypt_batch_256(&keys, &blocks, &[0u32; LANES256], 1)
            };
            assert!(out.iter().all(|&v| v == 0x85E813540F0AB405));
        }
    }

    #[test]
    fn batch_128_matches_scalar_known_answers() {
        let mut keys = [*b"istrip\0\0"; LANES128];
        let mut salts = [*b"st"; LANES128];
        keys[1] = *b"password";
        salts[1] = crate::scheme_a_salt(b"password");
        keys[2] = *b"Wikipedi";
        salts[2] = crate::scheme_a_salt(b"Wikipedia");
        let out = crypt_batch_128(&keys, &salts);
        assert_eq!(&out[0][1..], b"/WG5qp963c".as_slice());
        assert_eq!(&out[1][1..], b"ozOtJW9BFA".as_slice());
        assert_eq!(&out[2][1..], b"Ig9vRBfuyA".as_slice());
        for l in 0..3 {
            let scalar = des_crypt::crypt(&keys[l], salts[l]);
            assert_eq!(&out[l][..], &scalar.as_bytes()[2..13]);
        }
    }

    /// 102,400 random key/salt cases: the 256-wide SIMD path
    /// against the Phase 6 scalar bitslice, lane by lane.
    #[test]
    fn simd_matches_scalar_bitslice_random_102400() {
        let mut rng = Lcg(0x243F6A8885A308D3);
        let mut checked = 0usize;
        for _ in 0..400 {
            let mut keys = vec![[0u8; 8]; 256];
            let mut salts = vec![[0u8; 2]; 256];
            for l in 0..256 {
                for b in keys[l].iter_mut() {
                    *b = rng.next() as u8;
                }
                salts[l] = [
                    ALPHABET[(rng.next() % 64) as usize],
                    ALPHABET[(rng.next() % 64) as usize],
                ];
            }
            let simd = run_256(&keys, &salts);
            for chunk in 0..4 {
                let mut k64 = [[0u8; 8]; 64];
                let mut s64 = [[0u8; 2]; 64];
                k64.copy_from_slice(&keys[chunk * 64..chunk * 64 + 64]);
                s64.copy_from_slice(&salts[chunk * 64..chunk * 64 + 64]);
                let scalar = crypt_batch_64(&k64, &s64);
                for l in 0..64 {
                    assert_eq!(
                        simd[chunk * 64 + l],
                        scalar[l],
                        "case {} key {:02x?}",
                        checked,
                        keys[chunk * 64 + l]
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 102_400);
    }

    /// 16,384 random cases: the 128-wide path directly against
    /// the Phase 1 scalar reference (`des_crypt::crypt`), so the
    /// chain of trust does not stop at Phase 6 code.
    #[test]
    fn simd128_matches_des_crypt_random_16384() {
        let mut rng = Lcg(0xA5A5A5A55A5A5A5A);
        let mut checked = 0usize;
        for _ in 0..128 {
            let mut keys = [[0u8; 8]; LANES128];
            let mut salts = [[0u8; 2]; LANES128];
            for l in 0..LANES128 {
                for b in keys[l].iter_mut() {
                    *b = rng.next() as u8;
                }
                salts[l] = [
                    ALPHABET[(rng.next() % 64) as usize],
                    ALPHABET[(rng.next() % 64) as usize],
                ];
            }
            let out = crypt_batch_128(&keys, &salts);
            for l in 0..LANES128 {
                let scalar = des_crypt::crypt(&keys[l], salts[l]);
                assert_eq!(
                    &out[l][..],
                    &scalar.as_bytes()[2..13],
                    "case {} key {:02x?} salt {:?}",
                    checked,
                    keys[l],
                    salts[l]
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 16_384);
    }

    /// The full 65,536-pair salt sweep (Phase 3 construction)
    /// through the 256-wide path, compared directly against the
    /// Phase 1 scalar reference.
    #[test]
    fn simd_matches_des_crypt_salt_sweep_65536() {
        let mut checked = 0usize;
        for chunk in 0..256u32 {
            let mut keys = vec![[0u8; 8]; 256];
            let mut salts = vec![[0u8; 2]; 256];
            for l in 0..256 {
                let n = chunk * 256 + l as u32;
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
                salts[l] = crate::scheme_a_salt(&key);
            }
            let out = run_256(&keys, &salts);
            for l in 0..256 {
                let scalar = des_crypt::crypt(&keys[l], salts[l]);
                assert_eq!(
                    &out[l][..],
                    &scalar.as_bytes()[2..13],
                    "sweep key {:02x?}",
                    keys[l]
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 65_536);
    }
}
