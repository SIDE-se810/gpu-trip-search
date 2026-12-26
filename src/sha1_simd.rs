//! Multi-buffer SHA-1 (Phase 14): 8 independent keys hashed in
//! parallel, one key per `u32x8` lane (AVX2). This is the
//! technique behind MERIKEN's Finder 0.10 reaching ~333M
//! trips/s CPU scheme B on the 5700X where the single-stream
//! SHA-NI path (the `sha1` crate) reaches ~100M: the message
//! schedule and all 80 rounds run as vector ops across lanes,
//! so one instruction stream does 8 digests' work.
//!
//! Scope: keys of at most 55 bytes, i.e. a single SHA-1 block
//! per key with the padding fully determined by the length.
//! That covers every key this tool enumerates (scheme B keys
//! are a fixed 12 bytes in both charsets). Longer keys return
//! `None` and the caller falls back to the scalar path.
//!
//! Correctness oracle: the `sha1` crate, via
//! [`crate::trip_sha1::trip_sha1`] and the CPU engine's
//! `trip_b_bytes`. The unit tests below check agreement on
//! known answers, structured keys and random keys of every
//! supported length; the engine additionally gates the path
//! with a >= 1M-key agreement harness (`test-sha1-simd` CLI
//! mode) before it is used for searching.

use wide::u32x8;

/// Whether the 8-lane AVX2 path can run on this machine/build.
pub fn sha1_simd_usable() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// SHA-1 digests of exactly 8 keys, one per lane. Returns
/// `None` when the SIMD path is unusable on this machine or
/// any key exceeds 55 bytes (multi-block); the caller then
/// uses the scalar path. Lane order is preserved.
pub fn sha1_multi_8(keys: &[&[u8]; 8]) -> Option<[[u8; 20]; 8]> {
    if keys.iter().any(|k| k.len() > 55) {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if sha1_simd_usable() {
            // SAFETY: AVX2 availability was just checked.
            return Some(unsafe { sha1_multi_8_avx2(keys) });
        }
    }
    None
}

const H0: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sha1_multi_8_avx2(keys: &[&[u8]; 8]) -> [[u8; 20]; 8] {
    // Build the padded single block per lane and transpose the
    // 16 message words into lane vectors.
    let mut w = [u32x8::splat(0); 16];
    {
        let mut words = [[0u32; 8]; 16];
        for (lane, key) in keys.iter().enumerate() {
            let mut block = [0u8; 64];
            block[..key.len()].copy_from_slice(key);
            block[key.len()] = 0x80;
            block[60..64].copy_from_slice(&((key.len() as u64) * 8).to_be_bytes()[4..]);
            for j in 0..16 {
                words[j][lane] =
                    u32::from_be_bytes(block[4 * j..4 * j + 4].try_into().unwrap());
            }
        }
        for j in 0..16 {
            w[j] = u32x8::from(words[j]);
        }
    }

    let mut a = u32x8::splat(H0[0]);
    let mut b = u32x8::splat(H0[1]);
    let mut c = u32x8::splat(H0[2]);
    let mut d = u32x8::splat(H0[3]);
    let mut e = u32x8::splat(H0[4]);

    // One round: `f` is the band's boolean function, `k` its
    // constant. The message word for round t is w[t & 15];
    // rounds >= 16 first extend the schedule in place (slot
    // t & 15 still holds W[t-16] at that point, exactly the
    // value the extension needs).
    macro_rules! round {
        ($t:expr, $f:expr, $k:expr) => {{
            let t = $t;
            if t >= 16 {
                let v = w[(t - 3) & 15] ^ w[(t - 8) & 15] ^ w[(t - 14) & 15] ^ w[t & 15];
                w[t & 15] = (v << 1) | (v >> 31);
            }
            let f: u32x8 = $f;
            let temp = ((a << 5) | (a >> 27)) + f + e + u32x8::splat($k) + w[t & 15];
            e = d;
            d = c;
            c = (b << 30) | (b >> 2);
            b = a;
            a = temp;
        }};
    }

    for t in 0..20 {
        // Ch: d ^ (b & (c ^ d))
        round!(t, d ^ (b & (c ^ d)), 0x5A827999u32);
    }
    for t in 20..40 {
        round!(t, b ^ c ^ d, 0x6ED9EBA1u32);
    }
    for t in 40..60 {
        // Maj: (b & c) | (d & (b | c))
        round!(t, (b & c) | (d & (b | c)), 0x8F1BBCDCu32);
    }
    for t in 60..80 {
        round!(t, b ^ c ^ d, 0xCA62C1D6u32);
    }

    let h = [
        a + u32x8::splat(H0[0]),
        b + u32x8::splat(H0[1]),
        c + u32x8::splat(H0[2]),
        d + u32x8::splat(H0[3]),
        e + u32x8::splat(H0[4]),
    ];
    let cols: [[u32; 8]; 5] = [
        h[0].to_array(),
        h[1].to_array(),
        h[2].to_array(),
        h[3].to_array(),
        h[4].to_array(),
    ];
    let mut out = [[0u8; 20]; 8];
    for lane in 0..8 {
        for i in 0..5 {
            out[lane][4 * i..4 * i + 4].copy_from_slice(&cols[i][lane].to_be_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha1::{Digest, Sha1};

    fn oracle(key: &[u8]) -> [u8; 20] {
        Sha1::digest(key).into()
    }

    fn check(keys: &[&[u8]; 8]) {
        let got = sha1_multi_8(keys).expect("SIMD path must be usable in tests");
        for (lane, k) in keys.iter().enumerate() {
            assert_eq!(got[lane], oracle(k), "lane {} key {:?}", lane, k);
        }
    }

    #[test]
    fn known_answers_and_edges() {
        if !sha1_simd_usable() {
            return;
        }
        // FIPS 180-1 examples (<= 55 bytes) and length edges,
        // packed 8 at a time with mixed lengths per batch.
        let keys: [&[u8]; 8] = [
            b"",
            b"abc",
            b"a",
            b"message digest",
            b"abcdefghijklmnopqrstuvwxyz",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnop",
            &[0u8; 55],
            &[0xFFu8; 54],
        ];
        // The 56-byte FIPS key exceeds the single-block scope;
        // swap it out before checking.
        let mut keys = keys;
        keys[5] = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopno";
        check(&keys);
        // All-same-length batches at the padding boundaries.
        for len in [0usize, 1, 54, 55] {
            let owned: Vec<Vec<u8>> = (0..8).map(|i| vec![0x61 + i as u8; len]).collect();
            let refs: [&[u8]; 8] = owned
                .iter()
                .map(|v| v.as_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            check(&refs);
        }
        // SJIS-shaped keys: double-byte sequences, 12 bytes.
        let sjis: [&[u8]; 8] = [
            &[0x82, 0xA0, 0x82, 0xA0, 0x82, 0xA0, 0x82, 0xA0, 0x82, 0xA0, 0x82, 0xA0],
            &[0x81, 0x40, 0x81, 0x40, 0x81, 0x40, 0x81, 0x40, 0x81, 0x40, 0x81, 0x40],
            &[0x21, 0x21, 0x21, 0x21, 0x21, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7],
            b"00000001zNaM",
            b"zzzzzzzzzzzz",
            &[0xA1, 0xDF, 0xA1, 0xDF, 0xA1, 0xDF, 0xA1, 0xDF, 0xA1, 0xDF, 0xA1, 0xDF],
            &[0xE0, 0x40, 0xE0, 0x40, 0xE0, 0x40, 0xE0, 0x40, 0xE0, 0x40, 0xE0, 0x40],
            &[0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B],
        ];
        check(&sjis);
    }

    #[test]
    fn random_agreement() {
        if !sha1_simd_usable() {
            return;
        }
        // Deterministic LCG, same family as the DES tests.
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        // 16,384 batches = 131,072 keys, lengths cycling through
        // the full supported range with a 12-byte bias (the
        // production length).
        for batch in 0..16_384 {
            let mut owned: Vec<Vec<u8>> = Vec::with_capacity(8);
            for lane in 0..8 {
                let len = match (batch + lane) % 4 {
                    0 | 1 => 12,
                    2 => (next() % 56) as usize,
                    _ => [0usize, 1, 54, 55][(next() % 4) as usize],
                };
                let mut k = vec![0u8; len];
                for byte in k.iter_mut() {
                    *byte = next() as u8;
                }
                owned.push(k);
            }
            let refs: [&[u8]; 8] = owned
                .iter()
                .map(|v| v.as_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            check(&refs);
        }
    }

    #[test]
    fn too_long_keys_declined() {
        let long = [0u8; 56];
        let keys: [&[u8]; 8] = [&long, b"a", b"b", b"c", b"d", b"e", b"f", b"g"];
        assert!(sha1_multi_8(&keys).is_none());
    }
}
