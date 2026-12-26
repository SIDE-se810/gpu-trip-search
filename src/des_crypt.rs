//! Traditional DES crypt (the `crypt(3)` used by Perl `crypt()`), hand-written
//! from the public FIPS 46-3 DES definition plus the crypt-specific salt
//! perturbation. There is no reliable Rust crate for this, so the Phase 0
//! test vectors (see `files/test-vectors.md`, "方式A") are the judge.
//!
//! Algorithm summary (all points confirmed in Phase 0):
//! - Key: the low 7 bits of each of the first 8 key bytes, each placed above
//!   a zero parity bit. Shorter keys are zero-padded; longer keys truncated.
//! - Salt: 12-bit value, first salt char is the low 6 bits
//!   (`value = idx(c0) + 64 * idx(c1)` in the `./0-9A-Za-z` alphabet).
//! - Perturbation: in every Feistel round, if bit `i` of the salt is set,
//!   bits `i` and `i + 24` of the E-box output are swapped, where bit
//!   positions count from the most-significant bit of the 48-bit E output.
//! - The zero block is encrypted 25 times (full DES passes chained the
//!   standard UFC way: IP and FP cancel between passes, leaving an L/R swap).
//! - Output: 2 salt chars + 11 chars encoding the 64-bit result, most
//!   significant bits first, in the `./0-9A-Za-z` alphabet; the last char
//!   carries only 4 bits, which is why a trip's 10th character is limited
//!   to the 16 chars `.26AEIMQUYcgkosw`.
//!
//! This file is kept small and table-driven so the same logic can be
//! mirrored into the OpenCL C kernel in Phase 3.

/// The crypt(3) base-64 alphabet, in order.
pub const ALPHABET: &[u8; 64] = b"./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The 12-bit salt value of a normalised 2-char salt:
/// `idx(c0) + 64 * idx(c1)` in the [`ALPHABET`] order. Shared with
/// the bitslice implementation (`des_bitslice`).
pub fn salt_value(salt: [u8; 2]) -> u32 {
    alphabet_index(salt[0]) + 64 * alphabet_index(salt[1])
}

fn alphabet_index(c: u8) -> u32 {
    match c {
        b'.' => 0,
        b'/' => 1,
        b'0'..=b'9' => (c - b'0') as u32 + 2,
        b'A'..=b'Z' => (c - b'A') as u32 + 12,
        b'a'..=b'z' => (c - b'a') as u32 + 38,
        _ => panic!("byte {c:#04x} is not in the crypt alphabet"),
    }
}

/// Generic bit permutation: `table` holds 1-based bit positions counted
/// from the most-significant bit of an `inbits`-wide value (FIPS style).
fn permute(block: u64, table: &[u8], inbits: u32) -> u64 {
    let mut out = 0u64;
    for &pos in table {
        out = (out << 1) | ((block >> (inbits - pos as u32)) & 1);
    }
    out
}

pub(crate) const IP: [u8; 64] = [
    58, 50, 42, 34, 26, 18, 10, 2, 60, 52, 44, 36, 28, 20, 12, 4, //
    62, 54, 46, 38, 30, 22, 14, 6, 64, 56, 48, 40, 32, 24, 16, 8, //
    57, 49, 41, 33, 25, 17, 9, 1, 59, 51, 43, 35, 27, 19, 11, 3, //
    61, 53, 45, 37, 29, 21, 13, 5, 63, 55, 47, 39, 31, 23, 15, 7,
];

pub(crate) const FP: [u8; 64] = [
    40, 8, 48, 16, 56, 24, 64, 32, 39, 7, 47, 15, 55, 23, 63, 31, //
    38, 6, 46, 14, 54, 22, 62, 30, 37, 5, 45, 13, 53, 21, 61, 29, //
    36, 4, 44, 12, 52, 20, 60, 28, 35, 3, 43, 11, 51, 19, 59, 27, //
    34, 2, 42, 10, 50, 18, 58, 26, 33, 1, 41, 9, 49, 17, 57, 25,
];

pub(crate) const E_TABLE: [u8; 48] = [
    32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, //
    8, 9, 10, 11, 12, 13, 12, 13, 14, 15, 16, 17, //
    16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25, //
    24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1,
];

pub(crate) const P_TABLE: [u8; 32] = [
    16, 7, 20, 21, 29, 12, 28, 17, 1, 15, 23, 26, //
    5, 18, 31, 10, 2, 8, 24, 14, 32, 27, 3, 9, //
    19, 13, 30, 6, 22, 11, 4, 25,
];

pub(crate) const PC1: [u8; 56] = [
    57, 49, 41, 33, 25, 17, 9, 1, 58, 50, 42, 34, 26, 18, //
    10, 2, 59, 51, 43, 35, 27, 19, 11, 3, 60, 52, 44, 36, //
    63, 55, 47, 39, 31, 23, 15, 7, 62, 54, 46, 38, 30, 22, //
    14, 6, 61, 53, 45, 37, 29, 21, 13, 5, 28, 20, 12, 4,
];

pub(crate) const PC2: [u8; 48] = [
    14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10, //
    23, 19, 12, 4, 26, 8, 16, 7, 27, 20, 13, 2, //
    41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48, //
    44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32,
];

pub(crate) const ROTATIONS: [u32; 16] = [1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1];

pub(crate) const SBOX: [[u8; 64]; 8] = [
    [
        14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7, //
        0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8, //
        4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0, //
        15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13,
    ],
    [
        15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10, //
        3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5, //
        0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15, //
        13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9,
    ],
    [
        10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8, //
        13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1, //
        13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7, //
        1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12,
    ],
    [
        7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15, //
        13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9, //
        10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4, //
        3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14,
    ],
    [
        2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9, //
        14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6, //
        4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14, //
        11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3,
    ],
    [
        12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11, //
        10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8, //
        9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6, //
        4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13,
    ],
    [
        4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1, //
        13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6, //
        1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2, //
        6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12,
    ],
    [
        13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7, //
        1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2, //
        7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8, //
        2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11,
    ],
];

fn subkeys(key64: u64) -> [u64; 16] {
    let k56 = permute(key64, &PC1, 64);
    let mut c = (k56 >> 28) & 0x0FFF_FFFF;
    let mut d = k56 & 0x0FFF_FFFF;
    let mut subs = [0u64; 16];
    for (i, &rot) in ROTATIONS.iter().enumerate() {
        c = ((c << rot) | (c >> (28 - rot))) & 0x0FFF_FFFF;
        d = ((d << rot) | (d >> (28 - rot))) & 0x0FFF_FFFF;
        subs[i] = permute((c << 28) | d, &PC2, 56);
    }
    subs
}

fn feistel(r: u32, subkey: u64, salt: u32) -> u32 {
    let mut e = permute(r as u64, &E_TABLE, 32);
    // crypt(3) salt perturbation: if bit i of the salt is set, swap bits
    // i and i+24 of the E-box output (positions counted from the MSB of
    // the 48-bit value). Traditional crypt uses a 12-bit salt; the loop
    // covers the full 24-bit range of the general formulation, with the
    // upper bits always zero for our callers.
    for i in 0..24u32 {
        if (salt >> i) & 1 == 1 {
            let p1 = 47 - i;
            let p2 = 47 - (i + 24);
            let b1 = (e >> p1) & 1;
            let b2 = (e >> p2) & 1;
            e = (e & !(1u64 << p1) & !(1u64 << p2)) | (b2 << p1) | (b1 << p2);
        }
    }
    let x = e ^ subkey;
    let mut out = 0u32;
    for i in 0..8 {
        let six = ((x >> (42 - 6 * i)) & 0x3F) as usize;
        let row = (((six & 0x20) >> 4) | (six & 1)) as usize;
        let col = ((six >> 1) & 0xF) as usize;
        out = (out << 4) | SBOX[i][row * 16 + col] as u32;
    }
    permute(out as u64, &P_TABLE, 32) as u32
}

/// One or more chained DES passes over a 64-bit block. Exposed for tests
/// and for the Phase 2/3 cross-checks against the GPU kernels.
pub fn des_encrypt_block(key64: u64, block: u64, salt: u32, rounds: usize) -> u64 {
    let subs = subkeys(key64);
    let b = permute(block, &IP, 64);
    let mut l = (b >> 32) as u32;
    let mut r = b as u32;
    for pass in 0..rounds {
        for &k in &subs {
            let new_r = l ^ feistel(r, k, salt);
            l = r;
            r = new_r;
        }
        // The pass pre-output is R16||L16. Chaining the next pass through
        // IP(FP(pre-output)) reduces to swapping L and R, so swap unless
        // this was the last pass.
        if pass + 1 != rounds {
            std::mem::swap(&mut l, &mut r);
        }
    }
    permute(((r as u64) << 32) | l as u64, &FP, 64)
}

/// Convert a raw key (first 8 bytes) into the 64-bit DES key integer:
/// the low 7 bits of each byte, each followed by a zero parity bit.
/// Missing bytes are zero — this is both the truncation and the padding
/// rule of traditional crypt.
pub(crate) fn key_to_u64(key: &[u8]) -> u64 {
    let mut v = 0u64;
    for (i, &c) in key.iter().take(8).enumerate() {
        v |= ((c & 0x7F) as u64) << (57 - 8 * i);
    }
    v
}

/// Traditional DES crypt: returns the full 13-character string
/// (2 salt chars + 11 encoded chars), exactly like Perl `crypt($key, $salt)`.
/// `salt` must already be normalised into the `./0-9A-Za-z` alphabet
/// (see `crate::scheme_a_salt`).
pub fn crypt(key: &[u8], salt: [u8; 2]) -> String {
    let result = des_encrypt_block(key_to_u64(key), 0, salt_value(salt), 25);
    let mut out = String::with_capacity(13);
    out.push(salt[0] as char);
    out.push(salt[1] as char);
    for j in 0..10 {
        out.push(ALPHABET[((result >> (58 - 6 * j)) & 63) as usize] as char);
    }
    out.push(ALPHABET[((result & 0xF) << 2) as usize] as char);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fips_des_vector() {
        // FIPS 46-3 worked example: plain DES, no salt, one pass.
        let ct = des_encrypt_block(0x133457799BBCDFF1, 0x0123456789ABCDEF, 0, 1);
        assert_eq!(ct, 0x85E813540F0AB405);
    }

    #[test]
    fn crypt_matches_perl_for_istrip() {
        // Perl: crypt("istrip", "st") == "stJ/WG5qp963c"
        assert_eq!(crypt(b"istrip", *b"st"), "stJ/WG5qp963c");
    }
}
