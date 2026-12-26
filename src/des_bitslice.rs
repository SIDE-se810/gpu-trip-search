//! Bitslice DES crypt: the traditional `crypt(3)` of
//! [`crate::des_crypt`] evaluated for **64 candidates at once**.
//!
//! Every bit position of the DES state is one `u64` "plane" whose
//! bit `l` holds that bit for lane (candidate) `l`. All DES
//! permutations (IP, FP, E, P, PC1, PC2, and the key-schedule
//! rotations) are then pure wiring — index remapping of planes,
//! resolved at compile time — and only the S-boxes, the subkey XOR,
//! the salt perturbation and the Feistel XOR cost instructions.
//!
//! Per-lane keys and per-lane salts are fully supported: the key
//! schedule runs in bitsliced form from the per-lane key planes,
//! and the crypt salt perturbation (swap E-output bits `i` and
//! `i + 24` when salt bit `i` is set) becomes a per-lane
//! conditional swap, selected by the salt-bit plane. This is what
//! a trip search needs: in one batch of 64 consecutive counters,
//! every lane has a different key AND (through bytes 1..2 of the
//! key) usually a different salt.
//!
//! The S-box boolean circuits are Matthew Kwan's optimised
//! expressions (March 1998), taken from `sboxes.c` at
//! <https://darkside.com.au/bitslice/>. Kwan's licence: "This
//! software may be modified, redistributed, and used for any
//! purpose, so long as its origin is acknowledged." His gate
//! counts average ~56 gates per S-box. Input convention (verified
//! exhaustively against the FIPS tables in the tests below):
//! `a1..a6` are the six S-box input bits in FIPS order (a1 = the
//! first / most significant bit, the one paired with a6 to form
//! the row), and `out1..out4` are the four output bits, most
//! significant first. Kwan's C code XOR-accumulates into
//! caller-zeroed outputs; the port returns `[u64; 4]` accumulated
//! from zero in the same order.
//!
//! Bit numbering follows the scalar reference exactly: plane index
//! `i` everywhere in this module is the FIPS bit position counted
//! from the most significant bit (plane 0 = FIPS bit 1).

use crate::des_crypt::{self, ALPHABET, E_TABLE, FP, IP, P_TABLE, PC1, PC2, ROTATIONS};

/// Number of parallel candidates in one batch.
pub const LANES: usize = 64;

/// Transpose 64 words into bit planes: `planes[i]` bit `l` is
/// FIPS bit `i + 1` (counted from the MSB) of `values[l]`.
fn transpose_in(values: &[u64; LANES]) -> [u64; LANES] {
    let mut planes = [0u64; LANES];
    for (l, &v) in values.iter().enumerate() {
        for (i, p) in planes.iter_mut().enumerate() {
            *p |= ((v >> (63 - i)) & 1) << l;
        }
    }
    planes
}

/// Inverse of [`transpose_in`].
fn transpose_out(planes: &[u64; LANES]) -> [u64; LANES] {
    let mut values = [0u64; LANES];
    for (i, &p) in planes.iter().enumerate() {
        if p == 0 {
            continue;
        }
        for (l, v) in values.iter_mut().enumerate() {
            *v |= ((p >> l) & 1) << (63 - i);
        }
    }
    values
}

/// Bitsliced key schedule: from the 64 key planes, the sixteen
/// 48-plane subkeys. PC1, the per-round rotations and PC2 are all
/// wiring, so this costs only array copies.
fn subkey_planes(key_planes: &[u64; LANES]) -> [[u64; 48]; 16] {
    let mut c = [0u64; 28];
    let mut d = [0u64; 28];
    for k in 0..28 {
        c[k] = key_planes[(PC1[k] - 1) as usize];
        d[k] = key_planes[(PC1[28 + k] - 1) as usize];
    }
    let mut subs = [[0u64; 48]; 16];
    let mut rot = 0usize;
    for (r, sub) in subs.iter_mut().enumerate() {
        rot += ROTATIONS[r] as usize;
        let mut cd = [0u64; 56];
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

/// One bitsliced Feistel round function: E expansion (wiring),
/// the crypt salt perturbation as per-lane conditional swaps,
/// subkey XOR, the eight S-box circuits, and the P permutation
/// (wiring). `salt_planes[i]` is the plane of salt bit `i`;
/// `active_salt_bits` is the OR of all lanes' salt values, used
/// to skip swap pairs no lane needs (bits above 11 are never set
/// for real crypt salts).
fn feistel(
    r: &[u64; 32],
    subkey: &[u64; 48],
    salt_planes: &[u64; 24],
    active_salt_bits: u32,
) -> [u64; 32] {
    let mut e = [0u64; 48];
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
    let mut x = [0u64; 48];
    for k in 0..48 {
        x[k] = e[k] ^ subkey[k];
    }
    let mut s = [0u64; 32];
    s[0..4].copy_from_slice(&s1(x[0], x[1], x[2], x[3], x[4], x[5]));
    s[4..8].copy_from_slice(&s2(x[6], x[7], x[8], x[9], x[10], x[11]));
    s[8..12].copy_from_slice(&s3(x[12], x[13], x[14], x[15], x[16], x[17]));
    s[12..16].copy_from_slice(&s4(x[18], x[19], x[20], x[21], x[22], x[23]));
    s[16..20].copy_from_slice(&s5(x[24], x[25], x[26], x[27], x[28], x[29]));
    s[20..24].copy_from_slice(&s6(x[30], x[31], x[32], x[33], x[34], x[35]));
    s[24..28].copy_from_slice(&s7(x[36], x[37], x[38], x[39], x[40], x[41]));
    s[28..32].copy_from_slice(&s8(x[42], x[43], x[44], x[45], x[46], x[47]));
    let mut out = [0u64; 32];
    for k in 0..32 {
        out[k] = s[(P_TABLE[k] - 1) as usize];
    }
    out
}

/// Bitsliced version of [`des_crypt::des_encrypt_block`]: encrypt
/// `blocks[l]` under `key64s[l]` with per-lane salt `salts[l]`,
/// chained for `passes` passes (25 for crypt). Lane-for-lane
/// identical to calling the scalar function 64 times.
pub fn des_encrypt_batch_64(
    key64s: &[u64; LANES],
    blocks: &[u64; LANES],
    salts: &[u32; LANES],
    passes: usize,
) -> [u64; LANES] {
    let subs = subkey_planes(&transpose_in(key64s));
    let mut salt_planes = [0u64; 24];
    let mut salt_or = 0u32;
    for (l, &sv) in salts.iter().enumerate() {
        salt_or |= sv;
        for (i, p) in salt_planes.iter_mut().enumerate() {
            *p |= (((sv >> i) & 1) as u64) << l;
        }
    }
    let block_planes = transpose_in(blocks);
    let mut l = [0u64; 32];
    let mut r = [0u64; 32];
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
            let f = feistel(&r, sub, &salt_planes, salt_or);
            let mut nr = [0u64; 32];
            for k in 0..32 {
                nr[k] = l[k] ^ f[k];
            }
            l = r;
            r = nr;
        }
        // Same chaining shortcut as the scalar code: IP/FP cancel
        // between passes, leaving an L/R swap.
        if pass + 1 != passes {
            std::mem::swap(&mut l, &mut r);
        }
    }
    let mut pre = [0u64; LANES];
    pre[..32].copy_from_slice(&r);
    pre[32..].copy_from_slice(&l);
    let mut outp = [0u64; LANES];
    for k in 0..64 {
        outp[k] = pre[(FP[k] - 1) as usize];
    }
    transpose_out(&outp)
}

/// Traditional DES crypt for 64 (key, salt) pairs at once.
///
/// `keys[l]` is the raw key exactly as the scalar
/// [`des_crypt::crypt`] takes it (first 8 bytes used, low 7 bits
/// of each); `salts[l]` is the normalised 2-char salt. The return
/// value is the 11 encoded characters of the crypt output — the
/// full 13-char crypt string is `salt[0] salt[1]` followed by
/// these 11 chars, and the scheme A trip is chars `[1..11]` of
/// this return value (i.e. `full[3..]` of the scalar string).
pub fn crypt_batch_64(
    keys: &[[u8; 8]; LANES],
    salts: &[[u8; 2]; LANES],
) -> [[u8; 11]; LANES] {
    let mut key64s = [0u64; LANES];
    let mut salt_values = [0u32; LANES];
    for l in 0..LANES {
        key64s[l] = des_crypt::key_to_u64(&keys[l]);
        salt_values[l] = des_crypt::salt_value(salts[l]);
    }
    let results = des_encrypt_batch_64(&key64s, &[0u64; LANES], &salt_values, 25);
    let mut out = [[0u8; 11]; LANES];
    for (l, &result) in results.iter().enumerate() {
        for j in 0..10 {
            out[l][j] = ALPHABET[((result >> (58 - 6 * j)) & 63) as usize];
        }
        out[l][10] = ALPHABET[((result & 0xF) << 2) as usize];
    }
    out
}

// ---------------------------------------------------------------------
// S-box circuits by Matthew Kwan (see the module header for the
// source and licence). Each function returns [out1, out2, out3,
// out4] accumulated from zero with XOR, exactly as the C original
// accumulates into caller-zeroed outputs.
// ---------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn s1(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s2(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s3(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s4(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s5(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s6(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s7(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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

fn s8(a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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
    use crate::des_crypt::SBOX;

    /// Deterministic PRNG (same LCG family as the Phase 3 harness).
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

    /// Exhaustive per-S-box check: lane `l` of the input planes
    /// encodes the 6-bit value `l`, so one call per box checks all
    /// 64 inputs against the FIPS table in `des_crypt`.
    #[test]
    fn sboxes_match_fips_tables_exhaustively() {
        // Input planes: bit l of plane p = bit (5 - p) of l
        // (plane 0 = first / most significant input bit).
        let mut planes = [0u64; 6];
        for (p, plane) in planes.iter_mut().enumerate() {
            for l in 0..64u64 {
                if (l >> (5 - p)) & 1 == 1 {
                    *plane |= 1 << l;
                }
            }
        }
        let fns: [fn(u64, u64, u64, u64, u64, u64) -> [u64; 4]; 8] =
            [s1, s2, s3, s4, s5, s6, s7, s8];
        for (i, f) in fns.iter().enumerate() {
            let out = f(planes[0], planes[1], planes[2], planes[3], planes[4], planes[5]);
            for v in 0..64usize {
                let row = (((v & 0x20) >> 4) | (v & 1)) as usize;
                let col = ((v >> 1) & 0xF) as usize;
                let expected = SBOX[i][row * 16 + col];
                for m in 0..4 {
                    let got = ((out[m] >> v) & 1) as u8;
                    let want = (expected >> (3 - m)) & 1;
                    assert_eq!(
                        got, want,
                        "S{} input {:06b} output bit {}: got {}, want {} (table value {})",
                        i + 1,
                        v,
                        m,
                        got,
                        want,
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn fips_des_vector_via_batch() {
        // FIPS 46-3 worked example through the batch path.
        let keys = [0x133457799BBCDFF1u64; LANES];
        let blocks = [0x0123456789ABCDEFu64; LANES];
        let salts = [0u32; LANES];
        let out = des_encrypt_batch_64(&keys, &blocks, &salts, 1);
        assert!(out.iter().all(|&v| v == 0x85E813540F0AB405));
    }

    #[test]
    fn batch_matches_scalar_known_answers() {
        // The Phase 0/3 anchors, through the batch path. All 64
        // lanes must hold valid salt chars (the batch API computes
        // every lane), so the filler lanes repeat the istrip case.
        let mut keys = [*b"istrip\0\0"; LANES];
        let mut salts = [*b"st"; LANES];
        keys[0] = *b"istrip\0\0";
        salts[0] = *b"st";
        keys[1] = *b"password";
        salts[1] = crate::scheme_a_salt(b"password");
        keys[2] = *b"Wikipedi";
        salts[2] = crate::scheme_a_salt(b"Wikipedia");
        let out = crypt_batch_64(&keys, &salts);
        assert_eq!(&out[0][1..], b"/WG5qp963c".as_slice());
        assert_eq!(&out[1][1..], b"ozOtJW9BFA".as_slice());
        assert_eq!(&out[2][1..], b"Ig9vRBfuyA".as_slice());
        // And lane-for-lane against the scalar implementation.
        for l in 0..3 {
            let scalar = des_crypt::crypt(&keys[l], salts[l]);
            assert_eq!(&out[l][..], &scalar.as_bytes()[2..13]);
        }
    }

    /// >= 100,000 random key/salt cases, lane-by-lane vs scalar.
    #[test]
    fn batch_matches_scalar_random_102400() {
        let mut rng = Lcg(0x243F6A8885A308D3);
        let mut checked = 0usize;
        for _ in 0..1600 {
            let mut keys = [[0u8; 8]; LANES];
            let mut salts = [[0u8; 2]; LANES];
            for l in 0..LANES {
                for b in keys[l].iter_mut() {
                    *b = rng.next() as u8;
                }
                salts[l] = [
                    ALPHABET[(rng.next() % 64) as usize],
                    ALPHABET[(rng.next() % 64) as usize],
                ];
            }
            let out = crypt_batch_64(&keys, &salts);
            for l in 0..LANES {
                let scalar = des_crypt::crypt(&keys[l], salts[l]);
                assert_eq!(
                    &out[l][..],
                    &scalar.as_bytes()[2..13],
                    "lane {} key {:02x?} salt {:?}",
                    l,
                    keys[l],
                    salts[l]
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 102_400);
    }

    /// The full 65,536-pair salt sweep at key positions 1..2, same
    /// construction as the Phase 3 GPU sweep: fixed filler key with
    /// every (byte1, byte2) pair, salts derived by the real
    /// `scheme_a_salt` normalisation.
    #[test]
    fn batch_matches_scalar_salt_sweep_65536() {
        let mut checked = 0usize;
        for chunk in 0..1024u32 {
            let mut keys = [[0u8; 8]; LANES];
            let mut salts = [[0u8; 2]; LANES];
            for l in 0..LANES {
                let n = chunk * 64 + l as u32;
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
            let out = crypt_batch_64(&keys, &salts);
            for l in 0..LANES {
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
