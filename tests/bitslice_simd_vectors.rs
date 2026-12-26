//! Phase 7 gate: the scheme A rows of `tests/test-vectors.csv`
//! (the Phase 0 vectors) must be reproduced by the SIMD bitslice
//! DES (`trip_core::des_bitslice_simd`) through both public batch
//! widths — 128 (NEON path) and, where AVX2 is available, 256 —
//! as well as by the scalar reference. The CSV parsing and
//! Shift_JIS key conversion mirror `tests/bitslice_vectors.rs`.

use trip_core::des_bitslice_simd::{crypt_batch_128, LANES128};
use trip_core::{des_crypt, scheme_a_salt};

#[cfg(target_arch = "x86_64")]
use trip_core::des_bitslice_simd::{avx2_available, crypt_batch_256, LANES256};

fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                row.push(std::mem::take(&mut field));
            }
            '\n' if !in_quotes => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            '\r' if !in_quotes => {}
            _ => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn key_bytes(key: &str) -> Vec<u8> {
    match key {
        "テスト" => vec![0x83, 0x65, 0x83, 0x58, 0x83, 0x67],
        "ニコニコ" => vec![0x83, 0x6A, 0x83, 0x52, 0x83, 0x6A, 0x83, 0x52],
        "あいうえおか" => vec![
            0x82, 0xA0, 0x82, 0xA2, 0x82, 0xA4, 0x82, 0xA6, 0x82, 0xA8, 0x82, 0xA9,
        ],
        _ => key.as_bytes().to_vec(),
    }
}

fn load_cases() -> Vec<(Vec<u8>, String)> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/test-vectors.csv"
    ))
    .expect("test-vectors.csv");
    let rows = parse_csv(&text);
    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    for row in rows.iter().skip(1) {
        if row.len() < 3 || row[0] != "A" {
            continue;
        }
        cases.push((key_bytes(&row[1]), row[2].clone()));
    }
    assert_eq!(cases.len(), 19, "expected the 19 scheme A rows");
    cases
}

fn check_batch(
    cases: &[(Vec<u8>, String)],
    out: &[[u8; 11]],
    salts: &[[u8; 2]],
    path: &str,
) {
    for (l, (key, trip)) in cases.iter().enumerate() {
        let got = String::from_utf8_lossy(&out[l][1..]).into_owned();
        assert_eq!(&got, trip, "{} trip for key {:?}", path, key);
        let scalar = des_crypt::crypt(key, salts[l]);
        assert_eq!(
            &out[l][..],
            &scalar.as_bytes()[2..13],
            "{} full form for key {:?}",
            path,
            key
        );
    }
}

#[test]
fn scheme_a_csv_rows_via_bitslice_simd() {
    let cases = load_cases();

    // 128-wide path (NEON batch width; runs on every arch).
    let mut keys = [[0u8; 8]; LANES128];
    let mut salts = [*b".."; LANES128];
    for (l, (key, _)) in cases.iter().enumerate() {
        let mut k = [0u8; 8];
        let n = key.len().min(8);
        k[..n].copy_from_slice(&key[..n]);
        keys[l] = k;
        salts[l] = scheme_a_salt(key);
    }
    let out = crypt_batch_128(&keys, &salts);
    check_batch(&cases, &out, &salts, "simd128");

    // 256-wide AVX2 path, where the CPU offers it.
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        let mut keys = [[0u8; 8]; LANES256];
        let mut salts = [*b".."; LANES256];
        for (l, (key, _)) in cases.iter().enumerate() {
            let mut k = [0u8; 8];
            let n = key.len().min(8);
            k[..n].copy_from_slice(&key[..n]);
            keys[l] = k;
            salts[l] = scheme_a_salt(key);
        }
        // SAFETY: AVX2 checked immediately above.
        let out = unsafe { crypt_batch_256(&keys, &salts) };
        check_batch(&cases, &out, &salts, "simd256");
    }
}
