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
        // テスト (Phase 0 anchor, labelog / monooki)
        "テスト" => vec![0x83, 0x65, 0x83, 0x58, 0x83, 0x67],
        // ニコニコ (Phase 0 anchor, gist doctest)
        "ニコニコ" => vec![0x83, 0x6A, 0x83, 0x52, 0x83, 0x6A, 0x83, 0x52],
        // あいうえおか (6 chars, 12 bytes in Shift_JIS -> scheme B)
        "あいうえおか" => vec![
            0x82, 0xA0, 0x82, 0xA2, 0x82, 0xA4, 0x82, 0xA6, 0x82, 0xA8, 0x82, 0xA9,
        ],
        // Phase 13 SJIS vectors (byte sequences from Python's
        // cp932 codec; see files/test-vectors.md Phase 13 section).
        "あ" => vec![0x82, 0xa0],
        "あい" => vec![0x82, 0xa0, 0x82, 0xa2],
        "aあ" => vec![0x61, 0x82, 0xa0],
        "あa" => vec![0x82, 0xa0, 0x61],
        "パスワー" => vec![0x83, 0x70, 0x83, 0x58, 0x83, 0x8f, 0x81, 0x5b],
        "日本語ab" => vec![0x93, 0xfa, 0x96, 0x7b, 0x8c, 0xea, 0x61, 0x62],
        "あいうえお" => vec![0x82, 0xa0, 0x82, 0xa2, 0x82, 0xa4, 0x82, 0xa6, 0x82, 0xa8],
        "abあい" => vec![0x61, 0x62, 0x82, 0xa0, 0x82, 0xa2],
        "あいうえおa" => vec![0x82, 0xa0, 0x82, 0xa2, 0x82, 0xa4, 0x82, 0xa6, 0x82, 0xa8, 0x61],
        "ｱｲｳ" => vec![0xb1, 0xb2, 0xb3],
        "ああああ" => vec![0x82, 0xa0, 0x82, 0xa0, 0x82, 0xa0, 0x82, 0xa0],
        "あいうえおab" => vec![0x82, 0xa0, 0x82, 0xa2, 0x82, 0xa4, 0x82, 0xa6, 0x82, 0xa8, 0x61, 0x62],
        "日本語テストです" => vec![0x93, 0xfa, 0x96, 0x7b, 0x8c, 0xea, 0x83, 0x65, 0x83, 0x58, 0x83, 0x67, 0x82, 0xc5, 0x82, 0xb7],
        "abcあいうえお" => vec![0x61, 0x62, 0x63, 0x82, 0xa0, 0x82, 0xa2, 0x82, 0xa4, 0x82, 0xa6, 0x82, 0xa8],
        "パスワード1234" => vec![0x83, 0x70, 0x83, 0x58, 0x83, 0x8f, 0x81, 0x5b, 0x83, 0x68, 0x31, 0x32, 0x33, 0x34],
        "ｱｲｳｴｵｶｷｸｹｺｻｼ" => vec![0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xbb, 0xbc],
        "あいうえおかきくけこさしすせそ" => vec![0x82, 0xa0, 0x82, 0xa2, 0x82, 0xa4, 0x82, 0xa6, 0x82, 0xa8, 0x82, 0xa9, 0x82, 0xab, 0x82, 0xad, 0x82, 0xaf, 0x82, 0xb1, 0x82, 0xb3, 0x82, 0xb5, 0x82, 0xb7, 0x82, 0xb9, 0x82, 0xbb],
        "、、、、、、" => vec![0x81, 0x41, 0x81, 0x41, 0x81, 0x41, 0x81, 0x41, 0x81, 0x41, 0x81, 0x41],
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
    assert_eq!(cases.len(), 36, "expected the 19 Phase 0 + 11 Phase 13 + 6 Phase 16 scheme A rows");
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
