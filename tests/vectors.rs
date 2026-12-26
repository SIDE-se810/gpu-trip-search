//! Phase 0 test-vector suite: loads `tests/test-vectors.csv`
//! (byte-identical copy of `files/test-vectors.csv`) and asserts every
//! row against the reference implementation.
//!
//! The CSV stores keys as UTF-8 text, but the board generator consumes
//! Shift_JIS bytes. The library API takes raw bytes on purpose, so the
//! conversion lives here in the harness: ASCII keys pass through as-is
//! and the Japanese keys are converted with the byte sequences below
//! (Phase 0 rows verified against Python's `shift_jis` codec in
//! Phase 1; Phase 13 rows against the `cp932` codec).

use trip_core::{generate, Trip};

/// Minimal CSV parser: handles quoted fields, embedded commas and
/// doubled quotes. Enough for the Phase 0 file format.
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

/// Convert a CSV key (UTF-8 text) to the raw bytes the board would
/// feed the generator: Shift_JIS bytes.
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

#[test]
fn all_phase0_vectors() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test-vectors.csv");
    let text = std::fs::read_to_string(path).expect("read test-vectors.csv");
    let rows = parse_csv(&text);
    assert_eq!(rows[0], vec!["scheme", "key", "trip", "source", "verified"]);

    let mut checked = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for row in &rows[1..] {
        assert_eq!(row.len(), 5, "malformed CSV row: {row:?}");
        let (scheme, key, trip) = (&row[0], &row[1], &row[2]);
        let got = generate(&key_bytes(key));
        let ok = match scheme.as_str() {
            "A" => got == Trip::SchemeA(trip.clone()),
            "B" => got == Trip::SchemeB(trip.clone()),
            "special" => got == Trip::Special(trip.clone()),
            // The `???` rows have no computed value by design; they
            // must classify as Unknown and never reach SHA-1.
            "rejected" => got == Trip::Unknown && trip == "???",
            other => panic!("unknown scheme in CSV: {other}"),
        };
        checked += 1;
        if !ok {
            failures.push(format!("scheme={scheme} key={key:?} want {trip} got {got:?}"));
        }
    }
    assert_eq!(checked, 64, "expected 33 Phase 0 rows + 18 Phase 13 SJIS rows + 13 Phase 16 symbol rows");
    assert!(
        failures.is_empty(),
        "{} vector(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn eight_byte_truncation_equivalence() {
    // Scheme A only uses the first 8 key bytes: 9- and 11-byte keys
    // give the same trip as their 8-byte prefix.
    let base = generate(b"12345678");
    assert_eq!(base, Trip::SchemeA("WBRXcNtpf.".to_string()));
    assert_eq!(generate(b"123456789"), base);
    assert_eq!(generate(b"12345678901"), base);
}

#[test]
fn twelve_byte_boundary() {
    // 11 bytes -> scheme A; exactly 12 bytes -> scheme B.
    assert!(matches!(generate(b"12345678901"), Trip::SchemeA(_)));
    assert_eq!(
        generate(b"123456789012"),
        Trip::SchemeB("jZk8zfYo4m4X".to_string())
    );
}

#[test]
fn plus_replacement_vector() {
    // The raw Base64 starts with '+', which must become '.'.
    assert_eq!(
        generate(b"plussearch0000"),
        Trip::SchemeB(".eLGYJFak6fH".to_string())
    );
}
