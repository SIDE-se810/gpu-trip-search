//! Phase 6 gate: the scheme A rows of `tests/test-vectors.csv`
//! (the Phase 0 vectors) must be reproduced by the bitslice DES
//! (`trip_core::des_bitslice`) as well as by the scalar reference.
//! The CSV parsing and Shift_JIS key conversion mirror
//! `tests/vectors.rs`.

use trip_core::des_bitslice::crypt_batch_64;
use trip_core::{des_crypt, scheme_a_salt};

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

#[test]
fn scheme_a_csv_rows_via_bitslice() {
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

    // Pack the cases into one batch of 64 lanes and run the
    // bitslice path once. Unused lanes get a valid filler salt
    // (the batch API computes every lane, and salt chars must be
    // in the crypt alphabet).
    let mut keys = [[0u8; 8]; 64];
    let mut salts = [*b".."; 64];
    for (l, (key, _)) in cases.iter().enumerate() {
        let mut k = [0u8; 8];
        let n = key.len().min(8);
        k[..n].copy_from_slice(&key[..n]);
        keys[l] = k;
        salts[l] = scheme_a_salt(key);
    }
    let out = crypt_batch_64(&keys, &salts);
    for (l, (key, trip)) in cases.iter().enumerate() {
        // Trip = chars [1..11] of the 11-char encoded form.
        let got = String::from_utf8_lossy(&out[l][1..]).into_owned();
        assert_eq!(&got, trip, "bitslice trip for key {:?}", key);
        // And the full encoded form must equal the scalar crypt's.
        let scalar = des_crypt::crypt(key, salts[l]);
        assert_eq!(&out[l][..], &scalar.as_bytes()[2..13]);
    }
}
