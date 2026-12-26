//! trip-core: CPU reference implementation of 5ch tripcode generation.
//!
//! This is the Phase 1 reference core for the GPU trip search tool.
//! The rules implemented here are exactly the ones confirmed in Phase 0
//! (`files/test-vectors.md`); that document, not any published board
//! code, is the authority (the Wikipedia listing's `tr///` is corrupted
//! by formatting and must not be copied literally).
//!
//! The API works on raw key bytes (`&[u8]`). The board feeds the
//! generator the key's Shift_JIS byte string; converting text to
//! Shift_JIS is the caller's job. The search charset is ASCII
//! alphanumeric (spec §4.2), so no encoding step belongs in this layer.

pub mod des_crypt;
pub mod des_bitslice;
pub mod des_bitslice_simd;
pub mod des_search;
pub mod des_search_sjis;
pub mod keymap;
pub mod keyspace;
pub mod pattern;
pub mod sjis_decode_table;
pub mod sjis_text;
pub mod sha1_simd;
#[path = "sha1.rs"]
pub mod trip_sha1;

/// The result of generating a trip for a key. The variants keep the
/// four classification outcomes distinct so later phases can log and
/// store them correctly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trip {
    /// Scheme A: 10-digit DES crypt trip.
    SchemeA(String),
    /// Scheme B: 12-digit SHA-1 trip.
    SchemeB(String),
    /// Special form: `#` + 16 hex digits (+ up to 2 salt chars), DES
    /// crypt over the hex-decoded binary. Out of search scope, but the
    /// classification is reproduced faithfully.
    Special(String),
    /// The `◆???` case: a >= 12-byte key starting with `#` that does
    /// not match the special form, or starting with `$`. Never falls
    /// through to SHA-1.
    Unknown,
}

/// Generate the trip for a raw key byte string, following the Phase 0
/// classification rules:
///
/// - byte length >= 12 and `#` + exactly 16 hex digits + 0..=2 salt
///   chars (and nothing else) -> Special
/// - byte length >= 12 and (other `#...` or `$...`) -> Unknown
/// - byte length >= 12 otherwise -> Scheme B
/// - byte length < 12 -> Scheme A (including `#`/`$`-prefixed keys)
pub fn generate(key: &[u8]) -> Trip {
    if key.len() >= 12 {
        match key[0] {
            b'#' => match parse_special_form(key) {
                Some((decoded, salt)) => {
                    let full = des_crypt::crypt(&decoded, salt);
                    Trip::Special(full[3..].to_string())
                }
                None => Trip::Unknown,
            },
            b'$' => Trip::Unknown,
            _ => Trip::SchemeB(trip_sha1::trip_sha1(key)),
        }
    } else {
        let salt = scheme_a_salt(key);
        let full = des_crypt::crypt(key, salt);
        Trip::SchemeA(full[3..].to_string())
    }
}

/// Parse the special form `#<16 hex digits><0..=2 salt chars>`.
/// Returns the 8 decoded bytes and the salt padded to 2 chars with `.`.
fn parse_special_form(key: &[u8]) -> Option<([u8; 8], [u8; 2])> {
    if !(17..=19).contains(&key.len()) {
        return None;
    }
    let hex_part = &key[1..17];
    if !hex_part.iter().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let salt_part = &key[17..];
    if !salt_part
        .iter()
        .all(|&c| matches!(c, b'.' | b'/' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'))
    {
        return None;
    }
    // Note: labelog has an extra quirk (truncating the decoded key at a
    // 0x80 byte) that no other source confirms; Phase 0 left it
    // unresolved and the special form is out of search scope, so it is
    // deliberately not reproduced here (test-vectors.md, note 4).
    let mut decoded = [0u8; 8];
    for i in 0..8 {
        let hi = (hex_part[2 * i] as char).to_digit(16)? as u8;
        let lo = (hex_part[2 * i + 1] as char).to_digit(16)? as u8;
        decoded[i] = (hi << 4) | lo;
    }
    let mut salt = [b'.', b'.'];
    salt[..salt_part.len()].copy_from_slice(salt_part);
    Some((decoded, salt))
}

/// Derive the scheme A salt from a key, exactly as confirmed in
/// Phase 0 (test-vectors.md, "方式A" step 2):
///
/// 1. Take bytes at index 1 and 2 of `key + "H."` (so a 1-byte key
///    yields salt `H.`, a 2-byte key yields `<byte2>H`).
/// 2. Replace any byte outside `.` (0x2E) ..= `z` (0x7A) with `.`.
/// 3. Translate `:;<=>?@` -> `A-G` and `[\]^_\`` -> `a-f`.
pub fn scheme_a_salt(key: &[u8]) -> [u8; 2] {
    let mut padded = key.to_vec();
    padded.extend_from_slice(b"H.");
    let mut salt = [padded[1], padded[2]];
    for b in salt.iter_mut() {
        if !(0x2E..=0x7A).contains(b) {
            *b = b'.';
        }
        *b = match *b {
            b':'..=b'@' => b'A' + (*b - b':'),
            b'['..=b'`' => b'a' + (*b - b'['),
            c => c,
        };
    }
    salt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn salt_derivation_examples() {
        assert_eq!(scheme_a_salt(b"istrip"), *b"st");
        assert_eq!(scheme_a_salt(b"a"), *b"H.");
        assert_eq!(scheme_a_salt(b"ab"), *b"bH");
        assert_eq!(scheme_a_salt(b"p:ssword"), *b"As");
        assert_eq!(scheme_a_salt(b"p@ssword"), *b"Gs");
        assert_eq!(scheme_a_salt(b"p[word12"), *b"aw");
        assert_eq!(scheme_a_salt(b"a;>bcdef"), *b"BE");
        assert_eq!(scheme_a_salt(b"p ssword"), *b".s");
        assert_eq!(scheme_a_salt(b"p{ssword"), *b".s");
        assert_eq!(scheme_a_salt(b"ab#cdefg"), *b"b.");
    }

    #[test]
    fn classification_of_unknowns() {
        assert_eq!(generate(b"#0123456789abcdeg"), Trip::Unknown);
        assert_eq!(generate(b"$abcdefghijkl"), Trip::Unknown);
        // Short '#'/'$' keys still go through scheme A.
        assert!(matches!(generate(b"#abc"), Trip::SchemeA(_)));
        assert!(matches!(generate(b"$abc"), Trip::SchemeA(_)));
    }
}
