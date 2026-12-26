//! Display-only decoding of SJIS key bytes to UTF-8 text
//! (Phase 13). Used to render hit keys in the GUI; NEVER used
//! for enumeration or trip generation (those work on raw bytes
//! via [`crate::keyspace`]).
//!
//! The 2-byte mapping is CP932 (Microsoft's Shift_JIS superset,
//! what the board's software uses), generated from CPython's
//! cp932 codec into `sjis_decode_table.rs`. Bytes that do not
//! decode map to U+FFFD, one per byte, so a lossy display string
//! is always produced.

use crate::sjis_decode_table::SJIS_DECODE_PAIRS;

/// Decode one 2-byte SJIS sequence, if it has a CP932 mapping.
fn decode_pair(lead: u8, trail: u8) -> Option<char> {
    let code = ((lead as u16) << 8) | trail as u16;
    SJIS_DECODE_PAIRS
        .binary_search_by_key(&code, |&(c, _)| c)
        .ok()
        .and_then(|i| char::from_u32(SJIS_DECODE_PAIRS[i].1))
}

fn is_lead_byte(b: u8) -> bool {
    (0x81..=0x9F).contains(&b) || (0xE0..=0xFC).contains(&b)
}

/// Lossy SJIS -> String conversion for display.
///
/// - ASCII bytes (0x00–0x7F) pass through as-is.
/// - Halfwidth katakana (0xA1–0xDF) map to U+FF61–U+FF9F.
/// - Valid 2-byte sequences map via the CP932 table.
/// - Anything else becomes U+FFFD (one per byte).
pub fn sjis_to_string_lossy(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            0x00..=0x7F => {
                out.push(b as char);
                i += 1;
            }
            0xA1..=0xDF => {
                // Halfwidth katakana block maps linearly onto
                // U+FF61..=U+FF9F.
                out.push(char::from_u32(0xFF61 + (b as u32 - 0xA1)).unwrap());
                i += 1;
            }
            _ if is_lead_byte(b) && i + 1 < bytes.len() => {
                match decode_pair(b, bytes[i + 1]) {
                    Some(c) => {
                        out.push(c);
                        i += 2;
                    }
                    None => {
                        out.push('\u{FFFD}');
                        i += 1;
                    }
                }
            }
            _ => {
                out.push('\u{FFFD}');
                i += 1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_known_strings() {
        // あ = 82 A0, い = 82 A2
        assert_eq!(sjis_to_string_lossy(&[0x82, 0xA0, 0x82, 0xA2]), "あい");
        // 、 = 81 41
        assert_eq!(sjis_to_string_lossy(&[0x81, 0x41]), "、");
        // ASCII passes through, including the key symbols.
        assert_eq!(sjis_to_string_lossy(b"a%+!"), "a%+!");
        // Halfwidth katakana ｱ = B1 -> U+FF71.
        assert_eq!(sjis_to_string_lossy(&[0xB1]), "ｱ");
        // Lone lead byte and undefined pair are lossy.
        assert_eq!(sjis_to_string_lossy(&[0x82]), "\u{FFFD}");
        assert_eq!(sjis_to_string_lossy(&[0x80]), "\u{FFFD}");
    }
}
