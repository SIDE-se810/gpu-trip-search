//! Scheme B trip generation (test-vectors.md, "方式B（12桁）— 確定アルゴリズム").
//!
//! SHA-1 over the full key bytes (no truncation), Base64 of the raw
//! 20-byte digest, first 12 characters, `+` replaced by `.`, `/` kept.
//!
//! The digest and Base64 steps use the well-known `sha1` / `base64`
//! crates (crates.io reachability on ykdesk verified 2026-12-25). For
//! the Phase 2 OpenCL port, SHA-1 will be implemented directly from
//! FIPS 180-1 in the kernel; this module pins the exact I/O contract
//! (full key in, 12 chars out, `+`→`.` only) that the kernel must match.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use sha1::{Digest, Sha1};

/// Generate the 12-character scheme B trip for `key` (raw bytes).
pub fn trip_sha1(key: &[u8]) -> String {
    let digest = Sha1::digest(key);
    let encoded = STANDARD.encode(digest);
    // The first 12 chars never reach the Base64 padding, so slicing is safe.
    encoded[..12].replace('+', ".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plus_becomes_dot() {
        // Raw Base64 of this key's digest starts "+eLGYJFak6fH".
        assert_eq!(trip_sha1(b"plussearch0000"), ".eLGYJFak6fH");
    }

    #[test]
    fn slash_is_kept() {
        assert_eq!(trip_sha1(b"passwordaaaa"), "IIoop1/UI1vn");
    }
}
