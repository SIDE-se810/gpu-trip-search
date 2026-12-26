//! Counter -> key mapping, shared between the CPU reference and the
//! GPU kernels (spec §4.2).
//!
//! The charset order is fixed as `0-9`, then `A-Z`, then `a-z`
//! (62 symbols). The counter is treated as a base-62 number whose
//! LEAST significant digit is the LAST character of the key
//! (odometer style: counter + 1 changes the last character first).
//! The OpenCL kernel in `kernels/scheme_b.cl` implements exactly the
//! same rule; the Phase 2 cross-check compares the two over millions
//! of counters.

/// The default search charset, in counter-digit order (spec §4.2).
pub const CHARSET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// Map a counter to a key of `len` bytes using `charset` as the digit
/// alphabet. Counters that need more digits than `len` provides wrap
/// (their high digits are dropped); callers keep counters below
/// `charset.len()^len`.
pub fn counter_to_key(counter: u64, charset: &[u8], len: usize) -> Vec<u8> {
    let base = charset.len() as u64;
    let mut key = vec![0u8; len];
    let mut c = counter;
    for i in (0..len).rev() {
        key[i] = charset[(c % base) as usize];
        c /= base;
    }
    key
}

/// Incremental counter -> key iterator (Phase 6): the same
/// mapping as [`counter_to_key`], but stepping to the next counter
/// is an amortised O(1) odometer increment (the last digit changes
/// almost every step; a division-based recomputation happens only
/// in [`KeyOdometer::seek`], once per batch). The native CPU
/// engine walks whole counter ranges with this; the GPU kernels
/// keep their own in-kernel division, and the cross-checks in the
/// tests pin the two to the same mapping.
pub struct KeyOdometer<'a> {
    charset: &'a [u8],
    /// Current digit values as charset indices, most significant
    /// first (same order as the key bytes).
    digits: Vec<usize>,
    /// Materialised key bytes, kept in sync with `digits`.
    key: Vec<u8>,
    counter: u64,
}

impl<'a> KeyOdometer<'a> {
    /// An odometer of `len` digits over `charset`, positioned at
    /// counter 0.
    pub fn new(charset: &'a [u8], len: usize) -> Self {
        let mut odo = KeyOdometer {
            charset,
            digits: vec![0; len],
            key: vec![charset[0]; len],
            counter: 0,
        };
        odo.seek(0);
        odo
    }

    /// Reposition to `counter`, recomputing the digits with one
    /// division pass (the same arithmetic as [`counter_to_key`]).
    /// Counters that need more digits than the length provides
    /// wrap, exactly like [`counter_to_key`].
    pub fn seek(&mut self, counter: u64) {
        let base = self.charset.len() as u64;
        let mut c = counter;
        for i in (0..self.digits.len()).rev() {
            let d = (c % base) as usize;
            self.digits[i] = d;
            self.key[i] = self.charset[d];
            c /= base;
        }
        self.counter = counter;
    }

    /// The counter the odometer is currently positioned at.
    pub fn counter(&self) -> u64 {
        self.counter
    }

    /// The key bytes at the current counter.
    pub fn key(&self) -> &[u8] {
        &self.key
    }

    /// Advance by one counter (odometer step: the last digit
    /// increments; carries ripple left and update only the digit
    /// positions that change). Stepping past the largest
    /// representable counter wraps to zero, like
    /// [`counter_to_key`].
    pub fn increment(&mut self) {
        let base = self.charset.len();
        for i in (0..self.digits.len()).rev() {
            let d = self.digits[i] + 1;
            if d == base {
                self.digits[i] = 0;
                self.key[i] = self.charset[0];
            } else {
                self.digits[i] = d;
                self.key[i] = self.charset[d];
                break;
            }
        }
        self.counter = self.counter.wrapping_add(1);
    }
}

/// Inverse of [`counter_to_key`] for keys produced by it: the key
/// read as a base-`charset.len()` number with the LAST character as
/// the least significant digit. Returns `None` if a byte is not in
/// the charset. (Leading charset[0] characters contribute 0, which
/// is exactly how counter_to_key pads.)
pub fn key_to_counter(key: &[u8], charset: &[u8]) -> Option<u64> {
    let base = charset.len() as u64;
    let mut c: u64 = 0;
    for &b in key {
        let digit = charset.iter().position(|&x| x == b)? as u64;
        c = c.checked_mul(base)?.checked_add(digit)?;
    }
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key12(counter: u64) -> String {
        String::from_utf8(counter_to_key(counter, CHARSET, 12)).unwrap()
    }

    #[test]
    fn first_mappings_len12() {
        assert_eq!(key12(0), "000000000000");
        assert_eq!(key12(1), "000000000001");
        assert_eq!(key12(9), "000000000009");
        assert_eq!(key12(10), "00000000000A");
        assert_eq!(key12(35), "00000000000Z");
        assert_eq!(key12(36), "00000000000a");
        assert_eq!(key12(61), "00000000000z");
        assert_eq!(key12(62), "000000000010");
        assert_eq!(key12(63), "000000000011");
        assert_eq!(key12(62 * 62), "000000000100");
        assert_eq!(key12(62 * 62 * 62), "000000001000");
    }

    #[test]
    fn charset_order_is_spec_order() {
        assert_eq!(CHARSET.len(), 62);
        assert_eq!(CHARSET[0], b'0');
        assert_eq!(CHARSET[9], b'9');
        assert_eq!(CHARSET[10], b'A');
        assert_eq!(CHARSET[35], b'Z');
        assert_eq!(CHARSET[36], b'a');
        assert_eq!(CHARSET[61], b'z');
    }

    #[test]
    fn inverse_roundtrip() {
        for c in [0u64, 1, 61, 62, 3844, 7_166_759, 29_405_010, 62u64.pow(8) - 1] {
            let k = counter_to_key(c, CHARSET, 8);
            assert_eq!(key_to_counter(&k, CHARSET), Some(c));
        }
        assert_eq!(key_to_counter(b"00000001zNaM", CHARSET), Some(29_405_010));
        assert_eq!(key_to_counter(b"bad!key", CHARSET), None);
    }

    #[test]
    fn odometer_matches_counter_to_key() {
        // Deterministic PRNG for reproducible ranges.
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        for &len in &[8usize, 12] {
            let space = 62u64.pow(len as u32);
            // Randomised start points, including mid-space seeks
            // and the 62^k boundaries; walk 2,000 steps from each
            // and compare every key against the division mapping.
            let mut starts: Vec<u64> = (0..24).map(|_| next() % (space - 4096)).collect();
            for k in 1..len {
                let b = 62u64.pow(k as u32);
                starts.extend([b - 1, b, b + 1]);
            }
            starts.extend([0, space - 1]);
            let mut odo = KeyOdometer::new(CHARSET, len);
            for &start in &starts {
                odo.seek(start);
                assert_eq!(odo.counter(), start);
                for step in 0..2000u64 {
                    let want = counter_to_key(start + step, CHARSET, len);
                    assert_eq!(
                        odo.key(),
                        want.as_slice(),
                        "len {} counter {}",
                        len,
                        start + step
                    );
                    odo.increment();
                }
            }
            // Full sweep of the smallest interesting space (len 2,
            // all 3,844 counters) without seeking.
            if len == 8 {
                let mut odo2 = KeyOdometer::new(CHARSET, 2);
                for c in 0..62u64 * 62 {
                    assert_eq!(odo2.key(), counter_to_key(c, CHARSET, 2).as_slice());
                    odo2.increment();
                }
            }
        }
    }

    #[test]
    fn other_lengths() {
        assert_eq!(counter_to_key(0, CHARSET, 8), b"00000000".to_vec());
        assert_eq!(counter_to_key(62, CHARSET, 8), b"00000010".to_vec());
    }
}
