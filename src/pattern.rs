//! Search patterns: the 「まあ、待て屋。」 `target.txt` syntax
//! (spec §5), parsed, validated, and compiled to the mask form the
//! GPU kernels consume.
//!
//! Syntax (one pattern):
//!
//! - `ABC`        substring match (the trip contains `ABC` anywhere)
//! - `^ABC`       prefix anchor
//! - `ABC$`       suffix anchor
//! - `^ABC$`      both anchors: the pattern must cover the whole
//!                trip, so its length must equal the trip length
//! - `[Aa]`       character class: ONE trip position that may be any
//!                of the listed characters. A class is a plain set
//!                enumeration — ranges (`[a-z]`) are NOT part of the
//!                mty syntax and are rejected (`-` is not in the trip
//!                alphabet). POSIX classes (`[:alpha:]`) likewise.
//!
//! Every literal character must belong to the trip alphabet
//! (`./0-9A-Za-z`, 64 chars). Matching is case-sensitive.
//!
//! Multiple patterns in a file are separated by newlines or
//! half-width spaces (spec §5); [`parse_target_text`] splits on any
//! whitespace, which covers both (plus tabs / CR as a superset).
//!
//! Compiled form (shared by the CPU matcher and both OpenCL
//! kernels): per pattern, an anchor kind plus one `u64` mask per
//! pattern position. Bit `i` of a mask corresponds to
//! `TRIP_ALPHABET[i]` — the crypt(3) alphabet order
//! `.` `/` `0-9` `A-Z` `a-z` — which is the single definition used
//! by `kernels/scheme_b.cl`, `kernels/scheme_a.cl`, and this module.

use sha2::{Digest, Sha256};
use std::fmt;

/// The 64-character trip alphabet, in mask-bit order. Bit 0 = `.`,
/// bit 1 = `/`, bits 2..=11 = `0-9`, bits 12..=37 = `A-Z`,
/// bits 38..=63 = `a-z`.
pub const TRIP_ALPHABET: &[u8; 64] =
    b"./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The 16 characters that can appear in position 10 (the last
/// character) of a scheme A trip (spec §4).
pub const SCHEME_A_LAST_ALPHABET: &[u8; 16] = b".26AEIMQUYcgkosw";

/// Maximum number of patterns in one search session. The kernels
/// take the pattern list as flat buffers sized by this bound.
pub const MAX_PATTERNS: usize = 16;

/// Which generation scheme a pattern is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemeKind {
    /// 10-digit DES crypt trip.
    A,
    /// 12-digit SHA-1 trip.
    B,
}

impl SchemeKind {
    pub fn trip_len(self) -> usize {
        match self {
            SchemeKind::A => 10,
            SchemeKind::B => 12,
        }
    }
    /// The `scheme` value written to session.csv / hits.csv.
    pub fn csv_name(self) -> &'static str {
        match self {
            SchemeKind::A => "A",
            SchemeKind::B => "B",
        }
    }
}

/// Index of `c` in [`TRIP_ALPHABET`], or `None` if `c` is not a trip
/// character.
pub fn alphabet_index(c: u8) -> Option<u32> {
    // Constant-time form of the linear scan over TRIP_ALPHABET
    // ("./0-9A-Za-z" in that order). This sits in the CPU
    // engines' per-candidate match loop; the scan cost up to
    // 64 comparisons per checked character. The ranges below
    // are exactly the table's runs — the pattern tests pin
    // them against the table.
    match c {
        b'.' => Some(0),
        b'/' => Some(1),
        b'0'..=b'9' => Some(2 + (c - b'0') as u32),
        b'A'..=b'Z' => Some(12 + (c - b'A') as u32),
        b'a'..=b'z' => Some(38 + (c - b'a') as u32),
        _ => None,
    }
}

fn char_bit(c: u8) -> Option<u64> {
    alphabet_index(c).map(|i| 1u64 << i)
}

fn mask_of(chars: &[u8]) -> u64 {
    let mut m = 0u64;
    for &c in chars {
        if let Some(b) = char_bit(c) {
            m |= b;
        }
    }
    m
}

/// Mask of the 16 characters allowed in scheme A's last position.
pub fn scheme_a_last_mask() -> u64 {
    mask_of(SCHEME_A_LAST_ALPHABET)
}

/// How a pattern is anchored against the trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// May occur at any offset.
    Substring,
    /// Must start at offset 0.
    Prefix,
    /// Must end at the last trip position.
    Suffix,
    /// Anchored at both ends: length must equal the trip length.
    Both,
}

impl Anchor {
    /// Kernel encoding (shared with the .cl files):
    /// 0 = substring, 1 = prefix, 2 = suffix, 3 = both.
    pub fn kernel_code(self) -> u32 {
        match self {
            Anchor::Substring => 0,
            Anchor::Prefix => 1,
            Anchor::Suffix => 2,
            Anchor::Both => 3,
        }
    }
}

/// One position of a parsed pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Element {
    /// A single literal character.
    Single(u8),
    /// A character class: any of these characters (sorted, deduped).
    Class(Vec<u8>),
}

impl Element {
    /// The allowed-set mask over [`TRIP_ALPHABET`] bits.
    pub fn mask(&self) -> u64 {
        match self {
            Element::Single(c) => char_bit(*c).unwrap_or(0),
            Element::Class(chars) => mask_of(chars),
        }
    }
    /// Number of characters this element allows.
    pub fn set_size(&self) -> u32 {
        self.mask().count_ones()
    }
    /// Display form used by the interpretation preview: the literal
    /// character for a single (or single-member class), else `?`.
    fn preview_char(&self) -> u8 {
        match self {
            Element::Single(c) => *c,
            Element::Class(chars) if chars.len() == 1 => chars[0],
            Element::Class(_) => b'?',
        }
    }
}

/// A parsed pattern, not yet bound to a trip length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    /// The pattern text as given (trimmed).
    pub source: String,
    pub anchor: Anchor,
    pub elements: Vec<Element>,
}

/// Precise pattern errors (spec §5.1: syntax errors must be shown
/// inline and block the search start).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternError {
    EmptyPattern,
    UnclosedClass { pos: usize },
    EmptyClass { pos: usize },
    InvalidChar { ch: char, pos: usize },
    MisplacedAnchor { ch: char, pos: usize },
    TooLong { len: usize, trip_len: usize },
    BothAnchorsLengthMismatch { len: usize, trip_len: usize },
    UnreachableLastPosition { detail: String },
}

impl fmt::Display for PatternError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PatternError::EmptyPattern => write!(f, "pattern is empty"),
            PatternError::UnclosedClass { pos } => {
                write!(f, "character class opened at byte {} is never closed", pos)
            }
            PatternError::EmptyClass { pos } => {
                write!(f, "character class at byte {} is empty", pos)
            }
            PatternError::InvalidChar { ch, pos } => write!(
                f,
                "character '{}' at byte {} is not in the trip alphabet (./0-9A-Za-z)",
                ch, pos
            ),
            PatternError::MisplacedAnchor { ch, pos } => write!(
                f,
                "anchor '{}' at byte {} is only allowed at the {} of a pattern",
                ch,
                pos,
                if *ch == '^' { "start" } else { "end" }
            ),
            PatternError::TooLong { len, trip_len } => write!(
                f,
                "pattern length {} exceeds trip length {}",
                len, trip_len
            ),
            PatternError::BothAnchorsLengthMismatch { len, trip_len } => write!(
                f,
                "pattern anchored at both ends (^...$) has length {} but the trip length is {}",
                len, trip_len
            ),
            PatternError::UnreachableLastPosition { detail } => {
                write!(f, "pattern can never match: {}", detail)
            }
        }
    }
}

impl std::error::Error for PatternError {}

impl Pattern {
    /// Parse one pattern (no surrounding whitespace) in the mty
    /// syntax. See the module docs for the grammar.
    pub fn parse(source: &str) -> Result<Pattern, PatternError> {
        let src = source.trim();
        if src.is_empty() {
            return Err(PatternError::EmptyPattern);
        }
        let bytes = src.as_bytes();
        let mut start = 0usize;
        let mut end = bytes.len();
        let mut prefix = false;
        let mut suffix = false;
        if bytes[0] == b'^' {
            prefix = true;
            start = 1;
        }
        if end > start && bytes[end - 1] == b'$' {
            suffix = true;
            end -= 1;
        }
        if start >= end {
            return Err(PatternError::EmptyPattern);
        }
        let mut elements = Vec::new();
        let mut i = start;
        while i < end {
            let b = bytes[i];
            match b {
                b'^' | b'$' => {
                    return Err(PatternError::MisplacedAnchor {
                        ch: b as char,
                        pos: i,
                    })
                }
                b'[' => {
                    let class_start = i;
                    i += 1;
                    let mut chars: Vec<u8> = Vec::new();
                    let mut closed = false;
                    while i < end {
                        let cb = bytes[i];
                        if cb == b']' {
                            closed = true;
                            i += 1;
                            break;
                        }
                        if char_bit(cb).is_none() {
                            return Err(PatternError::InvalidChar {
                                ch: cb as char,
                                pos: i,
                            });
                        }
                        chars.push(cb);
                        i += 1;
                    }
                    if !closed {
                        return Err(PatternError::UnclosedClass { pos: class_start });
                    }
                    if chars.is_empty() {
                        return Err(PatternError::EmptyClass { pos: class_start });
                    }
                    chars.sort_unstable();
                    chars.dedup();
                    elements.push(Element::Class(chars));
                }
                _ => {
                    if char_bit(b).is_none() {
                        return Err(PatternError::InvalidChar {
                            ch: b as char,
                            pos: i,
                        });
                    }
                    elements.push(Element::Single(b));
                    i += 1;
                }
            }
        }
        if elements.is_empty() {
            return Err(PatternError::EmptyPattern);
        }
        let anchor = match (prefix, suffix) {
            (true, true) => Anchor::Both,
            (true, false) => Anchor::Prefix,
            (false, true) => Anchor::Suffix,
            (false, false) => Anchor::Substring,
        };
        Ok(Pattern {
            source: src.to_string(),
            anchor,
            elements,
        })
    }

    /// Compile this pattern for `scheme`, validating length and
    /// scheme A reachability.
    pub fn compile(&self, scheme: SchemeKind) -> Result<CompiledPattern, PatternError> {
        let trip_len = scheme.trip_len();
        let len = self.elements.len();
        if len > trip_len {
            return Err(PatternError::TooLong { len, trip_len });
        }
        if self.anchor == Anchor::Both && len != trip_len {
            return Err(PatternError::BothAnchorsLengthMismatch { len, trip_len });
        }
        let masks: Vec<u64> = self.elements.iter().map(|e| e.mask()).collect();
        let compiled = CompiledPattern {
            source: self.source.clone(),
            anchor: self.anchor,
            masks,
            trip_len,
            scheme,
            warnings: Vec::new(),
        };
        let mut warnings = Vec::new();
        if scheme == SchemeKind::A {
            compiled.check_scheme_a_reachability(&mut warnings)?;
        }
        Ok(CompiledPattern { warnings, ..compiled })
    }
}

/// A pattern compiled against a concrete trip length: per-position
/// allowed-set masks plus anchor semantics. This is the exact form
/// handed to the kernels and used by the CPU matcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPattern {
    pub source: String,
    pub anchor: Anchor,
    /// One mask per pattern position, bits over [`TRIP_ALPHABET`].
    pub masks: Vec<u64>,
    pub trip_len: usize,
    pub scheme: SchemeKind,
    /// Non-fatal reachability warnings (spec §5.1).
    pub warnings: Vec<String>,
}

impl CompiledPattern {
    pub fn len(&self) -> usize {
        self.masks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.masks.is_empty()
    }

    /// All offsets at which this pattern may start within a trip of
    /// length `trip_len` (which must equal the compiled trip length).
    pub fn offsets(&self, trip_len: usize) -> Vec<usize> {
        let len = self.len();
        if len > trip_len {
            return Vec::new();
        }
        match self.anchor {
            Anchor::Prefix | Anchor::Both => vec![0],
            Anchor::Suffix => vec![trip_len - len],
            Anchor::Substring => (0..=(trip_len - len)).collect(),
        }
    }

    fn matches_at(&self, trip: &[u8], offset: usize) -> bool {
        self.masks.iter().enumerate().all(|(j, &m)| {
            let idx = alphabet_index(trip[offset + j]);
            matches!(idx, Some(i) if (m >> i) & 1 == 1)
        })
    }

    /// CPU matcher using the compiled form (verification + tests).
    pub fn matches(&self, trip: &[u8]) -> bool {
        if trip.len() != self.trip_len {
            return false;
        }
        // Allocation-free offset walk (this is the CPU engines'
        // per-candidate hot loop; `offsets()` builds a Vec, and
        // a heap allocation per candidate per pattern measurably
        // capped the scheme B engine — Phase 14). The cases
        // mirror `offsets()` exactly.
        let len = self.len();
        if len > self.trip_len {
            return false;
        }
        match self.anchor {
            Anchor::Prefix | Anchor::Both => self.matches_at(trip, 0),
            Anchor::Suffix => self.matches_at(trip, self.trip_len - len),
            Anchor::Substring => (0..=(self.trip_len - len)).any(|off| self.matches_at(trip, off)),
        }
    }

    /// Scheme A reachability of the last trip position (index 9).
    /// An offset is viable if the element landing on position 9 (if
    /// any) shares at least one character with the 16-char last
    /// alphabet. No viable offset at all is an error; a partial
    /// overlap is a warning (spec §5.1).
    fn check_scheme_a_reachability(
        &self,
        warnings: &mut Vec<String>,
    ) -> Result<(), PatternError> {
        let last = self.trip_len - 1; // 9 for scheme A
        let last_mask = scheme_a_last_mask();
        let offsets = self.offsets(self.trip_len);
        let mut viable = 0usize;
        let mut partial = false;
        for &off in &offsets {
            if off <= last && last < off + self.len() {
                let m = self.masks[last - off];
                let inter = m & last_mask;
                if inter == 0 {
                    // This placement can never match.
                    continue;
                }
                if inter != m {
                    partial = true;
                }
            }
            viable += 1;
        }
        if viable == 0 {
            return Err(PatternError::UnreachableLastPosition {
                detail: format!(
                    "every placement puts a character outside the 16 possible \
                     last-position characters (.26AEIMQUYcgkosw) at position 10"
                ),
            });
        }
        if partial {
            warnings.push(
                "position 10 of a 10-digit trip is limited to .26AEIMQUYcgkosw; \
                 part of this pattern's last-position set can never occur there"
                    .to_string(),
            );
        }
        if viable < offsets.len() {
            warnings.push(format!(
                "only {} of {} placements of this pattern can match a 10-digit trip \
                 (the rest violate the position-10 character limit)",
                viable,
                offsets.len()
            ));
        }
        Ok(())
    }

    /// Expected number of trials to the first hit, as an `f64`.
    ///
    /// Anchored patterns: the product over the pattern's positions of
    /// (alphabet size at that trip position / allowed-set size),
    /// where the alphabet size is 64 everywhere except scheme A's
    /// last position (16).
    ///
    /// Substring patterns: computed from the per-offset hit
    /// probabilities, summed over all legal offsets
    /// (expected ≈ 1 / Σ_offsets Π_j |set_j| / alpha(offset+j)).
    /// This treats the offsets as independent, which ignores
    /// overlap correlations between placements of the same pattern —
    /// a documented approximation, good to a few percent for the
    /// short patterns this tool targets.
    pub fn expected_trials(&self) -> f64 {
        // Phase 13: the engine walks every key space with a u64
        // counter, so at most 2^64 candidates are ever reachable
        // (the SJIS spaces hold ~2^70 / ~2^91 keys; 62^12 ~ 2^71).
        // A pattern whose raw expectation exceeds 2^64 is
        // therefore *effectively* unreachable inside the
        // enumerable space; cap the estimate at 2^64 so the GUI
        // reachability warning reflects the real space instead of
        // the raw pattern probability.
        self.expected_trials_raw().min(1.8446744073709552e19)
    }

    fn expected_trials_raw(&self) -> f64 {
        let alpha = |pos: usize| -> f64 {
            if self.scheme == SchemeKind::A && pos == self.trip_len - 1 {
                16.0
            } else {
                64.0
            }
        };
        match self.anchor {
            Anchor::Prefix | Anchor::Suffix | Anchor::Both => {
                let base = match self.anchor {
                    Anchor::Prefix | Anchor::Both => 0,
                    _ => self.trip_len - self.len(),
                };
                self.masks
                    .iter()
                    .enumerate()
                    .map(|(j, &m)| alpha(base + j) / (m.count_ones() as f64))
                    .product()
            }
            Anchor::Substring => {
                let mut prob = 0.0f64;
                for off in self.offsets(self.trip_len) {
                    let p: f64 = self
                        .masks
                        .iter()
                        .enumerate()
                        .map(|(j, &m)| (m.count_ones() as f64) / alpha(off + j))
                        .product();
                    prob += p;
                }
                if prob > 0.0 {
                    1.0 / prob
                } else {
                    f64::INFINITY
                }
            }
        }
    }

    /// Interpretation preview (spec §5.1): the pattern drawn over a
    /// trip-shaped template, `◆` first, `?` for unconstrained
    /// positions and for multi-character classes. Anchored patterns
    /// are drawn at their anchor; substring patterns are drawn
    /// centred (display convention only — the pattern may actually
    /// occur at any legal offset).
    pub fn preview(&self) -> String {
        let mut body = vec![b'?'; self.trip_len];
        let rendered: Vec<u8> = self
            .masks
            .iter()
            .map(|&m| preview_char_of_mask(m))
            .collect();
        let start = match self.anchor {
            Anchor::Prefix | Anchor::Both => 0,
            Anchor::Suffix => self.trip_len - self.len(),
            Anchor::Substring => (self.trip_len - self.len()) / 2,
        };
        body[start..start + self.len()].copy_from_slice(&rendered);
        format!("◆{}", String::from_utf8_lossy(&body))
    }
}

fn preview_char_of_mask(mask: u64) -> u8 {
    if mask.count_ones() == 1 {
        let idx = mask.trailing_zeros() as usize;
        TRIP_ALPHABET[idx]
    } else {
        b'?'
    }
}

/// Parse the contents of a `target.txt`-style text into individual
/// pattern strings (spec §5: separated by newlines or half-width
/// spaces; any whitespace is accepted).
pub fn parse_target_text(text: &str) -> Vec<String> {
    text.split_whitespace().map(|s| s.to_string()).collect()
}

/// Parse and compile a whole pattern list for `scheme`.
pub fn compile_all(
    sources: &[String],
    scheme: SchemeKind,
) -> Result<Vec<CompiledPattern>, PatternError> {
    sources
        .iter()
        .map(|s| Pattern::parse(s).and_then(|p| p.compile(scheme)))
        .collect()
}

/// Hash of a pattern list, used in session.csv and resume
/// validation. Definition: SHA-256 (hex) of the normalised list —
/// each pattern trimmed, in order, each terminated by `\n`.
pub fn pattern_list_hash(sources: &[String]) -> String {
    let mut h = Sha256::new();
    for s in sources {
        h.update(s.trim().as_bytes());
        h.update(b"\n");
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alphabet_bit_order() {
        assert_eq!(alphabet_index(b'.'), Some(0));
        assert_eq!(alphabet_index(b'/'), Some(1));
        assert_eq!(alphabet_index(b'0'), Some(2));
        assert_eq!(alphabet_index(b'9'), Some(11));
        assert_eq!(alphabet_index(b'A'), Some(12));
        assert_eq!(alphabet_index(b'Z'), Some(37));
        assert_eq!(alphabet_index(b'a'), Some(38));
        assert_eq!(alphabet_index(b'z'), Some(63));
        assert_eq!(alphabet_index(b'!'), None);
        assert_eq!(scheme_a_last_mask().count_ones(), 16);
    }

    #[test]
    fn hash_is_stable_and_sensitive() {
        let a = vec!["^SHUN".to_string()];
        let b = vec!["^SHUN".to_string(), "VIP".to_string()];
        assert_eq!(pattern_list_hash(&a), pattern_list_hash(&a.clone()));
        assert_ne!(pattern_list_hash(&a), pattern_list_hash(&b));
        assert_eq!(pattern_list_hash(&a).len(), 64);
    }
}
