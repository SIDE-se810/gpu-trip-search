//! Key-space definitions for the search (Phase 13): the original
//! alphanumeric-62 space and the SJIS full key space modelled on
//! MERIKEN's Tripcode Finder 0.10 (GPLv3; charset macros in
//! `MTF_CUI_Macros.h` of the bundled CUI source — see
//! `hidden_files/phase13-sjis-design.md` for the grounding and the
//! documented deviations).
//!
//! An SJIS key is a sequence of tokens; each token is a 1-byte
//! character (width 1) or a 2-byte character (width 2). A *shape*
//! is one width sequence whose widths sum to the space's fixed
//! byte length (12 for scheme B, 8 enumerated bytes for scheme
//! A). Scheme A additionally allows shapes ending in a *lone lead
//! byte* (width 3): the reference enumerates key byte 7 as a lead
//! byte whose trail byte sits in the trip-irrelevant bytes 8–9.
//!
//! Each shape is a mixed-radix space (per-position radix = that
//! position's table size; least-significant digit = last position,
//! the same odometer convention as [`crate::keymap`]). Totals are
//! computed in u128 because the scheme B space (~2.05e27) exceeds
//! u64 — global counters above the reachable prefix simply never
//! occur, exactly as with 62^12.
//!
//! Global-counter order (Phase 13b): the shapes are NOT walked
//! one after another (that was the Phase 13 order). Instead the
//! counter interleaves them round-robin in blocks of
//! [`SJIS_QUANTUM`] local counters per shape per round: round 0
//! is shape 0's first block, shape 1's first block, ..., then
//! round 1, and so on (a shape drops out once exhausted; its
//! last block may be short). Any prefix of the counter range
//! therefore samples every shape from its head — under the
//! Phase 13 order the u64-reachable prefix of the scheme B
//! space sat entirely inside the all-1-byte shape, leaving
//! every key with a 2-byte character unreachable. A processed
//! segment never crosses a block boundary, so segments stay
//! shape-uniform exactly as in Phase 13.

use crate::keymap::{counter_to_key, key_to_counter, CHARSET, CHARSET_SYMBOLS};
use crate::pattern::SchemeKind;
use std::collections::HashMap;
use std::sync::Arc;

/// Local counters per shape per interleave round (Phase 13b).
/// A multiple of every batch width in the engines (64 scalar /
/// 256 SIMD DES, GPU work-group sizes), so a segment boundary
/// never splits a batch. With 233 scheme B shapes, the first
/// ~2.4e8 global counters already touch every shape.
pub const SJIS_QUANTUM: u64 = 1 << 20;

/// Version stamp of the SJIS enumeration order. Recorded in
/// session status.txt (`key_order:`) by Phase 13b+ sessions;
/// Phase 13 sessions carry no stamp (shape-major order) and
/// are rejected on resume, since the same global counter now
/// names a different key.
pub const SJIS_ORDER_NAME: &str = "interleave1";

/// Interleave quantum of the flat (single-shape) spaces built
/// by [`SjisSpace::flat`] (Phase 16 symbol mode). With one
/// shape the interleave is the identity, so the quantum only
/// sets the segment size; a large quantum keeps one segment
/// per engine chunk instead of one per 2^20 counters.
pub const FLAT_QUANTUM: u64 = 1 << 40;

/// Lead-byte ranges of `IS_FIRST_BYTE_SJIS` (Finder 0.10): 39 values.
const LEAD_RANGES: &[(u8, u8)] = &[(0x81, 0x84), (0x88, 0x9F), (0xE0, 0xEA)];
/// Trail-byte ranges of `IS_SECOND_BYTE_SJIS`: 187 values. 0x80 is
/// excluded (2ch tripcode-handling bug, per the source comment).
const TRAIL_RANGES: &[(u8, u8)] = &[(0x40, 0x7E), (0x81, 0xFC)];
/// Pair-validity exclusions of `IS_VALID_SJIS_CHAR` (Finder 0.10):
/// `(lead, trail_lo, trail_hi)` ranges with no Unicode counterpart.
/// (The Engine 3.2.0 additionally excludes the single pair 0x81F0;
/// the Finder 0.10 definition adopted here does not.)
const PAIR_EXCLUSIONS: &[(u8, u8, u8)] = &[
    (0x81, 0xAD, 0xB7),
    (0x81, 0xC0, 0xC7),
    (0x81, 0xCF, 0xD9),
    (0x81, 0xE9, 0xEF),
    (0x81, 0xF8, 0xFB),
    (0x82, 0x40, 0x4E),
    (0x82, 0x59, 0x5F),
    (0x82, 0x7A, 0x80),
    (0x82, 0x9B, 0x9E),
    (0x82, 0xF2, 0xFC),
    (0x83, 0x97, 0x9E),
    (0x83, 0xB7, 0xBE),
    (0x83, 0xD7, 0xFC),
    (0x84, 0x61, 0x6F),
    (0x84, 0x92, 0x9E),
    (0x84, 0xBF, 0xFC),
    (0x88, 0x40, 0x9E),
    (0x98, 0x73, 0x9E),
    (0xEA, 0xA5, 0xFC),
];

fn in_ranges(ranges: &[(u8, u8)], b: u8) -> bool {
    ranges.iter().any(|&(lo, hi)| lo <= b && b <= hi)
}

/// The character tables of the SJIS space. All tables are in
/// ascending byte order (the reference's table order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SjisTables {
    /// 1-byte key characters (`IS_ONE_BYTE_KEY_CHAR`).
    pub singles: Vec<u8>,
    /// The table used at position 0. For scheme B this is
    /// `singles` minus `#`/`$` (a >= 12-byte key starting with
    /// `#`/`$` does not classify as scheme B on the board —
    /// Phase 0 fact); for scheme A it equals `singles`.
    pub singles_first: Vec<u8>,
    /// Valid 2-byte characters (`IS_VALID_SJIS_CHAR`), ordered by
    /// (lead, trail).
    pub pairs: Vec<[u8; 2]>,
    /// Lead bytes (for the scheme A lone-lead token).
    pub leads: Vec<u8>,
}

impl SjisTables {
    /// The Finder 0.10 tables. `exclude_first_hash_dollar` picks
    /// the position-0 variant (true for scheme B, false for A).
    pub fn meriken_finder_010(exclude_first_hash_dollar: bool) -> SjisTables {
        let mut singles = Vec::new();
        for c in 0u16..=0xFF {
            let c = c as u8;
            if (0x21..=0x2B).contains(&c) || (0x2D..=0x7E).contains(&c) || (0xA1..=0xDF).contains(&c)
            {
                singles.push(c);
            }
        }
        let singles_first = if exclude_first_hash_dollar {
            singles
                .iter()
                .copied()
                .filter(|&c| c != b'#' && c != b'$')
                .collect()
        } else {
            singles.clone()
        };
        let leads: Vec<u8> = (0u16..=0xFF)
            .map(|c| c as u8)
            .filter(|&c| in_ranges(LEAD_RANGES, c))
            .collect();
        let mut pairs = Vec::new();
        for &lead in &leads {
            for t in 0u16..=0xFF {
                let t = t as u8;
                if !in_ranges(TRAIL_RANGES, t) {
                    continue;
                }
                let excluded = PAIR_EXCLUSIONS
                    .iter()
                    .any(|&(l, lo, hi)| l == lead && lo <= t && t <= hi);
                if !excluded {
                    pairs.push([lead, t]);
                }
            }
        }
        SjisTables {
            singles,
            singles_first,
            pairs,
            leads,
        }
    }

    /// The Phase 16 symbol-mode tables: the 93-byte symbols
    /// charset ([`CHARSET_SYMBOLS`]) as the single table, no
    /// pairs and no leads (the space built on these tables is
    /// the single all-width-1 shape of [`SjisSpace::flat`]).
    /// `exclude_first_hash_dollar` mirrors the SJIS scheme B
    /// rule (true for scheme B, false for scheme A): a >=
    /// 12-byte key starting with `#`/`$` does not classify as
    /// scheme B (Phase 0 fact), so those two bytes leave the
    /// position-0 table and the position-0 radix is 91.
    pub fn symbols(exclude_first_hash_dollar: bool) -> SjisTables {
        let singles = CHARSET_SYMBOLS.to_vec();
        let singles_first = if exclude_first_hash_dollar {
            singles
                .iter()
                .copied()
                .filter(|&c| c != b'#' && c != b'$')
                .collect()
        } else {
            singles.clone()
        };
        SjisTables {
            singles,
            singles_first,
            pairs: Vec::new(),
            leads: Vec::new(),
        }
    }

    /// Custom tables (unit tests, brute-force oracles). The
    /// caller supplies all four tables directly.
    pub fn custom(
        singles: Vec<u8>,
        singles_first: Vec<u8>,
        pairs: Vec<[u8; 2]>,
        leads: Vec<u8>,
    ) -> SjisTables {
        SjisTables {
            singles,
            singles_first,
            pairs,
            leads,
        }
    }

    /// Is `b` a lead byte of some pair?
    pub fn is_lead(&self, b: u8) -> bool {
        self.leads.binary_search(&b).is_ok()
    }

    /// The byte(s) for `digit` at `pos` in a shape of the given
    /// widths: width 1 -> 1-byte table, width 2 -> pair table,
    /// width 3 -> lead table.
    pub fn token_bytes(&self, pos: usize, width: u8, digit: u32) -> &[u8] {
        match width {
            1 => {
                let table = if pos == 0 {
                    &self.singles_first
                } else {
                    &self.singles
                };
                std::slice::from_ref(&table[digit as usize])
            }
            2 => &self.pairs[digit as usize],
            3 => std::slice::from_ref(&self.leads[digit as usize]),
            _ => unreachable!("width {width}"),
        }
    }

    /// Radix (table size) for `digit` positions of the given
    /// width at `pos`.
    pub fn radix(&self, pos: usize, width: u8) -> u32 {
        match width {
            1 => {
                if pos == 0 {
                    self.singles_first.len() as u32
                } else {
                    self.singles.len() as u32
                }
            }
            2 => self.pairs.len() as u32,
            3 => self.leads.len() as u32,
            _ => unreachable!("width {width}"),
        }
    }
}

/// One shape: a fixed width sequence. Byte length is the sum of
/// token byte widths (width 3 counts as 1 byte).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    /// Token widths: 1, 2, or 3 (lone lead, last position only).
    pub widths: Vec<u8>,
    /// Per-position radix.
    pub radices: Vec<u32>,
    /// Place values: `places[i]` = product of `radices[i+1..]`.
    pub places: Vec<u128>,
    /// Byte offset of each token within the key.
    pub byte_offsets: Vec<usize>,
    /// Total key byte length of this shape.
    pub byte_len: usize,
    /// Number of keys in this shape (product of radices).
    pub space: u128,
}

impl Shape {
    fn build(tables: &SjisTables, widths: Vec<u8>) -> Shape {
        let n = widths.len();
        let mut radices = Vec::with_capacity(n);
        let mut byte_offsets = Vec::with_capacity(n);
        let mut off = 0usize;
        for (i, &w) in widths.iter().enumerate() {
            radices.push(tables.radix(i, w));
            byte_offsets.push(off);
            off += if w == 2 { 2 } else { 1 };
        }
        let mut places = vec![1u128; n];
        for i in (0..n.saturating_sub(1)).rev() {
            places[i] = places[i + 1] * radices[i + 1] as u128;
        }
        let space = if n == 0 {
            1
        } else {
            places[0] * radices[0] as u128
        };
        Shape {
            widths,
            radices,
            places,
            byte_offsets,
            byte_len: off,
            space,
        }
    }

    /// Digits of `local` (least significant = last position).
    pub fn digits(&self, local: u64) -> Vec<u32> {
        let c = local as u128;
        self.places
            .iter()
            .enumerate()
            .map(|(i, &p)| ((c / p) % self.radices[i] as u128) as u32)
            .collect()
    }

    /// Materialise the key bytes for `local`.
    pub fn key_at(&self, tables: &SjisTables, local: u64) -> Vec<u8> {
        let digits = self.digits(local);
        let mut key = Vec::with_capacity(self.byte_len);
        for (i, &w) in self.widths.iter().enumerate() {
            key.extend_from_slice(tables.token_bytes(i, w, digits[i]));
        }
        key
    }
}

/// All width sequences summing (in token bytes) to `remaining`,
/// in lexicographic order (width 1 before width 2).
fn compositions(remaining: usize, cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
    if remaining == 0 {
        out.push(cur.clone());
        return;
    }
    cur.push(1);
    compositions(remaining - 1, cur, out);
    cur.pop();
    if remaining >= 2 {
        cur.push(2);
        compositions(remaining - 2, cur, out);
        cur.pop();
    }
}

/// The SJIS key space for one scheme: the union of its shapes
/// over a fixed byte length, enumerated in the interleaved
/// global-counter order described in the module docs.
#[derive(Debug, Clone)]
pub struct SjisSpace {
    pub tables: Arc<SjisTables>,
    /// Fixed key byte length (8 for scheme A, 12 for scheme B).
    pub byte_len: usize,
    /// Whether trailing lone-lead shapes are included (scheme A).
    pub lone_lead: bool,
    pub shapes: Vec<Shape>,
    /// Interleave quantum: local counters per shape per round.
    pub quantum: u64,
    /// Total number of keys (u128; exceeds u64 for scheme B).
    pub total: u128,
    shape_index: HashMap<Vec<u8>, usize>,
    /// Blocks (rounds spanned) per shape: ceil(space / quantum).
    nblocks: Vec<u128>,
    /// `nblocks` sorted ascending, plus prefix sums over that
    /// order of the block counts and of the last-block
    /// shortfalls (`nblocks * quantum - space`). Together they
    /// evaluate the round-start sum in O(log N).
    sorted_nb: Vec<u128>,
    sorted_nb_prefix: Vec<u128>,
    sorted_short_prefix: Vec<u128>,
    /// Rounds spanned by the longest shape (max of `nblocks`).
    max_rounds: u128,
}

impl SjisSpace {
    /// Build a space from explicit tables (tests / oracles),
    /// with the production interleave quantum.
    pub fn with_tables(tables: SjisTables, byte_len: usize, lone_lead: bool) -> SjisSpace {
        SjisSpace::with_tables_q(tables, byte_len, lone_lead, SJIS_QUANTUM)
    }

    /// Build a space from explicit tables and an explicit
    /// interleave quantum (small quanta exercise the interleave
    /// in unit tests).
    pub fn with_tables_q(
        tables: SjisTables,
        byte_len: usize,
        lone_lead: bool,
        quantum: u64,
    ) -> SjisSpace {
        let mut width_seqs: Vec<Vec<u8>> = Vec::new();
        compositions(byte_len, &mut Vec::new(), &mut width_seqs);
        if lone_lead && byte_len >= 1 {
            let mut prefixes: Vec<Vec<u8>> = Vec::new();
            compositions(byte_len - 1, &mut Vec::new(), &mut prefixes);
            for mut p in prefixes {
                p.push(3);
                width_seqs.push(p);
            }
        }
        SjisSpace::build(tables, width_seqs, byte_len, lone_lead, quantum)
    }

    /// A flat space (Phase 16 symbol mode): exactly ONE shape,
    /// all positions width 1 over the given tables. The
    /// interleave degenerates to the identity (global counter
    /// == local counter, a plain mixed-radix odometer whose
    /// only irregularity is the position-0 radix), and every
    /// engine path built for SJIS shapes — segment splitting,
    /// the fused DES search, the table-driven GPU kernels —
    /// applies unchanged.
    pub fn flat(tables: SjisTables, byte_len: usize) -> SjisSpace {
        SjisSpace::build(
            tables,
            vec![vec![1u8; byte_len]],
            byte_len,
            false,
            FLAT_QUANTUM,
        )
    }

    fn build(
        tables: SjisTables,
        width_seqs: Vec<Vec<u8>>,
        byte_len: usize,
        lone_lead: bool,
        quantum: u64,
    ) -> SjisSpace {
        assert!(quantum > 0, "interleave quantum must be positive");
        let tables = Arc::new(tables);
        let mut shapes = Vec::with_capacity(width_seqs.len());
        let mut shape_index = HashMap::new();
        let mut total = 0u128;
        for (i, w) in width_seqs.into_iter().enumerate() {
            let shape = Shape::build(&tables, w);
            total += shape.space;
            shape_index.insert(shape.widths.clone(), i);
            shapes.push(shape);
        }
        let q = quantum as u128;
        let nblocks: Vec<u128> = shapes.iter().map(|s| s.space.div_ceil(q)).collect();
        let mut order: Vec<usize> = (0..shapes.len()).collect();
        order.sort_by_key(|&i| nblocks[i]);
        let sorted_nb: Vec<u128> = order.iter().map(|&i| nblocks[i]).collect();
        let mut sorted_nb_prefix = vec![0u128; shapes.len() + 1];
        let mut sorted_short_prefix = vec![0u128; shapes.len() + 1];
        for (k, &i) in order.iter().enumerate() {
            sorted_nb_prefix[k + 1] = sorted_nb_prefix[k] + nblocks[i];
            sorted_short_prefix[k + 1] =
                sorted_short_prefix[k] + (nblocks[i] * q - shapes[i].space);
        }
        let max_rounds = nblocks.iter().copied().max().unwrap_or(0);
        SjisSpace {
            tables,
            byte_len,
            lone_lead,
            shapes,
            quantum,
            total,
            shape_index,
            nblocks,
            sorted_nb,
            sorted_nb_prefix,
            sorted_short_prefix,
            max_rounds,
        }
    }

    /// The canonical space for a scheme, with the Finder 0.10
    /// tables: scheme B = 12 bytes, no lone lead, `#`/`$` excluded
    /// at position 0; scheme A = 8 bytes, lone lead allowed, no
    /// position-0 exclusion.
    pub fn for_scheme(scheme: SchemeKind) -> SjisSpace {
        match scheme {
            SchemeKind::A => SjisSpace::with_tables(SjisTables::meriken_finder_010(false), 8, true),
            SchemeKind::B => {
                SjisSpace::with_tables(SjisTables::meriken_finder_010(true), 12, false)
            }
        }
    }

    /// Character-count range (min, max) over all shapes.
    pub fn char_count_range(&self) -> (usize, usize) {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for s in &self.shapes {
            lo = lo.min(s.widths.len());
            hi = hi.max(s.widths.len());
        }
        (lo, hi)
    }

    /// Global counters before round `r`: every shape
    /// contributes its first `min(r, nblocks)` blocks, with a
    /// shape's final block short by `nblocks * quantum - space`.
    fn round_start(&self, r: u128) -> u128 {
        let q = self.quantum as u128;
        // k = number of shapes whose blocks end at or before r.
        let k = self.sorted_nb.partition_point(|&nb| nb <= r);
        let blocks = self.sorted_nb_prefix[k] + r * (self.shapes.len() - k) as u128;
        blocks * q - self.sorted_short_prefix[k]
    }

    /// Size of shape `shape`'s block in round `r`, or None when
    /// the shape has no block in that round.
    fn block_size(&self, shape: usize, r: u128) -> Option<u128> {
        if r >= self.nblocks[shape] {
            return None;
        }
        let q = self.quantum as u128;
        if r + 1 == self.nblocks[shape] {
            Some(self.shapes[shape].space - r * q)
        } else {
            Some(q)
        }
    }

    /// The global counter of (shape, local counter) under the
    /// interleave: round `local / quantum`, at the position
    /// after every earlier shape's block in that round.
    /// `local <= global` always holds (round_start counts this
    /// shape's own earlier blocks too), so a local counter
    /// never exceeds the u64 range when the global one doesn't.
    pub fn global_of(&self, shape: usize, local: u128) -> u128 {
        let q = self.quantum as u128;
        let r = local / q;
        let within = local % q;
        let mut g = self.round_start(r);
        for i in 0..shape {
            if let Some(bs) = self.block_size(i, r) {
                g += bs;
            }
        }
        g + within
    }

    fn locate_u128(&self, g: u128) -> Option<(usize, u64)> {
        if g >= self.total {
            return None;
        }
        // Largest round whose start is <= g.
        let (mut lo, mut hi) = (0u128, self.max_rounds);
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if self.round_start(mid) <= g {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let r = lo;
        let mut rem = g - self.round_start(r);
        let q = self.quantum as u128;
        for i in 0..self.shapes.len() {
            if let Some(bs) = self.block_size(i, r) {
                if rem < bs {
                    return Some((i, (r * q + rem) as u64));
                }
                rem -= bs;
            }
        }
        None // unreachable while g < total
    }

    /// Locate `global`: (shape index, local counter). None when
    /// `global` is beyond the total space.
    pub fn locate(&self, global: u64) -> Option<(usize, u64)> {
        self.locate_u128(global as u128)
    }

    /// The key bytes for a global counter.
    pub fn key_at(&self, global: u64) -> Option<Vec<u8>> {
        let (idx, local) = self.locate(global)?;
        Some(self.shapes[idx].key_at(&self.tables, local))
    }

    /// Inverse of [`SjisSpace::key_at`]: parse key bytes into
    /// tokens (lead byte first), find the shape, and recombine
    /// the digits. None for bytes outside this space.
    pub fn key_to_counter(&self, key: &[u8]) -> Option<u64> {
        if key.len() != self.byte_len {
            return None;
        }
        let mut widths: Vec<u8> = Vec::new();
        let mut digits: Vec<u32> = Vec::new();
        let mut i = 0usize;
        let mut pos = 0usize;
        while i < key.len() {
            let b = key[i];
            if self.tables.is_lead(b) {
                if i + 1 < key.len() {
                    let pair = [b, key[i + 1]];
                    let d = self.tables.pairs.binary_search(&pair).ok()?;
                    widths.push(2);
                    digits.push(d as u32);
                    i += 2;
                } else {
                    // Final byte: only as a lone lead (scheme A).
                    if !self.lone_lead {
                        return None;
                    }
                    let d = self.tables.leads.binary_search(&b).ok()?;
                    widths.push(3);
                    digits.push(d as u32);
                    i += 1;
                }
            } else {
                let table = if pos == 0 {
                    &self.tables.singles_first
                } else {
                    &self.tables.singles
                };
                // Linear scan, not binary search: the singles
                // tables are in DIGIT order, which for the
                // symbol tables (Phase 16) is not byte order.
                // (The SJIS tables happen to be ascending, but
                // nothing here may rely on that; this lookup
                // runs once per recovered hit, never per
                // candidate.)
                let d = table.iter().position(|&c| c == b)?;
                widths.push(1);
                digits.push(d as u32);
                i += 1;
            }
            pos += 1;
        }
        let &idx = self.shape_index.get(&widths)?;
        let shape = &self.shapes[idx];
        let mut local: u128 = 0;
        for (p, &d) in digits.iter().enumerate() {
            local += d as u128 * shape.places[p];
        }
        let global = self.global_of(idx, local);
        u64::try_from(global).ok()
    }

    /// Split `[start, start + n)` (global counters, clamped to
    /// the u64-reachable part of the space) into per-shape
    /// segments, in order. Under the interleave a segment never
    /// crosses a round-block boundary, so it always lies inside
    /// one shape's local range — the Phase 13 batch design
    /// (one shape per launch / batch) is preserved.
    pub fn segments(&self, start: u64, n: u64) -> Vec<Segment> {
        let mut out = Vec::new();
        if n == 0 {
            return out;
        }
        let mut cur = start as u128;
        let end = cur + n as u128;
        while cur < end && cur <= u64::MAX as u128 {
            let Some((idx, local)) = self.locate_u128(cur) else {
                break;
            };
            let q = self.quantum as u128;
            let r = local as u128 / q;
            let within = local as u128 % q;
            let bs = self.block_size(idx, r).expect("located shape is active in its round");
            let take = (bs - within).min(end - cur);
            out.push(Segment {
                shape: idx,
                local_start: local,
                count: take as u64,
                global_start: cur as u64,
            });
            cur += take;
        }
        out
    }
}

/// One per-shape piece of a global counter range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub shape: usize,
    pub local_start: u64,
    pub count: u64,
    pub global_start: u64,
}

/// Incremental mixed-radix odometer over one shape (the SJIS
/// analogue of [`crate::keymap::KeyOdometer`]).
pub struct ShapeOdometer<'a> {
    space: &'a SjisSpace,
    shape: usize,
    digits: Vec<u32>,
    key: Vec<u8>,
    /// Current local counter; equals the shape's space size
    /// (as u64, when it fits) after the last key.
    pub local: u64,
    exhausted: bool,
}

impl<'a> ShapeOdometer<'a> {
    pub fn new(space: &'a SjisSpace, shape: usize, local: u64) -> ShapeOdometer<'a> {
        let mut odo = ShapeOdometer {
            space,
            shape,
            digits: Vec::new(),
            key: Vec::new(),
            local: 0,
            exhausted: false,
        };
        odo.seek(local);
        odo
    }

    pub fn seek(&mut self, local: u64) {
        let shape = &self.space.shapes[self.shape];
        self.digits = shape.digits(local);
        self.key = shape.key_at(&self.space.tables, local);
        self.local = local;
        self.exhausted = (local as u128) >= shape.space;
    }

    pub fn key(&self) -> &[u8] {
        &self.key
    }

    /// The current key as three big-endian message words
    /// (Phase 17 fused SHA-1 input). Only meaningful for a
    /// 12-byte shape; returns None otherwise.
    pub fn words12(&self) -> Option<(u32, u32, u32)> {
        if self.key.len() != 12 {
            return None;
        }
        Some((
            u32::from_be_bytes(self.key[0..4].try_into().unwrap()),
            u32::from_be_bytes(self.key[4..8].try_into().unwrap()),
            u32::from_be_bytes(self.key[8..12].try_into().unwrap()),
        ))
    }

    /// Advance to the next key in the shape; false when the
    /// shape is exhausted.
    pub fn advance(&mut self) -> bool {
        if self.exhausted {
            return false;
        }
        let shape = &self.space.shapes[self.shape];
        let mut i = self.digits.len();
        loop {
            if i == 0 {
                self.exhausted = true;
                self.local = u64::try_from(shape.space).unwrap_or(u64::MAX);
                return false;
            }
            i -= 1;
            self.digits[i] += 1;
            if self.digits[i] < shape.radices[i] {
                let bytes = self
                    .space
                    .tables
                    .token_bytes(i, shape.widths[i], self.digits[i]);
                let off = shape.byte_offsets[i];
                self.key[off..off + bytes.len()].copy_from_slice(bytes);
                self.local += 1;
                return true;
            }
            self.digits[i] = 0;
            let bytes = self.space.tables.token_bytes(i, shape.widths[i], 0);
            let off = shape.byte_offsets[i];
            self.key[off..off + bytes.len()].copy_from_slice(bytes);
        }
    }
}

/// A search key space: the original alphanumeric-62 space or
/// the SJIS space.
#[derive(Debug, Clone)]
pub enum KeySpace {
    Alnum62 { key_len: usize },
    Sjis(SjisSpace),
    /// Phase 16 symbol mode (alnum62 + 31 ASCII symbols,
    /// radix 93; 91 at scheme B position 0). Internally a
    /// single-shape [`SjisSpace`] from [`SjisSpace::flat`], so
    /// every SJIS engine path applies; it is a distinct
    /// variant because the charset id recorded in sessions
    /// (`"symbols"`) and the resume checks differ.
    Symbols(SjisSpace),
}

impl KeySpace {
    /// The space for a session configuration: `charset` is
    /// `"alnum62"`, `"sjis"` or `"symbols"`; `digits` selects
    /// the scheme; `key_len` is the key length for alnum62
    /// and symbols (ignored for sjis, where the byte length
    /// follows from the scheme).
    pub fn from_config(charset: &str, digits: u32, key_len: usize) -> Option<KeySpace> {
        match charset {
            "alnum62" => Some(KeySpace::Alnum62 { key_len }),
            "sjis" => {
                let scheme = if digits == 10 {
                    SchemeKind::A
                } else if digits == 12 {
                    SchemeKind::B
                } else {
                    return None;
                };
                Some(KeySpace::Sjis(SjisSpace::for_scheme(scheme)))
            }
            "symbols" => {
                let exclude = if digits == 10 {
                    false
                } else if digits == 12 {
                    true
                } else {
                    return None;
                };
                Some(KeySpace::Symbols(SjisSpace::flat(
                    SjisTables::symbols(exclude),
                    key_len,
                )))
            }
            _ => None,
        }
    }

    pub fn charset_name(&self) -> &'static str {
        match self {
            KeySpace::Alnum62 { .. } => "alnum62",
            KeySpace::Sjis(_) => "sjis",
            KeySpace::Symbols(_) => "symbols",
        }
    }

    pub fn is_sjis(&self) -> bool {
        matches!(self, KeySpace::Sjis(_))
    }

    /// The shape-based space behind the SJIS and symbol
    /// charsets (engines route both through the same paths).
    pub fn shape_space(&self) -> Option<&SjisSpace> {
        match self {
            KeySpace::Sjis(space) | KeySpace::Symbols(space) => Some(space),
            KeySpace::Alnum62 { .. } => None,
        }
    }

    /// Enumerated key byte length (alnum62: the key length;
    /// sjis: the space's fixed byte length).
    pub fn byte_len(&self) -> usize {
        match self {
            KeySpace::Alnum62 { key_len } => *key_len,
            KeySpace::Sjis(space) | KeySpace::Symbols(space) => space.byte_len,
        }
    }

    /// Total number of keys in the space (u128).
    pub fn total(&self) -> u128 {
        match self {
            KeySpace::Alnum62 { key_len } => 62u128.pow(*key_len as u32),
            KeySpace::Sjis(space) | KeySpace::Symbols(space) => space.total,
        }
    }

    /// Key bytes for a global counter. For sjis, None when the
    /// counter is beyond the space; alnum62 wraps per
    /// [`counter_to_key`] (callers keep counters in range).
    pub fn key_at(&self, counter: u64) -> Option<Vec<u8>> {
        match self {
            KeySpace::Alnum62 { key_len } => Some(counter_to_key(counter, CHARSET, *key_len)),
            KeySpace::Sjis(space) | KeySpace::Symbols(space) => space.key_at(counter),
        }
    }

    /// Inverse mapping for hit-key counter recovery.
    pub fn key_to_counter(&self, key: &[u8]) -> Option<u64> {
        match self {
            KeySpace::Alnum62 { key_len } => {
                if key.len() != *key_len {
                    return None;
                }
                key_to_counter(key, CHARSET)
            }
            KeySpace::Sjis(space) | KeySpace::Symbols(space) => space.key_to_counter(key),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finder_010_table_counts() {
        let a = SjisTables::meriken_finder_010(false);
        assert_eq!(a.singles.len(), 156);
        assert_eq!(a.singles_first.len(), 156);
        assert_eq!(a.pairs.len(), 6843);
        assert_eq!(a.leads.len(), 39);
        let b = SjisTables::meriken_finder_010(true);
        assert_eq!(b.singles.len(), 156);
        assert_eq!(b.singles_first.len(), 154);
        assert!(!b.singles_first.contains(&b'#'));
        assert!(!b.singles_first.contains(&b'$'));
        assert!(b.singles_first.contains(&b'%'));
        assert!(b.singles_first.contains(&b'+'));
        // 0x81F0 is valid in the Finder 0.10 definition.
        assert!(b.pairs.binary_search(&[0x81, 0xF0]).is_ok());
        // Trail byte 0x80 never appears.
        assert!(b.pairs.iter().all(|p| p[1] != 0x80));
        // ',' (0x2C) is in no table.
        assert!(!b.singles.contains(&0x2C));
    }

    #[test]
    fn canonical_space_totals() {
        let a = SjisSpace::for_scheme(SchemeKind::A);
        assert_eq!(a.shapes.len(), 55);
        assert_eq!(a.total, 1_850_056_158_740_641_281u128);
        assert!(a.total < (1u128 << 64));
        assert_eq!(a.char_count_range(), (4, 8));
        let b = SjisSpace::for_scheme(SchemeKind::B);
        assert_eq!(b.shapes.len(), 233);
        assert_eq!(b.total, 2_054_302_415_503_886_471_932_212_489u128);
        assert_eq!(b.char_count_range(), (6, 12));
    }

    #[test]
    fn symbol_tables_definition() {
        let a = SjisTables::symbols(false);
        assert_eq!(a.singles.len(), 93);
        assert_eq!(a.singles_first.len(), 93);
        assert!(a.pairs.is_empty());
        assert!(a.leads.is_empty());
        let b = SjisTables::symbols(true);
        assert_eq!(b.singles.len(), 93);
        assert_eq!(b.singles_first.len(), 91);
        assert!(!b.singles_first.contains(&b'#'));
        assert!(!b.singles_first.contains(&b'$'));
        assert!(b.singles_first.contains(&b'%'));
        // The symbol extras are exactly the ASCII-symbol subset
        // of the MERIKEN 1-byte table (both in ascending order).
        let meriken = SjisTables::meriken_finder_010(false);
        let subset: Vec<u8> = meriken
            .singles
            .iter()
            .copied()
            .filter(|&c| c < 0x80 && !c.is_ascii_alphanumeric())
            .collect();
        assert_eq!(subset.len(), 31);
        assert_eq!(a.singles[62..], subset[..]);
    }

    #[test]
    fn symbol_space_totals_and_oracles() {
        let a = KeySpace::from_config("symbols", 10, 8).unwrap();
        assert_eq!(a.charset_name(), "symbols");
        assert_eq!(a.total(), 5_595_818_096_650_401u128); // 93^8
        assert_eq!(a.byte_len(), 8);
        // Phase 16 vectors, computed independently (Python
        // model + two trip routes; see the phase 16 log).
        assert_eq!(
            a.key_to_counter(b"a!bcdefg"),
            Some(2_206_496_804_575_107)
        );
        assert_eq!(a.key_at(2_206_496_804_575_107).unwrap(), b"a!bcdefg");
        // '#' at position 0 is fine for scheme A.
        assert!(a.key_to_counter(b"#sym1234").is_some());

        let b = KeySpace::from_config("symbols", 12, 12).unwrap();
        assert_eq!(b.total(), 409_594_226_565_835_820_341_287u128); // 91 * 93^11
        assert_eq!(
            b.key_to_counter(b"000!cdefghij"),
            Some(349_252_699_294_308_138)
        );
        assert_eq!(
            b.key_at(349_252_699_294_308_138).unwrap(),
            b"000!cdefghij"
        );
        // '#' / '$' at position 0 do not classify as scheme B.
        // (At 12 bytes every nonzero position-0 digit overflows
        // u64 anyway — 93^11 > 2^64 — so the rule itself is
        // asserted on a short flat space over the same tables.)
        assert_eq!(b.key_to_counter(b"#bc!defghijk"), None);
        assert_eq!(b.key_to_counter(b"$bc!defghijk"), None);
        let short = SjisSpace::flat(SjisTables::symbols(true), 4);
        assert_eq!(short.key_to_counter(b"#abc"), None);
        assert_eq!(short.key_to_counter(b"$abc"), None);
        assert!(short.key_to_counter(b"%abc").is_some());
        assert!(short.key_to_counter(b"~abc").is_some());
        assert_eq!(short.total, 91 * 93 * 93 * 93);
        // Digit order (LSD = last position): the last position
        // cycles the full 93-table first, so counter 91 is the
        // symbol '}' (table index 91) at the last position and
        // counter 93 carries one into position 10.
        assert_eq!(b.key_at(0).unwrap(), b"000000000000");
        assert_eq!(b.key_at(91).unwrap(), b"00000000000}");
        assert_eq!(b.key_at(93).unwrap(), b"000000000010");
        assert_eq!(a.key_at(0).unwrap(), b"00000000");
        assert_eq!(a.key_at(93).unwrap(), b"00000010");
        // ',' is not in the space at all.
        assert_eq!(a.key_to_counter(b"a,bcdefg"), None);
    }

    #[test]
    fn symbol_flat_odometer_matches_key_at() {
        // The odometer (engine key generation) and the direct
        // mixed-radix mapping agree over a prefix of both
        // symbol spaces, including across the position-0 radix
        // boundary of the B space.
        for (digits, key_len) in [(10u32, 8usize), (12, 12)] {
            let sp = match KeySpace::from_config("symbols", digits, key_len).unwrap() {
                KeySpace::Symbols(sp) => sp,
                _ => unreachable!(),
            };
            assert_eq!(sp.shapes.len(), 1);
            let mut odo = ShapeOdometer::new(&sp, 0, 0);
            for c in 0..200_000u64 {
                assert_eq!(odo.key(), sp.key_at(c).unwrap(), "counter {c}");
                odo.advance();
            }
        }
    }

    fn tiny_space() -> SjisSpace {
        // 1-byte {a, b}, pairs {(A,B), (C,D)}, leads {A, C};
        // position 0 keeps both singles.
        let tables = SjisTables::custom(
            vec![b'a', b'b'],
            vec![b'a', b'b'],
            vec![[b'A', b'B'], [b'C', b'D']],
            vec![b'A', b'C'],
        );
        SjisSpace::with_tables(tables, 4, true)
    }

    fn tiny_space_q(quantum: u64) -> SjisSpace {
        let tables = SjisTables::custom(
            vec![b'a', b'b'],
            vec![b'a', b'b'],
            vec![[b'A', b'B'], [b'C', b'D']],
            vec![b'A', b'C'],
        );
        SjisSpace::with_tables_q(tables, 4, true, quantum)
    }

    #[test]
    fn tiny_space_shape_layout() {
        let sp = tiny_space();
        // Compositions of 4: [1,1,1,1] 16, [1,1,2] 8, [1,2,1] 8,
        // [2,1,1] 8, [2,2] 4 = 44; lone-lead: compositions of 3
        // + [3]: [1,1,1,3] 16, [1,2,3] 8, [2,1,3] 8 = 32.
        assert_eq!(sp.shapes.len(), 8);
        assert_eq!(sp.total, 44 + 32);
        // With the production quantum (2^20) every tiny shape is
        // a single block, so round 0 alone is the shape-major
        // order — these are the Phase 13 positions.
        assert_eq!(sp.key_at(0).unwrap(), b"aaaa");
        assert_eq!(sp.key_at(16).unwrap(), b"aaAB");
        assert_eq!(sp.key_at(44).unwrap(), b"aaaA"); // first lone-lead shape, lead digit 0 = 'A'
        assert_eq!(sp.key_at(45).unwrap(), b"aaaC");
        assert_eq!(sp.key_at(46).unwrap(), b"aabA");
    }

    #[test]
    fn interleave_round_robin_layout() {
        // Quantum 4: round 0 = one 4-block per shape in shape
        // order (shape 4, space 4, is already exhausted), round
        // 1 skips shape 4, rounds 2-3 hold only shapes 0 and 5.
        let sp = tiny_space_q(4);
        assert_eq!(sp.locate(0), Some((0, 0)));
        assert_eq!(sp.locate(4), Some((1, 0)));
        assert_eq!(sp.locate(28), Some((7, 0)));
        assert_eq!(sp.locate(31), Some((7, 3)));
        assert_eq!(sp.locate(32), Some((0, 4))); // round 1 starts
        assert_eq!(sp.locate(36), Some((1, 4)));
        assert_eq!(sp.locate(60), Some((0, 8))); // round 2
        assert_eq!(sp.locate(64), Some((5, 8)));
        assert_eq!(sp.locate(68), Some((0, 12))); // round 3
        assert_eq!(sp.locate(75), Some((5, 15)));
        assert_eq!(sp.locate(76), None);
        // Keys follow the located (shape, local).
        assert_eq!(sp.key_at(28).unwrap(), b"ABaA"); // shape [2,1,3], local 0
        assert_eq!(sp.key_at(32).unwrap(), b"abaa"); // shape 0, local 4 = digits 0100
        // global_of inverts locate everywhere.
        for c in 0..sp.total as u64 {
            let (idx, local) = sp.locate(c).unwrap();
            assert_eq!(sp.global_of(idx, local as u128), c as u128);
        }
    }

    #[test]
    fn interleave_set_equals_shape_major() {
        // The Phase 13 (shape-major) key sequence, built
        // directly from the shapes.
        let sp = tiny_space();
        let mut major: Vec<Vec<u8>> = Vec::new();
        for shape in &sp.shapes {
            for local in 0..shape.space as u64 {
                major.push(shape.key_at(&sp.tables, local));
            }
        }
        assert_eq!(major.len() as u128, sp.total);
        let mut major_sorted = major.clone();
        major_sorted.sort();
        // For every quantum the interleaved walk visits exactly
        // the same key SET.
        for q in [1u64, 2, 3, 4, 5, 7, 100] {
            let spq = tiny_space_q(q);
            let mut keys: Vec<Vec<u8>> =
                (0..spq.total as u64).map(|c| spq.key_at(c).unwrap()).collect();
            keys.sort();
            assert_eq!(keys, major_sorted, "quantum {q}");
        }
        // But (for a quantum below the largest shape) not the
        // same SEQUENCE.
        let sp4 = tiny_space_q(4);
        let seq4: Vec<Vec<u8>> = (0..sp4.total as u64).map(|c| sp4.key_at(c).unwrap()).collect();
        assert_ne!(seq4, major);
    }

    #[test]
    fn round_trip_every_counter_tiny() {
        let sp = tiny_space();
        let total = sp.total as u64;
        let mut seen = std::collections::HashSet::new();
        for c in 0..total {
            let key = sp.key_at(c).unwrap();
            assert!(seen.insert(key.clone()), "duplicate key at {c}");
            assert_eq!(sp.key_to_counter(&key), Some(c), "counter {c}");
        }
        assert_eq!(seen.len() as u64, total);
    }

    #[test]
    fn round_trip_samples_canonical() {
        for scheme in [SchemeKind::A, SchemeKind::B] {
            let sp = SjisSpace::for_scheme(scheme);
            // Per-shape heads, neighbours and tails under the
            // interleave (global position via global_of).
            let mut probes: Vec<u64> = vec![0, 1, 2];
            for (i, s) in sp.shapes.iter().enumerate() {
                for local in [0u128, 1, 2, s.space - 1] {
                    let g = sp.global_of(i, local);
                    if g <= u64::MAX as u128 {
                        probes.push(g as u64);
                    }
                }
            }
            // Round boundaries: the first counters of rounds
            // 1..=3 touch every shape's later blocks.
            for r in 1..=3u128 {
                let g = sp.round_start(r);
                if g <= u64::MAX as u128 {
                    probes.push(g as u64);
                }
            }
            // Pseudo-random reachable counters (LCG).
            let reachable = sp.total.min(u64::MAX as u128) as u64;
            let mut x = 0x9E3779B97F4A7C15u64;
            for _ in 0..2000 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                probes.push(x % reachable);
            }
            for c in probes {
                let key = sp.key_at(c).unwrap();
                assert_eq!(key.len(), sp.byte_len);
                assert_eq!(sp.key_to_counter(&key), Some(c), "scheme {scheme:?} counter {c}");
                // locate and global_of agree.
                let (idx, local) = sp.locate(c).unwrap();
                assert_eq!(sp.global_of(idx, local as u128), c as u128);
            }
        }
    }

    #[test]
    fn segments_cover_without_overlap() {
        let sp = tiny_space();
        let total = sp.total as u64;
        for (start, n) in [(0, total), (3, 40), (40, 36), (75, 1), (0, 1)] {
            let segs = sp.segments(start, n);
            let covered: u64 = segs.iter().map(|s| s.count).sum();
            assert_eq!(covered, n.min(total - start), "start {start} n {n}");
            let mut expect = start;
            for s in segs {
                assert_eq!(s.global_start, expect);
                expect += s.count;
                // Segment keys agree with the global mapping.
                let key = sp.key_at(s.global_start).unwrap();
                let shape = &sp.shapes[s.shape];
                assert_eq!(key, shape.key_at(&sp.tables, s.local_start));
            }
        }
    }

    #[test]
    fn segments_interleaved_cover() {
        // Small quantum: segments must stay inside one round
        // block (shape-uniform, local-contiguous), tile the
        // requested range exactly, and agree with key_at.
        let sp = tiny_space_q(4);
        let total = sp.total as u64;
        for (start, n) in [(0, total), (30, 10), (31, 34), (60, 16), (0, 1), (75, 1)] {
            let segs = sp.segments(start, n);
            let covered: u64 = segs.iter().map(|s| s.count).sum();
            assert_eq!(covered, n.min(total - start), "start {start} n {n}");
            let mut expect = start;
            for s in &segs {
                assert_eq!(s.global_start, expect);
                expect += s.count;
                // Local range lies within one quantum block.
                assert_eq!(s.local_start / 4, (s.local_start + s.count - 1) / 4);
                for j in 0..s.count {
                    let key = sp.key_at(s.global_start + j).unwrap();
                    let shape = &sp.shapes[s.shape];
                    assert_eq!(key, shape.key_at(&sp.tables, s.local_start + j));
                }
            }
        }
    }

    #[test]
    fn odometer_walks_shape_in_order() {
        let sp = tiny_space();
        for (idx, shape) in sp.shapes.iter().enumerate() {
            let mut odo = ShapeOdometer::new(&sp, idx, 0);
            let n = shape.space as u64;
            for local in 0..n {
                assert_eq!(odo.local, local);
                assert_eq!(odo.key(), &shape.key_at(&sp.tables, local)[..]);
                let advanced = odo.advance();
                assert_eq!(advanced, local + 1 < n);
            }
        }
    }

    #[test]
    fn keyspace_from_config() {
        let ks = KeySpace::from_config("sjis", 12, 12).unwrap();
        assert_eq!(ks.charset_name(), "sjis");
        assert_eq!(ks.byte_len(), 12);
        let ks = KeySpace::from_config("alnum62", 10, 8).unwrap();
        assert_eq!(ks.total(), 62u128.pow(8));
        assert_eq!(ks.key_at(0).unwrap(), b"00000000");
        assert!(KeySpace::from_config("nope", 12, 12).is_none());
    }
}
