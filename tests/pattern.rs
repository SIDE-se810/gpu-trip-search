//! Tests for the pattern parser / compiler / CPU matcher
//! (src/pattern.rs, spec §5 and §5.1).

use trip_core::pattern::{
    compile_all, parse_target_text, pattern_list_hash, Anchor, CompiledPattern, Element,
    Pattern, PatternError, SchemeKind,
};

fn compile(src: &str, scheme: SchemeKind) -> CompiledPattern {
    Pattern::parse(src).unwrap().compile(scheme).unwrap()
}

fn parse(src: &str) -> Pattern {
    Pattern::parse(src).unwrap()
}

// ---------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------

#[test]
fn parse_substring_prefix_suffix_both() {
    let p = parse("HORIZON");
    assert_eq!(p.anchor, Anchor::Substring);
    assert_eq!(p.elements.len(), 7);

    let p = parse("^VIP//");
    assert_eq!(p.anchor, Anchor::Prefix);
    assert_eq!(p.elements.len(), 5);
    assert_eq!(p.elements[3], Element::Single(b'/'));

    let p = parse("ageruo$");
    assert_eq!(p.anchor, Anchor::Suffix);
    assert_eq!(p.elements.len(), 6);

    let p = parse("^SHUNbIPDjvYW$");
    assert_eq!(p.anchor, Anchor::Both);
    assert_eq!(p.elements.len(), 12);
}

#[test]
fn parse_classes() {
    let p = parse("[Hh][Oo]");
    assert_eq!(p.elements.len(), 2);
    assert_eq!(p.elements[0], Element::Class(vec![b'H', b'h']));
    assert_eq!(p.elements[1], Element::Class(vec![b'O', b'o']));

    let p = parse("VIP[./]");
    assert_eq!(p.elements.len(), 4);
    assert_eq!(p.elements[3], Element::Class(vec![b'.', b'/']));

    // Class members are sorted and deduplicated.
    let p = parse("[bAaA]");
    assert_eq!(p.elements[0], Element::Class(vec![b'A', b'a', b'b']));
}

#[test]
fn parse_errors_are_precise() {
    assert_eq!(Pattern::parse(""), Err(PatternError::EmptyPattern));
    assert_eq!(Pattern::parse("   "), Err(PatternError::EmptyPattern));
    assert_eq!(Pattern::parse("^"), Err(PatternError::EmptyPattern));
    assert!(matches!(
        Pattern::parse("[ABC"),
        Err(PatternError::UnclosedClass { .. })
    ));
    assert!(matches!(
        Pattern::parse("[]"),
        Err(PatternError::EmptyClass { .. })
    ));
    assert!(matches!(
        Pattern::parse("SHUN!"),
        Err(PatternError::InvalidChar { ch: '!', .. })
    ));
    // '^' and '$' are only allowed at the edges.
    assert!(matches!(
        Pattern::parse("SH^UN"),
        Err(PatternError::MisplacedAnchor { ch: '^', .. })
    ));
    assert!(matches!(
        Pattern::parse("SH$UN"),
        Err(PatternError::MisplacedAnchor { ch: '$', .. })
    ));
    // Ranges are NOT part of the mty syntax: '-' is an invalid char.
    assert!(matches!(
        Pattern::parse("[a-z]"),
        Err(PatternError::InvalidChar { ch: '-', .. })
    ));
    // A ']' outside a class is an invalid char too.
    assert!(matches!(
        Pattern::parse("AB]"),
        Err(PatternError::InvalidChar { ch: ']', .. })
    ));
}

#[test]
fn parse_target_text_splits_on_whitespace() {
    let pats = parse_target_text("^SHUN VIP\nageruo$  [Aa]BC\n\n^XYZ");
    assert_eq!(pats, vec!["^SHUN", "VIP", "ageruo$", "[Aa]BC", "^XYZ"]);
    assert_eq!(parse_target_text(""), Vec::<String>::new());
}

// ---------------------------------------------------------------------
// Compilation: length, anchors, reachability
// ---------------------------------------------------------------------

#[test]
fn compile_length_and_both_anchor_rules() {
    // Longer than the trip -> error, per scheme.
    let p = parse("^SHUNSHUNSHUNSHUN"); // 16 chars
    assert!(matches!(
        p.compile(SchemeKind::B),
        Err(PatternError::TooLong { len: 16, trip_len: 12 })
    ));
    assert!(matches!(
        p.compile(SchemeKind::A),
        Err(PatternError::TooLong { len: 16, trip_len: 10 })
    ));
    // ^...$ must span the whole trip.
    let p = parse("^SHUN$");
    assert!(matches!(
        p.compile(SchemeKind::B),
        Err(PatternError::BothAnchorsLengthMismatch { .. })
    ));
    let ok = parse("^SHUNbIPDjvYW$").compile(SchemeKind::B).unwrap();
    assert!(ok.matches(b"SHUNbIPDjvYW"));
    assert!(!ok.matches(b"SHUNbIPDjvYX"));
}

#[test]
fn reachability_scheme_a_last_position() {
    // ^SHUN constrains only positions 1-4: reachable in both schemes.
    let a = compile("^SHUN", SchemeKind::A);
    assert!(a.warnings.is_empty());
    let b = compile("^SHUN", SchemeKind::B);
    assert!(b.warnings.is_empty());

    // A 10-char prefix pattern whose last char 'Z' can never occur
    // in position 10 of a scheme A trip -> hard error in A, fine in B.
    let p = parse("^SHUNTRrymZ");
    assert!(matches!(
        p.compile(SchemeKind::A),
        Err(PatternError::UnreachableLastPosition { .. })
    ));
    assert!(p.compile(SchemeKind::B).is_ok());

    // Partial overlap ([IZ]: I is in the 16, Z is not) -> warning.
    let c = Pattern::parse("^SHUNTRrym[IZ]")
        .unwrap()
        .compile(SchemeKind::A)
        .unwrap();
    assert_eq!(c.warnings.len(), 1);

    // A full-length substring pattern is forced to offset 0, so the
    // same last-position rule applies.
    let p = parse("SHUNTRrymZ");
    assert!(matches!(
        p.compile(SchemeKind::A),
        Err(PatternError::UnreachableLastPosition { .. })
    ));
}

#[test]
fn expected_trials_values() {
    // ^SHUN: 64^4 exactly, both schemes (position 10 not involved).
    let b = compile("^SHUN", SchemeKind::B);
    assert!((b.expected_trials() - 16_777_216.0).abs() < 1.0);
    let a = compile("^SHUN", SchemeKind::A);
    assert!((a.expected_trials() - 16_777_216.0).abs() < 1.0);

    // One fixed char at scheme A's last position: 16, not 64.
    let last = compile("ZZZZZZZZZ.", SchemeKind::A);
    // Substring of length 10 in a 10-char trip has exactly 1 offset;
    // expected = 64^9 * 16.
    let want = 64f64.powi(9) * 16.0;
    assert!((last.expected_trials() - want).abs() / want < 1e-9);

    // A 2-char class halves the difficulty of that position.
    let cls = compile("^[Ss]HUN", SchemeKind::B);
    assert!((cls.expected_trials() - 64f64.powi(4) / 2.0).abs() < 1.0);
}

#[test]
fn previews() {
    assert_eq!(compile("^SHUN", SchemeKind::B).preview(), "◆SHUN????????");
    assert_eq!(compile("^SHUN", SchemeKind::A).preview(), "◆SHUN??????");
    assert_eq!(compile("ageruo$", SchemeKind::B).preview(), "◆??????ageruo");
    // Substring patterns are drawn centred (documented convention).
    assert_eq!(compile("SHUN", SchemeKind::B).preview(), "◆????SHUN????");
    // Multi-char classes render as '?', single literals as themselves.
    assert_eq!(compile("^[Ss]HUN", SchemeKind::B).preview(), "◆?HUN????????");
    assert_eq!(compile("^VIP[./]", SchemeKind::A).preview(), "◆VIP???????");
}

// ---------------------------------------------------------------------
// CPU matcher semantics + equivalence with a naive matcher
// ---------------------------------------------------------------------

#[test]
fn matcher_semantics() {
    let sub = compile("SHUN", SchemeKind::B);
    assert!(sub.matches(b"xxSHUNxxxxxx"));
    assert!(sub.matches(b"SHUNxxxxxxxx"));
    assert!(sub.matches(b"xxxxxxxxSHUN"));
    assert!(!sub.matches(b"xxSHUxNxxxxx"));
    // Wrong trip length never matches.
    assert!(!sub.matches(b"SHUN"));

    let pre = compile("^SHUN", SchemeKind::B);
    assert!(pre.matches(b"SHUNbIPDjvYW"));
    assert!(!pre.matches(b"xSHUNbIPDjvY"));

    let suf = compile("jvYW$", SchemeKind::B);
    assert!(suf.matches(b"SHUNbIPDjvYW"));
    assert!(!suf.matches(b"SHUNbIPDjvYx"));

    let cls = compile("^[Ss][Hh]UN", SchemeKind::B);
    assert!(cls.matches(b"sHUNxxxxxxxx"));
    assert!(cls.matches(b"ShUNxxxxxxxx"));
    // 'U' and 'N' are plain literals in the pattern: case matters.
    assert!(!cls.matches(b"sHuNxxxxxxxx"));
    assert!(!cls.matches(b"sHvNxxxxxxxx"));
}

/// Independent naive matcher written directly from the parsed
/// elements (no masks, no offsets() reuse beyond anchor semantics).
fn naive_matches(p: &Pattern, trip: &[u8]) -> bool {
    let n = trip.len();
    let len = p.elements.len();
    if len > n {
        return false;
    }
    let offsets: Vec<usize> = match p.anchor {
        Anchor::Prefix | Anchor::Both => vec![0],
        Anchor::Suffix => vec![n - len],
        Anchor::Substring => (0..=(n - len)).collect(),
    };
    offsets.iter().any(|&off| {
        p.elements.iter().enumerate().all(|(j, e)| {
            let c = trip[off + j];
            match e {
                Element::Single(s) => *s == c,
                Element::Class(cs) => cs.contains(&c),
            }
        })
    })
}

#[test]
fn compiled_matcher_matches_naive_on_random_trips() {
    // Small deterministic PRNG (LCG) — no external crates in tests.
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let alphabet = b"./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let pieces: Vec<&str> = vec![
        "SHUN", "^SHUN", "UN$", "^SHUNbIPDjvYW$", "[Ss]HUN", "A[./]B", "ZZ",
        "^[Aa][Bb]", "jvYW$", "26AEI", "^0000", "[.26]A",
    ];
    for scheme in [SchemeKind::A, SchemeKind::B] {
        let trip_len = scheme.trip_len();
        for src in &pieces {
            let parsed = Pattern::parse(src).unwrap();
            let compiled = match parsed.compile(scheme) {
                Ok(c) => c,
                Err(_) => continue, // e.g. Both-length or reachability
            };
            for _ in 0..400 {
                let mut trip = vec![0u8; trip_len];
                for t in trip.iter_mut() {
                    *t = alphabet[(next() % 64) as usize];
                }
                assert_eq!(
                    compiled.matches(&trip),
                    naive_matches(&parsed, &trip),
                    "pattern {} scheme {:?} trip {}",
                    src,
                    scheme,
                    String::from_utf8_lossy(&trip)
                );
            }
        }
    }
}

#[test]
fn compile_all_and_hash() {
    let srcs = parse_target_text("^SHUN\n[./]VIP");
    let compiled = compile_all(&srcs, SchemeKind::B).unwrap();
    assert_eq!(compiled.len(), 2);
    let h1 = pattern_list_hash(&srcs);
    let h2 = pattern_list_hash(&vec!["^SHUN".to_string(), "[./]VIP".to_string()]);
    assert_eq!(h1, h2);
    // Order matters.
    let h3 = pattern_list_hash(&vec!["[./]VIP".to_string(), "^SHUN".to_string()]);
    assert_ne!(h1, h3);
    // A bad pattern anywhere fails the whole list.
    assert!(compile_all(&parse_target_text("^SHUN [ABC"), SchemeKind::B).is_err());
}
