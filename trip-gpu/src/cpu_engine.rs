//! Native CPU search backend (Phase 6): the third implementation
//! of the session [`ChunkBackend`] trait, next to the OpenCL
//! kernels. It exists for the machines whose GPUs cannot run the
//! kernels usefully (Mint notebook / muse-node, Phase 5) — and it
//! never touches OpenCL: selecting this engine constructs no
//! [`crate::Gpu`].
//!
//! - Scheme A (10-digit DES): bitsliced DES with the
//!   division-free [`KeyOdometer`] key walk and per-candidate
//!   salts from the reference `scheme_a_salt`. Two batch widths
//!   exist (Phase 7): the Phase 6 scalar batch
//!   ([`trip_core::des_bitslice`], 64 candidates) and the
//!   SIMD-wide batch ([`trip_core::des_bitslice_simd`], 256
//!   candidates on AVX2 / 128 on NEON), selected by [`AMode`] —
//!   environment `TRIP_CPU_A=scalar|simd` wins; the platform
//!   default is SIMD on AVX2 x86_64 but scalar on aarch64,
//!   where the NEON path measured slower (see
//!   [`platform_default_a_mode`]). Phase 8 adds the fused
//!   batch path ([`trip_core::des_search`]): key planes are
//!   synthesised from the counter digits, the (batch-uniform)
//!   salt is folded into the E wiring, and a plane-form
//!   pattern prefilter skips extraction for lanes that cannot
//!   match. Batches straddling a salt boundary — and every
//!   batch when `TRIP_CPU_A_LEGACY=1` — use the Phase 6/7
//!   byte-key path above; both paths are gated to identical
//!   hit lists. The prefilter itself can be bypassed with
//!   `TRIP_CPU_A_PREFILTER=0` (Phase 21 ablation toggle, kept
//!   for measurement like `TRIP_CPU_A_LEGACY`): the fused path
//!   then extracts and fully matches every lane. The default
//!   (variable unset or any other value) is prefilter on, so
//!   search behaviour is unchanged unless the variable is set
//!   deliberately.
//! - Scheme B (12-digit SHA-1): two paths, selected by
//!   [`BMode`] (environment `TRIP_CPU_B=shani|simd` wins; the
//!   platform default is SIMD on AVX2 x86_64, the crate path
//!   elsewhere). `Shani` is the Phase 6 path: the `sha1` crate
//!   (with its `asm` hardware path enabled on non-Windows
//!   targets — see trip-core's Cargo.toml), one digest per
//!   candidate. `Simd` is Phase 14: the multi-buffer AVX2
//!   SHA-1 ([`trip_core::sha1_simd`]), 8 candidates per batch,
//!   gated by a >= 1M-key agreement harness against the crate
//!   path (`test-sha1-simd`). Either way the trip is built
//!   directly from the first 9 digest bytes (the first 12
//!   Base64 chars depend on nothing else).
//!
//! Both paths match candidates with the same compiled-pattern
//! CPU matcher the session uses for verification
//! ([`CompiledPattern::matches`]), and hits are returned in the
//! `(counter, pattern index)` form the session records (and then
//! re-verifies through `trip_core::generate`, like GPU hits).
//!
//! Phase 22: scheme B candidates reach that matcher through
//! [`PatternMatcher`], which — for 4+ patterns — first narrows
//! the candidate pattern set with the [`PatternIndex`]
//! per-position filter (Phase 21 measured the plain linear scan
//! at ~3.9 ns per pattern per candidate: at 16 patterns it was
//! ~68% of the engine's cost). The hit lists are unchanged,
//! element for element. Scheme A matching is untouched: its
//! fused path already prefilters in plane form.
//!
//! Parallelism: a chunk is split into `threads` contiguous
//! subranges, one `std::thread` each (scoped threads; no
//! work-stealing — the per-counter cost is uniform, so static
//! partitioning is balanced). Hit order across subranges is
//! range-ordered; the session sorts before recording anyway.

use crate::session::ChunkBackend;
use crate::FlatPatterns;
use sha1::{Digest, Sha1};
use std::time::{Duration, Instant};
use trip_core::des_bitslice::crypt_batch_64;
use trip_core::des_bitslice_simd::{crypt_batch_simd, simd_usable, SIMD_LANES};
use trip_core::des_search::{fused_search_64, fused_search_simd, Prefilter};
use trip_core::des_search_sjis::{sjis_fused_search_64, sjis_fused_search_simd};
use trip_core::keymap::{KeyOdometer, CHARSET};
use trip_core::keyspace::{KeySpace, ShapeOdometer, SjisSpace};
use trip_core::pattern::{
    compile_all, Anchor, CompiledPattern, SchemeKind, MAX_PATTERNS, TRIP_ALPHABET,
};
use trip_core::scheme_a_salt;

type BoxErr = Box<dyn std::error::Error>;

/// Which DES batch implementation the CPU engine's scheme A
/// path uses (Phase 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AMode {
    /// Phase 6 scalar bitslice: 64 candidates per batch.
    Scalar,
    /// SIMD-wide bitslice: 256 candidates per batch (AVX2) or
    /// 128 (NEON). Only in effect where [`simd_usable`] holds;
    /// requesting it elsewhere degrades to `Scalar`.
    Simd,
}

impl AMode {
    /// Short label for logs and bench output.
    pub fn label(&self) -> String {
        match self {
            AMode::Scalar => "scalar".to_string(),
            AMode::Simd => format!("simd{}", SIMD_LANES),
        }
    }

    /// Default resolution: the `TRIP_CPU_A` environment variable
    /// (`scalar` / `simd`) wins; otherwise the per-platform
    /// default below.
    pub fn resolved() -> AMode {
        match std::env::var("TRIP_CPU_A").ok().as_deref() {
            Some("scalar") => return AMode::Scalar,
            Some("simd") if simd_usable() => return AMode::Simd,
            Some("simd") => return AMode::Scalar,
            _ => {}
        }
        platform_default_a_mode()
    }
}

/// Per-platform default DES batch, from the Phase 7
/// measurements (see `hidden_files/phase7-log.md`):
///
/// - x86_64 with AVX2: SIMD — 3.17M vs 1.67M trips/s (Mint,
///   2 threads, AVX2 build), a clear ~1.9-2.3x win.
/// - aarch64: **scalar**, deliberately. The NEON path is
///   correct (it passes every gate) but MEASURED SLOWER than
///   scalar on the Cortex-A55 (0.34M vs 0.38-0.43M trips/s,
///   4 threads, two bench runs): the A55's NEON datapath is
///   64 bits wide, so 128-bit NEON ops are double-pumped and
///   cost the same cycles per candidate as scalar u64 ops,
///   while the wider batch's transposition overhead is pure
///   loss. `TRIP_CPU_A=simd` still selects it explicitly.
/// - Anything else: scalar.
fn platform_default_a_mode() -> AMode {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_usable() {
            return AMode::Simd;
        }
    }
    AMode::Scalar
}

/// The CPU search backend. `threads` is the worker count used for
/// every chunk search; `a_mode` selects the scheme A DES batch.
/// `fused` enables the Phase 8 fused scheme A path
/// ([`trip_core::des_search`]); it defaults on and is disabled
/// by `TRIP_CPU_A_LEGACY=1` (kept for ablation measurement and
/// as a kill switch). `prefilter` enables the Phase 8 plane-form
/// pattern prefilter on the fused scheme A path; it defaults on
/// and is disabled by `TRIP_CPU_A_PREFILTER=0` (Phase 21
/// ablation toggle, measurement only — hit lists are identical
/// either way, since the prefilter only ever skips lanes that
/// cannot match). `b_match_index` enables the Phase 22 indexed
/// scheme B pattern matcher ([`PatternMatcher`]); it defaults
/// on and is disabled by `TRIP_CPU_B_MATCH=linear` (kill switch
/// / ablation — hit lists are identical either way, since the
/// index only ever skips patterns that cannot match, and small
/// pattern counts use the linear scan regardless). `affinity`
/// holds the Phase 12-1-lite worker pinning (see
/// [`physical_core_representatives`]): when the thread count
/// equals the physical core count, each worker is pinned to
/// one physical core; otherwise `None` (the Phase 12-0 sweep
/// found pinning useless at other counts).
pub struct CpuEngine {
    threads: usize,
    a_mode: AMode,
    b_mode: BMode,
    fused: bool,
    prefilter: bool,
    b_match_index: bool,
    affinity: Option<Vec<usize>>,
}

impl CpuEngine {
    pub fn new(threads: usize) -> CpuEngine {
        CpuEngine::with_a_mode(threads, AMode::resolved())
    }

    pub fn with_a_mode(threads: usize, a_mode: AMode) -> CpuEngine {
        CpuEngine::with_modes(threads, a_mode, BMode::resolved())
    }

    pub fn with_b_mode(threads: usize, b_mode: BMode) -> CpuEngine {
        CpuEngine::with_modes(threads, AMode::resolved(), b_mode)
    }

    pub fn with_modes(threads: usize, a_mode: AMode, b_mode: BMode) -> CpuEngine {
        // A Simd request on a machine without the CPU feature
        // degrades to Scalar rather than failing.
        let a_mode = match a_mode {
            AMode::Simd if !simd_usable() => AMode::Scalar,
            m => m,
        };
        let b_mode = match b_mode {
            BMode::Simd if !trip_core::sha1_simd::sha1_simd_usable() => BMode::Shani,
            m => m,
        };
        let threads = threads.max(1);
        let affinity = physical_core_representatives().filter(|reps| reps.len() == threads);
        CpuEngine {
            threads,
            a_mode,
            b_mode,
            fused: std::env::var("TRIP_CPU_A_LEGACY").ok().as_deref() != Some("1"),
            prefilter: std::env::var("TRIP_CPU_A_PREFILTER").ok().as_deref() != Some("0"),
            b_match_index: std::env::var("TRIP_CPU_B_MATCH").ok().as_deref() != Some("linear"),
            affinity,
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn a_mode(&self) -> AMode {
        self.a_mode
    }

    pub fn b_mode(&self) -> BMode {
        self.b_mode
    }

    /// Whether the scheme A fused-path pattern prefilter is in
    /// effect for this engine (Phase 21: disabled only via
    /// `TRIP_CPU_A_PREFILTER=0` at construction time).
    pub fn prefilter_enabled(&self) -> bool {
        self.prefilter
    }

    /// Whether the Phase 22 indexed scheme B pattern matcher is
    /// in effect for this engine (disabled only via
    /// `TRIP_CPU_B_MATCH=linear` at construction time; pattern
    /// counts below 4 use the linear scan regardless — see
    /// [`PatternMatcher`]).
    pub fn b_match_index_enabled(&self) -> bool {
        self.b_match_index
    }

    /// The logical CPUs the workers are pinned to (one per
    /// physical core), when pinning is active for this engine.
    pub fn affinity(&self) -> Option<&[usize]> {
        self.affinity.as_deref()
    }
}

/// Default worker count: the machine's PHYSICAL core count
/// (2 on the Mint notebook, 4 on muse-node, 8 on ykdesk's
/// 5700X), falling back to `available_parallelism` (logical
/// count) where the physical count cannot be determined. On
/// Linux the physical count is read from /proc/cpuinfo
/// ("cpu cores" × distinct physical ids, x86 style); ARM
/// cpuinfo has neither field, and there the logical count IS
/// the physical count. On Windows it comes from
/// `GetLogicalProcessorInformationEx` (Phase 12-1-lite; before
/// that, Windows fell back to the logical count, which also
/// collapsed `bench_cpu`'s thread sweep to a single entry).
pub fn default_threads() -> usize {
    if let Some(n) = physical_core_count() {
        return n.max(1);
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Physical core count where the platform exposes it.
pub fn physical_core_count() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        linux_physical_cores()
    }
    #[cfg(target_os = "windows")]
    {
        windows_topology().map(|t| t.cores)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// One logical CPU per physical core (the first SMT sibling of
/// each core), sorted — the pinning targets for the
/// Phase 12-1-lite conditional affinity. `None` where the
/// topology cannot be determined, or (Windows) where the
/// cores span multiple processor groups: `SetThreadAffinityMask`
/// can only pin inside the thread's own group, so multi-group
/// machines are left to the scheduler. Linux: parsed from
/// /proc/cpuinfo ("physical id" + "core id" per processor);
/// ARM cpuinfo lacks those fields and yields `None`.
pub fn physical_core_representatives() -> Option<Vec<usize>> {
    #[cfg(target_os = "linux")]
    {
        linux_core_representatives()
    }
    #[cfg(target_os = "windows")]
    {
        windows_topology().and_then(|t| t.representatives)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Pin the calling thread to logical CPU `cpu` (best effort;
/// failures are ignored — pinning is an optimisation, never a
/// correctness requirement).
#[cfg(target_os = "windows")]
fn pin_current_thread(cpu: usize) {
    if cpu >= 64 {
        return;
    }
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }
    // SAFETY: GetCurrentThread's pseudo-handle is valid for
    // SetThreadAffinityMask; the mask is a single bit inside
    // group 0 (representatives are only produced then).
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
}

/// Pin the calling thread to logical CPU `cpu` (Linux version).
#[cfg(target_os = "linux")]
fn pin_current_thread(cpu: usize) {
    #[repr(C)]
    struct CpuSet {
        bits: [u64; 16],
    }
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, set: *const CpuSet) -> i32;
    }
    let mut set = CpuSet { bits: [0; 16] };
    set.bits[cpu / 64] |= 1u64 << (cpu % 64);
    // SAFETY: `set` is a valid 128-byte cpu_set_t for the
    // duration of the call; pid 0 = the calling thread.
    unsafe {
        sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set);
    }
}

/// Pin the calling thread (no-op platform stub).
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn pin_current_thread(_cpu: usize) {}

#[cfg(target_os = "windows")]
struct WindowsTopology {
    cores: usize,
    representatives: Option<Vec<usize>>,
}

/// Physical-core topology from
/// `GetLogicalProcessorInformationEx(RelationProcessorCore)`,
/// parsed out of the raw byte buffer (the returned structures
/// are variable-length, so field offsets are read manually:
/// entry = Relationship u32 @0, Size u32 @4, then
/// PROCESSOR_RELATIONSHIP { Flags @8, EfficiencyClass @9,
/// Reserved[20] @10, GroupCount u16 @30, GroupMask @32 },
/// GROUP_AFFINITY { Mask u64 @0, Group u16 @8, size 16 }).
#[cfg(target_os = "windows")]
fn windows_topology() -> Option<WindowsTopology> {
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    // SAFETY: the two-call sizing idiom from the API docs; the
    // buffer is only read within the length the second call
    // reports, and every field read is bounds-checked below.
    unsafe {
        let mut len: u32 = 0;
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            std::ptr::null_mut(),
            &mut len,
        );
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        if GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            buf.as_mut_ptr(),
            &mut len,
        ) == 0
        {
            return None;
        }
        let total = (len as usize).min(buf.len());
        let rd16 = |o: usize| -> Option<u16> {
            buf.get(o..o + 2)
                .map(|s| u16::from_ne_bytes(s.try_into().unwrap()))
        };
        let rd32 = |o: usize| -> Option<u32> {
            buf.get(o..o + 4)
                .map(|s| u32::from_ne_bytes(s.try_into().unwrap()))
        };
        let rd64 = |o: usize| -> Option<u64> {
            buf.get(o..o + 8)
                .map(|s| u64::from_ne_bytes(s.try_into().unwrap()))
        };
        let mut cores = 0usize;
        let mut reps: Vec<(u16, usize)> = Vec::new();
        let mut off = 0usize;
        while off + 8 <= total {
            let rel = rd32(off)?;
            let size = rd32(off + 4)? as usize;
            if size < 8 || off + size > total {
                break;
            }
            if rel == RELATION_PROCESSOR_CORE {
                cores += 1;
                let group_count = rd16(off + 30).unwrap_or(0) as usize;
                for g in 0..group_count {
                    let e = off + 32 + g * 16;
                    let mask = rd64(e).unwrap_or(0);
                    let group = rd16(e + 8).unwrap_or(0);
                    if mask != 0 {
                        reps.push((group, mask.trailing_zeros() as usize));
                    }
                }
            }
            off += size;
        }
        if cores == 0 {
            return None;
        }
        // Representatives are usable for pinning only when
        // every core sits in processor group 0.
        let representatives = if reps.len() == cores && reps.iter().all(|&(g, _)| g == 0) {
            let mut v: Vec<usize> = reps.iter().map(|&(_, b)| b).collect();
            v.sort_unstable();
            v.dedup();
            if v.len() == cores {
                Some(v)
            } else {
                None
            }
        } else {
            None
        };
        Some(WindowsTopology {
            cores,
            representatives,
        })
    }
}

#[cfg(target_os = "linux")]
fn linux_core_representatives() -> Option<Vec<usize>> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    // (physical id, core id) -> lowest processor number.
    let mut map: std::collections::BTreeMap<(String, String), usize> =
        std::collections::BTreeMap::new();
    for block in text.split("\n\n") {
        let (mut proc, mut phys, mut core) = (None, None, None);
        for line in block.lines() {
            let mut parts = line.splitn(2, ':');
            let (Some(key), Some(value)) = (parts.next(), parts.next()) else {
                continue;
            };
            match key.trim() {
                "processor" => proc = value.trim().parse().ok(),
                "physical id" => phys = Some(value.trim().to_string()),
                "core id" => core = Some(value.trim().to_string()),
                _ => {}
            }
        }
        match (proc, phys, core) {
            (Some(p), Some(ph), Some(c)) => {
                let e = map.entry((ph, c)).or_insert(p);
                *e = (*e).min(p);
            }
            (None, None, None) => continue, // trailing empty block
            _ => return None,               // partial topology: give up
        }
    }
    if map.is_empty() {
        return None;
    }
    let mut v: Vec<usize> = map.into_values().collect();
    v.sort_unstable();
    Some(v)
}

#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut cores_per_package: Option<usize> = None;
    let mut packages = std::collections::HashSet::new();
    for line in text.lines() {
        // Note: no `?` in this loop — cpuinfo contains lines
        // without a ':' (blank separators), which must be skipped,
        // not treated as failure.
        let mut parts = line.splitn(2, ':');
        let (Some(key), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        match key.trim() {
            "cpu cores" => cores_per_package = value.trim().parse().ok(),
            "physical id" => {
                packages.insert(value.trim().to_string());
            }
            _ => {}
        }
    }
    match (cores_per_package, packages.len()) {
        (Some(c), n) if n > 0 => Some(c * n),
        _ => None,
    }
}

const B64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// The 12 trip chars from a SHA-1 digest's first 9 bytes
/// (12 Base64 chars x 6 bits = 72 bits): Base64, `+` -> `.`.
fn trip_from_digest(digest: &[u8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    // 12 Base64 chars = 3 groups of (3 bytes -> 4 chars).
    for g in 0..3 {
        let v = ((digest[3 * g] as u32) << 16)
            | ((digest[3 * g + 1] as u32) << 8)
            | digest[3 * g + 2] as u32;
        for (m, shift) in [18, 12, 6, 0].iter().enumerate() {
            let c = B64_ALPHABET[((v >> shift) & 63) as usize];
            out[4 * g + m] = if c == b'+' { b'.' } else { c };
        }
    }
    out
}

/// Scheme B trip bytes for one key: SHA-1 over the key, Base64 of
/// the raw digest, first 12 chars, `+` -> `.` — exactly
/// `trip_core::trip_sha1::trip_sha1`, but allocation-free and
/// reading only the first 9 digest bytes. This is the Phase 14
/// correctness oracle for the multi-buffer path.
fn trip_b_bytes(key: &[u8]) -> [u8; 12] {
    trip_from_digest(&Sha1::digest(key))
}

/// The 12 trip chars from the SHA-1 state words directly
/// (Phase 17): the trip depends only on the digest's first 9
/// bytes, which are h0 (4 bytes), h1 (4 bytes) and the top
/// byte of h2. Equal to [`trip_from_digest`] of the assembled
/// digest by construction — the first 9 bytes are identical —
/// and the agreement is pinned by the Phase 17 harness
/// (`test-sha1-simd` checks the fused batch against
/// [`trip_b_bytes`] on >= 1M keys).
fn trip_from_words(h0: u32, h1: u32, h2: u32) -> [u8; 12] {
    let mut d = [0u8; 9];
    d[0..4].copy_from_slice(&h0.to_be_bytes());
    d[4..8].copy_from_slice(&h1.to_be_bytes());
    d[8] = (h2 >> 24) as u8;
    trip_from_digest(&d)
}

/// Trips of 8 twelve-byte keys via the Phase 17 fused path:
/// the caller supplies the keys as big-endian message words
/// (synthesised from its odometers), the multi-buffer core
/// runs on the words, and trips are extracted from the state
/// words — no key bytes, padded block or digest byte array is
/// ever materialised. `None` exactly when the SIMD path is
/// unusable; the caller then falls back per key.
fn trip_b_batch8_words12(w0: &[u32; 8], w1: &[u32; 8], w2: &[u32; 8]) -> Option<[[u8; 12]; 8]> {
    let h = trip_core::sha1_simd::sha1_state_8_words12(w0, w1, w2)?;
    let c0 = h[0].to_array();
    let c1 = h[1].to_array();
    let c2 = h[2].to_array();
    let mut out = [[0u8; 12]; 8];
    for l in 0..8 {
        out[l] = trip_from_words(c0[l], c1[l], c2[l]);
    }
    Some(out)
}

/// Trips of 8 keys via the multi-buffer SIMD SHA-1
/// ([`trip_core::sha1_simd`], Phase 14). `None` when the SIMD
/// path is unusable here or a key exceeds its 55-byte
/// single-block scope; the caller then uses [`trip_b_bytes`]
/// per key.
fn trip_b_batch8(keys: &[&[u8]; 8]) -> Option<[[u8; 12]; 8]> {
    let digests = trip_core::sha1_simd::sha1_multi_8(keys)?;
    let mut out = [[0u8; 12]; 8];
    for (lane, d) in digests.iter().enumerate() {
        out[lane] = trip_from_digest(d);
    }
    Some(out)
}

/// Which SHA-1 implementation the CPU engine's scheme B path
/// uses (Phase 14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BMode {
    /// The `sha1` crate per key (single-stream; SHA-NI where
    /// the crate uses it). The pre-Phase 14 path and the
    /// permanent fallback.
    Shani,
    /// Multi-buffer AVX2 SHA-1, 8 keys per batch
    /// ([`trip_core::sha1_simd`]). Only in effect where
    /// [`trip_core::sha1_simd::sha1_simd_usable`] holds;
    /// requesting it elsewhere degrades to `Shani`.
    Simd,
}

impl BMode {
    /// Short label for logs and bench output.
    pub fn label(&self) -> String {
        match self {
            BMode::Shani => "shani".to_string(),
            BMode::Simd => "simd8".to_string(),
        }
    }

    /// Default resolution: the `TRIP_CPU_B` environment
    /// variable (`shani` / `simd`) wins; otherwise SIMD where
    /// usable (the Phase 14 measurements put it far ahead on
    /// AVX2 machines), the crate path elsewhere. muse-node
    /// (aarch64) has no SIMD path and always lands on `Shani`.
    pub fn resolved() -> BMode {
        match std::env::var("TRIP_CPU_B").ok().as_deref() {
            Some("shani") => return BMode::Shani,
            Some("simd") if trip_core::sha1_simd::sha1_simd_usable() => return BMode::Simd,
            Some("simd") => return BMode::Shani,
            _ => {}
        }
        if trip_core::sha1_simd::sha1_simd_usable() {
            BMode::Simd
        } else {
            BMode::Shani
        }
    }
}

/// Byte -> index in [`TRIP_ALPHABET`]; `u8::MAX` for bytes
/// outside the trip alphabet. Trips produced by the scheme B
/// generators are alphabet bytes by construction (Base64 with
/// `+` -> `.`); the MAX case only guards the indexed matcher
/// against foreign input.
const TRIP_CHAR_IDX: [u8; 256] = {
    let mut t = [u8::MAX; 256];
    let mut i = 0usize;
    while i < 64 {
        t[TRIP_ALPHABET[i] as usize] = i as u8;
        i += 1;
    }
    t
};

/// Phase 22 pattern index for the scheme B CPU matcher: a
/// per-position candidate filter over the compiled pattern
/// set — the materialised-trip analogue of scheme A's
/// plane-form [`Prefilter`].
///
/// Each ANCHORED pattern (prefix / suffix / both) has exactly
/// one legal placement, so every one of its elements sits at a
/// known trip position. The pattern is registered at its most
/// selective element (smallest allowed-set popcount; ties go
/// to the lowest position): for that trip position, bucket
/// `buckets[c]` holds the bitmask of registered patterns whose
/// element there allows alphabet character `c`. A candidate
/// trip can match a registered pattern only if the pattern's
/// bit is set in the bucket for the trip's actual character at
/// that position — the contrapositive is what makes skipping
/// exact. SUBSTRING patterns have no fixed placement; they go
/// to the residual mask and are always fully checked.
///
/// Per candidate the matcher ORs the buckets of the active
/// probe positions (plus the residual mask) into a candidate
/// bitmask and runs the full [`CompiledPattern::matches`] only
/// on those patterns, in ascending pattern order — so the
/// emitted hit list is identical to the linear scan's, element
/// for element.
struct PatternIndex {
    /// (trip position, per-character pattern bitmasks) for each
    /// position that has at least one registration.
    probes: Vec<(usize, [u16; 64])>,
    /// Substring patterns: always fully checked.
    residual: u16,
    /// Bitmask of every pattern (the foreign-byte fallback).
    all: u16,
}

impl PatternIndex {
    /// Build the index, or `None` when no pattern is anchored
    /// (an all-substring set gains nothing over the linear
    /// scan). Callers guarantee `compiled.len() <= MAX_PATTERNS`
    /// (pattern indices must fit the u16 bitmasks).
    fn build(compiled: &[CompiledPattern]) -> Option<PatternIndex> {
        let trip_len = compiled.first()?.trip_len;
        let mut probes: Vec<(usize, [u16; 64])> = Vec::new();
        let mut residual = 0u16;
        let mut anchored = 0usize;
        for (pi, pat) in compiled.iter().enumerate() {
            let bit = 1u16 << pi;
            let base = match pat.anchor {
                Anchor::Prefix | Anchor::Both => 0,
                Anchor::Suffix => trip_len - pat.len(),
                Anchor::Substring => {
                    residual |= bit;
                    continue;
                }
            };
            anchored += 1;
            // Most selective element; `min_by_key` returns the
            // FIRST minimum, so ties go to the lowest position.
            let (j, &mask) = pat
                .masks
                .iter()
                .enumerate()
                .min_by_key(|(_, m)| m.count_ones())
                .expect("compiled patterns have at least one element");
            let pos = base + j;
            let slot = match probes.iter_mut().find(|(p, _)| *p == pos) {
                Some((_, b)) => b,
                None => {
                    probes.push((pos, [0u16; 64]));
                    &mut probes.last_mut().expect("just pushed").1
                }
            };
            let mut m = mask;
            while m != 0 {
                let c = m.trailing_zeros();
                m &= m - 1;
                slot[c as usize] |= bit;
            }
        }
        if anchored == 0 {
            return None;
        }
        let all = if compiled.len() >= 16 {
            u16::MAX
        } else {
            (1u16 << compiled.len()) - 1
        };
        Some(PatternIndex {
            probes,
            residual,
            all,
        })
    }
}

/// The scheme B per-candidate matcher (Phase 22): wraps the
/// compiled pattern set with an optional [`PatternIndex`] and
/// is constructed once per range call. The index is used only
/// for `4..=MAX_PATTERNS` patterns (and only when the engine's
/// `TRIP_CPU_B_MATCH=linear` kill switch is unset): below 4
/// patterns the linear scan's cost is already at the floor the
/// Phase 21 profile measured (3.9 ns at P=1, ~11% of the
/// engine), and the index's probe overhead cannot beat it —
/// keeping small counts on the proven path also keeps the P=1
/// rate bit-for-bit the pre-Phase 22 code path.
struct PatternMatcher<'a> {
    compiled: &'a [CompiledPattern],
    index: Option<PatternIndex>,
}

impl<'a> PatternMatcher<'a> {
    fn new(compiled: &'a [CompiledPattern], index_enabled: bool) -> PatternMatcher<'a> {
        let index = if index_enabled && (4..=MAX_PATTERNS).contains(&compiled.len()) {
            PatternIndex::build(compiled)
        } else {
            None
        };
        PatternMatcher { compiled, index }
    }

    /// Match one computed trip against the pattern set,
    /// recording `(counter, pattern index)` hits — the exact
    /// output of the pre-Phase 22 linear scan (`match_trip`).
    /// The range functions call this only when an index is in
    /// effect (the no-index case dispatches to the free
    /// `match_trip` instead — see its doc for why), so the
    /// `None` arm below is just belt-and-braces.
    #[inline(always)]
    fn match_into(&self, hits: &mut Vec<(u64, u32)>, counter: u64, trip: &[u8; 12]) {
        match &self.index {
            None => self.match_linear(hits, counter, trip),
            Some(ix) => self.match_indexed(hits, counter, trip, ix),
        }
    }

    /// The pre-Phase 22 linear scan (same body as the free
    /// [`match_trip`]).
    #[inline(always)]
    fn match_linear(&self, hits: &mut Vec<(u64, u32)>, counter: u64, trip: &[u8; 12]) {
        for (pi, pat) in self.compiled.iter().enumerate() {
            if pat.matches(trip) {
                hits.push((counter, pi as u32));
            }
        }
    }

    /// The indexed path: narrow the candidate set through the
    /// probe buckets, then fully match the survivors in
    /// ascending pattern order (see [`PatternIndex`]).
    #[inline(always)]
    fn match_indexed(
        &self,
        hits: &mut Vec<(u64, u32)>,
        counter: u64,
        trip: &[u8; 12],
        ix: &PatternIndex,
    ) {
        let mut cand = ix.residual;
        for (pos, buckets) in &ix.probes {
            match TRIP_CHAR_IDX[trip[*pos] as usize] {
                u8::MAX => {
                    // A byte outside the trip alphabet
                    // (impossible for generated trips):
                    // probe semantics do not apply —
                    // check every pattern.
                    cand = ix.all;
                    break;
                }
                c => cand |= buckets[c as usize],
            }
        }
        let mut m = cand;
        while m != 0 {
            let pi = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.compiled[pi].matches(trip) {
                hits.push((counter, pi as u32));
            }
        }
    }
}

/// Match one computed trip against the pattern set, recording
/// `(counter, pattern index)` hits. This is the pre-Phase 22
/// linear scan, kept verbatim: the Phase 22 range functions
/// dispatch to it whenever no pattern index is in effect, so
/// the small-pattern path keeps its exact pre-Phase 22 code
/// shape (routing it through [`PatternMatcher::match_into`]'s
/// two-branch method instead measured ~4% slower at P=1 in the
/// Phase 22 ABBA comparison, even with `#[inline(always)]`).
fn match_trip(
    hits: &mut Vec<(u64, u32)>,
    counter: u64,
    trip: &[u8; 12],
    compiled: &[CompiledPattern],
) {
    for (pi, pat) in compiled.iter().enumerate() {
        if pat.matches(trip) {
            hits.push((counter, pi as u32));
        }
    }
}

fn search_b_range(
    start: u64,
    n: usize,
    key_len: usize,
    compiled: &[CompiledPattern],
    mode: BMode,
    match_index: bool,
) -> Vec<(u64, u32)> {
    // Phase 22 dispatch (see `match_trip`): two instantiations
    // of the generic body, one per matcher kind.
    let matcher = PatternMatcher::new(compiled, match_index);
    if matcher.index.is_some() {
        search_b_range_impl(start, n, key_len, mode, |hits, counter, trip| {
            matcher.match_into(hits, counter, trip)
        })
    } else {
        search_b_range_impl(start, n, key_len, mode, |hits, counter, trip| {
            match_trip(hits, counter, trip, compiled)
        })
    }
}

fn search_b_range_impl<M>(
    start: u64,
    n: usize,
    key_len: usize,
    mode: BMode,
    mut match_one: M,
) -> Vec<(u64, u32)>
where
    M: FnMut(&mut Vec<(u64, u32)>, u64, &[u8; 12]),
{
    let mut hits = Vec::new();
    let mut odo = KeyOdometer::new(CHARSET, key_len);
    odo.seek(start);
    // Phase 14: in Simd mode, hash 8 keys per multi-buffer
    // batch. Tail lanes are padded with the last real key and
    // never matched (the DES SIMD tail rule), so the counter
    // accounting stays exact. Keys longer than the
    // multi-buffer scope (55 bytes) always take the per-key
    // path, as does the whole range in Shani mode.
    let batched = mode == BMode::Simd && key_len <= 55;
    // Phase 17 fused path: 12-byte keys (every production
    // scheme B space) skip key materialisation entirely — the
    // odometer hands over message words, the core consumes
    // them, trips come out of the state words.
    let fused12 = mode == BMode::Simd && key_len == 12;
    let mut keybuf = [[0u8; 55]; 8];
    let mut done = 0usize;
    while done < n {
        let batch = (n - done).min(8);
        if fused12 {
            let (mut w0, mut w1, mut w2) = ([0u32; 8], [0u32; 8], [0u32; 8]);
            for l in 0..8 {
                if l < batch {
                    let (a, b, c) = odo.words12().expect("12-digit odometer");
                    w0[l] = a;
                    w1[l] = b;
                    w2[l] = c;
                    odo.increment();
                } else {
                    w0[l] = w0[batch - 1];
                    w1[l] = w1[batch - 1];
                    w2[l] = w2[batch - 1];
                }
            }
            match trip_b_batch8_words12(&w0, &w1, &w2) {
                Some(trips) => {
                    for l in 0..batch {
                        match_one(&mut hits, start + (done + l) as u64, &trips[l]);
                    }
                }
                None => {
                    // SIMD declined (forced Simd mode on a
                    // non-AVX2 machine): rebuild the keys from
                    // their words and redo the batch per key.
                    for l in 0..batch {
                        let mut kb = [0u8; 12];
                        kb[0..4].copy_from_slice(&w0[l].to_be_bytes());
                        kb[4..8].copy_from_slice(&w1[l].to_be_bytes());
                        kb[8..12].copy_from_slice(&w2[l].to_be_bytes());
                        let trip = trip_b_bytes(&kb);
                        match_one(&mut hits, start + (done + l) as u64, &trip);
                    }
                }
            }
        } else if batched {
            for l in 0..8 {
                if l < batch {
                    keybuf[l][..key_len].copy_from_slice(odo.key());
                    odo.increment();
                } else {
                    keybuf[l] = keybuf[batch - 1];
                }
            }
            let refs: [&[u8]; 8] = std::array::from_fn(|l| &keybuf[l][..key_len]);
            match trip_b_batch8(&refs) {
                Some(trips) => {
                    for l in 0..batch {
                        match_one(&mut hits, start + (done + l) as u64, &trips[l]);
                    }
                }
                None => {
                    // The SIMD path declined mid-run (not
                    // expected after the mode's usable check,
                    // but stay correct): redo this batch per
                    // key from the buffered keys.
                    for l in 0..batch {
                        let trip = trip_b_bytes(&keybuf[l][..key_len]);
                        match_one(&mut hits, start + (done + l) as u64, &trip);
                    }
                }
            }
        } else {
            for i in 0..batch {
                let trip = trip_b_bytes(odo.key());
                match_one(&mut hits, start + (done + i) as u64, &trip);
                odo.increment();
            }
        }
        done += batch;
    }
    hits
}

/// Run one filled batch of keys/salts through the DES batch
/// selected by `mode`. `keys.len()` is the mode's batch width
/// (64 for scalar, [`SIMD_LANES`] for SIMD); if a SIMD call
/// unexpectedly declines (feature check raced), the filled
/// buffer is processed in scalar 64-lane chunks instead — the
/// results are identical either way.
fn crypt_a_batch(mode: AMode, keys: &[[u8; 8]], salts: &[[u8; 2]]) -> Vec<[u8; 11]> {
    debug_assert_eq!(keys.len(), salts.len());
    debug_assert_eq!(keys.len() % 64, 0);
    if mode == AMode::Simd {
        if let Some(v) = crypt_batch_simd(keys, salts) {
            return v;
        }
    }
    let mut out = Vec::with_capacity(keys.len());
    for (kc, sc) in keys.chunks(64).zip(salts.chunks(64)) {
        let mut k = [[0u8; 8]; 64];
        let mut s = [[0u8; 2]; 64];
        k.copy_from_slice(kc);
        s.copy_from_slice(sc);
        out.extend_from_slice(&crypt_batch_64(&k, &s));
    }
    out
}

fn search_a_range(
    start: u64,
    n: usize,
    compiled: &[CompiledPattern],
    mode: AMode,
    fused: bool,
    prefilter: Option<&Prefilter>,
) -> Vec<(u64, u32)> {
    let mut hits = Vec::new();
    let mut odo = KeyOdometer::new(CHARSET, 8);
    odo.seek(start);
    let batch_max = match mode {
        AMode::Scalar => 64,
        AMode::Simd => SIMD_LANES.max(64),
    };
    let mut keys = vec![[0u8; 8]; batch_max];
    let mut salts = vec![[0u8; 2]; batch_max];
    let mut done = 0usize;
    while done < n {
        let batch = (n - done).min(batch_max);
        let batch_start = start + done as u64;
        // Phase 8 fused path: digit key planes + uniform-salt
        // wiring + prefilter, no byte keys at all. Declines
        // (None) only when the batch straddles a salt
        // boundary; the byte-key path below then handles this
        // batch (its odometer is re-seeked, since fused
        // batches never advanced it).
        if fused {
            let fused_hits = match mode {
                AMode::Scalar => fused_search_64(batch_start, batch, compiled, prefilter),
                AMode::Simd => fused_search_simd(batch_start, batch, compiled, prefilter),
            };
            if let Some(h) = fused_hits {
                hits.extend(h);
                done += batch;
                continue;
            }
            odo.seek(batch_start);
        }
        for l in 0..batch_max {
            if l < batch {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            } else {
                // Pad lanes with the last real candidate; their
                // outputs are discarded below.
                keys[l] = keys[batch - 1];
                salts[l] = salts[batch - 1];
            }
        }
        let enc = crypt_a_batch(mode, &keys, &salts);
        for l in 0..batch {
            let trip = &enc[l][1..11];
            for (pi, pat) in compiled.iter().enumerate() {
                if pat.matches(trip) {
                    hits.push((start + (done + l) as u64, pi as u32));
                }
            }
        }
        done += batch;
    }
    hits
}

/// One piece of SJIS work (Phase 13): a contiguous run of local
/// counters inside one shape. `global_base` is the global
/// counter of `local_start`, so hits map back with a plain add.
#[derive(Debug, Clone, Copy)]
struct SjisItem {
    shape: usize,
    local_start: u64,
    global_base: u64,
    count: usize,
}

/// Split the segments covering `[start, start+n)` into
/// ~`threads` pieces per segment (a segment smaller than the
/// thread count stays whole; items are the unit the item-parallel
/// runner distributes).
fn sjis_items(space: &SjisSpace, start: u64, n: u64, threads: usize) -> Vec<SjisItem> {
    let mut items = Vec::new();
    for seg in space.segments(start, n) {
        let pieces = (threads as u64).max(1).min(seg.count.max(1));
        let per = seg.count.div_ceil(pieces).max(1);
        let mut done = 0u64;
        while done < seg.count {
            let c = per.min(seg.count - done);
            items.push(SjisItem {
                shape: seg.shape,
                local_start: seg.local_start + done,
                global_base: seg.global_start + done,
                count: c as usize,
            });
            done += c;
        }
    }
    items
}

/// Run `f` over work items, distributed round-robin over
/// `threads` scoped threads (worker `t` pins to `affinity[t]`
/// when present, mirroring [`parallel`]). Results are
/// concatenated in worker order; the session sorts hits anyway.
fn parallel_items<T, F>(items: Vec<T>, threads: usize, affinity: Option<&[usize]>, f: F) -> Vec<(u64, u32)>
where
    T: Sync,
    F: Fn(&T) -> Vec<(u64, u32)> + Sync,
{
    if items.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1).min(items.len());
    let mut buckets: Vec<Vec<&T>> = vec![Vec::new(); threads];
    for (i, item) in items.iter().enumerate() {
        buckets[i % threads].push(item);
    }
    let f = &f;
    let mut out = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (t, bucket) in buckets.into_iter().enumerate() {
            handles.push(scope.spawn(move || {
                if let Some(reps) = affinity {
                    if let Some(&cpu) = reps.get(t) {
                        pin_current_thread(cpu);
                    }
                }
                let mut hits = Vec::new();
                for item in bucket {
                    hits.extend(f(item));
                }
                hits
            }));
        }
        for h in handles {
            out.extend(h.join().expect("CPU search worker panicked"));
        }
    });
    out
}

/// Scheme B over one SJIS work item: walk the shape odometer
/// and SHA-1 each key (the B analogue of [`search_b_range`]),
/// with the same Phase 14 batching and tail rule.
fn search_b_range_sjis(
    space: &SjisSpace,
    item: &SjisItem,
    compiled: &[CompiledPattern],
    mode: BMode,
    match_index: bool,
) -> Vec<(u64, u32)> {
    // Phase 22 dispatch, as in `search_b_range`.
    let matcher = PatternMatcher::new(compiled, match_index);
    if matcher.index.is_some() {
        search_b_range_sjis_impl(space, item, mode, |hits, counter, trip| {
            matcher.match_into(hits, counter, trip)
        })
    } else {
        search_b_range_sjis_impl(space, item, mode, |hits, counter, trip| {
            match_trip(hits, counter, trip, compiled)
        })
    }
}

fn search_b_range_sjis_impl<M>(
    space: &SjisSpace,
    item: &SjisItem,
    mode: BMode,
    mut match_one: M,
) -> Vec<(u64, u32)>
where
    M: FnMut(&mut Vec<(u64, u32)>, u64, &[u8; 12]),
{
    let mut hits = Vec::new();
    let mut odo = ShapeOdometer::new(space, item.shape, item.local_start);
    let key_len = space.byte_len;
    let batched = mode == BMode::Simd && key_len <= 55;
    // Phase 17 fused path, as in [`search_b_range`]: every
    // production scheme B shape space is 12 bytes.
    let fused12 = mode == BMode::Simd && key_len == 12;
    let mut keybuf = [[0u8; 55]; 8];
    let mut done = 0usize;
    while done < item.count {
        let batch = (item.count - done).min(8);
        if fused12 {
            let (mut w0, mut w1, mut w2) = ([0u32; 8], [0u32; 8], [0u32; 8]);
            for l in 0..8 {
                if l < batch {
                    let (a, b, c) = odo.words12().expect("12-byte shape odometer");
                    w0[l] = a;
                    w1[l] = b;
                    w2[l] = c;
                    odo.advance();
                } else {
                    w0[l] = w0[batch - 1];
                    w1[l] = w1[batch - 1];
                    w2[l] = w2[batch - 1];
                }
            }
            match trip_b_batch8_words12(&w0, &w1, &w2) {
                Some(trips) => {
                    for l in 0..batch {
                        match_one(
                            &mut hits,
                            item.global_base + (done + l) as u64,
                            &trips[l],
                        );
                    }
                }
                None => {
                    for l in 0..batch {
                        let mut kb = [0u8; 12];
                        kb[0..4].copy_from_slice(&w0[l].to_be_bytes());
                        kb[4..8].copy_from_slice(&w1[l].to_be_bytes());
                        kb[8..12].copy_from_slice(&w2[l].to_be_bytes());
                        let trip = trip_b_bytes(&kb);
                        match_one(
                            &mut hits,
                            item.global_base + (done + l) as u64,
                            &trip,
                        );
                    }
                }
            }
        } else if batched {
            for l in 0..8 {
                if l < batch {
                    keybuf[l][..key_len].copy_from_slice(odo.key());
                    odo.advance();
                } else {
                    keybuf[l] = keybuf[batch - 1];
                }
            }
            let refs: [&[u8]; 8] = std::array::from_fn(|l| &keybuf[l][..key_len]);
            match trip_b_batch8(&refs) {
                Some(trips) => {
                    for l in 0..batch {
                        match_one(
                            &mut hits,
                            item.global_base + (done + l) as u64,
                            &trips[l],
                        );
                    }
                }
                None => {
                    for l in 0..batch {
                        let trip = trip_b_bytes(&keybuf[l][..key_len]);
                        match_one(
                            &mut hits,
                            item.global_base + (done + l) as u64,
                            &trip,
                        );
                    }
                }
            }
        } else {
            for i in 0..batch {
                let trip = trip_b_bytes(odo.key());
                match_one(&mut hits, item.global_base + (done + i) as u64, &trip);
                odo.advance();
            }
        }
        done += batch;
    }
    hits
}

/// Scheme A over one SJIS work item: the fused path
/// ([`trip_core::des_search_sjis`]) where the batch window is
/// salt-uniform, the Phase 6/7 byte-key path otherwise — the
/// exact structure of [`search_a_range`], generalised to shape
/// counters. Keys shorter than 8 bytes (only possible in
/// test spaces; production A shapes are exactly 8 bytes) are
/// zero-padded into the DES batch and salted by the reference
/// `scheme_a_salt`, matching `trip_core::generate`.
#[allow(clippy::too_many_arguments)]
fn search_a_range_sjis(
    space: &SjisSpace,
    item: &SjisItem,
    compiled: &[CompiledPattern],
    mode: AMode,
    fused: bool,
    prefilter: Option<&Prefilter>,
) -> Vec<(u64, u32)> {
    let mut hits = Vec::new();
    let mut odo = ShapeOdometer::new(space, item.shape, item.local_start);
    let batch_max = match mode {
        AMode::Scalar => 64,
        AMode::Simd => SIMD_LANES.max(64),
    };
    let mut keys = vec![[0u8; 8]; batch_max];
    let mut salts = vec![[0u8; 2]; batch_max];
    let mut done = 0usize;
    while done < item.count {
        let batch = (item.count - done).min(batch_max);
        let local = item.local_start + done as u64;
        let global = item.global_base + done as u64;
        if fused {
            let fused_hits = match mode {
                AMode::Scalar => {
                    sjis_fused_search_64(space, item.shape, local, global, batch, compiled, prefilter)
                }
                AMode::Simd => {
                    sjis_fused_search_simd(space, item.shape, local, global, batch, compiled, prefilter)
                }
            };
            if let Some(h) = fused_hits {
                hits.extend(h);
                done += batch;
                continue;
            }
            odo.seek(local);
        }
        for l in 0..batch_max {
            if l < batch {
                let k = odo.key();
                keys[l][..k.len()].copy_from_slice(k);
                salts[l] = scheme_a_salt(k);
                odo.advance();
            } else {
                keys[l] = keys[batch - 1];
                salts[l] = salts[batch - 1];
            }
        }
        let enc = crypt_a_batch(mode, &keys, &salts);
        for l in 0..batch {
            let trip = &enc[l][1..11];
            for (pi, pat) in compiled.iter().enumerate() {
                if pat.matches(trip) {
                    hits.push((global + l as u64, pi as u32));
                }
            }
        }
        done += batch;
    }
    hits
}

/// Split `[0, n)` into `threads` contiguous parts and run `f`
/// over each on its own scoped thread, concatenating the results
/// in range order. When `affinity` is present, worker `t` first
/// pins itself to logical CPU `affinity[t]` (Phase 12-1-lite;
/// see [`CpuEngine::affinity`]).
fn parallel<F>(n: usize, threads: usize, affinity: Option<&[usize]>, f: F) -> Vec<(u64, u32)>
where
    F: Fn(u64, usize) -> Vec<(u64, u32)> + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let threads = threads.max(1).min(n);
    let base = n / threads;
    let rem = n % threads;
    let mut ranges = Vec::with_capacity(threads);
    let mut offset = 0usize;
    for t in 0..threads {
        let count = base + usize::from(t < rem);
        ranges.push((offset, count));
        offset += count;
    }
    let mut out = Vec::new();
    let f = &f;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranges.len());
        for (t, (off, count)) in ranges.into_iter().enumerate() {
            handles.push(scope.spawn(move || {
                if let Some(reps) = affinity {
                    if let Some(&cpu) = reps.get(t) {
                        pin_current_thread(cpu);
                    }
                }
                f(off as u64, count)
            }));
        }
        for h in handles {
            out.extend(h.join().expect("CPU search worker panicked"));
        }
    });
    out
}

impl ChunkBackend for CpuEngine {
    fn search_b_multi(
        &self,
        start: u64,
        n: usize,
        space: &KeySpace,
        _flat: &FlatPatterns,
        compiled: &[CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, Duration), BoxErr> {
        let t0 = Instant::now();
        let b_mode = self.b_mode;
        let match_index = self.b_match_index;
        let hits = match space {
            KeySpace::Alnum62 { key_len } => {
                parallel(n, self.threads, self.affinity.as_deref(), |off, count| {
                    search_b_range(start + off, count, *key_len, compiled, b_mode, match_index)
                })
            }
            KeySpace::Sjis(sp) | KeySpace::Symbols(sp) => {
                let items = sjis_items(sp, start, n as u64, self.threads);
                parallel_items(items, self.threads, self.affinity.as_deref(), |item| {
                    search_b_range_sjis(sp, item, compiled, b_mode, match_index)
                })
            }
        };
        let total = hits.len() as u32;
        Ok((hits, total, t0.elapsed()))
    }

    fn search_a_multi(
        &self,
        start: u64,
        n: usize,
        space: &KeySpace,
        _flat: &FlatPatterns,
        compiled: &[CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, Duration), BoxErr> {
        let t0 = Instant::now();
        let mode = self.a_mode;
        let fused = self.fused;
        // One prefilter per search call, shared by all
        // workers (it is read-only). Declines (None) for
        // pattern sets with no narrow position; the fused
        // path then extracts every lane. The Phase 21
        // ablation toggle (`TRIP_CPU_A_PREFILTER=0` at engine
        // construction) forces the same extract-every-lane
        // behaviour for measurement; hit lists are identical.
        let prefilter = if fused && self.prefilter {
            Prefilter::new(compiled)
        } else {
            None
        };
        let hits = match space {
            KeySpace::Alnum62 { .. } => parallel(
                n,
                self.threads,
                self.affinity.as_deref(),
                move |off, count| {
                    search_a_range(start + off, count, compiled, mode, fused, prefilter.as_ref())
                },
            ),
            KeySpace::Sjis(sp) | KeySpace::Symbols(sp) => {
                let items = sjis_items(sp, start, n as u64, self.threads);
                let pf = prefilter.as_ref();
                parallel_items(items, self.threads, self.affinity.as_deref(), move |item| {
                    search_a_range_sjis(sp, item, compiled, mode, fused, pf)
                })
            }
        };
        let total = hits.len() as u32;
        Ok((hits, total, t0.elapsed()))
    }
}

/// `bench-cpu` mode: measure both schemes through the session's
/// backend interface at the default thread count (the physical
/// core count) and at the logical CPU count. Each run probes with 2^20 counters, then
/// scales the range to target ~3 s (bounded to [2^20, 2^27]).
/// Scheme A is measured twice per thread count (Phase 7): once
/// with the dispatched DES batch and once with the scalar batch
/// forced, so the SIMD-vs-scalar comparison is same-binary,
/// same-session.
pub fn bench_cpu() -> Result<(), BoxErr> {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut thread_counts = vec![default_threads()];
    if logical != thread_counts[0] {
        thread_counts.push(logical);
    }
    // Phase 14: a single-thread line as well, for per-thread
    // rate derivation (the multi-buffer SHA-1 comparison is
    // cleanest per thread).
    if !thread_counts.contains(&1) {
        thread_counts.insert(0, 1);
    }
    println!(
        "BENCH_CPU_INFO simd_usable={} simd_lanes={} dispatched_a={} dispatched_b={} physical_cores={} affinity_default={}",
        simd_usable(),
        SIMD_LANES,
        AMode::resolved().label(),
        BMode::resolved().label(),
        physical_core_count()
            .map(|n| n.to_string())
            .unwrap_or_else(|| "unknown".to_string()),
        if CpuEngine::new(thread_counts[0]).affinity().is_some() {
            "on"
        } else {
            "off"
        }
    );
    let pat_b = compile_all(&["^SHUN".to_string()], SchemeKind::B)
        .map_err(|e| format!("pattern error: {}", e))?;
    let pat_a = compile_all(&["^SHUN".to_string()], SchemeKind::A)
        .map_err(|e| format!("pattern error: {}", e))?;
    let flat_b = FlatPatterns::from_compiled(&pat_b);
    let flat_a = FlatPatterns::from_compiled(&pat_a);
    let probe = 1usize << 20;
    for &threads in &thread_counts {
        // Scheme B (Phase 14): the dispatched SHA-1 path first,
        // then the other path as well whenever a usable SIMD
        // path exists, so the multi-buffer-vs-crate comparison
        // is same-binary, same-session (mirrors scheme A below).
        let engine = CpuEngine::new(threads);
        let mut b_modes = vec![engine.b_mode()];
        if trip_core::sha1_simd::sha1_simd_usable() {
            for m in [BMode::Simd, BMode::Shani] {
                if !b_modes.contains(&m) {
                    b_modes.push(m);
                }
            }
        }
        for b_mode in b_modes {
            let engine_b = CpuEngine::with_b_mode(threads, b_mode);
            let run_b = |n: usize| -> Result<f64, BoxErr> {
                let t0 = Instant::now();
                engine_b.search_b_multi(0, n, &KeySpace::Alnum62 { key_len: 12 }, &flat_b, &pat_b)?;
                Ok(t0.elapsed().as_secs_f64())
            };
            let probe_rate = probe as f64 / run_b(probe)?;
            let target = ((probe_rate * 3.0) as usize).clamp(1 << 20, 1 << 27);
            let secs = run_b(target)?;
            let rate = target as f64 / secs;
            println!(
                "BENCH_CPU_{} threads={} bmode={} range={} secs={:.3} trips_per_sec={:.0} mtrips={:.2}",
                SchemeKind::B.csv_name(),
                threads,
                b_mode.label(),
                target,
                secs,
                rate,
                rate / 1e6
            );
        }
        // Scheme A: the dispatched mode first, then the other
        // mode as well whenever a usable SIMD path exists, so
        // the comparison stays visible on every platform (on
        // aarch64 the dispatched default is scalar and the
        // NEON line is the comparison).
        let mut a_modes = vec![engine.a_mode()];
        if simd_usable() {
            for m in [AMode::Simd, AMode::Scalar] {
                if !a_modes.contains(&m) {
                    a_modes.push(m);
                }
            }
        }
        for mode in a_modes {
            let engine_a = CpuEngine::with_a_mode(threads, mode);
            let run_a = |n: usize| -> Result<f64, BoxErr> {
                let t0 = Instant::now();
                engine_a.search_a_multi(0, n, &KeySpace::Alnum62 { key_len: 8 }, &flat_a, &pat_a)?;
                Ok(t0.elapsed().as_secs_f64())
            };
            let probe_rate = probe as f64 / run_a(probe)?;
            let target = ((probe_rate * 3.0) as usize).clamp(1 << 20, 1 << 27);
            let secs = run_a(target)?;
            let rate = target as f64 / secs;
            println!(
                "BENCH_CPU_{} threads={} amode={} range={} secs={:.3} trips_per_sec={:.0} mtrips={:.2}",
                SchemeKind::A.csv_name(),
                threads,
                mode.label(),
                target,
                secs,
                rate,
                rate / 1e6
            );
        }
    }
    Ok(())
}

/// The same-shape 4-char anchored prefix sets of the Phase 21
/// pattern-count sweep (`^SHUN`, `^AAAA`, `^BBBB`, ...), shared
/// by [`bench_patterns`] and [`test_match_index`].
fn bench_pattern_set(n: usize) -> Vec<String> {
    let mut v = vec!["^SHUN".to_string()];
    let mut i = 0usize;
    while v.len() < n {
        let c = (b'A' + (i % 26) as u8) as char;
        v.push(format!("^{0}{0}{0}{0}", c));
        i += 1;
    }
    v
}

/// `test-match-index` mode (Phase 22): the exactness gate for
/// the indexed scheme B matcher. For every pattern set below,
/// the FULL hit vector over a fixed range must be identical
/// between the indexed matcher and the linear scan — compared
/// as vectors, order included, not as counts. Sets: the
/// Phase 21 sweep sets (1 / 4 / 16 same-shape prefixes) plus a
/// mixed set exercising every anchor kind, a character class
/// and substring patterns (the index's residual path); the
/// mixed set's both-anchored full-length pattern is the
/// scheme B oracle trip itself, so its oracle counter must
/// appear. Both B modes (Simd / Shani) run, plus one SJIS
/// shape item through [`search_b_range_sjis`]. Returns Err on
/// the first mismatch.
pub fn test_match_index() -> Result<(), BoxErr> {
    let mixed: Vec<String> = [
        "^SHUN",         // prefix
        "HUN",           // substring (residual)
        "YW$",           // suffix
        "^[Ss]HUN",      // prefix, class at position 0 (registers deeper)
        "^SHUNbIPDjvYW$", // both anchors, the oracle trip itself
        "bIPD",          // substring (residual)
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let sets: Vec<(&str, Vec<String>, usize)> = vec![
        ("p1", bench_pattern_set(1), 1 << 24),
        ("p4", bench_pattern_set(4), 1 << 27),
        ("p16", bench_pattern_set(16), 1 << 27),
        ("mixed", mixed, 1 << 26),
    ];
    for (name, pats, range) in &sets {
        let compiled = compile_all(pats, SchemeKind::B)
            .map_err(|e| format!("pattern error: {}", e))?;
        for mode in [BMode::Simd, BMode::Shani] {
            let lin = search_b_range(0, *range, 12, &compiled, mode, false);
            let idx = search_b_range(0, *range, 12, &compiled, mode, true);
            if lin != idx {
                return Err(format!(
                    "MATCH_INDEX MISMATCH set={} mode={} linear_hits={} indexed_hits={}",
                    name,
                    mode.label(),
                    lin.len(),
                    idx.len()
                )
                .into());
            }
            println!(
                "MATCH_INDEX set={} mode={} range={} hits={} equal=true",
                name,
                mode.label(),
                range,
                idx.len()
            );
        }
    }
    // SJIS path (shared matcher, shape-odometer caller).
    let sjis = KeySpace::from_config("sjis", 12, 12).ok_or("sjis B space")?;
    let sp = match &sjis {
        KeySpace::Sjis(sp) => sp,
        _ => unreachable!(),
    };
    let compiled = compile_all(&bench_pattern_set(4), SchemeKind::B)
        .map_err(|e| format!("pattern error: {}", e))?;
    let item = SjisItem {
        shape: 0,
        local_start: 0,
        global_base: 0,
        count: 1 << 22,
    };
    for mode in [BMode::Simd, BMode::Shani] {
        let lin = search_b_range_sjis(sp, &item, &compiled, mode, false);
        let idx = search_b_range_sjis(sp, &item, &compiled, mode, true);
        if lin != idx {
            return Err(format!(
                "MATCH_INDEX MISMATCH set=sjis-p4 mode={} linear_hits={} indexed_hits={}",
                mode.label(),
                lin.len(),
                idx.len()
            )
            .into());
        }
        println!(
            "MATCH_INDEX set=sjis-p4 mode={} range={} hits={} equal=true",
            mode.label(),
            item.count,
            idx.len()
        );
    }
    println!("MATCH_INDEX_ALL equal=true");
    Ok(())
}

/// `bench-patterns` mode (Phase 21, measurement only): how the
/// CPU engine's rate degrades as the pattern count grows, plus
/// the scheme A prefilter ablation. Pattern sets are same-shape
/// 4-char anchored prefixes (`^SHUN`, `^AAAA`, `^BBBB`, ...) so
/// per-pattern cost is comparable across counts; counts are 1 /
/// 4 / 16 (16 is the GUI's pattern cap). Each run probes with
/// 2^20 counters, then scales the range to target ~2 s (bounded
/// to [2^20, 2^27]), mirroring [`bench_cpu`]. Thread counts:
/// the logical CPU count for every set, plus a single-thread
/// line for the 1- and 16-pattern sets. Phase 22 adds the
/// `BENCH_PATTERNS_SECS` long-run knob (see the body) and the
/// `b_match` field in the INFO line (the Phase 22 matcher state
/// the sweep ran under).
///
/// The prefilter section constructs engines with
/// `TRIP_CPU_A_PREFILTER` unset (on) and `=0` (off) at the
/// logical thread count for 1 and 16 patterns; the printed
/// `prefilter=` value is read back from the constructed engine
/// so a failed toggle would be visible in the output. The
/// variable is removed again before returning. Nothing in this
/// mode changes default search behaviour: it only calls the
/// same `search_*_multi` entry points as `bench-cpu`.
pub fn bench_patterns() -> Result<(), BoxErr> {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    // Phase 22: `BENCH_PATTERNS_SECS` stretches the target run
    // length (and with it the range cap) for the final gate
    // numbers; unset, the Phase 21 sweep methodology is
    // unchanged (~2 s target, 2^27 cap).
    let target_secs: f64 = std::env::var("BENCH_PATTERNS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&s| s > 0.0)
        .unwrap_or(2.0);
    let range_cap = if target_secs > 2.0 {
        1usize << 31
    } else {
        1usize << 27
    };
    println!(
        "BENCH_PATTERNS_INFO logical={} dispatched_a={} dispatched_b={} target_secs={} b_match={}",
        logical,
        AMode::resolved().label(),
        BMode::resolved().label(),
        target_secs,
        if CpuEngine::new(1).b_match_index_enabled() {
            "index"
        } else {
            "linear"
        }
    );
    let probe = 1usize << 20;
    // (range, secs, rate) for one measured run of `run`.
    let measure = |run: &dyn Fn(usize) -> Result<f64, BoxErr>|
     -> Result<(usize, f64, f64), BoxErr> {
        let probe_rate = probe as f64 / run(probe)?;
        let target = ((probe_rate * target_secs) as usize).clamp(1 << 20, range_cap);
        let secs = run(target)?;
        Ok((target, secs, target as f64 / secs))
    };

    for scheme in [SchemeKind::B, SchemeKind::A] {
        let key_len = match scheme {
            SchemeKind::B => 12,
            SchemeKind::A => 8,
        };
        for &count in &[1usize, 4, 16] {
            let pats = bench_pattern_set(count);
            let compiled = compile_all(&pats, scheme)
                .map_err(|e| format!("pattern error: {}", e))?;
            let flat = FlatPatterns::from_compiled(&compiled);
            let mut thread_counts = vec![logical];
            if (count == 1 || count == 16) && logical != 1 {
                thread_counts.push(1);
            }
            for threads in thread_counts {
                let engine = CpuEngine::new(threads);
                let run = |n: usize| -> Result<f64, BoxErr> {
                    let t0 = Instant::now();
                    match scheme {
                        SchemeKind::B => {
                            engine.search_b_multi(
                                0,
                                n,
                                &KeySpace::Alnum62 { key_len },
                                &flat,
                                &compiled,
                            )?;
                        }
                        SchemeKind::A => {
                            engine.search_a_multi(
                                0,
                                n,
                                &KeySpace::Alnum62 { key_len },
                                &flat,
                                &compiled,
                            )?;
                        }
                    }
                    Ok(t0.elapsed().as_secs_f64())
                };
                let (range, secs, rate) = measure(&run)?;
                println!(
                    "BENCH_PATTERNS scheme={} patterns={} threads={} range={} secs={:.3} trips_per_sec={:.0} mtrips={:.2}",
                    scheme.csv_name(),
                    count,
                    threads,
                    range,
                    secs,
                    rate,
                    rate / 1e6
                );
            }
        }
    }

    // Scheme A prefilter ablation (Phase 21): same engine, same
    // patterns, prefilter on vs off via the construction-time
    // environment toggle.
    for &count in &[1usize, 16] {
        let pats = bench_pattern_set(count);
        let compiled = compile_all(&pats, SchemeKind::A)
            .map_err(|e| format!("pattern error: {}", e))?;
        let flat = FlatPatterns::from_compiled(&compiled);
        for off in [false, true] {
            if off {
                std::env::set_var("TRIP_CPU_A_PREFILTER", "0");
            } else {
                std::env::remove_var("TRIP_CPU_A_PREFILTER");
            }
            let engine = CpuEngine::new(logical);
            let run = |n: usize| -> Result<f64, BoxErr> {
                let t0 = Instant::now();
                engine.search_a_multi(0, n, &KeySpace::Alnum62 { key_len: 8 }, &flat, &compiled)?;
                Ok(t0.elapsed().as_secs_f64())
            };
            let (range, secs, rate) = measure(&run)?;
            println!(
                "BENCH_PREFILTER patterns={} prefilter={} threads={} range={} secs={:.3} trips_per_sec={:.0} mtrips={:.2}",
                count,
                if engine.prefilter_enabled() { "on" } else { "off" },
                logical,
                range,
                secs,
                rate,
                rate / 1e6
            );
        }
        std::env::remove_var("TRIP_CPU_A_PREFILTER");
    }
    Ok(())
}

/// `profile-a` mode (Phase 8): stage-by-stage timing of the
/// scheme A batch pipeline, single-threaded, so optimisation
/// work follows measurements rather than assumptions. Stages,
/// all reported in ns/candidate:
///
/// - `fill`: the engine's per-batch input preparation exactly
///   as [`search_a_range`] does it (odometer walk, key copy,
///   `scheme_a_salt` per lane).
/// - `crypt`: the full batch crypt entry (`crypt_batch_256` /
///   `crypt_batch_64`): conversion, transposes, schedule, core,
///   extraction.
/// - `enc25`: `des_encrypt_batch_*` with 25 passes over
///   pre-converted u64 inputs (transposes + salt planes +
///   schedule + core + transpose-out, no conversion/extraction).
/// - `enc0`: the same with 0 passes, so `core ~ enc25 - enc0`
///   and `transpose+schedule+saltplanes ~ enc0`.
/// - `extract`: the encoded-char extraction loop of
///   `crypt_batch_v`, timed on its own over enc25 outputs, so
///   `conversion ~ crypt - enc25 - extract`.
/// - `match`: `CompiledPattern::matches` for the bench pattern
///   (`^SHUN`) over the extracted trips.
/// - `engine1t`: the real single-thread engine rate through
///   `search_a_multi`, for reference.
pub fn profile_a() -> Result<(), BoxErr> {
    use std::hint::black_box;
    use trip_core::des_bitslice::crypt_batch_64;
    #[cfg(target_arch = "x86_64")]
    use trip_core::des_bitslice_simd::des_encrypt_batch_256;
    use trip_core::des_crypt::ALPHABET;

    let pat_a = compile_all(&["^SHUN".to_string()], SchemeKind::A)
        .map_err(|e| format!("pattern error: {}", e))?;
    let flat_a = FlatPatterns::from_compiled(&pat_a);

    // Time `f` over `batches` repetitions of a `lanes`-wide
    // stage; returns ns per candidate.
    fn time_stage<F: FnMut()>(lanes: usize, batches: usize, mut f: F) -> f64 {
        // Warm up, then measure.
        for _ in 0..3 {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..batches {
            f();
        }
        t0.elapsed().as_nanos() as f64 / (lanes * batches) as f64
    }

    // ---- 256-wide (AVX2) stages ----
    #[cfg(target_arch = "x86_64")]
    if simd_usable() {
        const L: usize = 256;
        let batches = 400usize;
        let mut keys = vec![[0u8; 8]; L];
        let mut salts = vec![[0u8; 2]; L];
        let fill = time_stage(L, batches, || {
            let mut odo = KeyOdometer::new(CHARSET, 8);
            odo.seek(1_234_567);
            for l in 0..L {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            }
            black_box(&keys);
            black_box(&salts);
        });
        let mut k256 = [[0u8; 8]; L];
        let mut s256 = [[0u8; 2]; L];
        k256.copy_from_slice(&keys);
        s256.copy_from_slice(&salts);
        let crypt = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe {
                trip_core::des_bitslice_simd::crypt_batch_256(&k256, &s256)
            };
            black_box(&out);
        });
        let mut key64s = [0u64; L];
        let mut salt_values = [0u32; L];
        let mut rng: u64 = 0x9E3779B97F4A7C15;
        for l in 0..L {
            // Varied, realistic key material (odometer keys are
            // charset bytes; any u64 exercises the same paths).
            key64s[l] = rng;
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            salt_values[l] = trip_core::des_crypt::salt_value(salts[l]);
        }
        let blocks = [0u64; L];
        // Phase 8 refinement probes: passes=0 with zero blocks
        // makes transpose-out ~free (the output is the zero
        // block), isolating transpose-in + salt planes +
        // schedule; passes=0 with random blocks adds the full
        // transpose-out back.
        let enc0_zb = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 0) };
            black_box(&out);
        });
        let mut rand_blocks = [0u64; L];
        for b in rand_blocks.iter_mut() {
            *b = rng;
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
        }
        let enc0_rb = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out =
                unsafe { des_encrypt_batch_256(&key64s, &rand_blocks, &salt_values, 0) };
            black_box(&out);
        });
        let enc25 = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 25) };
            black_box(&out);
        });
        let enc0 = time_stage(L, batches, || {
            // SAFETY: simd_usable() checked above.
            let out = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 0) };
            black_box(&out);
        });
        // Extraction over real enc25 outputs.
        // SAFETY: simd_usable() checked above.
        let results = unsafe { des_encrypt_batch_256(&key64s, &blocks, &salt_values, 25) };
        let mut enc_out = vec![[0u8; 11]; L];
        let extract = time_stage(L, batches, || {
            for (l, &result) in results.iter().enumerate() {
                for j in 0..10 {
                    enc_out[l][j] = ALPHABET[((result >> (58 - 6 * j)) & 63) as usize];
                }
                enc_out[l][10] = ALPHABET[((result & 0xF) << 2) as usize];
            }
            black_box(&enc_out);
        });
        let mat = time_stage(L, batches, || {
            let mut n = 0usize;
            for l in 0..L {
                for pat in pat_a.iter() {
                    if pat.matches(&enc_out[l][1..11]) {
                        n += 1;
                    }
                }
            }
            black_box(n);
        });
        let engine = CpuEngine::with_a_mode(1, AMode::Simd);
        let n = 1usize << 20;
        let t0 = Instant::now();
        engine.search_a_multi(0, n, &KeySpace::Alnum62 { key_len: 8 }, &flat_a, &pat_a)?;
        let engine_ns = t0.elapsed().as_nanos() as f64 / n as f64;
        println!(
            "PROFILE_A width=256 fill={:.1} crypt={:.1} enc25={:.1} enc0={:.1} enc0_zeroblock={:.1} enc0_randblock={:.1} core~{:.1} conv~{:.1} extract={:.1} match={:.1} engine1t_ns={:.1} (ns/candidate)",
            fill,
            crypt,
            enc25,
            enc0,
            enc0_zb,
            enc0_rb,
            enc25 - enc0,
            crypt - enc25 - extract,
            extract,
            mat,
            engine_ns
        );
    }

    // ---- 64-wide (scalar) stages ----
    {
        const L: usize = 64;
        let batches = 1600usize;
        let mut keys = vec![[0u8; 8]; L];
        let mut salts = vec![[0u8; 2]; L];
        let fill = time_stage(L, batches, || {
            let mut odo = KeyOdometer::new(CHARSET, 8);
            odo.seek(1_234_567);
            for l in 0..L {
                keys[l].copy_from_slice(odo.key());
                salts[l] = scheme_a_salt(odo.key());
                odo.increment();
            }
            black_box(&keys);
            black_box(&salts);
        });
        let mut k64 = [[0u8; 8]; L];
        let mut s64 = [[0u8; 2]; L];
        k64.copy_from_slice(&keys);
        s64.copy_from_slice(&salts);
        let crypt = time_stage(L, batches, || {
            let out = crypt_batch_64(&k64, &s64);
            black_box(&out);
        });
        let engine = CpuEngine::with_a_mode(1, AMode::Scalar);
        let n = 1usize << 20;
        let t0 = Instant::now();
        engine.search_a_multi(0, n, &KeySpace::Alnum62 { key_len: 8 }, &flat_a, &pat_a)?;
        let engine_ns = t0.elapsed().as_nanos() as f64 / n as f64;
        println!(
            "PROFILE_A width=64 fill={:.1} crypt={:.1} engine1t_ns={:.1} (ns/candidate)",
            fill, crypt, engine_ns
        );
    }
    Ok(())
}

/// `profile-b` mode (Phase 17): stage-by-stage timing of the
/// scheme B CPU pipeline, single-threaded — the profile that
/// precedes any engine fusion, mirroring [`profile_a`]. All
/// stages in ns/candidate, pattern `^SHUN`:
///
/// - `fill`: odometer walk + 8-lane key buffer fill, exactly as
///   the search loops do it.
/// - `hash`: `sha1_multi_8` over pre-filled buffers (the
///   isolated multi-buffer core).
/// - `extract`: `trip_from_digest` over precomputed digests.
/// - `match`: pattern matching over precomputed trips.
/// - `pipeline`: the search batch loop composed in-process
///   (fill + hash + extract + match, no thread layer).
/// - `engine1t`: the real single-thread engine rate through
///   `search_b_multi`.
///
/// Lines cover the 62-mode space and the SJIS space (shape 0 =
/// all 1-byte tokens; the all-pairs shape separately), plus a
/// 1T engine line for the symbol space.
pub fn profile_b() -> Result<(), BoxErr> {
    use std::hint::black_box;

    let pat_b = compile_all(&["^SHUN".to_string()], SchemeKind::B)
        .map_err(|e| format!("pattern error: {}", e))?;
    let flat_b = FlatPatterns::from_compiled(&pat_b);

    fn time_stage<F: FnMut()>(lanes: usize, batches: usize, mut f: F) -> f64 {
        for _ in 0..3 {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..batches {
            f();
        }
        t0.elapsed().as_nanos() as f64 / (lanes * batches) as f64
    }

    // Pre-filled key material: 64 batches of 8 keys from the
    // 62-mode odometer, cycled so the hash stage does not
    // measure a single hot buffer.
    let mut bufs: Vec<[[u8; 12]; 8]> = Vec::new();
    {
        let mut odo = KeyOdometer::new(CHARSET, 12);
        odo.seek(987_654_321);
        for _ in 0..64 {
            let mut b = [[0u8; 12]; 8];
            for l in 0..8 {
                b[l].copy_from_slice(odo.key());
                odo.increment();
            }
            bufs.push(b);
        }
    }
    let simd_ok = trip_core::sha1_simd::sha1_simd_usable();
    let hash = if simd_ok {
        let mut idx = 0usize;
        time_stage(8, 100_000, || {
            let b = &bufs[idx % bufs.len()];
            idx += 1;
            let refs: [&[u8]; 8] = std::array::from_fn(|l| &b[l][..]);
            black_box(trip_core::sha1_simd::sha1_multi_8(&refs));
        })
    } else {
        f64::NAN
    };
    // Digests + trips of the first 64 keys, for extract/match.
    let mut digests: Vec<[u8; 20]> = Vec::new();
    for b in bufs.iter().take(8) {
        for l in 0..8 {
            digests.push(Sha1::digest(&b[l]).into());
        }
    }
    let trips: Vec<[u8; 12]> = digests.iter().map(|d| trip_from_digest(d)).collect();
    let extract = {
        let mut idx = 0usize;
        time_stage(8, 100_000, || {
            let base = (idx % 8) * 8;
            idx += 1;
            let mut out = [[0u8; 12]; 8];
            for l in 0..8 {
                out[l] = trip_from_digest(&digests[base + l]);
            }
            black_box(&out);
        })
    };
    let mat = {
        let mut idx = 0usize;
        time_stage(8, 100_000, || {
            let base = (idx % 8) * 8;
            idx += 1;
            let mut n = 0usize;
            for l in 0..8 {
                for pat in pat_b.iter() {
                    if pat.matches(&trips[base + l]) {
                        n += 1;
                    }
                }
            }
            black_box(n);
        })
    };

    // ---- 62-mode fill + pipeline ----
    // Fill is measured over a long run per rep (8192 keys): an
    // 8-key rep would charge the odometer's seek/construction
    // to every batch, which the engine does not pay.
    let fill62 = time_stage(8192, 200, || {
        let mut odo = KeyOdometer::new(CHARSET, 12);
        odo.seek(987_654_321);
        let mut keybuf = [[0u8; 55]; 8];
        for i in 0..8192 {
            keybuf[i % 8][..12].copy_from_slice(odo.key());
            odo.increment();
        }
        black_box(&keybuf);
    });
    let pipe62 = time_stage(8192, 200, || {
        let hits = search_b_range(987_654_321, 8192, 12, &pat_b, BMode::Simd, true);
        black_box(&hits);
    });

    // ---- SJIS fill (two shapes) + pipeline ----
    let sjis = KeySpace::from_config("sjis", 12, 12).ok_or("sjis B space")?;
    let sp = match &sjis {
        KeySpace::Sjis(sp) => sp.clone(),
        _ => unreachable!(),
    };
    let pair_shape = sp
        .shapes
        .iter()
        .position(|s| s.widths.iter().all(|&w| w == 2))
        .ok_or("all-pairs shape")?;
    let mut sjis_lines = Vec::new();
    for (label, shape) in [("shape0", 0usize), ("pairs", pair_shape)] {
        let fill = time_stage(8192, 200, || {
            let mut odo = ShapeOdometer::new(&sp, shape, 1_000_000);
            let mut keybuf = [[0u8; 55]; 8];
            for i in 0..8192 {
                keybuf[i % 8][..12].copy_from_slice(odo.key());
                odo.advance();
            }
            black_box(&keybuf);
        });
        let item = SjisItem {
            shape,
            local_start: 1_000_000,
            global_base: 1_000_000,
            count: 8192,
        };
        let pipe = time_stage(8192, 200, || {
            let hits = search_b_range_sjis(&sp, &item, &pat_b, BMode::Simd, true);
            black_box(&hits);
        });
        sjis_lines.push(format!(
            "PROFILE_B sjis-{} fill={:.1} pipeline={:.1}",
            label, fill, pipe
        ));
    }

    // ---- engine 1T lines (all three charsets) ----
    let engine = CpuEngine::new(1);
    let n = 1usize << 22;
    let mut engine_lines = Vec::new();
    for (label, space) in [
        ("62", KeySpace::Alnum62 { key_len: 12 }),
        ("sjis", sjis),
        (
            "symbols",
            KeySpace::from_config("symbols", 12, 12).ok_or("symbols B space")?,
        ),
    ] {
        let t0 = Instant::now();
        engine.search_b_multi(0, n, &space, &flat_b, &pat_b)?;
        let ns = t0.elapsed().as_nanos() as f64 / n as f64;
        engine_lines.push(format!("PROFILE_B engine1t-{} ns={:.1}", label, ns));
    }

    println!(
        "PROFILE_B 62 fill={:.1} hash={:.1} extract={:.1} match={:.1} pipeline={:.1} (ns/candidate)",
        fill62, hash, extract, mat, pipe62
    );
    for l in sjis_lines {
        println!("{}", l);
    }
    for l in engine_lines {
        println!("{}", l);
    }
    Ok(())
}

/// `test-des-simd` mode: cross-check the platform SIMD bitslice
/// path against the Phase 6 scalar bitslice ON THIS MACHINE —
/// 25,600 random key/salt cases plus the full 65,536-pair salt
/// sweep. This is the on-device correctness gate for builds
/// that cannot run the trip-core test suite (muse-node, where
/// nothing is compiled). Returns Err on the first mismatch.
/// `test-sha1-simd` mode (Phase 14): the agreement harness for
/// the multi-buffer SHA-1. >= 1M keys — random plus structured
/// (62-mode-shaped, SJIS double-byte and mixed 12-byte keys,
/// every supported length, the padding edges) — must produce
/// bit-identical trips through [`trip_b_batch8`] and the
/// oracle [`trip_b_bytes`]. This gates the engine integration:
/// the Simd B path only ever runs after this agreement holds.
pub fn test_sha1_simd() -> Result<(), BoxErr> {
    if !trip_core::sha1_simd::sha1_simd_usable() {
        println!("SHA1_SIMD_TEST usable=false (no AVX2 path on this machine/build)");
        return Ok(());
    }
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }
    let mut rng = Lcg(0x243F6A8885A308D3);
    const LEADS: [u8; 6] = [0x81, 0x82, 0x88, 0x9F, 0xE0, 0xEA];
    const TRAILS: [u8; 5] = [0x40, 0x7E, 0x81, 0xA0, 0xFC];
    // 131,072 batches x 8 lanes = 1,048,576 keys.
    let batches = 131_072usize;
    let mut checked = 0usize;
    for b in 0..batches {
        let mut owned = [[0u8; 55]; 8];
        let mut lens = [0usize; 8];
        for l in 0..8 {
            let class = (b + l) % 8;
            let len = match class {
                // 62-mode-shaped 12-byte keys.
                0 => {
                    for i in 0..12 {
                        owned[l][i] = CHARSET[(rng.next() % 62) as usize];
                    }
                    12
                }
                // SJIS double-byte 12-byte keys.
                1 => {
                    for p in 0..6 {
                        owned[l][2 * p] = LEADS[(rng.next() % 6) as usize];
                        owned[l][2 * p + 1] = TRAILS[(rng.next() % 5) as usize];
                    }
                    12
                }
                // SJIS mixed: singles, halfwidth, pairs.
                2 => {
                    let mut i = 0;
                    while i < 12 {
                        match rng.next() % 3 {
                            0 if i + 1 < 12 => {
                                owned[l][i] = LEADS[(rng.next() % 6) as usize];
                                owned[l][i + 1] = TRAILS[(rng.next() % 5) as usize];
                                i += 2;
                            }
                            1 => {
                                owned[l][i] = 0xA1 + (rng.next() % 0x3F) as u8;
                                i += 1;
                            }
                            _ => {
                                owned[l][i] = 0x21 + (rng.next() % 0x5E) as u8;
                                i += 1;
                            }
                        }
                    }
                    12
                }
                // Random bytes, production length.
                3 => {
                    for i in 0..12 {
                        owned[l][i] = rng.next() as u8;
                    }
                    12
                }
                // Random length 0..=55, random bytes.
                4 => {
                    let n = (rng.next() % 56) as usize;
                    for i in 0..n {
                        owned[l][i] = rng.next() as u8;
                    }
                    n
                }
                // Max-length keys.
                5 => {
                    for i in 0..55 {
                        owned[l][i] = rng.next() as u8;
                    }
                    55
                }
                // Padding edges.
                6 => [0usize, 1, 54, 55][(b / 8 + l) % 4],
                // 8-byte keys (the other production byte length).
                _ => {
                    for i in 0..8 {
                        owned[l][i] = rng.next() as u8;
                    }
                    8
                }
            };
            if class == 6 {
                for i in 0..len {
                    owned[l][i] = rng.next() as u8;
                }
            }
            lens[l] = len;
        }
        let refs: [&[u8]; 8] = std::array::from_fn(|l| &owned[l][..lens[l]]);
        let got = trip_b_batch8(&refs)
            .ok_or("SHA1 SIMD path declined a batch inside its stated scope")?;
        for l in 0..8 {
            let want = trip_b_bytes(&owned[l][..lens[l]]);
            if got[l] != want {
                return Err(format!(
                    "SHA1 SIMD mismatch: batch {} lane {} key {:?}: simd {:?} vs oracle {:?}",
                    b,
                    l,
                    &owned[l][..lens[l]],
                    String::from_utf8_lossy(&got[l]),
                    String::from_utf8_lossy(&want),
                )
                .into());
            }
            checked += 1;
        }
    }
    println!("SHA1_SIMD_TEST checked={} ok=true", checked);
    Ok(())
}

/// `test-sha1-fused` mode (Phase 17): the agreement harness
/// for the fused B path. >= 1M keys of exactly 12 bytes —
/// 62-mode-shaped, SJIS double-byte, SJIS mixed, symbol-shaped
/// and random — must produce bit-identical trips through
/// [`trip_b_batch8_words12`] (words in, state words out) and
/// the oracle [`trip_b_bytes`]. This gates the engine
/// integration: the fused path only ever runs after this
/// agreement holds.
pub fn test_sha1_fused() -> Result<(), BoxErr> {
    if !trip_core::sha1_simd::sha1_simd_usable() {
        println!("SHA1_FUSED_TEST usable=false (no AVX2 path on this machine/build)");
        return Ok(());
    }
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }
    let mut rng = Lcg(0xA0761D6478BD642F);
    const LEADS: [u8; 6] = [0x81, 0x82, 0x88, 0x9F, 0xE0, 0xEA];
    const TRAILS: [u8; 5] = [0x40, 0x7E, 0x81, 0xA0, 0xFC];
    // 131,072 batches x 8 lanes = 1,048,576 keys.
    let batches = 131_072usize;
    let mut checked = 0usize;
    for b in 0..batches {
        let mut owned = [[0u8; 12]; 8];
        for l in 0..8 {
            match (b + l) % 5 {
                // 62-mode-shaped.
                0 => {
                    for i in 0..12 {
                        owned[l][i] = CHARSET[(rng.next() % 62) as usize];
                    }
                }
                // SJIS double-byte.
                1 => {
                    for p in 0..6 {
                        owned[l][2 * p] = LEADS[(rng.next() % 6) as usize];
                        owned[l][2 * p + 1] = TRAILS[(rng.next() % 5) as usize];
                    }
                }
                // SJIS mixed: singles, halfwidth, pairs.
                2 => {
                    let mut i = 0;
                    while i < 12 {
                        match rng.next() % 3 {
                            0 if i + 1 < 12 => {
                                owned[l][i] = LEADS[(rng.next() % 6) as usize];
                                owned[l][i + 1] = TRAILS[(rng.next() % 5) as usize];
                                i += 2;
                            }
                            1 => {
                                owned[l][i] = 0xA1 + (rng.next() % 0x3F) as u8;
                                i += 1;
                            }
                            _ => {
                                owned[l][i] = 0x21 + (rng.next() % 0x5E) as u8;
                                i += 1;
                            }
                        }
                    }
                }
                // Symbol-shaped (Phase 16 charset, incl. the
                // position-0 '#'/'$' bytes — hashing does not
                // classify, every byte string is in scope).
                3 => {
                    for i in 0..12 {
                        owned[l][i] =
                            trip_core::keymap::CHARSET_SYMBOLS[(rng.next() % 93) as usize];
                    }
                }
                // Random bytes.
                _ => {
                    for i in 0..12 {
                        owned[l][i] = rng.next() as u8;
                    }
                }
            }
        }
        let (mut w0, mut w1, mut w2) = ([0u32; 8], [0u32; 8], [0u32; 8]);
        for l in 0..8 {
            w0[l] = u32::from_be_bytes(owned[l][0..4].try_into().unwrap());
            w1[l] = u32::from_be_bytes(owned[l][4..8].try_into().unwrap());
            w2[l] = u32::from_be_bytes(owned[l][8..12].try_into().unwrap());
        }
        let got = trip_b_batch8_words12(&w0, &w1, &w2)
            .ok_or("SHA1 fused path declined a batch inside its stated scope")?;
        for l in 0..8 {
            let want = trip_b_bytes(&owned[l]);
            if got[l] != want {
                return Err(format!(
                    "SHA1 FUSED mismatch: batch {} lane {} key {:?}: fused {:?} vs oracle {:?}",
                    b,
                    l,
                    &owned[l][..],
                    String::from_utf8_lossy(&got[l]),
                    String::from_utf8_lossy(&want),
                )
                .into());
            }
            checked += 1;
        }
    }
    println!("SHA1_FUSED_TEST checked={} ok=true", checked);
    Ok(())
}

pub fn test_des_simd() -> Result<(), BoxErr> {
    use trip_core::des_crypt::ALPHABET;
    if !simd_usable() {
        println!("DES_SIMD_TEST usable=false (no SIMD path on this machine/build)");
        return Ok(());
    }
    let width = SIMD_LANES;
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }
    let mut rng = Lcg(0x243F6A8885A308D3);
    // Random cases: 25,600 total (a whole number of batches at
    // both widths: 100 x 256 = 200 x 128).
    let random_total = 25_600usize;
    let mut checked = 0usize;
    for _ in 0..random_total / width {
        let mut keys = vec![[0u8; 8]; width];
        let mut salts = vec![[0u8; 2]; width];
        for l in 0..width {
            for b in keys[l].iter_mut() {
                *b = rng.next() as u8;
            }
            salts[l] = [
                ALPHABET[(rng.next() % 64) as usize],
                ALPHABET[(rng.next() % 64) as usize],
            ];
        }
        let simd = crypt_batch_simd(&keys, &salts)
            .ok_or("crypt_batch_simd declined despite simd_usable")?;
        for (kc, sc) in keys.chunks(64).zip(salts.chunks(64)) {
            let mut k = [[0u8; 8]; 64];
            let mut s = [[0u8; 2]; 64];
            k.copy_from_slice(kc);
            s.copy_from_slice(sc);
            let scalar = crypt_batch_64(&k, &s);
            for l in 0..64 {
                if simd[checked % width] != scalar[l] {
                    return Err(format!(
                        "DES SIMD mismatch at random case {} key {:02x?}",
                        checked,
                        keys[checked % width]
                    )
                    .into());
                }
                checked += 1;
            }
        }
    }
    // Salt sweep: the Phase 3 construction, all 65,536 pairs.
    let mut sweep_checked = 0usize;
    for chunk in 0..65_536u32 / width as u32 {
        let mut keys = vec![[0u8; 8]; width];
        let mut salts = vec![[0u8; 2]; width];
        for l in 0..width {
            let n = chunk * width as u32 + l as u32;
            let key = [
                b'K',
                (n >> 8) as u8,
                (n & 0xFF) as u8,
                b'3',
                b'x',
                b'9',
                b'Q',
                b'z',
            ];
            keys[l] = key;
            salts[l] = scheme_a_salt(&key);
        }
        let simd = crypt_batch_simd(&keys, &salts)
            .ok_or("crypt_batch_simd declined despite simd_usable")?;
        for (kc, sc) in keys.chunks(64).zip(salts.chunks(64)) {
            let mut k = [[0u8; 8]; 64];
            let mut s = [[0u8; 2]; 64];
            k.copy_from_slice(kc);
            s.copy_from_slice(sc);
            let scalar = crypt_batch_64(&k, &s);
            for l in 0..64 {
                if simd[sweep_checked % width] != scalar[l] {
                    return Err(format!(
                        "DES SIMD mismatch at sweep key {:02x?}",
                        keys[sweep_checked % width]
                    )
                    .into());
                }
                sweep_checked += 1;
            }
        }
    }
    println!(
        "DES_SIMD_TEST lanes={} random_checked={} sweep_checked={} mismatches=0",
        width, checked, sweep_checked
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use trip_core::keymap::counter_to_key;
    use trip_core::trip_sha1::trip_sha1;
    use trip_core::{generate, Trip};

    #[test]
    fn trip_b_bytes_matches_reference() {
        let mut state: u64 = 0x0123456789ABCDEF;
        for c in 0..5000u64 {
            let counter = c * 7919 + 13;
            let key = counter_to_key(counter, CHARSET, 12);
            let want = trip_sha1(&key);
            let got = trip_b_bytes(&key);
            assert_eq!(&got[..], want.as_bytes(), "counter {}", counter);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        }
        let _ = state;
    }

    #[test]
    fn cpu_engine_finds_oracle_hits() {
        // Scheme A over the oracle counter, single- and
        // multi-threaded, must return exactly the oracle hit.
        let pat_a = compile_all(&["^SHUN".to_string()], SchemeKind::A).unwrap();
        let flat_a = FlatPatterns::from_compiled(&pat_a);
        for threads in [1usize, 4] {
            let engine = CpuEngine::new(threads);
            let (hits, total, _) = engine
                .search_a_multi(7_000_000, 200_000, &KeySpace::Alnum62 { key_len: 8 }, &flat_a, &pat_a)
                .unwrap();
            assert_eq!(total as usize, hits.len());
            assert!(
                hits.contains(&(7_166_759, 0)),
                "threads {} hits {:?}",
                threads,
                hits
            );
            for &(counter, _) in &hits {
                let key = counter_to_key(counter, CHARSET, 8);
                match generate(&key) {
                    Trip::SchemeA(t) => assert!(t.starts_with("SHUN")),
                    other => panic!("unexpected {:?}", other),
                }
            }
        }
        // Scheme B oracle, same idea.
        let pat_b = compile_all(&["^SHUN".to_string()], SchemeKind::B).unwrap();
        let flat_b = FlatPatterns::from_compiled(&pat_b);
        let engine = CpuEngine::new(4);
        let (hits, _, _) = engine
            .search_b_multi(29_000_000, 1_000_000, &KeySpace::Alnum62 { key_len: 12 }, &flat_b, &pat_b)
            .unwrap();
        assert!(hits.contains(&(29_405_010, 0)), "hits {:?}", hits);
    }

    /// Phase 7 tail-batch gate, brute force: an awkward range
    /// (start 999, length 5,003 — not a multiple of 64, 128 or
    /// 256, and split across 3 threads) searched by both DES
    /// modes must reproduce exactly the hits a per-counter
    /// `generate()` walk finds. No hit may be duplicated or lost
    /// at batch or subrange boundaries.
    #[test]
    fn cpu_engine_a_awkward_range_matches_bruteforce() {
        let pats = compile_all(
            &["SH".to_string(), "^SHU".to_string(), "[Ss]HUN".to_string()],
            SchemeKind::A,
        )
        .unwrap();
        let flat = FlatPatterns::from_compiled(&pats);
        let (start, n) = (999u64, 5_003usize);
        let mut want: Vec<(u64, u32)> = Vec::new();
        for c in start..start + n as u64 {
            let key = counter_to_key(c, CHARSET, 8);
            if let Trip::SchemeA(t) = generate(&key) {
                for (pi, pat) in pats.iter().enumerate() {
                    if pat.matches(t.as_bytes()) {
                        want.push((c, pi as u32));
                    }
                }
            }
        }
        assert!(!want.is_empty(), "brute force found no hits to compare");
        let mut modes = vec![AMode::Scalar];
        if simd_usable() {
            modes.push(AMode::Simd);
        }
        for mode in modes {
            let engine = CpuEngine::with_a_mode(3, mode);
            let (hits, total, _) = engine.search_a_multi(start, n, &KeySpace::Alnum62 { key_len: 8 }, &flat, &pats).unwrap();
            assert_eq!(total as usize, hits.len());
            assert_eq!(hits, want, "mode {}", mode.label());
        }
    }

    /// Phase 8 gate: the fused path (digit planes + uniform
    /// salt + prefilter) must produce hit lists identical to
    /// the legacy byte-key path, in both DES modes, over an
    /// awkward range, a range straddling the 62^5 salt
    /// boundary (where fused batches decline and the two
    /// paths interleave), and the oracle neighbourhood.
    #[test]
    fn cpu_engine_a_fused_matches_legacy() {
        let pats = compile_all(
            &["SH".to_string(), "^SHU".to_string(), "[Ss]HUN".to_string()],
            SchemeKind::A,
        )
        .unwrap();
        let flat = FlatPatterns::from_compiled(&pats);
        let ranges = [
            (999u64, 5_003usize),
            (62u64.pow(5) - 100_000, 200_011usize),
            (7_000_003, 200_011),
        ];
        let mut modes = vec![AMode::Scalar];
        if simd_usable() {
            modes.push(AMode::Simd);
        }
        for mode in modes {
            for &(start, n) in &ranges {
                let legacy = CpuEngine {
                    threads: 3,
                    a_mode: mode,
                    b_mode: BMode::Shani,
                    fused: false,
                    prefilter: true,
                    b_match_index: true,
                    affinity: None,
                };
                let fused_e = CpuEngine {
                    threads: 3,
                    a_mode: mode,
                    b_mode: BMode::Shani,
                    fused: true,
                    prefilter: true,
                    b_match_index: true,
                    affinity: None,
                };
                let (h_legacy, _, _) =
                    legacy.search_a_multi(start, n, &KeySpace::Alnum62 { key_len: 8 }, &flat, &pats).unwrap();
                let (h_fused, _, _) =
                    fused_e.search_a_multi(start, n, &KeySpace::Alnum62 { key_len: 8 }, &flat, &pats).unwrap();
                assert_eq!(
                    h_fused, h_legacy,
                    "mode {} range {}+{}",
                    mode.label(),
                    start,
                    n
                );
            }
        }
    }

    /// Phase 12-1-lite topology helpers: whatever the platform
    /// reports must be internally consistent (representatives
    /// are one distinct in-range logical CPU per physical core),
    /// and pinning must engage exactly at the physical count.
    /// Written defensively: on machines whose topology cannot
    /// be determined the assertions are vacuous.
    #[test]
    fn topology_helpers_are_consistent() {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if let Some(n) = physical_core_count() {
            assert!(n >= 1 && n <= logical, "physical {} vs logical {}", n, logical);
            assert_eq!(default_threads(), n);
        } else {
            assert_eq!(default_threads(), logical);
        }
        if let (Some(n), Some(reps)) = (physical_core_count(), physical_core_representatives()) {
            assert_eq!(reps.len(), n, "one representative per physical core");
            for w in reps.windows(2) {
                assert!(w[0] < w[1], "representatives sorted and distinct: {:?}", reps);
            }
            assert!(reps.iter().all(|&c| c < logical), "reps in range: {:?}", reps);
            // Pinning engages at exactly the physical count...
            let pinned = CpuEngine::new(n);
            assert_eq!(pinned.affinity(), Some(reps.as_slice()));
            // ...and not at any other count.
            if n + 1 <= 2 * logical {
                assert_eq!(CpuEngine::new(n + 1).affinity(), None);
            }
            if n > 1 {
                assert_eq!(CpuEngine::new(n - 1).affinity(), None);
            }
        }
    }

    /// Phase 7 tail-batch gate, larger range: over an awkward
    /// 200,011-counter range the SIMD engine's hit set must equal
    /// the scalar engine's exactly (both at 3 threads).
    #[test]
    fn cpu_engine_a_modes_agree_on_awkward_range() {
        let pats = compile_all(
            &["SH".to_string(), "^SHU".to_string()],
            SchemeKind::A,
        )
        .unwrap();
        let flat = FlatPatterns::from_compiled(&pats);
        let scalar = CpuEngine::with_a_mode(3, AMode::Scalar);
        let (h_scalar, _, _) = scalar
            .search_a_multi(7_000_003, 200_011, &KeySpace::Alnum62 { key_len: 8 }, &flat, &pats)
            .unwrap();
        assert!(!h_scalar.is_empty());
        if simd_usable() {
            let simd = CpuEngine::with_a_mode(3, AMode::Simd);
            let (h_simd, _, _) = simd
                .search_a_multi(7_000_003, 200_011, &KeySpace::Alnum62 { key_len: 8 }, &flat, &pats)
                .unwrap();
            assert_eq!(h_scalar, h_simd);
        }
    }
}
