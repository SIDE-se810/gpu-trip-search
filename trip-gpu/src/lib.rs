//! Library form of the OpenCL host harness + session engine.
//!
//! Phase 4b refactor: everything the Phase 2/3/4a binary used
//! (the `Gpu` host type, the flattened pattern form, and the
//! `session` engine) lives here so the Tauri app (`app/`) drives
//! the exact same code as the `trip-gpu` CLI. The binary keeps
//! only the verify/bench/self-test mode functions.

pub mod bench;
pub mod cpu_engine;
pub mod session;

use ocl::{flags, Buffer, Context, Device, Kernel, Platform, Program, Queue};
use std::time::{Duration, Instant};
use trip_core::keyspace::{KeySpace, Segment, SjisSpace};

pub const KEY_LEN: usize = 12;
pub const KEY_LEN_A: usize = 8;
pub(crate) const KERNEL_SRC: &str = include_str!("../../kernels/scheme_b.cl");
pub(crate) const KERNEL_SRC_A: &str = include_str!("../../kernels/scheme_a.cl");
pub(crate) const HIT_CAPACITY: u32 = 1 << 20;

pub type GpuResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Flattened compiled pattern list for the multi-pattern kernels
/// (Phase 4a): the `trip_core::pattern` compiled form with masks
/// zero-padded to the trip length, pattern-major.
pub struct FlatPatterns {
    pub anchors: Vec<u32>,
    pub plens: Vec<u32>,
    pub masks: Vec<u64>,
    pub trip_len: usize,
    pub count: usize,
}

impl FlatPatterns {
    pub fn from_compiled(
        compiled: &[trip_core::pattern::CompiledPattern],
    ) -> FlatPatterns {
        let trip_len = compiled.first().map(|c| c.trip_len).unwrap_or(0);
        let mut masks = Vec::with_capacity(compiled.len() * trip_len);
        for (i, c) in compiled.iter().enumerate() {
            masks.extend_from_slice(&c.masks);
            masks.resize((i + 1) * trip_len, 0);
        }
        FlatPatterns {
            anchors: compiled.iter().map(|c| c.anchor.kernel_code()).collect(),
            plens: compiled.iter().map(|c| c.len() as u32).collect(),
            masks,
            trip_len,
            count: compiled.len(),
        }
    }
}

pub struct Gpu {
    queue: Queue,
    program: Program,
    program_a: Program,
    /// Phase 13b: cached SJIS launch buffers. Rebuilding them
    /// per segment launch costs ~12 MB of device allocation
    /// (the hit buffers) plus a ~14 KB table upload; under the
    /// Phase 13 shape-major order a 2^28 chunk was a single
    /// launch, but the interleaved order splits it into up to
    /// ~233 segment launches, which made that overhead worth
    /// ~20% of GPU SJIS throughput. The buffers depend only on
    /// the key space (tables + per-shape parameters) and on the
    /// pattern set, so they are cached under content
    /// fingerprints. Host-side plumbing only — the OpenCL
    /// kernels are unchanged.
    sjis_cache: std::sync::Mutex<SjisLaunchCache>,
}

/// Per-space / per-pattern-set device buffers for the SJIS
/// kernels, keyed by content fingerprint (see
/// [`sjis_space_fingerprint`] / [`flat_fingerprint`]).
/// Built kernel objects are cached too: creating one per
/// segment launch (clCreateKernel + 17 argument sets) turned
/// out to cost ~0.17 ms — the dominant share of the interleave
/// overhead — so a kernel is built once per (scheme, shape,
/// work-group variant) with its buffer arguments bound, and a
/// launch only re-sets the two scalar arguments (local start
/// and counter base) and the global work size. The kernel
/// cache is dropped whenever a fingerprint changes, since the
/// kernels reference the cached buffers.
#[derive(Default)]
struct SjisLaunchCache {
    space_fp: u64,
    tables_buf: Option<std::sync::Arc<Buffer<u8>>>,
    shape_bufs: std::collections::HashMap<usize, std::sync::Arc<SjisShapeBufs>>,
    flat_fp: u64,
    hit_bufs: Option<std::sync::Arc<SjisHitBufs>>,
    kernels: std::collections::HashMap<(bool, usize, bool), Kernel>,
}

type SjisHitBufs = (
    Buffer<u64>,
    Buffer<u32>,
    Buffer<u32>,
    Buffer<u32>,
    Buffer<u32>,
    Buffer<u64>,
);
type SjisShapeBufs = (Buffer<u32>, Buffer<u8>, Buffer<u8>, Buffer<u32>, u32);

fn fnv1a(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

/// Fingerprint of everything the SJIS device buffers are
/// built from (tables + shape parameters), so a cached buffer
/// set is never reused for a different space.
fn sjis_space_fingerprint(space: &SjisSpace) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    fnv1a(&mut h, &space.byte_len.to_le_bytes());
    fnv1a(&mut h, &[space.lone_lead as u8]);
    let t = &space.tables;
    fnv1a(&mut h, &(t.singles_first.len() as u64).to_le_bytes());
    fnv1a(&mut h, &t.singles_first);
    fnv1a(&mut h, &t.singles);
    for p in &t.pairs {
        fnv1a(&mut h, p);
    }
    fnv1a(&mut h, &t.leads);
    for s in &space.shapes {
        fnv1a(&mut h, &s.widths);
        for r in &s.radices {
            fnv1a(&mut h, &r.to_le_bytes());
        }
    }
    h
}

/// Fingerprint of the pattern-set buffers (anchors / plens /
/// masks).
fn flat_fingerprint(flat: &FlatPatterns) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    fnv1a(&mut h, &(flat.count as u64).to_le_bytes());
    fnv1a(&mut h, &(flat.trip_len as u64).to_le_bytes());
    for a in &flat.anchors {
        fnv1a(&mut h, &a.to_le_bytes());
    }
    for p in &flat.plens {
        fnv1a(&mut h, &p.to_le_bytes());
    }
    for m in &flat.masks {
        fnv1a(&mut h, &m.to_le_bytes());
    }
    h
}

/// The session-engine backend view of the OpenCL host (Phase 6):
/// forwards to the Phase 4a multi-pattern kernel methods, with
/// the work-group choice the session loop used to make inline
/// (explicit local size when the chunk is a multiple of it,
/// driver-chosen otherwise).
impl session::ChunkBackend for Gpu {
    fn search_b_multi(
        &self,
        start: u64,
        n: usize,
        space: &KeySpace,
        flat: &FlatPatterns,
        _compiled: &[trip_core::pattern::CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, std::time::Duration), Box<dyn std::error::Error>> {
        match space {
            KeySpace::Alnum62 { key_len } => {
                let local = if n % 256 == 0 { Some(256) } else { None };
                Ok(self.search_b_multi(start, n, *key_len as u32, flat, local)?)
            }
            // Phase 13: one kernel launch per shape segment —
            // each launch is a uniform mixed-radix batch (the
            // shape model's whole point). Phase 13b: the
            // segment launches of one call are enqueued
            // back-to-back and read back once (see
            // sjis_launch_batch).
            KeySpace::Sjis(sp) | KeySpace::Symbols(sp) => Ok(self.sjis_launch_batch(
                false,
                sp,
                &sp.segments(start, n as u64),
                flat,
            )?),
        }
    }

    fn search_a_multi(
        &self,
        start: u64,
        n: usize,
        space: &KeySpace,
        flat: &FlatPatterns,
        _compiled: &[trip_core::pattern::CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, std::time::Duration), Box<dyn std::error::Error>> {
        match space {
            KeySpace::Alnum62 { .. } => {
                let local = if n % 64 == 0 { Some(64) } else { None };
                Ok(self.search_a_fast_multi(start, n, flat, local)?)
            }
            KeySpace::Sjis(sp) | KeySpace::Symbols(sp) => Ok(self.sjis_launch_batch(
                true,
                sp,
                &sp.segments(start, n as u64),
                flat,
            )?),
        }
    }
}

/// Pick a (platform, device) pair for [`Gpu::new_select`].
///
/// - `None` / empty: first device of the default platform (the
///   Phase 2-4 behaviour on ykdesk).
/// - `"cpu"` / `"gpu"`: first device of that type across all
///   platforms (the Linux/POCL path on Mint and muse-node).
/// - anything else: first device whose name contains the string
///   (case-insensitive), e.g. `"pocl"` or `"7800"`.
fn select_device(pref: Option<&str>) -> GpuResult<(Platform, Device)> {
    let pref = pref.map(str::trim).filter(|s| !s.is_empty());
    let pref = match pref {
        None => {
            let platform = Platform::default();
            let device = Device::first(platform)?;
            return Ok((platform, device));
        }
        Some(p) => p.to_string(),
    };
    let lower = pref.to_lowercase();
    let type_filter = match lower.as_str() {
        "cpu" => Some(flags::DEVICE_TYPE_CPU),
        "gpu" => Some(flags::DEVICE_TYPE_GPU),
        _ => None,
    };
    for platform in Platform::list() {
        let want = type_filter.unwrap_or(flags::DEVICE_TYPE_ALL);
        let devices = match Device::list(platform, Some(want)) {
            Ok(d) => d,
            Err(_) => continue,
        };
        for device in devices {
            if type_filter.is_some() {
                return Ok((platform, device));
            }
            let name = device.name().unwrap_or_default();
            if name.to_lowercase().contains(&lower) {
                return Ok((platform, device));
            }
        }
    }
    Err(format!("no OpenCL device matches device preference '{}'", pref).into())
}

/// Name of the device [`Gpu::new`] would select, without
/// building a context or compiling kernels (Phase 23). The GUI
/// header label asks this at startup; the returned string is the
/// same `device.name()` a constructed `Gpu` reports, from the
/// same selection logic, so it cannot drift from the name the
/// benchmark panel shows.
pub fn default_device_name() -> GpuResult<String> {
    let (_platform, device) = select_device(None)?;
    Ok(device.name()?)
}

/// CPU topology for the GUI's thread slider (Phase 24):
/// `(physical cores, logical processors)`. The physical count
/// is exactly [`cpu_engine::default_threads`] — the same value
/// the CLI defaults to — so the GUI's initial thread count and
/// the CLI's cannot drift; the logical count is
/// `available_parallelism`. Pure OS queries, no engine state.
pub fn cpu_topology() -> (usize, usize) {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    (cpu_engine::default_threads(), logical)
}

impl Gpu {
    pub fn new() -> GpuResult<(Gpu, String)> {
        Self::new_select(None)
    }

    /// Construct with an explicit device preference (see
    /// [`select_device`]). The CLI passes the `TRIP_DEVICE`
    /// environment variable here; `None` keeps the original
    /// default-device behaviour.
    pub fn new_select(pref: Option<&str>) -> GpuResult<(Gpu, String)> {
        let (platform, device) = select_device(pref)?;
        let name = device.name()?;
        let context = Context::builder()
            .platform(platform)
            .devices(device)
            .build()?;
        let queue = Queue::new(&context, device, None)?;
        let program = Program::builder()
            .src(KERNEL_SRC)
            .devices(device)
            .build(&context)?;
        let program_a = Program::builder()
            .src(KERNEL_SRC_A)
            .devices(device)
            .build(&context)?;
        Ok((
            Gpu {
                queue,
                program,
                program_a,
                sjis_cache: std::sync::Mutex::new(SjisLaunchCache::default()),
            },
            name,
        ))
    }

    /// Run dump_b for `counters`, returning one 12-char trip per counter.
    pub fn dump(&self, counters: &[u64]) -> GpuResult<Vec<String>> {
        let n = counters.len();
        let in_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(n)
            .copy_host_slice(counters)
            .build()?;
        let out_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(n * KEY_LEN)
            .build()?;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("dump_b")
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&in_buf)
            .arg(&out_buf)
            .arg(KEY_LEN as u32)
            .build()?;
        unsafe {
            kernel.enq()?;
        }
        let mut raw = vec![0u8; n * KEY_LEN];
        out_buf.read(&mut raw).enq()?;
        self.queue.finish()?;
        Ok(raw
            .chunks_exact(KEY_LEN)
            .map(|c| String::from_utf8_lossy(c).into_owned())
            .collect())
    }

    /// Run search_b over [start, start+n). Returns (stored hits,
    /// total hit count reported by the kernel, kernel wall time).
    pub fn search(
        &self,
        start: u64,
        n: usize,
        expected: &[u8; 12],
        mask: &[u8; 12],
        local_size: Option<usize>,
    ) -> GpuResult<(Vec<u64>, u32, Duration)> {
        if let Some(wg) = local_size {
            if n % wg != 0 {
                return Err(format!(
                    "search range {} is not a multiple of work-group size {}",
                    n, wg
                )
                .into());
            }
        }
        let hits_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let count_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .copy_host_slice(&[0u32])
            .build()?;
        let exp_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(12)
            .copy_host_slice(expected.as_slice())
            .build()?;
        let mask_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(12)
            .copy_host_slice(mask.as_slice())
            .build()?;
        let mut builder = Kernel::builder();
        builder
            .program(&self.program)
            .name("search_b")
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&hits_buf)
            .arg(&count_buf)
            .arg(start)
            .arg(KEY_LEN as u32)
            .arg(&exp_buf)
            .arg(&mask_buf)
            .arg(HIT_CAPACITY);
        if let Some(wg) = local_size {
            builder.local_work_size(wg);
        }
        let kernel = builder.build()?;
        let t0 = Instant::now();
        unsafe {
            kernel.enq()?;
        }
        self.queue.finish()?;
        let elapsed = t0.elapsed();
        let mut count = vec![0u32; 1];
        count_buf.read(&mut count).enq()?;
        let stored = count[0].min(HIT_CAPACITY);
        let mut hits = vec![0u64; HIT_CAPACITY as usize];
        if stored > 0 {
            hits_buf.read(&mut hits).enq()?;
            self.queue.finish()?;
            hits.truncate(stored as usize);
        } else {
            hits.clear();
        }
        Ok((hits, count[0], elapsed))
    }

    /// Run dump_a / dump_a_fast for `counters`, returning one 10-char
    /// trip per counter.
    pub fn dump_a(&self, counters: &[u64], fast: bool) -> GpuResult<Vec<String>> {
        let n = counters.len();
        let in_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(n)
            .copy_host_slice(counters)
            .build()?;
        let out_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(n * 10)
            .build()?;
        let kernel = Kernel::builder()
            .program(&self.program_a)
            .name(if fast { "dump_a_fast" } else { "dump_a" })
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&in_buf)
            .arg(&out_buf)
            .build()?;
        unsafe {
            kernel.enq()?;
        }
        let mut raw = vec![0u8; n * 10];
        out_buf.read(&mut raw).enq()?;
        self.queue.finish()?;
        Ok(raw
            .chunks_exact(10)
            .map(|c| String::from_utf8_lossy(c).into_owned())
            .collect())
    }

    /// Run dump_a_keys / dump_a_keys_fast over flat keys of exactly
    /// 8 bytes each, returning one 10-char trip per key.
    pub fn dump_a_keys(&self, keys: &[u8], fast: bool) -> GpuResult<Vec<String>> {
        let n = keys.len() / KEY_LEN_A;
        let in_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(keys.len())
            .copy_host_slice(keys)
            .build()?;
        let out_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(n * 10)
            .build()?;
        let kernel = Kernel::builder()
            .program(&self.program_a)
            .name(if fast { "dump_a_keys_fast" } else { "dump_a_keys" })
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&in_buf)
            .arg(&out_buf)
            .build()?;
        unsafe {
            kernel.enq()?;
        }
        let mut raw = vec![0u8; n * 10];
        out_buf.read(&mut raw).enq()?;
        self.queue.finish()?;
        Ok(raw
            .chunks_exact(10)
            .map(|c| String::from_utf8_lossy(c).into_owned())
            .collect())
    }

    /// Run search_a / search_a_fast over [start, start+n). Returns
    /// (stored hits, total hit count, kernel wall time).
    pub fn search_a(
        &self,
        start: u64,
        n: usize,
        expected: &[u8; 10],
        mask: &[u8; 10],
        local_size: Option<usize>,
        fast: bool,
    ) -> GpuResult<(Vec<u64>, u32, Duration)> {
        if let Some(wg) = local_size {
            if n % wg != 0 {
                return Err(format!(
                    "search range {} is not a multiple of work-group size {}",
                    n, wg
                )
                .into());
            }
        }
        let hits_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let count_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .copy_host_slice(&[0u32])
            .build()?;
        let exp_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(10)
            .copy_host_slice(expected.as_slice())
            .build()?;
        let mask_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(10)
            .copy_host_slice(mask.as_slice())
            .build()?;
        let mut builder = Kernel::builder();
        builder
            .program(&self.program_a)
            .name(if fast { "search_a_fast" } else { "search_a" })
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&hits_buf)
            .arg(&count_buf)
            .arg(start)
            .arg(&exp_buf)
            .arg(&mask_buf)
            .arg(HIT_CAPACITY);
        if let Some(wg) = local_size {
            builder.local_work_size(wg);
        }
        let kernel = builder.build()?;
        let t0 = Instant::now();
        unsafe {
            kernel.enq()?;
        }
        self.queue.finish()?;
        let elapsed = t0.elapsed();
        let mut count = vec![0u32; 1];
        count_buf.read(&mut count).enq()?;
        let stored = count[0].min(HIT_CAPACITY);
        let mut hits = vec![0u64; HIT_CAPACITY as usize];
        if stored > 0 {
            hits_buf.read(&mut hits).enq()?;
            self.queue.finish()?;
            hits.truncate(stored as usize);
        } else {
            hits.clear();
        }
        Ok((hits, count[0], elapsed))
    }

    /// Run search_b_multi over [start, start+n) with a compiled
    /// pattern list (Phase 4a). Returns ((counter, pattern index)
    /// pairs in kernel append order, total hit count, wall time).
    pub fn search_b_multi(
        &self,
        start: u64,
        n: usize,
        key_len: u32,
        flat: &FlatPatterns,
        local_size: Option<usize>,
    ) -> GpuResult<(Vec<(u64, u32)>, u32, Duration)> {
        if let Some(wg) = local_size {
            if n % wg != 0 {
                return Err(format!(
                    "search range {} is not a multiple of work-group size {}",
                    n, wg
                )
                .into());
            }
        }
        let hits_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let pat_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let count_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .copy_host_slice(&[0u32])
            .build()?;
        let anchors_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.count)
            .copy_host_slice(&flat.anchors)
            .build()?;
        let plens_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.count)
            .copy_host_slice(&flat.plens)
            .build()?;
        let masks_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.masks.len())
            .copy_host_slice(&flat.masks)
            .build()?;
        let mut builder = Kernel::builder();
        builder
            .program(&self.program)
            .name("search_b_multi")
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&hits_buf)
            .arg(&pat_buf)
            .arg(&count_buf)
            .arg(start)
            .arg(key_len)
            .arg(flat.count as u32)
            .arg(&anchors_buf)
            .arg(&plens_buf)
            .arg(&masks_buf)
            .arg(HIT_CAPACITY);
        if let Some(wg) = local_size {
            builder.local_work_size(wg);
        }
        let kernel = builder.build()?;
        let t0 = Instant::now();
        unsafe {
            kernel.enq()?;
        }
        self.queue.finish()?;
        let elapsed = t0.elapsed();
        let mut count = vec![0u32; 1];
        count_buf.read(&mut count).enq()?;
        let stored = count[0].min(HIT_CAPACITY) as usize;
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        if stored > 0 {
            let mut hits = vec![0u64; HIT_CAPACITY as usize];
            let mut pats = vec![0u32; HIT_CAPACITY as usize];
            hits_buf.read(&mut hits).enq()?;
            pat_buf.read(&mut pats).enq()?;
            self.queue.finish()?;
            pairs = hits
                .into_iter()
                .zip(pats)
                .take(stored)
                .collect();
        }
        Ok((pairs, count[0], elapsed))
    }

    /// Run search_a_fast_multi over [start, start+n) (Phase 4a,
    /// SP-table kernel). Same return shape as search_b_multi.
    pub fn search_a_fast_multi(
        &self,
        start: u64,
        n: usize,
        flat: &FlatPatterns,
        local_size: Option<usize>,
    ) -> GpuResult<(Vec<(u64, u32)>, u32, Duration)> {
        if let Some(wg) = local_size {
            if n % wg != 0 {
                return Err(format!(
                    "search range {} is not a multiple of work-group size {}",
                    n, wg
                )
                .into());
            }
        }
        let hits_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let pat_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let count_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .copy_host_slice(&[0u32])
            .build()?;
        let anchors_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.count)
            .copy_host_slice(&flat.anchors)
            .build()?;
        let plens_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.count)
            .copy_host_slice(&flat.plens)
            .build()?;
        let masks_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.masks.len())
            .copy_host_slice(&flat.masks)
            .build()?;
        let mut builder = Kernel::builder();
        builder
            .program(&self.program_a)
            .name("search_a_fast_multi")
            .queue(self.queue.clone())
            .global_work_size(n)
            .arg(&hits_buf)
            .arg(&pat_buf)
            .arg(&count_buf)
            .arg(start)
            .arg(flat.count as u32)
            .arg(&anchors_buf)
            .arg(&plens_buf)
            .arg(&masks_buf)
            .arg(HIT_CAPACITY);
        if let Some(wg) = local_size {
            builder.local_work_size(wg);
        }
        let kernel = builder.build()?;
        let t0 = Instant::now();
        unsafe {
            kernel.enq()?;
        }
        self.queue.finish()?;
        let elapsed = t0.elapsed();
        let mut count = vec![0u32; 1];
        count_buf.read(&mut count).enq()?;
        let stored = count[0].min(HIT_CAPACITY) as usize;
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        if stored > 0 {
            let mut hits = vec![0u64; HIT_CAPACITY as usize];
            let mut pats = vec![0u32; HIT_CAPACITY as usize];
            hits_buf.read(&mut hits).enq()?;
            pat_buf.read(&mut pats).enq()?;
            self.queue.finish()?;
            pairs = hits
                .into_iter()
                .zip(pats)
                .take(stored)
                .collect();
        }
        Ok((pairs, count[0], elapsed))
    }

    // -----------------------------------------------------------------
    // Phase 13: SJIS multi-pattern kernels. One launch covers ONE
    // shape segment of an SjisSpace; the per-position parameter
    // arrays describe the shape, and the byte table is the space's
    // tables concatenated as singles_first ++ singles ++ pairs
    // (flattened) ++ leads, matching the kernels' table_off
    // convention.
    // -----------------------------------------------------------------

    /// The space's byte table (singles_first ++ singles ++
    /// pairs ++ leads), shared by all shapes of the space.
    fn sjis_tables_buffer(&self, space: &SjisSpace) -> GpuResult<Buffer<u8>> {
        let t = &space.tables;
        let mut tables: Vec<u8> = Vec::new();
        tables.extend_from_slice(&t.singles_first);
        tables.extend_from_slice(&t.singles);
        for p in t.pairs.iter() {
            tables.extend_from_slice(p);
        }
        tables.extend_from_slice(&t.leads);
        let tables_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(tables.len())
            .copy_host_slice(&tables)
            .build()?;
        Ok(tables_buf)
    }

    /// One shape's parameter arrays (radix / width / byte
    /// offset / table offset per position).
    fn sjis_shape_param_buffers(
        &self,
        space: &SjisSpace,
        shape_idx: usize,
    ) -> GpuResult<SjisShapeBufs> {
        let t = &space.tables;
        let singles_off = t.singles_first.len() as u32;
        let pairs_off = singles_off + t.singles.len() as u32;
        let leads_off = pairs_off + (t.pairs.len() * 2) as u32;
        let shape = &space.shapes[shape_idx];
        let npos = shape.widths.len();
        let mut radix = Vec::with_capacity(npos);
        let mut width = Vec::with_capacity(npos);
        let mut byte_off = Vec::with_capacity(npos);
        let mut table_off = Vec::with_capacity(npos);
        for (i, &w) in shape.widths.iter().enumerate() {
            radix.push(shape.radices[i]);
            width.push(w);
            byte_off.push(shape.byte_offsets[i] as u8);
            table_off.push(match w {
                1 => {
                    if i == 0 {
                        0
                    } else {
                        singles_off
                    }
                }
                2 => pairs_off,
                _ => leads_off,
            });
        }
        let radix_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(radix.len())
            .copy_host_slice(&radix)
            .build()?;
        let width_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(width.len())
            .copy_host_slice(&width)
            .build()?;
        let byte_off_buf: Buffer<u8> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(byte_off.len())
            .copy_host_slice(&byte_off)
            .build()?;
        let table_off_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(table_off.len())
            .copy_host_slice(&table_off)
            .build()?;
        Ok((radix_buf, width_buf, byte_off_buf, table_off_buf, npos as u32))
    }

    fn sjis_hit_buffers(&self, flat: &FlatPatterns) -> GpuResult<SjisHitBufs> {
        let hits_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let pat_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_WRITE_ONLY)
            .len(HIT_CAPACITY as usize)
            .build()?;
        let count_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .copy_host_slice(&[0u32])
            .build()?;
        let anchors_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.count)
            .copy_host_slice(&flat.anchors)
            .build()?;
        let plens_buf: Buffer<u32> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.count)
            .copy_host_slice(&flat.plens)
            .build()?;
        let masks_buf: Buffer<u64> = Buffer::builder()
            .queue(self.queue.clone())
            .flags(flags::MEM_READ_ONLY)
            .len(flat.masks.len())
            .copy_host_slice(&flat.masks)
            .build()?;
        Ok((hits_buf, pat_buf, count_buf, anchors_buf, plens_buf, masks_buf))
    }

    fn sjis_read_pairs(
        &self,
        hits_buf: &Buffer<u64>,
        pat_buf: &Buffer<u32>,
        count_buf: &Buffer<u32>,
    ) -> GpuResult<(Vec<(u64, u32)>, u32)> {
        let mut count = vec![0u32; 1];
        count_buf.read(&mut count).enq()?;
        let stored = count[0].min(HIT_CAPACITY) as usize;
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        if stored > 0 {
            let mut hits = vec![0u64; HIT_CAPACITY as usize];
            let mut pats = vec![0u32; HIT_CAPACITY as usize];
            hits_buf.read(&mut hits).enq()?;
            pat_buf.read(&mut pats).enq()?;
            self.queue.finish()?;
            pairs = hits.into_iter().zip(pats).take(stored).collect();
        }
        Ok((pairs, count[0]))
    }

    /// Batched SJIS segment launches (Phase 13; buffer/kernel
    /// caching and launch pipelining added in Phase 13b — see
    /// [`Gpu::sjis_cache`]). All segment kernels of one call
    /// are enqueued back-to-back, sharing the cached hit
    /// buffers (the kernels append through the atomic counter),
    /// and read back once at the end. Phase 13 instead finished
    /// the queue and read back after EVERY segment; that was
    /// free under the shape-major order (one segment per call),
    /// but the interleaved order splits a 2^28-key call into up
    /// to ~233 segments and the synchronise-per-segment cost
    /// measured ~0.17 ms each (~-20% GPU SJIS throughput even
    /// after buffer and kernel-object caching). Hits carry
    /// GLOBAL counters and stay grouped by segment (in-order
    /// queue). Stored hits are capped at HIT_CAPACITY per call
    /// with the raw match count kept exact — the same overflow
    /// behaviour the 62-mode GPU path has always had per chunk
    /// (the kernels count every match; only slots < capacity
    /// are stored).
    fn sjis_launch_batch(
        &self,
        scheme_a: bool,
        space: &SjisSpace,
        segs: &[Segment],
        flat: &FlatPatterns,
    ) -> GpuResult<(Vec<(u64, u32)>, u32, Duration)> {
        let t0 = Instant::now();
        if segs.is_empty() {
            return Ok((Vec::new(), 0, t0.elapsed()));
        }
        let wg_unit: u64 = if scheme_a { 64 } else { 256 };
        let mut cache = self.sjis_cache.lock().unwrap();
        let fp = sjis_space_fingerprint(space);
        if cache.space_fp != fp {
            cache.tables_buf = Some(std::sync::Arc::new(self.sjis_tables_buffer(space)?));
            cache.shape_bufs.clear();
            cache.kernels.clear();
            cache.space_fp = fp;
        }
        for seg in segs {
            if !cache.shape_bufs.contains_key(&seg.shape) {
                let bufs = self.sjis_shape_param_buffers(space, seg.shape)?;
                cache.shape_bufs.insert(seg.shape, std::sync::Arc::new(bufs));
            }
        }
        let ffp = flat_fingerprint(flat);
        if cache.flat_fp != ffp {
            cache.hit_bufs = Some(std::sync::Arc::new(self.sjis_hit_buffers(flat)?));
            cache.kernels.clear();
            cache.flat_fp = ffp;
        }
        // Clone the Arc handles so the kernel map below can be
        // borrowed mutably while the buffers stay alive.
        let tables_arc = cache.tables_buf.as_ref().unwrap().clone();
        let hit_arc = cache.hit_bufs.as_ref().unwrap().clone();
        let tables_buf: &Buffer<u8> = &tables_arc;
        let (hits_buf, pat_buf, count_buf, anchors_buf, plens_buf, masks_buf) = &*hit_arc;
        // Reset the shared hit counter once for the whole batch
        // (the Phase 13 code got a fresh zeroed buffer per
        // launch instead).
        count_buf.write(&[0u32][..]).enq()?;
        for seg in segs {
            let n = seg.count as usize;
            let local_size = if seg.count % wg_unit == 0 {
                Some(wg_unit as usize)
            } else {
                None
            };
            let shape_arc = cache.shape_bufs.get(&seg.shape).unwrap().clone();
            let (radix_buf, width_buf, byte_off_buf, table_off_buf, npos) = &*shape_arc;
            let counter_base = seg.global_start - seg.local_start;
            // Kernel object: built once per (scheme, shape,
            // work-group variant) with every buffer argument
            // bound; a launch re-sets only arguments 3/4 (the
            // scalars) and the global work size.
            let kkey = (scheme_a, seg.shape, local_size.is_some());
            if !cache.kernels.contains_key(&kkey) {
                let mut builder = Kernel::builder();
                builder
                    .program(if scheme_a { &self.program_a } else { &self.program })
                    .name(if scheme_a {
                        "search_a_multi_sjis"
                    } else {
                        "search_b_multi_sjis"
                    })
                    .queue(self.queue.clone())
                    .global_work_size(n)
                    .arg(hits_buf)
                    .arg(pat_buf)
                    .arg(count_buf)
                    .arg(seg.local_start)
                    .arg(counter_base)
                    .arg(space.byte_len as u32)
                    .arg(flat.count as u32)
                    .arg(anchors_buf)
                    .arg(plens_buf)
                    .arg(masks_buf)
                    .arg(HIT_CAPACITY)
                    .arg(tables_buf)
                    .arg(radix_buf)
                    .arg(width_buf)
                    .arg(byte_off_buf)
                    .arg(table_off_buf)
                    .arg(*npos);
                if let Some(wg) = local_size {
                    builder.local_work_size(wg);
                }
                let built = builder.build()?;
                cache.kernels.insert(kkey, built);
            }
            let kernel = cache.kernels.get_mut(&kkey).unwrap();
            kernel.set_arg(3, seg.local_start)?;
            kernel.set_arg(4, counter_base)?;
            kernel.set_default_global_work_size(ocl::SpatialDims::One(n));
            // Enqueue only — no finish/readback per segment;
            // the queue keeps the GPU fed across segments.
            unsafe {
                kernel.enq()?;
            }
        }
        let (pairs, total) = self.sjis_read_pairs(hits_buf, pat_buf, count_buf)?;
        Ok((pairs, total, t0.elapsed()))
    }

    /// Run search_b_multi_sjis over one shape segment (Phase 13).
    /// Same return shape as [`Gpu::search_b_multi`]; hits carry
    /// GLOBAL counters.
    pub fn search_b_multi_sjis(
        &self,
        space: &SjisSpace,
        seg: &Segment,
        flat: &FlatPatterns,
        local_size: Option<usize>,
    ) -> GpuResult<(Vec<(u64, u32)>, u32, Duration)> {
        if let Some(wg) = local_size {
            if seg.count % wg as u64 != 0 {
                return Err(format!(
                    "search range {} is not a multiple of work-group size {}",
                    seg.count, wg
                )
                .into());
            }
        }
        self.sjis_launch_batch(false, space, std::slice::from_ref(seg), flat)
    }

    /// Run search_a_multi_sjis over one shape segment (Phase 13,
    /// SP-table fast kernel). Same return shape as
    /// [`Gpu::search_a_fast_multi`]; hits carry GLOBAL counters.
    pub fn search_a_multi_sjis(
        &self,
        space: &SjisSpace,
        seg: &Segment,
        flat: &FlatPatterns,
        local_size: Option<usize>,
    ) -> GpuResult<(Vec<(u64, u32)>, u32, Duration)> {
        if let Some(wg) = local_size {
            if seg.count % wg as u64 != 0 {
                return Err(format!(
                    "search range {} is not a multiple of work-group size {}",
                    seg.count, wg
                )
                .into());
            }
        }
        self.sjis_launch_batch(true, space, std::slice::from_ref(seg), flat)
    }
}
