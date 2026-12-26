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
        key_len: u32,
        flat: &FlatPatterns,
        _compiled: &[trip_core::pattern::CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, std::time::Duration), Box<dyn std::error::Error>> {
        let local = if n % 256 == 0 { Some(256) } else { None };
        Ok(self.search_b_multi(start, n, key_len, flat, local)?)
    }

    fn search_a_multi(
        &self,
        start: u64,
        n: usize,
        flat: &FlatPatterns,
        _compiled: &[trip_core::pattern::CompiledPattern],
    ) -> Result<(Vec<(u64, u32)>, u32, std::time::Duration), Box<dyn std::error::Error>> {
        let local = if n % 64 == 0 { Some(64) } else { None };
        Ok(self.search_a_fast_multi(start, n, flat, local)?)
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
}
