//! Startup-only group inventory. Private boot and device identities are used
//! for grouping and never serialized.
//!
//! Port of `zig/src/core/benchmark_group.zig` (180 lines). Upstream's
//! allocator and `std.Io` parameters are gone: `probe` reads the host through
//! the safe [`HostProbe`] trait, and the CUDA/Metal adapters take safe
//! contexts, communicators and links in place of opaque pointers. The Metal
//! wait polls the link's own acquire-loaded hello word and never consults a
//! clock or a new deadline.

use serde::Serialize;
use sha2::{Digest, Sha256};

/// The most ranks a loaded group carries.
///
/// Upstream: `benchmark_group.zig:6  pub const max_ranks`.
pub const MAX_RANKS: usize = 8;

/// One rank's fixed-size private wire record (upstream's `extern struct`):
/// 320 bytes, native-endian words, no padding.
///
/// Upstream: `benchmark_group.zig:7  pub const Wire`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wire {
    pub rank: u32,
    pub world: u32,
    pub node: [u8; 32],
    pub device: [u8; 16],
    pub device_known: u32,
    pub cpu: [u8; 120],
    pub gpu: [u8; 120],
    pub reserved: u32,
    pub memory: u64,
    pub gpu_memory: u64,
}

impl Default for Wire {
    fn default() -> Wire {
        Wire {
            rank: 0,
            world: 0,
            node: [0; 32],
            device: [0; 16],
            device_known: 0,
            cpu: [0; 120],
            gpu: [0; 120],
            reserved: 0,
            memory: 0,
            gpu_memory: 0,
        }
    }
}

/// The wire record's exact byte size (upstream `@sizeOf(Wire)`, 320).
pub const WIRE_SIZE: usize = 320;

const _: () = {
    assert!(std::mem::size_of::<Wire>() == WIRE_SIZE);
    assert!(std::mem::offset_of!(Wire, world) == 4);
    assert!(std::mem::offset_of!(Wire, node) == 8);
    assert!(std::mem::offset_of!(Wire, device) == 40);
    assert!(std::mem::offset_of!(Wire, device_known) == 56);
    assert!(std::mem::offset_of!(Wire, cpu) == 60);
    assert!(std::mem::offset_of!(Wire, gpu) == 180);
    assert!(std::mem::offset_of!(Wire, reserved) == 300);
    assert!(std::mem::offset_of!(Wire, memory) == 304);
    assert!(std::mem::offset_of!(Wire, gpu_memory) == 312);
};

impl Wire {
    /// The record's fixed 320 bytes, as upstream's `std.mem.asBytes` lays
    /// them out for the Metal window.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WIRE_SIZE] {
        let mut out = [0u8; WIRE_SIZE];
        out[0..4].copy_from_slice(&self.rank.to_ne_bytes());
        out[4..8].copy_from_slice(&self.world.to_ne_bytes());
        out[8..40].copy_from_slice(&self.node);
        out[40..56].copy_from_slice(&self.device);
        out[56..60].copy_from_slice(&self.device_known.to_ne_bytes());
        out[60..180].copy_from_slice(&self.cpu);
        out[180..300].copy_from_slice(&self.gpu);
        out[300..304].copy_from_slice(&self.reserved.to_ne_bytes());
        out[304..312].copy_from_slice(&self.memory.to_ne_bytes());
        out[312..320].copy_from_slice(&self.gpu_memory.to_ne_bytes());
        out
    }

    /// The record encoded in `bytes` (exactly [`WIRE_SIZE`] bytes), as
    /// upstream's `std.mem.bytesToValue`.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Wire> {
        if bytes.len() != WIRE_SIZE {
            return None;
        }
        let u32_at = |off: usize| -> Option<u32> {
            Some(u32::from_ne_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
        };
        let u64_at = |off: usize| -> Option<u64> {
            Some(u64::from_ne_bytes(bytes.get(off..off + 8)?.try_into().ok()?))
        };
        Some(Wire {
            rank: u32_at(0)?,
            world: u32_at(4)?,
            node: bytes.get(8..40)?.try_into().ok()?,
            device: bytes.get(40..56)?.try_into().ok()?,
            device_known: u32_at(56)?,
            cpu: bytes.get(60..180)?.try_into().ok()?,
            gpu: bytes.get(180..300)?.try_into().ok()?,
            reserved: u32_at(300)?,
            memory: u64_at(304)?,
            gpu_memory: u64_at(312)?,
        })
    }
}

/// One GPU a node used.
///
/// Upstream: `benchmark_group.zig:19  pub const Gpu`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Gpu {
    pub name: String,
    pub memory_bytes: Option<u64>,
    pub cores: Option<u64>,
}

/// One node's public hardware.
///
/// Upstream: `benchmark_group.zig:20  pub const Hardware`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Hardware {
    pub cpu_model: Option<String>,
    pub system_memory_bytes: Option<u64>,
    pub memory_type: String,
    pub gpus: Vec<Gpu>,
    pub gpu_count: usize,
    pub source: String,
}

/// One node's grouped ranks.
///
/// Upstream: `benchmark_group.zig:28  const Node`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Node {
    id: usize,
    ranks: Vec<u32>,
    hardware: Hardware,
}

/// The public text allowlist: a nonempty plain ASCII name of at most 120
/// bytes, starting alphanumeric, with only ` ._()+-` punctuation after it.
///
/// Upstream: `benchmark_group.zig:30  fn plain`.
fn plain(s: &[u8]) -> bool {
    if s.is_empty() || s.len() > 120 || !s[0].is_ascii_alphanumeric() {
        return false;
    }
    s.iter()
        .all(|&c| c.is_ascii_alphanumeric() || b" ._()+-".contains(&c))
}

/// Copy an allowed text into a zeroed wire field; anything else leaves it
/// empty.
///
/// Upstream: `benchmark_group.zig:35  fn put`.
fn put(dst: &mut [u8; 120], s: &[u8]) {
    if plain(s) {
        dst[..s.len()].copy_from_slice(s);
    }
}

/// The private per-boot identity probe reads: bytes hashed into the node
/// identity and CPU model bytes offered to [`plain`].
///
/// Upstream: `benchmark_group.zig:38  fn read` and `:45  fn sysctl`, reached
/// only through `probe`.
pub trait HostProbe {
    /// Total system memory in bytes, or None where the OS gives no reading.
    fn total_memory(&self) -> Option<u64>;
    /// The private boot identity's bytes (macOS `kern.bootsessionuuid`,
    /// Linux `/proc/sys/kernel/random/boot_id`), or None where the OS gives
    /// none. `probe` hashes these with SHA-256 into the wire's `node`.
    fn boot_id(&self) -> Option<Vec<u8>>;
    /// The CPU brand string (macOS `machdep.cpu.brand_string`, Linux
    /// `/proc/cpuinfo`'s `model name` or `Hardware`), or None.
    fn cpu_model(&self) -> Option<Vec<u8>>;
}

/// The host's real readings, with safe `std::fs` and the same `sysctl`
/// reads upstream makes on macOS.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemHost;

#[cfg(target_os = "macos")]
fn sysctl_bytes(name: &std::ffi::CStr, buf: &mut [u8]) -> Option<usize> {
    let mut len = buf.len();
    // Safety: sysctlbyname writes at most `len` bytes into `buf`; the name is
    // NUL-terminated and the new value is absent.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 || len > buf.len() {
        return None;
    }
    Some(len)
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &std::ffi::CStr) -> Option<Vec<u8>> {
    let mut buf = [0u8; 256];
    let n = sysctl_bytes(name, &mut buf)?;
    let end = buf[..n].iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    Some(buf[..end].to_vec())
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // Safety: sysctlbyname writes into `value` only when `len` matches the
    // eight-byte buffer.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some(value)
}

/// A file's whole contents, None when it is missing, unreadable or longer
/// than upstream's 1 MiB limit.
///
/// Upstream: `benchmark_group.zig:38  fn read`.
#[cfg(target_os = "linux")]
fn read_limited(path: &str) -> Option<Vec<u8>> {
    use std::io::Read;

    let file = std::fs::File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take((1 << 20) as u64 + 1).read_to_end(&mut buf).ok()?;
    if buf.len() > (1 << 20) {
        return None;
    }
    Some(buf)
}

/// The trimmed Linux boot id bytes, None when unreadable or empty.
///
/// Upstream: `benchmark_group.zig:67  read(... "/proc/sys/kernel/random/boot_id")`.
#[cfg(target_os = "linux")]
fn linux_boot_id() -> Option<Vec<u8>> {
    let text = read_limited("/proc/sys/kernel/random/boot_id")?;
    let start = text
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
        .unwrap_or(text.len());
    let end = text
        .iter()
        .rposition(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
        .map_or(start, |i| i + 1);
    let id = &text[start..end];
    if id.is_empty() {
        None
    } else {
        Some(id.to_vec())
    }
}

/// The first `/proc/cpuinfo` `model name` or `Hardware` value, trimmed.
///
/// Upstream: `benchmark_group.zig:71  read(... "/proc/cpuinfo")`.
#[cfg(target_os = "linux")]
fn linux_cpu_model() -> Option<Vec<u8>> {
    let text = read_limited("/proc/cpuinfo")?;
    for line in text.split(|&b| b == b'\n') {
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            continue;
        };
        let key_part = &line[..colon];
        let key_start = key_part
            .iter()
            .position(|&b| !matches!(b, b' ' | b'\t'))
            .unwrap_or(key_part.len());
        let key_end = key_part
            .iter()
            .rposition(|&b| !matches!(b, b' ' | b'\t'))
            .map_or(key_start, |i| i + 1);
        let key = &key_part[key_start..key_end];
        if key != b"model name" && key != b"Hardware" {
            continue;
        }
        let value = &line[colon + 1..];
        let start = value
            .iter()
            .position(|&b| !matches!(b, b' ' | b'\t'))
            .unwrap_or(value.len());
        let end = value
            .iter()
            .rposition(|&b| !matches!(b, b' ' | b'\t'))
            .map_or(start, |i| i + 1);
        return Some(value[start..end].to_vec());
    }
    None
}

#[cfg(target_os = "linux")]
fn linux_total_memory() -> Option<u64> {
    let text = read_limited("/proc/meminfo")?;
    for line in text.split(|&b| b == b'\n') {
        if !line.starts_with(b"MemTotal:") {
            continue;
        }
        let text = std::str::from_utf8(line).ok()?;
        let mut words = text.split_whitespace();
        words.next()?;
        let kib: u64 = words.next()?.parse().ok()?;
        return kib.checked_mul(1024);
    }
    None
}

impl HostProbe for SystemHost {
    fn total_memory(&self) -> Option<u64> {
        #[cfg(target_os = "macos")]
        {
            sysctl_u64(c"hw.memsize")
        }
        #[cfg(target_os = "linux")]
        {
            linux_total_memory()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }

    fn boot_id(&self) -> Option<Vec<u8>> {
        #[cfg(target_os = "macos")]
        {
            sysctl_string(c"kern.bootsessionuuid")
        }
        #[cfg(target_os = "linux")]
        {
            linux_boot_id()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }

    fn cpu_model(&self) -> Option<Vec<u8>> {
        #[cfg(target_os = "macos")]
        {
            sysctl_string(c"machdep.cpu.brand_string")
        }
        #[cfg(target_os = "linux")]
        {
            linux_cpu_model()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }
}

/// This rank's inventory wire: rank and world, the allowlisted GPU name,
/// its memory, the optional device UUID, the system's total memory, and the
/// platform's private node identity and CPU name.
///
/// Upstream: `benchmark_group.zig:51  pub fn probe`.
#[must_use]
pub fn probe(
    rank: u32,
    world: u32,
    gpu: &str,
    gpu_memory: u64,
    device: Option<[u8; 16]>,
) -> Wire {
    probe_with(
        &SystemHost,
        rank,
        world,
        gpu.as_bytes(),
        gpu_memory,
        device,
    )
}

/// [`probe`] against a supplied [`HostProbe`] (a test's fake readings).
#[must_use]
pub fn probe_with<H: HostProbe + ?Sized>(
    host: &H,
    rank: u32,
    world: u32,
    gpu: &[u8],
    gpu_memory: u64,
    device: Option<[u8; 16]>,
) -> Wire {
    let mut w = Wire {
        rank,
        world,
        gpu_memory,
        ..Wire::default()
    };
    put(&mut w.gpu, gpu);
    if let Some(id) = device {
        w.device = id;
        w.device_known = 1;
    }
    w.memory = host.total_memory().unwrap_or(0);
    if let Some(id) = host.boot_id() {
        let digest = Sha256::digest(&id);
        w.node.copy_from_slice(&digest);
    }
    if let Some(cpu) = host.cpu_model() {
        put(&mut w.cpu, &cpu);
    }
    w
}

/// The communicator's actual count and rank.
///
/// Upstream: `group.benchmarkShape()`'s `struct { world: u32, rank: u32 }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub world: u32,
    pub rank: u32,
}

/// The loaded CUDA context's device facts; each probe failure becomes the
/// empty/unknown value upstream's `catch` supplies.
pub trait CudaContext {
    /// The device name; None stands for upstream's `catch ""`.
    fn name(&self) -> Option<String>;
    /// Total device memory in bytes; None stands for upstream's `catch 0`.
    fn memory_total(&self) -> Option<u64>;
    /// The device UUID; None stands for upstream's `catch null`.
    fn uuid(&self) -> Option<[u8; 16]>;
}

/// The loaded communicator: its shape and one gather of every rank's wire.
/// The adapter owns the CUDA driver and the stream handle `S`.
pub trait CudaGroup<S> {
    type Error;
    fn benchmark_shape(&mut self) -> Result<Shape, Self::Error>;
    fn benchmark_gather(
        &mut self,
        stream: &S,
        mine: &Wire,
        all: &mut [Wire],
    ) -> Result<(), Self::Error>;
}

/// The communicator reports its actual count and rank; every rank
/// contributes once, before any serving thread.
///
/// Upstream: `benchmark_group.zig:86  pub fn cuda`.
pub fn cuda<C, G, S>(
    ctx: &C,
    group: &mut G,
    stream: &S,
) -> Result<Option<String>, G::Error>
where
    C: CudaContext,
    G: CudaGroup<S>,
{
    let shape = group.benchmark_shape()?;
    if shape.world == 0 || shape.world > MAX_RANKS as u32 {
        return Ok(None);
    }
    let gpu = ctx.name().unwrap_or_default();
    let memory = ctx.memory_total().unwrap_or(0);
    let id = ctx.uuid();
    let mine = probe(shape.rank, shape.world, &gpu, memory, id);
    let mut all = [Wire::default(); MAX_RANKS];
    let len = shape.world as usize;
    group.benchmark_gather(stream, &mine, &mut all[..len])?;
    Ok(assemble(&all[..len]))
}

/// The Metal device's name as the probe reads it.
pub trait MetalDevice {
    fn name(&self) -> &str;
}

/// The paired Metal transport's window and startup handshake. `hello_word`
/// is an acquire load of the local window's 8-byte word at `hello`, where
/// the peer's signal lands.
pub trait MetalLink {
    type Error;
    fn size(&self) -> u32;
    fn rank(&self) -> u32;
    fn window(&self) -> &[u8];
    fn write2_signal(
        &mut self,
        peer: u32,
        offset: usize,
        head: &[u8],
        body: &[u8],
        hello: usize,
        value: u64,
    ) -> Result<(), Self::Error>;
    fn flush(&mut self) -> Result<(), Self::Error>;
    fn hello_word(&self, hello: usize) -> u64;
}

/// The Metal handshake's refusals (upstream's `error.BadWorld` and
/// `error.BadInventoryOffset`) and the transport's own error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalError<E> {
    BadWorld,
    BadInventoryOffset,
    Link(E),
}

impl<E: std::fmt::Display> std::fmt::Display for MetalError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetalError::BadWorld => f.write_str("BadWorld"),
            MetalError::BadInventoryOffset => f.write_str("BadInventoryOffset"),
            MetalError::Link(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for MetalError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MetalError::BadWorld | MetalError::BadInventoryOffset => None,
            MetalError::Link(e) => Some(e),
        }
    }
}

/// The connected endpoint attests two ranks; HELLO=1 peers retain serving
/// compatibility but no inventory.
///
/// Upstream: `benchmark_group.zig:100  pub fn metal`.
pub fn metal<D, L>(
    device: &D,
    rd: &mut L,
    offset: usize,
    hello: usize,
    ready: u64,
) -> Result<Option<String>, MetalError<L::Error>>
where
    D: MetalDevice,
    L: MetalLink,
{
    if rd.size() != 2 || rd.rank() > 1 {
        return Err(MetalError::BadWorld);
    }
    let win_len = rd.window().len();
    if offset > win_len || WIRE_SIZE > win_len - offset || win_len < 8 || hello > win_len - 8 {
        return Err(MetalError::BadInventoryOffset);
    }
    let rank = rd.rank();
    let memory = SystemHost.total_memory().unwrap_or(0);
    let mine = probe(rank, 2, device.name(), memory, Some([0u8; 16]));
    let head = mine.to_bytes();
    rd.write2_signal(1 - rank, offset, &head, &[], hello, ready)
        .map_err(MetalError::Link)?;
    rd.flush().map_err(MetalError::Link)?;
    let mut word = rd.hello_word(hello);
    while word < ready && word != 1 {
        std::hint::spin_loop();
        word = rd.hello_word(hello);
    }
    if rd.hello_word(hello) != ready {
        return Ok(None);
    }
    let win = rd.window();
    let Some(peer) = Wire::from_bytes(&win[offset..offset + WIRE_SIZE]) else {
        return Ok(None);
    };
    let mut all = [Wire::default(); 2];
    all[rank as usize] = mine;
    all[1 - rank as usize] = peer;
    Ok(assemble(&all))
}

/// A missing probe, inconsistent cover or conflicting local hardware leaves
/// the group unranked.
///
/// Upstream: `benchmark_group.zig:121  pub fn assemble`.
#[must_use]
pub fn assemble(all: &[Wire]) -> Option<String> {
    if all.is_empty() || all.len() > MAX_RANKS {
        return None;
    }
    let mut keys: Vec<[u8; 32]> = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();
    let mut devices: Vec<Vec<[u8; 16]>> = Vec::new();
    for (rank, w) in all.iter().enumerate() {
        if w.rank != rank as u32
            || w.world != all.len() as u32
            || w.node.iter().all(|&b| b == 0)
            || w.device_known != 1
            || w.reserved != 0
        {
            return None;
        }
        let gpu = slice_to(&w.gpu, 0);
        let cpu = slice_to(&w.cpu, 0);
        if !plain(gpu) || (!cpu.is_empty() && !plain(cpu)) || w.gpu_memory == 0 {
            return None;
        }
        let gpu = std::str::from_utf8(gpu).ok()?;
        let cpu = std::str::from_utf8(cpu).ok()?;
        let at = match keys.iter().position(|key| key == &w.node) {
            Some(at) => at,
            None => {
                let at = nodes.len();
                keys.push(w.node);
                let memory_type = if gpu.starts_with("Apple M") || gpu == "NVIDIA GB10" {
                    "unified"
                } else {
                    "dedicated"
                };
                nodes.push(Node {
                    id: at,
                    ranks: Vec::new(),
                    hardware: Hardware {
                        cpu_model: if cpu.is_empty() {
                            None
                        } else {
                            Some(cpu.to_string())
                        },
                        system_memory_bytes: if w.memory > 0 { Some(w.memory) } else { None },
                        memory_type: memory_type.to_string(),
                        gpus: Vec::new(),
                        gpu_count: 0,
                        source: if !cpu.is_empty() && w.memory > 0 {
                            "detected"
                        } else {
                            "partial"
                        }
                        .to_string(),
                    },
                });
                devices.push(Vec::new());
                at
            }
        };
        let node = &mut nodes[at];
        if node.hardware.system_memory_bytes != (w.memory > 0).then_some(w.memory) {
            return None;
        }
        if node.hardware.cpu_model.as_deref().unwrap_or("") != cpu {
            return None;
        }
        node.ranks.push(rank as u32);
        let device_at = devices[at].iter().position(|key| key == &w.device);
        match device_at {
            Some(i) => {
                let prior = &node.hardware.gpus[i];
                if prior.name != gpu || prior.memory_bytes != Some(w.gpu_memory) {
                    return None;
                }
            }
            None => {
                devices[at].push(w.device);
                node.hardware.gpus.push(Gpu {
                    name: gpu.to_string(),
                    memory_bytes: Some(w.gpu_memory),
                    cores: None,
                });
                node.hardware.gpu_count = node.hardware.gpus.len();
            }
        }
    }
    let category = if nodes.len() == 1 {
        "single-node"
    } else {
        "multi-node"
    };
    #[derive(Serialize)]
    struct Group<'a> {
        schema_version: u8,
        source: &'a str,
        rank_count: usize,
        category: &'a str,
        nodes: &'a [Node],
    }
    let doc = Group {
        schema_version: 1,
        source: "loaded-group",
        rank_count: all.len(),
        category,
        nodes: &nodes,
    };
    serde_json::to_string(&doc).ok()
}

/// Bytes up to the first `sentinel` (upstream `std.mem.sliceTo`).
fn slice_to(s: &[u8], sentinel: u8) -> &[u8] {
    match s.iter().position(|&b| b == sentinel) {
        Some(end) => &s[..end],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    pub fn fixture(rank: u32, world: u32, node: u8, device: u8) -> Wire {
        let mut w = Wire {
            rank,
            world,
            memory: 128u64 << 30,
            gpu_memory: 120u64 << 30,
            device_known: 1,
            ..Wire::default()
        };
        w.node[0] = node;
        w.device[0] = device;
        w.cpu[..10].copy_from_slice(b"ARM Cortex");
        w.gpu[..11].copy_from_slice(b"NVIDIA GB10");
        w
    }

    /// Upstream: `benchmark_group_test.zig:15  test "benchmark group: 1/2/4/8
    /// loaded ranks, node identity and loaded-device deduplication"`.
    #[test]
    fn benchmark_group_1_2_4_8_loaded_ranks_node_identity_and_loaded_device_deduplication() {
        for world in [1u32, 2, 4, 8] {
            for multi in [false, true] {
                let mut all = [Wire::default(); MAX_RANKS];
                for (i, w) in all[..world as usize].iter_mut().enumerate() {
                    *w = fixture(
                        i as u32,
                        world,
                        if multi { i as u8 + 1 } else { 1 },
                        1,
                    );
                }
                let bytes = assemble(&all[..world as usize]).expect("assembled");
                let doc: serde_json::Value = serde_json::from_str(&bytes).expect("json");
                assert_eq!(doc["rank_count"].as_u64(), Some(world as u64));
                let nodes = doc["nodes"].as_array().expect("nodes");
                assert_eq!(
                    nodes.len(),
                    if multi { world as usize } else { 1 }
                );
                assert_eq!(nodes[0]["hardware"]["gpu_count"].as_u64(), Some(1));
                assert_eq!(
                    doc["category"].as_str(),
                    Some(if multi && world > 1 {
                        "multi-node"
                    } else {
                        "single-node"
                    })
                );
                for private in ["uuid", "device", "hostname", "boot"] {
                    assert!(!bytes.contains(private), "{private}");
                }
            }
        }
        let local = [fixture(0, 2, 1, 1), fixture(1, 2, 1, 2)];
        let bytes = assemble(&local).expect("assembled");
        let doc: serde_json::Value = serde_json::from_str(&bytes).expect("json");
        assert_eq!(
            doc["nodes"].as_array().expect("nodes")[0]["hardware"]["gpu_count"].as_u64(),
            Some(2)
        );
    }

    /// Upstream: `benchmark_group_test.zig:36  test "benchmark group:
    /// incomplete identity, wrong rank cover and conflicting hardware fail
    /// closed"`.
    #[test]
    fn benchmark_group_incomplete_identity_wrong_rank_cover_and_conflicting_hardware_fail_closed() {
        let good = [fixture(0, 2, 1, 1), fixture(1, 2, 1, 2)];
        for fault in 0..7 {
            let mut bad = good;
            match fault {
                0 => bad[1].rank = 0,
                1 => bad[1].world = 4,
                2 => bad[1].node = [0; 32],
                3 => bad[1].device_known = 0,
                4 => bad[1].memory += 1,
                5 => bad[1].gpu[0] = b'/',
                6 => {
                    let device = bad[0].device;
                    bad[1].device = device;
                    bad[1].gpu_memory += 1;
                }
                _ => unreachable!(),
            }
            assert!(assemble(&bad).is_none(), "fault {fault}");
        }
        assert!(assemble(&[]).is_none());
    }

    /// Upstream: `benchmark_group_test.zig:61  test "benchmark group: the
    /// loaded communicator supplies count and every peer before a snapshot is
    /// published"`.
    #[test]
    fn benchmark_group_the_loaded_communicator_supplies_count_and_every_peer_before_a_snapshot_is_published()
    {
        struct Ctx;
        impl CudaContext for Ctx {
            fn name(&self) -> Option<String> {
                Some("NVIDIA GB10".to_string())
            }
            fn memory_total(&self) -> Option<u64> {
                Some(120u64 << 30)
            }
            fn uuid(&self) -> Option<[u8; 16]> {
                Some([1; 16])
            }
        }
        struct Group {
            calls: u32,
        }
        impl CudaGroup<u8> for Group {
            type Error = ();
            fn benchmark_shape(&mut self) -> Result<Shape, ()> {
                Ok(Shape { world: 4, rank: 0 })
            }
            fn benchmark_gather(
                &mut self,
                _stream: &u8,
                mine: &Wire,
                all: &mut [Wire],
            ) -> Result<(), ()> {
                assert!(mine.world == 4 && mine.rank == 0 && all.len() == 4);
                self.calls += 1;
                for (i, w) in all.iter_mut().enumerate() {
                    *w = fixture(i as u32, 4, i as u8 + 1, 1);
                }
                Ok(())
            }
        }
        let mut group = Group { calls: 0 };
        let bytes = cuda(&Ctx, &mut group, &0u8)
            .expect("cuda")
            .expect("group");
        assert!(group.calls == 1 && bytes.contains("multi-node"));
    }

    /// `probe` names a node only on macOS and Linux, so a Metal handshake's
    /// own inventory is unranked anywhere else.
    fn probe_names_node() -> bool {
        cfg!(any(target_os = "macos", target_os = "linux"))
    }

    /// Upstream: `benchmark_group_test.zig:98  test "benchmark group: Metal
    /// endpoint inventories and legacy HELLO peers preserve the serving
    /// handshake"`.
    #[test]
    fn benchmark_group_metal_endpoint_inventories_and_legacy_hello_peers_preserve_the_serving_handshake()
    {
        if !probe_names_node() {
            return;
        }
        struct Device;
        impl MetalDevice for Device {
            fn name(&self) -> &str {
                "Apple Test GPU"
            }
        }
        struct Link {
            bytes: Vec<u8>,
            peer_ready: u64,
            hello: AtomicU64,
            sent: Option<Wire>,
            flushed: bool,
        }
        impl MetalLink for Link {
            type Error = ();
            fn size(&self) -> u32 {
                2
            }
            fn rank(&self) -> u32 {
                0
            }
            fn window(&self) -> &[u8] {
                &self.bytes
            }
            fn write2_signal(
                &mut self,
                peer: u32,
                offset: usize,
                head: &[u8],
                body: &[u8],
                hello: usize,
                value: u64,
            ) -> Result<(), ()> {
                assert!(
                    peer == 1 && offset == 4096 && hello == 64 && body.is_empty() && value >= 2
                );
                self.sent = Wire::from_bytes(&head[..WIRE_SIZE]);
                self.hello.store(self.peer_ready, Ordering::Release);
                Ok(())
            }
            fn flush(&mut self) -> Result<(), ()> {
                self.flushed = true;
                Ok(())
            }
            fn hello_word(&self, _hello: usize) -> u64 {
                self.hello.load(Ordering::Acquire)
            }
        }
        for ready in [2u64, 3] {
            for old in [false, true] {
                let mut link = Link {
                    bytes: vec![0u8; 8192],
                    peer_ready: if old { 1 } else { ready },
                    hello: AtomicU64::new(0),
                    sent: None,
                    flushed: false,
                };
                let peer = fixture(1, 2, 2, 1);
                link.bytes[4096..4096 + WIRE_SIZE].copy_from_slice(&peer.to_bytes());
                let bytes = metal(&Device, &mut link, 4096, 64, ready).expect("metal");
                assert!(
                    link.flushed
                        && link.sent.expect("sent").rank == 0
                        && link.sent.expect("sent").world == 2
                );
                assert_eq!(bytes.is_none(), old);
                if let Some(b) = bytes {
                    assert!(b.contains("multi-node"));
                }
            }
        }
    }

    /// Upstream: `benchmark_group_test.zig:141  test "benchmark group: a
    /// delayed Metal peer retains the startup wait without a new deadline"`.
    #[test]
    fn benchmark_group_a_delayed_metal_peer_retains_the_startup_wait_without_a_new_deadline() {
        if !probe_names_node() {
            return;
        }
        struct Device;
        impl MetalDevice for Device {
            fn name(&self) -> &str {
                "Apple Test GPU"
            }
        }
        struct Shared {
            hello: AtomicU64,
            flushed: AtomicBool,
        }
        struct Link {
            bytes: Vec<u8>,
            shared: Arc<Shared>,
            sent: Option<Wire>,
            flushed: bool,
        }
        impl MetalLink for Link {
            type Error = ();
            fn size(&self) -> u32 {
                2
            }
            fn rank(&self) -> u32 {
                0
            }
            fn window(&self) -> &[u8] {
                &self.bytes
            }
            fn write2_signal(
                &mut self,
                _peer: u32,
                _offset: usize,
                head: &[u8],
                _body: &[u8],
                _hello: usize,
                _value: u64,
            ) -> Result<(), ()> {
                self.sent = Wire::from_bytes(&head[..WIRE_SIZE]);
                Ok(())
            }
            fn flush(&mut self) -> Result<(), ()> {
                self.flushed = true;
                self.shared.flushed.store(true, Ordering::Release);
                Ok(())
            }
            fn hello_word(&self, _hello: usize) -> u64 {
                self.shared.hello.load(Ordering::Acquire)
            }
        }
        for ready in [2u64, 3] {
            let shared = Arc::new(Shared {
                hello: AtomicU64::new(0),
                flushed: AtomicBool::new(false),
            });
            let mut link = Link {
                bytes: vec![0u8; 8192],
                shared: Arc::clone(&shared),
                sent: None,
                flushed: false,
            };
            let peer = fixture(1, 2, 2, 1);
            link.bytes[4096..4096 + WIRE_SIZE].copy_from_slice(&peer.to_bytes());
            let peer_shared = Arc::clone(&shared);
            let thread = std::thread::spawn(move || {
                while !peer_shared.flushed.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                for _ in 0..4096 {
                    std::hint::spin_loop();
                }
                peer_shared.hello.store(ready, Ordering::Release);
            });
            let bytes = metal(&Device, &mut link, 4096, 64, ready)
                .expect("metal")
                .expect("group");
            thread.join().expect("peer");
            assert!(link.flushed && link.sent.expect("sent").rank == 0);
            assert!(bytes.contains("multi-node"));
            // No clock or deadline is consulted by the wait (upstream's
            // Clock.calls == 0): `metal` has no clock input at all and spins
            // only on the hello word until the delayed peer publishes ready.
        }
    }
}
