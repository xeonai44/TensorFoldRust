//! This machine as the model commands see it: chip, memory, the bytes one
//! GPU may hold and its memory bandwidth.
//!
//! Port of `zig/src/platform/machine.zig` (180 lines).

/// One GiB.
///
/// Upstream: `machine.zig:5  pub const gib`.
pub const GIB: u64 = 1 << 30;

/// The GPU backend this host serves.
///
/// Upstream: `machine.zig:7  pub const Backend`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Cuda,
    #[default]
    None,
}

/// This machine, as the model commands see it.
///
/// Upstream: `machine.zig:9  pub const Machine`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    pub backend: Backend,
    chip_buf: String,
    pub gpu_cores: u32,
    /// CUDA GPUs nvidia-smi lists; the limit is the first one's.
    pub gpus: u32,
    pub memory: u64,
    /// Bytes one GPU may keep resident: the Metal wired limit, a card's
    /// VRAM, or a share of a GB10's unified memory.
    pub gpu_limit: u64,
    /// iogpu.wired_limit_mb as set on a Mac; 0 means macOS chooses.
    pub wired_limit_mb: u64,
    pub unified: bool,
    /// Nominal memory bandwidth in bytes a second; 0 for a chip outside the
    /// table.
    pub bandwidth: u64,
}

impl Machine {
    /// The chip name, trimmed and capped at 64 bytes.
    ///
    /// Upstream: `machine.zig:25  pub fn chip`.
    pub fn chip(&self) -> &str {
        &self.chip_buf
    }

    /// Stores the trimmed chip name, at most 64 bytes.
    ///
    /// Upstream: `machine.zig:29  pub fn setChip`.
    pub fn set_chip(&mut self, name: &str) {
        let trimmed = name.trim_matches([' ', '\t', '\r', '\n', '\0']);
        let mut end = trimmed.len().min(64);
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        self.chip_buf.clear();
        self.chip_buf.push_str(&trimmed[..end]);
    }
}

/// macOS GPU limit when iogpu.wired_limit_mb is 0: fit to 107.5 of 128 GiB
/// and 222.7 of 256 GiB, two thirds below that.
///
/// Upstream: `machine.zig:37  pub fn defaultGpuLimit`.
pub fn default_gpu_limit(memory: u64) -> u64 {
    let fit = (memory / 10 * 9).saturating_sub(768 * GIB / 100);
    (memory / 3 * 2).max(fit)
}

/// The GPU limit a wired-limit setting gives: the setting itself when
/// non-zero, else macOS's default.
///
/// Upstream: `machine.zig:43  pub fn gpuLimitFor`.
pub fn gpu_limit_for(memory: u64, wired_limit_mb: u64) -> u64 {
    if wired_limit_mb == 0 {
        default_gpu_limit(memory)
    } else {
        wired_limit_mb << 20
    }
}

/// Published memory bandwidth in GB/s; the first row whose name the chip
/// contains wins, so variants precede base chips.
const BANDWIDTH_GBS: &[(&str, u64)] = &[
    ("M5 Ultra", 1200),
    ("M3 Ultra", 819),
    ("M2 Ultra", 800),
    ("M1 Ultra", 800),
    ("M5 Max", 614),
    ("M4 Max", 546),
    ("M3 Max", 400),
    ("M2 Max", 400),
    ("M1 Max", 400),
    ("M5 Pro", 307),
    ("M4 Pro", 273),
    ("M3 Pro", 150),
    ("M2 Pro", 200),
    ("M1 Pro", 200),
    ("M5", 153),
    ("M4", 120),
    ("M3", 100),
    ("M2", 100),
    ("M1", 68),
    ("GB10", 273),
    ("RTX PRO 6000", 1792),
    ("RTX 5090", 1792),
    ("RTX 4090", 1008),
    ("RTX 3090", 936),
];

/// The smaller-GPU Max chips have a narrower memory bus than the table's
/// top configuration.
const SMALLER_MAX: &[(&str, u32, u64)] =
    &[("M5 Max", 32, 460), ("M4 Max", 32, 410), ("M3 Max", 30, 300)];

/// Nominal memory bandwidth (bytes a second) for the chips we serve; 0 when
/// unknown (the engine measures it).
///
/// Upstream: `machine.zig:66  pub fn bandwidthOf`.
pub fn bandwidth_of(chip_name: &str) -> u64 {
    bandwidth_for(chip_name, 0)
}

/// As [`bandwidth_of`], with the GPU core count picking a Max chip's
/// configuration when it is known.
///
/// Upstream: `machine.zig:71  pub fn bandwidthFor`.
pub fn bandwidth_for(chip_name: &str, gpu_cores: u32) -> u64 {
    for &(name, cores, gbps) in SMALLER_MAX {
        if gpu_cores == cores && chip_name.contains(name) {
            return gbps * 1_000_000_000;
        }
    }
    for &(name, gbps) in BANDWIDTH_GBS {
        if chip_name.contains(name) {
            return gbps * 1_000_000_000;
        }
    }
    0
}

/// This machine: sysctl and ioreg on a Mac, nvidia-smi elsewhere; a field it
/// cannot read stays 0.
///
/// Upstream: `machine.zig:81  pub fn detect`.
pub fn detect() -> Machine {
    let mut m = Machine {
        memory: total_system_memory().unwrap_or(0),
        ..Machine::default()
    };
    if cfg!(target_os = "macos") {
        m.backend = Backend::Metal;
        m.unified = true;
        m.set_chip(&sysctl_string("machdep.cpu.brand_string").unwrap_or_default());
        m.wired_limit_mb = sysctl_u64("iogpu.wired_limit_mb").unwrap_or(0);
        let ioreg = run(&[
            "/usr/sbin/ioreg",
            "-r",
            "-c",
            "AGXAccelerator",
            "-d",
            "1",
        ])
        .unwrap_or_default();
        m.gpu_cores = gpu_cores(&ioreg);
        m.gpu_limit = gpu_limit_for(m.memory, m.wired_limit_mb);
        m.bandwidth = bandwidth_for(m.chip(), m.gpu_cores);
        return m;
    }
    let csv = run(&[
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])
    .unwrap_or_default();
    apply_nvidia(&mut m, &csv);
    m
}

/// nvidia-smi's `name, memory.total` rows (MiB); a GB10 or a GPU without its
/// own memory takes macOS's share of RAM.
///
/// Upstream: `machine.zig:99  pub fn applyNvidia`.
pub fn apply_nvidia(m: &mut Machine, csv: &str) {
    for line in csv.split('\n') {
        let t = line.trim_matches([' ', '\t', '\r']);
        let Some(comma) = t.find(',') else {
            continue;
        };
        m.gpus += 1;
        if m.gpus > 1 {
            continue;
        }
        m.backend = Backend::Cuda;
        m.set_chip(&t[..comma]);
        let mib: u64 = t[comma + 1..].trim_matches(' ').parse().unwrap_or(0);
        m.unified = mib == 0 || m.chip().contains("GB10");
        m.gpu_limit = if m.unified {
            default_gpu_limit(m.memory)
        } else {
            mib << 20
        };
    }
    m.bandwidth = bandwidth_of(m.chip());
}

/// `"gpu-core-count" = N` from ioreg's AGXAccelerator entry; 0 when absent.
///
/// Upstream: `machine.zig:121  pub fn gpuCores`.
pub fn gpu_cores(text: &str) -> u32 {
    const KEY: &str = "\"gpu-core-count\" = ";
    let Some(at) = text.find(KEY) else {
        return 0;
    };
    let rest = &text[at + KEY.len()..];
    let end = rest
        .bytes()
        .take_while(u8::is_ascii_digit)
        .count();
    rest[..end].parse().unwrap_or(0)
}

fn run(argv: &[&str]) -> Option<String> {
    let (program, args) = argv.split_first()?;
    let out = std::process::Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    let cname = std::ffi::CString::new(name).ok()?;
    let mut buf = [0u8; 128];
    let mut len = buf.len();
    // SAFETY: `cname` is a live NUL-terminated name, `buf` is writable for
    // `len` bytes, and the new-value arguments are null (read only).
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    let bytes = &buf[..len.min(buf.len())];
    Some(
        String::from_utf8_lossy(bytes)
            .trim_end_matches('\0')
            .to_string(),
    )
}

#[cfg(not(target_os = "macos"))]
fn sysctl_string(_name: &str) -> Option<String> {
    None
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    let cname = std::ffi::CString::new(name).ok()?;
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `cname` is a live NUL-terminated name and `value` is writable
    // for `len` bytes; the new-value arguments are null (read only).
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            (&mut value as *mut u64).cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some(value)
}

#[cfg(not(target_os = "macos"))]
fn sysctl_u64(_name: &str) -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn total_system_memory() -> Option<u64> {
    sysctl_u64("hw.memsize")
}

#[cfg(target_os = "linux")]
fn total_system_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        let rest = line.strip_prefix("MemTotal:")?;
        let mut words = rest.split_whitespace();
        let kib: u64 = words.next()?.parse().ok()?;
        if words.next()? != "kB" {
            return None;
        }
        return kib.checked_mul(1024);
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn total_system_memory() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `machine.zig:140  test "bandwidth by chip name, with the
    /// smaller Max configurations and unknown chips at zero"`.
    #[test]
    fn bandwidth_by_chip_name_with_smaller_max_and_unknown_at_zero() {
        assert_eq!(819_000_000_000, bandwidth_of("Apple M3 Ultra"));
        assert_eq!(614_000_000_000, bandwidth_for("Apple M5 Max", 40));
        assert_eq!(460_000_000_000, bandwidth_for("Apple M5 Max", 32));
        assert_eq!(614_000_000_000, bandwidth_for("Apple M5 Max", 0));
        assert_eq!(273_000_000_000, bandwidth_of("Apple M4 Pro"));
        assert_eq!(120_000_000_000, bandwidth_of("Apple M4"));
        assert_eq!(153_000_000_000, bandwidth_of("Apple M5"));
        assert_eq!(273_000_000_000, bandwidth_of("NVIDIA GB10"));
        assert_eq!(0, bandwidth_of("Apple M9"));
    }

    /// Upstream: `machine.zig:152  test "nvidia-smi rows: a card's own
    /// memory, a GB10's share of RAM, and the GPU count"`.
    #[test]
    fn nvidia_smi_rows_card_memory_gb10_share_and_gpu_count() {
        let mut card = Machine {
            memory: 64 * GIB,
            ..Machine::default()
        };
        apply_nvidia(
            &mut card,
            "NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3090, 24576\n",
        );
        assert_eq!("NVIDIA GeForce RTX 3090", card.chip());
        assert_eq!(24 * GIB, card.gpu_limit);
        assert_eq!(2, card.gpus);
        assert!(card.backend == Backend::Cuda && !card.unified);
        assert_eq!(card.bandwidth, 936_000_000_000);

        let mut spark = Machine {
            memory: 128 * GIB,
            ..Machine::default()
        };
        apply_nvidia(&mut spark, "NVIDIA GB10, [N/A]\n");
        assert!(spark.unified && spark.gpu_limit == default_gpu_limit(128 * GIB));

        let mut none = Machine::default();
        apply_nvidia(&mut none, "");
        assert!(none.backend == Backend::None && none.gpus == 0);
    }

    /// Upstream: `machine.zig:169  test "detect reads this host: its memory,
    /// and on a Mac its chip and GPU limit"`.
    #[test]
    fn detect_reads_this_host() {
        let m = detect();
        assert!(m.memory > 0);
        if cfg!(target_os = "macos") {
            assert!(m.backend == Backend::Metal && !m.chip().is_empty() && m.gpu_limit > 0);
        }
    }

    /// Upstream: `machine.zig:176  test "ioreg's GPU core count"`.
    #[test]
    fn ioregs_gpu_core_count() {
        assert_eq!(
            40,
            gpu_cores("  | |   \"gpu-core-count\" = 40\n  | |   \"other\" = 1")
        );
        assert_eq!(0, gpu_cores("no such key"));
    }
}
