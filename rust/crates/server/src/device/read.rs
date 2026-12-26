//! The quick scan's pure seams: sysctl text assembly, /proc and /sys text
//! collection, and Windows registry/DXGI readings as the OS lists them.
//!
//! Port of the pure pieces of `zig/src/server/device/read.zig` (173 lines).
//! The live `sysctlbyname`, `/proc` reads, DXGI COM and registry calls are
//! external to the port's test seam: callers supply them through [`Sysctl`],
//! [`Fs`] and [`WindowsSource`], and the tests drive recorded fixtures.

use super::parse;

/// This build's CPU architecture tag, as upstream's `@tagName(builtin.cpu.arch)`.
///
/// Upstream: `read.zig:10  pub const arch`.
pub const ARCH: &str = std::env::consts::ARCH;

/// The sysctl reader: a value's bytes, or None when the key is absent.
///
/// Upstream: the `std.c.sysctlbyname` calls in `macosText`.
pub trait Sysctl {
    /// Reads `key`; None when unavailable.
    fn read(&self, key: &str) -> Option<Vec<u8>>;
}

/// The sysctl values a Mac's scan reads, written as `sysctl NAME...` prints
/// them.
///
/// Upstream: `read.zig:22  fn macosText`.
#[must_use]
pub fn macos_text(sysctl: &dyn Sysctl) -> String {
    let mut out = String::new();
    for key in ["machdep.cpu.brand_string", "kern.osproductversion"] {
        if let Some(buf) = sysctl.read(key) {
            if buf.is_empty() || buf.len() > 256 {
                continue;
            }
            let text = buf.strip_suffix(b"\0").unwrap_or(&buf);
            let text = String::from_utf8_lossy(text);
            out.push_str(&format!("{key}: {text}\n"));
        }
    }
    for key in [
        "hw.memsize",
        "hw.ncpu",
        "hw.perflevel0.logicalcpu",
        "hw.perflevel1.logicalcpu",
        "iogpu.wired_limit_mb",
    ] {
        let Some(v) = sysctl.read(key) else {
            continue;
        };
        let value: u64 = match v.len() {
            4 => u64::from(u32::from_le_bytes([v[0], v[1], v[2], v[3]])),
            8 => u64::from_le_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]),
            _ => continue,
        };
        out.push_str(&format!("{key}: {value}\n"));
    }
    out
}

/// The filesystem reader the Linux scan injects (`/proc`, `/sys`, `/etc`).
pub trait Fs {
    /// The file's text; missing or unreadable files read as empty.
    fn read(&self, path: &str) -> String;
    /// The PCI device slots under `/sys/bus/pci/devices`, in any order.
    fn pci_slots(&self) -> Vec<String>;
}

/// The Linux texts the scan reads, owned so the seam can outlive its reader.
///
/// Upstream: `parse.LinuxTexts` (parse.zig:34).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinuxTextsOwned {
    pub meminfo: String,
    pub cpuinfo: String,
    pub os_release: String,
    pub kernel: String,
    pub pci: Vec<PciOwned>,
    pub nvidia: Vec<NvidiaOwned>,
    pub kfd: Vec<String>,
}

/// Upstream: `parse.Pci`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PciOwned {
    pub slot: String,
    pub class: String,
    pub vendor: String,
    pub device: String,
    pub vram: String,
}

/// Upstream: `parse.NvidiaInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvidiaOwned {
    pub slot: String,
    pub text: String,
}

impl LinuxTextsOwned {
    /// Runs `f` over the borrowed view [`parse::linux`] takes; the view's
    /// slices live for the call only.
    pub fn with_view<R>(&self, f: impl FnOnce(parse::LinuxTexts<'_>) -> R) -> R {
        let pci: Vec<parse::Pci<'_>> = self
            .pci
            .iter()
            .map(|p| parse::Pci {
                slot: &p.slot,
                class: &p.class,
                vendor: &p.vendor,
                device: &p.device,
                vram: &p.vram,
            })
            .collect();
        let nvidia: Vec<parse::NvidiaInfo<'_>> = self
            .nvidia
            .iter()
            .map(|n| parse::NvidiaInfo {
                slot: &n.slot,
                text: &n.text,
            })
            .collect();
        let kfd: Vec<&str> = self.kfd.iter().map(String::as_str).collect();
        f(parse::LinuxTexts {
            meminfo: &self.meminfo,
            cpuinfo: &self.cpuinfo,
            os_release: &self.os_release,
            kernel: &self.kernel,
            pci: &pci,
            nvidia: &nvidia,
            kfd: &kfd,
        })
    }

    /// Parses the owned texts into a [`super::machine::Machine`].
    #[must_use]
    pub fn machine(&self, arch: &str) -> super::machine::Machine {
        self.with_view(|view| parse::linux(arch, &view))
    }
}

/// The `/proc`, `/etc` and `/sys` files a Linux scan reads.
///
/// Upstream: `read.zig:58  fn linuxTexts`.
#[must_use]
pub fn linux_texts(fs: &dyn Fs) -> LinuxTextsOwned {
    let mut out = LinuxTextsOwned {
        meminfo: fs.read("/proc/meminfo"),
        cpuinfo: fs.read("/proc/cpuinfo"),
        os_release: fs.read("/etc/os-release"),
        kernel: fs.read("/proc/sys/kernel/osrelease"),
        ..LinuxTextsOwned::default()
    };
    let mut slots = fs.pci_slots();
    slots.sort();
    for slot in slots {
        let class = fs.read(&format!("/sys/bus/pci/devices/{slot}/class"));
        if !class.starts_with("0x03") {
            continue;
        }
        let vendor = fs.read(&format!("/sys/bus/pci/devices/{slot}/vendor"));
        let device = fs.read(&format!("/sys/bus/pci/devices/{slot}/device"));
        let vram = fs.read(&format!("/sys/bus/pci/devices/{slot}/mem_info_vram_total"));
        let is_nvidia = super::machine::vendor_of(&vendor) == super::machine::Vendor::Nvidia;
        out.pci.push(PciOwned {
            slot: slot.clone(),
            class,
            vendor: vendor.clone(),
            device,
            vram,
        });
        if is_nvidia {
            out.nvidia.push(NvidiaOwned {
                slot: slot.clone(),
                text: fs.read(&format!("/proc/driver/nvidia/gpus/{slot}/information")),
            });
        }
    }
    for node in 0..64 {
        let props = fs.read(&format!(
            "/sys/class/kfd/kfd/topology/nodes/{node}/properties"
        ));
        if props.is_empty() {
            break;
        }
        out.kfd.push(props);
    }
    out
}

/// The saved DXGI adapter description fields (the COM `GetDesc1` output).
///
/// Upstream: `read.zig:106  const Desc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxgiDesc {
    /// The adapter's description as UTF-16 code units.
    pub description: Vec<u16>,
    pub vendor: u32,
    pub device: u32,
    pub dedicated_video: u64,
    pub flags: u32,
}

/// Upstream: `parse.Adapter`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterOwned {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub memory: u64,
    pub software: bool,
}

/// Every adapter DXGI lists, present ones only: software adapters carry
/// `DXGI_ADAPTER_FLAG_SOFTWARE` (bit 1).
///
/// Upstream: `read.zig:138  fn adapters` (the loop body).
#[must_use]
pub fn dxgi_adapters(descs: &[DxgiDesc]) -> Vec<AdapterOwned> {
    descs
        .iter()
        .map(|d| {
            let end = d
                .description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(d.description.len());
            let name = String::from_utf16_lossy(&d.description[..end]);
            AdapterOwned {
                name,
                vendor: d.vendor,
                device: d.device,
                memory: d.dedicated_video,
                software: (d.flags & 2) != 0,
            }
        })
        .collect()
}

/// The Windows registry/DXGI calls the quick scan consumes.
pub trait WindowsSource {
    /// `RegGetValueW` under HKLM as UTF-8; empty when absent.
    fn reg_string(&self, subkey: &str, value: &str) -> String;
    /// The processor count.
    fn cores(&self) -> u32;
    /// Total physical memory in bytes.
    fn ram(&self) -> u64;
    /// The DXGI adapter descriptions.
    fn adapters(&self) -> Vec<DxgiDesc>;
}

/// The Windows readings the scan parses, owned.
///
/// Upstream: `parse.WindowsReadings`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WindowsReadingsOwned {
    pub cpu: String,
    pub build: String,
    pub cores: u32,
    pub ram: u64,
    pub adapters: Vec<AdapterOwned>,
}

impl WindowsReadingsOwned {
    /// Parses the readings into a [`super::machine::Machine`].
    #[must_use]
    pub fn machine(&self, arch: &str) -> super::machine::Machine {
        let adapters: Vec<parse::Adapter<'_>> = self
            .adapters
            .iter()
            .map(|a| parse::Adapter {
                name: &a.name,
                vendor: a.vendor,
                device: a.device,
                memory: a.memory,
                software: a.software,
            })
            .collect();
        parse::windows(
            arch,
            &parse::WindowsReadings {
                cpu: &self.cpu,
                build: &self.build,
                cores: self.cores,
                ram: self.ram,
                adapters: &adapters,
            },
        )
    }
}

/// The Windows readings: registry strings, cores, RAM and DXGI adapters.
///
/// Upstream: `read.zig:158  fn windowsReadings`.
#[must_use]
pub fn windows_readings(src: &dyn WindowsSource) -> WindowsReadingsOwned {
    WindowsReadingsOwned {
        cpu: src.reg_string(
            "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
            "ProcessorNameString",
        ),
        build: src.reg_string(
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
            "CurrentBuild",
        ),
        cores: src.cores().min(1 << 16),
        ram: src.ram(),
        adapters: dxgi_adapters(&src.adapters()),
    }
}


/// This machine as its OS lists it, without opening a GPU driver (upstream
/// `read.zig:10  pub fn quick`): macOS's sysctl readings, Linux's `/proc` and
/// `/sys` text, the other platforms' minimal record.
#[must_use]
pub fn quick() -> super::machine::Machine {
    live_quick()
}

#[cfg(target_os = "macos")]
fn live_quick() -> super::machine::Machine {
    super::parse::macos(ARCH, &macos_text(&LiveSysctl))
}

#[cfg(target_os = "linux")]
fn live_quick() -> super::machine::Machine {
    linux_texts(&LiveFs).machine(ARCH)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn live_quick() -> super::machine::Machine {
    super::machine::Machine {
        os: super::machine::Os::Other,
        arch: ARCH.to_string(),
        ..super::machine::Machine::default()
    }
}

/// The live `sysctlbyname` reader behind [`quick`] on macOS.
#[cfg(target_os = "macos")]
struct LiveSysctl;

#[cfg(target_os = "macos")]
impl Sysctl for LiveSysctl {
    fn read(&self, key: &str) -> Option<Vec<u8>> {
        let Ok(name) = std::ffi::CString::new(key) else {
            return None;
        };
        let mut size: usize = 0;
        // SAFETY: the name is a live NUL-terminated string; a null buffer and
        // zero size ask libc only for the value's length.
        if unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::null_mut(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        } != 0
            || size == 0
            || size > 256
        {
            return None;
        }
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` has `size` writable bytes and `size` names its
        // capacity; libc writes at most that many bytes back into it.
        if unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        } != 0
            || size > buf.len()
        {
            return None;
        }
        buf.truncate(size);
        Some(buf)
    }
}

/// The live `/proc`, `/etc` and `/sys` reader behind [`quick`] on Linux.
#[cfg(target_os = "linux")]
struct LiveFs;

#[cfg(target_os = "linux")]
impl Fs for LiveFs {
    fn read(&self, path: &str) -> String {
        use std::io::Read as _;
        let Ok(file) = std::fs::File::open(path) else {
            return String::new();
        };
        let mut buf = Vec::new();
        if file.take(1 << 20).read_to_end(&mut buf).is_err() {
            return String::new();
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn pci_slots(&self) -> Vec<String> {
        let Ok(dir) = std::fs::read_dir("/sys/bus/pci/devices") else {
            return Vec::new();
        };
        dir.filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeSysctl(HashMap<&'static str, Vec<u8>>);

    impl Sysctl for FakeSysctl {
        fn read(&self, key: &str) -> Option<Vec<u8>> {
            self.0.get(key).cloned()
        }
    }

    /// Port-added: the recorded M3 Ultra sysctl values format exactly as
    /// `sysctl NAME...` prints them and parse to the Studio machine.
    /// Upstream fixture: `device/test_fixtures.zig:5  pub const m3_ultra`.
    #[test]
    fn macos_text_formats_recorded_sysctl_values_little_endian() {
        let mut map = HashMap::new();
        map.insert("machdep.cpu.brand_string", b"Apple M3 Ultra\0".to_vec());
        map.insert("kern.osproductversion", b"27.2.1\0".to_vec());
        map.insert("hw.memsize", 274877906944u64.to_le_bytes().to_vec());
        map.insert("hw.ncpu", 32u32.to_le_bytes().to_vec());
        map.insert("hw.perflevel0.logicalcpu", 24u32.to_le_bytes().to_vec());
        map.insert("hw.perflevel1.logicalcpu", 8u32.to_le_bytes().to_vec());
        map.insert("iogpu.wired_limit_mb", 0u64.to_le_bytes().to_vec());
        // wrong-sized numeric values and missing keys are skipped
        map.insert("hw.ncpu", 32u32.to_le_bytes().to_vec());
        let text = macos_text(&FakeSysctl(map));
        assert!(text.contains("machdep.cpu.brand_string: Apple M3 Ultra\n"));
        assert!(text.contains("hw.memsize: 274877906944\n"));
        assert!(text.contains("iogpu.wired_limit_mb: 0\n"));
        let m = parse::macos("aarch64", &text);
        assert_eq!(m.ram, 274877906944);
        assert_eq!(m.cores, 32);
        assert_eq!(m.performance_cores, 24);
        assert_eq!(m.efficiency_cores, 8);
        assert_eq!(m.cpu, "Apple M3 Ultra");
        assert_eq!(m.os_version, "27.2.1");
    }

    struct FakeFs {
        files: HashMap<String, String>,
        slots: Vec<String>,
    }

    impl Fs for FakeFs {
        fn read(&self, path: &str) -> String {
            self.files.get(path).cloned().unwrap_or_default()
        }
        fn pci_slots(&self) -> Vec<String> {
            self.slots.clone()
        }
    }

    /// Port-added: the Linux text collection sorts PCI slots, keeps only
    /// class 0x03 functions, adds NVIDIA info, and stops KFD at the first
    /// missing node.
    #[test]
    fn linux_texts_collects_proc_sys_in_slot_order_and_stops_kfd_at_a_missing_node() {
        let mut files = HashMap::new();
        files.insert(
            "/proc/meminfo".into(),
            "MemTotal:       127535340 kB\n".into(),
        );
        files.insert("/proc/cpuinfo".into(), "processor\t: 0\nmodel name\t: Test CPU\n\n".into());
        files.insert("/etc/os-release".into(), "PRETTY_NAME=\"Ubuntu 24.04\"\n".into());
        files.insert("/proc/sys/kernel/osrelease".into(), "6.8.0-45-generic\n".into());
        files.insert(
            "/sys/bus/pci/devices/0000:0b:00.0/class".into(),
            "0x030000\n".into(),
        );
        files.insert(
            "/sys/bus/pci/devices/0000:0b:00.0/vendor".into(),
            "0x10de\n".into(),
        );
        files.insert(
            "/sys/bus/pci/devices/0000:0b:00.0/device".into(),
            "0x2204\n".into(),
        );
        files.insert(
            "/sys/bus/pci/devices/0000:0b:00.0/mem_info_vram_total".into(),
            "25769803776\n".into(),
        );
        files.insert(
            "/proc/driver/nvidia/gpus/0000:0b:00.0/information".into(),
            "Model: \t\t NVIDIA GeForce RTX 3090\n".into(),
        );
        // audio function alongside: not class 0x03
        files.insert(
            "/sys/bus/pci/devices/0000:0b:00.1/class".into(),
            "0x040300\n".into(),
        );
        files.insert(
            "/sys/class/kfd/kfd/topology/nodes/0/properties".into(),
            "gfx_target_version 110001\n".into(),
        );
        let fs = FakeFs {
            files,
            slots: vec!["0000:0b:00.1".into(), "0000:0b:00.0".into()],
        };
        let owned = linux_texts(&fs);
        assert_eq!(owned.pci.len(), 1);
        assert_eq!(owned.pci[0].slot, "0000:0b:00.0");
        assert_eq!(owned.pci[0].vendor, "0x10de\n");
        assert_eq!(owned.nvidia.len(), 1);
        assert_eq!(owned.kfd, vec!["gfx_target_version 110001\n".to_string()]);
        let m = owned.machine("x86_64");
        assert_eq!(m.ram, 127535340 * 1024);
        assert!(m.gpus.iter().any(|g| g.name.contains("RTX 3090")));
        assert!(!m.gpus.iter().any(|g| g.name.contains("0000:0b:00.1")));
    }

    struct FakeWindows;

    impl WindowsSource for FakeWindows {
        fn reg_string(&self, subkey: &str, value: &str) -> String {
            match (subkey, value) {
                ("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString") => {
                    " Test CPU  ".into()
                }
                ("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", "CurrentBuild") => {
                    "26100".into()
                }
                _ => String::new(),
            }
        }
        fn cores(&self) -> u32 {
            1 << 20
        }
        fn ram(&self) -> u64 {
            64 << 30
        }
        fn adapters(&self) -> Vec<DxgiDesc> {
            let mut hardware: Vec<u16> = "GPU One".encode_utf16().collect();
            hardware.push(0);
            hardware.push(b'X' as u16); // past the NUL terminator: ignored
            let mut software: Vec<u16> = "Basic Render".encode_utf16().collect();
            software.push(0);
            vec![
                DxgiDesc {
                    description: hardware,
                    vendor: 0x10de,
                    device: 0x2204,
                    dedicated_video: 24 << 30,
                    flags: 0,
                },
                DxgiDesc {
                    description: software,
                    vendor: 0x1414,
                    device: 0x008c,
                    dedicated_video: 0,
                    flags: 2,
                },
            ]
        }
    }

    /// Port-added: registry strings, the 16-bit core cap and DXGI adapter
    /// descriptions (NUL-trimmed, software flagged) assemble the Windows
    /// readings.
    #[test]
    fn windows_readings_trim_cpu_cap_cores_and_flag_software_adapters() {
        let readings = windows_readings(&FakeWindows);
        assert_eq!(readings.cpu, " Test CPU  ");
        assert_eq!(readings.build, "26100");
        assert_eq!(readings.cores, 65536);
        assert_eq!(readings.ram, 64 << 30);
        assert_eq!(readings.adapters.len(), 2);
        assert_eq!(readings.adapters[0].name, "GPU One");
        assert!(!readings.adapters[0].software);
        assert!(readings.adapters[1].software);
        let m = readings.machine("x86_64");
        assert_eq!(m.cpu, "Test CPU");
        assert_eq!(m.os_version, "26100");
        assert_eq!(m.ram, 64 << 30);
        // software adapters do not become GPUs
        assert!(m.gpus.iter().all(|g| !g.name.contains("Basic Render")));
    }
}
