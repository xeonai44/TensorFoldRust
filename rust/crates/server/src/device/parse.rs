//! Each OS's raw readings as a Machine: macOS sysctl text, Linux's /proc and
//! /sys files, Windows' DXGI and registry.
//!
//! Port of `zig/src/server/device/parse.zig` (230 lines). Text readings
//! borrow their input slices, as upstream's do; the parsed Machine owns its
//! strings.

use super::machine::{self, Gpu, Machine, Os, Source};

/// "key: value" lines, as `sysctl NAME...` prints them; the readers write the
/// same text from sysctlbyname.
pub fn macos(arch: &str, sysctl: &str) -> Machine {
    let mut m = Machine {
        os: Os::Macos,
        arch: arch.to_string(),
        ..Machine::default()
    };
    for line in sysctl.split('\n') {
        let Some((key, value)) = pair(line, b':') else {
            continue;
        };
        match key {
            "hw.memsize" => m.ram = int(value),
            "hw.ncpu" => m.cores = int(value).min(1 << 16) as u32,
            "hw.perflevel0.logicalcpu" => {
                m.performance_cores = int(value).min(1 << 16) as u32;
            }
            "hw.perflevel1.logicalcpu" => {
                m.efficiency_cores = int(value).min(1 << 16) as u32;
            }
            "machdep.cpu.brand_string" => m.cpu = value.to_string(),
            "kern.osproductversion" => m.os_version = value.to_string(),
            "iogpu.wired_limit_mb" => m.gpu_wired_limit = int(value) << 20,
            _ => {}
        }
    }
    // Apple silicon's GPU is the chip's own, on the same memory; an Intel Mac's
    // GPUs are not listed here.
    if machine::apple_chip(&m.cpu).is_some() {
        m.gpus = vec![Gpu {
            vendor: machine::Vendor::Apple,
            name: m.cpu.clone(),
            unified: true,
            ..Gpu::default()
        }];
    }
    m
}

/// One PCI function from /sys/bus/pci/devices/SLOT: its class, vendor and
/// device files, and amdgpu's VRAM size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pci<'a> {
    pub slot: &'a str,
    pub class: &'a str,
    pub vendor: &'a str,
    pub device: &'a str,
    pub vram: &'a str,
}

/// /proc/driver/nvidia/gpus/SLOT/information.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvidiaInfo<'a> {
    pub slot: &'a str,
    pub text: &'a str,
}

/// Upstream: `parse.zig:34  pub const LinuxTexts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinuxTexts<'a> {
    pub meminfo: &'a str,
    pub cpuinfo: &'a str,
    /// /etc/os-release.
    pub os_release: &'a str,
    /// /proc/sys/kernel/osrelease.
    pub kernel: &'a str,
    pub pci: &'a [Pci<'a>],
    pub nvidia: &'a [NvidiaInfo<'a>],
    /// /sys/class/kfd/kfd/topology/nodes/N/properties, in node order (AMD's
    /// gfx targets).
    pub kfd: &'a [&'a str],
}

/// Upstream: `parse.zig:48  pub fn linux`.
pub fn linux(arch: &str, t: &LinuxTexts<'_>) -> Machine {
    let mut m = Machine {
        os: Os::Linux,
        arch: arch.to_string(),
        ..Machine::default()
    };
    for line in t.meminfo.split('\n') {
        let Some((key, value)) = pair(line, b':') else {
            continue;
        };
        if key == "MemTotal" {
            m.ram = int(value) * 1024;
        }
    }
    let (cpu, cores) = cpuinfo(t.cpuinfo);
    m.cpu = cpu;
    m.cores = cores;
    for line in t.os_release.split('\n') {
        let Some((key, value)) = pair(line, b'=') else {
            continue;
        };
        if key == "PRETTY_NAME" {
            m.os_version = value.trim_matches(['"', '\'']).to_string();
        }
    }
    let kernel = t.kernel.to_ascii_lowercase();
    m.wsl = kernel.contains("microsoft") || kernel.contains("wsl");
    let mut gfx: Vec<String> = Vec::new();
    for props in t.kfd {
        if let Some(g) = gfx_target(props) {
            gfx.push(g);
        }
    }
    let mut gpus: Vec<Gpu> = Vec::new();
    let mut amd = 0usize;
    for d in t.pci {
        // display controllers only (class 0x03xxxx): VGA, 3D (a data-center
        // card) and other display
        let class = d.class.trim_matches([' ', '\r', '\n']);
        if !class.starts_with("0x03") {
            continue;
        }
        let vendor = machine::vendor_of(d.vendor);
        if vendor == machine::Vendor::Other || vendor == machine::Vendor::Apple {
            continue;
        }
        let pci = format!("{}:{}", hex4(d.vendor), hex4(d.device));
        let mut g = Gpu {
            vendor,
            name: String::new(),
            pci: pci.clone(),
            ..Gpu::default()
        };
        match vendor {
            machine::Vendor::Nvidia => {
                for info in t.nvidia {
                    if info.slot == d.slot {
                        let model = field(info.text, "Model").unwrap_or("");
                        if !model.is_empty() && !model.eq_ignore_ascii_case("unknown") {
                            g.name = model.to_string();
                        }
                    }
                }
                if g.name.is_empty() {
                    g.name = machine::pci_name(&pci)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("NVIDIA GPU ({pci})"));
                }
                g = machine::with_table(g);
            }
            machine::Vendor::Amd => {
                if amd < gfx.len() {
                    g.gfx = gfx[amd].clone();
                }
                amd += 1;
                g.memory = int(d.vram);
                g.name = if !g.gfx.is_empty() {
                    format!("AMD GPU ({})", g.gfx)
                } else {
                    format!("AMD GPU ({pci})")
                };
            }
            _ => g.name = format!("Intel GPU ({pci})"),
        }
        gpus.push(g);
    }
    m.gpus = gpus;
    m
}

/// The CPU's name and logical cores: x86's "model name", else Arm's parts by
/// count ("Cortex-X925 x10 + ...").
fn cpuinfo(text: &str) -> (String, u32) {
    let mut name: &str = "";
    let mut cores: u32 = 0;
    let mut parts: [(u64, u32); 8] = [(0, 0); 8];
    let mut kinds = 0usize;
    for line in text.split('\n') {
        let Some((key, value)) = pair(line, b':') else {
            continue;
        };
        if key == "processor" {
            cores += 1;
        }
        if key == "model name" && name.is_empty() {
            name = value;
        }
        if key != "CPU part" {
            continue;
        }
        let Ok(id) = u64::from_str_radix(trim_hex(value), 16) else {
            continue;
        };
        let mut found = None;
        for (i, p) in parts[..kinds].iter().enumerate() {
            if p.0 == id {
                found = Some(i);
                break;
            }
        }
        let at = match found {
            Some(i) => i,
            None => {
                if kinds == parts.len() {
                    continue;
                }
                parts[kinds] = (id, 0);
                let at = kinds;
                kinds += 1;
                at
            }
        };
        parts[at].1 += 1;
    }
    if !name.is_empty() || kinds == 0 {
        return (name.to_string(), cores);
    }
    let mut out: Vec<String> = Vec::new();
    for (id, n) in &parts[..kinds] {
        if let Some(part) = arm_part(*id) {
            out.push(format!("{part} x{n}"));
        } else {
            out.push(format!("Arm part 0x{id:x} x{n}"));
        }
    }
    (out.join(" + "), cores)
}

/// Arm's own core part numbers (the GB10's two kinds, Grace's and the
/// Neoverse server cores).
fn arm_part(id: u64) -> Option<&'static str> {
    match id {
        0xd87 => Some("Cortex-X925"),
        0xd85 => Some("Cortex-A725"),
        0xd4f => Some("Neoverse-V2"),
        0xd40 => Some("Neoverse-V1"),
        0xd0c => Some("Neoverse-N1"),
        0xd49 => Some("Neoverse-N2"),
        _ => None,
    }
}

/// A kfd node's "gfx_target_version 110501" as "gfx1151"; null for a CPU
/// node (0) or none.
fn gfx_target(props: &str) -> Option<String> {
    for line in props.split('\n') {
        let mut words = line.split([' ', '\t', '\r']).filter(|w| !w.is_empty());
        if words.next() != Some("gfx_target_version") {
            continue;
        }
        let Ok(v) = words.next()?.parse::<u32>() else {
            return None;
        };
        if v == 0 {
            return None;
        }
        return Some(format!("gfx{}{:x}{:x}", v / 10000, (v / 100) % 100, v % 100));
    }
    None
}

/// One adapter as DXGI lists it (IDXGIAdapter1::GetDesc1), its description
/// already UTF-8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adapter<'a> {
    pub name: &'a str,
    pub vendor: u32,
    pub device: u32,
    pub memory: u64,
    pub software: bool,
}

/// Upstream: `parse.zig:171  pub const WindowsReadings`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowsReadings<'a> {
    /// The registry's ProcessorNameString.
    pub cpu: &'a str,
    /// The registry's CurrentBuild ("26100").
    pub build: &'a str,
    pub cores: u32,
    pub ram: u64,
    pub adapters: &'a [Adapter<'a>],
}

/// Upstream: `parse.zig:181  pub fn windows`.
pub fn windows(arch: &str, r: &WindowsReadings<'_>) -> Machine {
    let mut m = Machine {
        os: Os::Windows,
        arch: arch.to_string(),
        cpu: r.cpu.trim_matches(' ').to_string(),
        os_version: r.build.to_string(),
        cores: r.cores,
        ram: r.ram,
        ..Machine::default()
    };
    let mut gpus: Vec<Gpu> = Vec::new();
    for d in r.adapters {
        if d.software {
            continue; // the Basic Render Driver
        }
        let vendor = match d.vendor {
            0x10de => machine::Vendor::Nvidia,
            0x1002 => machine::Vendor::Amd,
            0x8086 => machine::Vendor::Intel,
            _ => continue, // remote and virtual display adapters
        };
        let pci = format!("{:04x}:{:04x}", d.vendor, d.device);
        // a twin entry for one card (one adapter per output on some drivers)
        // is listed once
        if gpus
            .iter()
            .any(|g| g.pci == pci && g.name == d.name && g.memory == d.memory)
        {
            continue;
        }
        let mut g = Gpu {
            vendor,
            name: d.name.to_string(),
            pci,
            memory: d.memory,
            ..Gpu::default()
        };
        if vendor == machine::Vendor::Nvidia {
            if g.name.is_empty() {
                g.name = machine::pci_name(&g.pci)
                    .map(str::to_string)
                    .unwrap_or_else(|| "NVIDIA GPU".to_string());
            }
            g = machine::with_table(g);
            if g.unified {
                // an integrated GB10's small dedicated carve-out is not its memory
                g.memory = 0;
            }
        }
        gpus.push(g);
    }
    m.gpus = gpus;
    m
}

fn pair(line: &str, sep: u8) -> Option<(&str, &str)> {
    let at = line.find(sep as char)?;
    Some((
        line[..at].trim_matches([' ', '\t', '\r']),
        line[at + 1..].trim_matches([' ', '\t', '\r']),
    ))
}

/// The value of "Key: value" in a driver's text, tabs and spaces trimmed.
fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    for line in text.split('\n') {
        let (k, v) = pair(line, b':')?;
        if k == key {
            return Some(v);
        }
    }
    None
}

/// The leading digits of `text` as a number ("131072000 kB": 131072000); 0
/// when it starts with none.
fn int(text: &str) -> u64 {
    let t = text.trim_matches([' ', '\t', '\r', '\n']);
    let end = t.bytes().take_while(u8::is_ascii_digit).count();
    t[..end].parse::<u64>().unwrap_or(0)
}

fn trim_hex(text: &str) -> &str {
    let t = text.trim_matches([' ', '\t', '\r', '\n']);
    t.strip_prefix("0x").unwrap_or(t)
}

/// A sysfs id ("0x10de\n") as its four hex digits ("10de").
fn hex4(text: &str) -> &str {
    let t = trim_hex(text);
    &t[..t.len().min(4)]
}

// The Windows field's unused Source import is kept for parity with upstream's
// explicit `.source = .os` default on parsed GPUs.
const _: Source = Source::Os;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::machine::{AppleChip, Source, Tier, Vendor};

    const M3_ULTRA: &str = "machdep.cpu.brand_string: Apple M3 Ultra\nkern.osproductversion: 27.2.1\nhw.memsize: 274877906944\nhw.ncpu: 32\nhw.perflevel0.logicalcpu: 24\nhw.perflevel1.logicalcpu: 8\niogpu.wired_limit_mb: 0\n";
    const M5_ULTRA: &str = "machdep.cpu.brand_string: Apple M5 Ultra\nkern.osproductversion: 27.0.1\nhw.memsize: 274877906944\nhw.ncpu: 36\nhw.perflevel0.logicalcpu: 12\nhw.perflevel1.logicalcpu: 24\niogpu.wired_limit_mb: 0\n";
    const M1_MAX_WIRED: &str = "machdep.cpu.brand_string: Apple M1 Max\nkern.osproductversion: 15.6\nhw.memsize: 34359738368\nhw.ncpu: 10\nhw.perflevel0.logicalcpu: 8\nhw.perflevel1.logicalcpu: 2\niogpu.wired_limit_mb: 28672\n";
    const INTEL_MAC: &str = "machdep.cpu.brand_string: Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz\nkern.osproductversion: 15.6\nhw.memsize: 34359738368\nhw.ncpu: 16\n";

    fn gb10_cpuinfo() -> String {
        let mut text = String::new();
        for i in 0..20 {
            let part = if i < 10 { "d85" } else { "d87" };
            text.push_str(&format!(
                "processor\t: {i}\nBogoMIPS\t: 2000.00\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU part\t: 0x{part}\n\n"
            ));
        }
        text
    }

    fn gb10<'a>(cpuinfo: &'a str) -> LinuxTexts<'a> {
        const INFORMATION: &str = "Model: \t\t Unknown\nIRQ:   \t\t 485\nGPU UUID: \t GPU-00000000-0000-0000-0000-000000000000\nVideo BIOS: \t ??.??.??.??.??\nBus Type: \t PCIe\nDMA Size: \t 41 bits\nDMA Mask: \t 0x1ffffffffff\nBus Location: \t 000f:01:00.0\nDevice Minor: \t 0\nGPU Firmware: \t 580.173.02\nGPU Excluded:\t No\n";
        const PCI: &[Pci<'static>] = &[
            Pci { slot: "0000:00:00.0", class: "0x060400\n", vendor: "0x10de\n", device: "0x22ce\n", vram: "" },
            Pci { slot: "000f:01:00.0", class: "0x030000\n", vendor: "0x10de\n", device: "0x2e12\n", vram: "" },
        ];
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo { slot: "000f:01:00.0", text: INFORMATION }];
        LinuxTexts {
            meminfo: "MemTotal:       127535340 kB\nMemFree:        13053236 kB\nMemAvailable:   12700884 kB\n",
            cpuinfo,
            os_release: "PRETTY_NAME=\"Ubuntu 24.04.5 LTS\"\nNAME=\"Ubuntu\"\nVERSION_ID=\"24.04\"\n",
            kernel: "6.17.0-1029-nvidia\n",
            pci: PCI,
            nvidia: NVIDIA,
            kfd: &[],
        }
    }

    fn rtx3090() -> LinuxTexts<'static> {
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo { slot: "0000:0b:00.0", text: "Model: \t\t NVIDIA GeForce RTX 3090\nIRQ:   \t\t 112\nBus Type: \t PCIe\n" }];
        const PCI: &[Pci<'static>] = &[
            Pci { slot: "0000:0b:00.0", class: "0x030000\n", vendor: "0x10de\n", device: "0x2204\n", vram: "" },
            Pci { slot: "0000:0b:00.1", class: "0x040300\n", vendor: "0x10de\n", device: "0x1aef\n", vram: "" },
        ];
        LinuxTexts {
            meminfo: "MemTotal:       65756196 kB\nMemAvailable:   60123456 kB\n",
            cpuinfo: "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 9 5950X 16-Core Processor\n\nprocessor\t: 1\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 9 5950X 16-Core Processor\n\n",
            os_release: "NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\n",
            kernel: "6.8.0-45-generic\n",
            pci: PCI,
            nvidia: NVIDIA,
            kfd: &[],
        }
    }

    fn h100() -> LinuxTexts<'static> {
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo { slot: "0000:18:00.0", text: "Model: \t\t NVIDIA H100 80GB HBM3\nBus Type: \t PCIe\n" }];
        const PCI: &[Pci<'static>] = &[Pci { slot: "0000:18:00.0", class: "0x030200\n", vendor: "0x10de\n", device: "0x2330\n", vram: "" }];
        LinuxTexts {
            meminfo: "MemTotal:       2113529856 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Platinum 8480+\n",
            os_release: "PRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\n",
            kernel: "",
            pci: PCI,
            nvidia: NVIDIA,
            kfd: &[],
        }
    }

    fn wsl<'a>() -> LinuxTexts<'a> {
        LinuxTexts {
            meminfo: "MemTotal:       32768000 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X 16-Core Processor\n\n",
            os_release: "PRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\n",
            kernel: "6.6.87-microsoft-standard-WSL2\n",
            pci: &[],
            nvidia: &[],
            kfd: &[],
        }
    }

    fn strix_halo<'a>(pci: &'a [Pci<'a>], kfd: &'a [&'a str]) -> LinuxTexts<'a> {
        LinuxTexts {
            meminfo: "MemTotal:       131072000 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n\n",
            os_release: "PRETTY_NAME=\"Fedora Linux 42 (Workstation Edition)\"\n",
            kernel: "",
            pci,
            nvidia: &[],
            kfd,
        }
    }

    /// Mirrors `device/parse_test.zig:10`.
    #[test]
    fn device_scan_a_macs_sysctl_text_is_its_chip_cores_unified_memory_and_one_apple_gpu() {
        let m = macos("aarch64", M3_ULTRA);
        assert_eq!(m.os, Os::Macos);
        assert_eq!(m.cpu, "Apple M3 Ultra");
        assert_eq!(m.os_version, "27.2.1");
        assert_eq!(m.ram, 256 << 30);
        assert_eq!(m.cores, 32);
        assert_eq!(m.performance_cores, 24);
        assert_eq!(m.efficiency_cores, 8);
        assert_eq!(m.gpu_wired_limit, 0);
        assert_eq!(m.gpus.len(), 1);
        assert_eq!(m.gpus[0].vendor, Vendor::Apple);
        assert!(m.gpus[0].unified);
        assert_eq!(machine::apple_chip(&m.cpu), Some(AppleChip { generation: 3, tier: Tier::Ultra }));
        let m5 = macos("aarch64", M5_ULTRA);
        assert_eq!(machine::apple_chip(&m5.cpu), Some(AppleChip { generation: 5, tier: Tier::Ultra }));
        let wired = macos("aarch64", M1_MAX_WIRED);
        assert_eq!(wired.gpu_wired_limit, 28672 << 20);
        assert_eq!(machine::apple_chip(&wired.cpu), Some(AppleChip { generation: 1, tier: Tier::Max }));
    }

    /// Mirrors `device/parse_test.zig:33`.
    #[test]
    fn device_scan_an_intel_mac_lists_no_apple_gpu_and_is_no_apple_chip() {
        let m = macos("x86_64", INTEL_MAC);
        assert_eq!(m.gpus.len(), 0);
        assert!(machine::apple_chip(&m.cpu).is_none());
        assert!(machine::apple_chip("Apple").is_none());
        assert!(machine::apple_chip("Apple Mx").is_none());
        assert!(machine::apple_chip("AMD Radeon Pro").is_none());
        assert_eq!(machine::apple_chip("Apple M4"), Some(AppleChip { generation: 4, tier: Tier::Base }));
        assert_eq!(machine::apple_chip("Apple M4 Pro"), Some(AppleChip { generation: 4, tier: Tier::Pro }));
    }

    /// Mirrors `device/parse_test.zig:42`.
    #[test]
    fn device_scan_a_gb10s_proc_and_sys_readings_its_drivers_unknown_model_named_from_the_pci_id() {
        let cpuinfo = gb10_cpuinfo();
        let m = linux("aarch64", &gb10(&cpuinfo));
        assert_eq!(m.os, Os::Linux);
        assert_eq!(m.ram, 127_535_340 * 1024);
        assert_eq!(m.cores, 20);
        assert_eq!(m.cpu, "Cortex-A725 x10 + Cortex-X925 x10");
        assert_eq!(m.os_version, "Ubuntu 24.04.5 LTS");
        assert!(!m.wsl);
        assert_eq!(m.gpus.len(), 1);
        let g = &m.gpus[0];
        assert_eq!(g.name, "NVIDIA GB10");
        assert_eq!(g.pci, "10de:2e12");
        assert_eq!(g.sm, 121);
        assert!(g.unified);
        assert_eq!(g.memory, 0);
        assert_eq!(g.source, Source::Table);
        assert_eq!(machine::platform(&m), Some("NVIDIA GB10 (DGX Spark class)"));
    }

    /// Mirrors `device/parse_test.zig:61`.
    #[test]
    fn device_scan_an_rtx_3090_desktop_and_a_hopper_server_named_by_the_drivers_information_file() {
        let m = linux("x86_64", &rtx3090());
        assert_eq!(m.cpu, "AMD Ryzen 9 5950X 16-Core Processor");
        assert_eq!(m.cores, 2);
        assert_eq!(m.gpus.len(), 1);
        assert_eq!(m.gpus[0].name, "NVIDIA GeForce RTX 3090");
        assert_eq!(m.gpus[0].sm, 86);
        assert_eq!(m.gpus[0].memory, 24 << 30);
        let h = linux("x86_64", &h100());
        assert_eq!(h.gpus.len(), 1);
        assert_eq!(h.gpus[0].sm, 90);
        assert_eq!(h.gpus[0].memory, 0);
    }

    /// Mirrors `device/parse_test.zig:76`.
    #[test]
    fn device_scan_wsl_is_told_by_its_kernel_and_an_amd_apus_gfx_target_comes_from_kfd() {
        let w = linux("x86_64", &wsl());
        assert!(w.wsl);
        assert_eq!(w.gpus.len(), 0);
        let pci = [Pci { slot: "0000:c5:00.0", class: "0x038000\n", vendor: "0x1002\n", device: "0x1586\n", vram: "103079215104\n" }];
        let kfd = ["cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\n", "cpu_cores_count 0\nsimd_count 80\ngfx_target_version 110501\n"];
        let t = strix_halo(&pci, &kfd);
        let a = linux("x86_64", &t);
        assert_eq!(a.gpus.len(), 1);
        assert_eq!(a.gpus[0].vendor, Vendor::Amd);
        assert_eq!(a.gpus[0].gfx, "gfx1151");
        assert_eq!(a.gpus[0].name, "AMD GPU (gfx1151)");
        assert_eq!(a.gpus[0].memory, 96 << 30);
    }

    /// Mirrors `device/parse_test.zig:89`.
    #[test]
    fn device_scan_windows_dxgi_adapters_the_software_renderer_left_out_an_integrated_gb10s_carve_out_dropped() {
        let adapters = [
            Adapter { name: "NVIDIA GeForce RTX 5090", vendor: 0x10de, device: 0x2b85, memory: 34_190_917_632, software: false },
            Adapter { name: "Microsoft Basic Render Driver", vendor: 0x1414, device: 0x8c, memory: 0, software: true },
        ];
        let r = WindowsReadings { cpu: "AMD Ryzen 9 9950X3D 16-Core Processor           ", build: "26100", cores: 32, ram: 68_451_041_280, adapters: &adapters };
        let m = windows("x86_64", &r);
        assert_eq!(m.os, Os::Windows);
        assert_eq!(m.cpu, "AMD Ryzen 9 9950X3D 16-Core Processor");
        assert_eq!(m.gpus.len(), 1);
        assert_eq!(m.gpus[0].name, "NVIDIA GeForce RTX 5090");
        assert_eq!(m.gpus[0].pci, "10de:2b85");
        assert_eq!(m.gpus[0].sm, 120);
        assert_eq!(m.gpus[0].memory, 34_190_917_632);
        assert_eq!(machine::os_name(&m), "Windows 11 (build 26100)");
        let adapters = [Adapter { name: "NVIDIA GB10", vendor: 0x10de, device: 0x2e12, memory: 536_870_912, software: false }];
        let r = WindowsReadings { cpu: "Arm processor", build: "26200", cores: 20, ram: 137_438_953_472, adapters: &adapters };
        let s = windows("aarch64", &r);
        assert!(s.gpus[0].unified);
        assert_eq!(s.gpus[0].memory, 0);
        assert_eq!(s.gpus[0].sm, 121);
    }

    /// Mirrors `device/parse_test.zig:108`.
    #[test]
    fn device_scan_the_name_table_matches_whole_words_and_keeps_model_numbers_apart() {
        assert_eq!(machine::known_nvidia("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition").map(|k| k.sm), Some(120));
        assert_eq!(machine::known_nvidia("NVIDIA RTX PRO 6000 Blackwell Server Edition").map(|k| k.memory_gib), Some(96));
        assert_eq!(machine::known_nvidia("NVIDIA RTX 5000 Ada Generation").map(|k| k.sm), Some(89));
        assert_eq!(machine::known_nvidia("Quadro RTX 5000").map(|k| k.sm), Some(75));
        assert_eq!(machine::known_nvidia("NVIDIA RTX A6000").map(|k| k.sm), Some(86));
        assert_eq!(machine::known_nvidia("NVIDIA A100-SXM4-80GB").map(|k| k.sm), Some(80));
        assert_eq!(machine::known_nvidia("NVIDIA A10").map(|k| k.sm), Some(86));
        assert_eq!(machine::known_nvidia("NVIDIA L4").map(|k| k.sm), Some(89));
        assert_eq!(machine::known_nvidia("NVIDIA L40S").map(|k| k.sm), Some(89));
        assert_eq!(machine::known_nvidia("NVIDIA GeForce RTX 4090 D").map(|k| k.sm), Some(89));
        assert_eq!(machine::known_nvidia("NVIDIA GB300").map(|k| k.sm), Some(103));
        assert!(machine::known_nvidia("NVIDIA A10G").is_none());
        assert_eq!(machine::short_name("NVIDIA GeForce RTX 5090"), "RTX 5090");
    }

    /// Mirrors `device/parse_test.zig:127`.
    #[test]
    fn device_scan_the_fingerprint_follows_the_hardware_the_os_lists_and_nothing_the_driver_adds() {
        let cpuinfo = gb10_cpuinfo();
        let m = linux("aarch64", &gb10(&cpuinfo));
        let fp = machine::fingerprint(&m);
        assert_eq!(fp, machine::fingerprint(&linux("aarch64", &gb10(&cpuinfo))));
        let mut more = m.clone();
        more.ram += 64 << 30;
        assert_ne!(fp, machine::fingerprint(&more));
        let mut other = m.clone();
        other.gpus.clear();
        assert_ne!(fp, machine::fingerprint(&other));
        let mut drifted = m.clone();
        drifted.ram += 100 << 20;
        assert_eq!(fp, machine::fingerprint(&drifted));
    }
}
