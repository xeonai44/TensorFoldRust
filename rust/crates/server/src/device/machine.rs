//! The machine a `tensorfold device` scan finds: OS, CPU, RAM and GPUs;
//! never a serial, host or user name, or path.
//!
//! Port of `zig/src/server/device/machine.zig` (215 lines). The record's
//! borrowed names are owned strings here, and the caller's format buffers are
//! returned strings.

use tensorfold_core::wyhash::Wyhash;

/// The OS a machine runs.
///
/// Upstream: `machine.zig:4  pub const Os`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Os {
    Macos,
    Linux,
    Windows,
    #[default]
    Other,
}

impl Os {
    /// The tag name the fingerprint hashes.
    pub fn tag(self) -> &'static str {
        match self {
            Os::Macos => "macos",
            Os::Linux => "linux",
            Os::Windows => "windows",
            Os::Other => "other",
        }
    }
}

/// A GPU's maker.
///
/// Upstream: `machine.zig:5  pub const Vendor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    #[default]
    Other,
}

impl Vendor {
    /// The tag name the fingerprint hashes.
    pub fn tag(self) -> &'static str {
        match self {
            Vendor::Nvidia => "nvidia",
            Vendor::Amd => "amd",
            Vendor::Intel => "intel",
            Vendor::Apple => "apple",
            Vendor::Other => "other",
        }
    }
}

/// Where a GPU's facts came from: the OS's own listing, the known-card table,
/// or the GPU's driver.
///
/// Upstream: `machine.zig:7  pub const Source`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    #[default]
    Os,
    Table,
    Driver,
}

/// One GPU the scan found.
///
/// Upstream: `machine.zig:9  pub const Gpu`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gpu {
    pub vendor: Vendor,
    pub name: String,
    /// Device memory in bytes; 0 for unified memory (the system's RAM) or
    /// when unknown.
    pub memory: u64,
    pub unified: bool,
    /// NVIDIA's compute capability as 10 * major + minor (121 is sm_121); 0
    /// when unknown or not NVIDIA.
    pub sm: u32,
    /// AMD's gfx target ("gfx1151"); empty when unknown or not AMD.
    pub gfx: String,
    /// The PCI vendor and device ids ("10de:2b85"); empty where the OS lists
    /// none (Apple, a driver's list).
    pub pci: String,
    /// Where `sm`, `memory` and `unified` came from.
    pub source: Source,
}

/// The whole scan.
///
/// Upstream: `machine.zig:25  pub const Machine`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    pub os: Os,
    pub os_version: String,
    pub arch: String,
    pub cpu: String,
    pub cores: u32,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
    pub ram: u64,
    /// macOS's GPU wired limit (iogpu.wired_limit_mb) in bytes; 0 when unset
    /// or not a Mac.
    pub gpu_wired_limit: u64,
    /// Linux under WSL 2: the GPUs reach it through the driver alone, so the
    /// OS's own listing has none.
    pub wsl: bool,
    pub gpus: Vec<Gpu>,
}

/// An Apple chip's tier.
///
/// Upstream: `machine.zig:41  pub const Tier`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tier {
    #[default]
    Base,
    Pro,
    Max,
    Ultra,
}

/// An Apple chip named by generation and tier.
///
/// Upstream: `machine.zig:42  pub const AppleChip`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppleChip {
    pub generation: u32,
    pub tier: Tier,
}

/// "Apple M3 Ultra" as generation 3, Ultra; None for any other CPU name (an
/// Intel Mac's included).
///
/// Upstream: `machine.zig:45  pub fn appleChip`.
pub fn apple_chip(name: &str) -> Option<AppleChip> {
    let mut words = name.split(' ').filter(|w| !w.is_empty());
    if !words.next()?.eq_ignore_ascii_case("apple") {
        return None;
    }
    let m = words.next()?;
    if m.len() < 2 || !m.starts_with(['M', 'm']) {
        return None;
    }
    let generation: u32 = m[1..].parse().ok()?;
    if generation == 0 {
        return None;
    }
    let tier = match words.next() {
        Some(t) if t.eq_ignore_ascii_case("ultra") => Tier::Ultra,
        Some(t) if t.eq_ignore_ascii_case("max") => Tier::Max,
        Some(t) if t.eq_ignore_ascii_case("pro") => Tier::Pro,
        _ => Tier::Base,
    };
    Some(AppleChip { generation, tier })
}

/// A card the table knows: its compute capability and, for the named
/// platforms, its memory.
///
/// Upstream: `machine.zig:60  pub const Known`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Known {
    pub sm: u32,
    pub memory_gib: u32,
    pub unified: bool,
}

/// Name patterns, first match wins: every word of `all` must appear in the
/// name as a whole word, in any case.
///
/// Upstream: `machine.zig:63  const Pattern`.
struct Pattern {
    all: &'static [&'static str],
    known: Known,
}

/// Upstream: `machine.zig:64  const patterns`.
const PATTERNS: &[Pattern] = &[
    Pattern {
        all: &["GB10"],
        known: Known {
            sm: 121,
            memory_gib: 0,
            unified: true,
        },
    },
    Pattern {
        all: &["RTX", "PRO", "6000", "Blackwell"],
        known: Known {
            sm: 120,
            memory_gib: 96,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "PRO", "Blackwell"],
        known: Known {
            sm: 120,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["Thor"],
        known: Known {
            sm: 110,
            memory_gib: 0,
            unified: true,
        },
    },
    Pattern {
        all: &["GB300"],
        known: Known {
            sm: 103,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["B300"],
        known: Known {
            sm: 103,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["GB200"],
        known: Known {
            sm: 100,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["B200"],
        known: Known {
            sm: 100,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["B100"],
        known: Known {
            sm: 100,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["GH200"],
        known: Known {
            sm: 90,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["H100"],
        known: Known {
            sm: 90,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["H200"],
        known: Known {
            sm: 90,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["H800"],
        known: Known {
            sm: 90,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["H20"],
        known: Known {
            sm: 90,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["Quadro", "RTX"],
        known: Known {
            sm: 75,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["Ada"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "5090"],
        known: Known {
            sm: 120,
            memory_gib: 32,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "5080"],
        known: Known {
            sm: 120,
            memory_gib: 16,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "5070"],
        known: Known {
            sm: 120,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "5060"],
        known: Known {
            sm: 120,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "4090"],
        known: Known {
            sm: 89,
            memory_gib: 24,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "4080"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "4070"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "4060"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["L40S"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["L40"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["L4"],
        known: Known {
            sm: 89,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "3090"],
        known: Known {
            sm: 86,
            memory_gib: 24,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "3080"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "3070"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "3060"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A100"],
        known: Known {
            sm: 80,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A800"],
        known: Known {
            sm: 80,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A30"],
        known: Known {
            sm: 80,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A40"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A10"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A6000"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A5000"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["A4000"],
        known: Known {
            sm: 86,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "2080"],
        known: Known {
            sm: 75,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "2070"],
        known: Known {
            sm: 75,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["RTX", "2060"],
        known: Known {
            sm: 75,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["T4"],
        known: Known {
            sm: 75,
            memory_gib: 0,
            unified: false,
        },
    },
    Pattern {
        all: &["V100"],
        known: Known {
            sm: 70,
            memory_gib: 0,
            unified: false,
        },
    },
];

/// What the table says of an NVIDIA card by its name ("NVIDIA GeForce RTX
/// 5090"); None for a card it does not know.
///
/// Upstream: `machine.zig:112  pub fn knownNvidia`.
pub fn known_nvidia(name: &str) -> Option<Known> {
    for p in PATTERNS {
        if p.all.iter().all(|want| has_word(name, want)) {
            return Some(p.known);
        }
    }
    None
}

/// PCI device ids whose driver may give no name (GB10's open kernel module
/// reports "Model: Unknown").
///
/// Upstream: `machine.zig:123  const pci_names`.
const PCI_NAMES: &[(&str, &str)] = &[("10de:2e12", "NVIDIA GB10")];

/// The name of a card the OS lists only by its PCI ids, when the table knows
/// it.
///
/// Upstream: `machine.zig:128  pub fn pciName`.
pub fn pci_name(pci: &str) -> Option<&'static str> {
    PCI_NAMES
        .iter()
        .find(|row| row.0.eq_ignore_ascii_case(pci))
        .map(|row| row.1)
}

/// `word` in `text` as a whole word, case-insensitive: "L4" is in "NVIDIA L4",
/// not in "NVIDIA L40S".
///
/// Upstream: `machine.zig:134  fn hasWord`.
fn has_word(text: &str, word: &str) -> bool {
    text.split([' ', '-', '_', '(', ')', ',', '/'])
        .filter(|w| !w.is_empty())
        .any(|w| w.eq_ignore_ascii_case(word))
}

/// Whether `text` starts with `prefix`, ignoring ASCII case.
fn starts_with_ignore_case(text: &str, prefix: &str) -> bool {
    text.len() >= prefix.len() && text[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// The vendor of a PCI vendor id ("10de" or "0x10de").
///
/// Upstream: `machine.zig:141  pub fn vendorOf`.
pub fn vendor_of(id: &str) -> Vendor {
    let hex = id.strip_prefix("0x").unwrap_or(id);
    let v = u16::from_str_radix(hex.trim_matches([' ', '\r', '\n']), 16).ok();
    match v {
        Some(0x10de) => Vendor::Nvidia,
        Some(0x1002) => Vendor::Amd,
        Some(0x8086) => Vendor::Intel,
        Some(0x106b) => Vendor::Apple,
        _ => Vendor::Other,
    }
}

/// A GPU with the table's facts filled in where the OS gave none.
///
/// Upstream: `machine.zig:154  pub fn withTable`.
pub fn with_table(g: Gpu) -> Gpu {
    if g.vendor != Vendor::Nvidia {
        return g;
    }
    let Some(k) = known_nvidia(&g.name) else {
        return g;
    };
    let mut out = g;
    if out.sm == 0 {
        out.sm = k.sm;
    }
    if out.memory == 0 && !k.unified {
        out.memory = u64::from(k.memory_gib) << 30;
    }
    out.unified = out.unified || k.unified;
    if out.source == Source::Os {
        out.source = Source::Table;
    }
    out
}

/// The name a person knows a GPU by: "RTX 5090", "GB10", "Apple M3 Ultra".
///
/// Upstream: `machine.zig:166  pub fn shortName`.
pub fn short_name(name: &str) -> &str {
    let mut s = name.trim_matches(' ');
    for prefix in ["NVIDIA ", "GeForce "] {
        if starts_with_ignore_case(s, prefix) {
            s = &s[prefix.len()..];
        }
    }
    s
}

/// A hardware fingerprint over the OS's own listing: a rescan follows a new
/// GPU, more RAM or another OS.
///
/// Upstream: `machine.zig:175  pub fn fingerprint`.
pub fn fingerprint(m: &Machine) -> [u8; 16] {
    let mut h = Wyhash::init(0x5446_5f44_4556);
    h.update(m.os.tag().as_bytes());
    h.update(m.arch.as_bytes());
    h.update(m.cpu.as_bytes());
    h.update(&m.cores.to_ne_bytes());
    let gib: u64 = (m.ram + (1 << 29)) >> 30;
    h.update(&gib.to_ne_bytes());
    h.update(&[u8::from(m.wsl)]);
    for g in &m.gpus {
        h.update(g.vendor.tag().as_bytes());
        h.update(g.pci.as_bytes());
        h.update(g.name.as_bytes());
    }
    let x = h.final_();
    let hex = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for (i, b) in x.to_ne_bytes().iter().enumerate() {
        out[2 * i] = hex[(b >> 4) as usize];
        out[2 * i + 1] = hex[(b & 0xf) as usize];
    }
    out
}

/// The named platform a machine is, for its one-line summary: "NVIDIA GB10
/// (DGX Spark class)", "Apple M3 Ultra".
///
/// Upstream: `machine.zig:194  pub fn platform`.
pub fn platform(m: &Machine) -> Option<&str> {
    for g in &m.gpus {
        if g.vendor == Vendor::Nvidia && g.sm == 121 && has_word(&g.name, "GB10") {
            return Some("NVIDIA GB10 (DGX Spark class)");
        }
    }
    if apple_chip(&m.cpu).is_some() {
        return Some(&m.cpu);
    }
    None
}

/// The OS as a person names it: "macOS 27.2", "Windows 11 (build 26100)",
/// "Ubuntu 24.04.5 LTS".
///
/// Upstream: `machine.zig:201  pub fn osName` (the caller's buffer is an
/// owned string here).
pub fn os_name(m: &Machine) -> String {
    let v = m.os_version.as_str();
    match m.os {
        Os::Macos => {
            if v.is_empty() {
                "macOS".to_string()
            } else {
                format!("macOS {v}")
            }
        }
        Os::Windows => {
            let build: u32 = v.parse().unwrap_or(0);
            let name = if build >= 22000 {
                "Windows 11"
            } else if build > 0 {
                "Windows 10"
            } else {
                "Windows"
            };
            if build == 0 {
                name.to_string()
            } else {
                format!("{name} (build {build})")
            }
        }
        Os::Linux => {
            if !v.is_empty() {
                format!("{v}{}", if m.wsl { " (WSL)" } else { "" })
            } else if m.wsl {
                "Linux (WSL)".to_string()
            } else {
                "Linux".to_string()
            }
        }
        Os::Other => {
            if v.is_empty() {
                "an OS TensorFold does not build for".to_string()
            } else {
                v.to_string()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walks for the pure helpers; this one pins the Apple
    /// chip name reader.
    #[test]
    fn apple_chips_are_named_by_generation_and_tier() {
        assert_eq!(
            apple_chip("Apple M3 Ultra"),
            Some(AppleChip {
                generation: 3,
                tier: Tier::Ultra
            })
        );
        assert_eq!(
            apple_chip("Apple M2 Pro"),
            Some(AppleChip {
                generation: 2,
                tier: Tier::Pro
            })
        );
        assert_eq!(
            apple_chip("apple m1"),
            Some(AppleChip {
                generation: 1,
                tier: Tier::Base
            })
        );
        assert_eq!(
            apple_chip("Apple M4 Max Something"),
            Some(AppleChip {
                generation: 4,
                tier: Tier::Max
            })
        );
        assert_eq!(apple_chip("Apple M0"), None);
        assert_eq!(apple_chip("Apple X1"), None);
        assert_eq!(apple_chip("Intel(R) Core(TM) i9"), None);
        assert_eq!(apple_chip("Apple"), None);
    }

    /// Upstream has no walks; this one pins the known-card table's order and
    /// word matching, the PCI names, the vendors and the fill-in.
    #[test]
    fn the_known_table_matches_whole_words_in_order() {
        assert_eq!(
            known_nvidia("NVIDIA GeForce RTX 5090"),
            Some(Known {
                sm: 120,
                memory_gib: 32,
                unified: false
            })
        );
        // L40S is listed before L40 and L4.
        assert_eq!(known_nvidia("NVIDIA L40S").map(|k| k.sm), Some(89));
        assert_eq!(known_nvidia("NVIDIA L4").map(|k| k.sm), Some(89));
        assert_eq!(known_nvidia("NVIDIA T4").map(|k| k.sm), Some(75));
        assert_eq!(
            known_nvidia("NVIDIA GB10"),
            Some(Known {
                sm: 121,
                memory_gib: 0,
                unified: true
            })
        );
        assert_eq!(known_nvidia("NVIDIA GeForce RTX 509"), None);
        assert_eq!(known_nvidia("Some Other Card"), None);

        assert_eq!(pci_name("10de:2e12"), Some("NVIDIA GB10"));
        assert_eq!(pci_name("10DE:2E12"), Some("NVIDIA GB10"));
        assert_eq!(pci_name("0x10de:2e12"), None);

        assert_eq!(vendor_of("10de"), Vendor::Nvidia);
        assert_eq!(vendor_of("0x1002"), Vendor::Amd);
        assert_eq!(vendor_of(" 8086 \r\n"), Vendor::Intel);
        assert_eq!(vendor_of("106b"), Vendor::Apple);
        assert_eq!(vendor_of("ffff"), Vendor::Other);
        assert_eq!(vendor_of("zz"), Vendor::Other);

        let filled = with_table(Gpu {
            vendor: Vendor::Nvidia,
            name: "NVIDIA GeForce RTX 5080".to_string(),
            ..Gpu::default()
        });
        assert_eq!(filled.sm, 120);
        assert_eq!(filled.memory, 16 << 30);
        assert_eq!(filled.source, Source::Table);
        let kept = with_table(Gpu {
            vendor: Vendor::Nvidia,
            name: "NVIDIA GeForce RTX 5080".to_string(),
            sm: 1,
            memory: 2,
            source: Source::Driver,
            ..Gpu::default()
        });
        assert_eq!((kept.sm, kept.memory, kept.source), (1, 2, Source::Driver));
        let amd = with_table(Gpu {
            vendor: Vendor::Amd,
            name: "NVIDIA H100".to_string(),
            ..Gpu::default()
        });
        assert_eq!(amd.sm, 0);

        assert_eq!(short_name("NVIDIA GeForce RTX 5090"), "RTX 5090");
        assert_eq!(short_name(" Apple M3 Ultra "), "Apple M3 Ultra");
        assert_eq!(short_name("nvidia H100"), "H100");
    }

    fn machine() -> Machine {
        Machine {
            os: Os::Macos,
            os_version: "27.2".to_string(),
            arch: "aarch64".to_string(),
            cpu: "Apple M3 Ultra".to_string(),
            cores: 32,
            performance_cores: 24,
            efficiency_cores: 8,
            ram: 96 << 30,
            gpu_wired_limit: 0,
            wsl: false,
            gpus: vec![Gpu {
                vendor: Vendor::Apple,
                name: "Apple M3 Ultra".to_string(),
                unified: true,
                ..Gpu::default()
            }],
        }
    }

    /// Upstream has no walks; this one pins the fingerprint's determinism
    /// and what changes it.
    #[test]
    fn the_fingerprint_follows_the_listing() {
        let m = machine();
        let a = fingerprint(&m);
        assert_eq!(a, fingerprint(&m));
        assert_eq!(a.len(), 16);
        assert!(a.iter().all(|b| b.is_ascii_hexdigit()));
        let mut other = m.clone();
        other.cores += 1;
        assert_ne!(a, fingerprint(&other));
        let mut other = m.clone();
        other.wsl = true;
        assert_ne!(a, fingerprint(&other));
        let mut other = m.clone();
        other.gpus[0].name.push('X');
        assert_ne!(a, fingerprint(&other));
    }

    /// Upstream has no walks; this one pins the platform summary.
    #[test]
    fn the_platform_names_the_hardware() {
        let m = machine();
        assert_eq!(platform(&m), Some("Apple M3 Ultra"));
        let mut gb10 = m.clone();
        gb10.cpu = "unknown".to_string();
        gb10.gpus[0] = Gpu {
            vendor: Vendor::Nvidia,
            name: "NVIDIA GB10".to_string(),
            sm: 121,
            ..Gpu::default()
        };
        assert_eq!(platform(&gb10), Some("NVIDIA GB10 (DGX Spark class)"));
        let mut none = m;
        none.cpu = "Intel".to_string();
        none.gpus.clear();
        assert_eq!(platform(&none), None);
    }

    /// Upstream has no walks; this one pins each OS's line.
    #[test]
    fn the_os_line_names_the_platform() {
        let mut m = machine();
        assert_eq!(os_name(&m), "macOS 27.2");
        m.os_version.clear();
        assert_eq!(os_name(&m), "macOS");

        let windows = |build: &str| Machine {
            os: Os::Windows,
            os_version: build.to_string(),
            ..Machine::default()
        };
        assert_eq!(os_name(&windows("26100")), "Windows 11 (build 26100)");
        assert_eq!(os_name(&windows("19045")), "Windows 10 (build 19045)");
        assert_eq!(os_name(&windows("")), "Windows");

        let linux = |version: &str, wsl: bool| Machine {
            os: Os::Linux,
            os_version: version.to_string(),
            wsl,
            ..Machine::default()
        };
        assert_eq!(
            os_name(&linux("Ubuntu 24.04.5 LTS", false)),
            "Ubuntu 24.04.5 LTS"
        );
        assert_eq!(
            os_name(&linux("Ubuntu 24.04.5 LTS", true)),
            "Ubuntu 24.04.5 LTS (WSL)"
        );
        assert_eq!(os_name(&linux("", true)), "Linux (WSL)");
        assert_eq!(os_name(&linux("", false)), "Linux");

        let other = |version: &str| Machine {
            os: Os::Other,
            os_version: version.to_string(),
            ..Machine::default()
        };
        assert_eq!(os_name(&other("Haiku")), "Haiku");
        assert_eq!(os_name(&other("")), "an OS TensorFold does not build for");
    }
}
