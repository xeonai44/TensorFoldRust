//! The saved profile while it still describes this machine and binary, else
//! a new scan saved in its place.
//!
//! Port of `zig/src/server/device/scan.zig` (78 lines). File I/O uses std::fs
//! and the core atomic writer; the driver seam is a shared callback.

use super::machine::{self, Gpu, Machine, Os};
use super::profile::{self, Doc, Due, Scan};
use super::support::{Offer, Support};
use std::path::Path;

/// This binary's side: its version, what it serves, and how to ask the GPU's
/// driver (slow: `tensorfold device` only).
pub struct Binary<'a> {
    pub version: &'a str,
    pub offer: Offer,
    /// The driver's GPUs (CUDA), or None when it does not answer; None itself
    /// in a build that cannot ask.
    pub driver: Option<Box<dyn Fn() -> Option<Vec<Gpu>> + 'a>>,
}

/// Upstream: `scan.zig:19  pub const Current`.
pub struct Current {
    pub doc: Doc,
    /// What this binary derives for the machine (the saved record is the
    /// scanning binary's).
    pub support: Support,
    /// Why this call scanned; None when the saved profile was current.
    pub scanned: Option<Due>,
    /// The new scan reached the file (a read-only home or no home leaves it
    /// unsaved).
    pub saved: bool,
}

fn rescan_reason(
    old: Option<&Doc>,
    quick: &Machine,
    version: &str,
    asked: bool,
    want_full: bool,
) -> Option<Due> {
    let Some(saved) = old else {
        return Some(Due::Missing);
    };
    let fp = hex_bytes(&machine::fingerprint(quick));
    if let Some(why) = profile::due(Some(saved), &fp, version, asked, want_full) {
        return Some(why);
    }
    if quick.os == Os::Macos && saved.machine.gpu_wired_limit != quick.gpu_wired_limit {
        return Some(Due::Hardware);
    }
    None
}

pub fn hex_bytes(bytes: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// `quick` is this call's own listing (read.quick); `full` asks the driver
/// when the profile is only a quick one.
pub fn current(
    file: Option<&Path>,
    quick: Machine,
    bin: &Binary,
    now: &str,
    asked: bool,
    full: bool,
) -> Current {
    let old = file.and_then(profile::load);
    let ask = full && bin.driver.is_some() && quick.os != Os::Macos;
    let why = match rescan_reason(old.as_ref(), &quick, bin.version, asked, ask) {
        None => {
            let doc = old.expect("a current profile exists");
            let support = super::support::derive(&doc.machine, &bin.offer);
            return Current {
                doc,
                support,
                scanned: None,
                saved: false,
            };
        }
        Some(why) => why,
    };
    let mut m = quick.clone();
    // a Mac's sysctl readings are its whole story; elsewhere a scan is full
    // once the driver has listed the GPUs
    let mut kind = if quick.os == Os::Macos {
        Scan::Full
    } else {
        Scan::Quick
    };
    if ask {
        if let Some(ref driver) = bin.driver {
            if let Some(gpus) = driver() {
                if !gpus.is_empty() {
                    m.gpus = merge(&quick.gpus, &gpus);
                    kind = Scan::Full;
                }
            }
        }
    }
    let s = super::support::derive(&m, &bin.offer);
    let fp = hex_bytes(&machine::fingerprint(&quick));
    let doc = Doc {
        schema: profile::SCHEMA,
        scanned_at: now.to_string(),
        binary_version: bin.version.to_string(),
        fingerprint: fp,
        scan: kind,
        machine: m,
        support: s.clone(),
    };
    let mut saved = false;
    if let Some(f) = file {
        let _ = profile::save(f, &doc);
        saved = profile::load(f).is_some();
    }
    Current {
        doc,
        support: s,
        scanned: Some(why),
        saved,
    }
}

/// The saved profile when it is current for this machine and binary; None
/// otherwise. Never scans or writes.
pub fn fresh(file: Option<&Path>, quick: &Machine, version: &str) -> Option<Doc> {
    let old = profile::load(file?)?;
    if rescan_reason(Some(&old), quick, version, false, false).is_none() {
        Some(old)
    } else {
        None
    }
}

/// The driver's GPUs in its own order (CUDA's ordinals), in place of the OS's
/// listing of that vendor; the rest after.
pub fn merge(listed: &[Gpu], driver: &[Gpu]) -> Vec<Gpu> {
    let mut out = driver.to_vec();
    for g in listed {
        let replaced = driver.iter().any(|d| d.vendor == g.vendor);
        if !replaced {
            out.push(g.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::parse::{self, LinuxTexts, Pci, NvidiaInfo};
    use crate::device::support::{self, Family, Support};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SERIAL: AtomicU64 = AtomicU64::new(0);

    fn tmp_file(tag: &str) -> std::path::PathBuf {
        let n = SERIAL.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!("tf-device-test-{}-{n}-{tag}", std::process::id()))
            .join(".tensorfold")
            .join("device.json")
    }

    fn cleanup(file: &std::path::Path) {
        if let Some(root) = file.parent().and_then(|p| p.parent()) {
            let _ = std::fs::remove_dir_all(root);
        }
    }

    const CUDA_FAMILIES: [Family; 1] = [Family {
        model_type: "nemotron_h",
        formats: &["mlx-q4g64"],
    }];

    fn linux_gb10() -> Machine {
        let mut cpuinfo = String::new();
        for i in 0..20 {
            cpuinfo.push_str(&format!(
                "processor\t: {i}\nCPU part\t: 0x{}\n\n",
                if i < 10 { "d85" } else { "d87" }
            ));
        }
        let cpuinfo: &'static str = Box::leak(cpuinfo.into_boxed_str());
        const INFO: &str = "Model: \t\t Unknown\nBus Type: \t PCIe\n";
        const NVIDIA: &[NvidiaInfo<'static>] =
            &[NvidiaInfo { slot: "000f:01:00.0", text: INFO }];
        const PCI: &[Pci<'static>] = &[Pci {
            slot: "000f:01:00.0",
            class: "0x030000\n",
            vendor: "0x10de\n",
            device: "0x2e12\n",
            vram: "",
        }];
        let t = LinuxTexts {
            meminfo: "MemTotal:       127535340 kB\n",
            cpuinfo,
            os_release: "PRETTY_NAME=\"Ubuntu 24.04.5 LTS\"\n",
            kernel: "6.17.0-1029-nvidia\n",
            pci: PCI,
            nvidia: NVIDIA,
            kfd: &[],
        };
        parse::linux("aarch64", &t)
    }

    fn linux_rtx3090() -> Machine {
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo {
            slot: "0000:0b:00.0",
            text: "Model: \t\t NVIDIA GeForce RTX 3090\nBus Type: \t PCIe\n",
        }];
        const PCI: &[Pci<'static>] = &[Pci {
            slot: "0000:0b:00.0",
            class: "0x030000\n",
            vendor: "0x10de\n",
            device: "0x2204\n",
            vram: "",
        }];
        let t = LinuxTexts {
            meminfo: "MemTotal:       65756196 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: AMD Ryzen 9 5950X 16-Core Processor\n\n",
            os_release: "PRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\n",
            kernel: "6.8.0-45-generic\n",
            pci: PCI,
            nvidia: NVIDIA,
            kfd: &[],
        };
        parse::linux("x86_64", &t)
    }

    const M3_ULTRA: &str = "machdep.cpu.brand_string: Apple M3 Ultra\nkern.osproductversion: 27.2.1\nhw.memsize: 274877906944\nhw.ncpu: 32\nhw.perflevel0.logicalcpu: 24\nhw.perflevel1.logicalcpu: 8\niogpu.wired_limit_mb: 0\n";
    const M1_MAX_WIRED: &str = "machdep.cpu.brand_string: Apple M1 Max\nkern.osproductversion: 15.6\nhw.memsize: 34359738368\nhw.ncpu: 10\nhw.perflevel0.logicalcpu: 8\nhw.perflevel1.logicalcpu: 2\niogpu.wired_limit_mb: 28672\n";

    fn cuda_offer() -> Offer {
        Offer {
            version: "1.2.8",
            backends: &["cuda"],
            families: &CUDA_FAMILIES,
            kernel_sms: Some(&support::RELEASE_SMS),
            cuda_reserve: None,
            metal_share: 70,
            margin: 2 << 30,
        }
    }

    /// Mirrors `device/profile_test.zig:31`.
    #[test]
    fn device_profile_a_scan_saves_reads_back_whole_and_stays_until_the_hardware_or_the_binary_changes() {
        let file = tmp_file("scan");
        let _ = std::fs::remove_dir_all(file.parent().and_then(|p| p.parent()).unwrap());
        let quick = linux_gb10();
        let calls = Cell::new(0usize);
        let driver = Box::new(|| {
            calls.set(calls.get() + 1);
            Some(vec![machine::Gpu {
                vendor: machine::Vendor::Nvidia,
                name: "NVIDIA GB10".into(),
                sm: 121,
                unified: true,
                source: machine::Source::Driver,
                ..machine::Gpu::default()
            }])
        });
        let bin = Binary { version: "1.2.8", offer: cuda_offer(), driver: Some(driver) };
        let first = current(Some(&file), quick.clone(), &bin, "2026-11-13T01:00:00Z", false, false);
        assert_eq!(first.scanned, Some(Due::Missing));
        assert!(first.saved);
        assert_eq!(first.doc.scan, Scan::Quick);
        assert_eq!(calls.get(), 0);
        let back = profile::load(&file).expect("saved profile");
        assert_eq!(back.scanned_at, "2026-11-13T01:00:00Z");
        assert_eq!(back.binary_version, "1.2.8");
        assert_eq!(back.fingerprint, hex_bytes(&machine::fingerprint(&quick)));
        assert_eq!(back.machine.gpus[0].name, "NVIDIA GB10");
        assert_eq!(back.machine.gpus[0].sm, 121);
        assert_eq!(back.machine.gpus[0].source, machine::Source::Table);
        assert_eq!(back.support.backend, Some("cuda"));
        assert_eq!(back.machine.ram, quick.ram);

        let again = current(Some(&file), quick.clone(), &bin, "2026-11-13T02:00:00Z", false, false);
        assert_eq!(again.scanned, None);
        assert_eq!(again.doc.scanned_at, "2026-11-13T01:00:00Z");
        assert!(fresh(Some(&file), &quick, "1.2.8").is_some());

        // `tensorfold device` upgrades a quick profile by asking the driver, once
        let device = current(Some(&file), quick.clone(), &bin, "2026-11-13T03:00:00Z", false, true);
        assert_eq!(device.scanned, Some(Due::Quick));
        assert_eq!(device.doc.scan, Scan::Full);
        assert_eq!(device.doc.machine.gpus[0].source, machine::Source::Driver);
        assert_eq!(calls.get(), 1);
        let settled = current(Some(&file), quick.clone(), &bin, "2026-11-13T04:00:00Z", false, true);
        assert_eq!(settled.scanned, None);
        assert_eq!(calls.get(), 1);
        assert!(fresh(Some(&file), &quick, "1.2.8").is_some());

        assert_eq!(
            current(Some(&file), quick.clone(), &bin, "x", true, true).scanned,
            Some(Due::Asked)
        );
        let newer = Binary { version: "1.2.9", offer: cuda_offer(), driver: None };
        assert!(fresh(Some(&file), &quick, "1.2.9").is_none());
        assert_eq!(
            current(Some(&file), quick.clone(), &newer, "x", false, false).scanned,
            Some(Due::Binary)
        );
        let mut more = quick.clone();
        more.ram *= 2;
        assert!(fresh(Some(&file), &more, "1.2.9").is_none());
        assert_eq!(
            current(Some(&file), more, &newer, "x", false, false).scanned,
            Some(Due::Hardware)
        );
        cleanup(&file);
    }

    /// Mirrors `device/profile_test.zig:78`.
    #[test]
    fn device_profile_a_changed_mac_wired_limit_refreshes_the_saved_budget() {
        let file = tmp_file("wired");
        let _ = std::fs::remove_dir_all(file.parent().and_then(|p| p.parent()).unwrap());
        let mac = parse::macos("aarch64", M1_MAX_WIRED);
        let offer = Offer {
            version: "test",
            backends: &["metal"],
            families: &[],
            ..Offer::default()
        };
        let bin = Binary { version: "test", offer, driver: None };
        let original = current(Some(&file), mac.clone(), &bin, "2026-11-13T01:00:00Z", false, true);
        assert!(original.saved && original.support.budget > 0);
        let unchanged = current(Some(&file), mac.clone(), &bin, "2026-11-13T02:00:00Z", false, true);
        assert_eq!(unchanged.scanned, None);
        assert!(fresh(Some(&file), &mac, bin.version).is_some());

        let mut limited = mac.clone();
        limited.gpu_wired_limit = bin.offer.margin;
        let stale = fresh(Some(&file), &limited, bin.version);
        let lower = current(Some(&file), limited.clone(), &bin, "2026-11-13T03:00:00Z", false, true);
        assert_eq!(lower.scanned, Some(Due::Hardware));
        assert!(stale.is_none());
        assert!(lower.saved);
        assert_eq!(lower.doc.machine.gpu_wired_limit, limited.gpu_wired_limit);
        assert_eq!(lower.support.budget, 0);
        assert!(fresh(Some(&file), &limited, bin.version).is_some());

        let restored = current(Some(&file), mac.clone(), &bin, "2026-11-13T04:00:00Z", false, true);
        assert_eq!(restored.scanned, Some(Due::Hardware));
        assert_eq!(original.support.budget, restored.support.budget);
        cleanup(&file);
    }

    /// Mirrors `device/profile_test.zig:105`.
    #[test]
    fn device_profile_a_driver_that_does_not_answer_keeps_the_oss_listing_and_a_quick_scan() {
        let quick = linux_rtx3090();
        let silent = Binary {
            version: "1.2.8",
            offer: cuda_offer(),
            driver: Some(Box::new(|| None)),
        };
        let got = current(None, quick, &silent, "x", false, true);
        assert_eq!(got.doc.scan, Scan::Quick);
        assert!(!got.saved);
        assert_eq!(got.doc.machine.gpus[0].name, "NVIDIA GeForce RTX 3090");
        let mac = Binary { version: "1.2.8", offer: cuda_offer(), driver: None };
        let mac_scan = current(
            None,
            parse::macos("aarch64", M3_ULTRA),
            &mac,
            "x",
            false,
            true,
        );
        assert_eq!(mac_scan.doc.scan, Scan::Full);
    }

    /// Mirrors `device/profile_test.zig:127`.
    #[test]
    fn device_profile_the_drivers_gpus_replace_the_os_nvidia_entries_in_ordinal_order_and_keep_the_rest() {
        let listed = [
            machine::Gpu { vendor: machine::Vendor::Intel, name: "Intel GPU (8086:a780)".into(), ..machine::Gpu::default() },
            machine::Gpu { vendor: machine::Vendor::Nvidia, name: "NVIDIA GeForce RTX 3090".into(), sm: 86, source: machine::Source::Table, ..machine::Gpu::default() },
        ];
        let driver = [
            machine::Gpu { vendor: machine::Vendor::Nvidia, name: "NVIDIA GeForce RTX 5090".into(), sm: 120, source: machine::Source::Driver, ..machine::Gpu::default() },
            machine::Gpu { vendor: machine::Vendor::Nvidia, name: "NVIDIA GeForce RTX 3090".into(), sm: 86, source: machine::Source::Driver, ..machine::Gpu::default() },
        ];
        let merged = merge(&listed, &driver);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].name, "NVIDIA GeForce RTX 5090");
        assert_eq!(merged[2].vendor, machine::Vendor::Intel);
    }

    const _: fn(&Support) = |_| {};
}
