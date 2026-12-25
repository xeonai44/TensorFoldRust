//! The words: a two-line summary for bare `tensorfold` and `--help`, and
//! `tensorfold device`'s short report.
//!
//! Port of `zig/src/server/device/report.zig` (172 lines).

use super::machine::{self, Machine};
use super::profile::Doc;
use super::support::{Support, Verdict};
use std::fmt::Write as _;

const GIB: f64 = (1u64 << 30) as f64;

fn gibs(bytes: u64) -> f64 {
    bytes as f64 / GIB
}

/// "This machine: ...", then what runs on it or why nothing does.
pub fn summary(m: &Machine, s: &Support) -> String {
    let mut out = String::new();
    out.push_str("This machine: ");
    describe(&mut out, m, s);
    out.push_str(".\n");
    if let Some(b) = s.backend {
        let _ = writeln!(
            out,
            "Supported: {}{}. Formats: {}. Details: tensorfold device",
            backend_name(b),
            if s.certain { "" } else { " (likely)" },
            format_names_refs(&s.formats)
        );
    } else {
        let _ = writeln!(
            out,
            "Not supported: {}. Details: tensorfold device",
            s.reason
        );
    }
    out
}

/// The GPU a person names the machine by, its memory and the OS.
pub fn describe(out: &mut String, m: &Machine, s: &Support) {
    let os = machine::os_name(m);
    if machine::apple_chip(&m.cpu).is_some() {
        let _ = write!(
            out,
            "{}, {:.0} GiB unified memory, {os}",
            m.cpu,
            gibs(m.ram)
        );
        return;
    }
    let at = s.gpu.or_else(|| {
        m.gpus
            .iter()
            .position(|g| g.vendor != machine::Vendor::Other)
    });
    let Some(at) = at else {
        let cpu = if !m.cpu.is_empty() {
            m.cpu.as_str()
        } else {
            "unknown CPU"
        };
        let _ = write!(
            out,
            "{cpu}, {:.0} GiB RAM, no GPU listed, {os}",
            gibs(m.ram)
        );
        return;
    };
    let g = &m.gpus[at];
    let name = machine::platform(m).unwrap_or_else(|| machine::short_name(&g.name));
    let _ = write!(out, "{name}");
    if g.unified {
        if g.sm > 0 {
            let _ = write!(out, ", sm_{}", g.sm);
        }
        let _ = write!(
            out,
            ", {:.0} GiB unified memory, {os}",
            gibs(m.ram)
        );
        return;
    }
    if g.memory > 0 {
        let _ = write!(out, " {:.0} GiB", gibs(g.memory));
    }
    if g.sm > 0 {
        let _ = write!(out, " (sm_{})", g.sm);
    }
    if !g.gfx.is_empty() {
        let _ = write!(out, " ({})", g.gfx);
    }
    let _ = write!(out, ", {os}");
}

/// One checkpoint on disk, the bytes its engine holds in GPU memory when
/// fewer, and whether it serves here.
pub struct Fit<'a> {
    pub repo: &'a str,
    pub title: &'a str,
    pub model_type: &'a str,
    pub bytes: u64,
    pub resident: Option<u64>,
    pub verdict: Verdict,
}

/// `tensorfold device`'s report: the machine, what runs here, the memory for
/// weights and the profile it came from.
pub fn full(doc: &Doc, s: &Support, version: &str, fits: &[Fit<'_>]) -> String {
    let m = &doc.machine;
    let mut out = String::new();
    out.push_str("This machine: ");
    describe(&mut out, m, s);
    out.push('\n');
    let _ = write!(out, "  CPU: {}", if !m.cpu.is_empty() { m.cpu.as_str() } else { "unknown" });
    if m.cores > 0 {
        let _ = write!(out, ", {} cores", m.cores);
    }
    if m.performance_cores > 0 {
        let _ = write!(
            out,
            " ({} performance, {} efficiency)",
            m.performance_cores, m.efficiency_cores
        );
    }
    let _ = writeln!(out, "\n  RAM: {:.0} GiB", gibs(m.ram));
    for (i, g) in m.gpus.iter().enumerate() {
        let _ = write!(out, "  GPU {i}: {}", g.name);
        if g.unified {
            out.push_str(", unified memory");
        } else if g.memory > 0 {
            let _ = write!(out, ", {:.1} GiB", gibs(g.memory));
        }
        if g.sm > 0 {
            let _ = write!(out, ", sm_{}", g.sm);
        }
        if !g.gfx.is_empty() {
            let _ = write!(out, ", {}", g.gfx);
        }
        let _ = writeln!(
            out,
            " (from {})",
            match g.source {
                machine::Source::Os => "the OS",
                machine::Source::Table => "its name",
                machine::Source::Driver => "the driver",
            }
        );
    }
    if m.gpus.is_empty() {
        out.push_str("  GPU: none listed\n");
    }
    if let Some(b) = s.backend {
        let _ = writeln!(
            out,
            "Supported: {}{}, tensorfold-native {version}\n  Formats: {}",
            backend_name(b),
            if s.certain { "" } else { " (likely)" },
            format_names_refs(&s.formats)
        );
        out.push_str("  Format names: ");
        for (i, f) in s.formats.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(f);
        }
        out.push('\n');
        for u in &s.unavailable {
            let _ = writeln!(out, "  Not here: {}: {}", u.family, u.reason);
        }
        for n in &s.notes {
            let _ = writeln!(out, "  Note: {n}");
        }
        if s.budget_known {
            let _ = writeln!(
                out,
                "  Memory for model weights: {:.1} GiB ({})",
                gibs(s.budget),
                s.budget_rule
            );
        } else {
            let _ = writeln!(out, "  Memory for model weights: {}", s.budget_rule);
        }
    } else {
        let _ = writeln!(
            out,
            "Not supported by tensorfold-native {version}: {}",
            s.reason
        );
    }
    out.push_str(if !fits.is_empty() {
        "Models on disk:\n"
    } else {
        "Models on disk: none in the Hugging Face cache that this build serves\n"
    });
    for f in fits {
        let _ = write!(
            out,
            "  {}: {} ({}), {:.1} GiB",
            f.repo,
            f.title,
            f.model_type,
            gibs(f.bytes)
        );
        if let Some(held) = f.resident {
            if held < f.bytes {
                let _ = write!(
                    out,
                    " ({:.1} GiB in GPU memory; its lookup tables stay on disk)",
                    gibs(held)
                );
            }
        }
        out.push_str(": ");
        out.push_str(match f.verdict {
            Verdict::Fits => "fits\n",
            Verdict::TooLarge => "larger than the memory for weights\n",
            Verdict::NotHere => "its family does not run on this machine\n",
            Verdict::NotServed => "this build does not serve its family\n",
        });
    }
    let _ = writeln!(
        out,
        "Profile: ~/.tensorfold/device.json, {} scan at {}; rescanned when the hardware or this binary changes, or with --rescan",
        doc.scan.tag(),
        doc.scanned_at
    );
    out
}

pub fn backend_name(b: &str) -> &str {
    match b {
        "metal" => "Metal",
        "cuda" => "CUDA",
        "hip" => "HIP",
        "xpu" => "XPU",
        "vulkan" => "Vulkan",
        other => other,
    }
}

/// The formats as people name them: "MLX 2/3/4/5/6/8-bit, NVFP4, FP8, EXL3,
/// BF16"; names it does not know as given.
pub fn format_names(formats: &[&str]) -> String {
    let refs: Vec<&str> = formats.to_vec();
    format_names_refs(&refs)
}

fn format_names_refs(formats: &[&str]) -> String {
    let mut bits: u16 = 0;
    let mut mlx = false;
    for &f in formats {
        if f == "mlx" {
            mlx = true;
        }
        if !f.starts_with("mlx-q") {
            continue;
        }
        let Some(end_rel) = f.get(5..).and_then(|r| r.find('g')) else {
            continue;
        };
        let end = 5 + end_rel;
        let Ok(b) = f[5..end].parse::<u8>() else {
            continue;
        };
        if b < 16 {
            bits |= 1u16 << b;
        }
    }
    let mut out = String::new();
    let mut first = true;
    if bits != 0 {
        out.push_str("MLX ");
        let mut sep = false;
        for b in 1..16u8 {
            if bits & (1u16 << b) != 0 {
                if sep {
                    out.push('/');
                }
                let _ = write!(out, "{b}");
                sep = true;
            }
        }
        out.push_str("-bit");
        first = false;
    } else if mlx {
        out.push_str("MLX");
        first = false;
    }
    for g in GROUPS {
        let any = formats.iter().any(|f| g.matches(f));
        if !any {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        out.push_str(g.name);
        first = false;
    }
    for &f in formats {
        if f.starts_with("mlx") {
            continue;
        }
        let known = GROUPS.iter().any(|g| g.matches(f));
        if known {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        out.push_str(f);
        first = false;
    }
    if first {
        out.push_str("none");
    }
    out
}

struct Group {
    name: &'static str,
    members: &'static [&'static str],
}

impl Group {
    fn matches(&self, f: &str) -> bool {
        self.members.contains(&f)
    }
}

const GROUPS: [Group; 10] = [
    Group { name: "NVFP4", members: &["nvfp4", "modelopt-nvfp4", "modelopt-mixed"] },
    Group { name: "MXFP4", members: &["mxfp4"] },
    Group { name: "FP8", members: &["fp8", "fp8-block", "fp8-block128", "modelopt-fp8", "modelopt-mixed"] },
    Group { name: "EXL3", members: &["exl3"] },
    Group { name: "EXLR8", members: &["exlr8"] },
    Group { name: "GPTQ int4", members: &["gptq-int4-g128"] },
    Group { name: "int4 (compressed-tensors)", members: &["compressed-tensors-int4-g32"] },
    Group { name: "GGML (ModelOpt)", members: &["modelopt-ggml"] },
    Group { name: "BF16", members: &["bf16"] },
    Group { name: "FP32", members: &["fp32"] },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::machine::{Gpu, Machine, Os, Source};
    use crate::device::parse;
    use crate::device::profile::Doc;
    use crate::device::scan::{self, Binary};
    use crate::device::support::{self, Family, Offer, Support};

    const METAL_FAMILIES: [Family; 4] = [
        Family { model_type: "nemotron_h", formats: &["mlx-q4g64", "mlx-q6g64", "mlx-q8g64"] },
        Family { model_type: "fish_omni", formats: &["fp8-block128", "nvfp4"] },
        Family { model_type: "kimi_k3", formats: &["mxfp4"] },
        Family { model_type: "llama", formats: &["bf16", "compressed-tensors-int4-g32"] },
    ];
    const CUDA_FAMILIES: [Family; 3] = [
        Family { model_type: "nemotron_h", formats: &["mlx-q4g64", "modelopt-nvfp4", "modelopt-fp8"] },
        Family { model_type: "glm5_next", formats: &["exl3", "modelopt-mixed"] },
        Family { model_type: "minimax_m3_vl", formats: &["mlx-q3g64"] },
    ];
    fn metal_offer() -> Offer {
        Offer { version: "test", backends: &["metal"], families: &METAL_FAMILIES, ..Offer::default() }
    }
    fn cuda_offer() -> Offer {
        Offer { version: "test", backends: &["cuda"], families: &CUDA_FAMILIES, kernel_sms: Some(&support::RELEASE_SMS), ..Offer::default() }
    }

    const M3_ULTRA: &str = "machdep.cpu.brand_string: Apple M3 Ultra\nkern.osproductversion: 27.2.1\nhw.memsize: 274877906944\nhw.ncpu: 32\nhw.perflevel0.logicalcpu: 24\nhw.perflevel1.logicalcpu: 8\niogpu.wired_limit_mb: 0\n";
    const M5_ULTRA: &str = "machdep.cpu.brand_string: Apple M5 Ultra\nkern.osproductversion: 27.0.1\nhw.memsize: 274877906944\nhw.ncpu: 36\nhw.perflevel0.logicalcpu: 12\nhw.perflevel1.logicalcpu: 24\niogpu.wired_limit_mb: 0\n";
    const M5_PRO_64: &str = "machdep.cpu.brand_string: Apple M5 Pro\nkern.osproductversion: 27.0.1\nhw.memsize: 68719476736\nhw.ncpu: 15\niogpu.wired_limit_mb: 0\n";
    const INTEL_MAC: &str = "machdep.cpu.brand_string: Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz\nkern.osproductversion: 15.6\nhw.memsize: 34359738368\nhw.ncpu: 16\n";

    fn scan_quick(m: Machine, offer: Offer) -> (Doc, Support) {
        let bin = Binary { version: "test", offer, driver: None };
        let got = scan::current(None, m, &bin, "2026-11-13T01:22:01Z", false, true);
        (got.doc, got.support)
    }

    fn windows_rtx5090() -> Machine {
        let adapters = [parse::Adapter { name: "NVIDIA GeForce RTX 5090", vendor: 0x10de, device: 0x2b85, memory: 34_190_917_632, software: false }];
        parse::windows("x86_64", &parse::WindowsReadings { cpu: "AMD Ryzen 9 9950X3D 16-Core Processor", build: "26100", cores: 32, ram: 68_451_041_280, adapters: &adapters })
    }

    fn linux_rtx3090() -> Machine {
        const NVIDIA: &[parse::NvidiaInfo<'static>] = &[parse::NvidiaInfo { slot: "0000:0b:00.0", text: "Model: \t\t NVIDIA GeForce RTX 3090\n" }];
        const PCI: &[parse::Pci<'static>] = &[parse::Pci { slot: "0000:0b:00.0", class: "0x030000\n", vendor: "0x10de\n", device: "0x2204\n", vram: "" }];
        let t = parse::LinuxTexts { meminfo: "MemTotal:       65756196 kB\n", cpuinfo: "processor\t: 0\nmodel name\t: AMD Ryzen 9 5950X 16-Core Processor\n", os_release: "PRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\n", kernel: "6.8.0-45-generic\n", pci: PCI, nvidia: NVIDIA, kfd: &[] };
        parse::linux("x86_64", &t)
    }

    fn linux_gb10() -> Machine {
        let mut cpuinfo = String::new();
        for i in 0..20 {
            cpuinfo.push_str(&format!("processor\t: {i}\nCPU part\t: 0x{}\n\n", if i < 10 { "d85" } else { "d87" }));
        }
        let cpuinfo: &'static str = Box::leak(cpuinfo.into_boxed_str());
        const INFO: &str = "Model: \t\t Unknown\n";
        const NVIDIA: &[parse::NvidiaInfo<'static>] = &[parse::NvidiaInfo { slot: "000f:01:00.0", text: INFO }];
        const PCI: &[parse::Pci<'static>] = &[parse::Pci { slot: "000f:01:00.0", class: "0x030000\n", vendor: "0x10de\n", device: "0x2e12\n", vram: "" }];
        let t = parse::LinuxTexts { meminfo: "MemTotal:       127535340 kB\n", cpuinfo, os_release: "PRETTY_NAME=\"Ubuntu 24.04.5 LTS\"\n", kernel: "6.17.0-1029-nvidia\n", pci: PCI, nvidia: NVIDIA, kfd: &[] };
        parse::linux("aarch64", &t)
    }

    fn linux_h100() -> Machine {
        const NVIDIA: &[parse::NvidiaInfo<'static>] = &[parse::NvidiaInfo { slot: "0000:18:00.0", text: "Model: \t\t NVIDIA H100 80GB HBM3\n" }];
        const PCI: &[parse::Pci<'static>] = &[parse::Pci { slot: "0000:18:00.0", class: "0x030200\n", vendor: "0x10de\n", device: "0x2330\n", vram: "" }];
        let t = parse::LinuxTexts { meminfo: "MemTotal:       2113529856 kB\n", cpuinfo: "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Platinum 8480+\n", os_release: "PRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\n", kernel: "", pci: PCI, nvidia: NVIDIA, kfd: &[] };
        parse::linux("x86_64", &t)
    }

    fn driver(mut m: Machine, g: Gpu) -> Machine {
        let mut d = g;
        d.source = Source::Driver;
        m.gpus = vec![d];
        m
    }

    /// Mirrors `device/report_test.zig:24`.
    #[test]
    fn device_report_a_checkpoint_whose_lookup_tables_stay_on_disk_shows_the_bytes_held_in_gpu_memory() {
        let (doc, support) = scan_quick(parse::macos("aarch64", M5_PRO_64), metal_offer());
        let fits = [
            Fit { repo: "Org/Pack", title: "Qwen4", model_type: "qwen4", bytes: 6081 * ((1u64 << 30) / 100), resident: Some(2505 * ((1u64 << 30) / 100)), verdict: Verdict::Fits },
            Fit { repo: "Org/Same", title: "Nemotron 3.5 Lightning", model_type: "nemotron_h", bytes: 17 << 30, resident: Some(17 << 30), verdict: Verdict::Fits },
        ];
        let text = full(&doc, &support, "test", &fits);
        assert!(text.contains("  Org/Pack: Qwen4 (qwen4), 60.8 GiB (25.0 GiB in GPU memory; its lookup tables stay on disk): fits\n"), "{text}");
        assert!(text.contains("  Org/Same: Nemotron 3.5 Lightning (nemotron_h), 17.0 GiB: fits\n"));
        assert!(text.contains("  Memory for model weights: 42.8 GiB"));
    }

    /// Mirrors `device/report_test.zig:48`.
    #[test]
    fn device_report_a_known_zero_weight_budget_is_printed_as_a_size() {
        let mut m = parse::macos("aarch64", M5_ULTRA);
        m.gpu_wired_limit = metal_offer().margin;
        let (doc, support) = scan_quick(m, metal_offer());
        let text = full(&doc, &support, "test", &[]);
        assert!(text.contains("Memory for model weights: 0.0 GiB ("), "{text}");
    }

    /// Mirrors `device/report_test.zig:70`.
    #[test]
    fn device_summary_macs_m3_ultra_and_m5_ultra() {
        let metal = metal_offer();
        let m3 = parse::macos("aarch64", M3_ULTRA);
        assert_eq!(
            summary(&m3, &support::derive(&m3, &metal)),
            "This machine: Apple M3 Ultra, 256 GiB unified memory, macOS 27.2.1.\nSupported: Metal. Formats: MLX 4/6/8-bit, NVFP4, MXFP4, FP8. Details: tensorfold device\n"
        );
        let m5 = parse::macos("aarch64", M5_ULTRA);
        assert_eq!(
            summary(&m5, &support::derive(&m5, &metal)),
            "This machine: Apple M5 Ultra, 256 GiB unified memory, macOS 27.0.1.\nSupported: Metal. Formats: MLX 4/6/8-bit, NVFP4, MXFP4, FP8, int4 (compressed-tensors), BF16. Details: tensorfold device\n"
        );
        let intel = parse::macos("x86_64", INTEL_MAC);
        assert_eq!(
            summary(&intel, &support::derive(&intel, &metal)),
            "This machine: Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz, 32 GiB RAM, no GPU listed, macOS 15.6.\nNot supported: this Mac's CPU is Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz: the Metal engines need Apple silicon (M1 or later). Details: tensorfold device\n"
        );
    }

    /// Mirrors `device/report_test.zig:96`.
    #[test]
    fn device_summary_rtx_5090_rtx_3090_gb10_and_a_refused_hopper_card() {
        let cuda = cuda_offer();
        let win = windows_rtx5090();
        assert_eq!(
            summary(&win, &support::derive(&win, &cuda)),
            "This machine: RTX 5090 32 GiB (sm_120), Windows 11 (build 26100).\nSupported: CUDA (likely). Formats: MLX 4-bit, NVFP4, FP8, EXL3. Details: tensorfold device\n"
        );
        let win_driver = driver(win.clone(), win.gpus[0].clone());
        assert_eq!(
            summary(&win_driver, &support::derive(&win_driver, &cuda)),
            "This machine: RTX 5090 32 GiB (sm_120), Windows 11 (build 26100).\nSupported: CUDA. Formats: MLX 4-bit, NVFP4, FP8, EXL3. Details: tensorfold device\n"
        );
        let desk = linux_rtx3090();
        let desk_driver = driver(desk.clone(), desk.gpus[0].clone());
        assert_eq!(
            summary(&desk_driver, &support::derive(&desk_driver, &cuda)),
            "This machine: RTX 3090 24 GiB (sm_86), Ubuntu 22.04.4 LTS.\nSupported: CUDA. Formats: MLX 4-bit, NVFP4, FP8, EXL3. Details: tensorfold device\n"
        );
        let spark = linux_gb10();
        let spark_driver = driver(spark.clone(), spark.gpus[0].clone());
        assert_eq!(
            summary(&spark_driver, &support::derive(&spark_driver, &cuda)),
            "This machine: NVIDIA GB10 (DGX Spark class), sm_121, 122 GiB unified memory, Ubuntu 24.04.5 LTS.\nSupported: CUDA. Formats: MLX 3/4-bit, NVFP4, FP8, EXL3. Details: tensorfold device\n"
        );
        let hopper = linux_h100();
        let mut h = hopper.gpus[0].clone();
        h.memory = 80 << 30;
        let h_driver = driver(hopper, h);
        assert_eq!(
            summary(&h_driver, &support::derive(&h_driver, &cuda)),
            "This machine: H100 80GB HBM3 80 GiB (sm_90), Ubuntu 22.04.4 LTS.\nNot supported: H100 80GB HBM3 is a Hopper GPU (sm_90): TensorFold has no Hopper kernels now. Details: tensorfold device\n"
        );
    }

    /// Mirrors `device/report_test.zig:140`.
    #[test]
    fn device_summary_a_machine_with_no_gpu_says_so() {
        let bare = Machine {
            os: Os::Linux,
            arch: "x86_64".into(),
            cpu: "Intel(R) Xeon(R) Platinum 8480+".into(),
            ram: 64 << 30,
            ..Machine::default()
        };
        let s = support::derive(&bare, &cuda_offer());
        assert_eq!(
            summary(&bare, &s),
            "This machine: Intel(R) Xeon(R) Platinum 8480+, 64 GiB RAM, no GPU listed, Linux.\nNot supported: this build's engines are CUDA's and no NVIDIA GPU is listed; this machine lists no GPU TensorFold runs on. Details: tensorfold device\n"
        );
    }

    /// Mirrors `device/report_test.zig:154`.
    #[test]
    fn device_summary_format_names_collapse_mlx_widths_and_name_the_rest() {
        assert_eq!(
            format_names(&["bf16", "exlr8", "gptq-int4-g128", "mlx-q2g128", "mlx-q4g32", "mlx-q4g64", "mlx-q8g64", "modelopt-ggml", "fp32", "something-new"]),
            "MLX 2/4/8-bit, EXLR8, GPTQ int4, GGML (ModelOpt), BF16, FP32, something-new"
        );
        assert_eq!(format_names(&[]), "none");
    }

    /// Mirrors `device/report_test.zig:167`.
    #[test]
    fn device_report_the_machine_what_runs_the_memory_for_weights_models_on_disk_and_the_profile() {
        let (doc, support) = scan_quick(parse::macos("aarch64", M3_ULTRA), metal_offer());
        let fits = [
            Fit { repo: "Org/Small", title: "Nemotron 3.5 Lightning", model_type: "nemotron_h", bytes: 17 << 30, resident: None, verdict: Verdict::Fits },
            Fit { repo: "Org/Llama", title: "Llama architecture", model_type: "llama", bytes: 60 << 30, resident: None, verdict: Verdict::NotHere },
        ];
        let got = full(&doc, &support, "1.2.8", &fits);
        let want = "This machine: Apple M3 Ultra, 256 GiB unified memory, macOS 27.2.1\n  CPU: Apple M3 Ultra, 32 cores (24 performance, 8 efficiency)\n  RAM: 256 GiB\n  GPU 0: Apple M3 Ultra, unified memory (from the OS)\nSupported: Metal, tensorfold-native 1.2.8\n  Formats: MLX 4/6/8-bit, NVFP4, MXFP4, FP8\n  Format names: fp8-block128, mlx-q4g64, mlx-q6g64, mlx-q8g64, mxfp4, nvfp4\n  Not here: llama: the native Llama engine needs Metal 4 tensor units (an M5 or later)\n  Memory for model weights: 177.2 GiB (the Metal load limit (70% of RAM, at most the GPU working set) less a 2 GiB reserve)\nModels on disk:\n  Org/Small: Nemotron 3.5 Lightning (nemotron_h), 17.0 GiB: fits\n  Org/Llama: Llama architecture (llama), 60.0 GiB: its family does not run on this machine\nProfile: ~/.tensorfold/device.json, full scan at 2026-11-13T01:22:01Z; rescanned when the hardware or this binary changes, or with --rescan\n";
        assert_eq!(got, want);
    }
}
