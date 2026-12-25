//! What runs here: this binary's backends and families joined with the
//! machine, and in words why not when nothing does.
//!
//! Port of `zig/src/server/device/support.zig` (256 lines). Offer's callbacks
//! and families are static descriptions; Support owns its derived text.

use super::machine::{self, Machine, Vendor};

/// A family this binary serves and the checkpoint formats it reads, as
/// `capabilities --json` lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub model_type: &'static str,
    pub formats: &'static [&'static str],
}

/// This binary's side of the join: what `capabilities --json` reports, and
/// the backend's own memory rules.
///
/// Upstream: `support.zig:10  pub const Offer`.
#[derive(Clone, Copy)]
pub struct Offer {
    pub version: &'static str,
    pub backends: &'static [&'static str],
    pub families: &'static [Family],
    /// The SMs this build's CUDA kernels are for (none for a build without
    /// kernels); None when the build does not say.
    pub kernel_sms: Option<&'static [u32]>,
    /// CUDA's default reserve for a device of `total` bytes, in a CUDA build.
    pub cuda_reserve: Option<fn(u64, bool) -> u64>,
    /// The Metal load limit's share of RAM in percent.
    pub metal_share: u64,
    /// The reserve kept inside a Metal load limit.
    pub margin: u64,
}

impl Default for Offer {
    fn default() -> Offer {
        Offer {
            version: "",
            backends: &[],
            families: &[],
            kernel_sms: None,
            cuda_reserve: None,
            metal_share: 70,
            margin: 2 << 30,
        }
    }
}

/// Upstream: `support.zig:24  pub const Unavailable`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unavailable {
    pub family: &'static str,
    pub reason: String,
}

/// Upstream: `support.zig:26  pub const Support`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Support {
    /// The backend that runs here ("metal", "cuda", "hip", "xpu"); None when
    /// none does.
    pub backend: Option<&'static str>,
    /// The GPU it runs on, an index into the machine's GPUs.
    pub gpu: Option<usize>,
    /// Why nothing runs here, when nothing does.
    pub reason: String,
    /// The verdict rests on the OS's or the driver's own facts and a known
    /// kernel list; serve refuses only on these.
    pub certain: bool,
    pub formats: Vec<&'static str>,
    pub unavailable: Vec<Unavailable>,
    pub notes: Vec<String>,
    /// Bytes for model weights under the backend's admission rule.
    pub budget: u64,
    /// Whether the memory inputs needed for the budget were available.
    pub budget_known: bool,
    pub budget_rule: String,
}

impl Default for Support {
    fn default() -> Support {
        Support {
            backend: None,
            gpu: None,
            reason: String::new(),
            certain: true,
            formats: Vec::new(),
            unavailable: Vec::new(),
            notes: Vec::new(),
            budget: 0,
            budget_known: false,
            budget_rule: String::new(),
        }
    }
}

/// The release fatbins' SMs, assumed for a build that does not record its own.
///
/// Upstream: `support.zig:49  pub const release_sms`.
pub const RELEASE_SMS: [u32; 5] = [80, 86, 110, 120, 121];

/// Whether SASS for one of `sms` runs on an `sm` GPU: the same SM, or below
/// sm_90 a lower minor of the same major.
///
/// Upstream: `support.zig:52  pub fn covers`.
pub fn covers(sms: &[u32], sm: u32) -> bool {
    sms.iter().any(|&k| {
        k == sm || (k < 90 && k / 10 == sm / 10 && k % 10 <= sm % 10)
    })
}

/// Upstream: `support.zig:62  pub fn derive`.
pub fn derive(m: &Machine, o: &Offer) -> Support {
    // a build fact, not the machine's: serve keeps its own refusal for it
    if o.backends.is_empty() {
        return Support {
            certain: false,
            reason: "this build has no engines (an engine-less CLI build): use a release build".into(),
            ..Support::default()
        };
    }
    let mut first: Option<Support> = None;
    for &b in o.backends {
        let s = backend(m, o, b);
        if s.backend.is_some() {
            return s;
        }
        if first.is_none() {
            first = Some(s);
        }
    }
    first.unwrap_or_default()
}

fn backend(m: &Machine, o: &Offer, name: &str) -> Support {
    if name.eq_ignore_ascii_case("metal") {
        return metal(m, o);
    }
    if name.eq_ignore_ascii_case("cuda") {
        return cuda(m, o);
    }
    if name.eq_ignore_ascii_case("hip") {
        return vendor(m, o, Vendor::Amd, "hip", "an AMD GPU");
    }
    if name.eq_ignore_ascii_case("xpu") {
        return vendor(m, o, Vendor::Intel, "xpu", "an Intel GPU");
    }
    Support {
        certain: false,
        reason: format!(
            "this build's {name} backend is one `tensorfold device` does not judge yet"
        ),
        ..Support::default()
    }
}

fn metal(m: &Machine, o: &Offer) -> Support {
    if m.os != machine::Os::Macos {
        return Support {
            reason: "this build's engines are Metal's, which run on macOS only".into(),
            ..Support::default()
        };
    }
    let Some(chip) = machine::apple_chip(&m.cpu) else {
        let cpu = if m.cpu.is_empty() {
            "not Apple silicon"
        } else {
            m.cpu.as_str()
        };
        return Support {
            reason: format!(
                "this Mac's CPU is {cpu}: the Metal engines need Apple silicon (M1 or later)"
            ),
            ..Support::default()
        };
    };
    let mut out: Vec<Unavailable> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    if chip.generation < 5 {
        if has(o.families, "llama") {
            out.push(Unavailable {
                family: "llama",
                reason:
                    "the native Llama engine needs Metal 4 tensor units (an M5 or later)".into(),
            });
        }
        if has(o.families, "gemma4") {
            notes.push(
                "Gemma 4 runs on the row path before the M5; its assistant and DFlash drafters need M5 tensor units".into(),
            );
        }
    }
    let working = if m.gpu_wired_limit > 0 {
        m.gpu_wired_limit
    } else {
        default_working_set(m.ram)
    };
    let limit = m
        .ram
        .min(working.min(m.ram / 100 * o.metal_share));
    Support {
        backend: Some("metal"),
        gpu: Some(0),
        formats: formats(o.families, &out),
        unavailable: out,
        notes,
        budget: limit.saturating_sub(o.margin),
        budget_known: m.ram > 0,
        budget_rule: format!(
            "the Metal load limit ({}% of RAM, at most the GPU working set) less a {} GiB reserve",
            o.metal_share,
            o.margin >> 30
        ),
        ..Support::default()
    }
}

/// macOS's default GPU working set without an iogpu.wired_limit_mb setting.
fn default_working_set(ram: u64) -> u64 {
    (ram / 3 * 2).max((ram / 10 * 9).saturating_sub(768 * (1 << 30) / 100))
}

fn cuda(m: &Machine, o: &Offer) -> Support {
    let sms: &[u32] = o.kernel_sms.unwrap_or(&RELEASE_SMS);
    if let Some(k) = o.kernel_sms {
        if k.is_empty() {
            return Support {
                certain: false,
                reason: "this build has no CUDA kernels (built without nvcc or prebuilt fatbins)"
                    .into(),
                ..Support::default()
            };
        }
    }
    let mut nvidia = 0usize;
    let mut unknown = false;
    let mut from_driver = true;
    let mut pick: Option<usize> = None;
    let mut refused: Option<usize> = None;
    for (i, g) in m.gpus.iter().enumerate() {
        if g.vendor != Vendor::Nvidia {
            continue;
        }
        nvidia += 1;
        from_driver = from_driver && g.source == machine::Source::Driver;
        if g.sm == 0 {
            unknown = true;
        } else if covers(sms, g.sm) {
            if pick.is_none() {
                pick = Some(i);
            }
        } else if refused.is_none() {
            refused = Some(i);
        }
    }
    let known = o.kernel_sms.is_some();
    let Some(pick) = pick else {
        if let Some(i) = refused {
            return Support {
                certain: from_driver && known && !unknown,
                reason: sm_refusal(&m.gpus[i], sms, known),
                ..Support::default()
            };
        }
        if unknown {
            return Support {
                certain: false,
                reason:
                    "this NVIDIA GPU's compute capability is not known yet: `tensorfold device` asks the driver"
                        .into(),
                ..Support::default()
            };
        }
        return Support {
            certain: false,
            reason: missing(m, "this build's engines are CUDA's and no NVIDIA GPU is listed"),
            ..Support::default()
        };
    };
    let g = &m.gpus[pick];
    let mut out: Vec<Unavailable> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    if g.sm != 121 && has(o.families, "minimax_m3_vl") {
        out.push(Unavailable {
            family: "minimax_m3_vl",
            reason: "MiniMax-M3.1-Flash on CUDA is served on GB10 (sm_121) only so far".into(),
        });
    }
    if g.sm < 120 {
        notes.push(
            "NVFP4 and FP8 weights run by decoding to BF16 here; the FP4 tensor-core paths need Blackwell (sm_12x)"
                .into(),
        );
    }
    if g.sm < 90 {
        notes.push("no NVFP4 or FP8 model run is recorded on sm_80 to sm_89 yet".into());
    }
    if g.sm < 120 && has(o.families, "nemotron_h") {
        notes.push(
            "Nemotron's --precision checkpoint (its FP4 math) needs Blackwell (sm_12x)".into(),
        );
    }
    if g.sm != 121 {
        notes.push("--slide learning runs on GB10 (sm_121) only so far".into());
    }
    if !known {
        notes.push(
            "this build does not record its kernel SMs: the release set (sm_80, sm_86, sm_120, sm_121) is assumed"
                .into(),
        );
    }
    if g.source != machine::Source::Driver {
        notes.push(
            "the compute capability comes from the card's name: `tensorfold device` asks the driver"
                .into(),
        );
    }
    if nvidia > 1 {
        notes.push(format!(
            "{nvidia} NVIDIA GPUs: serve uses GPU 0 unless --device or TF_CUDA_DEVICE picks another"
        ));
    }
    let memory = if g.unified { m.ram } else { g.memory };
    let reserve = o.cuda_reserve.map_or(0, |r| r(memory, g.unified));
    Support {
        backend: Some("cuda"),
        gpu: Some(pick),
        certain: g.source == machine::Source::Driver,
        formats: formats(o.families, &out),
        unavailable: out,
        notes,
        budget: memory.saturating_sub(reserve),
        budget_known: memory > 0,
        budget_rule: if g.unified {
            "system RAM less the CUDA reserve (a tenth, at least 4 GiB); startup grants what is free then".into()
        } else {
            "device memory less the CUDA reserve (a 32nd, at least 1 GiB)".into()
        },
        ..Support::default()
    }
}

/// Why no NVIDIA GPU of `g`'s compute capability runs this build's kernels.
fn sm_refusal(g: &machine::Gpu, sms: &[u32], known: bool) -> String {
    let name = machine::short_name(&g.name);
    if g.sm == 90 {
        return format!(
            "{name} is a Hopper GPU (sm_90): TensorFold has no Hopper kernels now"
        );
    }
    if g.sm == 100 || g.sm == 103 {
        return format!(
            "{name} is data-center Blackwell (sm_{}): TensorFold has no kernels for it now",
            g.sm
        );
    }
    if g.sm < 80 {
        return format!(
            "{name} is sm_{}: TensorFold's CUDA kernels need sm_80 (Ampere) or newer",
            g.sm
        );
    }
    let list = sms
        .iter()
        .enumerate()
        .map(|(i, k)| format!("{}sm_{k}", if i > 0 { ", " } else { "" }))
        .collect::<String>();
    format!(
        "{name} is sm_{}: {} kernels for {list}, not for it",
        g.sm,
        if known { "this build has" } else { "the release has" }
    )
}

/// A GPU backend that runs on any GPU of one vendor (HIP on AMD, XPU on
/// Intel).
fn vendor(m: &Machine, o: &Offer, v: Vendor, name: &'static str, needs: &str) -> Support {
    for (i, g) in m.gpus.iter().enumerate() {
        if g.vendor != v {
            continue;
        }
        let mut notes: Vec<String> = Vec::new();
        if !g.gfx.is_empty() {
            notes.push(format!("gfx target {}", g.gfx));
        }
        return Support {
            backend: Some(name),
            gpu: Some(i),
            formats: formats(o.families, &[]),
            notes,
            budget: g.memory.saturating_sub(o.margin),
            budget_known: g.memory > 0,
            budget_rule: if g.memory > 0 {
                "device memory less a 2 GiB reserve".into()
            } else {
                "unknown: the OS lists no device memory for it".into()
            },
            ..Support::default()
        };
    }
    let what = format!(
        "this build's engines are {name}'s and need {needs}, and none is listed"
    );
    Support {
        certain: false,
        reason: missing(m, &what),
        ..Support::default()
    }
}

/// `what`, with the GPU this machine does have and the build that would run
/// on it.
fn missing(m: &Machine, what: &str) -> String {
    if m.wsl {
        return format!(
            "{what}: under WSL 2 GPUs show only to their driver, so run `tensorfold device`"
        );
    }
    for g in &m.gpus {
        let other = match g.vendor {
            Vendor::Nvidia => "a CUDA build (the Linux release, or the Windows source build)",
            Vendor::Amd => "a HIP build (-Dhip=true)",
            Vendor::Intel => "an XPU build",
            Vendor::Apple => "the macOS release (Metal)",
            Vendor::Other => continue,
        };
        return format!(
            "{what}; this machine has {}: {other} runs on it",
            machine::short_name(&g.name)
        );
    }
    format!("{what}; this machine lists no GPU TensorFold runs on")
}

/// The formats of every family that runs here, sorted, each once.
fn formats(families: &[Family], out: &[Unavailable]) -> Vec<&'static str> {
    let mut list: Vec<&'static str> = Vec::new();
    for f in families {
        if out.iter().any(|u| u.family == f.model_type) {
            continue;
        }
        for fmt in f.formats {
            if !list.contains(fmt) {
                list.push(fmt);
            }
        }
    }
    list.sort_by(|x, y| x.as_bytes().cmp(y.as_bytes()));
    list
}

/// Why serve should stop before loading `model_type` here, from a current
/// profile's certain facts; None to go on.
///
/// Upstream: `support.zig:231  pub fn refusal`.
pub fn refusal(s: &Support, model_type: &str) -> Option<String> {
    if !s.certain {
        return None;
    }
    if s.backend.is_none() {
        return Some(format!(
            "this machine cannot run this build's engines: {}",
            s.reason
        ));
    }
    for u in &s.unavailable {
        if u.family == model_type {
            return Some(format!(
                "{model_type} does not run on this machine: {}",
                u.reason
            ));
        }
    }
    None
}

/// Upstream: `support.zig:244  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Fits,
    TooLarge,
    NotHere,
    NotServed,
}

/// A `model_type` checkpoint holding `bytes` in GPU memory: served by this
/// build, runs here, fits the budget.
///
/// Upstream: `support.zig:247  pub fn fit`.
pub fn fit(s: &Support, families: &[Family], model_type: &str, bytes: u64) -> Verdict {
    if !has(families, model_type) {
        return Verdict::NotServed;
    }
    if s.backend.is_none() {
        return Verdict::NotHere;
    }
    if s.unavailable.iter().any(|u| u.family == model_type) {
        return Verdict::NotHere;
    }
    if s.budget_known && bytes > s.budget {
        return Verdict::TooLarge;
    }
    Verdict::Fits
}

fn has(families: &[Family], model_type: &str) -> bool {
    families.iter().any(|f| f.model_type == model_type)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::parse::{self, Adapter, LinuxTexts, NvidiaInfo, Pci, WindowsReadings};

    const METAL_FAMILIES: [Family; 5] = [
        Family { model_type: "nemotron_h", formats: &["mlx-q4g64", "mlx-q6g64", "mlx-q8g64"] },
        Family { model_type: "gemma4", formats: &["mlx-q4g64"] },
        Family { model_type: "fish_omni", formats: &["fp8-block128", "nvfp4"] },
        Family { model_type: "kimi_k3", formats: &["mxfp4"] },
        Family { model_type: "llama", formats: &["bf16", "compressed-tensors-int4-g32"] },
    ];
    const CUDA_FAMILIES: [Family; 3] = [
        Family { model_type: "nemotron_h", formats: &["mlx-q4g64", "modelopt-nvfp4", "modelopt-fp8"] },
        Family { model_type: "glm5_next", formats: &["exl3", "modelopt-mixed"] },
        Family { model_type: "minimax_m3_vl", formats: &["mlx-q3g64"] },
    ];

    fn reserve(total: u64, unified: bool) -> u64 {
        if unified {
            (4u64 << 30).max(total / 10)
        } else {
            (1u64 << 30).max(total / 32)
        }
    }

    const METAL: Offer = Offer {
        version: "test",
        backends: &["metal"],
        families: &METAL_FAMILIES,
        ..Offer { version: "", backends: &[], families: &[], kernel_sms: None, cuda_reserve: None, metal_share: 70, margin: 2 << 30 }
    };
    const RELEASE: Offer = Offer {
        version: "test",
        backends: &["cuda"],
        families: &CUDA_FAMILIES,
        kernel_sms: Some(&RELEASE_SMS),
        cuda_reserve: Some(reserve),
        metal_share: 70,
        margin: 2 << 30,
    };
    const UNRECORDED: Offer = Offer {
        version: "test",
        backends: &["cuda"],
        families: &CUDA_FAMILIES,
        kernel_sms: None,
        cuda_reserve: Some(reserve),
        metal_share: 70,
        margin: 2 << 30,
    };

    fn driver(m: &Machine, sm: u32, memory: u64, unified: bool, name: &str) -> Machine {
        let mut out = m.clone();
        out.gpus = vec![machine::Gpu {
            vendor: Vendor::Nvidia,
            name: name.into(),
            sm,
            memory,
            unified,
            source: machine::Source::Driver,
            ..machine::Gpu::default()
        }];
        out
    }

    fn has_note(s: &Support, needle: &str) -> bool {
        s.notes.iter().any(|n| n.contains(needle))
    }

    fn windows_rtx5090() -> Machine {
        let adapters = [
            Adapter { name: "NVIDIA GeForce RTX 5090", vendor: 0x10de, device: 0x2b85, memory: 34_190_917_632, software: false },
            Adapter { name: "Microsoft Basic Render Driver", vendor: 0x1414, device: 0x8c, memory: 0, software: true },
        ];
        let r = WindowsReadings {
            cpu: "AMD Ryzen 9 9950X3D 16-Core Processor           ",
            build: "26100",
            cores: 32,
            ram: 68_451_041_280,
            adapters: &adapters,
        };
        parse::windows("x86_64", &r)
    }

    fn linux_rtx3090() -> Machine {
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo { slot: "0000:0b:00.0", text: "Model: \t\t NVIDIA GeForce RTX 3090\nBus Type: \t PCIe\n" }];
        const PCI: &[Pci<'static>] = &[Pci { slot: "0000:0b:00.0", class: "0x030000\n", vendor: "0x10de\n", device: "0x2204\n", vram: "" }];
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

    fn linux_gb10() -> Machine {
        let mut cpuinfo = String::new();
        for i in 0..20 {
            cpuinfo.push_str(&format!(
                "processor\t: {i}\nCPU part\t: 0x{}\n\n",
                if i < 10 { "d85" } else { "d87" }
            ));
        }
        const INFORMATION: &str = "Model: \t\t Unknown\nBus Type: \t PCIe\n";
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo { slot: "000f:01:00.0", text: INFORMATION }];
        const PCI: &[Pci<'static>] = &[Pci { slot: "000f:01:00.0", class: "0x030000\n", vendor: "0x10de\n", device: "0x2e12\n", vram: "" }];
        // Leak the fixture text once per test call; tests are short-lived and
        // this mirrors upstream's static fixture storage.
        let cpuinfo: &'static str = Box::leak(cpuinfo.into_boxed_str());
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

    fn linux_h100() -> Machine {
        const NVIDIA: &[NvidiaInfo<'static>] = &[NvidiaInfo { slot: "0000:18:00.0", text: "Model: \t\t NVIDIA H100 80GB HBM3\n" }];
        const PCI: &[Pci<'static>] = &[Pci { slot: "0000:18:00.0", class: "0x030200\n", vendor: "0x10de\n", device: "0x2330\n", vram: "" }];
        let t = LinuxTexts {
            meminfo: "MemTotal:       2113529856 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Platinum 8480+\n",
            os_release: "PRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\n",
            kernel: "",
            pci: PCI,
            nvidia: NVIDIA,
            kfd: &[],
        };
        parse::linux("x86_64", &t)
    }

    fn linux_wsl() -> Machine {
        let t = LinuxTexts {
            meminfo: "MemTotal:       32768000 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X 16-Core Processor\n",
            os_release: "PRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\n",
            kernel: "6.6.87-microsoft-standard-WSL2\n",
            pci: &[],
            nvidia: &[],
            kfd: &[],
        };
        parse::linux("x86_64", &t)
    }

    fn linux_strix_halo() -> Machine {
        const PCI: &[Pci<'static>] = &[Pci { slot: "0000:c5:00.0", class: "0x038000\n", vendor: "0x1002\n", device: "0x1586\n", vram: "103079215104\n" }];
        let kfd = ["cpu_cores_count 32\ngfx_target_version 0\n", "cpu_cores_count 0\ngfx_target_version 110501\n"];
        let t = LinuxTexts {
            meminfo: "MemTotal:       131072000 kB\n",
            cpuinfo: "processor\t: 0\nmodel name\t: AMD RYZEN AI MAX+ 395\n",
            os_release: "PRETTY_NAME=\"Fedora Linux 42\"\n",
            kernel: "",
            pci: PCI,
            nvidia: &[],
            kfd: &kfd,
        };
        parse::linux("x86_64", &t)
    }

    const M3_ULTRA: &str = "machdep.cpu.brand_string: Apple M3 Ultra\nkern.osproductversion: 27.2.1\nhw.memsize: 274877906944\nhw.ncpu: 32\nhw.perflevel0.logicalcpu: 24\nhw.perflevel1.logicalcpu: 8\niogpu.wired_limit_mb: 0\n";
    const M5_ULTRA: &str = "machdep.cpu.brand_string: Apple M5 Ultra\nkern.osproductversion: 27.0.1\nhw.memsize: 274877906944\nhw.ncpu: 36\nhw.perflevel0.logicalcpu: 12\nhw.perflevel1.logicalcpu: 24\niogpu.wired_limit_mb: 0\n";
    const M1_MAX_WIRED: &str = "machdep.cpu.brand_string: Apple M1 Max\nkern.osproductversion: 15.6\nhw.memsize: 34359738368\nhw.ncpu: 10\nhw.perflevel0.logicalcpu: 8\nhw.perflevel1.logicalcpu: 2\niogpu.wired_limit_mb: 28672\n";
    const M5_PRO_64: &str = "machdep.cpu.brand_string: Apple M5 Pro\nkern.osproductversion: 27.0.1\nhw.memsize: 68719476736\nhw.ncpu: 15\niogpu.wired_limit_mb: 0\n";

    /// Mirrors `device/support_test.zig:54`.
    #[test]
    fn device_support_an_rtx_5090_runs_cuda_from_its_name_until_the_driver_says_without_minimaxs_gb10_only_path() {
        let quick = windows_rtx5090();
        let s = derive(&quick, &RELEASE);
        assert_eq!(s.backend, Some("cuda"));
        assert_eq!(s.gpu, Some(0));
        assert!(!s.certain);
        assert!(has_note(&s, "from the card's name"));
        assert_eq!(s.unavailable.len(), 1);
        assert_eq!(s.unavailable[0].family, "minimax_m3_vl");
        assert!(!has_note(&s, "decoding to BF16"));
        assert_eq!(s.budget, 34_190_917_632 - (1 << 30));
        assert!(!s.formats.contains(&"mlx-q3g64"));
        let full = derive(&driver(&quick, 120, 34_190_917_632, false, "NVIDIA GeForce RTX 5090"), &RELEASE);
        assert!(full.certain);
        assert!(!has_note(&full, "from the card's name"));
        assert_eq!(refusal(&full, "minimax_m3_vl").as_deref(), Some("minimax_m3_vl does not run on this machine: MiniMax-M3.1-Flash on CUDA is served on GB10 (sm_121) only so far"));
        assert!(refusal(&full, "nemotron_h").is_none());
        assert!(refusal(&s, "minimax_m3_vl").is_none());
    }

    /// Mirrors `device/support_test.zig:76`.
    #[test]
    fn device_support_an_rtx_3090_sm_86_runs_cuda_its_nvfp4_and_fp8_weights_decoded_to_bf16() {
        let base = linux_rtx3090();
        let m = driver(&base, 86, 24 << 30, false, "NVIDIA GeForce RTX 3090");
        let s = derive(&m, &RELEASE);
        assert_eq!(s.backend, Some("cuda"));
        assert!(s.certain);
        assert!(has_note(&s, "decoding to BF16"));
        assert!(has_note(&s, "sm_80 to sm_89"));
        assert!(has_note(&s, "--precision checkpoint"));
        assert!(has_note(&s, "--slide"));
        assert_eq!(s.budget, 23 << 30);
        assert!(s.formats.contains(&"modelopt-nvfp4"));
        assert!(covers(&[86], 89) && !covers(&[86], 80) && !covers(&[120], 121) && !covers(&[80], 90));
    }

    /// Mirrors `device/support_test.zig:94`.
    #[test]
    fn device_support_a_gb10_runs_cuda_on_unified_memory_minimax_included() {
        let quick = linux_gb10();
        let m = driver(&quick, 121, 0, true, "NVIDIA GB10");
        let s = derive(&m, &RELEASE);
        assert_eq!(s.backend, Some("cuda"));
        assert_eq!(s.unavailable.len(), 0);
        assert!(!has_note(&s, "--slide"));
        assert_eq!(s.budget, m.ram - m.ram / 10);
        assert!(s.budget_rule.contains("system RAM"));
        assert_eq!(derive(&quick, &RELEASE).backend, Some("cuda"));
    }

    /// Mirrors `device/support_test.zig:110`.
    #[test]
    fn device_support_a_hopper_gpu_is_refused_by_name_and_serve_refuses_only_with_a_recorded_kernel_list() {
        let base = linux_h100();
        let m = driver(&base, 90, 80 << 30, false, "NVIDIA H100 80GB HBM3");
        let s = derive(&m, &RELEASE);
        assert!(s.backend.is_none());
        assert!(s.certain);
        assert_eq!(s.reason, "H100 80GB HBM3 is a Hopper GPU (sm_90): TensorFold has no Hopper kernels now");
        assert_eq!(refusal(&s, "nemotron_h").as_deref(), Some("this machine cannot run this build's engines: H100 80GB HBM3 is a Hopper GPU (sm_90): TensorFold has no Hopper kernels now"));
        let assumed = derive(&m, &UNRECORDED);
        assert!(assumed.backend.is_none() && !assumed.certain);
        assert!(refusal(&assumed, "nemotron_h").is_none());
        let quick = derive(&base, &RELEASE);
        assert!(quick.backend.is_none() && !quick.certain);
        let sm89: Offer = Offer { version: "test", backends: &["cuda"], families: &CUDA_FAMILIES, kernel_sms: Some(&[89]), cuda_reserve: None, metal_share: 70, margin: 2 << 30 };
        let other = derive(&driver(&m, 86, 24 << 30, false, "NVIDIA GeForce RTX 3090"), &sm89);
        assert_eq!(other.reason, "RTX 3090 is sm_86: this build has kernels for sm_89, not for it");
        let none: Offer = Offer { version: "test", backends: &["cuda"], families: &[], kernel_sms: Some(&[]), cuda_reserve: None, metal_share: 70, margin: 2 << 30 };
        let bare = derive(&m, &none);
        assert!(bare.reason.contains("no CUDA kernels") && !bare.certain);
    }

    /// Mirrors `device/support_test.zig:132`.
    #[test]
    fn device_support_an_m3_ultra_runs_metal_under_the_70_load_limit_llama_left_to_the_m5() {
        let m = parse::macos("aarch64", M3_ULTRA);
        let s = derive(&m, &METAL);
        assert_eq!(s.backend, Some("metal"));
        assert!(s.certain);
        assert_eq!(s.unavailable.len(), 1);
        assert_eq!(s.unavailable[0].family, "llama");
        assert!(has_note(&s, "Gemma 4"));
        assert_eq!(s.budget, m.ram / 100 * 70 - (2 << 30));
        assert!(!s.formats.contains(&"compressed-tensors-int4-g32"));
        assert!(refusal(&s, "llama").is_some());
        assert!(refusal(&s, "nemotron_h").is_none());
        let m5 = derive(&parse::macos("aarch64", M5_ULTRA), &METAL);
        assert_eq!(m5.unavailable.len(), 0);
        assert_eq!(m5.notes.len(), 0);
        assert_eq!(m5.formats.len(), 8);
        let wired = derive(&parse::macos("aarch64", M1_MAX_WIRED), &METAL);
        assert_eq!(wired.budget, ((32u64) << 30) / 100 * 70 - (2 << 30));
    }

    /// Mirrors `device/support_test.zig:156`.
    #[test]
    fn device_support_no_gpu_an_intel_mac_an_amd_apu_and_an_engineless_build_each_say_why() {
        let bare: Machine = Machine {
            os: machine::Os::Linux,
            arch: "x86_64".into(),
            cpu: "Intel(R) Xeon(R) Platinum 8480+".into(),
            ram: 64 << 30,
            ..Machine::default()
        };
        let none = derive(&bare, &RELEASE);
        assert!(none.backend.is_none() && !none.certain);
        assert_eq!(none.reason, "this build's engines are CUDA's and no NVIDIA GPU is listed; this machine lists no GPU TensorFold runs on");
        assert!(refusal(&none, "nemotron_h").is_none());
        let intel_mac = "machdep.cpu.brand_string: Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz\nkern.osproductversion: 15.6\nhw.memsize: 34359738368\nhw.ncpu: 16\n";
        let intel = derive(&parse::macos("x86_64", intel_mac), &METAL);
        assert!(intel.backend.is_none() && intel.certain);
        assert!(intel.reason.contains("Apple silicon (M1 or later)"));
        assert!(refusal(&intel, "nemotron_h").is_some());
        let amd = derive(&linux_strix_halo(), &RELEASE);
        assert!(amd.reason.contains("AMD GPU (gfx1151): a HIP build (-Dhip=true) runs on it"));
        let hip: Offer = Offer { version: "test", backends: &["hip"], families: &CUDA_FAMILIES, kernel_sms: None, cuda_reserve: None, metal_share: 70, margin: 2 << 30 };
        let on_hip = derive(&linux_strix_halo(), &hip);
        assert_eq!(on_hip.backend, Some("hip"));
        assert_eq!(on_hip.budget, 94 << 30);
        let wsl = derive(&linux_wsl(), &RELEASE);
        assert!(wsl.reason.contains("WSL 2") && !wsl.certain);
        let empty = derive(&bare, &Offer { version: "test", backends: &[], ..Offer::default() });
        assert!(empty.reason.contains("no engines"));
        assert!(refusal(&empty, "nemotron_h").is_none());
    }

    /// Mirrors `device/support_test.zig:181`.
    #[test]
    fn device_support_a_checkpoint_on_disk_fits_is_too_large_does_not_run_here_or_is_not_served() {
        let s = derive(&parse::macos("aarch64", M3_ULTRA), &METAL);
        assert_eq!(fit(&s, &METAL_FAMILIES, "nemotron_h", 17 << 30), Verdict::Fits);
        assert_eq!(fit(&s, &METAL_FAMILIES, "nemotron_h", 200 << 30), Verdict::TooLarge);
        assert_eq!(fit(&s, &METAL_FAMILIES, "llama", 17 << 30), Verdict::NotHere);
        assert_eq!(fit(&s, &METAL_FAMILIES, "deepseek_v4", 17 << 30), Verdict::NotServed);
    }

    /// Mirrors `device/support_test.zig:194`.
    #[test]
    fn device_support_a_qwen4_tfq_pack_fits_a_64_gb_mac_by_its_resident_bytes_not_its_size_on_disk() {
        let s = derive(&parse::macos("aarch64", M5_PRO_64), &METAL);
        assert_eq!(s.budget, 68_719_476_736 / 100 * 70 - (2 << 30));
        let families = [Family { model_type: "qwen4", formats: &["bf16"] }];
        let centi: u64 = (1u64 << 30) / 100;
        for experts in [769u64, 1520, 1708] {
            let on_disk = (4561 + experts) * centi;
            let resident = on_disk - 3576 * centi;
            assert_eq!(fit(&s, &families, "qwen4", on_disk), Verdict::TooLarge);
            assert_eq!(fit(&s, &families, "qwen4", resident), Verdict::Fits);
        }
    }

    /// Mirrors `device/support_test.zig:211`.
    #[test]
    fn device_support_a_reserve_that_exhausts_known_memory_leaves_no_room_for_nonempty_weights() {
        let mut mac = parse::macos("aarch64", M5_ULTRA);
        mac.gpu_wired_limit = METAL.margin;
        let constrained = derive(&mac, &METAL);
        assert_eq!(constrained.budget, 0);
        assert_eq!(fit(&constrained, METAL.families, "nemotron_h", 1), Verdict::TooLarge);
        assert_eq!(fit(&constrained, METAL.families, "nemotron_h", 0), Verdict::Fits);

        let pc: Machine = Machine { os: machine::Os::Linux, arch: "x86_64".into(), ram: 16 << 30, ..Machine::default() };
        let cuda_cap = derive(&driver(&pc, 86, 1 << 30, false, "NVIDIA GPU"), &RELEASE);
        let cuda_unknown = derive(&driver(&pc, 86, 0, false, "NVIDIA GPU"), &RELEASE);
        assert_eq!(cuda_cap.budget, 0);
        assert_eq!(cuda_unknown.budget, 0);
        assert_eq!(fit(&cuda_cap, RELEASE.families, "nemotron_h", 1), Verdict::TooLarge);
        assert_eq!(fit(&cuda_unknown, RELEASE.families, "nemotron_h", 1), Verdict::Fits);

        for (name, vendor) in [("hip", Vendor::Amd), ("xpu", Vendor::Intel)] {
            let offer = Offer { version: "test", backends: if name == "hip" { &["hip"] } else { &["xpu"] }, families: &CUDA_FAMILIES, kernel_sms: None, cuda_reserve: None, metal_share: 70, margin: 2 << 30 };
            let mut host = pc.clone();
            host.gpus = vec![machine::Gpu { vendor, name: "Fixture GPU".into(), memory: 1 << 30, ..machine::Gpu::default() }];
            let capped = derive(&host, &offer);
            assert_eq!(fit(&capped, offer.families, "nemotron_h", 1), Verdict::TooLarge);
            host.gpus[0].memory = 0;
            let unknown = derive(&host, &offer);
            assert_eq!(fit(&unknown, offer.families, "nemotron_h", 1), Verdict::Fits);
        }
    }

    /// Mirrors `device/support_test.zig:239`.
    #[test]
    fn device_support_the_assumed_release_kernel_set_is_the_one_the_release_build_validates() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../zig/build/cuda.zig");
        let text = std::fs::read_to_string(path).expect("zig/build/cuda.zig");
        let want = format!(
            "pub const release_sms = \"{}\";",
            RELEASE_SMS
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(text.contains(&want), "missing {want}");
    }
}
