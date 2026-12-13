//! Gate 5 for XPU launches: the Xe2 card's limits, the compiled usage, and
//! every launch against both.
//!
//! Port of `zig/src/core/contract/xpu_limits.zig` (292 lines). The diagnostic
//! writer becomes a `String`; field-name reflection in the walks becomes
//! explicit cases.

/// A card class we serve: what one work-group may take, and what one Xe-core
/// holds.
///
/// Upstream: `xpu_limits.zig:5  pub const Xe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xe {
    pub name: &'static str,
    pub ocloc_device: &'static str,
    /// The PCI id the device runner finds the card by.
    pub pci: u32,
    pub max_threads: u32,
    pub max_dims: [u32; 3],
    /// Bytes one work-group may reserve.
    pub slm_workgroup: u32,
    /// Bytes of SLM one Xe-core holds.
    pub slm_xe_core: u32,
    pub sub_groups: &'static [u32],
    /// Vector engines one Xe-core.
    pub eus_xe_core: u32,
    /// Hardware threads one EU runs at 128 GRF; a 256-GRF kernel halves it.
    pub threads_eu: u32,
    /// Xe-cores the card has, from the device read's compute units and EUs a
    /// core.
    pub xe_cores: u32,
    pub grf_modes: &'static [u32],
}

/// BMG-G31 (Arc Pro B70), the one card class the XPU backend serves.
///
/// Upstream: `xpu_limits.zig:27  pub const xe`.
pub const XE: &[Xe] = &[Xe {
    name: "bmg-g31",
    ocloc_device: "bmg",
    pci: 0xe223,
    max_threads: 1024,
    max_dims: [1024, 1024, 1024],
    slm_workgroup: 131072,
    slm_xe_core: 131072,
    sub_groups: &[16, 32],
    eus_xe_core: 8,
    threads_eu: 8,
    xe_cores: 32,
    grf_modes: &[128, 256],
}];

/// Gen12LP (Iris Xe, 12 subslices of 8 EUs, 128 GRF only), outside `XE`:
/// only Qwen3-ASR's SPIR-V images serve it.
///
/// Upstream: `xpu_limits.zig:32  pub const gen12lp`.
pub const GEN12LP: Xe = Xe {
    name: "tgllp",
    ocloc_device: "tgllp",
    pci: 0x9a49,
    max_threads: 512,
    max_dims: [512, 512, 512],
    slm_workgroup: 65536,
    slm_xe_core: 65536,
    sub_groups: &[8, 16, 32],
    eus_xe_core: 8,
    threads_eu: 7,
    xe_cores: 12,
    grf_modes: &[128],
};

/// The image kind the launcher loads: a native zebin, or SPIR-V IL the
/// driver builds.
///
/// Upstream: `xpu_limits.zig:48  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Native,
    Spirv,
}

/// An XPU launch as the launcher sets it, with what the compile declared.
///
/// Upstream: `xpu_limits.zig:51  pub const XpuLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XpuLaunch<'s> {
    pub name: &'s str,
    pub symbol: &'s str,
    pub image: &'s str,
    pub format: Format,
    pub threads: [u32; 3],
    pub slm: u32,
    pub sub_group: u32,
    pub grf: u32,
}

impl XpuLaunch<'_> {
    /// The work-items one work-group dispatches.
    ///
    /// Upstream: `xpu_limits.zig:61  pub fn workItems`.
    pub fn work_items(&self) -> u64 {
        u64::from(self.threads[0]) * u64::from(self.threads[1]) * u64::from(self.threads[2])
    }
}

/// What ocloc made of one kernel: its execution_env from the image's
/// .ze_info (0: the field is absent).
///
/// Upstream: `xpu_limits.zig:67  pub const XpuUsage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XpuUsage {
    pub threads: [u32; 3],
    pub slm: u32,
    pub sub_group: u32,
    pub grf: u32,
    pub spill: u32,
    pub private: u32,
}

/// Work-items one Xe-core holds for a kernel built in `grf` mode with
/// `sub_group` lanes.
///
/// Upstream: `xpu_limits.zig:77  pub fn resident`.
pub fn resident(t: &Xe, grf: u32, sub_group: u32) -> u64 {
    let threads = if grf == 256 {
        t.threads_eu / 2
    } else {
        t.threads_eu
    };
    u64::from(t.eus_xe_core) * u64::from(threads) * u64::from(sub_group)
}

/// Appends a line and counts it.
fn note(out: &mut String, line: String) -> usize {
    out.push_str(&line);
    out.push('\n');
    1
}

/// Every problem one launch has on one card from its declaration alone;
/// returns how many.
///
/// Upstream: `xpu_limits.zig:88  pub fn fits`.
pub fn fits(l: &XpuLaunch<'_>, t: &Xe, out: &mut String) -> usize {
    let mut n: usize = 0;
    let items = l.work_items();
    if l.threads[0] == 0 || l.threads[1] == 0 || l.threads[2] == 0 {
        n += note(
            out,
            format!("{} on {}: a work-group dimension of 0", l.name, t.name),
        );
    }
    if items > u64::from(t.max_threads) {
        n += note(
            out,
            format!(
                "{} on {}: {items} work-items a work-group, the most is {}",
                l.name, t.name, t.max_threads
            ),
        );
    }
    for (asked, most) in l.threads.iter().zip(t.max_dims) {
        if *asked > most {
            n += note(
                out,
                format!(
                    "{} on {}: a work-group dimension of {asked}, the most is {most}",
                    l.name, t.name
                ),
            );
        }
    }
    if l.slm > t.slm_workgroup {
        n += note(
            out,
            format!(
                "{} on {}: {} SLM bytes a work-group, the most is {}",
                l.name, t.name, l.slm, t.slm_workgroup
            ),
        );
    }
    if !t.sub_groups.contains(&l.sub_group) {
        n += note(
            out,
            format!(
                "{} on {}: sub-group {}, the device runs {:?}",
                l.name, t.name, l.sub_group, t.sub_groups
            ),
        );
    }
    if l.sub_group == 0 || items % u64::from(l.sub_group) != 0 {
        n += note(
            out,
            format!(
                "{} on {}: {items} work-items are not a multiple of sub-group {}",
                l.name, t.name, l.sub_group
            ),
        );
    }
    if !t.grf_modes.contains(&l.grf) {
        n += note(
            out,
            format!(
                "{} on {}: {} GRF a thread, the modes are {:?}",
                l.name, t.name, l.grf, t.grf_modes
            ),
        );
    }
    if l.grf == 256 && l.sub_group > 16 {
        n += note(
            out,
            format!(
                "{} on {}: sub-group {} at 256 GRF (the most is 16)",
                l.name, t.name, l.sub_group
            ),
        );
    }
    let most = resident(t, l.grf, l.sub_group);
    if items > most {
        n += note(
            out,
            format!(
                "{} on {}: {items} work-items at {} GRF and sub-group {}, a Xe-core holds {most}",
                l.name, t.name, l.grf, l.sub_group
            ),
        );
    }
    n
}

/// The record line shared by the staleness checks.
fn say(out: &mut String, name: &str, card: &str, what: &str, record: u64, compiled: u64) -> usize {
    note(
        out,
        format!("{name} on {card}: the record says {record}, the compile {compiled}{what}"),
    )
}

/// Every way the record differs from what the compile made, so a stale
/// record cannot pass; returns how many.
///
/// Upstream: `xpu_limits.zig:138  pub fn stale`.
pub fn stale(l: &XpuLaunch<'_>, u: &XpuUsage, t: &Xe, out: &mut String) -> usize {
    let mut n: usize = 0;
    let items = l.work_items();
    if u.threads[0] != 0 && u.threads != l.threads {
        let made = u64::from(u.threads[0]) * u64::from(u.threads[1]) * u64::from(u.threads[2]);
        n += say(out, l.name, t.name, " work-items", items, made);
    }
    if u.slm != l.slm {
        n += say(
            out,
            l.name,
            t.name,
            " SLM bytes",
            u64::from(l.slm),
            u64::from(u.slm),
        );
    }
    if u.sub_group != l.sub_group {
        n += say(
            out,
            l.name,
            t.name,
            " sub-group",
            u64::from(l.sub_group),
            u64::from(u.sub_group),
        );
    }
    if u.grf != l.grf {
        n += say(
            out,
            l.name,
            t.name,
            " GRF",
            u64::from(l.grf),
            u64::from(u.grf),
        );
    }
    n
}

/// The record's GRF mode against the zebin's `grf_count`, which ocloc writes
/// for every kernel; returns 0 or 1.
///
/// Upstream: `xpu_limits.zig:161  pub fn grfBuilt`.
pub fn grf_built(l: &XpuLaunch<'_>, built: u32, t: &Xe, out: &mut String) -> usize {
    if built == 0 {
        return note(
            out,
            format!(
                "{} on {}: the zebin gives no grf_count for {}",
                l.name, t.name, l.symbol
            ),
        );
    }
    if built == l.grf {
        return 0;
    }
    note(
        out,
        format!(
            "{} on {}: the record says {} GRF, the zebin was built at {built}",
            l.name, t.name, l.grf
        ),
    )
}

/// Every problem one launch has on one card from its declaration and
/// compile; returns how many.
///
/// Upstream: `xpu_limits.zig:168  pub fn xpu`.
pub fn xpu(l: &XpuLaunch<'_>, u: &XpuUsage, t: &Xe, out: &mut String) -> usize {
    let mut n = fits(l, t, out);
    n += stale(l, u, t, out);
    if u.spill != 0 {
        let _ = note(
            out,
            format!(
                "{} on {}: spills {} bytes (recorded)",
                l.name, t.name, u.spill
            ),
        );
    }
    n
}

/// What the device's own properties say, as `zeDeviceGetProperties` reports
/// them.
///
/// Upstream: `xpu_limits.zig:179  pub const Device`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Device {
    pub device_id: u32,
    pub num_eus_per_subslice: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_slices: u32,
    pub num_subslices_per_slice: u32,
}

/// Every way the device differs from the row, so a wrong row is a finding;
/// returns how many.
///
/// Upstream: `xpu_limits.zig:190  pub fn liveRow`.
pub fn live_row(d: &Device, t: &Xe, out: &mut String) -> usize {
    let mut n: usize = 0;
    let say = |out: &mut String, what: &str, device: u64, row: u64| {
        note(
            out,
            format!(
                "{} live: the device says {device}, the row {row}{what}",
                t.name
            ),
        )
    };
    if d.device_id != t.pci {
        n += say(out, " (PCI id)", u64::from(d.device_id), u64::from(t.pci));
    }
    if d.num_eus_per_subslice != t.eus_xe_core {
        n += say(
            out,
            " (EUs a Xe-core)",
            u64::from(d.num_eus_per_subslice),
            u64::from(t.eus_xe_core),
        );
    }
    if d.num_threads_per_eu != t.threads_eu {
        n += say(
            out,
            " (threads an EU)",
            u64::from(d.num_threads_per_eu),
            u64::from(t.threads_eu),
        );
    }
    if d.physical_eu_simd_width != t.sub_groups[0] {
        n += say(
            out,
            " (SIMD width)",
            u64::from(d.physical_eu_simd_width),
            u64::from(t.sub_groups[0]),
        );
    }
    let cores = u64::from(d.num_slices) * u64::from(d.num_subslices_per_slice);
    if cores != u64::from(t.xe_cores) {
        n += note(
            out,
            format!(
                "{} live: the device has {cores} Xe-cores, the row {}",
                t.name, t.xe_cores
            ),
        );
    }
    n
}

/// What a loaded kernel's own properties say, as `zeKernelGetProperties`
/// reports them.
///
/// Upstream: `xpu_limits.zig:209  pub const Loaded`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loaded {
    pub threads: [u32; 3],
    pub sub_group: u32,
    pub max_sub_group: u32,
    pub slm: u32,
    pub spill: u32,
    pub args: u32,
}

/// Every way a loaded kernel differs from its record, and a launch that does
/// not fit; returns how many.
///
/// Upstream: `xpu_limits.zig:220  pub fn liveKernel`.
#[allow(clippy::too_many_arguments)]
pub fn live_kernel(
    l: &XpuLaunch<'_>,
    u: &XpuUsage,
    k: &Loaded,
    args: u32,
    t: &Xe,
    out: &mut String,
) -> usize {
    let mut n: usize = 0;
    let items = l.work_items();
    let say = |out: &mut String, what: &str, kernel: u64, record: u64| {
        note(
            out,
            format!(
                "{} live on {}: the kernel says {kernel}, the record {record}{what}",
                l.name, t.name
            ),
        )
    };
    if k.threads != u.threads {
        let kernel = u64::from(k.threads[0]) * u64::from(k.threads[1]) * u64::from(k.threads[2]);
        let record = u64::from(u.threads[0]) * u64::from(u.threads[1]) * u64::from(u.threads[2]);
        n += say(out, " work-items", kernel, record);
    }
    if k.sub_group != u.sub_group {
        n += say(
            out,
            " sub-group",
            u64::from(k.sub_group),
            u64::from(u.sub_group),
        );
    }
    if k.max_sub_group < u.sub_group {
        n += note(
            out,
            format!(
                "{} live on {}: sub-group {}, the kernel's most {}",
                l.name, t.name, u.sub_group, k.max_sub_group
            ),
        );
    }
    if k.slm != u.slm {
        n += say(out, " SLM bytes", u64::from(k.slm), u64::from(u.slm));
    }
    if k.spill != u.spill {
        n += say(out, " spill bytes", u64::from(k.spill), u64::from(u.spill));
    }
    if k.args != args {
        n += say(out, " arguments", u64::from(k.args), u64::from(args));
    }
    let most = resident(t, l.grf, l.sub_group);
    if items > most {
        n += note(
            out,
            format!(
                "{} live on {}: {items} work-items at {} GRF and sub-group {}, a Xe-core holds {most}",
                l.name, t.name, l.grf, l.sub_group
            ),
        );
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `xpu_limits.zig:225  test "the device's own properties match
    /// the row, and each differing field is named"`.
    #[test]
    fn device_properties_match_the_row_and_differences_are_named() {
        let mut out = String::new();
        let t = XE[0];
        let dev = Device {
            device_id: 0xe223,
            num_eus_per_subslice: 8,
            num_threads_per_eu: 8,
            physical_eu_simd_width: 16,
            num_slices: 8,
            num_subslices_per_slice: 4,
        };
        assert_eq!(live_row(&dev, &t, &mut out), 0);
        let mut wrong = dev;
        wrong.device_id += 1;
        assert_eq!(live_row(&wrong, &t, &mut out), 1);
        let mut wrong = dev;
        wrong.num_eus_per_subslice += 1;
        assert_eq!(live_row(&wrong, &t, &mut out), 1);
        let mut wrong = dev;
        wrong.num_threads_per_eu += 1;
        assert_eq!(live_row(&wrong, &t, &mut out), 1);
        let mut wrong = dev;
        wrong.physical_eu_simd_width += 1;
        assert_eq!(live_row(&wrong, &t, &mut out), 1);
        let mut wrong = dev;
        wrong.num_slices += 1;
        assert_eq!(live_row(&wrong, &t, &mut out), 1);
        let mut other = dev;
        other.device_id = 0x7d67;
        assert_eq!(live_row(&other, &t, &mut out), 1);
    }

    /// Upstream: `xpu_limits.zig:242  test "a loaded kernel that matches its
    /// record passes, and each difference is named"`.
    #[test]
    fn a_matching_loaded_kernel_passes_and_each_difference_is_named() {
        let mut out = String::new();
        let t = XE[0];
        let l = XpuLaunch {
            name: "ok",
            symbol: "ok",
            image: "glue",
            format: Format::Native,
            threads: [256, 1, 1],
            slm: 2048,
            sub_group: 16,
            grf: 256,
        };
        let u = XpuUsage {
            threads: [256, 1, 1],
            slm: 2048,
            sub_group: 16,
            grf: 256,
            ..XpuUsage::default()
        };
        let k = Loaded {
            threads: [256, 1, 1],
            sub_group: 16,
            max_sub_group: 16,
            slm: 2048,
            spill: 0,
            args: 11,
        };
        assert_eq!(live_kernel(&l, &u, &k, 11, &t, &mut out), 0);
        let mut wide = k;
        wide.threads = [512, 1, 1];
        assert_eq!(live_kernel(&l, &u, &wide, 11, &t, &mut out), 1);
        let mut sg = k;
        sg.sub_group = 32;
        assert_eq!(live_kernel(&l, &u, &sg, 11, &t, &mut out), 1);
        let mut low = k;
        low.max_sub_group = 8;
        assert_eq!(live_kernel(&l, &u, &low, 11, &t, &mut out), 1);
        let mut slm = k;
        slm.slm = 10272;
        assert_eq!(live_kernel(&l, &u, &slm, 11, &t, &mut out), 1);
        let mut spill = k;
        spill.spill = 64;
        assert_eq!(live_kernel(&l, &u, &spill, 11, &t, &mut out), 1);
        assert_eq!(live_kernel(&l, &u, &k, 10, &t, &mut out), 1);
        // A launch past the 256-GRF resident limit is named.
        let big = XpuLaunch {
            name: "big",
            symbol: "big",
            image: "glue",
            format: Format::Native,
            threads: [1024, 1, 1],
            slm: 0,
            sub_group: 16,
            grf: 256,
        };
        let big_u = XpuUsage {
            threads: [1024, 1, 1],
            sub_group: 16,
            grf: 256,
            ..XpuUsage::default()
        };
        let big_k = Loaded {
            threads: [1024, 1, 1],
            sub_group: 16,
            max_sub_group: 16,
            slm: 0,
            spill: 0,
            args: 11,
        };
        assert_eq!(live_kernel(&big, &big_u, &big_k, 11, &t, &mut out), 1);
    }

    /// Upstream: `xpu_limits.zig:274  test "the BMG row holds one work-group
    /// on one Xe-core"`.
    #[test]
    fn the_bmg_row_holds_one_work_group_on_one_xe_core() {
        let t = XE[0];
        assert_eq!(t.slm_xe_core, 131072);
        assert!(t.slm_workgroup <= t.slm_xe_core);
        assert_eq!(resident(&t, 128, 16), 1024);
        assert_eq!(resident(&t, 256, 16), 512);
        assert_eq!(resident(&t, 128, 32), 2048);
        // The device read's 256 compute units are 8 EUs a Xe-core over 32
        // Xe-cores.
        assert_eq!(t.eus_xe_core * t.xe_cores, 256);
    }

    /// Upstream: `xpu_limits.zig:285  test "a launch inside the row passes;
    /// each planted excess is named"`.
    #[test]
    fn a_launch_inside_the_row_passes_and_each_planted_excess_is_named() {
        let mut out = String::new();
        let t = XE[0];
        let ok = XpuLaunch {
            name: "ok",
            symbol: "ok",
            image: "glue",
            format: Format::Native,
            threads: [256, 1, 1],
            slm: 2048,
            sub_group: 16,
            grf: 256,
        };
        let usage = XpuUsage {
            threads: [256, 1, 1],
            slm: 2048,
            sub_group: 16,
            grf: 256,
            ..XpuUsage::default()
        };
        assert_eq!(xpu(&ok, &usage, &t, &mut out), 0);
        let edge = XpuLaunch {
            threads: [512, 1, 1],
            ..ok
        };
        let edge_usage = XpuUsage {
            threads: [512, 1, 1],
            ..usage
        };
        assert_eq!(xpu(&edge, &edge_usage, &t, &mut out), 0);
        let wide = XpuLaunch {
            threads: [1024, 1, 1],
            ..edge
        };
        let wide_usage = XpuUsage {
            threads: [1024, 1, 1],
            ..edge_usage
        };
        assert_eq!(xpu(&wide, &wide_usage, &t, &mut out), 1);
        let over = XpuLaunch {
            threads: [2048, 1, 1],
            ..ok
        };
        let over_usage = XpuUsage {
            threads: [256, 1, 1],
            ..usage
        };
        assert!(xpu(&over, &over_usage, &t, &mut out) >= 1);
        let big = XpuLaunch {
            slm: 160 * 1024,
            ..ok
        };
        let big_usage = XpuUsage {
            slm: 160 * 1024,
            ..usage
        };
        assert_eq!(xpu(&big, &big_usage, &t, &mut out), 1);
        let odd = XpuLaunch {
            threads: [200, 1, 1],
            ..ok
        };
        let odd_usage = XpuUsage {
            threads: [256, 1, 1],
            ..usage
        };
        assert!(xpu(&odd, &odd_usage, &t, &mut out) >= 1);
        let sg = XpuLaunch {
            sub_group: 64,
            ..ok
        };
        let sg_usage = XpuUsage {
            sub_group: 64,
            ..usage
        };
        assert_eq!(xpu(&sg, &sg_usage, &t, &mut out), 2);
        let grf = XpuLaunch { grf: 64, ..ok };
        let grf_usage = XpuUsage { grf: 64, ..usage };
        assert_eq!(xpu(&grf, &grf_usage, &t, &mut out), 1);
        let off = XpuLaunch { slm: 4096, ..ok };
        assert_eq!(xpu(&off, &usage, &t, &mut out), 1);
        let none = XpuUsage::default();
        assert!(xpu(&ok, &none, &t, &mut out) >= 1);
    }
}
