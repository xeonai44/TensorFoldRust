//! Gate 5: every registered launch against each chip's limits, from
//! declarations alone, so it runs without the chip.
//!
//! Port of `zig/src/core/contract/limits.zig` (371 lines). The diagnostic
//! writers become `String`s and the `anytype` probe a closure.

/// An Apple GPU family we serve; on M1 and M2 a pipeline's thread limit
/// falls as its registers rise.
///
/// Upstream: `limits.zig:4  pub const Apple`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Apple {
    pub name: &'static str,
    pub generation: u32,
    pub threads: u32,
    pub tg_memory: u32,
    pub by_registers: bool,
}

/// The Apple families served.
///
/// Upstream: `limits.zig:7  pub const apple`.
pub const APPLE: [Apple; 5] = [
    Apple {
        name: "M1",
        generation: 13,
        threads: 1024,
        tg_memory: 32768,
        by_registers: true,
    },
    Apple {
        name: "M2",
        generation: 14,
        threads: 1024,
        tg_memory: 32768,
        by_registers: true,
    },
    Apple {
        name: "M3",
        generation: 15,
        threads: 1024,
        tg_memory: 32768,
        by_registers: false,
    },
    Apple {
        name: "M4",
        generation: 16,
        threads: 1024,
        tg_memory: 32768,
        by_registers: false,
    },
    Apple {
        name: "M5",
        generation: 17,
        threads: 1024,
        tg_memory: 32768,
        by_registers: false,
    },
];

/// A Metal pipeline as launched: most threads a group, threadgroup bytes, a
/// source reservation, M1/M2 compiled limits.
///
/// Upstream: `limits.zig:17  pub const MetalLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalLaunch {
    pub name: &'static str,
    pub threads: u32,
    pub tg_memory: u32,
    /// Threadgroup bytes the encoder adds to the source's own
    /// (setThreadgroupMemory).
    pub dynamic: u32,
    pub reserved: u32,
    pub m1: u32,
    pub m2: u32,
    /// The launcher reads the pipeline's own thread limit and sizes its
    /// groups to it.
    pub adapts: bool,
    /// False for Metal 4 tensor-op kernels: Xcode's translator cannot build
    /// them for M1/M2 ahead of time.
    pub offline: bool,
    /// air-tt refuses this pipeline for M1/M2 (Nemotron's attention
    /// partials): unmeasured there, not shown to fit.
    pub unbuildable: bool,
}

impl MetalLaunch {
    /// The all-unset launch, usable in constants (upstream's struct-literal
    /// defaults are comptime values).
    pub const DEFAULT: MetalLaunch = MetalLaunch {
        name: "",
        threads: 0,
        tg_memory: 0,
        dynamic: 0,
        reserved: 0,
        m1: 0,
        m2: 0,
        adapts: false,
        offline: true,
        unbuildable: false,
    };
}

impl Default for MetalLaunch {
    fn default() -> MetalLaunch {
        MetalLaunch::DEFAULT
    }
}

/// An NVIDIA target we build for: its per-block and per-SM limits (CUDA's
/// compute capability tables).
///
/// Upstream: `limits.zig:34  pub const Sm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm {
    pub sm: u32,
    pub threads: u32,
    pub regs_thread: u32,
    pub regs_block: u32,
    pub regs_sm: u32,
    pub threads_sm: u32,
    pub smem_default: u32,
    pub smem_optin: u32,
    pub clusters: bool,
}

/// The SM targets with pinned records.
///
/// Upstream: `limits.zig:46  pub const sms`.
pub const SMS: [Sm; 5] = [
    Sm {
        sm: 80,
        threads: 1024,
        regs_thread: 255,
        regs_block: 65536,
        regs_sm: 65536,
        threads_sm: 2048,
        smem_default: 48 * 1024,
        smem_optin: 163 * 1024,
        clusters: false,
    },
    Sm {
        sm: 86,
        threads: 1024,
        regs_thread: 255,
        regs_block: 65536,
        regs_sm: 65536,
        threads_sm: 1536,
        smem_default: 48 * 1024,
        smem_optin: 99 * 1024,
        clusters: false,
    },
    Sm {
        sm: 89,
        threads: 1024,
        regs_thread: 255,
        regs_block: 65536,
        regs_sm: 65536,
        threads_sm: 1536,
        smem_default: 48 * 1024,
        smem_optin: 99 * 1024,
        clusters: false,
    },
    Sm {
        sm: 120,
        threads: 1024,
        regs_thread: 255,
        regs_block: 65536,
        regs_sm: 65536,
        threads_sm: 1536,
        smem_default: 48 * 1024,
        smem_optin: 99 * 1024,
        clusters: true,
    },
    Sm {
        sm: 121,
        threads: 1024,
        regs_thread: 255,
        regs_block: 65536,
        regs_sm: 65536,
        threads_sm: 1536,
        smem_default: 48 * 1024,
        smem_optin: 99 * 1024,
        clusters: true,
    },
];

/// sm_110 has no pinned usage records; the limits runner reads its compiled
/// cubins.
///
/// Upstream: `limits.zig:54  pub const thor`.
pub const THOR: Sm = Sm {
    sm: 110,
    threads: 1024,
    regs_thread: 255,
    regs_block: 65536,
    regs_sm: 65536,
    threads_sm: 1536,
    smem_default: 48 * 1024,
    smem_optin: 227 * 1024,
    clusters: true,
};

/// A CUDA kernel as launched: most threads a block, dynamic shared bytes,
/// cluster width, raised limit, least SM.
///
/// Upstream: `limits.zig:57  pub const CudaLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaLaunch {
    pub name: &'static str,
    pub symbol: &'static str,
    pub image: &'static str,
    pub threads: u32,
    pub dynamic: u32,
    pub cluster: u32,
    pub opt_in: bool,
    pub min_sm: u32,
}

impl CudaLaunch {
    /// The all-unset launch, usable in constants (upstream's struct-literal
    /// defaults are comptime values).
    pub const DEFAULT: CudaLaunch = CudaLaunch {
        name: "",
        symbol: "",
        image: "",
        threads: 0,
        dynamic: 0,
        cluster: 1,
        opt_in: false,
        min_sm: 0,
    };
}

impl Default for CudaLaunch {
    fn default() -> CudaLaunch {
        CudaLaunch::DEFAULT
    }
}

/// What the compiler made of one kernel for one SM (registers, static shared
/// bytes, `__launch_bounds__` threads).
///
/// Upstream: `limits.zig:66  pub const Usage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub regs: u32,
    pub static_: u32,
    pub bound: u32,
    pub local: u32,
}

impl Usage {
    /// The all-zero usage, usable in constants.
    pub const DEFAULT: Usage = Usage {
        regs: 0,
        static_: 0,
        bound: 0,
        local: 0,
    };
}

/// An nvcc release, as a cubin's `.note.nv.tkinfo` names it ("release 13.2").
///
/// Upstream: `limits.zig:69  pub const Nvcc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvcc {
    pub major: u32,
    pub minor: u32,
}

/// Appends a line and counts it.
///
/// Upstream: `limits.zig:242  fn note`.
fn note(out: &mut String, line: String) -> usize {
    out.push_str(&line);
    out.push('\n');
    1
}

/// Every problem one Metal launch has on one family; returns how many.
///
/// Upstream: `limits.zig:73  pub fn metal`.
pub fn metal(l: &MetalLaunch, f: &Apple, out: &mut String) -> usize {
    let mut n: usize = 0;
    if l.threads > f.threads {
        n += note(
            out,
            format!(
                "{} on {}: {} threads a group, the family's most is {}",
                l.name, f.name, l.threads, f.threads
            ),
        );
    }
    let tg = l.tg_memory + l.dynamic;
    if tg > f.tg_memory {
        n += note(
            out,
            format!(
                "{} on {}: {tg} threadgroup bytes, the family's most is {}",
                l.name, f.name, f.tg_memory
            ),
        );
    }
    if f.by_registers && l.reserved < l.threads && !l.adapts && !l.unbuildable {
        let lim = if f.generation == 13 { l.m1 } else { l.m2 };
        if !l.offline && l.threads > 256 {
            n += note(
                out,
                format!(
                    "{} on {}: {} threads past 256 and no M1/M2 compile to show they fit (reserve them)",
                    l.name, f.name, l.threads
                ),
            );
        }
        if l.offline && lim == 0 {
            n += note(
                out,
                format!(
                    "{} on {}: no compiled thread limit recorded",
                    l.name, f.name
                ),
            );
        }
        if lim != 0 && lim < l.threads {
            n += note(
                out,
                format!(
                    "{} on {}: {} threads, the pipeline compiles for {lim} (reserve the threads)",
                    l.name, f.name, l.threads
                ),
            );
        }
    }
    n
}

/// The most threads (a multiple of 32, 1024 down) whose build `probe` finds
/// equal to the plain build; 0: none.
///
/// Upstream: `limits.zig:90  pub fn plainLimit`.
pub fn plain_limit(mut probe: impl FnMut(u32) -> bool) -> u32 {
    let mut threads: u32 = 1024;
    while threads > 0 {
        if probe(threads) {
            return threads;
        }
        threads -= 32;
    }
    0
}

/// Registers a block takes on one SM: each warp's registers rounded up to
/// 256, times its warps.
///
/// Upstream: `limits.zig:144  pub fn blockRegs`.
pub fn block_regs(regs: u32, threads: u32) -> u32 {
    let warp = (regs * 32).div_ceil(256) * 256;
    warp * threads.div_ceil(32)
}

/// Every problem one CUDA launch has on one SM given what the compiler made
/// of it; returns how many.
///
/// Upstream: `limits.zig:150  pub fn cuda`.
pub fn cuda(l: &CudaLaunch, u: &Usage, t: &Sm, out: &mut String) -> usize {
    let mut n: usize = 0;
    let name = l.name;
    if t.sm < l.min_sm {
        return 0;
    }
    if l.threads > t.threads {
        n += note(
            out,
            format!(
                "{name} on sm_{}: {} threads a block, the most is {}",
                t.sm, l.threads, t.threads
            ),
        );
    }
    if u.bound != 0 && l.threads > u.bound {
        n += note(
            out,
            format!(
                "{name} on sm_{}: launched at {} threads past its __launch_bounds__ {}",
                t.sm, l.threads, u.bound
            ),
        );
    }
    if u.regs > t.regs_thread {
        n += note(
            out,
            format!("{name} on sm_{}: {} registers a thread", t.sm, u.regs),
        );
    }
    if block_regs(u.regs, l.threads) > t.regs_block {
        n += note(
            out,
            format!(
                "{name} on sm_{}: {} registers x {} threads need {}, a block has {}",
                t.sm,
                u.regs,
                l.threads,
                block_regs(u.regs, l.threads),
                t.regs_block
            ),
        );
    }
    let smem = u.static_ + l.dynamic;
    if smem > t.smem_optin {
        n += note(
            out,
            format!(
                "{name} on sm_{}: {smem} shared bytes, the most a block takes is {}",
                t.sm, t.smem_optin
            ),
        );
    }
    if smem > t.smem_default && !l.opt_in {
        n += note(
            out,
            format!(
                "{name} on sm_{}: {smem} shared bytes past 48 KiB without raising the limit",
                t.sm
            ),
        );
    }
    if l.cluster > 1 && !t.clusters {
        n += note(
            out,
            format!(
                "{name} on sm_{}: a cluster of {} where the SM has no clusters",
                t.sm, l.cluster
            ),
        );
    }
    n
}

/// An RDNA chip we serve, one a generation: a workgroup's limits and a
/// SIMD's wave32 register file (WGP mode).
///
/// Upstream: `limits.zig:166  pub const Rdna`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rdna {
    pub name: &'static str,
    pub threads: u32,
    pub lds: u32,
    pub wave: u32,
    /// VGPRs one wave32 may address.
    pub vgprs_wave: u32,
    /// VGPRs a SIMD holds for each lane, and the step a wave32 allocates them
    /// in.
    pub vgprs_simd: u32,
    pub granule: u32,
    pub simds: u32,
}

/// The RDNA chips served.
///
/// Upstream: `limits.zig:179  pub const rdna`.
pub const RDNA: [Rdna; 4] = [
    Rdna {
        name: "gfx1030",
        threads: 1024,
        lds: 64 * 1024,
        wave: 32,
        vgprs_wave: 256,
        vgprs_simd: 1024,
        granule: 16,
        simds: 4,
    },
    Rdna {
        name: "gfx1100",
        threads: 1024,
        lds: 64 * 1024,
        wave: 32,
        vgprs_wave: 256,
        vgprs_simd: 1536,
        granule: 24,
        simds: 4,
    },
    Rdna {
        name: "gfx1151",
        threads: 1024,
        lds: 64 * 1024,
        wave: 32,
        vgprs_wave: 256,
        vgprs_simd: 1536,
        granule: 24,
        simds: 4,
    },
    Rdna {
        name: "gfx1201",
        threads: 1024,
        lds: 64 * 1024,
        wave: 32,
        vgprs_wave: 256,
        vgprs_simd: 1536,
        granule: 24,
        simds: 4,
    },
];

/// A HIP kernel as launched: its symbol, its code object, most threads a
/// workgroup and dynamic LDS bytes.
///
/// Upstream: `limits.zig:188  pub const HipLaunch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipLaunch {
    pub name: &'static str,
    pub symbol: &'static str,
    pub image: &'static str,
    pub threads: u32,
    pub dynamic: u32,
    /// The symbol on each chip (RDNA's order) where it differs.
    pub symbols: Option<[&'static str; 4]>,
}

impl HipLaunch {
    /// The symbol the launch resolves on chip `i` of [`RDNA`].
    ///
    /// Upstream: `limits.zig:198  pub fn symbolOn`.
    pub fn symbol_on(&self, i: usize) -> &'static str {
        match self.symbols {
            Some(s) => s[i],
            None => self.symbol,
        }
    }
}

/// What hipcc made of one kernel for one chip, from the code object's
/// metadata (vgprs 0: none recorded).
///
/// Upstream: `limits.zig:204  pub const HipUsage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipUsage {
    pub vgprs: u32,
    /// False: the kernel is not launched on this chip; no usage is checked.
    pub served: bool,
    pub sgprs: u32,
    pub lds: u32,
    pub private: u32,
    pub bound: u32,
    pub wave: u32,
}

impl Default for HipUsage {
    fn default() -> HipUsage {
        HipUsage {
            vgprs: 0,
            served: true,
            sgprs: 0,
            lds: 0,
            private: 0,
            bound: 1024,
            wave: 32,
        }
    }
}

/// VGPRs a workgroup of `threads` takes from each SIMD: its waves spread over
/// the WGP's SIMDs, each rounded up.
///
/// Upstream: `limits.zig:216  pub fn simdVgprs`.
pub fn simd_vgprs(vgprs: u32, threads: u32, t: &Rdna) -> u32 {
    let alloc = vgprs.div_ceil(t.granule) * t.granule;
    let waves = threads.div_ceil(t.wave);
    alloc * waves.div_ceil(t.simds)
}

/// Every problem one HIP launch has on one chip given what hipcc made of it;
/// returns how many.
///
/// Upstream: `limits.zig:223  pub fn hip`.
pub fn hip(l: &HipLaunch, u: &HipUsage, t: &Rdna, out: &mut String) -> usize {
    let mut n: usize = 0;
    if u.wave != t.wave {
        n += note(
            out,
            format!(
                "{} on {}: built for wave{}, the kernels assume wave{}",
                l.name, t.name, u.wave, t.wave
            ),
        );
    }
    if l.threads > t.threads {
        n += note(
            out,
            format!(
                "{} on {}: {} threads a workgroup, the most is {}",
                l.name, t.name, l.threads, t.threads
            ),
        );
    }
    if l.threads > u.bound {
        n += note(
            out,
            format!(
                "{} on {}: launched at {} threads past its bound {}",
                l.name, t.name, l.threads, u.bound
            ),
        );
    }
    if u.vgprs > t.vgprs_wave {
        n += note(
            out,
            format!("{} on {}: {} VGPRs a wave", l.name, t.name, u.vgprs),
        );
    }
    let simd = simd_vgprs(u.vgprs, l.threads, t);
    if simd > t.vgprs_simd {
        n += note(
            out,
            format!(
                "{} on {}: {} VGPRs x {} threads need {simd} a SIMD, it has {}",
                l.name, t.name, u.vgprs, l.threads, t.vgprs_simd
            ),
        );
    }
    let lds = u.lds + l.dynamic;
    if lds > t.lds {
        n += note(
            out,
            format!(
                "{} on {}: {lds} LDS bytes, the most a workgroup takes is {}",
                l.name, t.name, t.lds
            ),
        );
    }
    n
}

/// The limit row for `sm`, including targets without pinned usage records.
///
/// Upstream: `limits.zig:286  pub fn target`.
pub fn target(sm: u32) -> Option<Sm> {
    if let Some(t) = SMS.iter().find(|t| t.sm == sm) {
        return Some(*t);
    }
    if sm == THOR.sm {
        return Some(THOR);
    }
    None
}

/// A Vulkan entry point as dispatched, with its workgroup geometry and
/// shared-memory use.
///
/// Upstream: `limits.zig:348  pub const VulkanLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanLaunch {
    pub name: &'static str,
    pub local_size: [u32; 3],
    pub shared_bytes: u32,
}

/// Measured per-chip physical-device limits. None means the fleet has not
/// measured this value.
///
/// Upstream: `limits.zig:355  pub const VulkanDeviceLimits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanDeviceLimits {
    pub chip: &'static str,
    pub max_compute_work_group_invocations: Option<u32>,
    pub max_compute_work_group_size: Option<[u32; 3]>,
    pub max_compute_shared_memory_size: Option<u32>,
    pub max_storage_buffer_range: Option<u32>,
    pub min_storage_buffer_offset_alignment: Option<u32>,
    pub subgroup_size: Option<u32>,
}

/// Why a Vulkan launch could not be checked.
///
/// Upstream: `limits.zig:366  vulkanFits`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unmeasured,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unmeasured")
    }
}

impl std::error::Error for Error {}

/// Refuses incomplete measurements instead of treating missing values as
/// permissive defaults.
///
/// Upstream: `limits.zig:366  pub fn vulkanFits`.
///
/// # Errors
/// A device limit was not measured.
pub fn vulkan_fits(launch: &VulkanLaunch, device: &VulkanDeviceLimits) -> Result<bool, Error> {
    let invocations = device
        .max_compute_work_group_invocations
        .ok_or(Error::Unmeasured)?;
    let sizes = device
        .max_compute_work_group_size
        .ok_or(Error::Unmeasured)?;
    let shared = device
        .max_compute_shared_memory_size
        .ok_or(Error::Unmeasured)?;
    device.max_storage_buffer_range.ok_or(Error::Unmeasured)?;
    device
        .min_storage_buffer_offset_alignment
        .ok_or(Error::Unmeasured)?;
    device.subgroup_size.ok_or(Error::Unmeasured)?;
    let mut total: u64 = 1;
    for (asked, most) in launch.local_size.iter().zip(sizes) {
        if *asked == 0 || *asked > most {
            return Ok(false);
        }
        total *= u64::from(*asked);
    }
    Ok(total <= u64::from(invocations) && launch.shared_bytes <= shared)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `limits.zig:113  test "the offline search: the largest count
    /// equal to plain when every count up to it is"`.
    #[test]
    fn the_offline_search_finds_the_largest_equal_count() {
        let mut asked: u32 = 0;
        for limit in [1024u32, 640, 448, 256, 32] {
            let below: Vec<u32> = (1..=limit / 32).map(|i| 32 * i).collect();
            let mut probe = |threads: u32| {
                asked += 1;
                below.contains(&threads)
            };
            assert_eq!(plain_limit(&mut probe), limit);
        }
        let mut probe = |_: u32| {
            asked += 1;
            false
        };
        assert_eq!(plain_limit(&mut probe), 0);
    }

    /// Upstream: `limits.zig:122  test "the offline search: the largest count
    /// equal to plain past counts that differ"`.
    #[test]
    fn the_offline_search_passes_differing_counts() {
        for (equal, want) in [
            (&[224u32, 320, 352, 384, 416, 448][..], 448u32),
            (&[64, 512][..], 512),
            (&[32, 96, 160][..], 160),
        ] {
            let mut probe = |threads: u32| equal.contains(&threads);
            assert_eq!(plain_limit(&mut probe), want);
        }
    }

    /// Upstream: `limits.zig:133  test "the offline search: one build when
    /// 1024 equals plain, every count when none does"`.
    #[test]
    fn the_offline_search_stops_at_the_first_equal() {
        let all: Vec<u32> = (1..=32).map(|i| 32 * i).collect();
        let mut asked: u32 = 0;
        let mut probe = |threads: u32| {
            asked += 1;
            all.contains(&threads)
        };
        assert_eq!(plain_limit(&mut probe), 1024);
        assert_eq!(asked, 1);
        asked = 0;
        let mut probe = |_: u32| {
            asked += 1;
            false
        };
        assert_eq!(plain_limit(&mut probe), 0);
        assert_eq!(asked, 32);
    }

    /// Upstream: `limits.zig:252  test "a launch inside every family passes;
    /// each planted excess is named"`.
    #[test]
    fn a_launch_inside_every_family_passes_and_each_planted_excess_is_named() {
        let mut out = String::new();
        let ok = MetalLaunch {
            name: "ok",
            threads: 1024,
            tg_memory: 256,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        };
        for f in APPLE {
            assert_eq!(metal(&ok, &f, &mut out), 0);
        }
        let big = MetalLaunch {
            name: "big",
            threads: 256,
            tg_memory: 36 * 1024,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        };
        for f in APPLE {
            assert_eq!(metal(&big, &f, &mut out), 1);
        }
        let set = MetalLaunch {
            name: "set",
            threads: 64,
            tg_memory: 24 * 1024,
            dynamic: 10 * 1024,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        };
        for f in APPLE {
            assert_eq!(metal(&set, &f, &mut out), 1);
        }
        let heavy = MetalLaunch {
            name: "heavy",
            threads: 1024,
            tg_memory: 0,
            m1: 448,
            m2: 640,
            ..MetalLaunch::default()
        };
        assert_eq!(metal(&heavy, &APPLE[0], &mut out), 1);
        assert_eq!(metal(&heavy, &APPLE[2], &mut out), 0);
        let kept = MetalLaunch {
            reserved: 1024,
            ..heavy
        };
        assert_eq!(metal(&kept, &APPLE[0], &mut out), 0);
        let unknown = MetalLaunch {
            name: "unknown",
            threads: 64,
            tg_memory: 0,
            ..MetalLaunch::default()
        };
        assert_eq!(metal(&unknown, &APPLE[1], &mut out), 1);
        let tensor_op = MetalLaunch {
            name: "tensor op",
            threads: 128,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        };
        assert_eq!(metal(&tensor_op, &APPLE[0], &mut out), 0);
        let wide_op = MetalLaunch {
            threads: 512,
            ..tensor_op
        };
        assert_eq!(metal(&wide_op, &APPLE[0], &mut out), 1);
        // air-tt refuses it: unmeasured on M1/M2, not shown to fit.
        let wide_unmeasured = MetalLaunch {
            unbuildable: true,
            ..wide_op
        };
        for f in &APPLE[0..2] {
            assert_eq!(metal(&wide_unmeasured, f, &mut out), 0);
        }
        // Still held to the family's absolute limit.
        let wide_unmeasured = MetalLaunch {
            threads: 2048,
            ..wide_unmeasured
        };
        assert_eq!(metal(&wide_unmeasured, &APPLE[0], &mut out), 1);
    }

    /// Upstream: `limits.zig:291  test "CUDA: registers by warp, launch
    /// bounds, shared bytes and clusters per SM"`.
    #[test]
    fn cuda_registers_bounds_shared_bytes_and_clusters() {
        let mut out = String::new();
        assert_eq!(block_regs(64, 1024), 65536);
        // 13 registers round up to 16 a thread.
        assert_eq!(block_regs(13, 128), 512 * 4);
        let l = CudaLaunch {
            name: "k",
            symbol: "k",
            image: "k",
            threads: 256,
            dynamic: 40 * 1024,
            ..CudaLaunch::default()
        };
        let sm80 = target(80).expect("sm_80");
        let sm86 = target(86).expect("sm_86");
        assert_eq!(
            cuda(
                &l,
                &Usage {
                    regs: 64,
                    bound: 256,
                    ..Usage::default()
                },
                &sm86,
                &mut out
            ),
            0
        );
        assert_eq!(
            cuda(
                &l,
                &Usage {
                    regs: 64,
                    static_: 16 * 1024,
                    bound: 256,
                    ..Usage::default()
                },
                &sm86,
                &mut out
            ),
            1
        );
        let big = CudaLaunch {
            dynamic: 120 * 1024,
            opt_in: true,
            ..l
        };
        assert_eq!(
            cuda(
                &big,
                &Usage {
                    regs: 64,
                    bound: 256,
                    ..Usage::default()
                },
                &sm80,
                &mut out
            ),
            0
        );
        assert_eq!(
            cuda(
                &big,
                &Usage {
                    regs: 64,
                    bound: 256,
                    ..Usage::default()
                },
                &sm86,
                &mut out
            ),
            1
        );
        let wide = CudaLaunch { threads: 1024, ..l };
        assert_eq!(
            cuda(
                &wide,
                &Usage {
                    regs: 72,
                    bound: 256,
                    ..Usage::default()
                },
                &target(121).expect("sm_121"),
                &mut out
            ),
            2
        );
        let cl = CudaLaunch { cluster: 4, ..l };
        assert_eq!(
            cuda(
                &cl,
                &Usage {
                    regs: 32,
                    ..Usage::default()
                },
                &target(89).expect("sm_89"),
                &mut out
            ),
            1
        );
        assert_eq!(
            cuda(
                &cl,
                &Usage {
                    regs: 32,
                    ..Usage::default()
                },
                &sm80,
                &mut out
            ),
            1
        );
        assert_eq!(
            cuda(
                &cl,
                &Usage {
                    regs: 32,
                    ..Usage::default()
                },
                &target(120).expect("sm_120"),
                &mut out
            ),
            0
        );
        let cl = CudaLaunch { min_sm: 90, ..cl };
        assert_eq!(
            cuda(
                &cl,
                &Usage {
                    regs: 32,
                    ..Usage::default()
                },
                &sm80,
                &mut out
            ),
            0
        );
        assert_eq!(target(75), None);
        assert_eq!(target(110).expect("sm_110").smem_optin, 227 * 1024);
        let thor_shared = CudaLaunch {
            dynamic: 48 * 1024,
            ..l
        };
        assert_eq!(
            cuda(
                &thor_shared,
                &Usage {
                    regs: 64,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                &target(110).expect("sm_110"),
                &mut out
            ),
            1
        );
        let thor_shared = CudaLaunch {
            opt_in: true,
            ..thor_shared
        };
        assert_eq!(
            cuda(
                &thor_shared,
                &Usage {
                    regs: 64,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                &target(110).expect("sm_110"),
                &mut out
            ),
            0
        );
        assert_eq!(SMS.len(), 5);
        for (recorded, sm) in SMS.iter().zip([80u32, 86, 89, 120, 121]) {
            assert_eq!(recorded.sm, sm);
        }
    }

    /// Upstream: `limits.zig:325  test "HIP: bounds, wave size, VGPRs a SIMD
    /// and LDS per chip"`.
    #[test]
    fn hip_bounds_wave_vgprs_and_lds() {
        let mut out = String::new();
        let l = HipLaunch {
            name: "k",
            symbol: "k",
            image: "ops",
            threads: 1024,
            ..HipLaunch::default()
        };
        // 32 waves, 8 a SIMD.
        assert_eq!(simd_vgprs(128, 1024, &RDNA[0]), 1024);
        // 183 rounds up to 192.
        assert_eq!(simd_vgprs(183, 1024, &RDNA[1]), 1536);
        for t in RDNA {
            assert_eq!(
                hip(
                    &l,
                    &HipUsage {
                        vgprs: 128,
                        ..HipUsage::default()
                    },
                    &t,
                    &mut out
                ),
                0
            );
        }
        assert_eq!(
            hip(
                &l,
                &HipUsage {
                    vgprs: 183,
                    ..HipUsage::default()
                },
                &RDNA[0],
                &mut out
            ),
            1
        );
        assert_eq!(
            hip(
                &l,
                &HipUsage {
                    vgprs: 183,
                    ..HipUsage::default()
                },
                &RDNA[3],
                &mut out
            ),
            0
        );
        assert_eq!(
            hip(
                &l,
                &HipUsage {
                    vgprs: 64,
                    bound: 256,
                    ..HipUsage::default()
                },
                &RDNA[1],
                &mut out
            ),
            1
        );
        assert_eq!(
            hip(
                &l,
                &HipUsage {
                    vgprs: 64,
                    wave: 64,
                    ..HipUsage::default()
                },
                &RDNA[2],
                &mut out
            ),
            1
        );
        let big = HipLaunch {
            threads: 256,
            dynamic: 32 * 1024,
            ..l
        };
        assert_eq!(
            hip(
                &big,
                &HipUsage {
                    vgprs: 32,
                    lds: 40 * 1024,
                    ..HipUsage::default()
                },
                &RDNA[0],
                &mut out
            ),
            1
        );
        assert_eq!(
            hip(
                &big,
                &HipUsage {
                    vgprs: 32,
                    lds: 32 * 1024,
                    ..HipUsage::default()
                },
                &RDNA[0],
                &mut out
            ),
            0
        );
    }
}
