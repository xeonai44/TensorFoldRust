//! Unwired helper: layer-budget calculator partitioning model memory across
//! GPU, host RAM, and optional SSD budgets.
//!
//! Port of `zig/src/core/hybrid_offload.zig` (195 lines).

/// Where the model's layers live.
///
/// Upstream: `hybrid_offload.zig:4  pub const OffloadMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadMode {
    FullGpu,
    HybridGpuCpu,
    HybridGpuCpuSsd,
    CpuOnly,
}

impl OffloadMode {
    /// The name the JSON record uses (upstream `@tagName`).
    pub fn name(self) -> &'static str {
        match self {
            OffloadMode::FullGpu => "full_gpu",
            OffloadMode::HybridGpuCpu => "hybrid_gpu_cpu",
            OffloadMode::HybridGpuCpuSsd => "hybrid_gpu_cpu_ssd",
            OffloadMode::CpuOnly => "cpu_only",
        }
    }
}

/// The model's memory shape.
///
/// Upstream: `hybrid_offload.zig:6  pub const ModelMemorySpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelMemorySpec {
    pub num_layers: u32,
    pub bytes_per_layer: u64,
    pub embedding_and_head_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_scratch_bytes: u64,
    pub cold_moe_expert_bytes: u64,
}

impl Default for ModelMemorySpec {
    /// Upstream's field defaults; the four required fields start at zero.
    fn default() -> ModelMemorySpec {
        ModelMemorySpec {
            num_layers: 0,
            bytes_per_layer: 0,
            embedding_and_head_bytes: 0,
            kv_cache_bytes: 0,
            activation_scratch_bytes: 512 * 1024 * 1024,
            cold_moe_expert_bytes: 0,
        }
    }
}

/// The machine's memory shape.
///
/// Upstream: `hybrid_offload.zig:15  pub const MachineMemorySpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineMemorySpec {
    pub vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub ssd_cache_bytes: u64,
    pub unified_memory: bool,
    pub vram_reserve_pct: u8,
    pub ram_reserve_pct: u8,
    pub gpu_layers_override: Option<u32>,
}

impl Default for MachineMemorySpec {
    /// Upstream's field defaults; the two required fields start at zero.
    fn default() -> MachineMemorySpec {
        MachineMemorySpec {
            vram_bytes: 0,
            host_ram_bytes: 0,
            ssd_cache_bytes: 0,
            unified_memory: false,
            vram_reserve_pct: 12,
            ram_reserve_pct: 20,
            gpu_layers_override: None,
        }
    }
}

/// The computed placement.
///
/// Upstream: `hybrid_offload.zig:25  pub const OffloadPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffloadPlan {
    pub mode: OffloadMode,
    pub gpu_layers: u32,
    pub cpu_ram_layers: u32,
    pub ssd_streamed_layers: u32,
    pub gpu_bytes_used: u64,
    pub ram_bytes_used: u64,
    pub ssd_bytes_used: u64,
    pub fits: bool,
}

/// Computes a layer placement budget across VRAM, host RAM, and optional SSD
/// without overcommitting overhead.
///
/// Upstream: `hybrid_offload.zig:37  pub fn plan`.
pub fn plan(model: ModelMemorySpec, hw: MachineMemorySpec) -> OffloadPlan {
    let usable_vram = usable_bytes(hw.vram_bytes, hw.vram_reserve_pct);
    let usable_ram = usable_bytes(hw.host_ram_bytes, hw.ram_reserve_pct);
    let shared_overhead =
        model.embedding_and_head_bytes + model.kv_cache_bytes + model.activation_scratch_bytes;

    if hw.vram_bytes == 0 || hw.gpu_layers_override == Some(0) {
        return plan_cpu_only(model, usable_ram, hw.ssd_cache_bytes);
    }

    let mut max_gpu_layers: u32 = 0;
    let mut gpu_base: u64 = 0;
    let mut overhead_on_gpu = false;
    if usable_vram >= shared_overhead {
        overhead_on_gpu = true;
        gpu_base = shared_overhead;
        let avail_for_layers = usable_vram - shared_overhead;
        max_gpu_layers = match avail_for_layers.checked_div(model.bytes_per_layer) {
            Some(n) => u64::from(model.num_layers).min(n) as u32,
            None => model.num_layers,
        };
    } else if usable_vram >= model.activation_scratch_bytes {
        gpu_base = model.activation_scratch_bytes;
        let avail = usable_vram - model.activation_scratch_bytes;
        max_gpu_layers = match avail.checked_div(model.bytes_per_layer) {
            Some(n) => u64::from(model.num_layers).min(n) as u32,
            None => model.num_layers,
        };
    }

    let gpu_layers = match hw.gpu_layers_override {
        Some(ov) => ov.min(max_gpu_layers),
        None => max_gpu_layers,
    };
    let gpu_used = gpu_base + u64::from(gpu_layers) * model.bytes_per_layer;
    let remaining = model.num_layers - gpu_layers;

    if overhead_on_gpu
        && remaining == 0
        && model.cold_moe_expert_bytes == 0
        && gpu_used <= usable_vram
    {
        return OffloadPlan {
            mode: OffloadMode::FullGpu,
            gpu_layers,
            cpu_ram_layers: 0,
            ssd_streamed_layers: 0,
            gpu_bytes_used: gpu_used,
            ram_bytes_used: 0,
            ssd_bytes_used: 0,
            fits: true,
        };
    }

    let ram_overhead = shared_overhead - gpu_base;
    let effective_ram = if hw.unified_memory {
        usable_ram.saturating_sub(gpu_used)
    } else {
        usable_ram
    };
    let mut cpu_layers: u32 = 0;
    let mut ram_used: u64 = ram_overhead;
    if effective_ram >= ram_overhead {
        let avail_ram = effective_ram - ram_overhead;
        cpu_layers = match avail_ram.checked_div(model.bytes_per_layer) {
            Some(n) => u64::from(remaining).min(n) as u32,
            None => remaining,
        };
        ram_used += u64::from(cpu_layers) * model.bytes_per_layer;
    }

    let ssd_layers = remaining - cpu_layers;
    let ssd_needed = u64::from(ssd_layers) * model.bytes_per_layer + model.cold_moe_expert_bytes;
    let fits = gpu_used <= usable_vram
        && ram_overhead <= effective_ram
        && ram_used <= effective_ram
        && ssd_needed <= hw.ssd_cache_bytes;
    let mode = if gpu_layers == 0 {
        OffloadMode::CpuOnly
    } else if ssd_needed > 0 {
        OffloadMode::HybridGpuCpuSsd
    } else {
        OffloadMode::HybridGpuCpu
    };

    OffloadPlan {
        mode,
        gpu_layers,
        cpu_ram_layers: cpu_layers,
        ssd_streamed_layers: ssd_layers,
        gpu_bytes_used: gpu_used,
        ram_bytes_used: ram_used,
        ssd_bytes_used: ssd_needed,
        fits,
    }
}

fn plan_cpu_only(model: ModelMemorySpec, usable_ram: u64, ssd_cache: u64) -> OffloadPlan {
    let overhead =
        model.embedding_and_head_bytes + model.kv_cache_bytes + model.activation_scratch_bytes;
    let mut ram_layers: u32 = 0;
    let mut ram_used: u64 = overhead;
    if usable_ram >= overhead {
        let avail = usable_ram - overhead;
        ram_layers = match avail.checked_div(model.bytes_per_layer) {
            Some(n) => u64::from(model.num_layers).min(n) as u32,
            None => model.num_layers,
        };
        ram_used += u64::from(ram_layers) * model.bytes_per_layer;
    }
    let ssd_layers = model.num_layers - ram_layers;
    let ssd_used = u64::from(ssd_layers) * model.bytes_per_layer + model.cold_moe_expert_bytes;
    OffloadPlan {
        mode: OffloadMode::CpuOnly,
        gpu_layers: 0,
        cpu_ram_layers: ram_layers,
        ssd_streamed_layers: ssd_layers,
        gpu_bytes_used: 0,
        ram_bytes_used: ram_used,
        ssd_bytes_used: ssd_used,
        fits: ram_used <= usable_ram && ssd_used <= ssd_cache,
    }
}

fn usable_bytes(total: u64, reserve_pct: u8) -> u64 {
    let keep: u64 = 100 - u64::from(reserve_pct.min(90));
    (total / 100) * keep
}

/// The plan as compact JSON for diagnostic reporting (upstream writes into a
/// caller buffer; the port returns owned text).
///
/// Upstream: `hybrid_offload.zig:138  pub fn formatJson`.
pub fn format_json(p: OffloadPlan) -> String {
    format!(
        "{{\"mode\":\"{}\",\"gpu_layers\":{},\"cpu_ram_layers\":{},\"ssd_streamed_layers\":{},\"gpu_bytes_used\":{},\"ram_bytes_used\":{},\"ssd_bytes_used\":{},\"fits\":{}}}",
        p.mode.name(),
        p.gpu_layers,
        p.cpu_ram_layers,
        p.ssd_streamed_layers,
        p.gpu_bytes_used,
        p.ram_bytes_used,
        p.ssd_bytes_used,
        p.fits
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    /// Mirrors hybrid_offload.zig:146: reject fallback overcommit when
    /// embeddings and KV fit neither GPU nor host RAM.
    #[test]
    fn fallback_overcommit_is_rejected() {
        let heavy_overhead = ModelMemorySpec {
            num_layers: 4,
            bytes_per_layer: 256 * MIB,
            embedding_and_head_bytes: 6 * GIB,
            kv_cache_bytes: 6 * GIB,
            activation_scratch_bytes: 512 * MIB,
            ..ModelMemorySpec::default()
        };
        let too_small = plan(
            heavy_overhead,
            MachineMemorySpec {
                vram_bytes: 4 * GIB,
                host_ram_bytes: 8 * GIB,
                ..MachineMemorySpec::default()
            },
        );
        assert!(!too_small.fits);
        assert_ne!(too_small.mode, OffloadMode::FullGpu);

        let ample_ram = plan(
            heavy_overhead,
            MachineMemorySpec {
                vram_bytes: 4 * GIB,
                host_ram_bytes: 32 * GIB,
                ..MachineMemorySpec::default()
            },
        );
        assert!(ample_ram.fits);
        assert_eq!(ample_ram.mode, OffloadMode::HybridGpuCpu);
        assert_eq!(ample_ram.gpu_layers, 4);
        assert!(ample_ram.ram_bytes_used >= 12 * GIB);
    }

    /// Mirrors hybrid_offload.zig:168: partition synthetic layer budgets
    /// across GPU, CPU RAM, and unified memory.
    #[test]
    fn layer_budgets_partition_across_gpu_ram_and_unified_memory() {
        let synthetic = ModelMemorySpec {
            num_layers: 32,
            bytes_per_layer: 256 * MIB,
            embedding_and_head_bytes: GIB,
            kv_cache_bytes: GIB,
            activation_scratch_bytes: 512 * MIB,
            ..ModelMemorySpec::default()
        };
        let split = plan(
            synthetic,
            MachineMemorySpec {
                vram_bytes: 8 * GIB,
                host_ram_bytes: 32 * GIB,
                ..MachineMemorySpec::default()
            },
        );
        assert_eq!(split.mode, OffloadMode::HybridGpuCpu);
        assert!(split.gpu_layers > 0 && split.cpu_ram_layers > 0);
        assert_eq!(split.gpu_layers + split.cpu_ram_layers, 32);
        assert!(split.fits);

        let cpu_only = plan(
            synthetic,
            MachineMemorySpec {
                vram_bytes: 0,
                host_ram_bytes: 32 * GIB,
                ..MachineMemorySpec::default()
            },
        );
        assert_eq!(cpu_only.mode, OffloadMode::CpuOnly);
        assert_eq!(cpu_only.gpu_layers, 0);
        assert_eq!(cpu_only.cpu_ram_layers, 32);
        assert!(cpu_only.fits);

        let full = plan(
            synthetic,
            MachineMemorySpec {
                vram_bytes: 32 * GIB,
                host_ram_bytes: 32 * GIB,
                unified_memory: true,
                ..MachineMemorySpec::default()
            },
        );
        assert_eq!(full.mode, OffloadMode::FullGpu);
        assert_eq!(full.gpu_layers, 32);
        assert!(full.fits);
    }

    /// Upstream has no walk; the port pins the compact record's exact text.
    #[test]
    fn the_json_record_is_compact_and_named() {
        let p = OffloadPlan {
            mode: OffloadMode::CpuOnly,
            gpu_layers: 0,
            cpu_ram_layers: 2,
            ssd_streamed_layers: 1,
            gpu_bytes_used: 0,
            ram_bytes_used: 10,
            ssd_bytes_used: 20,
            fits: true,
        };
        assert_eq!(
            format_json(p),
            "{\"mode\":\"cpu_only\",\"gpu_layers\":0,\"cpu_ram_layers\":2,\"ssd_streamed_layers\":1,\"gpu_bytes_used\":0,\"ram_bytes_used\":10,\"ssd_bytes_used\":20,\"fits\":true}"
        );
    }
}
