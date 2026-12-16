//! Nemotron's SSD steps on gemm_nax's f32 kernels, as prefill_mixers.mamba
//! launches them through prefill_launch.gemm.
//!
//! Port of `zig/src/core/contract/nemotron_ssd_records.zig` (15 lines).
//! Upstream builds the five launches in a comptime loop over the tag strings;
//! the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

/// y = sur x dtx and the state dd^T x bh^T by whole blocks; tensor-op kernels
/// whose source reserves 256 threads.
pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_n_n_n_n_n_64_128_256_2_4_float_float_int32_t_float",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_n_n_t_n_n_64_128_256_2_4_float_float_int32_t_float",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_n_n_t_n_t_64_128_256_2_4_float_float_int32_t_float",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_t_t_t_t_n_64_128_256_2_4_float_float_int32_t_float",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_t_t_t_t_t_64_128_256_2_4_float_float_int32_t_float",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn nematrons_ssd_gemm_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
