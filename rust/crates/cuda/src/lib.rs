//! TensorFold's CUDA runtime: the driver, cuBLASLt and NCCL through
//! dlopen, our kernels and Triton's, no Python.
//!
//! Port of `zig/src/cuda/root.zig` (42 lines).

#![allow(non_snake_case)]
pub mod abi;
pub mod context_health;
pub mod mxfp8;
pub mod rank_scatter;
pub mod relay_plan;
pub mod affine4_host;
pub mod experts_tile;
pub mod experts_waves;
pub mod loop_sig;
pub mod loop_ref;
pub mod myelin_launch;
pub mod rope;
pub mod schedule;
pub mod cuda_dense_recipe;
pub mod cuda_dense_pages;
pub mod cuda_dense_images;
pub mod sm120_test_override;
pub mod aot;
pub mod aot_host;
pub mod aot_identity;
pub mod aot_pdl;
pub mod carveout;
pub mod carveout_lend;
pub mod close_or_exit;
pub mod context;
pub mod copy_source_budget;
pub mod copy_source_sync;
pub mod cublaslt;
pub mod driver;
pub mod driver_host;
pub mod exl3;
pub mod exl3_block_dense;
pub mod exl3_block_exl3;
pub mod exl3_block_lin2;
pub mod exl3_block_x3gm;
pub mod exl3_candidate;
pub mod exl3_midm;
pub mod exl3_upload;
pub mod experts3;
pub mod experts_host;
pub mod experts_prompt_layout;
pub mod fp64_probe_config;
pub mod fp8;
pub mod gpu_builds;
pub mod graph;
pub mod graph_cache;
pub mod graph_registry;
pub mod grouped;
pub mod int4;
pub mod kernels;
pub mod load_gpu;
pub mod launch;
pub mod kept;
pub mod memory;
pub mod modelopt;
pub mod mhc_sig;
pub mod mhc_ref;
pub mod module;
pub mod nvfp4;
pub mod nccl;
pub mod p2p_cuda;
pub mod p2p_nccl_log;
pub mod p2p_nvml;
pub mod p2p_probe;
pub mod p2p_report;
pub mod prefill_ledger;
pub mod priority_copies;
pub mod qlinear;
pub mod qmmf;
pub mod qmmf_group;
pub mod qmmf_part_bytes;
pub mod qmmf_half;
pub mod roce_pair_rule;
pub mod segments;
pub mod startup_log;
pub mod startup_watch;
pub mod stream;
pub mod tfq3;
pub mod tfq3_format;
pub mod tfq3_tp;
pub mod tfq4_host;
pub mod tfq5;
pub mod tfq5_moe;
pub mod tfq6;
pub mod tfq6_moe;
pub mod topk_rows;
pub mod tp_watch;
pub mod triton;

pub use context::Context;
pub use carveout::Carveout;
pub use carveout::CarveoutError;
pub use driver::{Driver, Error};
pub use graph::{begin_capture, capture_status, end_capture, Exec, Graph, Node};
pub use launch::{launch, Args, Config};
pub use memory::{usage, DeviceBuffer, HostBuffer, Shared, Usage};
pub use module::{Function, Module};
pub use stream::{Event, Stream};
pub use triton::{Kernel, Meta, Scratch};

// Dim3 is the ABI's own (launch re-exports it)
pub use abi::Dim3;

#[cfg(test)]
mod exl3_dense_walks;
#[cfg(test)]
mod tfq3_host_walks;
