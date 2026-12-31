//! HIP/ROCm host pieces (port of `zig/src/hip`).

pub mod agree;
pub mod args;
pub mod attention_aotriton;
pub mod blas;
pub mod blas_fixed;
pub mod caps;
pub mod code_object;
pub mod collective;
pub mod convolution;
pub mod moe_nemotron;
pub mod serve_protocol;
pub mod startup;
pub mod stream_pick;
pub mod stream_layout;
pub mod stream_variant;
pub mod graph_cache;
pub mod launches;
pub mod comm;
pub mod policy;
pub mod tuning;
pub mod registry;
pub mod matrix_item;
pub mod matrix_rows;
pub mod affine;
pub mod moe;
pub mod mlx_entries;
