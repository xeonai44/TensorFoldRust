//! Quantization helpers shared by the families.
//!
//! Port of `zig/src/core/quant/` as its modules land.

pub mod aggregate;
pub mod bf16;
pub mod convert;
pub mod dense;
pub mod experts;
pub mod fp8;
pub mod gptq;
pub mod keys;
pub mod mlx_affine;
pub mod mlx_dequant;
pub mod mlx_geometry;
pub mod mlx_widths;
pub mod nvfp4;
pub mod slice;
pub mod types;
pub mod widen;

#[cfg(test)]
mod exact_test;
#[cfg(test)]
mod fp8_block_test;
#[cfg(test)]
mod mlx_affine_test;
#[cfg(test)]
mod mlx_checkpoint_test;
#[cfg(test)]
mod mlx_geometry_test;
