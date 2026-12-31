//! Host pieces of Ripple's CUDA weights: the NVFP4 shape gate, fused q/k/g row
//! width, device byte accounting and the bf16 sigmoid blend.
//!
//! Port of the host parts of `zig/src/families/ricursive/cuda_weights.zig`
//! (`small_align` `:15`, `gate` `:18`, `qkgWidth` `:29`, `deviceBytes` `:126`,
//! `smallLayerBytes` `:134`, `blendOf` `:198`; inline walks `:296`, `:310`,
//! `:316`, `:322`). Tensor mapping/loading and device packing need a
//! checkpoint/driver and are not part of this slice (the checkpoint `map` walk
//! `:413` is omitted with them).

use crate::config::{Config, HEAD_DIM};

/// Bytes a small tensor's device copy starts on: tf_rc_add_norm reads 16-byte
/// chunks.
///
/// Upstream: `cuda_weights.zig:15  const small_align`.
pub const SMALL_ALIGN: usize = 256;

/// qmmf's K group: inputs a kernel stage reads.
///
/// Upstream: `cuda/qmmf.zig:14  pub const group`.
pub const QMMF_GROUP: usize = 64;

/// Refusal from [`gate`].
///
/// Upstream: `cuda_weights.zig:18  error{RicursiveCudaNeedsNvfp4, UnsupportedRicursiveCudaShape}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RicursiveCudaNeedsNvfp4,
    UnsupportedRicursiveCudaShape,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::RicursiveCudaNeedsNvfp4 => "RicursiveCudaNeedsNvfp4",
            Error::UnsupportedRicursiveCudaShape => "UnsupportedRicursiveCudaShape",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// What CUDA serves: the NVFP4 release's MLPs, and shapes the kernels and
/// packers take.
///
/// Upstream: `cuda_weights.zig:18  pub fn gate`.
///
/// # Errors
/// [`Error::RicursiveCudaNeedsNvfp4`] for a non-NVFP4 checkpoint, or
/// [`Error::UnsupportedRicursiveCudaShape`] for a shape outside the kernels.
pub fn gate(c: &Config) -> Result<(), Error> {
    if !c.fp4_mlp {
        return Err(Error::RicursiveCudaNeedsNvfp4);
    }
    let g = c.group();
    // tf_window_decode_tc holds a key head's queries in one tile (at most 16); the prompt kernel pairs them
    if g % crate::cuda_attn::HEADS_A_BLOCK != 0 || g > 16 {
        return Err(Error::UnsupportedRicursiveCudaShape);
    }
    if c.hidden % 8 != 0 || c.hidden > crate::cuda_kernels::MOST_WIDTH {
        return Err(Error::UnsupportedRicursiveCudaShape);
    }
    // packBf16 and packWords take k in whole 64s; every output a whole number of 128-row blocks (no padding)
    for k in [c.hidden, c.query_width(), c.intermediate] {
        if k % QMMF_GROUP != 0 {
            return Err(Error::UnsupportedRicursiveCudaShape);
        }
    }
    for n in [
        c.query_width(),
        c.kv_width(),
        c.hidden,
        c.intermediate,
        c.vocab,
    ] {
        if n % 128 != 0 {
            return Err(Error::UnsupportedRicursiveCudaShape);
        }
    }
    Ok(())
}

/// The fused projection's rows: q, then k, then g; v stays apart (its input
/// is the value-residual blend).
///
/// Upstream: `cuda_weights.zig:29  pub fn qkgWidth`.
#[must_use]
pub fn qkg_width(c: &Config) -> usize {
    2 * c.query_width() + c.kv_width()
}

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// A layer's norm weights, each at its own 256-byte boundary.
///
/// Upstream: `cuda_weights.zig:134  fn smallLayerBytes`.
fn small_layer_bytes(c: &Config) -> usize {
    4 * align_up(c.hidden * 2, SMALL_ALIGN) + 2 * align_up(HEAD_DIM * 2, SMALL_ALIGN)
}

/// Device bytes `deviceBytes` counts beside the small tensors: every
/// projection, the table and the head.
///
/// Upstream: `cuda_weights.zig:126  pub fn deviceBytes`.
#[must_use]
pub fn device_bytes(c: &Config) -> usize {
    let h = c.hidden;
    let fp4 = c.intermediate * h / 2 + c.intermediate * h / 16; // words and scale tiles (no padding: gate)
    let per_layer = (qkg_width(c) + c.kv_width()) * h * 2
        + h * c.query_width() * 2
        + 3 * fp4
        + small_layer_bytes(c);
    2 * c.vocab * h * 2 + c.layers * per_layer + align_up(h * 2, SMALL_ALIGN)
}

/// torch's bf16 sigmoid of a bf16 scalar: fp32 1 / (1 + exp(-x)) to bf16,
/// nearest even (the same helper Metal's `weights.zig` carries).
///
/// Upstream: `cuda_weights.zig:198  pub fn blendOf`.
pub use crate::config::blend_of;

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's config (the fixture), as its NVFP4 quantization_config
    /// sets it.
    fn release() -> Config {
        let mut c = crate::config::parse(crate::config::FIXTURE).unwrap();
        c.fp4_mlp = true;
        c
    }

    /// Mirrors `cuda_weights.zig:296` — ricursive cuda gate: the NVFP4 release
    /// passes, the BF16 checkpoint and unbuilt shapes are refused.
    #[test]
    fn ricursive_cuda_gate_accepts_the_nvfp4_release_and_refuses_bad_shapes() {
        let mut c = release();
        assert_eq!(gate(&c), Ok(()));
        assert_eq!(qkg_width(&c), 21_504);
        c.fp4_mlp = false;
        assert_eq!(gate(&c), Err(Error::RicursiveCudaNeedsNvfp4));
        c = release();
        // group 5: the prompt kernel pairs query heads
        c.kv_heads = 16;
        assert_eq!(gate(&c), Err(Error::UnsupportedRicursiveCudaShape));
        c = release();
        // past tf_rc_add_norm's 8,192
        c.hidden = 10_240;
        assert_eq!(gate(&c), Err(Error::UnsupportedRicursiveCudaShape));
    }

    /// Mirrors `cuda_weights.zig:310` — ricursive cuda weights: the release's
    /// device bytes, about 57 GB, the planned 53.3 GiB.
    #[test]
    fn ricursive_cuda_weights_device_bytes_match_the_release() {
        let c = release();
        let b = device_bytes(&c);
        assert!(b > 57_000_000_000 && b < 57_400_000_000, "device bytes {b}");
    }

    /// Mirrors `cuda_weights.zig:316` — ricursive cuda blendOf: torch's bf16
    /// sigmoid.
    #[test]
    fn ricursive_cuda_blend_of_is_torchs_bf16_sigmoid() {
        assert_eq!(blend_of(0x0000), 0.5);
        assert_eq!(blend_of(0x3f80), 0.73046875);
        assert_eq!(blend_of(0xbf80), 0.26953125);
    }

    /// Mirrors `cuda_weights.zig:322` — ricursive cuda fused q, k and g: one
    /// packing of the rows equals each part packed in its place.
    #[test]
    fn ricursive_cuda_fused_q_k_and_g_one_packing_equals_each_part_in_its_place() {
        let k = 128usize;
        let ns = [256usize, 128, 256];
        let total: usize = ns.iter().sum();
        let src: Vec<u16> = (0..total * k)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761) as u16)
            .collect();
        let mut whole = vec![0u16; total * k];
        tensorfold_cuda::qmmf::pack_bf16(&mut whole, &src, total, k);
        let mut at = 0usize;
        let mut part = vec![0u16; 256 * k];
        for n in ns {
            tensorfold_cuda::qmmf::pack_bf16(&mut part[..n * k], &src[at..at + n * k], n, k);
            assert_eq!(whole[at..at + n * k], part[..n * k], "part at {at}");
            at += n * k;
        }
    }
}
