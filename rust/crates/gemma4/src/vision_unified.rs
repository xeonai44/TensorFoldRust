//! Gemma 4 12B's image embedder host planning: the pinned shape, tensor
//! shapes, grid admission and scratch layout.
//!
//! Port of `zig/src/families/gemma4/vision_unified.zig` (216 lines) — the host
//! side. The Metal pipelines, buffers and encode dispatch stay device-bound
//! gaps.

use crate::image;
use crate::vision::{DType, TensorInfo};
use crate::widths::Width;

/// `mm_embed_dim` and `output_proj_dims` (vision_unified.zig:14).
pub const WIDTH: usize = 3840;
/// `mm_posemb_size`: each axis's rows (vision_unified.zig:15).
pub const TABLE_ROWS: usize = 1120;
/// `nn.LayerNorm`'s default (vision_unified.zig:16).
pub const LN_EPS: f32 = 1e-5;
/// (vision_unified.zig:17).
pub const RMS_EPS: f32 = 1e-6;

/// The checkpoint tensor prefixes the embedder packs (vision_unified.zig:30).
pub const PREFIXES: [&str; 2] = ["vision_embedder.", "embed_vision."];
/// The tensor whose presence marks the embedder (vision_unified.zig:35).
pub const PRESENT_TENSOR: &str = "vision_embedder.patch_dense.weight";

/// Why the embedder planning refused (`vision_unified.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedGemmaVisionTensor,
    GemmaImageGrid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedGemmaVisionTensor => "UnexpectedGemmaVisionTensor",
            Error::GemmaImageGrid => "GemmaImageGrid",
        })
    }
}

impl std::error::Error for Error {}

/// Whether the checkpoint has the embedder (vision_unified.zig:34 `present`).
#[must_use]
pub fn present(names: &[&str]) -> bool {
    names.contains(&PRESENT_TENSOR)
}

/// The merged patches' grid admission and row count: `gh` and `gw` count
/// 16-px patches, divisible by the 3x3 pooling, at most the image budget,
/// within the position table, with `pixels` `[T, merged_width]`
/// (vision_unified.zig:161 `encode`'s checks).
///
/// # Errors
/// [`Error::GemmaImageGrid`] for any refused grid or pixel length.
pub fn encode_rows(gh: u32, gw: u32, pixels_len: usize) -> Result<u32, Error> {
    if gh == 0
        || gw == 0
        || gh % image::POOL != 0
        || gw % image::POOL != 0
    {
        return Err(Error::GemmaImageGrid);
    }
    let t: u32 = gh * gw / (image::POOL * image::POOL);
    if t > image::MAX_BUDGET || pixels_len != t as usize * image::MERGED_WIDTH as usize {
        return Err(Error::GemmaImageGrid);
    }
    if gw / image::POOL > TABLE_ROWS as u32 || gh / image::POOL > TABLE_ROWS as u32 {
        return Err(Error::GemmaImageGrid);
    }
    Ok(t)
}

/// A bf16 tensor's expected element count: `name` is `bf16[count]`
/// (vision_unified.zig:91 `t.get`).
///
/// # Errors
/// [`Error::UnexpectedGemmaVisionTensor`] for another dtype or count.
pub fn bf16_count(t: &TensorInfo, count: usize) -> Result<(), Error> {
    if t.dtype != DType::Bf16 || t.count() != count || t.bytes != count * 2 {
        return Err(Error::UnexpectedGemmaVisionTensor);
    }
    Ok(())
}

/// The projection as the quantized `embed_vision.embedding_projection`
/// carries it: words `u32 [out_hidden, 3840 * bits / 32]`, scales and biases
/// `bf16 [out_hidden, 3840 / group]` (vision_unified.zig:112 `load`).
#[must_use]
pub fn projection_fits(
    w: &TensorInfo,
    s: &TensorInfo,
    b: &TensorInfo,
    q: Width,
    out_hidden: usize,
) -> bool {
    let words = WIDTH * q.bits as usize / 32;
    if q.group == 0 {
        return false;
    }
    let groups = WIDTH / q.group as usize;
    if w.dtype != DType::U32
        || w.rank != 2
        || w.shape[0] != out_hidden
        || w.shape[1] != words
        || w.count() != out_hidden * words
        || w.bytes != out_hidden * words * 4
    {
        return false;
    }
    for t in [s, b] {
        if t.dtype != DType::Bf16
            || t.rank != 2
            || t.shape[0] != out_hidden
            || t.shape[1] != groups
            || t.count() != out_hidden * groups
            || t.bytes != out_hidden * groups * 2
        {
            return false;
        }
    }
    true
}

/// The four scratch bands (a, b, c, d) of `T = image.max_budget` rows, each
/// 256-byte aligned (vision_unified.zig:128-138).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchLayout {
    pub sizes: [usize; 4],
    pub offs: [usize; 4],
    pub total: usize,
    pub patches_bytes: usize,
}

/// The embedder scratch layout at `max_budget` merged rows.
#[must_use]
pub fn scratch_layout(max_budget: usize) -> ScratchLayout {
    let mw = image::MERGED_WIDTH as usize;
    let sizes = [
        max_budget * mw * 2,
        max_budget * WIDTH * 2,
        max_budget * WIDTH * 2,
        max_budget * WIDTH * 2,
    ];
    let mut offs = [0usize; 4];
    let mut total = 0usize;
    for i in 0..4 {
        offs[i] = total;
        total += align_256(sizes[i]);
    }
    ScratchLayout {
        sizes,
        offs,
        total,
        patches_bytes: max_budget * mw * 2,
    }
}

fn align_256(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// The bf16 tensor names and element counts the embedder reads
/// (vision_unified.zig:100-127).
#[must_use]
pub fn tensor_shapes() -> Vec<(String, usize)> {
    let e = "vision_embedder.";
    let mw = image::MERGED_WIDTH as usize;
    vec![
        (format!("{e}patch_ln1.weight"), mw),
        (format!("{e}patch_ln1.bias"), mw),
        (format!("{e}patch_dense.weight"), WIDTH * mw),
        (format!("{e}patch_dense.bias"), WIDTH),
        (format!("{e}patch_ln2.weight"), WIDTH),
        (format!("{e}patch_ln2.bias"), WIDTH),
        (format!("{e}pos_embedding"), TABLE_ROWS * 2 * WIDTH),
        (format!("{e}pos_norm.weight"), WIDTH),
        (format!("{e}pos_norm.bias"), WIDTH),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(dtype: DType, rows: usize, cols: usize) -> TensorInfo {
        let size = match dtype {
            DType::U32 | DType::F32 => 4,
            DType::Bf16 => 2,
        };
        TensorInfo::new(dtype, 2, &[rows, cols], rows * cols * size)
    }

    /// Mirrors vision_unified.zig:213: the embedder's sizes fit its kernels.
    #[test]
    fn the_embedders_sizes_fit_its_kernels() {
        assert_eq!(image::MERGED_WIDTH as usize, 6912);
        assert!(image::MERGED_WIDTH as usize % 256 == 0);
        const { assert!(WIDTH % 256 == 0 && WIDTH % 128 == 0) };
        let l = scratch_layout(image::MAX_BUDGET as usize);
        assert_eq!(l.offs[0], 0);
        assert_eq!(l.offs[1], align_256(l.sizes[0]));
        assert_eq!(
            l.total,
            align_256(l.sizes[0]) + 3 * align_256(image::MAX_BUDGET as usize * WIDTH * 2)
        );
        assert_eq!(l.patches_bytes, l.sizes[0]);
        assert_eq!(tensor_shapes().len(), 9);
        assert!(present(&[PRESENT_TENSOR]));
        assert!(!present(&["model.norm.weight"]));
    }

    /// Port-added: the merged grid admission follows upstream encode's checks,
    /// and the quantized projection is admitted only at the embedder width.
    #[test]
    fn port_added_grid_admission_and_quantized_projection_follow_the_embedder_width() {
        assert_eq!(encode_rows(3, 3, 6912), Ok(1));
        assert_eq!(encode_rows(6, 9, 6 * 6912), Ok(6));
        assert_eq!(encode_rows(0, 3, 0), Err(Error::GemmaImageGrid));
        assert_eq!(encode_rows(4, 4, 16), Err(Error::GemmaImageGrid));
        assert_eq!(encode_rows(3, 3, 6911), Err(Error::GemmaImageGrid));
        // 1120 pooled rows per axis is the position table's bound
        let max_side = image::MAX_BUDGET * image::POOL;
        assert_eq!(
            encode_rows(max_side, 3, image::MAX_BUDGET as usize * 6912),
            Ok(image::MAX_BUDGET)
        );
        assert_eq!(encode_rows(max_side + 3, 3, 0), Err(Error::GemmaImageGrid));
        assert_eq!(encode_rows(TABLE_ROWS as u32 * image::POOL, 3, 0), Err(Error::GemmaImageGrid));

        let four = Width { bits: 4, group: 64 };
        let out_hidden = WIDTH;
        let words = info(DType::U32, out_hidden, WIDTH / 8);
        let scales = info(DType::Bf16, out_hidden, WIDTH / 64);
        assert!(projection_fits(&words, &scales, &scales, four, out_hidden));
        assert!(!projection_fits(&words, &scales, &scales, four, out_hidden + 1));
        assert!(!projection_fits(
            &info(DType::Bf16, out_hidden, WIDTH / 8),
            &scales,
            &scales,
            four,
            out_hidden
        ));
        assert!(!projection_fits(&words, &scales, &scales, Width { bits: 8, group: 64 }, out_hidden));
        assert!(projection_fits(
            &info(DType::U32, out_hidden, WIDTH / 4),
            &scales,
            &scales,
            Width { bits: 8, group: 64 },
            out_hidden
        ));
        let bf = TensorInfo::new(DType::Bf16, 1, &[4], 8);
        assert_eq!(bf16_count(&bf, 4), Ok(()));
        assert_eq!(bf16_count(&bf, 5), Err(Error::UnexpectedGemmaVisionTensor));
    }
}
