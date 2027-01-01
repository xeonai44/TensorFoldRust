//! Host-only block-weight layout arithmetic of H3's CUDA loader.
//!
//! Port of the pure-host pieces of `zig/src/families/h3/cuda_weights.zig`:
//! the projection names (`:87`), [`Layout`] (`:88`), `product` (`:89`-`:93`)
//! and `layout` (`:94`-`:104`), plus its inline arithmetic walk (`:173`-`:177`).
//! `blockCount` (`:70`-`:85`) is already mirrored by
//! [`crate::checkpoint::block_count`]; the device checkpoint open, pinned
//! upload staging, CUDA block allocation and `read`/`readSynced`/`set`/`free`
//! stay unported device paths.
//!
//! Labelled adaptations: Zig's inferred error set becomes [`Error`] with the
//! same upstream names; checked arithmetic returns [`Error::WeightSizeOverflow`]
//! instead of Zig's trapping multiply/add. The layouts are machine-word
//! `usize` arithmetic like upstream.

/// `h3.zig:19  pub const head_dim` (also `cuda.zig:10`).
pub const HEAD_DIM: usize = 128;

/// The nine block tensor suffixes in checkpoint order
/// (`cuda_weights.zig:87  const names`).
pub const PROJECTION_NAMES: [&str; 9] = [
    "attn.qkv_proj.weight",
    "attn.to_gate_compress.weight",
    "attn.out_proj.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight",
    "norm1.weight",
    "norm2.weight",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
];

/// Why a block layout was refused (`cuda_weights.zig`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    WeightSizeOverflow,
    BadGeometry,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::WeightSizeOverflow => "WeightSizeOverflow",
            Error::BadGeometry => "BadGeometry",
        })
    }
}

impl std::error::Error for Error {}

/// One block's five device buffers' byte sizes, the nine tensor byte offsets
/// inside them and the nine `[rows, cols]` shapes
/// (`cuda_weights.zig:88  const Layout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub sizes: [usize; 5],
    pub offsets: [usize; 9],
    pub shapes: [[usize; 2]; 9],
}

/// Checked product of `factors` (`cuda_weights.zig:89  fn product`).
///
/// # Errors
/// [`Error::WeightSizeOverflow`] when any intermediate product overflows.
pub fn product(factors: &[usize]) -> Result<usize, Error> {
    let mut n: usize = 1;
    for &factor in factors {
        n = n.checked_mul(factor).ok_or(Error::WeightSizeOverflow)?;
    }
    Ok(n)
}

/// The block projection layout for `hidden`/`inner`/`mlp`
/// (`cuda_weights.zig:94  fn layout`).
///
/// # Errors
/// [`Error::BadGeometry`] for zero dimensions or an `inner` that is not a
/// multiple of [`HEAD_DIM`]; [`Error::WeightSizeOverflow`] on byte products.
pub fn layout(hidden: usize, inner: usize, mlp: usize) -> Result<Layout, Error> {
    if hidden == 0 || inner == 0 || mlp == 0 || inner % HEAD_DIM != 0 {
        return Err(Error::BadGeometry);
    }
    let qkv = product(&[3, inner])?;
    let fc1 = product(&[2, mlp])?;
    let norms = hidden
        .checked_add(HEAD_DIM)
        .ok_or(Error::WeightSizeOverflow)?;
    Ok(Layout {
        sizes: [
            product(&[4, inner, hidden, 2])?,
            product(&[hidden, inner, 2])?,
            product(&[2, mlp, hidden, 2])?,
            product(&[hidden, mlp, 2])?,
            product(&[norms, 4])?,
        ],
        offsets: [
            0,
            product(&[qkv, hidden, 2])?,
            0,
            0,
            0,
            0,
            product(&[hidden, 2])?,
            product(&[hidden, 4])?,
            product(&[hidden, 4])?
                .checked_add(HEAD_DIM * 2)
                .ok_or(Error::WeightSizeOverflow)?,
        ],
        shapes: [
            [qkv, hidden],
            [inner, hidden],
            [hidden, inner],
            [fc1, hidden],
            [hidden, mlp],
            [1, hidden],
            [1, hidden],
            [1, HEAD_DIM],
            [1, HEAD_DIM],
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_weights.zig:173  test "h3 arithmetic: weight byte
    /// products are checked"`.
    #[test]
    fn h3_arithmetic_weight_byte_products_are_checked() {
        assert_eq!(Err(Error::WeightSizeOverflow), layout(usize::MAX, 128, 1));
        assert_eq!(Err(Error::WeightSizeOverflow), layout(1, 128, usize::MAX));
        assert_eq!(Err(Error::BadGeometry), layout(1, 127, 1));
    }

    /// Port-added: a valid layout pins every upstream shape, offset and size
    /// formula, and the remaining geometry guards refuse by name.
    #[test]
    fn h3_layout_pins_shapes_offsets_and_sizes() {
        let l = layout(128, 256, 512).unwrap();
        assert_eq!(
            l.shapes,
            [
                [3 * 256, 128],
                [256, 128],
                [128, 256],
                [2 * 512, 128],
                [128, 512],
                [1, 128],
                [1, 128],
                [1, HEAD_DIM],
                [1, HEAD_DIM],
            ]
        );
        assert_eq!(
            l.sizes,
            [
                4 * 256 * 128 * 2,
                128 * 256 * 2,
                2 * 512 * 128 * 2,
                128 * 512 * 2,
                (128 + HEAD_DIM) * 4,
            ]
        );
        assert_eq!(
            l.offsets,
            [
                0,
                3 * 256 * 128 * 2,
                0,
                0,
                0,
                0,
                128 * 2,
                128 * 4,
                128 * 4 + HEAD_DIM * 2,
            ]
        );
        assert_eq!(PROJECTION_NAMES.len(), 9);
        assert_eq!(PROJECTION_NAMES[1], "attn.to_gate_compress.weight");
        assert_eq!(Err(Error::BadGeometry), layout(0, 128, 1));
        assert_eq!(Err(Error::BadGeometry), layout(1, 0, 1));
        assert_eq!(Err(Error::BadGeometry), layout(1, 128, 0));
        assert_eq!(Err(Error::WeightSizeOverflow), product(&[usize::MAX, 2]));
        assert_eq!(product(&[2, 3, 4]).unwrap(), 24);
    }
}
