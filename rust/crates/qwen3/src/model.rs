//! A Qwen3 dense checkpoint on the GPU: the host-testable MLP packing rule.
//! The HIP `Model` (checkpoint mapping, projections and layer reads) is not
//! ported here.
//!
//! Port of `zig/src/families/qwen3/model.zig` (208 lines).

/// How the MLP's gate and up weights sit on the device: as stored, or packed
/// for the WMMA product with silu x up.
/// Upstream: `model.zig:15  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Plain,
    Interleaved,
}

/// Rows of a packed gate/up weight in one group: this many gate rows, then
/// the same features' up rows.
/// Upstream: `model.zig:120  pub const pack_group`.
pub const PACK_GROUP: usize = 16;

/// `gate` and `up` (inter, k) rows interleaved by `pack_group` into `out`
/// (2 x inter, k): the packed weight's bytes.
/// Upstream: `model.zig:123  pub fn interleave`.
///
/// # Errors
/// [`Error::TooSmall`] when `inter` is not a whole number of groups, `out` is
/// shorter than the packed weight, or the slices do not cover `inter` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooSmall,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooSmall")
    }
}
impl std::error::Error for Error {}

pub fn interleave(
    out: &mut [u8],
    gate: &[u8],
    up: &[u8],
    inter: usize,
    row_bytes: usize,
) -> Result<(), Error> {
    if inter % PACK_GROUP != 0 {
        return Err(Error::TooSmall);
    }
    let block = PACK_GROUP * row_bytes;
    if out.len() < 2 * inter * row_bytes
        || gate.len() < inter * row_bytes
        || up.len() < inter * row_bytes
    {
        return Err(Error::TooSmall);
    }
    for g in 0..inter / PACK_GROUP {
        out[2 * g * block..(2 * g + 1) * block].copy_from_slice(&gate[g * block..(g + 1) * block]);
        out[(2 * g + 1) * block..(2 * g + 2) * block].copy_from_slice(&up[g * block..(g + 1) * block]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `model.zig:184` — a packed MLP weight is 16 gate rows, then
    /// the same features' 16 up rows, group after group.
    #[test]
    fn a_packed_mlp_weight_is_16_gate_rows_then_the_same_features_16_up_rows() {
        let mut gate = [0u8; 32 * 2];
        let mut up = [0u8; 32 * 2];
        for (j, (g, u)) in gate.iter_mut().zip(up.iter_mut()).enumerate() {
            *g = (j / 2) as u8;
            *u = (100 + j / 2) as u8;
        }
        let mut out = [0u8; 64 * 2];
        interleave(&mut out, &gate, &up, 32, 2).unwrap();
        for r in 0..64 {
            let group = r / 32;
            let within = r % 32;
            let want: u8 = if within < 16 {
                (group * 16 + within) as u8
            } else {
                (100 + group * 16 + within - 16) as u8
            };
            assert_eq!(want, out[2 * r]);
            assert_eq!(want, out[2 * r + 1]);
        }
        assert_eq!(interleave(&mut out, &gate, &up, 20, 2), Err(Error::TooSmall));
    }
}
