//! A rank's gated-MLA weights for one Hy4-flash layer: geometry and host
//! projection slicing.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/mla_weights.zig` (240 lines). Device
//! packing (`pack`, `load`, `loadEx`) and uploads stay gaps; [`block`] and
//! [`geometry`] are complete.

use crate::fp8_partition::{Error as PartitionError, Fp8Config, Share, Attention};

/// Upstream: `mla_weights.zig:14  pub const latent`.
pub const LATENT: usize = 512;
/// Upstream: `mla_weights.zig:15  pub const rope`.
pub const ROPE: usize = 64;
/// Upstream: `mla_weights.zig:16  pub const nope`.
pub const NOPE: usize = 192;
/// Upstream: `mla_weights.zig:17  pub const v_width`.
pub const V_WIDTH: usize = 256;
/// Upstream: `mla_weights.zig:18  pub const q_head`.
pub const Q_HEAD: usize = NOPE + ROPE;
/// Upstream: `mla_weights.zig:19  pub const kv_head`.
pub const KV_HEAD: usize = NOPE + V_WIDTH;
/// Upstream: `mla_weights.zig:20  pub const heads_tile`.
pub const HEADS_TILE: usize = 8;

/// The module's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MlaGeometry,
    MlaHeadsSplit,
    ProjectionShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MlaGeometry => "MlaGeometry",
            Error::MlaHeadsSplit => "MlaHeadsSplit",
            Error::ProjectionShape => "ProjectionShape",
        })
    }
}

impl std::error::Error for Error {}

/// Refuses any layer geometry at `world` outside latent 512, nope 192,
/// rope 64, v 256, and whole 8-head rank tiles.
///
/// Upstream: `mla_weights.zig:23  pub fn geometry`.
///
/// # Errors
/// [`Error::MlaGeometry`] or [`Error::MlaHeadsSplit`].
pub fn geometry(c: &Fp8Config, layer: usize, world: usize) -> Result<(), Error> {
    let h = c.heads(layer);
    if c.kv_lora != LATENT || h.rope != ROPE || h.nope != NOPE || h.v != V_WIDTH {
        return Err(Error::MlaGeometry);
    }
    if world == 0 || h.count % (world * HEADS_TILE) != 0 {
        return Err(Error::MlaHeadsSplit);
    }
    Ok(())
}

/// Rows `rows` and columns `cols` of a row-major `[n_all, k_all]` matrix of
/// `elem`-byte values, copied out.
///
/// Upstream: `mla_weights.zig:42  pub fn block`.
///
/// # Errors
/// [`Error::ProjectionShape`] when the share leaves the tensor's columns or
/// bytes (all arithmetic checked).
pub fn block(
    bytes: &[u8],
    k_all: usize,
    elem: usize,
    rows: Share,
    cols: Share,
) -> Result<Vec<u8>, Error> {
    let row_end = rows.lo.checked_add(rows.len).ok_or(Error::ProjectionShape)?;
    let col_end = cols.lo.checked_add(cols.len).ok_or(Error::ProjectionShape)?;
    let rows_bytes = row_end
        .checked_mul(k_all)
        .and_then(|n| n.checked_mul(elem))
        .ok_or(Error::ProjectionShape)?;
    if col_end > k_all || rows_bytes > bytes.len() {
        return Err(Error::ProjectionShape);
    }
    let row_len = cols.len.checked_mul(elem).ok_or(Error::ProjectionShape)?;
    let out_len = rows.len.checked_mul(row_len).ok_or(Error::ProjectionShape)?;
    let mut out = vec![0u8; out_len];
    for r in 0..rows.len {
        let src = ((rows.lo + r) * k_all + cols.lo)
            .checked_mul(elem)
            .ok_or(Error::ProjectionShape)?;
        let dst = r * row_len;
        let src_end = src.checked_add(row_len).ok_or(Error::ProjectionShape)?;
        out[dst..dst + row_len]
            .copy_from_slice(bytes.get(src..src_end).ok_or(Error::ProjectionShape)?);
    }
    Ok(out)
}

/// Whether a `qkv_a` input is split over `world` decode shards: total
/// `q_lora + latent + rope` must divide by `16 * world`.
///
/// Upstream: `mla_weights.zig:171  Weights.loadEx`'s `do_shard`.
#[must_use]
pub fn qkv_shards(c: &Fp8Config, world: usize) -> usize {
    let qkv_total = c.q_lora + LATENT + ROPE;
    if world >= 2 && qkv_total % (16 * world) == 0 {
        world
    } else {
        1
    }
}

/// Host-side description of the rank's weight shapes; the device buffers and
/// `load`/`loadEx` (mla_weights.zig:151-198) are a CUDA gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightShape {
    pub heads: usize,
    pub window: usize,
    pub hidden: usize,
    pub q_lora: usize,
    pub qkv_shards: usize,
}

/// The shapes `loadEx` derives after its geometry and partition checks.
///
/// Upstream: `mla_weights.zig:157-175`.
///
/// # Errors
/// [`Error::MlaGeometry`]/[`Error::MlaHeadsSplit`] or the partition split
/// refusal.
pub fn weight_shape(
    c: &Fp8Config,
    layer: usize,
    rank: usize,
    world: usize,
    shard_replicated: bool,
) -> Result<WeightShape, Error> {
    geometry(c, layer, world)?;
    let share = crate::fp8_partition::Attn::of(c, layer, rank, world).map_err(|e| match e {
        PartitionError::UnsupportedWorld | PartitionError::SplitNotOnBlocks => Error::MlaGeometry,
    })?;
    let mut qkv = qkv_shards(c, world);
    if !shard_replicated {
        qkv = 1;
    }
    Ok(WeightShape {
        heads: share.heads.len,
        window: if c.kind[layer] == Attention::Sliding {
            c.window
        } else {
            0
        },
        hidden: c.hidden,
        q_lora: c.q_lora,
        qkv_shards: qkv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `mla_weights.zig:209` "block: a rank's rows and input columns of
    /// a row-major matrix, in order".
    #[test]
    fn block_a_ranks_rows_and_input_columns_of_a_row_major_matrix_in_order() {
        let mut m = [0u16; 6 * 8];
        for (i, v) in m.iter_mut().enumerate() {
            *v = i as u16;
        }
        let bytes: Vec<u8> = m.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = block(
            &bytes,
            8,
            2,
            Share { lo: 2, len: 3 },
            Share { lo: 4, len: 4 },
        )
        .expect("block");
        for r in 0..3 {
            for c in 0..4 {
                let at = (r * 4 + c) * 2;
                let want = ((2 + r) * 8 + 4 + c) as u16;
                assert_eq!(
                    u16::from_le_bytes([got[at], got[at + 1]]),
                    want,
                    "row {r} col {c}"
                );
            }
        }
    }

    /// Mirrors `mla_weights.zig:218` "block: a share past the tensor's columns
    /// or rows is refused, not read from the next row or past the bytes".
    #[test]
    fn block_a_share_past_the_tensors_columns_or_rows_is_refused() {
        let m = [0u16; 6 * 8];
        let bytes: Vec<u8> = m.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            block(&bytes, 8, 2, Share { lo: 0, len: 2 }, Share { lo: 6, len: 4 }),
            Err(Error::ProjectionShape)
        );
        assert_eq!(
            block(&bytes, 8, 2, Share { lo: 4, len: 3 }, Share { lo: 0, len: 8 }),
            Err(Error::ProjectionShape)
        );
    }

    /// Mirrors `mla_weights.zig:226` "geometry: Hy4-flash's heads split in whole
    /// tiles at worlds 1, 2 and 4, and nothing else".
    #[test]
    fn geometry_hy4_flashs_heads_split_in_whole_tiles_at_worlds_1_2_and_4() {
        let mut c = Fp8Config {
            kv_lora: LATENT,
            indexed: crate::fp8_partition::Heads {
                count: 32,
                nope: NOPE,
                rope: ROPE,
                v: V_WIDTH,
                theta: 1e7,
            },
            sliding: crate::fp8_partition::Heads {
                count: 64,
                nope: NOPE,
                rope: ROPE,
                v: V_WIDTH,
                theta: 1e4,
            },
            kind: [Attention::Sliding; crate::fp8_partition::MAX_LAYERS],
            ..Fp8Config::default()
        };
        c.kind[0] = Attention::Indexed;
        for world in [1usize, 2, 4] {
            geometry(&c, 0, world).expect("indexed");
            geometry(&c, 1, world).expect("sliding");
        }
        assert_eq!(geometry(&c, 0, 8), Err(Error::MlaHeadsSplit));
        c.indexed.nope = 128;
        assert_eq!(geometry(&c, 0, 1), Err(Error::MlaGeometry));
        // Port-added: the derived decode shard count and weight shapes.
        let mut d = Fp8Config::default();
        d.kind[0] = Attention::Indexed;
        assert_eq!(qkv_shards(&d, 2), 2);
        assert_eq!(qkv_shards(&d, 4), 4);
        assert_eq!(weight_shape(&d, 0, 1, 2, true).unwrap().heads, 16);
        assert_eq!(weight_shape(&d, 0, 1, 2, true).unwrap().qkv_shards, 2);
        assert_eq!(weight_shape(&d, 0, 1, 2, false).unwrap().qkv_shards, 1);
        assert_eq!(weight_shape(&d, 1, 0, 2, false).unwrap().window, 512);
        assert_eq!(weight_shape(&d, 0, 0, 1, true).unwrap().window, 0);
    }
}
