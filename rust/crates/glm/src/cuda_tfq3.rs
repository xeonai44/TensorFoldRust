//! GLM TFQ3/TFQ4 host detection, TP-share validation, router checks and draft-head
//! output counts.
//!
//! Port of the host-visible half of `zig/src/families/glm/cuda_tfq3.zig`:
//! `DraftHead.outputs` (:38), `hasNonMoe` (:72), `isTfq3` (:78),
//! `validateTfqShare` (:87), `checkedRouterWeight` (:223) and
//! `checkedRouterBias` (:228), plus the host walks of `cuda_tfq3_test.zig`
//! (:10, :37, :202). The `Store` device buffers, `find*Slice`, `loadMoeLayer`,
//! `loadKda`, `loadDsa`, `loadWeights` and `DraftHead.project` need the CUDA
//! driver/kernels and remain unported gaps.

use std::path::Path;

use tensorfold_core::tfq_tp::{self, TpError};
use tensorfold_core::tfq3_format::{self, MAGIC_NONMOE};
use tensorfold_safetensors::{DType, Tensor};

use crate::config::Config;
use crate::cuda_shard::Share;

/// Why a router tensor check refused (upstream `error.UnexpectedTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for Error {}

/// The draft vocabulary projection's kinds, with the output counts
/// `DraftHead.outputs` returns. Labelled adaptation: upstream's Q4/TFQ3/TFQ5
/// variants hold device weight records; this host mirror keeps only each
/// variant's `n` (the BF16 variant keeps its full shape fields as upstream).
///
/// Upstream: `cuda_tfq3.zig:32  pub const DraftHead` (`outputs` `:38`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftHead {
    Q4 { n: usize },
    Tfq3 { n: usize },
    Tfq5 { n: usize },
    Bf16 { w: u64, n: usize, k: usize },
}

impl DraftHead {
    /// The vocabulary rows the draft head produces.
    ///
    /// Upstream: `cuda_tfq3.zig:38  pub fn outputs`.
    #[must_use]
    pub fn outputs(&self) -> usize {
        match self {
            DraftHead::Q4 { n } | DraftHead::Tfq3 { n } | DraftHead::Tfq5 { n } => *n,
            DraftHead::Bf16 { n, .. } => *n,
        }
    }
}

/// Returns true if `dir` has `pw_v3_tables.bin` and a valid `nonmoe.tffpw`
/// (`TFPN` v3) shard with records.
///
/// Upstream: `cuda_tfq3.zig:72  pub fn hasNonMoe`.
#[must_use]
pub fn has_non_moe(dir: &Path) -> bool {
    tfq3_format::has_tables(dir) && tfq3_format::has_records(dir, "nonmoe.tffpw", MAGIC_NONMOE)
}

/// Returns true if `dir` is a GLM TFQ3/TFQ4/TFQ5 checkpoint (`pw_v*_tables.bin`
/// plus `.tffpw`/`.tffp5` shards).
///
/// Upstream: `cuda_tfq3.zig:78  pub fn isTfq3`.
#[must_use]
pub fn is_tfq3(dir: &Path) -> bool {
    if crate::cuda_tfq5::is_tfq5(dir) {
        return true;
    }
    let has_tbl = tfq3_format::has_tables(dir) || tfq3_format::has_tfq4_tables(dir);
    has_tbl
        && (tfq3_format::has_records(dir, "nonmoe.tffpw", MAGIC_NONMOE)
            || tfq3_format::has_any_tfpw(dir))
}

fn scaled(lo: usize, width: u32) -> Result<u32, TpError> {
    u32::try_from(lo)
        .ok()
        .and_then(|v| v.checked_mul(width))
        .ok_or(TpError::InvalidMatrixGeometry)
}

fn aligned(total: u32, lo: usize, len: usize, width: u32) -> Result<(), TpError> {
    tfq_tp::validate_aligned_slice(total, scaled(lo, width)?, scaled(len, width)?)?;
    Ok(())
}

/// Validates that a GLM TP share satisfies 128-block alignment on all TFQ axes
/// and even expert sharding.
///
/// Upstream: `cuda_tfq3.zig:87  pub fn validateTfqShare`.
///
/// # Errors
/// The ported `tfq_tp` refusals: an overflowing cast/shape maps to
/// [`TpError::InvalidMatrixGeometry`] (labelled safe adaptation for Zig's
/// trapping `@intCast`).
pub fn validate_tfq_share(c: &Config, share: Share) -> Result<(), TpError> {
    if share.world == 1 {
        return Ok(());
    }
    let w32 = u32::try_from(share.world).map_err(|_| TpError::UnalignedTpShard)?;
    let r32 = u32::try_from(share.rank).map_err(|_| TpError::UnalignedTpShard)?;
    let _ = tfq_tp::compute_expert_range(c.experts, w32, r32)?;
    if c.kda_heads > 0 {
        let total = c
            .kda_heads
            .checked_mul(c.kda_dim)
            .ok_or(TpError::InvalidMatrixGeometry)?;
        aligned(total, share.kda.lo, share.kda.len(), c.kda_dim)?;
    }
    let qh = c
        .nope
        .checked_add(c.rope)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    let q_total = c
        .mla_heads
        .checked_mul(qh)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    aligned(q_total, share.mla.lo, share.mla.len(), qh)?;
    let v_total = c
        .mla_heads
        .checked_mul(c.v_dim)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    aligned(v_total, share.mla.lo, share.mla.len(), c.v_dim)?;
    aligned(c.dense_inter, share.dense.lo, share.dense.len(), 1)?;
    aligned(c.shared_inter, share.shared.lo, share.shared.len(), 1)?;
    aligned(c.vocab, share.vocab.lo, share.vocab.len(), 1)?;
    Ok(())
}

/// Checks the router weight is BF16 `[experts, hidden]`.
///
/// Upstream: `cuda_tfq3.zig:223  pub fn checkedRouterWeight`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] when the dtype or shape differs.
pub fn checked_router_weight<'a>(
    t: Tensor<'a>,
    experts: usize,
    hidden: usize,
) -> Result<Tensor<'a>, Error> {
    if t.is(DType::BF16, &[experts, hidden]) {
        Ok(t)
    } else {
        Err(Error::UnexpectedTensor)
    }
}

/// Checks the router bias is F32 or BF16 with `experts` elements.
///
/// Upstream: `cuda_tfq3.zig:228  pub fn checkedRouterBias`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] when the dtype or element count differs.
pub fn checked_router_bias<'a>(t: Tensor<'a>, experts: usize) -> Result<Tensor<'a>, Error> {
    let numel: usize = t.shape.iter().product();
    if (t.dtype != DType::F32 && t.dtype != DType::BF16) || numel != experts {
        Err(Error::UnexpectedTensor)
    } else {
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::tfq3_format::{FORMAT_VERSION, MAGIC_LAYER};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-glm-tfq3-{tag}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn assert_tensor_eq(got: Tensor<'_>, want: Tensor<'_>) {
        assert_eq!(got.dtype, want.dtype);
        assert_eq!(got.shape, want.shape);
        assert_eq!(got.data, want.data);
    }

    /// Mirrors `cuda_tfq3_test.zig:10`: router tensors refuse the wrong
    /// dtype, shape and bias length. Labelled: upstream tensors carry a
    /// separate rank field over five-dim shapes; safetensors `Tensor` checks
    /// the rank-two `[4, 64]` / rank-one `[4]` shapes that `is` and `numel` read.
    #[test]
    fn cuda_tfq3_router_tensors_refuse_the_wrong_dtype_shape_and_bias_length() {
        let weight_bytes = [0u8; 4 * 64 * 2];
        let weight = Tensor {
            dtype: DType::BF16,
            shape: &[4, 64],
            data: &weight_bytes,
        };
        assert_tensor_eq(
            checked_router_weight(weight.clone(), 4, 64).unwrap(),
            weight.clone(),
        );

        let wrong = Tensor {
            dtype: DType::U8,
            ..weight.clone()
        };
        assert_eq!(
            checked_router_weight(wrong, 4, 64).map(|_| ()),
            Err(Error::UnexpectedTensor)
        );
        let wrong_shape = Tensor {
            shape: &[8, 32],
            ..weight.clone()
        };
        assert_eq!(
            checked_router_weight(wrong_shape, 4, 64).map(|_| ()),
            Err(Error::UnexpectedTensor)
        );

        let bias_f32_bytes = [0u8; 4 * 4];
        let bias_f32 = Tensor {
            dtype: DType::F32,
            shape: &[4],
            data: &bias_f32_bytes,
        };
        assert_tensor_eq(
            checked_router_bias(bias_f32.clone(), 4).unwrap(),
            bias_f32.clone(),
        );
        let bias_bf16_bytes = [0u8; 4 * 2];
        let bias_bf16 = Tensor {
            dtype: DType::BF16,
            shape: &[4],
            data: &bias_bf16_bytes,
        };
        assert_tensor_eq(
            checked_router_bias(bias_bf16.clone(), 4).unwrap(),
            bias_bf16,
        );

        let short = Tensor {
            shape: &[3],
            ..bias_f32.clone()
        };
        assert_eq!(
            checked_router_bias(short, 4).map(|_| ()),
            Err(Error::UnexpectedTensor)
        );
        let bad_bias = Tensor {
            dtype: DType::U8,
            ..bias_f32
        };
        assert_eq!(
            checked_router_bias(bad_bias, 4).map(|_| ()),
            Err(Error::UnexpectedTensor)
        );
    }

    fn tfpn_hdr() -> [u8; 16] {
        let mut h = [0u8; 16];
        h[0..4].copy_from_slice(&MAGIC_NONMOE.to_le_bytes());
        h[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        h[8..12].copy_from_slice(&1u32.to_le_bytes());
        h
    }

    fn tfpw_hdr(count: u32) -> [u8; 16] {
        let mut h = [0u8; 16];
        h[0..4].copy_from_slice(&MAGIC_LAYER.to_le_bytes());
        h[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        h[8..12].copy_from_slice(&3u32.to_le_bytes());
        h[12..16].copy_from_slice(&count.to_le_bytes());
        h
    }

    /// Mirrors `cuda_tfq3_test.zig:37`: `isTfq3` and `hasNonMoe` detect
    /// nonmoe-only, layer-tfpw-only, and refuse orphan tables.
    #[test]
    fn cuda_tfq3_is_tfq3_and_has_non_moe_detect_nonmoe_only_layer_tfpw_only_and_refuse_orphan_tables()
     {
        let tfpn = tfpn_hdr();
        let tfpw = tfpw_hdr(1);
        let tfpw_empty = tfpw_hdr(0);
        {
            let tmp = TempDir::new("none");
            let dir = tmp.path();
            assert!(!is_tfq3(dir));
            assert!(!has_non_moe(dir));
            fs::write(dir.join("pw_v3_tables.bin"), b"PWV3").unwrap();
            assert!(!is_tfq3(dir));
            assert!(!has_non_moe(dir));
            fs::write(dir.join("layer_03.tffpw"), tfpw_empty).unwrap();
            assert!(!is_tfq3(dir));
            assert!(!has_non_moe(dir));
        }
        {
            let tmp = TempDir::new("nonmoe");
            let dir = tmp.path();
            fs::write(dir.join("nonmoe.tffpw"), tfpn).unwrap();
            assert!(!is_tfq3(dir));
            assert!(!has_non_moe(dir));
            fs::write(dir.join("pw_v3_tables.bin"), b"PWV3").unwrap();
            assert!(is_tfq3(dir));
            assert!(has_non_moe(dir));
        }
        {
            let tmp = TempDir::new("layer");
            let dir = tmp.path();
            fs::write(dir.join("layer_03.tffpw"), tfpw).unwrap();
            assert!(!is_tfq3(dir));
            assert!(!has_non_moe(dir));
            fs::write(dir.join("pw_v3_tables.bin"), b"PWV3").unwrap();
            assert!(is_tfq3(dir));
            assert!(!has_non_moe(dir));
        }
        {
            let tmp = TempDir::new("tfq4");
            let dir = tmp.path();
            fs::write(dir.join("layer_03.tffpw"), tfpw).unwrap();
            fs::write(dir.join("pw_v4_e8p_tables.bin"), b"PWV4").unwrap();
            assert!(is_tfq3(dir));
            assert!(!has_non_moe(dir));
        }
    }

    /// Mirrors `cuda_tfq3_test.zig:202`: validateTfqShare accepts 128-aligned
    /// TP=2/4/8 and rejects unaligned or uneven shards.
    #[test]
    fn cuda_tfq3_validate_tfq_share_accepts_128_aligned_tp_2_4_8_and_rejects_unaligned_or_uneven_shards()
     {
        use crate::cuda_shard::Share as ShardShare;
        let c = Config {
            layers: 45,
            dense_layers: 3,
            hidden: 4096,
            dense_inter: 12288,
            moe_inter: 2048,
            shared_inter: 2048,
            experts: 256,
            topk: 8,
            vocab: 154880,
            kda_heads: 64,
            kda_dim: 128,
            mla_heads: 64,
            nope: 128,
            rope: 64,
            v_dim: 128,
            head_unit: 128,
            tfq_align: true,
            ..Config::default()
        };
        for world in [2usize, 4, 8] {
            for rank in 0..world {
                let share = ShardShare::of(&c, rank, world).unwrap();
                validate_tfq_share(&c, share).unwrap();
            }
        }
        let bad_experts = Config {
            experts: 255,
            ..c.clone()
        };
        let share_be = ShardShare::of(&bad_experts, 0, 2).unwrap();
        assert_eq!(
            validate_tfq_share(&bad_experts, share_be),
            Err(TpError::UnalignedTpShard)
        );
        let bad_dense = Config {
            dense_inter: 384,
            tfq_align: false,
            ..c.clone()
        };
        let share_bd = ShardShare::of(&bad_dense, 0, 2).unwrap();
        assert_eq!(
            validate_tfq_share(&bad_dense, share_bd),
            Err(TpError::UnalignedTpShard)
        );
        let bad_geom = Config {
            dense_inter: 12352,
            tfq_align: false,
            ..c.clone()
        };
        let share_bg = ShardShare::of(&bad_geom, 0, 2).unwrap();
        assert_eq!(
            validate_tfq_share(&bad_geom, share_bg),
            Err(TpError::InvalidMatrixGeometry)
        );
        let bad_vocab = Config { head_unit: 64, ..c };
        let share_bv = ShardShare::of(&bad_vocab, 0, 3).unwrap();
        assert_eq!(
            validate_tfq_share(&bad_vocab, share_bv),
            Err(TpError::UnalignedTpShard)
        );
    }

    /// The `DraftHead.outputs` half of `cuda_tfq3_test.zig:198` (the device
    /// `Store.findOptional` null probe stays unported with `Store`).
    #[test]
    fn cuda_tfq3_draft_head_outputs_reads_every_variant() {
        let heads = [
            DraftHead::Q4 { n: 154880 },
            DraftHead::Tfq3 { n: 154880 },
            DraftHead::Tfq5 { n: 154880 },
            DraftHead::Bf16 {
                w: 0x1000,
                n: 154880,
                k: 4096,
            },
        ];
        for head in heads {
            assert_eq!(154880, head.outputs());
        }
    }
}
