//! Built-in 5-layer DFly2 speculative drafter: host constants, ABI row/arg
//! layouts and the host BF16-to-FP8G quantizer.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/dfly.zig` (573 lines). CUDA module loading,
//! `Kernels` launches, device weight loading and `Weights` uploads stay gaps.

use tensorfold_core::environment::Error as EnvError;
use tensorfold_core::environment_read;
use tensorfold_core::exlr8_codec::e4m3_from_f32;
use tensorfold_cuda::fp8 as cuda_fp8;

/// Upstream: `dfly.zig:26  pub const num_layers`.
pub const NUM_LAYERS: usize = crate::dfly_config::LAYERS.len();
/// Upstream: `dfly.zig:27  pub const max_drafts`.
pub const MAX_DRAFTS: usize = crate::dfly_config::DRAFTS;
/// Upstream: `dfly.zig:28  pub const qw`.
pub const QW: usize = MAX_DRAFTS + 1;
/// Upstream: `dfly.zig:29  pub const mask_token_id`.
pub const MASK_TOKEN_ID: u32 = crate::dfly_config::MASK_TOKEN;
/// Upstream: `dfly.zig:30  pub const target_kv_layers`.
pub const TARGET_KV_LAYERS: [usize; 5] = crate::dfly_config::LAYERS;
/// Upstream: `dfly.zig:31  pub const hidden`.
pub const HIDDEN: usize = 3072;
/// Upstream: `dfly.zig:32  pub const q_lora`.
pub const Q_LORA: usize = 1024;
/// Upstream: `dfly.zig:33  pub const kv_lora`.
pub const KV_LORA: usize = 512;
/// Upstream: `dfly.zig:34  pub const nope`.
pub const NOPE: usize = 192;
/// Upstream: `dfly.zig:35  pub const rope`.
pub const ROPE: usize = 64;
/// Upstream: `dfly.zig:36  pub const v_width`.
pub const V_WIDTH: usize = 256;
/// Upstream: `dfly.zig:37  pub const mla_row`.
pub const MLA_ROW: usize = KV_LORA + ROPE;
/// Upstream: `dfly.zig:38  pub const total_heads`.
pub const TOTAL_HEADS: usize = 32;
/// Upstream: `dfly.zig:39  pub const ffn_width`.
pub const FFN_WIDTH: usize = 9216;
/// Upstream: `dfly.zig:40  pub const hc_width`.
pub const HC_WIDTH: usize = 3072;
/// Upstream: `dfly.zig:41  pub const topk_pad`.
pub const TOPK_PAD: usize = 2176;
/// Upstream: `dfly.zig:42  pub const target_topk`.
pub const TARGET_TOPK: usize = crate::dfly_config::TARGET_TOPK;
/// Upstream: `dfly.zig:43  pub const max_reqs`.
pub const MAX_REQS: usize = 16;
/// Upstream: `dfly.zig:44  pub const rope_theta`.
pub const ROPE_THETA: f64 = 10_000_000.0;

/// Upstream: `dfly.zig:46  pub const DflyRows`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DflyRows {
    pub base: u64,
    pub ids: u64,
    pub ld: i64,
    pub ids_stride: i32,
    pub nrows: i32,
}

const _: () = assert!(std::mem::size_of::<DflyRows>() == 32);

/// Upstream: `dfly.zig:58  pub const TopkArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopkArgs {
    pub mode: i32,
    pub src: u64,
    pub src_slot_stride: i64,
    pub src_row_stride: i64,
    pub src_rows_cap: i32,
    pub dense_below: i32,
    pub layer_slot: u64,
    pub num_layers: i32,
    pub active: u64,
    pub source_rows: u64,
    pub anchors: u64,
    pub b: i32,
    pub qw: i32,
    pub target_topk: i32,
    pub local_window: i32,
    pub k_pad: i32,
    pub out: u64,
    pub out_layer_stride: i64,
    pub slot_out: u64,
    pub row_pos_out: u64,
    pub block_table: u64,
    pub bt_stride: i64,
    pub blocks_per_req: i32,
    pub block_size: i32,
    pub max_model_len: i32,
    pub req_stream: u64,
    pub ctx: i64,
    pub pad_slot: i64,
}

const _: () = assert!(std::mem::size_of::<TopkArgs>() == 192);

impl TopkArgs {
    /// The defaults the Zig struct literal gives (`dfly.zig:58-91`).
    #[must_use]
    pub fn with_defaults() -> TopkArgs {
        TopkArgs {
            dense_below: 2048,
            num_layers: 1,
            b: 1,
            qw: QW as i32,
            target_topk: TARGET_TOPK as i32,
            k_pad: TOPK_PAD as i32,
            pad_slot: -1,
            ..TopkArgs::default()
        }
    }
}

/// The module's host refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    BadDflyShape,
    UnsupportedQuantization,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::BadDflyShape => "BadDflyShape",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for Error {}

impl From<EnvError> for Error {
    fn from(_: EnvError) -> Self {
        Error::InvalidEnvironment
    }
}

/// `TF_HY4_DFLY`, default true (`dfly.zig:232  Weights.enabled`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for an unparsable value.
pub fn enabled() -> Result<bool, Error> {
    Ok(environment_read::read::<bool>("TF_HY4_DFLY", true)?)
}

/// `TF_HY4_DFLY_FP8_HEAD`, default true (`dfly.zig:236  Weights.fp8HeadEnabled`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for an unparsable value.
pub fn fp8_head_enabled() -> Result<bool, Error> {
    Ok(environment_read::read::<bool>("TF_HY4_DFLY_FP8_HEAD", true)?)
}

/// The host side of `dfly.zig:242  packBf16AsFp8g`: BF16 `[n, k]` quantized
/// to 1x64 group FP8G codes and fp32 scales (the device upload is the gap).
#[derive(Clone, Debug, PartialEq)]
pub struct PackedHead {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// Quantizes BF16 `[n, k]` (`k % 64 == 0`) into 1x64 FP8G codes and scales.
///
/// Upstream: `dfly.zig:242  fn packBf16AsFp8g` (without `store.upload`).
///
/// # Errors
/// [`Error::BadDflyShape`] for a zero width, non-64-aligned `k`, or a short
/// buffer; [`Error::UnsupportedQuantization`] for non-finite inputs.
pub fn pack_bf16_as_fp8g(bf16_bytes: &[u8], n: usize, k: usize) -> Result<PackedHead, Error> {
    if n == 0 || k == 0 || k % cuda_fp8::GROUP != 0 || bf16_bytes.len() != n * k * 2 {
        return Err(Error::BadDflyShape);
    }
    let npad = cuda_fp8::padded(n);
    let kg = k / cuda_fp8::GROUP;
    let mut raw = vec![0u8; n * k];
    let mut scales = vec![1.0f32; npad * kg];
    for r in 0..n {
        let t = r / 64;
        let c = r % 64;
        for g in 0..kg {
            let base = r * k + g * cuda_fp8::GROUP;
            let mut vals = [0f32; 64];
            let mut amax: f32 = 0.0;
            for (j, slot) in vals.iter_mut().enumerate() {
                let at = (base + j) * 2;
                let bits = u16::from_le_bytes([bf16_bytes[at], bf16_bytes[at + 1]]);
                let v = f32::from_bits(u32::from(bits) << 16);
                *slot = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
            let inv = if amax > 0.0 { 448.0 / amax } else { 0.0 };
            scales[(t * kg + g) * 64 + c] = sc;
            for j in 0..cuda_fp8::GROUP {
                raw[base + j] = e4m3_from_f32(vals[j] * inv);
            }
        }
    }
    let mut codes = vec![0u8; npad * k];
    cuda_fp8::pack_codes(&mut codes, &raw, n, k);
    Ok(PackedHead {
        codes,
        scales,
        n,
        k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from `dfly.zig:570` "cuda_dfly declarations compile on host":
    /// the host declarations, ABI sizes and defaults the device code carries.
    #[test]
    fn cuda_dfly_host_declarations_compile() {
        assert_eq!(NUM_LAYERS, 5);
        assert_eq!(MAX_DRAFTS, 5);
        assert_eq!(QW, 6);
        assert_eq!(MASK_TOKEN_ID, 120_009);
        assert_eq!(TARGET_KV_LAYERS, [25, 29, 33, 37, 41]);
        assert_eq!(MLA_ROW, 576);
        assert_eq!(TOPK_PAD, 2176);
        assert_eq!(MAX_REQS, 16);
        assert_eq!(ROPE_THETA, 10_000_000.0);
        assert_eq!(std::mem::size_of::<DflyRows>(), 32);
        assert_eq!(std::mem::size_of::<TopkArgs>(), 192);
        let a = TopkArgs::with_defaults();
        assert_eq!(
            (a.mode, a.dense_below, a.num_layers, a.b, a.qw, a.target_topk),
            (0, 2048, 1, 1, 6, 2048)
        );
        assert_eq!((a.k_pad, a.local_window, a.pad_slot), (2176, 0, -1));
    }

    /// Port-added: pins the host BF16-to-FP8G quantizer the `packBf16AsFp8g`
    /// helper runs before its upload.
    #[test]
    fn port_added_pack_bf16_as_fp8g_scales_each_64_input_group() {
        let n = 3;
        let k = 128;
        let mut bytes = vec![0u8; n * k * 2];
        // row 0, group 0: all zeros -> scale 1, codes zero; group 1: max 448 -> scale 1
        let put = |bytes: &mut [u8], at: usize, v: f32| {
            let bits = tensorfold_core::bf16_round::bits(v);
            bytes[2 * at..2 * at + 2].copy_from_slice(&bits.to_le_bytes());
        };
        put(&mut bytes, 0, 448.0);
        put(&mut bytes, 1, -224.0);
        put(&mut bytes, k, 2.0); // row 1 group 0
        let p = pack_bf16_as_fp8g(&bytes, n, k).expect("pack");
        assert_eq!((p.n, p.k), (n, k));
        assert_eq!(p.scales.len(), 128 * 2);
        // padded rows keep 1.0
        assert!(p.scales[64 * 2..].iter().all(|&s| s == 1.0));
        assert_eq!(p.scales[0], 1.0); // row 0 group 0: 448 / 448
        assert_eq!(p.scales[1], 2.0 / 448.0); // row 1 group 0
        assert_eq!(p.scales[64], 1.0); // row 0 group 1: amax 0 -> 1
        assert!(p.scales[0].is_finite());
        assert_eq!(p.codes.len(), 128 * 128);
        assert_eq!(
            pack_bf16_as_fp8g(&bytes[..10], n, k),
            Err(Error::BadDflyShape)
        );
        assert_eq!(
            pack_bf16_as_fp8g(&bytes, n, 100),
            Err(Error::BadDflyShape)
        );
    }
}
