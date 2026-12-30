//! The compiled `cuda_prompt_wt` / `cuda_gdn` / `geometry.today` constants the
//! FlashNext CUDA host slices are sized against.
//!
//! Port of the constant declarations of
//! `zig/src/families/flashnext/{cuda_prompt_wt,cuda_gdn,geometry}.zig`.

/// Upstream: `geometry.today` (48 layers, 36 DeltaNet, 12 attention).
pub const LAYERS: usize = 48;
pub const LINEAR_N: usize = 36;
pub const ATTN_N: usize = 12;
pub const DIMS: usize = 2560;
pub const STREAMS: usize = 4;
pub const LOW: usize = 320;
pub const EXPERTS_N: usize = 512;
pub const SLOTS: usize = 11;
pub const MOE_W: usize = 640;
/// Upstream: `cuda_prompt_wt.zig:32  pub const proj_n` (`geometry.today.projN()`).
pub const PROJ_N: usize = 13_952;
pub const Q_HEADS: usize = 24;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;
pub const KEY_HEADS: usize = 16;
pub const VALUE_HEADS: usize = 48;
pub const VOCAB: usize = 248_320;
/// Upstream: `cuda_prompt_wt.zig:11  pub const wide`.
pub const WIDE: usize = STREAMS * DIMS;
/// Upstream: `cuda_prompt_wt.zig:39  pub const index_top`.
pub const INDEX_TOP: usize = 512;
/// Upstream: `cuda_prompt_wt.zig:38  pub const index_ratio`.
pub const INDEX_RATIO: usize = 4;
/// Upstream: `cuda_prompt_wt.zig:43  pub const dense_keys`.
pub const DENSE_KEYS: usize = (512 + 1) * INDEX_RATIO - 1;
/// The model's window (config max_position_embeddings).
pub const WINDOW: usize = 262_144;
/// Upstream: `cuda_prompt_wt.zig:49  pub const ple_tail_n`.
pub const PLE_TAIL_N: usize = 9;
/// Upstream: `cuda_prompt_wt.zig:51  pub const hc_sk`.
pub const HC_SK: usize = 32;
/// Upstream: `cuda_prompt_wt.zig:52  pub const out_sk`.
pub const OUT_SK: usize = 8;
/// Upstream: `cuda_gdn.zig:9-13  nk/nv/dk/dv/taps`.
pub const GDN_NK: usize = KEY_HEADS;
pub const GDN_NV: usize = VALUE_HEADS;
pub const GDN_DK: usize = 128;
pub const GDN_DV: usize = 128;
pub const GDN_TAPS: usize = 4;
/// Upstream: `cuda_gdn.zig:15  pub const conv_dim`.
pub const GDN_CONV_DIM: usize = 2 * GDN_NK * GDN_DK + GDN_NV * GDN_DV;
/// Upstream: `cuda_gdn.zig:16  pub const proj_width`.
pub const GDN_PROJ_WIDTH: usize = GDN_CONV_DIM + GDN_NV * GDN_DV + 2 * GDN_NV;
/// Upstream: `cuda_gdn.zig:17  pub const value_dim`.
pub const GDN_VALUE_DIM: usize = GDN_NV * GDN_DV;
