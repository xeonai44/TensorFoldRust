//! Qwen3.8 Flash Next (qwen4_exp) XPU Engine adapter for `native/xpu_lane.zig`
//! and standalone `xpu-flashnext`.
//!
//! Port of `zig/src/families/flashnext/xpu_engine.zig:1-448`'s host planning:
//! the `TpShape` sharding geometry, the token-id admission check, the engine
//! options' defaults and median helper, and the five named inline tests plus
//! the host module-link walk. The Level Zero `Engine`, `Runner` and forward
//! passes (`xpu_engine.zig:34-336`) stay with the XPU runtime.

use crate::xpu_shape::{Shape, FLASH_NEXT};

/// The geometry module alias upstream reaches through `xpu_load`.
pub mod geometry {
    pub use crate::xpu_shape::{Shape, FLASH_NEXT, QWEN4_FP8};
}

/// Upstream: `xpu_load.zig` / `xpu_store.zig` model constants.
pub const LAYERS_N: usize = FLASH_NEXT.layers;
pub const LINEAR_N: usize = 36;
pub const ATTN_N: usize = 12;
pub const DIMS: usize = 2560;
pub const STREAMS: usize = 4;
pub const WIDE: usize = STREAMS * DIMS;
pub const LOW: usize = 320;
pub const EPS: f32 = 1e-6;
pub const VOCAB: usize = 248_320;
pub const EXPERTS_N: usize = 512;
pub const TOPK: usize = 10;
pub const SLOTS: usize = 11;
pub const MOE_W: usize = 640;
pub const Q_HEADS: usize = 24;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;
pub const HALF: usize = 32;
pub const INDEX_RATIO: usize = 4;
pub const INDEX_TOP: usize = 512;
pub const INDEX_IDW: usize = INDEX_TOP * INDEX_RATIO + INDEX_RATIO;
pub const MAX_ATTN_SLICES: usize = 65;
pub const PLE_LAYER: usize = 1;
pub const PLE_TAIL_N: usize = 9;
pub const GDN_TAPS: usize = 4;
pub const MAX_TP: usize = 4;
pub const MAX_VERIFY_ROWS: usize = 16;
pub const CHUNK_ROWS: usize = 64;
pub const DEFAULT_SOLO_ROWS: usize = 2048;
pub const MAX_CHUNK_ROWS: usize = 2048;
pub const ATTN_TILE_ROWS: usize = 64;

/// The adapter's refusals (xpu_engine/xpu_load's error set names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTpDegree,
    Qwen4Fp8RequiresTp2Or4,
    InvalidTokenId,
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTpDegree => "InvalidTpDegree",
            Error::Qwen4Fp8RequiresTp2Or4 => "Qwen4Fp8RequiresTp2Or4",
            Error::InvalidTokenId => "InvalidTokenId",
            Error::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for Error {}

/// Token ids admitted before any upload: every id below the vocabulary
/// (xpu_engine.zig:352's `fwd.ops.checkIds`).
///
/// # Errors
/// [`Error::InvalidTokenId`] for an id at or past [`VOCAB`].
pub fn check_ids(ids: &[u32]) -> Result<(), Error> {
    if ids.iter().any(|&id| id as usize >= VOCAB) {
        return Err(Error::InvalidTokenId);
    }
    Ok(())
}

/// The TP sharding geometry (xpu_store.zig:61 TpShape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpShape {
    pub model: Shape,
    pub tp: usize,
    pub nk: usize,
    pub nv: usize,
    pub gdn_conv: usize,
    pub gdn_pw: usize,
    pub gdn_vdim: usize,
    pub nq: usize,
    pub nkv: usize,
    pub attn_pw: usize,
    pub attn_odim: usize,
    pub local_e: usize,
    pub sh_w: usize,
    pub vocab_per: usize,
}

impl TpShape {
    /// Upstream: `xpu_store.zig:77  forTp` over the Flash Next image.
    ///
    /// # Errors
    /// [`Error::InvalidTpDegree`] unless tp is 1, 2 or 4.
    pub fn for_tp(tp: usize) -> Result<TpShape, Error> {
        TpShape::for_model(FLASH_NEXT, tp)
    }

    /// Upstream: `xpu_store.zig:81  forModel`.
    ///
    /// # Errors
    /// [`Error::Qwen4Fp8RequiresTp2Or4`] for fp8 at tp 1, or
    /// [`Error::InvalidTpDegree`] unless tp is 1, 2 or 4.
    pub fn for_model(model: Shape, tp: usize) -> Result<TpShape, Error> {
        if model.fp8 && tp == 1 {
            return Err(Error::Qwen4Fp8RequiresTp2Or4);
        }
        if tp != 1 && tp != 2 && tp != 4 {
            return Err(Error::InvalidTpDegree);
        }
        let nk = 16 / tp;
        let nv = model.v_heads / tp;
        let gdn_conv = 2 * nk * 128 + nv * 128;
        let gdn_vdim = nv * 128;
        let gdn_pw = gdn_conv + gdn_vdim + 2 * nv;
        let nq = model.q_heads / tp;
        let nkv = if tp == 1 { 2 } else { 1 };
        let attn_pw = nq * 512 + 2 * nkv * 256 + 640;
        let attn_odim = nq * 256;
        Ok(TpShape {
            model,
            tp,
            nk,
            nv,
            gdn_conv,
            gdn_pw,
            gdn_vdim,
            nq,
            nkv,
            attn_pw,
            attn_odim,
            local_e: model.experts as usize / tp,
            sh_w: model.expert_width as usize / tp,
            vocab_per: VOCAB / tp,
        })
    }

    /// Lower bound before buffer allocation (xpu_store.zig:111
    /// fp8WeightFloor).
    #[must_use]
    pub fn fp8_weight_floor(&self) -> usize {
        let model = self.model;
        let expert_values = model.hidden as usize * model.expert_width as usize;
        let experts = model.layers
            * self.local_e
            * 3
            * (expert_values + expert_values / (128 * 128) * 4);
        let embedding_and_head = (VOCAB + self.vocab_per) * model.hidden as usize * 2;
        experts + embedding_and_head
    }

    /// Upstream: `xpu_store.zig:120  pairedPartials`.
    #[must_use]
    pub fn paired_partials(&self) -> bool {
        self.model.fp8 && self.tp == 2
    }

    /// Upstream: `xpu_store.zig:124  draftSlice`.
    #[must_use]
    pub fn draft_slice(&self, rk: usize, total: usize) -> (usize, usize) {
        let per = total.div_ceil(self.tp);
        let lo = total.min(rk * per);
        let hi = total.min(lo + per);
        (lo, hi - lo)
    }
}

/// The engine's options (xpu_engine.zig:23 Options).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub context: usize,
    pub tp: usize,
    pub mtp: bool,
    pub busy_rows: u32,
    pub solo_rows: u32,
    pub mtp_drafts: u32,
    pub mtp_conf: f64,
    pub host_cache: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            context: 16384,
            tp: 4,
            mtp: true,
            busy_rows: CHUNK_ROWS as u32,
            solo_rows: DEFAULT_SOLO_ROWS as u32,
            mtp_drafts: 6,
            mtp_conf: -0.4,
            host_cache: false,
        }
    }
}

/// The median of `v` (sorts in place; xpu_engine.zig:18 median).
pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    v[v.len() / 2]
}

/// The row caps `Engine::init` clamps to the runner's chunk capacity
/// (xpu_engine.zig:53-55).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clamped {
    pub busy_rows: u32,
    pub solo_rows: u32,
    pub mtp_drafts: u32,
}

#[must_use]
pub fn clamp_options(o: Options, chunk_cap: u32) -> Clamped {
    let clamp_rows = |r: u32| r.max(1).min(chunk_cap);
    Clamped {
        busy_rows: clamp_rows(o.busy_rows),
        solo_rows: clamp_rows(o.solo_rows),
        mtp_drafts: o.mtp_drafts.clamp(1, 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu_ple::{self as ple, Hash, HashArgs};
    use crate::xpu_shape::QWEN4_FP8;
    use crate::xpu_weights::PackJob;

    /// Mirrors xpu_engine.zig:337.
    #[test]
    fn flashnext_xpu_tp_1_2_4_sharding_geometry_and_invalid_degree_refusal() {
        assert_eq!(Err(Error::InvalidTpDegree), TpShape::for_tp(0));
        assert_eq!(Err(Error::InvalidTpDegree), TpShape::for_tp(3));
        let s1 = TpShape::for_tp(1).unwrap();
        let s2 = TpShape::for_tp(2).unwrap();
        let s4 = TpShape::for_tp(4).unwrap();
        assert_eq!(512, s1.local_e);
        assert_eq!(256, s2.local_e);
        assert_eq!(128, s4.local_e);
        assert_eq!(2, s1.nkv);
        assert_eq!(1, s2.nkv);
        assert_eq!(1, s4.nkv);
        assert_eq!(VOCAB, s4.vocab_per * 4);
    }

    /// Mirrors xpu_engine.zig:352.
    #[test]
    fn flashnext_xpu_token_ids_at_or_past_vocab_are_refused_before_upload() {
        check_ids(&[0, 1, VOCAB as u32 - 1]).unwrap();
        assert_eq!(Err(Error::InvalidTokenId), check_ids(&[VOCAB as u32]));
        assert_eq!(
            Err(Error::InvalidTokenId),
            check_ids(&[42, VOCAB as u32 + 7])
        );
    }

    /// Mirrors xpu_engine.zig:358.
    #[test]
    fn flashnext_xpu_ple_n_gram_hash_resets_across_eos_boundary() {
        let h = Hash::init(HashArgs {
            vocab: 248_320,
            ngram: 3,
            per: 2,
            base: 1009,
            divisor: 2,
            shards: 4,
            seed: 9973,
            eos: 248_044,
            ple_dim: 2560,
            ple_index: 1,
        })
        .unwrap();
        let mut a = [0i64; 4];
        let mut b = [0i64; 4];
        ple::last_ids(&h, &[111, 248_044], 77, &mut a).unwrap();
        ple::last_ids(&h, &[248_044, 248_044], 77, &mut b).unwrap();
        assert_eq!(b, a);
    }

    /// Mirrors xpu_engine.zig:378.
    #[test]
    fn flashnext_xpu_pack_job_packs_16_column_coalesced_dpas_tiles_and_zero_pads_partial_tail_columns() {
        const N: usize = 19;
        const GROUPS: usize = 2;
        const NB_TOTAL: usize = 2;
        let n = N;
        let groups = GROUPS;
        let nb_total = NB_TOTAL;
        let mut w_in = [0u32; N * GROUPS * 4];
        let mut s_in = [0u16; N * GROUPS];
        let mut b_in = [0u16; N * GROUPS];
        for col in 0..N {
            for g in 0..GROUPS {
                s_in[col * groups + g] = (col * 10 + g + 1) as u16;
                b_in[col * groups + g] = (col * 20 + g + 3) as u16;
                for q in 0..4 {
                    w_in[(col * groups + g) * 4 + q] = ((col + 1) * 1000 + g * 100 + q) as u32;
                }
            }
        }
        let w_bytes: Vec<u8> = w_in.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = s_in.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_in.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut w_out = [0xdead_beefu32; NB_TOTAL * GROUPS * 64];
        let mut s_out = [0xffffu16; NB_TOTAL * GROUPS * 16];
        let mut b_out = [0xffffu16; NB_TOTAL * GROUPS * 16];
        {
            let mut job = PackJob {
                w_in: &w_bytes,
                s_in: &s_bytes,
                b_in: &b_bytes,
                w_out: &mut w_out,
                s_out: &mut s_out,
                b_out: &mut b_out,
                n,
                groups,
                nb_total,
                per: 1,
            };
            job.pack_range(0, nb_total);
        }
        for nb in 0..nb_total {
            for g in 0..groups {
                let tg = nb * groups + g;
                for lane in 0..16 {
                    let col = nb * 16 + lane;
                    if col < n {
                        assert_eq!((col * 10 + g + 1) as u16, s_out[tg * 16 + lane]);
                        assert_eq!((col * 20 + g + 3) as u16, b_out[tg * 16 + lane]);
                        for q in 0..4 {
                            assert_eq!(
                                ((col + 1) * 1000 + g * 100 + q) as u32,
                                w_out[tg * 64 + q * 16 + lane]
                            );
                        }
                    } else {
                        assert_eq!(0, s_out[tg * 16 + lane]);
                        assert_eq!(0, b_out[tg * 16 + lane]);
                        for q in 0..4 {
                            assert_eq!(0, w_out[tg * 64 + q * 16 + lane]);
                        }
                    }
                }
            }
        }
    }

    /// Mirrors xpu_engine.zig:423.
    #[test]
    fn qwen4_fp8_rank_geometry() {
        let model = QWEN4_FP8;
        assert_eq!(
            Err(Error::Qwen4Fp8RequiresTp2Or4),
            TpShape::for_model(model, 1)
        );
        for tp in [2usize, 4] {
            let shape = TpShape::for_model(model, tp).unwrap();
            assert_eq!(32 / tp, shape.nv);
            assert_eq!(16 / tp, shape.nq);
            assert_eq!(1, shape.nkv);
            assert_eq!(256 / tp, shape.local_e);
            assert_eq!(512 / tp, shape.sh_w);
            let partitions: usize = if shape.paired_partials() { 2 } else { 1 };
            assert_eq!(64, shape.local_e / partitions);
            assert_eq!(128, shape.sh_w / partitions);
            assert_eq!(1024, shape.gdn_vdim / partitions);
            assert_eq!(1024, shape.attn_odim / partitions);
        }
        assert!(!TpShape::for_tp(2).unwrap().paired_partials());
    }

    /// Stand-in for xpu_engine.zig:443's anonymous imports of the XPU shape
    /// and host tests (port-added), pinning the planning pieces linked here.
    #[test]
    fn the_xpu_host_planning_modules_are_linked() {
        assert_eq!(FLASH_NEXT.layers, 48);
        assert_eq!(QWEN4_FP8.layers, 40);
        assert_eq!(crate::xpu_shape::FLASH_NEXT, FLASH_NEXT);
        assert_eq!(Options::default().tp, 4);
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(
            clamp_options(
                Options {
                    busy_rows: 0,
                    solo_rows: 1 << 20,
                    mtp_drafts: 99,
                    ..Options::default()
                },
                64
            ),
            Clamped {
                busy_rows: 1,
                solo_rows: 64,
                mtp_drafts: 15
            }
        );
        assert_eq!(TpShape::for_tp(2).unwrap().draft_slice(1, 5), (3, 2));
        let shape: Shape = geometry::QWEN4_FP8;
        assert_eq!(shape.wide(), 8192);
    }
}
