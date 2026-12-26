//! Scratch buffer layout, stream KV context, and attention builder for
//! SenseNova MTP.
//!
//! Port of the host layout half of `zig/src/families/qwen27/sn_mtp_scratch.zig`
//! (388 lines): the scratch field order/sizes, batch caps, item records and
//! held-token population. The Metal context, attention build and launch
//! helpers stay device-bound gaps.

use crate::config::Config;

/// Upstream: `sn_mtp_scratch.zig:12  pub const max_depth`.
pub const MAX_DEPTH: u32 = 4;
/// Upstream: `sn_mtp_scratch.zig:13  pub const batch_cap`.
pub const BATCH_CAP: u32 = 2048;
/// Upstream: `sn_mtp_scratch.zig:14  pub const batch_streams`.
pub const BATCH_STREAMS: u32 = 16;

/// Input hidden states slice passed to `Mtp.absorb` (layer `layers - 1`
/// pre-final-norm output).
///
/// Upstream: `sn_mtp_scratch.zig:18  pub const Features`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub buffer: usize,
    pub offset: usize,
    pub rows: u32,
    pub row_bytes: u32,
    pub host: bool,
}

/// Upstream: `sn_mtp_scratch.zig:26  pub const AbsorbItem`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsorbItem<'a> {
    pub stream: usize,
    pub features: Features,
    pub start: u64,
    pub follow: &'a [u32],
    pub rows: Option<&'a [u32]>,
    pub propose: bool,
    pub prompt_only: bool,
}

/// Upstream: `sn_mtp_scratch.zig:37  pub const HoldItem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HoldItem {
    pub stream: usize,
    pub pending: u32,
    pub position: u64,
    pub depth: u32,
}

/// The 25 scratch fields, in upstream's order.
///
/// Upstream: `sn_mtp_scratch.zig:51  pub const ScratchField`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum ScratchField {
    Ids = 0,
    Pos,
    Kept,
    Hin,
    Planes,
    Cat,
    H,
    X,
    Qg,
    KvRaw,
    K,
    V,
    NormQ,
    Query,
    NormK,
    RotK,
    AttnOut,
    R,
    Gu,
    Act,
    DummyDims,
    DummySums,
    Logits,
    ChainPos,
    Gather,
}

/// Upstream: `sn_mtp_scratch.zig:79  pub const scratch_count`.
pub const SCRATCH_COUNT: usize = 25;

/// Upstream: `sn_mtp_scratch.zig:83  pub fn scratchSizes`.
#[must_use]
pub fn scratch_sizes(c: &Config, rows: u32) -> [usize; SCRATCH_COUNT] {
    let r = rows as usize;
    let h = c.hidden;
    let kv = c.kv_dim();
    let qd = c.heads * c.head_dim;
    let inter = c.intermediate;
    let depth = MAX_DEPTH as usize;
    let streams = BATCH_STREAMS as usize;
    [
        r * 4,
        r * 4,
        r * 4,
        r * h * 2,
        2 * r * h * 2,
        r * 2 * h * 2,
        r * h * 2,
        r * h * 2,
        r * 2 * qd * 2,
        16,
        r * kv * 2,
        r * kv * 2,
        r * qd * 2,
        r * qd * 2,
        r * kv * 2,
        r * kv * 2,
        r * qd * 2,
        r * h * 2,
        r * 2 * inter * 2,
        r * inter * 2,
        (depth + 1) * 16,
        r.max(16) * inter.div_ceil(64) * 4,
        streams * c.vocab * 2,
        depth * streams * 4,
        r * h * 2,
    ]
}

/// One pick read from `picks_buf` (upstream `round_gpu.contract.Pick`'s
/// `token` and `nonfinite` fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pick {
    pub token: u32,
    pub nonfinite: u32,
}

/// The held tokens a `populateHeld` call writes: each pick's token when
/// finite and inside the vocabulary, else the previous held token (starting
/// from `pending`).
///
/// Upstream: `sn_mtp_scratch.zig:305  pub fn populateHeld`.
#[must_use]
pub fn held_tokens(pending: u32, depth: u32, vocab: usize, picks: &[Pick]) -> Vec<u32> {
    let mut prev = pending;
    let mut out = Vec::with_capacity(depth as usize);
    for d in 0..depth as usize {
        let tok = match picks.get(d) {
            Some(p) if p.nonfinite == 0 && (p.token as usize) < vocab => p.token,
            _ => prev,
        };
        out.push(tok);
        prev = tok;
    }
    out
}

/// Upstream: `sn_mtp_scratch.zig:83` has no test for the field table; this
/// helper names a field's index.
impl ScratchField {
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> Config {
        let mut c = Config::default_with(
            4096, 12288, 1, 248320, 16, 4, 256, 4, 4, 256, 256, 1,
        );
        c.eps = 1e-6;
        c.rope_dims = 256;
        c.rope_theta = 1e6;
        c
    }

    /// Mirrors sn_mtp_scratch.zig:374: mtp scratch batch cap and row sizing.
    #[test]
    fn mtp_scratch_batch_cap_and_row_sizing() {
        assert_eq!(2048, BATCH_CAP);
        let cfg = test_config();
        let s128 = scratch_sizes(&cfg, 128);
        let s2048 = scratch_sizes(&cfg, 2048);
        let ids = ScratchField::Ids.index();
        let planes = ScratchField::Planes.index();
        let kv_raw = ScratchField::KvRaw.index();
        let k = ScratchField::K.index();
        let v = ScratchField::V.index();
        assert_eq!(s128[ids] * 16, s2048[ids]);
        assert_eq!(s128[planes] * 16, s2048[planes]);
        let kv = cfg.kv_dim();
        assert_eq!(25, SCRATCH_COUNT);
        assert_eq!(16, s128[kv_raw]);
        assert_eq!(128 * kv * 2, s128[k]);
        assert_eq!(128 * kv * 2, s128[v]);
        assert_eq!(2048 * kv * 2, s2048[k]);
        assert_eq!(2048 * kv * 2, s2048[v]);
    }

    /// Port-added: held tokens fall back to the previous token for
    /// non-finite or out-of-vocabulary picks, as `populateHeld` does.
    #[test]
    fn port_added_held_tokens_fall_back_on_bad_picks() {
        let picks = [
            Pick {
                token: 7,
                nonfinite: 0,
            },
            Pick {
                token: 9,
                nonfinite: 1,
            },
            Pick {
                token: 500,
                nonfinite: 0,
            },
            Pick {
                token: 3,
                nonfinite: 0,
            },
        ];
        assert_eq!(vec![7, 7, 7, 3], held_tokens(11, 4, 100, &picks));
        assert_eq!(vec![11, 11], held_tokens(11, 2, 100, &[]));
        assert_eq!(4, MAX_DEPTH);
        assert_eq!(16, BATCH_STREAMS);
    }
}
