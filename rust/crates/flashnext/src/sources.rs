//! FlashNext's embedded kernel sources: the glue kernels the replay run
//! launches (fz_kv_write, the argmaxes, the bcast add, the PLE ids, the
//! kept-copy, the accept, the copy-draft lookup, the repacks, the touch),
//! the full-width routed experts (FZ_XNEW), and the hyper-connection's up
//! projection (fz_hc_up).
//!
//! Port of the three source strings at the head of
//! `zig/src/families/flashnext/replay.zig` (glue_source lines 43-250,
//! xnew_source 254-800, hc_up_source 808-881) — the same Metal text,
//! extracted byte-for-byte into `kernels/metal/flashnext/` and embedded
//! with `include_str!` where upstream has the Zig multiline strings.

/// Upstream: replay.zig:43  glue_source.
pub const GLUE: &str = include_str!("../../../kernels/metal/flashnext/fz_glue.metal");

/// Upstream: replay.zig:254  xnew_source.
pub const XNEW: &str = include_str!("../../../kernels/metal/flashnext/fz_xnew.metal");

/// Upstream: replay.zig:808  hc_up_source.
pub const HC_UP: &str = include_str!("../../../kernels/metal/flashnext/fz_hc_up.metal");

/// Upstream: replay.zig:18-28 — the pinned FlashNext runner dimensions.
pub const D: usize = 2560;
pub const WIDE: usize = 4 * D;
pub const LAYERS: usize = 48;
pub const VOCAB: usize = 248320;
/// keys an attention layer holds in this runner
pub const CAP: usize = 262144;
pub const PLE_TAIL: usize = 9;
pub const GROUPS: usize = 8;
/// a decode window's rows at most
pub const MAXR: usize = 16;
/// a DeltaNet conv state row (bytes)
pub const CS_ROW: usize = 3 * WIDE * 2;
/// a DeltaNet recurrent state row (bytes)
pub const SO_ROW: usize = 48 * 128 * 128 * 4;

/// GPU-side rounds: a ring entry's words (keep, source, match length, up to
/// 17 tokens), the arena's history length. Upstream: replay.zig:1458-1468.
pub const RING_WORDS: usize = 20;
pub const AR_HLEN: usize = 800;
/// The arena's words, and where its metadata blocks start.
pub const AR_WORDS: usize = 1024;
pub const AR_POS: usize = 4;
pub const AR_NK: usize = 20;
pub const AR_KV: usize = 36;
pub const AR_ABS_POS: usize = 40;
pub const AR_ABS_NK: usize = 56;
pub const AR_ABS_KV: usize = 72;
pub const AR_CHAIN: usize = 76;
pub const AR_CHAIN_STRIDE: usize = 36;

pub const SELECT: &str = include_str!("../../../kernels/metal/prefill/fn_select.metal");

pub const GDN: &str = include_str!("../../../kernels/metal/decode/fn_gdn.metal");

/// The hyper-connection stream RMS (upstream `ks.core_stream_rinv`), shared
/// by the rows-hc source.
pub const STREAM_RINV: &str = include_str!("../../../kernels/metal/core/stream_rinv.metal");

/// The rows-mode hyper-connection kernels (upstream
/// `ks.flashnext_rows_hc = core_stream_rinv ++ decode/fn_rows_hc.metal`).
pub const FN_ROWS_HC: &str = include_str!("../../../kernels/metal/decode/fn_rows_hc.metal");

/// The prompt chunks' tensor-unit kernels (upstream's `ks.flashnext_attn`,
/// `ks.flashnext_qmm6` and `ks.flashnext_prompt`).
pub const ATTN: &str = include_str!("../../../kernels/metal/prefill/fn_attn.metal");

pub const QMM6_A: &str = include_str!("../../../kernels/metal/prefill/qmm6_nax.metal");

pub const QMM6_B: &str = include_str!("../../../kernels/metal/prefill/qmm6_nax_b.metal");

pub const PROMPT: &str = include_str!("../../../kernels/metal/prefill/fn_prompt.metal");

/// The qmm6 pair concatenated (upstream's `++` of the two embeds).
pub fn qmm6() -> String {
    format!("{QMM6_A}{QMM6_B}")
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own pin: the three sources carry their entry points, and
    /// the runner dimensions hold.
    #[test]
    fn the_sources_carry_their_entry_points_and_the_dimensions_pin() {
        let cases: [(&str, Vec<&str>); 3] = [
            (GLUE, vec!["fz_kv_write", "fz_argmax", "fz_bcast_add", "fz_argmax_ids", "fz_ple_ids", "fz_copy_kept", "fz_mtp_take", "fz_accept", "fz_lookup", "fz_repack_w", "fz_repack_s", "fz_touch"]),
            (XNEW, vec!["fz_xgu", "fz_xdown"]),
            (HC_UP, vec!["fz_hc_up"]),
        ];
        for (src, kernels) in cases {
            for k in kernels {
                assert!(src.contains(&format!("void {k}(")), "{k} missing");
            }
        }
        assert_eq!(2560, D);
        assert_eq!(10240, WIDE);
        assert_eq!(48, LAYERS);
        assert_eq!(248320, VOCAB);
        assert_eq!(262144, CAP);
        assert_eq!(9, PLE_TAIL);
        assert_eq!(16, MAXR);
        assert_eq!(3 * 10240 * 2, CS_ROW);
        assert_eq!(48 * 128 * 128 * 4, SO_ROW);
        assert_eq!(20, RING_WORDS);
        assert_eq!(1024, AR_WORDS);
        assert_eq!(76, AR_CHAIN);
        assert_eq!(36, AR_CHAIN_STRIDE);
    }
}
