//! Span views of a ModelOpt draft head: the stored tiles, on the whole
//! head's K slices, for NVFP4 and plain FP8.
//!
//! Port of `zig/src/families/qwen3_5/cuda_draft_ql_span.zig` (48 lines,
//! no inline tests).
//!
//! Labelled adaptation: upstream takes `cuda.qlinear.Weight`, a union whose
//! `.nvfp4`/`.fp8` variants carry a `cuda.qmmf.Weight`; the Rust `cuda`
//! crate's `qlinear::Weight` only carries `Affine4`/`Fp8g` so far. The port
//! therefore works on `qmmf::Weight` directly, matching its `mode` field to
//! the upstream union variants (`Fp4` = `.nvfp4`, `Fp8` = `.fp8`) and
//! returning `None` for the other modes exactly as upstream does for their
//! union variants. `from.saturating_add(n)` and `checked_sub` are labelled
//! safe forms of the upstream usize arithmetic.

use tensorfold_core::environment_read;

use tensorfold_cuda::qmmf::{self, Mode, Weight};

/// `TF_DFLASH_QL_SPAN=1` drafts a ModelOpt head over the spans; off by
/// default (`cuda_draft_ql_span.zig:8 enabled`).
#[must_use]
pub fn enabled() -> bool {
    environment_read::read::<bool>("TF_DFLASH_QL_SPAN", false).unwrap_or(false)
}

/// Rows `[from, from + n)` of a packed FP4 or FP8 weight, `from` on a 64-row
/// tile, summing in the whole weight's slices (`cuda_draft_ql_span.zig:13 view`).
#[must_use]
pub fn view(q: Weight, from: usize, n: usize) -> Option<Weight> {
    if from % qmmf::GROUP != 0
        || n == 0
        || from.saturating_add(n) > q.n as usize
        || (q.k as usize) % qmmf::GROUP != 0
    {
        return None;
    }
    let mut out = q;
    match q.mode {
        Mode::Fp4 => {
            out.codes = q.codes + (from as u64) * u64::from(q.k) / 2;
            out.scales = q.scales + (from as u64) * u64::from(q.k) / 16;
        }
        Mode::Fp8 => out.codes = q.codes + (from as u64) * u64::from(q.k),
        // a short view of these can select another tile kernel
        Mode::Mxfp8 | Mode::Fp8g | Mode::Bf16 => return None,
    }
    out.n = n as u32;
    out.npad = (n.div_ceil(128) * 128) as u32;
    qmmf::pinned(out, qmmf::slices(q)).ok()
}

/// The first span and the tiles holding the tail span
/// (`cuda_draft_ql_span.zig:29 Views`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Views {
    pub first: Weight,
    pub tail: Weight,
}

/// The first span and the tiles holding the tail span, or none when this head
/// must stay whole (`cuda_draft_ql_span.zig:32 views`).
#[must_use]
pub fn views(w: Weight, first_n: usize, tail_at: usize, vocab: usize) -> Option<Views> {
    match w.mode {
        Mode::Fp4 => {
            if w.n as usize != vocab {
                return None;
            }
            let first = view(w, 0, first_n)?;
            let tail_len = (w.n as usize).checked_sub(tail_at)?;
            let tail = view(w, tail_at, tail_len)?;
            Some(Views { first, tail })
        }
        Mode::Fp8 => {
            if w.n as usize != vocab || w.act != 0.0 {
                return None;
            }
            let first = view(w, 0, first_n)?;
            let tail_len = (w.n as usize).checked_sub(tail_at)?;
            let tail = view(w, tail_at, tail_len)?;
            Some(Views { first, tail })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(mode: Mode, codes: u64, scales: u64, n: u32, k: u32, npad: u32) -> Weight {
        Weight::new(mode, codes, scales, n, k, npad)
    }

    /// Port-added (upstream has no tests): FP4/FP8 tile offsets, padding and
    /// the pinned slice inherited from the whole head; every refusal.
    #[test]
    fn view_and_views_offsets_padding_and_refusals() {
        // FP4 head: 256 rows x 512 inputs; a tail view at 64 rows.
        let fp4 = packed(Mode::Fp4, 1_000, 2_000, 256, 512, 256);
        let v = view(fp4, 64, 128).expect("view");
        assert_eq!(v.codes, 1_000 + 64 * 512 / 2);
        assert_eq!(v.scales, 2_000 + 64 * 512 / 16);
        assert_eq!(v.n, 128);
        assert_eq!(v.npad, 128);
        assert_eq!(v.sk, qmmf::slices(fp4));
        // not on a 64-row tile, empty, past the end, bad k
        assert!(view(fp4, 32, 64).is_none());
        assert!(view(fp4, 0, 0).is_none());
        assert!(view(fp4, 192, 128).is_none());
        assert!(view(packed(Mode::Fp8, 0, 0, 128, 96, 128), 0, 64).is_none());
        // FP8 offsets move only codes
        let fp8 = packed(Mode::Fp8, 5_000, 6_000, 256, 256, 256);
        let v = view(fp8, 128, 64).expect("fp8 view");
        assert_eq!(v.codes, 5_000 + 128 * 256);
        assert_eq!(v.scales, 6_000);
        // other modes refuse
        for mode in [Mode::Mxfp8, Mode::Fp8g, Mode::Bf16] {
            assert!(view(packed(mode, 0, 0, 256, 256, 256), 0, 64).is_none());
        }
        // views: first span + tail spanning the rest
        let both = views(fp4, 128, 128, 256).expect("views");
        assert_eq!(both.first.n, 128);
        assert_eq!(both.first.codes, 1_000);
        assert_eq!(both.tail.n, 128);
        assert_eq!(both.tail.codes, 1_000 + 128 * 512 / 2);
        // wrong vocabulary, FP8 with an activation scale, and tail past the end
        assert!(views(fp4, 128, 128, 255).is_none());
        let mut scaled = fp8;
        scaled.act = 1.0;
        assert!(views(scaled, 128, 128, 256).is_none());
        assert!(views(fp4, 128, 512, 256).is_none());
        assert!(views(packed(Mode::Bf16, 0, 0, 256, 256, 256), 128, 128, 256).is_none());
    }
}
