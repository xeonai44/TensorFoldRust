//! Host planning for GPU-side BF16 logit gather and keyed `sample.cu` draw scratch.
//!
//! Port of `zig/src/families/hy4_flash/fp8/sample.zig` (145 lines). The host
//! `LogitMode`, `isFastSampled` decision and scratch byte arithmetic are
//! ported; `Scratch`'s device allocations, `prepare` and `draw` are CUDA
//! runtime and stay out.
#![allow(non_upper_case_globals)]

/// Upstream: `sample.zig:12  pub const LogitMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LogitMode {
    FullF32 = 0,
    Greedy = 1,
    SampleBf16 = 2,
}

/// The stream fields `isFastSampled` reads.
///
/// Upstream: `core/lanes/stream.zig` `Stream` subset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StreamSampling {
    pub logprobs: Option<u8>,
    pub penalties_active: bool,
    pub mask_len: usize,
    pub sampling_temperature: Option<f64>,
}

/// True when `s` can draw directly on GPU via `sample.cu` (positive temperature, no logprobs/penalties/mask).
///
/// Upstream: `sample.zig:15  pub fn isFastSampled`.
#[must_use]
pub fn is_fast_sampled(s: &StreamSampling) -> bool {
    if s.logprobs.is_some() || s.penalties_active || s.mask_len != 0 {
        return false;
    }
    matches!(s.sampling_temperature, Some(t) if t > 0.0)
}

/// Upstream `cuda/sample.zig:84  pub const row_scratch = 2 * 1024 * 4`.
pub const row_scratch: usize = 2 * 1024 * 4;

/// Device byte counts `Scratch.init` allocates.
///
/// Upstream: `sample.zig:34  Scratch.init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    pub bf16_local: usize,
    pub bf16_stage: Option<usize>,
    pub bf16_full: Option<usize>,
    pub rules: usize,
    pub meta: usize,
    pub tok: usize,
    pub nonfinite: usize,
    pub scratch: usize,
}

/// Upstream `cuda/sample.zig:22  pub const Rule` is an `extern struct`; the
/// host scratch plan only needs its size. The fields are the sampling rule's
/// scalar words in upstream order; see `cuda/sample.zig` (device layout).
pub const RULE_BYTES: usize = 48;

#[must_use]
pub fn scratch_plan(max_batch: usize, vocab: usize, vocab_local: usize, world: usize) -> ScratchPlan {
    let (stage, full) = if world > 1 {
        (
            Some(world * max_batch * vocab_local * 2),
            Some(max_batch * vocab * 2),
        )
    } else {
        (None, None)
    };
    ScratchPlan {
        bf16_local: max_batch * vocab_local * 2,
        bf16_stage: stage,
        bf16_full: full,
        rules: max_batch * RULE_BYTES,
        meta: max_batch * 4,
        tok: max_batch * 4,
        nonfinite: 4,
        scratch: max_batch * row_scratch,
    }
}

/// Why `Scratch.draw` refuses its arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadStepShape,
}

/// Upstream `Sample.Scratch.draw` shape guard before enqueueing device work.
///
/// Upstream: `sample.zig:131  Scratch.draw`.
///
/// # Errors
/// `BadStepShape` when there are no rows, too many rows, mismatched metas or a
/// short output slice.
pub fn check_draw_shape(
    rules_len: usize,
    max_batch: usize,
    metas_len: usize,
    out_len: usize,
) -> Result<(), Error> {
    if rules_len == 0 || rules_len > max_batch || metas_len != rules_len || out_len < rules_len {
        return Err(Error::BadStepShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream's single test only referenced declarations, which
    /// need CUDA here): fast-sampled decision table and scratch byte counts.
    #[test]
    fn port_added_fast_sampled_decision() {
        let base = StreamSampling {
            logprobs: None,
            penalties_active: false,
            mask_len: 0,
            sampling_temperature: Some(0.7),
        };
        assert!(is_fast_sampled(&base));
        assert!(!is_fast_sampled(&StreamSampling {
            sampling_temperature: Some(0.0),
            ..base
        }));
        assert!(!is_fast_sampled(&StreamSampling {
            sampling_temperature: None,
            ..base
        }));
        assert!(!is_fast_sampled(&StreamSampling {
            logprobs: Some(1),
            ..base
        }));
        assert!(!is_fast_sampled(&StreamSampling {
            penalties_active: true,
            ..base
        }));
        assert!(!is_fast_sampled(&StreamSampling {
            mask_len: 3,
            ..base
        }));
    }

    /// Port-added: scratch sizes for world 1 and world > 1 and draw shape guard.
    #[test]
    fn port_added_scratch_plan_and_draw_shape() {
        let one = scratch_plan(64, 120_832, 120_832, 1);
        assert_eq!(one.bf16_local, 64 * 120_832 * 2);
        assert_eq!(one.bf16_stage, None);
        assert_eq!(one.bf16_full, None);
        assert_eq!(one.nonfinite, 4);
        assert_eq!(one.scratch, 64 * row_scratch);
        let two = scratch_plan(64, 120_832, 60_416, 2);
        assert_eq!(two.bf16_stage, Some(2 * 64 * 60_416 * 2));
        assert_eq!(two.bf16_full, Some(64 * 120_832 * 2));
        assert!(check_draw_shape(4, 64, 4, 4).is_ok());
        assert!(check_draw_shape(0, 64, 0, 0).is_err());
        assert!(check_draw_shape(65, 64, 65, 65).is_err());
        assert!(check_draw_shape(4, 64, 3, 4).is_err());
        assert!(check_draw_shape(4, 64, 4, 3).is_err());
    }
}
