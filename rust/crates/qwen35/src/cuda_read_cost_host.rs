//! Host keep selection and forward-tail accounting for Qwen3.5's trainer.
//!
//! Port of `zig/src/families/qwen3_5/cuda_train_more.zig:26-28` (`keepFor`),
//! the `Keep` union declared at `cuda_engine.zig:52-63`, and
//! `cuda_forward.zig:244-253` (`finish`), with the two walks of
//! `cuda_read_cost_test.zig` (50 lines).
//!
//! Labelled adaptations: `engine.Keep` is a host enum without the device
//! `Draw` payload because the CUDA sampler type is unported;
//! `cuda_forward.finish`'s `anytype` engine becomes [`FinishEngine`], whose
//! hooks return `crate::Error`; the optional `hooks.Keep` pointer becomes a
//! `learning()` predicate plus defaulted no-op hook methods; and the row-tail
//! offset is checked, returning `crate::Error::QwenRowsExceeded` instead of
//! trapping on `heads > total` or an overflowing offset.

/// What a forward keeps.
///
/// Upstream: `cuda_engine.zig:52-63` `pub const Keep = union(enum)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    Last,
    Draws,
    Logits,
    Hidden,
    Rows,
    None,
}

/// Input reads consume only layer taps; loss and target passes still keep
/// the complete vocabulary head.
///
/// Upstream: `cuda_train_more.zig:26-28` `pub fn keepFor(mode: train_mode.Mode)`.
#[must_use]
pub fn keep_for(mode: tensorfold_living::train_mode::Mode) -> Keep {
    if mode == tensorfold_living::train_mode::Mode::Keys {
        Keep::Hidden
    } else {
        Keep::Logits
    }
}

/// The engine surface [`finish`] reads: the geometry, final-norm and head
/// offsets, and the norm/projection/hook operations upstream reaches through
/// `anytype`.
pub trait FinishEngine {
    /// `e.g.hidden`.
    fn hidden_width(&self) -> usize;
    /// `e.final_norm`.
    fn final_norm(&self) -> u64;
    /// `e.head`.
    fn head(&self) -> u64;
    /// `e.x`.
    fn x(&self) -> u64;
    /// `e.logits`.
    fn logits(&self) -> u64;
    /// `e.h`.
    fn h(&self) -> u64;
    /// Whether `e.learning` holds a hook (`if (e.learning) |k|`).
    fn learning(&self) -> bool {
        false
    }

    /// `e.norm(residual, weight, rows)` (`cuda_forward.zig:247`).
    ///
    /// # Errors
    /// The engine's norm refusal.
    fn norm(&mut self, residual: bool, weight: u64, rows: usize) -> Result<(), crate::Error>;

    /// `e.proj(weight, src, dst, rows, prompt)` (`cuda_forward.zig:251`).
    ///
    /// # Errors
    /// The engine's projection refusal.
    fn proj(
        &mut self,
        weight: u64,
        src: u64,
        dst: u64,
        rows: usize,
        prompt: bool,
    ) -> Result<(), crate::Error>;

    /// `k.final(e.h, total)` (`cuda_forward.zig:249`).
    ///
    /// # Errors
    /// The learning hook's refusal.
    fn final_hook(&mut self, _h: u64, _rows: usize) -> Result<(), crate::Error> {
        Ok(())
    }

    /// `hooks.logits(k, e.logits, e.stream)` (`cuda_forward.zig:252`).
    ///
    /// # Errors
    /// The learning hook's refusal.
    fn logits_hook(&mut self, _logits: u64) -> Result<(), crate::Error> {
        Ok(())
    }
}

/// Layer inputs are already kept: hidden reads need no final norm or head,
/// and a readout piece's rows no head.
///
/// Upstream: `cuda_forward.zig:244-253` `pub fn finish`.
///
/// # Errors
/// The engine op's refusal, or `crate::Error::QwenRowsExceeded` when
/// `heads > total` or the row-tail offset overflows (labelled safe
/// adaptation of Zig's unchecked `total - heads` and pointer arithmetic).
pub fn finish<E: FinishEngine>(
    e: &mut E,
    total: usize,
    heads: usize,
    hidden: bool,
    rows: bool,
    pending: bool,
) -> Result<(), crate::Error> {
    if hidden {
        return Ok(());
    }
    let final_norm = e.final_norm();
    e.norm(pending, final_norm, total)?;
    if rows {
        return Ok(());
    }
    if e.learning() {
        let h = e.h();
        e.final_hook(h, total)?;
    }
    let start = total
        .checked_sub(heads)
        .ok_or(crate::Error::QwenRowsExceeded)?;
    let width = e.hidden_width();
    let offset = start
        .checked_mul(width)
        .and_then(|v| v.checked_mul(2))
        .ok_or(crate::Error::QwenRowsExceeded)?;
    let base = e.x();
    let offset_u64 = u64::try_from(offset).map_err(|_| crate::Error::QwenRowsExceeded)?;
    let src = base
        .checked_add(offset_u64)
        .ok_or(crate::Error::QwenRowsExceeded)?;
    let head = e.head();
    let logits = e.logits();
    e.proj(head, src, logits, heads, false)?;
    if e.learning() {
        e.logits_hook(logits)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_living::train_mode::Mode;

    /// Upstream `cuda_read_cost_test.zig:15-36` `Recorder` (minus the device
    /// stream). The second walk pins `200 + 2 * 64 * 2 = 456` as the head's
    /// source offset.
    struct Recorder {
        hidden: usize,
        learning: bool,
        h: u64,
        x: u64,
        logits: u64,
        final_norm: u64,
        head: u64,
        norms: usize,
        heads: usize,
        src: u64,
        events: Vec<&'static str>,
    }

    impl Default for Recorder {
        fn default() -> Recorder {
            Recorder {
                hidden: 64,
                learning: false,
                h: 100,
                x: 200,
                logits: 300,
                final_norm: 400,
                head: 500,
                norms: 0,
                heads: 0,
                src: 0,
                events: Vec::new(),
            }
        }
    }

    impl FinishEngine for Recorder {
        fn hidden_width(&self) -> usize {
            self.hidden
        }
        fn final_norm(&self) -> u64 {
            self.final_norm
        }
        fn head(&self) -> u64 {
            self.head
        }
        fn x(&self) -> u64 {
            self.x
        }
        fn logits(&self) -> u64 {
            self.logits
        }
        fn h(&self) -> u64 {
            self.h
        }
        fn learning(&self) -> bool {
            self.learning
        }
        fn norm(&mut self, residual: bool, weight: u64, rows: usize) -> Result<(), crate::Error> {
            assert!(residual && weight == self.final_norm && rows == 3);
            self.norms += 1;
            self.events.push("norm");
            Ok(())
        }
        fn proj(
            &mut self,
            weight: u64,
            src: u64,
            dst: u64,
            rows: usize,
            prompt: bool,
        ) -> Result<(), crate::Error> {
            assert!(weight == self.head && dst == self.logits && rows == 1 && !prompt);
            self.heads += 1;
            self.src = src;
            self.events.push("proj");
            Ok(())
        }
        fn final_hook(&mut self, h: u64, rows: usize) -> Result<(), crate::Error> {
            assert_eq!(h, self.h);
            assert_eq!(rows, 3);
            self.events.push("final");
            Ok(())
        }
        fn logits_hook(&mut self, logits: u64) -> Result<(), crate::Error> {
            assert_eq!(logits, self.logits);
            self.events.push("logits");
            Ok(())
        }
    }

    /// Mirrors `cuda_read_cost_test.zig:6-13` "dense read cost: keys omit
    /// logits but target and loss scoring still need them".
    #[test]
    fn keys_omit_logits_but_target_and_loss_scoring_still_need_them() {
        let keys = keep_for(Mode::Keys);
        assert_ne!(keys, Keep::Logits);
        assert_eq!(keys, Keep::Hidden);
        assert_eq!(Keep::Logits, keep_for(Mode::Target));
        assert_eq!(Keep::Logits, keep_for(Mode::Loss));
    }

    /// Mirrors `cuda_read_cost_test.zig:37-49` "dense read cost: hidden taps
    /// skip only the output tail and a scoring pass retains it".
    #[test]
    fn hidden_taps_skip_only_the_output_tail_and_a_scoring_pass_retains_it() {
        let mut r = Recorder::default();
        finish(&mut r, 3, 1, true, false, true).unwrap();
        assert_eq!(0, r.norms);
        assert_eq!(0, r.heads);
        finish(&mut r, 3, 1, false, false, true).unwrap();
        assert_eq!(1, r.norms);
        assert_eq!(1, r.heads);
        // a readout piece's rows: the final norm, and no head
        finish(&mut r, 3, 1, false, true, true).unwrap();
        assert_eq!(2, r.norms);
        assert_eq!(1, r.heads);
        assert_eq!(456, r.src);
    }

    /// Port-added: every non-key training mode keeps the logits, mirroring
    /// `cuda_train_more.zig:27`'s `if (mode == .keys) .hidden else .logits`.
    #[test]
    fn every_non_key_mode_keeps_the_logits() {
        for mode in [
            Mode::Loss,
            Mode::Grad,
            Mode::Learn,
            Mode::Avoid,
            Mode::Seek,
            Mode::Project,
            Mode::Target,
            Mode::Prime,
        ] {
            assert_eq!(keep_for(mode), Keep::Logits, "{mode:?}");
        }
        assert_eq!(keep_for(Mode::Keys), Keep::Hidden);
    }

    /// Port-added: the learning hooks run in upstream order (`final` after
    /// the norm and before the head, `logits` after it) and skip whenever
    /// the hidden or row early return fires. Also pins the checked tail
    /// refusals for `heads > total` and an overflowing offset.
    #[test]
    fn learning_hooks_order_with_early_returns_and_checked_tail_refusals() {
        let mut r = Recorder {
            learning: true,
            ..Recorder::default()
        };
        finish(&mut r, 3, 1, false, false, true).unwrap();
        assert_eq!(vec!["norm", "final", "proj", "logits"], r.events);
        assert_eq!(456, r.src);

        let mut hidden = Recorder {
            learning: true,
            ..Recorder::default()
        };
        finish(&mut hidden, 3, 1, true, false, true).unwrap();
        assert!(hidden.events.is_empty());

        let mut rows = Recorder {
            learning: true,
            ..Recorder::default()
        };
        finish(&mut rows, 3, 1, false, true, true).unwrap();
        assert_eq!(vec!["norm"], rows.events);

        let mut under = Recorder::default();
        assert_eq!(
            finish(&mut under, 3, 4, false, false, true),
            Err(crate::Error::QwenRowsExceeded)
        );
        assert_eq!(1, under.norms);

        let mut wide = Recorder {
            hidden: usize::MAX,
            ..Recorder::default()
        };
        assert_eq!(
            finish(&mut wide, 3, 1, false, false, true),
            Err(crate::Error::QwenRowsExceeded)
        );
        assert_eq!(1, wide.norms);
    }
}
