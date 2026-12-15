//! Whole-mode lessons: pocket neurons (default), a weight edit or a probe.
//!
//! Partial port of `zig/src/living/whole.zig` (322 lines): the method the
//! environment picks and the pocket's heal path. The rest of the lesson
//! flow follows with the `Learner` state.

use std::fmt;

use crate::family::Family;
use crate::learner::Learner;
use crate::pocket::PocketHost;
use crate::pocket_forget as forgetting;
use crate::pocket_load::LoadError;
use crate::pocket_mark::RestoreError;
use crate::trainer::Trainer;

/// How a whole lesson changes the model.
///
/// Upstream: `whole.zig:9  pub const Method`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    #[default]
    Pocket,
    Edit,
    Probe,
}

/// The method the environment picks for whole lessons (`TF_SLIDE_PROBE`,
/// `TF_SLIDE_EDIT`).
///
/// Upstream: `whole.zig:12  pub fn method`.
pub fn method() -> Method {
    if std::env::var_os("TF_SLIDE_PROBE").is_some() {
        return Method::Probe;
    }
    if std::env::var_os("TF_SLIDE_EDIT").is_some() {
        return Method::Edit;
    }
    Method::Pocket
}

/// Why healing failed.
///
/// Upstream: `whole.zig`'s error set.
#[derive(Debug)]
pub enum HealError<E> {
    /// The last save wrote different values.
    SavedDifferently,
    /// The last save's outcome is unknown.
    SaveUncertain,
    /// The pocket load's refusal.
    Load(LoadError<E>),
    /// The checkpoint restore's refusal.
    Restore(RestoreError<E>),
    /// The delete's put-back refused.
    Forget(forgetting::ForgetError<E>),
}

impl<E: fmt::Display> fmt::Display for HealError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HealError::SavedDifferently => f.write_str("pocket saved differently"),
            HealError::SaveUncertain => f.write_str("pocket save uncertain"),
            HealError::Load(e) => write!(f, "{e}"),
            HealError::Restore(e) => write!(f, "{e}"),
            HealError::Forget(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for HealError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HealError::Load(e) => Some(e),
            HealError::Restore(e) => Some(e),
            HealError::Forget(e) => Some(e),
            HealError::SavedDifferently | HealError::SaveUncertain => None,
        }
    }
}

/// Whether the device lacks a put-back the pocket holds: replies are
/// refused until [`heal`] lands it.
///
/// Upstream: `whole.zig:226  pub fn stale`.
pub fn stale<T: Trainer>(l: &Learner<T>) -> bool {
    l.method == Method::Pocket
        && (l.pockets.save_pending
            || l.pockets.saved_mismatch
            || l.pockets.retire_pending
            || l.pockets.restore_pending
            || forgetting::stale(&l.pockets))
}

/// An unresolved whole-checkpoint save refuses reopening.
///
/// Upstream: `whole.zig:209  pub fn heal`.
///
/// # Errors
/// An uncertain previous save, or the put-back's failure.
pub fn heal<T: Trainer, H: crate::pocket_forget::ForgetHost>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<(), HealError<<H as PocketHost>::Error>> {
    if l.method != Method::Pocket {
        return Ok(());
    }
    if l.pockets.saved_mismatch {
        return Err(HealError::SavedDifferently);
    }
    if l.pockets.save_pending {
        return Err(HealError::SaveUncertain);
    }
    heal_live(l, host, family)
}

/// Explicit save retries may reconcile disk uncertainty; device restoration
/// must still complete first.
///
/// Upstream: `whole.zig:217  pub fn healLive`.
///
/// # Errors
/// The put-back's failure.
pub fn heal_live<T: Trainer, H: crate::pocket_forget::ForgetHost>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<(), HealError<<H as PocketHost>::Error>> {
    if l.method != Method::Pocket {
        return Ok(());
    }
    if l.pockets.retire_pending {
        l.pockets.unretire(host, family).map_err(HealError::Load)?;
    }
    if l.pockets.restore_pending {
        l.pockets.undo(host, family).map_err(HealError::Restore)?;
    }
    if !forgetting::stale(&l.pockets) {
        return Ok(());
    }
    forgetting::unforget(&mut l.pockets, host, family).map_err(HealError::Forget)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the default and the environment.
    #[test]
    fn the_method_follows_the_environment() {
        assert_eq!(Method::default(), Method::Pocket);
        // The process environment is shared with other tests, so only the
        // unset case is asserted here: the two variables are read in order.
        if std::env::var_os("TF_SLIDE_PROBE").is_none()
            && std::env::var_os("TF_SLIDE_EDIT").is_none()
        {
            assert_eq!(method(), Method::Pocket);
        }
    }

    /// The stale flags gate a lesson, and heal refuses an uncertain save.
    #[test]
    fn stale_and_heal_read_the_pocket_flags() {
        struct Never {
            probe: crate::pocket_locate::Probe,
        }
        impl crate::pocket_pack::PackedTrainer for Never {
            type Error = ();
            fn packs(&self) -> bool {
                false
            }
            fn span_count(&self) -> usize {
                0
            }
            fn pack(&self) -> usize {
                0
            }
            fn pass(
                &mut self,
                _: &[crate::train_mode::Seq<'_>],
                _: crate::train_mode::Mode,
                _: crate::lesson_route::Turn,
                _: &mut [crate::train_mode::Result],
            ) -> Result<(), ()> {
                Ok(())
            }
        }
        impl Trainer for Never {
            fn normed(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn pass_spans(&self) -> &[crate::train_mode::Span] {
                &[]
            }
            fn prefixes_most(&self) -> usize {
                0
            }
            fn prefix_slots(&mut self, _: u32) -> Result<(), ()> {
                Ok(())
            }
            fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
                &mut self.probe
            }
            fn causal_logit(
                &mut self,
                _: &crate::lesson_examples::Example<'_>,
                _: Option<usize>,
                _: usize,
            ) -> Result<f32, ()> {
                Ok(0.0)
            }
            fn config(&self) -> crate::trainer::Config {
                crate::trainer::Config::default()
            }
            fn set_nudge(&mut self, _: crate::train_mode::Nudge) {}
            fn delta(&mut self) -> &mut [f32] {
                &mut []
            }
            fn push(&self) -> &[f32] {
                &[]
            }
            fn step(
                &mut self,
                _: &[u32],
                _: u32,
                _: crate::train_mode::Mode,
                _: crate::lesson_route::Turn,
            ) -> Result<crate::train_mode::Result, ()> {
                Ok(crate::train_mode::Result::default())
            }
            fn residual(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn key(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn sites_first(&self) -> usize {
                0
            }
            fn sites_cap(&self) -> usize {
                0
            }
            fn site(&mut self, _: usize) -> crate::editor::Site<'_> {
                crate::editor::Site {
                    a: &mut [],
                    b: &mut [],
                    in_dim: 0,
                    out_dim: 0,
                }
            }
            fn attach(&mut self) {}
            fn sites_needs(&mut self) -> &mut [u32] {
                &mut []
            }
            fn sites_close(&mut self) {}
            fn tap_rows(
                &mut self,
                _: &[u32],
                _: usize,
                _: &[u32],
                _: &[usize],
                _: &mut [u16],
            ) -> Result<(), ()> {
                Ok(())
            }
        }
        let mut l: Learner<Never> = Learner::new();
        assert!(!stale(&l));
        l.pockets.save_pending = true;
        assert!(stale(&l));
        struct H;
        impl crate::pocket::PocketHost for H {
            type Error = ();
            fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ()> {
                Ok(())
            }
            fn pocket_swiglu(
                &mut self,
                _: u32,
                _: &[f32],
                _: &[f32],
                _: &[f32],
                _: usize,
            ) -> Result<(), ()> {
                Ok(())
            }
        }
        impl crate::pocket_load::PocketLoadHost for H {
            type Error = ();
            fn layout(&self) -> crate::family::Layout {
                crate::family::Layout::default()
            }
            fn pocket_read(
                &mut self,
                _: usize,
                _: &mut [f32],
                _: &mut [f32],
            ) -> Result<usize, ()> {
                Ok(0)
            }
            fn pocket_read_swiglu(
                &mut self,
                _: usize,
                _: &mut [f32],
                _: &mut [f32],
                _: &mut [f32],
            ) -> Result<usize, ()> {
                Ok(0)
            }
        }
        let mut host = H;
        assert!(matches!(
            heal(&mut l, &mut host, &crate::families::QWEN4_EXP),
            Err(HealError::SaveUncertain)
        ));
        l.pockets.save_pending = false;
        l.pockets.saved_mismatch = true;
        assert!(matches!(
            heal(&mut l, &mut host, &crate::families::QWEN4_EXP),
            Err(HealError::SavedDifferently)
        ));
        l.pockets.saved_mismatch = false;
        heal_live(&mut l, &mut host, &crate::families::QWEN4_EXP).expect("nothing to heal");
    }
}
