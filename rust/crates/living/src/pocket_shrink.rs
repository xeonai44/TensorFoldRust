//! A provisional removal changes only a new neuron's input row; rejection
//! restores that row's exact bits.
//!
//! Port of `zig/src/living/pocket_shrink.zig` (59 lines): the action, the
//! state and `act` over the ported Pocket buffers and host seam.

use crate::pocket::{Buffers, Learned, PocketHost};

/// Why a shrink step refused.
///
/// Upstream: `pocket_shrink.zig:19  act`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ShrinkPending,
    NoShrinkPending,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ShrinkPending => "ShrinkPending",
            Error::NoShrinkPending => "NoShrinkPending",
        })
    }
}

impl std::error::Error for Error {}

/// What a shrink step asks for.
///
/// Upstream: `pocket_shrink.zig:3  pub const Action`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Action {
    #[default]
    None,
    Next,
    Keep,
    Restore,
}

/// The one staged removal.
///
/// Upstream: `pocket_shrink.zig:4  pub const State`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub at: usize,
    pub pending: bool,
    pub used: usize,
    /// The neuron's input row before the provisional zeroing.
    pub up: Vec<f32>,
}

impl State {
    /// Clears the staged position.
    ///
    /// Upstream: `pocket_shrink.zig:9  pub fn reset`.
    pub fn reset(&mut self) {
        self.at = 0;
        self.pending = false;
    }
}

impl State {
    /// Resolves one staged removal: `next` stages it, `restore` puts it back,
    /// `keep` drops it from the taken list and the learned entries.
    ///
    /// Upstream: `pocket_shrink.zig:19  pub fn act`. `true` means a candidate
    /// is staged; no disk write or rounding is allowed until it is resolved.
    ///
    /// # Errors
    /// A step while one is pending, or a resolution with none.
    #[allow(clippy::too_many_arguments)]
    pub fn act<H: PocketHost>(
        &mut self,
        buffers: &mut Buffers,
        learned: &mut Vec<Learned>,
        learned_before: usize,
        layers: &[u32],
        enabled: bool,
        action: Action,
        host: &mut H,
        swiglu: bool,
        sharp: f32,
    ) -> Result<bool, H::Error>
    where
        H::Error: From<Error>,
    {
        if !enabled {
            return Ok(false);
        }
        if action == Action::None {
            return Ok(false);
        }
        let d = buffers.hidden;
        if action == Action::Next {
            if self.pending {
                return Err(Error::ShrinkPending.into());
            }
            if self.at >= buffers.taken.len() {
                return Ok(false);
            }
            let x = buffers.taken[self.at];
            let at = (x.slot * buffers.neurons + x.neuron) * d;
            let saved = buffers.up[at..at + d].to_vec();
            self.up = saved;
            self.used = buffers.used[x.slot];
            self.pending = true;
            buffers.up[at..at + d].fill(0.0);
            if x.neuron + 1 == self.used {
                buffers.used[x.slot] = x.neuron;
            }
            buffers.upload(host, layers[x.slot], x.slot, swiglu, sharp)?;
            return Ok(true);
        }
        if !self.pending {
            return Err(Error::NoShrinkPending.into());
        }
        let x = buffers.taken[self.at];
        if action == Action::Restore {
            let at = (x.slot * buffers.neurons + x.neuron) * d;
            buffers.up[at..at + d].copy_from_slice(&self.up);
            buffers.used[x.slot] = self.used;
            buffers.upload(host, layers[x.slot], x.slot, swiglu, sharp)?;
            self.at += 1;
        } else {
            // The zero input is already live and checked. Keep the down row's
            // quantization group untouched.
            buffers.taken.remove(self.at);
            if let Some(i) = (learned_before..learned.len())
                .find(|&i| learned[i].slot == x.slot && learned[i].neuron == x.neuron)
            {
                learned.remove(i);
            }
            eprintln!(
                "slide shrink: kept without layer {}, neuron {}",
                layers[x.slot], x.neuron
            );
        }
        self.pending = false;
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket::Key;

    /// Upstream has no walk; this one pins the reset leaving the saved row
    /// and count alone.
    #[test]
    fn the_reset_clears_only_the_staged_position() {
        let mut s = State {
            at: 3,
            pending: true,
            used: 9,
            up: vec![1.0, 2.0],
        };
        s.reset();
        assert_eq!(s.at, 0);
        assert!(!s.pending);
        assert_eq!(s.used, 9);
        assert_eq!(s.up, [1.0, 2.0]);
        assert_eq!(Action::default(), Action::None);

        #[derive(Default)]
        struct Host {
            calls: Vec<u32>,
        }
        impl PocketHost for Host {
            type Error = Error;
            fn pocket(&mut self, layer: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), Error> {
                self.calls.push(layer);
                Ok(())
            }
            fn pocket_swiglu(
                &mut self,
                layer: u32,
                _: &[f32],
                _: &[f32],
                _: &[f32],
                _: usize,
            ) -> Result<(), Error> {
                self.calls.push(layer);
                Ok(())
            }
        }
        let mut buffers = Buffers::new(2, 2, 1);
        buffers.up[..4].copy_from_slice(&[10.0, 11.0, 12.0, 13.0]);
        buffers.used[0] = 2;
        buffers.taken.push(crate::pocket::Taken {
            slot: 0,
            neuron: 1,
            key: Key::Reply,
        });
        let mut learned = vec![Learned {
            slot: 0,
            neuron: 1,
            key: Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 0,
        }];
        let mut host = Host::default();
        let mut state = State::default();
        assert!(
            !state
                .act(
                    &mut buffers,
                    &mut learned,
                    0,
                    &[5],
                    true,
                    Action::None,
                    &mut host,
                    false,
                    1.0
                )
                .expect("none")
        );
        assert!(
            state
                .act(
                    &mut buffers,
                    &mut learned,
                    0,
                    &[5],
                    true,
                    Action::Next,
                    &mut host,
                    false,
                    1.0
                )
                .expect("staged")
        );
        assert_eq!(buffers.up[2..4], [0.0, 0.0]);
        assert_eq!(state.up, [12.0, 13.0]);
        assert_eq!(buffers.used[0], 1);
        assert_eq!(host.calls, [5]);
        assert_eq!(
            state.act(
                &mut buffers,
                &mut learned,
                0,
                &[5],
                true,
                Action::Next,
                &mut host,
                false,
                1.0
            ),
            Err(Error::ShrinkPending)
        );
        assert!(
            !state
                .act(
                    &mut buffers,
                    &mut learned,
                    0,
                    &[5],
                    true,
                    Action::Restore,
                    &mut host,
                    false,
                    1.0
                )
                .expect("restored")
        );
        assert_eq!(buffers.up[2..4], [12.0, 13.0]);
        assert_eq!(buffers.used[0], 2);
        assert_eq!(state.at, 1);
        assert_eq!(
            state.act(
                &mut buffers,
                &mut learned,
                0,
                &[5],
                true,
                Action::Keep,
                &mut host,
                false,
                1.0
            ),
            Err(Error::NoShrinkPending)
        );
        state.at = 0;
        assert!(
            state
                .act(
                    &mut buffers,
                    &mut learned,
                    0,
                    &[5],
                    true,
                    Action::Next,
                    &mut host,
                    false,
                    1.0
                )
                .expect("staged")
        );
        assert!(
            !state
                .act(
                    &mut buffers,
                    &mut learned,
                    0,
                    &[5],
                    true,
                    Action::Keep,
                    &mut host,
                    false,
                    1.0
                )
                .expect("kept")
        );
        assert!(buffers.taken.is_empty());
        assert!(learned.is_empty());
    }

    #[derive(Debug)]
    struct UploadFailed;

    impl std::fmt::Display for UploadFailed {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("upload failed")
        }
    }

    impl std::error::Error for UploadFailed {}

    impl From<Error> for UploadFailed {
        fn from(_: Error) -> UploadFailed {
            UploadFailed
        }
    }

    struct ShrinkHost {
        fail: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl PocketHost for ShrinkHost {
        type Error = UploadFailed;

        fn pocket(
            &mut self,
            _: u32,
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Result<(), UploadFailed> {
            if self.fail.get() {
                Err(UploadFailed)
            } else {
                Ok(())
            }
        }

        fn pocket_swiglu(
            &mut self,
            _: u32,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Result<(), UploadFailed> {
            if self.fail.get() {
                Err(UploadFailed)
            } else {
                Ok(())
            }
        }
    }

    fn run_act(
        p: &mut Buffers,
        host: &mut ShrinkHost,
        family: &crate::family::Family,
        action: Action,
    ) -> Result<bool, UploadFailed> {
        let mut shrink = std::mem::take(&mut p.shrink);
        let mut learned = std::mem::take(&mut p.learned);
        let layers: Vec<u32> = p.moe.iter().map(|x| *x as u32).collect();
        let before = p.learned_before;
        let enabled = p.locate.enabled;
        let r = shrink.act(
            p,
            &mut learned,
            before,
            &layers,
            enabled,
            action,
            host,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        );
        p.shrink = shrink;
        p.learned = learned;
        r
    }

    fn lesson() -> Buffers {
        use crate::pocket::{Key, Learned, Taken};
        let family = crate::families::NEMOTRON_H;
        let mut p = Buffers::new(64, family.neurons, 3);
        p.mode = crate::pocket::Mode::Subject;
        p.layers = 8;
        p.locate.enabled = true;
        p.moe = vec![1, 3, 5];
        p.used = vec![1; 3];
        for j in 0..3 {
            for n in 0..2 {
                p.up_at_mut(j, n).fill(1.0);
                p.down_at_mut(j, n).fill(0.25);
            }
        }
        // One earlier neuron's record; an undo must preserve it and its
        // entire layer exactly.
        p.learned.push(Learned {
            slot: 0,
            neuron: 0,
            key: Key::Subject,
            start: 0,
            count: 0,
            subject: 11,
            lesson: 1,
        });
        p.mark().expect("marked");
        p.learned_before = 1;
        for j in 0..3 {
            p.taken.push(Taken {
                slot: j,
                neuron: 1,
                key: Key::Subject,
            });
            p.used[j] = 2;
            p.learned.push(Learned {
                slot: j,
                neuron: 1,
                key: Key::Subject,
                start: 0,
                count: 0,
                subject: 22,
                lesson: 2,
            });
        }
        p
    }

    /// Upstream: `pocket_shrink_test.zig:38  test "shrink: a failed removal
    /// restores bits, kept removals retain prior metadata and undo remains
    /// exact"`.
    #[test]
    fn a_failed_removal_restores_bits_and_undo_remains_exact() {
        let family = crate::families::NEMOTRON_H;
        let mut p = lesson();
        let fail = std::rc::Rc::new(std::cell::Cell::new(false));
        let mut host = ShrinkHost { fail: fail.clone() };
        let before = crate::pocket_mark::hash(&p);
        let older = p.learned[0];
        assert!(run_act(&mut p, &mut host, &family, Action::Next).expect("staged"));
        assert_eq!(
            p.mark(),
            Err(crate::pocket_mark::MarkError::ShrinkPending)
        );
        assert!(run_act(&mut p, &mut host, &family, Action::Next).is_err());
        let _ = run_act(&mut p, &mut host, &family, Action::Restore).expect("restored");
        assert_eq!(crate::pocket_mark::hash(&p), before);
        assert!(run_act(&mut p, &mut host, &family, Action::Next).expect("staged"));
        let _ = run_act(&mut p, &mut host, &family, Action::Keep).expect("kept");
        assert_eq!(p.taken.len(), 2);
        assert_eq!(p.used, [2, 1, 2]);
        assert_eq!(p.learned[0], older);
        assert_eq!(p.learned.len(), 3);
        assert!(p.up_at(1, 1).iter().all(|v| *v == 0.0));
        assert!(p.down_at(1, 1).iter().all(|v| *v == 0.25));
        p.undo(&mut host, &family).expect("undone");
        assert_eq!(p.used, [1, 1, 1]);
        assert_eq!(p.learned.len(), 1);
        assert_eq!(p.learned[0], older);
        assert!(!p.shrink.pending);
    }

    /// Upstream: `pocket_shrink_test.zig:59  test "shrink: upload failure
    /// leaves a recoverable pending removal; a full rollback heals it"`.
    #[test]
    fn an_upload_failure_leaves_a_recoverable_removal() {
        let family = crate::families::NEMOTRON_H;
        let mut p = lesson();
        let fail = std::rc::Rc::new(std::cell::Cell::new(true));
        let mut host = ShrinkHost { fail: fail.clone() };
        assert!(run_act(&mut p, &mut host, &family, Action::Next).is_err());
        assert!(p.shrink.pending);
        assert_eq!(p.used[0], 1);
        assert!(p.undo(&mut host, &family).is_err());
        assert!(p.restore_pending);
        fail.set(false);
        p.undo(&mut host, &family).expect("undone");
        assert!(!p.restore_pending && !p.shrink.pending);
    }
}
