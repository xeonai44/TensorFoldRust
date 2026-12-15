//! A lesson's complete pocket checkpoint, including SwiGLU gates and the
//! earlier lessons' metadata.
//!
//! Port of `zig/src/living/pocket_mark.zig` (116 lines).

use std::fmt;

use crate::family::Family;
use crate::pocket::{Buffers, PocketHost};
use tensorfold_core::wyhash::Wyhash;

/// A lesson's checkpoint of the owner's mutable state.
///
/// Upstream: `pocket_mark.zig:4  pub fn Snap(comptime Learned: type)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Snap<L> {
    pub valid: bool,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub gate: Vec<f32>,
    pub used: Vec<usize>,
    pub learned: Vec<L>,
    pub pos: Vec<u16>,
    pub retired_lessons: Vec<u32>,
    pub lesson: u32,
    pub learned_before: usize,
    pub pos_before: usize,
}

impl<L> Snap<L> {
    /// An invalid, empty checkpoint.
    pub fn new() -> Snap<L> {
        Snap {
            valid: false,
            up: Vec::new(),
            down: Vec::new(),
            gate: Vec::new(),
            used: Vec::new(),
            learned: Vec::new(),
            pos: Vec::new(),
            retired_lessons: Vec::new(),
            lesson: 0,
            learned_before: 0,
            pos_before: 0,
        }
    }
}

impl<L> Default for Snap<L> {
    fn default() -> Snap<L> {
        Snap::new()
    }
}

/// Why a restore failed.
///
/// Upstream: `pocket_mark.zig`'s error set.
#[derive(Debug)]
pub enum RestoreError<E> {
    /// The owner did not come back as checkpointed.
    PocketRestoreMismatch,
    /// The host's refusal while uploading.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for RestoreError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RestoreError::PocketRestoreMismatch => f.write_str("pocket restore mismatch"),
            RestoreError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for RestoreError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RestoreError::Host(e) => Some(e),
            RestoreError::PocketRestoreMismatch => None,
        }
    }
}

/// Why a checkpoint was refused.
///
/// Upstream: `pocket.zig:154  mark`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkError {
    /// A shrink removal is staged.
    ShrinkPending,
    /// A put-back or save is unresolved.
    PocketUnresolved,
}

impl fmt::Display for MarkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MarkError::ShrinkPending => f.write_str("shrink pending"),
            MarkError::PocketUnresolved => f.write_str("pocket unresolved"),
        }
    }
}

impl std::error::Error for MarkError {}

/// Copies the owner's mutable state into its checkpoint and marks it valid.
///
/// Upstream: `pocket_mark.zig:16  pub fn mark`.
pub fn mark(p: &mut Buffers) {
    p.snap.valid = false;
    p.snap.up.clear();
    p.snap.up.extend_from_slice(&p.up);
    p.snap.down.clear();
    p.snap.down.extend_from_slice(&p.down);
    p.snap.gate.clear();
    p.snap.gate.extend_from_slice(&p.gate);
    p.snap.used.clear();
    p.snap.used.extend_from_slice(&p.used);
    p.snap.learned.clear();
    p.snap.learned.extend_from_slice(&p.learned);
    p.snap.pos.clear();
    p.snap.pos.extend_from_slice(&p.pos);
    p.snap.retired_lessons.clear();
    p.snap.retired_lessons.extend_from_slice(&p.retired_lessons);
    p.snap.lesson = p.lesson;
    p.snap.learned_before = p.learned_before;
    p.snap.pos_before = p.pos_before;
    p.snap.valid = true;
}

/// Puts the checkpoint back, uploads every used slot and checks the owner
/// came back exactly; false when there is no valid checkpoint.
///
/// Upstream: `pocket_mark.zig:26  pub fn restore`. Upstream passes the
/// trainer as well; the port's upload takes the family's flags instead.
///
/// # Errors
/// The host's refusal, or a state that did not come back as checkpointed.
pub fn restore<H: PocketHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<bool, RestoreError<H::Error>> {
    if !p.snap.valid {
        return Ok(false);
    }
    p.up.clear();
    p.up.extend_from_slice(&p.snap.up);
    p.down.clear();
    p.down.extend_from_slice(&p.snap.down);
    p.gate.clear();
    p.gate.extend_from_slice(&p.snap.gate);
    p.used.clear();
    p.used.extend_from_slice(&p.snap.used);
    p.learned.clear();
    p.learned.extend_from_slice(&p.snap.learned);
    p.pos.clear();
    p.pos.extend_from_slice(&p.snap.pos);
    p.retired_lessons.clear();
    p.retired_lessons.extend_from_slice(&p.snap.retired_lessons);
    p.lesson = p.snap.lesson;
    p.learned_before = p.snap.learned_before;
    p.pos_before = p.snap.pos_before;
    for j in 0..p.used.len() {
        let layer = p.moe[j] as u32;
        p.upload(
            host,
            layer,
            j,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        )
        .map_err(RestoreError::Host)?;
    }
    if p.up != p.snap.up
        || p.down != p.snap.down
        || p.gate != p.snap.gate
        || p.used != p.snap.used
        || p.learned != p.snap.learned
        || p.pos != p.snap.pos
        || p.retired_lessons != p.snap.retired_lessons
    {
        return Err(RestoreError::PocketRestoreMismatch);
    }
    Ok(true)
}

/// A digest of the owner's weights and slot counts.
///
/// Upstream: `pocket_mark.zig:39  pub fn hash`. The bytes are fed in
/// little-endian, which is the memory the Zig reads on every served machine.
pub fn hash(p: &Buffers) -> u64 {
    let mut h = Wyhash::init(0);
    for field in [&p.up, &p.down, &p.gate] {
        for v in field {
            h.update(&v.to_le_bytes());
        }
    }
    for v in &p.used {
        h.update(&(*v as u64).to_le_bytes());
    }
    h.final_()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;
    use crate::pocket::PocketHost;

    struct Host;

    impl PocketHost for Host {
        type Error = ();

        fn pocket(
            &mut self,
            _layer: u32,
            up: &[f32],
            down: &[f32],
            _used: usize,
        ) -> Result<(), ()> {
            let _ = (up, down);
            Ok(())
        }

        fn pocket_swiglu(
            &mut self,
            _layer: u32,
            _gate: &[f32],
            _up: &[f32],
            _down: &[f32],
            _used: usize,
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    /// Upstream has no walk; this one pins the checkpoint's life and the
    /// digest's sensitivity.
    #[test]
    fn the_checkpoint_restores_and_the_hash_follows_the_state() {
        let mut p = Buffers::new(2, 3, 1);
        p.moe.push(0);
        p.used[0] = 2;
        p.up[..6].fill(1.0);
        p.down[..6].fill(2.0);
        p.learned.push(crate::pocket::Learned {
            slot: 0,
            neuron: 0,
            key: crate::pocket::Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 0,
        });
        p.pos.push(7);
        p.lesson = 3;
        let before = hash(&p);
        mark(&mut p);
        assert!(p.snap.valid);
        p.up[0] = 9.0;
        p.used[0] = 0;
        assert_ne!(hash(&p), before);
        let mut host = Host;
        assert!(restore(&mut p, &mut host, &families::QWEN4_EXP).expect("restored"));
        assert_eq!(p.up[0], 1.0);
        assert_eq!(p.used, [2]);
        assert_eq!(hash(&p), before);

        let mut none = Buffers::new(2, 3, 1);
        assert!(!restore(&mut none, &mut Host, &families::QWEN4_EXP).expect("none"));
    }
}
