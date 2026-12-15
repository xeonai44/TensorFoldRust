//! Read a private live-pocket snapshot against forward-only rows, without
//! opening or altering a lesson.
//!
//! Port of `zig/src/living/pocket_audit.zig` (65 lines).

use std::fmt;

use crate::family::Family;
use crate::host::Host;
use crate::learner::Learner;
use crate::lesson_route::{Acting, Turn};
use crate::pocket::Buffers;
use crate::pocket_load::{self, LoadError};
use crate::train_mode::Mode;

/// A neuron the audit reads, by layer and index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeuronRef {
    pub layer: usize,
    pub neuron: usize,
}

/// Where a neuron read strongest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fired {
    pub activation: f32,
    pub row: u32,
}

/// Why an audit failed.
///
/// Upstream: `pocket_audit.zig`'s error set.
#[derive(Debug)]
pub enum AuditError<E> {
    /// The prompt is empty or too long.
    PromptTooLong,
    /// The output list does not match the neurons.
    BadAudit,
    /// A neuron is not in the pocket.
    MissingNeuron,
    /// An activation was not finite.
    Nonfinite,
    /// The lesson type cannot audit.
    Unsupported,
    /// A lesson is open.
    Busy,
    /// A put-back is unresolved.
    Unresolved,
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for AuditError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditError::PromptTooLong => f.write_str("audit prompt too long"),
            AuditError::BadAudit => f.write_str("bad audit"),
            AuditError::MissingNeuron => f.write_str("audit missing neuron"),
            AuditError::Nonfinite => f.write_str("audit nonfinite"),
            AuditError::Unsupported => f.write_str("audit unsupported"),
            AuditError::Busy => f.write_str("audit busy"),
            AuditError::Unresolved => f.write_str("audit unresolved"),
            AuditError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for AuditError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AuditError::Trainer(e) => Some(e),
            _ => None,
        }
    }
}

/// Prepares the trainer only while every write is resolved; no lesson is
/// opened.
///
/// Upstream: `pocket_audit.zig:53  pub fn ready`.
///
/// # Errors
/// A busy or unsupported lesson, an unresolved put-back, or the host's
/// refusal.
pub fn ready<T, H>(l: &mut Learner<T>, host: &mut H) -> Result<(), AuditError<<H as crate::pocket::PocketHost>::Error>>
where
    T: crate::pocket::LessonTrainer,
    H: Host<Trainer = T> + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    if l.phase != crate::learner::Phase::Idle {
        return Err(AuditError::Busy);
    }
    if !l.whole || l.method != crate::whole::Method::Pocket {
        return Err(AuditError::Unsupported);
    }
    if crate::whole::stale(l) {
        return Err(AuditError::Unresolved);
    }
    l.ready(host).map_err(AuditError::Trainer)?;
    Ok(())
}

/// A private snapshot of the live pocket, read without altering anything.
///
/// Upstream: `pocket_audit.zig:8  pub fn Audit(comptime H: type)`.
#[derive(Debug, Default)]
pub struct Audit {
    pub pocket: Buffers,
}

impl Audit {
    /// Loads the live pocket's snapshot.
    ///
    /// Upstream: `pocket_audit.zig:14  pub fn init`.
    ///
    /// # Errors
    /// A busy or unsupported lesson, or the pocket's load.
    pub fn init<T, H>(
        l: &mut Learner<T>,
        host: &mut H,
        family: &Family,
    ) -> Result<Audit, AuditError<<H as crate::pocket::PocketHost>::Error>>
    where
        T: crate::pocket::LessonTrainer,
        H: Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        ready(l, host)?;
        let mut pocket = Buffers::default();
        pocket_load::load(&mut pocket, host, family).map_err(|e| match e {
            LoadError::TooManyLayers => AuditError::Unresolved,
            LoadError::Host(e) => AuditError::Trainer(e),
        })?;
        Ok(Audit { pocket })
    }

    /// Every prompt row, including its last: the dummy target is never
    /// forwarded by a keys-only pass.
    ///
    /// Upstream: `pocket_audit.zig:25  pub fn read`. The trainer's step count
    /// is not saved and restored: an audit only runs while no lesson is open.
    ///
    /// # Errors
    /// A prompt too long, a bad output list, a missing neuron, a non-finite
    /// activation, or the trainer's refusal.
    pub fn read<T: crate::pocket::LessonTrainer>(
        &mut self,
        t: &mut T,
        ids: &[u32],
        neurons: &[NeuronRef],
        out: &mut [Fired],
        family: &Family,
        max_rows: usize,
    ) -> Result<(), AuditError<T::Error>> {
        if ids.is_empty() || ids.len() > max_rows || ids.len() > t.pack() {
            return Err(AuditError::PromptTooLong);
        }
        if out.len() != neurons.len() {
            return Err(AuditError::BadAudit);
        }
        let mut slots = Vec::with_capacity(neurons.len());
        for n in neurons {
            let Some(slot) = self.pocket.moe.iter().position(|x| *x == n.layer) else {
                return Err(AuditError::MissingNeuron);
            };
            if n.neuron >= self.pocket.used[slot] {
                return Err(AuditError::MissingNeuron);
            }
            slots.push(slot);
        }
        let mut input = ids.to_vec();
        input.push(0);
        t.step(
            &input,
            ids.len() as u32,
            Mode::Keys,
            Turn {
                decide: (ids.len() - 1) as u32,
                bits: Acting::empty(),
                whole: true,
            },
        )
        .map_err(AuditError::Trainer)?;
        for o in out.iter_mut() {
            *o = Fired::default();
        }
        for (i, (n, slot)) in neurons.iter().zip(slots).enumerate() {
            for row in 0..ids.len() {
                let x = self
                    .pocket
                    .act(slot, n.neuron, t.normed(n.layer, row), family);
                if x.abs() > out[i].activation.abs() {
                    out[i] = Fired {
                        activation: x,
                        row: row as u32,
                    };
                }
            }
        }
        Ok(())
    }
}
