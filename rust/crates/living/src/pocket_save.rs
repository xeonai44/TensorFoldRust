//! Persistence is separate from lesson rejection: stage writer inputs and
//! preserve accepted live values on any error.
//!
//! Port of `zig/src/living/pocket_save.zig` (43 lines).

use std::fmt;

use crate::family::Family;
use crate::neuron;
use crate::pocket::Buffers;

/// Why a save failed.
///
/// Upstream: `pocket_save.zig`'s error set.
#[derive(Debug)]
pub enum SaveError<E> {
    /// A shrink is staged; it must resolve first.
    ShrinkPending,
    /// The writer did not reproduce the live values.
    PocketSavedDifferently,
    /// The host's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for SaveError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::ShrinkPending => f.write_str("a shrink is pending"),
            SaveError::PocketSavedDifferently => f.write_str("the pocket saved differently"),
            SaveError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SaveError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SaveError::Host(e) => Some(e),
            SaveError::ShrinkPending | SaveError::PocketSavedDifferently => None,
        }
    }
}

/// The host a pocket saves its neurons to.
pub trait PocketSaveHost {
    /// The host's refusal.
    type Error;

    /// A save is about to write.
    fn save_begin(&mut self) {}

    /// The save wrote everything.
    fn save_finish(&mut self) {}

    /// Writes the slots' rows; returns the bytes written.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_save(
        &mut self,
        layers: &[usize],
        neurons: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, Self::Error>;

    /// Writes the slots' gate and up rows; returns the bytes written.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_save_swiglu(
        &mut self,
        layers: &[usize],
        neurons: usize,
        gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, Self::Error>;
}

/// Byte-equal to upstream's `std.mem.eql` over the slices (so a NaN equals
/// itself).
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Stages the writer inputs and writes the pocket; returns the bytes.
///
/// Upstream: `pocket_save.zig:5  pub fn save`. A failure leaves
/// `save_pending` set, as upstream does: persistence is separate from lesson
/// rejection.
///
/// # Errors
/// A pending shrink, a writer that changed the values, or the host's
/// refusal.
pub fn save<H: PocketSaveHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<usize, SaveError<H::Error>> {
    if p.shrink.pending {
        return Err(SaveError::ShrinkPending);
    }
    let n = p.up.len();
    p.save_pending = true;
    host.save_begin();
    let swiglu = family.neuron.inputs() == 2;
    let bytes = if swiglu {
        let mut gate = p.gate.clone();
        let mut up = vec![0.0; n];
        neuron::up_row(family.neuron.sharp, &p.up, &mut up);
        let mut down = p.down.clone();
        let written = host
            .pocket_save_swiglu(&p.moe, p.neurons, &mut gate, &mut up, &mut down)
            .map_err(SaveError::Host)?;
        let mut back = vec![0.0; n];
        neuron::from_up(family.neuron.sharp, &up, &mut back);
        if !same(&gate, &p.gate) || !same(&back, &p.up) || !same(&down, &p.down) {
            p.saved_mismatch = true;
            return Err(SaveError::PocketSavedDifferently);
        }
        written
    } else {
        let mut up = p.up.clone();
        let mut down = p.down.clone();
        let written = host
            .pocket_save(&p.moe, p.neurons, &mut up, &mut down)
            .map_err(SaveError::Host)?;
        if !same(&up, &p.up) || !same(&down, &p.down) {
            p.saved_mismatch = true;
            return Err(SaveError::PocketSavedDifferently);
        }
        written
    };
    host.save_finish();
    p.saved_mismatch = false;
    p.save_pending = false;
    p.snap.valid = false;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;

    struct Host {
        saves: Vec<(usize, usize)>,
        began: usize,
        finished: usize,
    }

    impl PocketSaveHost for Host {
        type Error = ();

        fn save_begin(&mut self) {
            self.began += 1;
        }

        fn save_finish(&mut self) {
            self.finished += 1;
        }

        fn pocket_save(
            &mut self,
            layers: &[usize],
            neurons: usize,
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            self.saves.push((layers.len(), neurons));
            Ok(4096)
        }

        fn pocket_save_swiglu(
            &mut self,
            layers: &[usize],
            neurons: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            self.saves.push((layers.len(), neurons));
            Ok(8192)
        }
    }

    /// Upstream has no walk; this one pins the staged fields, the writer's
    /// inputs and the pending-shrink refusal.
    #[test]
    fn the_save_stages_and_clears() {
        let mut p = Buffers::new(2, 3, 1);
        p.moe.push(0);
        p.snap.valid = true;
        p.down[..6].fill(2.0);
        p.up[..6].fill(16.0);
        let mut host = Host {
            saves: Vec::new(),
            began: 0,
            finished: 0,
        };
        assert_eq!(save(&mut p, &mut host, &families::QWEN4_EXP).expect("saved"), 8192);
        assert_eq!(host.saves, [(1, 3)]);
        assert_eq!((host.began, host.finished), (1, 1));
        assert!(!p.save_pending && !p.saved_mismatch && !p.snap.valid);

        p.shrink.pending = true;
        assert!(matches!(
            save(&mut p, &mut host, &families::QWEN4_EXP),
            Err(SaveError::ShrinkPending)
        ));
    }
}
