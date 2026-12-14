//! A fact deleted on request: its neurons' inputs zeroed, their layers
//! rounded as a save writes them, kept to put back.
//!
//! Partial port of `zig/src/living/pocket_forget.zig` (164 lines): the kept
//! snapshot and its three readers. `forget`, `cut`, `settled` and `unforget`
//! follow with the host seam.

use crate::pocket::Learned;

/// What the last delete changed, bit for bit as it was: whole layers'
/// neurons and counts, every neuron's record.
///
/// Upstream: `pocket_forget.zig:6  pub const Kept`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kept {
    /// A delete not yet written by a save nor put back.
    pub held: bool,
    /// Put back in memory, but a layer's upload failed: kept until the
    /// device takes them all.
    pub stale: bool,
    /// The pocket slots it changed.
    pub slots: Vec<usize>,
    /// [slots, neurons, D]: their input weights before.
    pub up: Vec<f32>,
    /// [slots, neurons, D]: their outputs before.
    pub down: Vec<f32>,
    /// SwiGLU: [slots, neurons, D], their gate rows before.
    pub gate: Vec<f32>,
    /// [slots]: their counts before.
    pub used: Vec<usize>,
    /// The session's neuron records before.
    pub learned: Vec<Learned>,
    pub learned_before: usize,
    /// Retired lessons before.
    pub marks: usize,
}

impl Kept {
    /// Forgets the snapshot (Rust's drop frees its buffers).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.up.clear();
        self.down.clear();
        self.gate.clear();
        self.used.clear();
        self.learned.clear();
        self.held = false;
        self.stale = false;
    }
}

/// Whether a delete waits to be written: a save then writes the pocket even
/// when nothing is left in it.
///
/// Upstream: `pocket_forget.zig:31  pub fn pending`.
pub fn pending(p: &crate::pocket::Buffers) -> bool {
    p.forgot.held
}

/// Whether a put-back is in memory but not yet on the device: replies are
/// refused until it lands.
///
/// Upstream: `pocket_forget.zig:37  pub fn stale`.
pub fn stale(p: &crate::pocket::Buffers) -> bool {
    p.forgot.stale
}

/// The last delete written into the shards: nothing is left to put back.
///
/// Upstream: `pocket_forget.zig:43  pub fn settle`.
pub fn settle(p: &mut crate::pocket::Buffers) {
    p.forgot.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket::{Buffers, Key, Learned};

    /// Upstream's delete walk needs the host; this one pins the snapshot's
    /// three readers.
    #[test]
    fn the_snapshot_reads_pending_stale_and_settles() {
        let mut p = Buffers::new(2, 3, 1);
        assert!(!pending(&p));
        assert!(!stale(&p));
        p.forgot.held = true;
        p.forgot.stale = true;
        p.forgot.slots.push(0);
        p.forgot.up.push(1.0);
        p.forgot.learned.push(Learned {
            slot: 0,
            neuron: 0,
            key: Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 0,
        });
        assert!(pending(&p));
        assert!(stale(&p));
        settle(&mut p);
        assert!(!pending(&p));
        assert!(!stale(&p));
        assert!(p.forgot.slots.is_empty());
        assert!(p.forgot.up.is_empty());
        assert!(p.forgot.learned.is_empty());
    }
}
