//! Opt-in reuse of silent interior neurons left by checked deletion; live or
//! pending-retirement owners stay put.
//!
//! Port of `zig/src/living/pocket_vacancy.zig` (12 lines).

use std::fmt;

use crate::pocket::Buffers;

/// Why no neuron could be had.
///
/// Upstream: `pocket_vacancy.zig`'s `error.PocketFull`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VacancyError {
    PocketFull,
}

impl fmt::Display for VacancyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("pocket full")
    }
}

impl std::error::Error for VacancyError {}

/// The next free neuron of `slot`: when reuse is on, a silent interior one
/// that no live lesson and no pending retirement owns; else the first unused,
/// or none once the slot is full.
///
/// Upstream: `pocket_vacancy.zig:4  pub fn next`.
pub fn next(p: &Buffers, slot: usize) -> Option<usize> {
    if p.reuse_deleted {
        'finding: for n in 0..p.used[slot] {
            let row = &p.up_row(slot)[n * p.hidden..][..p.hidden];
            if row.iter().any(|v| *v != 0.0) {
                continue;
            }
            if p.learned.iter().any(|e| e.slot == slot && e.neuron == n) {
                continue 'finding;
            }
            if p.retired.iter().any(|e| e[0] == slot && e[1] == n) {
                continue 'finding;
            }
            return Some(n);
        }
    }
    if p.used[slot] < p.neurons {
        Some(p.used[slot])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket::{Key, Learned};

    fn learned(slot: usize, neuron: usize) -> Learned {
        Learned {
            slot,
            neuron,
            key: Key::Reply,
            start: 0,
            count: 0,
            subject: 0,
            lesson: 0,
        }
    }

    /// Upstream has no walk; this one pins the silent-interior search, its
    /// two owners and the fallback.
    #[test]
    fn silent_unowned_neurons_are_reused() {
        let mut p = Buffers::new(2, 3, 2);
        p.used[0] = 2;
        p.up[..2].fill(1.0); // neuron 0 is live
        // neuron 1 is silent
        assert_eq!(next(&p, 0), Some(2)); // reuse off: the first unused
        p.reuse_deleted = true;
        assert_eq!(next(&p, 0), Some(1)); // the silent interior one
        p.learned.push(learned(0, 1));
        assert_eq!(next(&p, 0), Some(2)); // a live lesson owns it
        p.learned.clear();
        p.retired.push([0, 1]);
        assert_eq!(next(&p, 0), Some(2)); // a pending retirement owns it
        p.retired.clear();
        assert_eq!(next(&p, 0), Some(1));
        p.used[0] = 3;
        // Reuse still finds a silent interior neuron in a full slot.
        assert_eq!(next(&p, 0), Some(1));
        p.reuse_deleted = false;
        assert_eq!(next(&p, 0), None); // full
        assert_eq!(next(&p, 1), Some(0)); // an untouched slot
    }
}
