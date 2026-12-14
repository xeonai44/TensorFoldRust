//! A lesson's block per layer: directions its fact's rows outweigh the steady
//! rows along, the first rank its router's.
//!
//! Port of `zig/src/living/choice.zig` (67 lines). The owner's allocator is
//! gone (Rust owns the buffers) and the layer workers share the buffers
//! through `std::thread::scope`.

use crate::learn_shape::{BLOCK, CANDIDATES};
use crate::subspace::{self, SubspaceError};

const N: usize = CANDIDATES;
const BLOCK_N: usize = BLOCK;

/// What each layer has seen of the steady rows and the fact's answer rows,
/// along its candidate directions.
///
/// Upstream: `choice.zig:10  pub const Choice`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// [layers, n, n]: the steady rows' second moment.
    pub steady: Vec<f64>,
    /// [layers, n, n]: the fact's answer rows' second moment.
    pub facts: Vec<f64>,
    /// [layers, block, n]: each layer's new directions in the candidates'
    /// terms.
    pub coef: Vec<f32>,
}

impl Choice {
    /// Empty moments for `layers` layers.
    ///
    /// Upstream: `choice.zig:16  pub fn init`.
    pub fn new(layers: usize) -> Choice {
        Choice {
            steady: vec![0.0; layers * N * N],
            facts: vec![0.0; layers * N * N],
            coef: vec![0.0; layers * BLOCK_N * N],
        }
    }

    /// The layer count the buffers hold.
    pub fn layers(&self) -> usize {
        self.coef.len() / (BLOCK_N * N)
    }

    /// Clears both moments.
    ///
    /// Upstream: `choice.zig:29  pub fn reset`.
    pub fn reset(&mut self) {
        self.steady.fill(0.0);
        self.facts.fill(0.0);
    }

    /// Layer l's unit rows [rows, n], steady or the fact's; row `first` (how
    /// an answer opens) weighs as all after it.
    ///
    /// Upstream: `choice.zig:35  pub fn add`.
    pub fn add(&mut self, l: usize, rows: &[f32], fact: bool, first: usize) {
        let m = if fact { &mut self.facts } else { &mut self.steady };
        let m = &mut m[l * N * N..][..N * N];
        let count = rows.len() / N;
        for r in 0..count {
            let p = &rows[r * N..][..N];
            let w: f64 = if r == first {
                (count - first - 1).max(1) as f64
            } else {
                1.0
            };
            for i in 0..N {
                for j in 0..N {
                    m[i * N + j] += w * p[i] as f64 * p[j] as f64;
                }
            }
        }
    }

    /// Every layer's directions.
    ///
    /// Upstream: `choice.zig:48  pub fn choose`.
    ///
    /// # Errors
    /// A moment pair that is not positive definite.
    pub fn choose(&mut self) -> Result<(), SubspaceError> {
        let layers = self.layers();
        let k = 16.min(layers);
        if k == 0 {
            return Ok(());
        }
        let chunk = layers.div_ceil(k);
        let mut failed = None;
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut coef = self.coef.chunks_mut(chunk * BLOCK_N * N);
            let mut facts = self.facts.chunks_mut(chunk * N * N);
            let mut steady = self.steady.chunks_mut(chunk * N * N);
            while let (Some(c), Some(fa), Some(st)) = (coef.next(), facts.next(), steady.next()) {
                handles.push(s.spawn(move || -> Result<(), SubspaceError> {
                    for ((coef, facts), steady) in
                        c.chunks_mut(BLOCK_N * N).zip(fa.chunks(N * N)).zip(st.chunks(N * N))
                    {
                        subspace::outweigh(facts, steady, N, BLOCK_N, coef)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                if let Err(e) = h.join().expect("a choice worker") {
                    failed.get_or_insert(e);
                }
            }
        });
        match failed {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the moments and that the chosen
    /// directions follow the fact's dominant axis.
    #[test]
    fn the_choice_follows_the_facts_second_moment() {
        let mut c = Choice::new(1);
        assert_eq!(c.layers(), 1);
        let mut fact = vec![0f32; 2 * N];
        fact[N] = 1.0; // one row along candidate 0
        c.add(0, &fact, true, 0);
        for i in 0..N {
            c.steady[i * N + i] = 1.0; // an identity steady moment
        }
        for i in 0..N {
            c.facts[i * N + i] += if i == 0 { 4.0 } else { 0.5 };
        }
        c.choose().expect("chosen");
        let first = &c.coef[..N];
        assert!(first[0].abs() > 0.9, "{first:?}");
        c.reset();
        assert!(c.facts.iter().all(|v| *v == 0.0));
    }
}
