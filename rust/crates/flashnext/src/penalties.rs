//! Presence and frequency penalties on shared rounds: each row's entries taken
//! from its logits before the argmax.
//!
//! Port of `zig/src/families/flashnext/penalties.zig` (185 lines): the kernel
//! source text and the host entry staging/packing. The Metal pipeline and the
//! recording-device round test (`penalties.zig:123`) stay gaps.

use tensorfold_lanes::backend::Window;
use tensorfold_lanes::penalty_rows::Entries;

/// The penalize kernel's Metal source, verbatim.
///
/// Upstream: `penalties.zig:9  pub const source`.
pub const SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;
// entry i takes sub[i] from row row[i]'s logit of tok[i] in fp32, rounded once (CUDA's tf_penalize_rows)
kernel void fz_penalize_rows(device bfloat* logits [[buffer(0)]], device const uint* row [[buffer(1)]],
    device const uint* tok [[buffer(2)]], device const float* sub [[buffer(3)]],
    constant uint2& c [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= c.y) return;
  device bfloat* x = logits + ulong(row[i]) * c.x + tok[i];
  *x = bfloat(float(*x) - sub[i]);
}
"#;

/// The round's entries and the shared buffer the kernel reads them from
/// (rows, then tokens, then amounts). Host storage only: the Metal pipeline
/// and encode dispatch are not ported.
///
/// Upstream: `penalties.zig:23  pub const Rows`.
#[derive(Default)]
pub struct Rows {
    pub cap: usize, // entries `words` holds (upstream `buf`'s capacity)
    pub entries: Entries,
    pub words: Vec<u32>,
}

impl Rows {
    /// Each penalized window's rows from its start; false when none has
    /// penalties (no pass runs: main's tokens).
    ///
    /// Upstream: `penalties.zig:43  pub fn fill`.
    ///
    /// # Errors
    /// [`tensorfold_lanes::penalty_rows::Error`] for a window out of step.
    pub fn fill(
        &mut self,
        windows: &[Window<'_>],
        drafts: &[&[u32]],
        starts: &[usize],
    ) -> Result<bool, tensorfold_lanes::penalty_rows::Error> {
        self.entries.clear();
        for ((w, d), &row) in windows.iter().zip(drafts).zip(starts) {
            self.entries.stage_window(*w, d, row)?;
        }
        let n = self.entries.len();
        if n == 0 {
            return Ok(false);
        }
        if n > self.cap {
            // the last round's command buffer has finished: its buffer may go
            self.cap = n.max(2 * self.cap).max(4096);
            self.words = vec![0u32; 3 * self.cap];
        }
        self.words[..n].copy_from_slice(&self.entries.rows);
        self.words[self.cap..self.cap + n].copy_from_slice(&self.entries.toks);
        for (i, &sub) in self.entries.subs.iter().enumerate() {
            self.words[2 * self.cap + i] = sub.to_bits();
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use crate::host_sample;
    use tensorfold_lanes::penalty_rows::{lower, Entries};
    use tensorfold_lanes::sampling::{Penalties, Sampling};
    use tensorfold_lanes::stream::{Spec, Stream};

    /// Mirrors penalties.zig:88.
    #[test]
    fn flash_next_penalties_a_greedy_rows_pick_and_a_sampled_rows_draw_are_the_host_draws_over_the_lowered_row() {
        let ctx = [7u32, 7, 3, 3, 9]; // prompt 7 7, reply 3 3, pending 9 at cache_len 4
        let leaked: &'static [u32] = Box::leak(ctx.to_vec().into_boxed_slice());
        let mut s = Stream::init(Spec::new("p", leaked, 64));
        s.prompt_len = 2;
        s.penalties = Penalties {
            presence: 1.5,
            frequency: 0.5,
        };
        let mut e = Entries::default();
        let mut logits = [0x3f80u16; 64]; // 1.0
        logits[3] = 0x4040; // 3.0, the argmax before penalties
        logits[9] = 0x4000; // 2.0
        logits[5] = 0x3fc0; // 1.5
        e.stage_one(&s, 4, 9, 0).unwrap();
        let mut row = logits;
        e.apply_row(0, &mut row);
        // 3 held twice: 3 - 2.5 = 0.5; 9 once: 2 - 2 = 0; 5 untouched leads
        assert_eq!(0x3f00, row[3]);
        assert_eq!(0, row[9]);
        assert_eq!(
            5u32,
            host_sample::reference(
                &row,
                Sampling {
                    seed: 0,
                    temperature: 0.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                },
                5
            )
            .unwrap()
        );
        // the sampled draw over the lowered row equals the reference's, at every seed and top-k
        for seed in 0..64u64 {
            for k in [0u32, 1, 4, 64] {
                let p = Sampling {
                    seed,
                    temperature: 0.7,
                    top_k: k,
                    top_p: 0.8,
                    min_p: 0.0,
                };
                assert_eq!(
                    host_sample::reference(&row, p, 5).unwrap(),
                    host_sample::draw(&row, p, 5).unwrap()
                );
            }
        }
        // zero penalties leave the row as main's
        s.penalties = Penalties::default();
        e.clear();
        e.stage_one(&s, 4, 9, 0).unwrap();
        row = logits;
        e.apply_row(0, &mut row);
        assert_eq!(&logits[..], &row[..]);
        // port-added: lower agrees with the entries' lowering of the same cell
        assert_eq!(lower(0x4040, 2.5), 0x3f00);
    }
}
