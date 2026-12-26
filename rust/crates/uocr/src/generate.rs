//! The publisher's generation: greedy under PageCountGuard (EOS only after
//! every page's marker, 20,000 tokens a page).
//!
//! Port of `zig/src/families/uocr/generate.zig` (80 lines). The host guard is
//! complete; [`greedy`] is generic over a decoder seam because the Metal
//! `decoder.Decoder` is not ported.

use crate::config as cfg;
use crate::prompt::{Prompt, Step};
use crate::resize::widen;

/// The guard's count of the reply so far.
/// Upstream: `generate.zig:9  pub const Guard`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Guard {
    pub expected: u32,
    pub marks: u32,
    pub page_len: u32,
}

impl Guard {
    /// Upstream: `generate.zig:14  pub fn init`.
    #[must_use]
    pub fn init(p: &Prompt) -> Guard {
        let mut n = 0u32;
        for &id in &p.ids {
            n += u32::from(id == cfg::PAGE_TOKEN);
        }
        Guard {
            expected: n,
            marks: 0,
            page_len: 0,
        }
    }

    /// The one token the guard forces, or None when it only bars EOS or lets every token through.
    /// Upstream: `generate.zig:22  fn forced`.
    #[must_use]
    pub fn forced(&self) -> Option<u32> {
        if self.marks > self.expected {
            return Some(cfg::EOS);
        }
        if self.page_len >= cfg::MAX_PAGE_TOKENS {
            return Some(if self.marks < self.expected {
                cfg::PAGE_TOKEN
            } else {
                cfg::EOS
            });
        }
        None
    }

    /// The greedy pick under the guard from bf16 logits (the first of equal maxima).
    /// Upstream: `generate.zig:28  pub fn pick`.
    #[must_use]
    pub fn pick(&self, logits: &[u16]) -> u32 {
        if let Some(only) = self.forced() {
            return only;
        }
        let bar_eos = self.marks < self.expected;
        let mut best = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &h) in logits.iter().enumerate() {
            if bar_eos && i == cfg::EOS as usize {
                continue;
            }
            let v = widen(h);
            if v > best_v {
                best_v = v;
                best = i as u32;
            }
        }
        best
    }

    /// Upstream: `generate.zig:44  pub fn take`.
    pub fn take(&mut self, id: u32) {
        if id == cfg::PAGE_TOKEN {
            self.marks += 1;
            self.page_len = 0;
        } else {
            self.page_len += 1;
        }
    }
}

/// Decoder seam for [`greedy`]: the pieces the loop reads from a decoder.
pub trait GreedyDecoder {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn logits(&self) -> &[u16];
    fn step(&mut self, id: u32, coord: crate::prompt::Coord);
}

/// Greedy tokens after a prefill, up to `max_new` or EOS (not included), into
/// `out`; `on_token` sees each one.
/// Upstream: `generate.zig:53  pub fn greedy`.
///
/// # Errors
/// The decoder's refusal from `logits` or `step`.
pub fn greedy<E>(
    d: &mut impl GreedyDecoder,
    p: &Prompt,
    max_new: usize,
    out: &mut Vec<u32>,
    mut on_token: impl FnMut(u32),
    mut logits: impl FnMut(&dyn GreedyDecoder) -> Result<Vec<u16>, E>,
    mut step: impl FnMut(&mut dyn GreedyDecoder, u32, crate::prompt::Coord) -> Result<(), E>,
) -> Result<(), E> {
    let mut guard = Guard::init(p);
    let mut st = Step::init(p);
    let mut lg = logits(d)?;
    while out.len() < max_new && d.len() + 1 < cfg::MAX_CONTEXT {
        let id = guard.pick(&lg);
        if id == cfg::EOS {
            break;
        }
        out.push(id);
        on_token(id);
        guard.take(id);
        if out.len() == max_new {
            break;
        }
        step(d, id, st.next(id))?;
        lg = logits(d)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resize::bf16;

    /// Mirrors `generate.zig:69`.
    #[test]
    fn the_guard_bars_eos_until_the_pages_are_done_then_forces_it() {
        let mut logits = [bf16(0.0); 8];
        logits[cfg::EOS as usize] = bf16(5.0);
        logits[3] = bf16(1.0);
        let mut g = Guard {
            expected: 1,
            ..Guard::default()
        };
        assert_eq!(3, g.pick(&logits));
        g.take(cfg::PAGE_TOKEN);
        assert_eq!(cfg::EOS, g.pick(&logits));
        g.marks = 2;
        logits[cfg::EOS as usize] = bf16(-5.0);
        assert_eq!(cfg::EOS, g.pick(&logits));
    }
}
