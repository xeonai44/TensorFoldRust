//! Structured output on shared rounds: verify rows masked to the grammar's
//! tokens, the first token drawn among them.
//!
//! Port of `zig/src/families/flashnext/grammar.zig` (189 lines): the mask
//! kernel source, row bit packing, kept first rows and the host draw. The
//! Metal `Masks` pipeline/encode and `Backend.first_masked`/`held` wiring stay
//! gaps, as does the recording-device equality test (`grammar.zig:119`).

use crate::sources::{MAXR, VOCAB};
use tensorfold_lanes::Sampling;
use tensorfold_lanes::grammar::allows;

/// A row's allowed-token bits over the head's logits: token t is bit t % 32 of
/// word t / 32, as `lanes::grammar`.
///
/// Upstream: `grammar.zig:10  pub const words`.
pub const WORDS: usize = VOCAB.div_ceil(32);

/// The mask kernel's Metal source, verbatim.
///
/// Upstream: `grammar.zig:12  pub const source`.
pub const SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;
// a token whose bit is off gets -inf, so the argmax and tf_sample_full never draw it
kernel void fz_mask_rows(device bfloat* logits [[buffer(0)]], device const uint* bits [[buffer(1)]],
    constant uint2& c [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x >= c.x) return;
  if (((bits[g.y * c.y + g.x / 32] >> (g.x % 32)) & 1u) == 0) logits[g.y * c.x + g.x] = bfloat(-INFINITY);
}
"#;

/// The round's mask rows and each session's first row, kept from its prompt
/// pass. Host buffers only.
///
/// Upstream: `grammar.zig:24  pub const Masks`.
#[derive(Default)]
pub struct Masks {
    /// `[MAXR, WORDS]` allowed-token bits
    pub bits: Vec<u32>,
    /// `[sessions, VOCAB]`: a grammar stream's last prompt row, read when its
    /// first token is drawn
    pub first: Vec<u16>,
}

impl Masks {
    /// Upstream: `grammar.zig:29  pub fn init` host buffers.
    #[must_use]
    pub fn new() -> Masks {
        Masks {
            bits: vec![0u32; MAXR * WORDS],
            first: Vec::new(),
        }
    }

    /// The round's rows' bits (every token for a window without a grammar);
    /// false when no window has one.
    ///
    /// Upstream: `grammar.zig:44  pub fn fill`.
    pub fn fill(&mut self, masks: &[&[u32]], rows: &[usize], starts: &[usize]) -> bool {
        let any = masks.iter().any(|m| !m.is_empty());
        if !any {
            return false;
        }
        if self.bits.len() < MAXR * WORDS {
            self.bits.resize(MAXR * WORDS, 0);
        }
        for ((m, &nrows), &row) in masks.iter().zip(rows).zip(starts) {
            for r in 0..nrows {
                let at = (row + r) * WORDS;
                let dst = &mut self.bits[at..at + WORDS];
                if m.is_empty() {
                    dst.fill(u32::MAX);
                    continue;
                }
                let n = m.len() / nrows; // the compiler's words: its vocabulary may be under the head's
                let src = &m[r * n..r * n + n];
                let k = n.min(WORDS);
                dst[..k].copy_from_slice(&src[..k]);
                dst[k..].fill(0);
            }
        }
        true
    }

    /// Keeps session `slot`'s last prompt row (`row`'s first) for its first
    /// token's draw.
    ///
    /// Upstream: `grammar.zig:75  pub fn keepFirst`.
    pub fn keep_first(&mut self, slot: usize, sessions: usize, row: &[u16]) {
        if self.first.is_empty() {
            self.first = vec![0u16; sessions * VOCAB];
        }
        self.first[slot * VOCAB..(slot + 1) * VOCAB].copy_from_slice(&row[..VOCAB]);
    }
}

/// Why a masked draw refused (upstream `error.NoAllowedToken`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrammarError {
    NoAllowedToken,
}

impl std::fmt::Display for GrammarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NoAllowedToken")
    }
}

impl std::error::Error for GrammarError {}

/// The first token among `mask`'s from a bf16 row: the argmax (lowest id on
/// ties, as fz_argmax) or tf_sample_full's.
///
/// Upstream: `grammar.zig:83  pub fn draw`.
///
/// # Errors
/// [`GrammarError::NoAllowedToken`] when the mask allows none or a sampled
/// pick lands outside it.
pub fn draw(
    row: &[u16],
    mask: &[u32],
    sampling: Option<Sampling>,
    position: u32,
) -> Result<u32, GrammarError> {
    let mut v = vec![f32::NEG_INFINITY; row.len()];
    let mut best: Option<usize> = None;
    for i in 0..row.len() {
        let on = allows(mask, i);
        let x = if on {
            f32::from_bits(u32::from(row[i]) << 16)
        } else {
            f32::NEG_INFINITY
        };
        v[i] = x;
        if x > f32::NEG_INFINITY && best.is_none_or(|b| x > v[b]) {
            best = Some(i);
        }
    }
    let at = best.ok_or(GrammarError::NoAllowedToken)?;
    if let Some(s) = sampling {
        let picked = tensorfold_lanes::gpu_full::sample(&v, s, position, None);
        if !allows(mask, picked as usize)
            || v[picked as usize].partial_cmp(&f32::NEG_INFINITY)
                != Some(std::cmp::Ordering::Greater)
        {
            return Err(GrammarError::NoAllowedToken);
        }
        return Ok(picked);
    }
    Ok(at as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream grammar.zig:119 compares the GPU mask + draw against the host
    /// `draw`. The GPU half needs the Metal pipelines and is the documented
    /// gap; this port-added test pins the host packing and draw rules that
    /// half is checked against.
    /// Port-added: mask fill keeps full rows and zero-fills a shorter compiler
    /// vocabulary; the host draw picks argmax or the sampled allowed token.
    #[test]
    fn masked_row_fill_and_host_draw_pick_only_allowed_tokens() {
        let mut m = Masks::new();
        let n = WORDS - 3;
        let mut masks = vec![0u32; n];
        // allow tokens 1 and 3 in row 0, nothing in row 1 (every row full of zeros)
        masks[0] = 1 << 1 | 1 << 3;
        let rows = [1usize, 1];
        let starts = [0usize, 1];
        assert!(m.fill(&[&masks, &masks[..0]], &rows, &starts));
        // row 0 keeps the compiler's words and zero-fills the tail
        assert_eq!(m.bits[0], masks[0]);
        assert_eq!(m.bits[n], 0);
        // a window without a grammar gets every token
        let mut m2 = Masks::new();
        assert!(m2.fill(&[&masks, &[]], &[1, 1], &[0, 1]));
        assert!(m2.bits[WORDS..2 * WORDS].iter().all(|&w| w == u32::MAX));
        let row = [0x4000u16, 0x3f80, 0x4040, 0x3f80]; // 2, 1, 3, 1
        let got = draw(&row, &masks, None, 0).unwrap();
        assert_eq!(1, got); // tokens 1 and 3 tie at 1.0; lowest id wins, token 2 is masked
        let sampled = draw(
            &row,
            &masks,
            Some(Sampling {
                seed: 11,
                temperature: 0.8,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            }),
            0,
        )
        .unwrap();
        assert!(allows(&masks, sampled as usize));
        let none = [0u32];
        assert_eq!(Err(GrammarError::NoAllowedToken), draw(&row, &none, None, 0));
        // keep_first stores one vocabulary row per slot
        let mut full: Vec<u16> = (0..VOCAB).map(|i| i as u16).collect();
        full[VOCAB - 1] = 0x1234;
        m.keep_first(1, 2, &full);
        assert_eq!(2 * VOCAB, m.first.len());
        assert_eq!(0x1234, m.first[2 * VOCAB - 1]);
    }

    /// Mirrors grammar_host_test.zig:8.
    #[test]
    fn flash_next_contracts_exhausted_masked_rows_fail_for_greedy_and_sampled_requests() {
        for bad in [0xff80u16, 0x7fc0] {
            let row = [0x4120u16, bad, 0x4100, 0x40e0];
            for s in [
                None,
                Some(Sampling {
                    seed: 9,
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                }),
            ] {
                assert_eq!(
                    Err(GrammarError::NoAllowedToken),
                    draw(&row, &[2], s, 7)
                );
            }
        }
    }

    /// Mirrors grammar_host_test.zig:16.
    #[test]
    fn flash_next_contracts_finite_masked_draws_stay_allowed_and_greedy_ties_choose_the_lower_id() {
        let row = [0x4120u16, 0x40e0, 0x4100, 0x40e0];
        assert_eq!(Ok(1), draw(&row, &[10], None, 0));
        for i in 0..32u32 {
            let picked = draw(
                &row,
                &[10],
                Some(Sampling {
                    seed: 3,
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                }),
                i,
            )
            .unwrap();
            assert!(picked == 1 || picked == 3);
        }
    }
}
