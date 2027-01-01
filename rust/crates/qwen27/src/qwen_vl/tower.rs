//! A Qwen-VL tower's host planning: its scratch layout for one image budget
//! and the total weights-plus-scratch memory plan.
//!
//! Port of the host slice of `zig/src/core/qwen_vl/tower.zig` (392 lines):
//! `Scratch` (`:71`), `Memory`/`memoryPlan`/`planBytes` (`:91`–`:101`) and
//! `bf16` (`:345`), plus both inline host tests (`:347`, `:360`). The Metal
//! `Kernels`/`Tower` pipelines, buffers and dispatch stay with the unported
//! Metal tower.

use super::config::Config;
use super::weights;

/// fp32 to bf16, round to nearest even (torch's and MLX's cast); NaN stays
/// NaN.
///
/// Upstream: `tower.zig:345  pub const bf16 = bf16_round.bits`.
pub use tensorfold_core::bf16_round::bits as bf16;

/// One buffer's parts for `p` patches, each 256-aligned, and the query rows
/// one attention pass scores.
///
/// Upstream: `tower.zig:71  const Scratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scratch {
    parts: [usize; 15],
    chunk: u32,
}

fn mul(a: usize, b: usize) -> Result<usize, weights::Error> {
    a.checked_mul(b).ok_or(weights::Error::Overflow)
}

impl Scratch {
    /// Upstream: `tower.zig:75  fn of`.
    fn of(c: &Config, p: usize) -> Result<Scratch, weights::Error> {
        let h = c.hidden as usize;
        let hd = (c.hidden / c.heads) as usize;
        // the scores take at most 256 MiB: every head's `chunk` query rows by
        // P keys in fp32
        let denom = (c.heads as usize)
            .checked_mul(p)
            .and_then(|x| x.checked_mul(4))
            .filter(|&d| d != 0)
            .ok_or(weights::Error::Overflow)?;
        let chunk = ((256usize << 20) / denom / 64 * 64).clamp(64, 4096);
        let chunk = chunk as u32;
        let chunk_usize = chunk as usize;
        let patch_width = c.patch_width() as usize;
        let parts = [
            mul(mul(p, patch_width)?, 2)?,
            mul(p, 4 * 4)?,
            mul(p, 4 * 4)?,
            mul(mul(p, hd)?, 4)?,
            mul(mul(p, hd)?, 4)?,
            mul(mul(p, h)?, 4)?,
            mul(mul(p, h)?, 2)?,
            mul(mul(p, h)?, 2)?,
            mul(mul(p, 3 * h)?, 2)?,
            mul(mul(p, h)?, 4)?,
            mul(mul(p, h)?, 4)?,
            mul(mul(p, h)?, 4)?,
            mul(mul(mul(c.heads as usize, chunk_usize)?, p)?, 4)?,
            mul(mul(mul(c.heads as usize, chunk_usize)?, hd)?, 4)?,
            mul(mul(p, c.intermediate as usize)?, 2)?,
        ];
        Ok(Scratch { parts, chunk })
    }

    /// Upstream: `tower.zig:82  fn bytes`.
    fn bytes(&self) -> usize {
        self.parts.iter().map(|&n| n.div_ceil(256) * 256).sum()
    }
}

/// What a tower for `max_tokens` image tokens a request holds: its weights
/// and its scratch.
///
/// Upstream: `tower.zig:91  pub const Memory`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub source: usize,
    pub weights: usize,
    pub scratch: usize,
}

/// The width-backed memory plan for a tower serving `max_tokens` image
/// tokens.
///
/// Upstream: `tower.zig:93  pub fn memoryPlan`.
///
/// # Errors
/// [`weights::Error::Overflow`] on a size that does not fit.
pub fn memory_plan(c: &Config, max_tokens: u32) -> Result<Memory, weights::Error> {
    let weights = weights::plan(c)?;
    let patches = (max_tokens as usize)
        .checked_mul(c.merge as usize)
        .and_then(|x| x.checked_mul(c.merge as usize))
        .ok_or(weights::Error::Overflow)?;
    let scratch = Scratch::of(c, patches)?.bytes();
    Ok(Memory {
        source: weights.source,
        weights: weights.device,
        scratch,
    })
}

/// The tower's total buffer and scratch bytes for a `max_tokens`-token image.
///
/// Upstream: `tower.zig:98  pub fn planBytes`.
///
/// # Errors
/// [`weights::Error::Overflow`] on a size that does not fit.
pub fn plan_bytes(c: &Config, max_tokens: u32) -> Result<usize, weights::Error> {
    let memory = memory_plan(c, max_tokens)?;
    memory
        .weights
        .checked_add(memory.scratch)
        .ok_or(weights::Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_vl::config::SAMPLE_CONFIG;

    fn plain() -> Config {
        Config::parse(SAMPLE_CONFIG, None, None)
            .expect("parse")
            .expect("vision config")
    }

    /// Mirrors `tower.zig:347  test "a 4,096-token tower's scratch, and bf16's rounding"`.
    #[test]
    fn a_4096_token_towers_scratch_and_bf16s_rounding() {
        let c = plain();
        let s = Scratch::of(&c, 16384).expect("scratch");
        assert_eq!(s.chunk, 256);
        assert_eq!(s.bytes(), 961_675_264); // 917 MiB, the scores' 256 MiB the largest part
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80); // a tie to even, down
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82); // a tie to even, up
    }

    /// Mirrors `tower.zig:360  test "tower bf16: the old spelling's bits on every zero, subnormal, infinity, NaN and tie"`.
    #[test]
    fn tower_bf16_the_old_spellings_bits_on_every_zero_subnormal_infinity_nan_and_tie() {
        /// bf16 as it was spelled before it was core's bits(): the oracle for
        /// every input, NaN included.
        fn spelled(x: f32) -> u16 {
            let b = x.to_bits();
            if b & 0x7fff_ffff > 0x7f80_0000 {
                return ((b >> 16) | 0x40) as u16;
            }
            ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
        }

        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = bf16(v);
            assert_eq!(spelled(v), h);
            if v.is_nan() {
                assert!(tensorfold_core::bf16_round::value(h).is_nan());
            }
        }

        // sign, exponent 0 or 255, every mantissa
        for i in 0..(1u32 << 25) {
            let top = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 16) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        // Upstream drives `std.Random.DefaultPrng`; any full-range stream has
        // the same property, so this uses SplitMix64 (labelled adaptation).
        let mut state = 1863u64;
        for _ in 0..(1u32 << 22) {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            kept((z ^ (z >> 31)) as u32);
        }
    }
}
