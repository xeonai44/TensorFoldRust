//! A run's modulation tables from the checkpoint: the timestep embedder on
//! the host, each block's AdaLN on the GPU.
//!
//! Port of `zig/src/families/h3/modulation.zig` (189 lines). The host
//! embedder (`names`, `linear`, `silu`, `embed`, `Steps`) is ported in full;
//! the Metal projection/reschedule (`project`, `reschedule`, `Replacement`)
//! stays a documented GPU gap.

use tensorfold_core::bf16_round;
use tensorfold_safetensors::Entry;

use crate::checkpoint;
use crate::modulation_shape as shape;

/// Why modulation construction was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Shape(shape::Error),
    Checkpoint(checkpoint::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Shape(e) => e.fmt(f),
            Error::Checkpoint(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<shape::Error> for Error {
    fn from(e: shape::Error) -> Self {
        Error::Shape(e)
    }
}

impl From<checkpoint::Error> for Error {
    fn from(e: checkpoint::Error) -> Self {
        Error::Checkpoint(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Each step's Euler pairs for the tool: the sigma the model saw and the
/// grid's ratio, video then audio (upstream `modulation.zig:12  pub const Steps`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Steps {
    pub video: Vec<[f32; 2]>,
    pub audio: Vec<[f32; 2]>,
}

/// The checkpoint names the embedder and projections read
/// (upstream `modulation.zig:14  const Names`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Names {
    pub in_w: &'static str,
    pub in_b: &'static str,
    pub out_w: &'static str,
    pub out_b: &'static str,
    pub block: &'static str,
    pub final_: &'static str,
}

/// The embedder's and projections' names: FastH3's diffusers names, or the
/// released MiniMax-H3's (upstream `modulation.zig:17  fn names`).
#[must_use]
pub fn names(base: bool) -> Names {
    if base {
        return Names {
            in_w: "time_embedder.proj_in.weight",
            in_b: "time_embedder.proj_in.bias",
            out_w: "time_embedder.proj_out.weight",
            out_b: "time_embedder.proj_out.bias",
            block: "blocks.",
            final_: "final_layer.adaln_proj.linear.",
        };
    }
    Names {
        in_w: "time_embedder.linear_1.weight",
        in_b: "time_embedder.linear_1.bias",
        out_w: "time_embedder.linear_2.weight",
        out_b: "time_embedder.linear_2.bias",
        block: "transformer_blocks.",
        final_: "norm_out.linear.",
    }
}

/// y (rows, n) = x (rows, k) w^T + b on the host, summed in float64 and
/// rounded once to float32 (upstream `modulation.zig:23  fn linear`).
///
/// # Errors
/// [`shape::linear`]'s shape refusals.
#[allow(clippy::too_many_arguments)]
pub fn linear(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    k: usize,
) -> std::result::Result<Vec<f32>, shape::Error> {
    let n = b.len();
    let len = shape::linear(x.len(), w.len(), n, rows, k)?;
    let mut y = vec![0f32; len];
    for r in 0..rows {
        for o in 0..n {
            let mut s: f64 = 0.0;
            for (p, q) in x[r * k..][..k].iter().zip(w[o * k..][..k].iter()) {
                s += f64::from(*p) * f64::from(*q);
            }
            y[r * n + o] = (s + f64::from(b[o])) as f32;
        }
    }
    Ok(y)
}

/// The SiLU activation (upstream `modulation.zig:34  fn silu`).
#[must_use]
pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// The checkpoint pieces `embed` reads: header entries plus host float
/// tensors. [`checkpoint::Shards`] implements it directly.
pub trait EmbeddingWeights {
    /// One tensor's header entry (upstream `ck.entry`).
    fn entry(&self, name: &str) -> Option<&Entry>;
    /// One tensor's host float values (upstream `ck.floats`).
    ///
    /// # Errors
    /// [`checkpoint::Error`].
    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, checkpoint::Error>;
}

impl<M: checkpoint::Map> EmbeddingWeights for checkpoint::Shards<'_, M> {
    fn entry(&self, name: &str) -> Option<&Entry> {
        checkpoint::Shards::entry(self, name)
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, checkpoint::Error> {
        checkpoint::Shards::floats(self, name)
    }
}

/// silu(time_embedder(sinusoid(t))) in bf16 for every timestep of `table`:
/// the AdaLN projections' input (upstream `modulation.zig:39  fn embed`).
///
/// # Errors
/// [`Error::Checkpoint`] for a missing tensor or float read, [`Error::Shape`]
/// for a bad embedding geometry.
pub fn embed<W: EmbeddingWeights + ?Sized>(
    base: bool,
    ck: &W,
    table: &[f32],
) -> Result<Vec<u16>> {
    let n = names(base);
    let missing = || Error::Checkpoint(checkpoint::Error::MissingTensor);
    let in_w_entry = ck.entry(n.in_w).ok_or_else(missing)?;
    let in_b_entry = ck.entry(n.in_b).ok_or_else(missing)?;
    let out_w_entry = ck.entry(n.out_w).ok_or_else(missing)?;
    let out_b_entry = ck.entry(n.out_b).ok_or_else(missing)?;
    let dim = shape::embedding(in_w_entry, in_b_entry, out_w_entry, out_b_entry, table.len())?;
    let w_in = ck.floats(n.in_w)?;
    let b_in = ck.floats(n.in_b)?;
    let w_out = ck.floats(n.out_w)?;
    let b_out = ck.floats(n.out_b)?;
    let half = dim / 2;
    // cosine half first, angles and frequencies in float32 as MLX computes them
    let mut sinusoid = vec![0f32; table.len() * dim];
    let neg_log = -(10000f64).ln() as f32;
    for (r, &t) in table.iter().enumerate() {
        for i in 0..half {
            let freq = (neg_log * i as f32 / half as f32).exp();
            sinusoid[r * dim + i] = (t * freq).cos();
            sinusoid[r * dim + half + i] = (t * freq).sin();
        }
    }
    let mut hidden = linear(&sinusoid, &w_in, &b_in, table.len(), dim)?;
    for v in &mut hidden {
        *v = silu(*v);
    }
    let temb = linear(&hidden, &w_out, &b_out, table.len(), b_in.len())?;
    Ok(temb.iter().map(|v| bf16(silu(*v))).collect())
}

/// float32 to bf16, round to nearest even; NaN stays NaN
/// (upstream `modulation.zig:64  const bf16 = bf16_round.bits`).
#[must_use]
pub fn bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Mirrors `modulation.zig:162  test "modulation bf16: today's bits on every zero, subnormal, infinity and tie; a NaN stays NaN"`.
    #[test]
    fn modulation_bf16_todays_bits_on_every_zero_subnormal_infinity_and_tie_a_nan_stays_nan() {
        // bf16 as it was spelled before it was core's bits(): the oracle for every non-NaN input.
        fn spelled(v: f32) -> u16 {
            let u = v.to_bits();
            (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
        }
        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = bf16(v);
            if !v.is_nan() {
                assert_eq!(spelled(v), h);
            } else {
                assert!(bf16_round::value(h).is_nan());
                assert_eq!(u >> 31, u32::from(h >> 15));
            }
        }
        for i in 0..1u32 << 25 {
            // sign, exponent 0 or 255, every mantissa
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..1u32 << 16 {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        // SplitMix64 stands in for Zig's DefaultPrng stream; the property is identical.
        let mut state: u64 = 1863;
        for _ in 0..1u32 << 22 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            kept((z ^ (z >> 31)) as u32);
        }
        assert_eq!(0x7f80, spelled(f32::from_bits(0x7f80_0001))); // the old copy's +Inf
        assert_eq!(0x8000, spelled(f32::from_bits(0x7fff_8001))); // and its -0
        assert_eq!(0x0000, spelled(f32::from_bits(0xffff_8001))); // and its wrapped +0
        for u in [
            0x7f80_0001,
            0x7fff_8001,
            0xffff_8001,
            0x7fc0_0000,
            0xffff_ffff,
            0x7fbf_ffff,
            0xffa0_0000,
        ] {
            kept(u);
        }
    }

    /// Port-added: the host embedder follows the bf16-rounded
    /// `silu(linear(sinusoid(t)))` chain and the released/FastH3 names.
    #[test]
    fn the_host_embedder_rounds_every_timestep_to_bf16() {
        struct Tiny {
            entries: HashMap<String, Entry>,
            values: HashMap<String, Vec<f32>>,
        }
        impl EmbeddingWeights for Tiny {
            fn entry(&self, name: &str) -> Option<&Entry> {
                self.entries.get(name)
            }
            fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, checkpoint::Error> {
                self.values
                    .get(name)
                    .cloned()
                    .ok_or(checkpoint::Error::MissingTensor)
            }
        }
        let n = names(false);
        assert_eq!(n.in_w, "time_embedder.linear_1.weight");
        assert_eq!(n.final_, "norm_out.linear.");
        assert_eq!(names(true).block, "blocks.");
        let mut entries = HashMap::new();
        let mut values = HashMap::new();
        // dim=2, hidden=2, one timestep
        entries.insert(
            n.in_w.to_owned(),
            Entry {
                dtype: tensorfold_safetensors::DType::F32,
                shape: vec![2, 2],
                start: 0,
                end: 16,
            },
        );
        entries.insert(
            n.in_b.to_owned(),
            Entry {
                dtype: tensorfold_safetensors::DType::F32,
                shape: vec![2],
                start: 0,
                end: 8,
            },
        );
        entries.insert(
            n.out_w.to_owned(),
            Entry {
                dtype: tensorfold_safetensors::DType::F32,
                shape: vec![2, 2],
                start: 0,
                end: 16,
            },
        );
        entries.insert(
            n.out_b.to_owned(),
            Entry {
                dtype: tensorfold_safetensors::DType::F32,
                shape: vec![2],
                start: 0,
                end: 8,
            },
        );
        values.insert(n.in_w.to_owned(), vec![1.0, 0.0, 0.0, 1.0]);
        values.insert(n.in_b.to_owned(), vec![0.0, 0.0]);
        values.insert(n.out_w.to_owned(), vec![1.0, 0.0, 0.0, 1.0]);
        values.insert(n.out_b.to_owned(), vec![0.0, 0.0]);
        let ck = Tiny { entries, values };
        let out = embed(false, &ck, &[0.0]).unwrap();
        assert_eq!(out.len(), 2);
        // sin(0)=0 and cosine(0)=1: hidden becomes (1, 0) after the linear+sigmoid-ish chain
        let hidden0 = silu(1.0);
        assert_eq!(out[0], bf16(silu(hidden0)));
    }

    /// Port-added: linear checks shapes before indexing and sums in f64.
    #[test]
    fn linear_sums_in_f64_and_refuses_mismatched_shapes() {
        let y = linear(&[1.0, 2.0], &[3.0, 4.0], &[0.5], 1, 2).unwrap();
        assert_eq!(y, [11.5]);
        assert!(linear(&[1.0], &[3.0, 4.0], &[0.5], 1, 2).is_err());
    }
}
