//! FP64 host primitives: causal bounds and a learned sink logit with zero
//! value. No GPU execution path.
//!
//! Port of `zig/src/families/gpt_oss/attention.zig` (58 lines).

use crate::config::{Config, Kind};

/// Why the attention primitive was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPosition,
    BadAttentionShape,
    NonfiniteAttention,
    EmptyAttention,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadPosition => "BadPosition",
            Error::BadAttentionShape => "BadAttentionShape",
            Error::NonfiniteAttention => "NonfiniteAttention",
            Error::EmptyAttention => "EmptyAttention",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub begin: usize,
    pub end: usize,
}

/// Reference convention: a sliding window includes the current token; end is
/// exclusive. Checkpoint fidelity is open.
///
/// Upstream: `attention.zig:8  pub fn bounds`.
///
/// # Errors
/// [`Error::BadPosition`] past the context or the layer count.
pub fn bounds(c: &Config, layer: usize, position: usize) -> Result<Bounds, Error> {
    if position >= c.context as usize {
        return Err(Error::BadPosition);
    }
    let end = position + 1;
    let kind = c.kind(layer).map_err(|_| Error::BadPosition)?;
    Ok(Bounds {
        begin: if kind == Kind::Sliding {
            end.saturating_sub(c.window as usize)
        } else {
            0
        },
        end,
    })
}

/// Explicit denominator-only sink convention; scores are already
/// scaled/rotated, values are [keys,width].
///
/// Upstream: `attention.zig:15  pub fn combine`.
///
/// # Errors
/// The attention shape or finiteness refusals.
pub fn combine(
    scores: &[f64],
    values: &[f64],
    width: usize,
    sink: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    let n = scores
        .len()
        .checked_mul(width)
        .ok_or(Error::BadAttentionShape)?;
    if width == 0 || out.len() != width || values.len() != n {
        return Err(Error::BadAttentionShape);
    }
    if !sink.is_finite() && sink != f64::NEG_INFINITY {
        return Err(Error::NonfiniteAttention);
    }
    if scores.is_empty() && sink == f64::NEG_INFINITY {
        return Err(Error::EmptyAttention);
    }
    let mut maximum = sink;
    for &s in scores {
        if !s.is_finite() {
            return Err(Error::NonfiniteAttention);
        }
        maximum = maximum.max(s);
    }
    for &v in values {
        if !v.is_finite() {
            return Err(Error::NonfiniteAttention);
        }
    }
    let mut denominator: f64 = (sink - maximum).exp();
    for &s in scores {
        denominator += (s - maximum).exp();
    }
    for (column, value) in out.iter_mut().enumerate() {
        let mut sum: f64 = 0.0;
        for (row_index, &s) in scores.iter().enumerate() {
            sum += (s - maximum).exp() * values[row_index * width + column];
        }
        *value = sum / denominator;
    }
    Ok(())
}

/// Remove future and out-of-window keys before reading their logits or
/// values, including nonfinite masked inputs.
///
/// Upstream: `attention.zig:39  pub fn row`.
///
/// # Errors
/// The bounds, shape or finiteness refusals.
#[allow(clippy::too_many_arguments)]
pub fn row(
    c: &Config,
    layer: usize,
    position: usize,
    scores: &[f64],
    values: &[f64],
    width: usize,
    sink: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    let visible = bounds(c, layer, position)?;
    let n = scores
        .len()
        .checked_mul(width)
        .ok_or(Error::BadAttentionShape)?;
    if visible.end > scores.len() || values.len() != n {
        return Err(Error::BadAttentionShape);
    }
    combine(
        &scores[visible.begin..visible.end],
        &values[visible.begin * width..visible.end * width],
        width,
        sink,
        out,
    )
}

/// One already-rotated query and its selected KV head, using FP64 dots and
/// 1/sqrt(head_dim); no RoPE policy implied.
///
/// Upstream: `attention.zig:47  pub fn reference`.
///
/// # Errors
/// The bounds, shape or finiteness refusals.
#[allow(clippy::too_many_arguments)]
pub fn reference(
    c: &Config,
    layer: usize,
    position: usize,
    query: &[f64],
    keys: &[f64],
    values: &[f64],
    sink: f64,
    out: &mut [f64],
) -> Result<(), Error> {
    let width = c.head_dim as usize;
    if width == 0
        || query.len() != width
        || out.len() != width
        || keys.len() % width != 0
        || values.len() != keys.len()
    {
        return Err(Error::BadAttentionShape);
    }
    let visible = bounds(c, layer, position)?;
    if visible.end > keys.len() / width {
        return Err(Error::BadAttentionShape);
    }
    for &v in query {
        if !v.is_finite() {
            return Err(Error::NonfiniteAttention);
        }
    }
    let scale = 1.0 / (width as f64).sqrt();
    let mut scores = vec![0f64; visible.end - visible.begin];
    for (offset, score) in scores.iter_mut().enumerate() {
        let index = visible.begin + offset;
        let mut sum: f64 = 0.0;
        for (&q, &k) in query.iter().zip(&keys[index * width..][..width]) {
            sum += q * k;
        }
        *score = sum * scale;
    }
    combine(
        &scores,
        &values[visible.begin * width..visible.end * width],
        width,
        sink,
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse, Why};

    fn load() -> Config {
        parse(
            include_str!("../fixtures/config.json").as_bytes(),
            &mut Why::default(),
        )
        .unwrap()
    }

    /// Mirrors arithmetic_test.zig:7.
    #[test]
    fn gpt_oss_sink_has_probability_mass_but_contributes_no_value() {
        let mut out = [0f64; 1];
        combine(&[0.0], &[8.0], 1, 0.0, &mut out).unwrap();
        assert_eq!(4.0, out[0]);
        combine(&[0.0, 0.0], &[3.0, 9.0], 1, 0.0, &mut out).unwrap();
        assert_eq!(4.0, out[0]);
        combine(&[1000.0], &[8.0], 1, 1000.0, &mut out).unwrap();
        assert_eq!(4.0, out[0]);
        combine(&[], &[], 1, 0.0, &mut out).unwrap();
        assert_eq!(0.0, out[0]);
        assert_eq!(
            combine(&[f64::NAN], &[1.0], 1, 0.0, &mut out).unwrap_err(),
            Error::NonfiniteAttention
        );
    }

    /// Mirrors arithmetic_test.zig:20.
    #[test]
    fn gpt_oss_fp64_attention_reference_scales_qk_and_includes_the_sink_without_reading_future_keys()
    {
        let c = load();
        let mut q = [0f64; 64];
        q[0] = 8.0;
        let mut keys = [f64::NAN; 128];
        for k in &mut keys[..64] {
            *k = 0.0;
        }
        keys[0] = 1.0;
        let mut values = [f64::NAN; 128];
        for v in &mut values[..64] {
            *v = 4.0;
        }
        let mut out = [0f64; 64];
        reference(&c, 0, 0, &q, &keys, &values, 0.0, &mut out).unwrap();
        for v in out {
            assert!((v - 2.9242343145200196).abs() < 1e-14);
        }
    }

    /// Mirrors arithmetic_test.zig:34.
    #[test]
    fn gpt_oss_full_and_sliding_attention_use_layer_types_with_explicit_inclusive_window_bounds() {
        let c = load();
        let slide = bounds(&c, 0, 128).unwrap();
        assert_eq!(1, slide.begin);
        assert_eq!(129, slide.end);
        let full = bounds(&c, 1, 128).unwrap();
        assert_eq!(0, full.begin);
        assert_eq!(129, full.end);
        assert_eq!(0, bounds(&c, 0, 127).unwrap().begin);
        assert_eq!(
            bounds(&c, 0, c.context as usize).unwrap_err(),
            Error::BadPosition
        );
    }

    /// Mirrors arithmetic_test.zig:46.
    #[test]
    fn gpt_oss_masked_keys_are_omitted_before_logits_and_values_are_read() {
        let c = load();
        let mut logits = [0f64; 130];
        let mut values = [4f64; 130];
        logits[0] = f64::NAN;
        values[0] = f64::NAN;
        logits[129] = f64::NAN;
        values[129] = f64::INFINITY;
        let mut out = [0f64; 1];
        row(&c, 0, 128, &logits, &values, 1, f64::NEG_INFINITY, &mut out).unwrap();
        assert_eq!(4.0, out[0]);
        assert_eq!(
            row(&c, 1, 128, &logits, &values, 1, 0.0, &mut out).unwrap_err(),
            Error::NonfiniteAttention
        );
    }
}
