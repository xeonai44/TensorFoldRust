//! A row's logprobs for the hy4 backend: fp64 log-softmax of the fp32 logits, the token's rank and the top k.
//!
//! Port of `zig/src/families/hy4_flash/fp8/logprobs.zig` (44 lines). The
//! `lanes.logprob.Row` shape is mirrored locally so the crate needs no lanes
//! dependency (same layout as `core/lanes/logprob.zig:10`).
#![allow(non_upper_case_globals)]

/// Upstream `core/lanes/logprob.zig:5  pub const max_top`.
pub const MAX_TOP: usize = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    LogprobRow,
    NonFiniteLogit,
    NoFiniteLogit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::LogprobRow => "LogprobRow",
            Error::NonFiniteLogit => "NonFiniteLogit",
            Error::NoFiniteLogit => "NoFiniteLogit",
        })
    }
}

impl std::error::Error for Error {}

/// The words a backend writes for one row.
///
/// Upstream: `core/lanes/logprob.zig:10  pub const Row`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub token: u32,
    pub logprob: f32,
    pub count: u8,
    pub ids: [u32; MAX_TOP],
    pub logprobs: [f32; MAX_TOP],
    pub rank: u32,
}

/// Upstream: `logprobs.zig:8  pub fn scoreLogprobs`.
///
/// # Errors
/// `LogprobRow` for an empty row, a token past the row or `k > MAX_TOP`;
/// `NonFiniteLogit` for a NaN or +inf logit; `NoFiniteLogit` when no finite
/// maximum exists (all `-inf`).
pub fn score_logprobs(values: &[f32], token: u32, k: u8) -> Result<Row, Error> {
    if values.is_empty() || token as usize >= values.len() || k as usize > MAX_TOP {
        return Err(Error::LogprobRow);
    }
    let mut maximum = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() || v == f32::INFINITY {
            return Err(Error::NonFiniteLogit);
        }
        maximum = maximum.max(f64::from(v));
    }
    if !maximum.is_finite() {
        return Err(Error::NoFiniteLogit);
    }
    let mut sum = 0.0f64;
    for &v in values {
        sum += (f64::from(v) - maximum).exp();
    }
    let mass = sum.ln();
    let want = usize::from(k).min(values.len());
    let mut out = Row {
        token,
        logprob: ((f64::from(values[token as usize]) - maximum) - mass) as f32,
        count: 0,
        ids: [0; MAX_TOP],
        logprobs: [0.0; MAX_TOP],
        rank: 0,
    };
    for (id, &v) in values.iter().enumerate() {
        if v >= values[token as usize] {
            out.rank += 1;
        }
        let mut at = 0usize;
        while at < usize::from(out.count) && values[out.ids[at] as usize] >= v {
            at += 1;
        }
        if at >= want {
            continue;
        }
        let end = usize::from(out.count).min(want - 1);
        let mut j = end;
        while j > at {
            out.ids[j] = out.ids[j - 1];
            j -= 1;
        }
        out.ids[at] = u32::try_from(id).expect("index fits u32");
        out.count = (usize::from(out.count) + 1).min(want) as u8;
    }
    for i in 0..usize::from(out.count) {
        let id = out.ids[i] as usize;
        out.logprobs[i] = ((f64::from(values[id]) - maximum) - mass) as f32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `logprobs.zig:34  test "scoreLogprobs normalizes in fp64 and ranks top tokens"`.
    #[test]
    fn score_logprobs_normalizes_in_fp64_and_ranks_top_tokens() {
        let vals = [1.0f32, 3.0, 2.0, -1.0];
        let r = score_logprobs(&vals, 2, 3).expect("row");
        assert_eq!(r.token, 2);
        assert_eq!(r.rank, 2);
        assert_eq!(r.count, 3);
        assert_eq!(&r.ids[..3], &[1, 2, 0]);
        let mass = (1.0f64 + (-1.0f64).exp() + (-2.0f64).exp() + (-4.0f64).exp()).ln();
        let expected_token = (-1.0 - mass) as f32;
        let expected_top = (-mass) as f32;
        assert!((r.logprobs[0] - expected_top).abs() < 1e-6);
        assert!((r.logprob - expected_token).abs() < 1e-6);
    }

    /// Port-added: refusal paths and tie ordering (lower id first).
    #[test]
    fn port_added_refusals_and_ties() {
        assert_eq!(score_logprobs(&[], 0, 1), Err(Error::LogprobRow));
        assert_eq!(score_logprobs(&[1.0], 1, 1), Err(Error::LogprobRow));
        assert_eq!(score_logprobs(&[1.0], 0, 21), Err(Error::LogprobRow));
        assert_eq!(
            score_logprobs(&[f32::NAN, 1.0], 0, 1),
            Err(Error::NonFiniteLogit)
        );
        assert_eq!(
            score_logprobs(&[1.0, f32::INFINITY], 0, 1),
            Err(Error::NonFiniteLogit)
        );
        assert_eq!(
            score_logprobs(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 0, 1),
            Err(Error::NoFiniteLogit)
        );
        let r = score_logprobs(&[2.0, 2.0, 2.0], 1, 2).expect("ties");
        assert_eq!(r.rank, 3);
        assert_eq!(&r.ids[..2], &[0, 1]);
        // k larger than the row clamps to its length.
        let r = score_logprobs(&[1.0, 2.0], 1, 20).expect("clamped");
        assert_eq!(r.count, 2);
        assert_eq!(&r.ids[..2], &[1, 0]);
    }
}
