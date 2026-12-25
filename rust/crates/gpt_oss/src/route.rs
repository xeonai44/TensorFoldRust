//! Host top-k selection from router projection-plus-bias logits. Normalization
//! is an explicit separate operation.
//!
//! Port of `zig/src/families/gpt_oss/route.zig` (37 lines).

use crate::config::{Config, MAX_TOPK};

/// Why the router primitive was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRouterShape,
    NonfiniteRouter,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadRouterShape => "BadRouterShape",
            Error::NonfiniteRouter => "NonfiniteRouter",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Selected {
    pub ids: [u32; MAX_TOPK],
    pub logits: [f64; MAX_TOPK],
    pub len: usize,
}

/// Reference convention: descending finite logits, lower expert ID first on
/// ties. This does not choose weights.
///
/// Upstream: `route.zig:8  pub fn select`.
///
/// # Errors
/// [`Error::BadRouterShape`] for a mismatched width, or
/// [`Error::NonfiniteRouter`] for a nonfinite logit.
pub fn select(c: &Config, logits: &[f64]) -> Result<Selected, Error> {
    if logits.len() != c.experts as usize
        || c.topk == 0
        || c.topk as usize > MAX_TOPK
        || c.topk as usize > logits.len()
    {
        return Err(Error::BadRouterShape);
    }
    let mut out = Selected {
        ids: [0; MAX_TOPK],
        logits: [f64::NEG_INFINITY; MAX_TOPK],
        len: c.topk as usize,
    };
    for (id, &score) in logits.iter().enumerate() {
        if !score.is_finite() {
            return Err(Error::NonfiniteRouter);
        }
        let mut at: usize = 0;
        while at < out.len && score <= out.logits[at] {
            at += 1;
        }
        if at == out.len {
            continue;
        }
        let mut end = out.len - 1;
        while end > at {
            out.logits[end] = out.logits[end - 1];
            out.ids[end] = out.ids[end - 1];
            end -= 1;
        }
        out.logits[at] = score;
        out.ids[at] = id as u32;
    }
    Ok(out)
}

/// Explicit host reference for softmax over selected logits; the packet does
/// not establish its model integration.
///
/// Upstream: `route.zig:30  pub fn softmaxSelected`.
///
/// # Errors
/// The shape or finiteness refusals.
pub fn softmax_selected(logits: &[f64], out: &mut [f64]) -> Result<(), Error> {
    if logits.is_empty() || out.len() != logits.len() {
        return Err(Error::BadRouterShape);
    }
    let mut maximum = f64::NEG_INFINITY;
    for &v in logits {
        if !v.is_finite() {
            return Err(Error::NonfiniteRouter);
        }
        maximum = maximum.max(v);
    }
    let mut sum: f64 = 0.0;
    for &v in logits {
        sum += (v - maximum).exp();
    }
    for (weight, &v) in out.iter_mut().zip(logits) {
        *weight = (v - maximum).exp() / sum;
    }
    Ok(())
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

    /// Mirrors arithmetic_test.zig:60.
    #[test]
    fn gpt_oss_router_selects_experts_per_token_raw_logits_with_deterministic_low_id_ties() {
        let c = load();
        let mut logits = [-100f64; 32];
        logits[7] = 9.0;
        logits[2] = 9.0;
        logits[20] = 8.0;
        logits[31] = 7.0;
        let selected = select(&c, &logits).unwrap();
        assert_eq!(4, selected.len);
        assert_eq!(&[2u32, 7, 20, 31], &selected.ids[..selected.len]);
        assert_eq!(&[9.0, 9.0, 8.0, 7.0], &selected.logits[..selected.len]);
        let mut weights = [0f64; 4];
        softmax_selected(&[0.0, 0.0, 0.0, 0.0], &mut weights).unwrap();
        assert_eq!(&[0.25; 4], &weights);
        logits[0] = f64::NAN;
        assert_eq!(select(&c, &logits).unwrap_err(), Error::NonfiniteRouter);
        assert_eq!(
            select(&c, &logits[..31]).unwrap_err(),
            Error::BadRouterShape
        );
    }
}
