//! ``kept_probs``: each reply token's probabilities over the sampler's kept set, from the reply's logprob rows.
//!
//! Port of `zig/src/server/kept_probs.zig` (251 lines). The core sampler's
//! kept-set rule is mirrored locally over `tensorfold_engine::sampling`'s
//! libm exp and numpy pairwise sum, matching `lanes::sampling::kept` bit for bit.

use crate::errors::Refused;
use crate::state::Text;
use serde_json::{json, Value};
use tensorfold_engine::sampling::{exp, pairwise_sum};
use tensorfold_engine::{LogprobRow, Request, Sampling, MAX_TOP};

/// How a reply's rows print: `shown` best tokens of each (the client's count), and the kept set when asked.
///
/// Upstream: `Opts` (kept_probs.zig:14).
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub shown: u8,
    pub kept: bool,
    /// The request's; None: greedy.
    pub sampling: Option<Sampling>,
}

impl Default for Opts {
    /// The field defaults: show 20 best tokens (MAX_TOP), not kept only.
    fn default() -> Opts {
        Opts::new()
    }
}

impl Opts {
    /// The interfaces' default: show 20 best tokens (MAX_TOP), not kept only.
    pub fn new() -> Opts {
        Opts {
            shown: MAX_TOP as u8,
            kept: false,
            sampling: None,
        }
    }
}

/// One kept token and its probability after temperature, top_k, top_p and min_p.
///
/// Upstream: `Kept` (kept_probs.zig:22).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kept {
    pub id: u32,
    pub prob: f64,
}

/// Why a row's kept set cannot be shown: no alternatives, or a top_k the row cannot hold whole.
///
/// Upstream: `error.Failed` (kept_probs.zig:66).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Failed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Failed")
    }
}

impl std::error::Error for Error {}

/// The ``kept_probs`` field: a boolean or null; true needs logprobs asked (chat's ``logprobs``, completions' count).
///
/// Upstream: `asked` (kept_probs.zig:25).
pub fn asked(body: &Value, logprobs: Option<u8>) -> Result<bool, Refused> {
    let Some(v) = body.get("kept_probs").filter(|v| !v.is_null()) else {
        return Ok(false);
    };
    let Value::Bool(on) = v else {
        return Err(Refused::request("kept_probs must be a boolean or null"));
    };
    if *on && logprobs.is_none() {
        return Err(Refused::request(
            "kept_probs requires logprobs: true on chat, or a logprobs count on /v1/completions",
        ));
    }
    Ok(*on)
}

/// The rows a kept_probs request asks the engine for (all 20), or its refusal when the rows can't hold the kept set.
///
/// Upstream: `admit` (kept_probs.zig:35).
pub fn admit(request: &Request<'_>) -> Result<u8, Refused> {
    if request.penalties.active() {
        return Err(Refused::request(
            "kept_probs can't be used with presence_penalty or frequency_penalty: send both as 0",
        ));
    }
    if request.structure.is_some() {
        return Err(Refused::request(
            "kept_probs can't be used with a grammar: the rows are the model's distribution before the grammar's mask",
        ));
    }
    if let Some(s) = request.sampling {
        if s.temperature > 0.0 && (s.top_k == 0 || s.top_k as usize > MAX_TOP) {
            let suffix = if s.top_k == 0 { " (no limit)" } else { "" };
            return Err(Refused::request(format!(
                "kept_probs needs top_k from 1 to {MAX_TOP} so the kept set fits the {MAX_TOP} alternatives each row carries; this request's top_k is {}{suffix}",
                s.top_k
            )));
        }
    }
    Ok(MAX_TOP as u8)
}

/// The print options for a prepared request: the client's own count shown, and the kept set when asked.
///
/// Upstream: `opts` (kept_probs.zig:44).
pub fn opts(input_logprobs: Option<u8>, kept: bool, request: &Request<'_>) -> Opts {
    Opts {
        shown: input_logprobs.unwrap_or(0),
        kept,
        sampling: request.sampling,
    }
}

/// `r`'s kept set in its order: greedy keeps the best token; sampled keeps what ``sampling.kept`` keeps of top_k.
///
/// Upstream: `of` (kept_probs.zig:50).
pub fn of(r: &LogprobRow, s_: Option<Sampling>) -> Result<Vec<Kept>, Error> {
    if r.count == 0 {
        return Err(Error::Failed);
    }
    let Some(s) = s_ else { return Ok(one(r)) };
    if s.temperature <= 0.0 {
        return Ok(one(r));
    }
    if s.top_k == 0 || s.top_k > r.count as u32 {
        return Err(Error::Failed); // a row without the whole top_k can't show the set
    }
    let k = s.top_k as usize;
    let t = s.temperature.max(1e-6);
    let scaled: Vec<f64> = r.logprobs[0..k]
        .iter()
        .map(|&lp| lp as f64 / t)
        .collect();
    let keep = kept(&scaled, s);
    let weights: Vec<f64> = scaled[0..keep]
        .iter()
        .map(|&x| exp(x - scaled[0]))
        .collect();
    let total = pairwise_sum(&weights);
    let mut out = Vec::with_capacity(keep);
    for ((&id, w), _) in r.ids[0..keep]
        .iter()
        .zip(&weights)
        .zip(0..)
    {
        out.push(Kept { id, prob: w / total });
    }
    Ok(out)
}

/// The sampler's kept-set rule over sorted, scaled candidates: top_p cumulative cut, then min_p floor.
///
/// Upstream: `lanes.sampling.kept` (`lanes/sampling.zig:160`), mirrored here
/// because the server crate does not depend on lanes.
fn kept(scaled: &[f64], s: Sampling) -> usize {
    let mut keep = scaled.len();
    if s.top_p > 0.0 && s.top_p < 1.0 {
        let mut probs: Vec<f64> = scaled.iter().map(|&x| exp(x - scaled[0])).collect();
        let total = pairwise_sum(&probs);
        let mut cum = 0.0;
        let mut below = 0usize;
        for p in probs.iter_mut() {
            *p /= total;
            cum += *p;
            if cum < s.top_p {
                below += 1;
            }
        }
        keep = keep.min(below + 1);
    }
    if s.min_p > 0.0 {
        let floor = scaled[0] + s.min_log();
        keep = scaled[..keep].iter().filter(|&&x| x >= floor).count();
    }
    keep
}

fn one(r: &LogprobRow) -> Vec<Kept> {
    vec![Kept {
        id: r.ids[0],
        prob: 1.0,
    }]
}

/// ``[{token, prob}]`` for `r`'s kept set, each token spelled as ``logprobs``' entries spell it.
///
/// Upstream: `value` (kept_probs.zig:82).
pub fn value(text: &Text, r: &LogprobRow, s: Option<Sampling>) -> Result<Value, Error> {
    let set = of(r, s)?;
    let items: Vec<Value> = set
        .iter()
        .map(|kp| {
            json!({
                "token": text.tokenizer.decode(&[kp.id]),
                "prob": kp.prob,
            })
        })
        .collect();
    Ok(Value::Array(items))
}

/// Completions' legacy form when asked: each position's kept set as chat gives it, an empty list for no tokens.
///
/// Upstream: `legacy` (kept_probs.zig:95).
pub fn legacy(items: &[Value], kept: bool) -> Option<Value> {
    if !kept {
        return None;
    }
    Some(Value::Array(
        items
            .iter()
            .map(|r| r.get("kept_probs").cloned().unwrap_or(Value::Null))
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tensorfold_engine::sampling::choose;
    use tensorfold_engine::Penalties;

    fn sampling(seed: u64, temperature: f64, top_k: u32, top_p: f64, min_p: f64) -> Sampling {
        Sampling {
            seed,
            temperature,
            top_p,
            top_k,
            min_p,
        }
    }

    fn row_of(lps: &[f32]) -> LogprobRow {
        let mut r = LogprobRow {
            token: 100,
            logprob: lps[0],
            count: lps.len() as u8,
            ..LogprobRow::default()
        };
        for (i, &lp) in lps.iter().enumerate() {
            r.ids[i] = 100 + i as u32;
            r.logprobs[i] = lp;
        }
        r
    }

    /// Upstream: kept_probs.zig:117 "the kept set by hand: top_k, top_p's
    /// cumulative cut, min_p's floor, then renormalized at the temperature".
    #[test]
    fn the_kept_set_by_hand_top_k_top_ps_cumulative_cut_min_ps_floor_then_renormalized_at_the_temperature() {
        let r = row_of(&[0.5f32.ln(), 0.3f32.ln(), 0.15f32.ln(), 0.05f32.ln()]);
        let cases: [(Sampling, Vec<f64>); 3] = [
            (
                sampling(1, 1.0, 4, 0.9, 0.0),
                vec![0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95],
            ),
            (
                sampling(1, 1.0, 4, 0.9, 0.4),
                vec![0.625, 0.375],
            ),
            (
                sampling(1, 2.0, 2, 1.0, 0.0),
                vec![
                    0.5f64.sqrt() / (0.5f64.sqrt() + 0.3f64.sqrt()),
                    0.3f64.sqrt() / (0.5f64.sqrt() + 0.3f64.sqrt()),
                ],
            ),
        ];
        for (s, want) in cases {
            let set = of(&r, Some(s)).unwrap();
            assert_eq!(want.len(), set.len());
            for (i, (kp, p)) in set.iter().zip(&want).enumerate() {
                assert_eq!(100 + i as u32, kp.id);
                assert!((p - kp.prob).abs() <= 1e-6, "{} vs {}", kp.prob, p);
            }
        }
        // greedy, by no sampling or by temperature 0: the best token, certain
        for s in [None, Some(sampling(1, 0.0, 0, 0.95, 0.0))] {
            let set = of(&r, s).unwrap();
            assert_eq!(1, set.len());
            assert_eq!(100, set[0].id);
            assert_eq!(1.0, set[0].prob);
        }
        // a top_k past the row's alternatives, or none, can't be shown whole
        for k in [0u32, 5] {
            assert_eq!(of(&r, Some(sampling(1, 1.0, k, 0.95, 0.0))), Err(Error::Failed));
        }
    }

    /// Upstream: kept_probs.zig:142 "every token the sampler draws is in
    /// the kept set, each at about its reported probability".
    #[test]
    fn every_token_the_sampler_draws_is_in_the_kept_set_each_at_about_its_reported_probability() {
        let mut lps = [0f32; MAX_TOP];
        for (i, lp) in lps.iter_mut().enumerate() {
            *lp = -0.25 * i as f32 - 0.03 * (i * i) as f32;
        }
        let r = row_of(&lps);
        let values: Vec<f64> = lps
            .iter()
            .enumerate()
            .map(|(i, &lp)| (lp, 100 + i as u64))
            .map(|_| 0.0)
            .collect();
        let _ = values;
        let configs = [
            sampling(11, 1.0, 20, 0.95, 0.0),
            sampling(12, 0.6, 8, 0.9, 0.05),
            sampling(13, 1.5, 20, 1.0, 0.1),
            sampling(14, 1.0, 3, 0.0, 0.0),
        ];
        let n = 20_000;
        for s in configs {
            let set = of(&r, Some(s)).unwrap();
            let sum: f64 = set.iter().map(|kp| kp.prob).sum();
            assert!((sum - 1.0).abs() <= 1e-12);
            let mut counts = vec![0u32; set.len()];
            let ids: Vec<u64> = lps
                .iter()
                .enumerate()
                .map(|(i, _)| 100 + i as u64)
                .collect();
            let vals: Vec<f64> = lps.iter().map(|&x| x as f64).collect();
            for position in 0..n {
                let id = choose(&vals, &ids, position as u64, s).unwrap();
                let at = set
                    .iter()
                    .position(|kp| kp.id as u64 == id)
                    .expect("draw outside kept set");
                counts[at] += 1;
            }
            for (kp, c) in set.iter().zip(&counts) {
                let seen = *c as f64 / n as f64;
                assert!(
                    (seen - kp.prob).abs()
                        <= 4.0 * (kp.prob * (1.0 - kp.prob) / n as f64).sqrt() + 1e-3,
                    "id {} seen {} prob {}",
                    kp.id,
                    seen,
                    kp.prob
                );
            }
        }
    }

    /// Upstream: kept_probs.zig:225 "admit: 20 rows asked; sampled top_k
    /// must fit them, and penalties or a grammar are refused".
    #[test]
    fn admit_20_rows_asked_sampled_top_k_must_fit_them_and_penalties_or_a_grammar_are_refused() {
        let mut req = Request {
            max_tokens: 1,
            ..Request::default()
        };
        assert_eq!(Ok(20), admit(&req)); // greedy: any top_k
        req.sampling = Some(sampling(1, 1.0, 20, 0.95, 0.0));
        assert_eq!(Ok(20), admit(&req));
        for k in [0u32, 21, 50] {
            req.sampling.as_mut().unwrap().top_k = k;
            let err = admit(&req).unwrap_err();
            assert!(err.message.contains("top_k"), "{}", err.message);
            if k == 0 {
                assert!(err.message.contains("(no limit)"));
            }
        }
        req.sampling.as_mut().unwrap().top_k = 5;
        for p in [
            Penalties {
                presence: 1.5,
                frequency: 0.0,
            },
            Penalties {
                presence: 0.0,
                frequency: 0.25,
            },
        ] {
            req.penalties = p;
            assert!(admit(&req).is_err());
        }
        req.penalties = Penalties::default();
        req.structure = Some(tensorfold_engine::Structure {
            kind: tensorfold_engine::StructureKind::Json,
            ..tensorfold_engine::Structure::default()
        });
        assert!(admit(&req).is_err());
    }

    /// Port-added: `asked`'s bool/null rule and its logprobs requirement.
    #[test]
    fn asked_accepts_null_or_bool_and_requires_logprobs_for_true() {
        assert_eq!(asked(&json!({}), None), Ok(false));
        assert_eq!(asked(&json!({"kept_probs": null}), None), Ok(false));
        assert_eq!(asked(&json!({"kept_probs": false}), None), Ok(false));
        assert_eq!(asked(&json!({"kept_probs": true}), Some(2)), Ok(true));
        let err = asked(&json!({"kept_probs": 1}), None).unwrap_err();
        assert_eq!(err.message, "kept_probs must be a boolean or null");
        let err = asked(&json!({"kept_probs": true}), None).unwrap_err();
        assert_eq!(
            err.message,
            "kept_probs requires logprobs: true on chat, or a logprobs count on /v1/completions"
        );
    }

    /// Port-added: `legacy` projects each position's kept set and is null when not asked.
    #[test]
    fn legacy_projects_each_positions_kept_set_only_when_asked() {
        assert!(legacy(&[], false).is_none());
        let items = vec![
            json!({"kept_probs": [{"token": "a", "prob": 1.0}]}),
            json!({}),
        ];
        assert_eq!(
            legacy(&items, true),
            Some(json!([[{"token": "a", "prob": 1.0}], null]))
        );
    }
}
