//! Bit-exactness-gated coordinate-descent A-B-B-A autotuner runner over
//! runtime `TF_*` performance knobs.
//!
//! Port of `zig/src/core/tune_runner.zig` (310 lines). Upstream's `Probe`
//! vtable and allocator/`std.Io` arguments become a safe [`Probe`] trait (with
//! a blanket implementation for closures), owned [`Vec`]s and a monotonic
//! [`std::time::Instant`] clock; [`Config::clock`] injects a deterministic
//! clock for tests, mirroring upstream's `nowNsFn`.

use std::sync::OnceLock;
use std::time::Instant;

use crate::tune_catalog::{self, BackendScope, Knob};
use crate::tune_profile;

pub use crate::tune_profile::Override;

/// What one probe run reports (`tune_runner.zig:15  ProbeResult`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeResult {
    pub tokens_sha256: [u8; 32],
    pub logits_sha256: [u8; 32],
    pub median_tok_s: f64,
    pub p95_ms: f64,
}

/// A measurement source over knob overrides (`tune_runner.zig:22  Probe`).
/// Upstream's `(ctx, measureFn)` pair is a trait object in safe Rust; closures
/// returning `Result<ProbeResult, E>` implement it automatically.
pub trait Probe {
    type Error: std::error::Error;

    fn measure(&mut self, overrides: &[Override]) -> Result<ProbeResult, Self::Error>;
}

impl<F, E> Probe for F
where
    F: FnMut(&[Override]) -> Result<ProbeResult, E>,
    E: std::error::Error,
{
    type Error = E;

    fn measure(&mut self, overrides: &[Override]) -> Result<ProbeResult, Self::Error> {
        self(overrides)
    }
}

/// Why a trial was rejected (`tune_runner.zig:32  RejectionReason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionReason {
    None,
    TokenMismatch,
    LogitHashMismatch,
    InsufficientGain,
    AbbaNoise,
    OrderAffectingBlocked,
    InvalidMetric,
    BudgetExhausted,
}

impl RejectionReason {
    /// Upstream's tag spelling.
    pub fn label(self) -> &'static str {
        match self {
            RejectionReason::None => "none",
            RejectionReason::TokenMismatch => "token_mismatch",
            RejectionReason::LogitHashMismatch => "logit_hash_mismatch",
            RejectionReason::InsufficientGain => "insufficient_gain",
            RejectionReason::AbbaNoise => "abba_noise",
            RejectionReason::OrderAffectingBlocked => "order_affecting_blocked",
            RejectionReason::InvalidMetric => "invalid_metric",
            RejectionReason::BudgetExhausted => "budget_exhausted",
        }
    }
}

impl std::fmt::Display for RejectionReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// One candidate evaluation's record (`tune_runner.zig:43  TrialRecord`).
#[derive(Clone, Debug, PartialEq)]
pub struct TrialRecord {
    pub knob_name: String,
    pub candidate_value: String,
    pub accepted: bool,
    pub reason: RejectionReason,
    pub gain_pct: f64,
    pub a1_tok_s: f64,
    pub b1_tok_s: f64,
    pub b2_tok_s: f64,
    pub a2_tok_s: f64,
}

/// The sweep's inputs (`tune_runner.zig:56  Config`).
pub struct Config {
    pub backend: BackendScope,
    pub budget_seconds: f64,
    pub min_gain_pct: f64,
    pub allow_order_affecting: bool,
    pub knobs: Option<Vec<Knob>>,
    /// Deterministic clock returning nanoseconds, mirroring upstream's
    /// `now_ns_ctx`/`nowNsFn` pair.
    pub clock: Option<Box<dyn FnMut() -> i128>>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            backend: BackendScope::All,
            budget_seconds: 60.0,
            min_gain_pct: 2.0,
            allow_order_affecting: false,
            knobs: None,
            clock: None,
        }
    }
}

/// Why a sweep could not run (`tune_runner.zig:186  runSweep` errors). The
/// probe's own error rides [`SweepError::Probe`].
#[derive(Debug)]
pub enum SweepError<E> {
    InvalidConfig,
    InvalidBaseline,
    Probe(E),
}

impl<E: std::fmt::Display> std::fmt::Display for SweepError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SweepError::InvalidConfig => f.write_str("InvalidConfig"),
            SweepError::InvalidBaseline => f.write_str("InvalidBaseline"),
            SweepError::Probe(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SweepError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SweepError::Probe(e) => Some(e),
            _ => None,
        }
    }
}

/// The sweep's outcome (`tune_runner.zig:68  SweepResult`).
#[derive(Clone, Debug, PartialEq)]
pub struct SweepResult {
    pub baseline: ProbeResult,
    pub final_tok_s: f64,
    pub median_gain_pct: f64,
    pub exact_verified: bool,
    pub budget_exhausted: bool,
    pub overrides: Vec<Override>,
    pub trials: Vec<TrialRecord>,
}

impl SweepResult {
    /// Builds the persisted profile for this sweep
    /// (`tune_runner.zig:77  toProfile`). Upstream takes an allocator and
    /// `std.Io` for the UTC timestamp; the put is owned and reads the system
    /// clock.
    pub fn to_profile(
        &self,
        device_fingerprint: &str,
        checkpoint_id: &str,
        binary_version: &str,
    ) -> tune_profile::Profile {
        tune_profile::Profile {
            schema_version: tune_profile::CURRENT_SCHEMA_VERSION,
            device_fingerprint: device_fingerprint.to_owned(),
            checkpoint_id: checkpoint_id.to_owned(),
            binary_version: binary_version.to_owned(),
            baseline_logit_sha256: tune_profile::format_sha256_hex(self.baseline.logits_sha256),
            exact_verified: self.exact_verified,
            overrides: self.overrides.clone(),
            median_gain_pct: self.median_gain_pct,
            measured_at_utc: tune_profile::format_utc_timestamp(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CandidateEval {
    passed: bool,
    reason: RejectionReason,
    mean_gain_pct: f64,
    mean_b_tok_s: f64,
    a1_tok_s: f64,
    b1_tok_s: f64,
    b2_tok_s: f64,
    a2_tok_s: f64,
    /// A1 or A2 (the settings already kept) failed a token or logit hash
    /// check: the sweep keeps nothing.
    current_mismatch: bool,
}

fn is_valid_result(res: ProbeResult) -> bool {
    res.median_tok_s.is_finite()
        && res.median_tok_s > 0.0
        && res.p95_ms.is_finite()
        && res.p95_ms >= 0.0
}

fn check_exact(baseline: ProbeResult, sample: ProbeResult) -> RejectionReason {
    if sample.tokens_sha256 != baseline.tokens_sha256 {
        return RejectionReason::TokenMismatch;
    }
    if sample.logits_sha256 != baseline.logits_sha256 {
        return RejectionReason::LogitHashMismatch;
    }
    RejectionReason::None
}

fn default_now_ns() -> i128 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_nanos() as i128
}

fn now_ns(config: &mut Config) -> i128 {
    if let Some(f) = config.clock.as_mut() {
        return f();
    }
    default_now_ns()
}

fn budget_exceeded(config: &mut Config, start_ns: i128) -> bool {
    let elapsed_ns = now_ns(config) - start_ns;
    if elapsed_ns <= 0 {
        return false;
    }
    let elapsed_s = elapsed_ns as f64 / 1_000_000_000.0;
    elapsed_s >= config.budget_seconds
}

/// Evaluates one candidate using an A-B-B-A sandwich with hard token/logit
/// exactness gates (`tune_runner.zig:118  evaluateAbba`).
fn evaluate_abba<P: Probe>(
    probe: &mut P,
    baseline: ProbeResult,
    current_overrides: &[Override],
    trial_overrides: &[Override],
    min_gain_pct: f64,
) -> Result<CandidateEval, P::Error> {
    let a1 = probe.measure(current_overrides)?;
    // Hashes first: a kept-settings hash failure invalidates the sweep even
    // when its rate is unusable.
    let a1_exact = check_exact(baseline, a1);
    if a1_exact != RejectionReason::None {
        return Ok(CandidateEval {
            passed: false,
            reason: a1_exact,
            mean_gain_pct: 0.0,
            mean_b_tok_s: 0.0,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: 0.0,
            b2_tok_s: 0.0,
            a2_tok_s: 0.0,
            current_mismatch: true,
        });
    }
    if !is_valid_result(a1) {
        return Ok(CandidateEval {
            passed: false,
            reason: RejectionReason::InvalidMetric,
            mean_gain_pct: 0.0,
            mean_b_tok_s: 0.0,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: 0.0,
            b2_tok_s: 0.0,
            a2_tok_s: 0.0,
            current_mismatch: false,
        });
    }
    let b1 = probe.measure(trial_overrides)?;
    let b1_exact = check_exact(baseline, b1);
    if b1_exact != RejectionReason::None {
        return Ok(CandidateEval {
            passed: false,
            reason: b1_exact,
            mean_gain_pct: 0.0,
            mean_b_tok_s: b1.median_tok_s,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: 0.0,
            a2_tok_s: 0.0,
            current_mismatch: false,
        });
    }
    if !is_valid_result(b1) {
        return Ok(CandidateEval {
            passed: false,
            reason: RejectionReason::InvalidMetric,
            mean_gain_pct: 0.0,
            mean_b_tok_s: 0.0,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: 0.0,
            a2_tok_s: 0.0,
            current_mismatch: false,
        });
    }
    let b2 = probe.measure(trial_overrides)?;
    let b2_exact = check_exact(baseline, b2);
    if b2_exact != RejectionReason::None {
        return Ok(CandidateEval {
            passed: false,
            reason: b2_exact,
            mean_gain_pct: 0.0,
            mean_b_tok_s: b2.median_tok_s,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: b2.median_tok_s,
            a2_tok_s: 0.0,
            current_mismatch: false,
        });
    }
    if !is_valid_result(b2) {
        return Ok(CandidateEval {
            passed: false,
            reason: RejectionReason::InvalidMetric,
            mean_gain_pct: 0.0,
            mean_b_tok_s: 0.0,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: b2.median_tok_s,
            a2_tok_s: 0.0,
            current_mismatch: false,
        });
    }
    let a2 = probe.measure(current_overrides)?;
    let a2_exact = check_exact(baseline, a2);
    if a2_exact != RejectionReason::None {
        return Ok(CandidateEval {
            passed: false,
            reason: a2_exact,
            mean_gain_pct: 0.0,
            mean_b_tok_s: 0.0,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: b2.median_tok_s,
            a2_tok_s: a2.median_tok_s,
            current_mismatch: true,
        });
    }
    if !is_valid_result(a2) {
        return Ok(CandidateEval {
            passed: false,
            reason: RejectionReason::InvalidMetric,
            mean_gain_pct: 0.0,
            mean_b_tok_s: 0.0,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: b2.median_tok_s,
            a2_tok_s: a2.median_tok_s,
            current_mismatch: false,
        });
    }
    let max_a = a1.median_tok_s.max(a2.median_tok_s);
    let min_b = b1.median_tok_s.min(b2.median_tok_s);
    let mean_a = 0.5 * (a1.median_tok_s + a2.median_tok_s);
    let mean_b = 0.5 * (b1.median_tok_s + b2.median_tok_s);
    let mean_gain_pct = ((mean_b - mean_a) / mean_a) * 100.0;
    let threshold = max_a * (1.0 + min_gain_pct / 100.0);
    if min_b >= threshold {
        return Ok(CandidateEval {
            passed: true,
            reason: RejectionReason::None,
            mean_gain_pct,
            mean_b_tok_s: mean_b,
            a1_tok_s: a1.median_tok_s,
            b1_tok_s: b1.median_tok_s,
            b2_tok_s: b2.median_tok_s,
            a2_tok_s: a2.median_tok_s,
            current_mismatch: false,
        });
    }
    let why = if mean_gain_pct >= min_gain_pct {
        RejectionReason::AbbaNoise
    } else {
        RejectionReason::InsufficientGain
    };
    Ok(CandidateEval {
        passed: false,
        reason: why,
        mean_gain_pct,
        mean_b_tok_s: mean_b,
        a1_tok_s: a1.median_tok_s,
        b1_tok_s: b1.median_tok_s,
        b2_tok_s: b2.median_tok_s,
        a2_tok_s: a2.median_tok_s,
        current_mismatch: false,
    })
}

/// Runs coordinate-descent A-B-B-A sweep across cataloged knobs within budget
/// and exactness constraints (`tune_runner.zig:186  runSweep`).
///
/// # Errors
/// [`SweepError::InvalidConfig`], [`SweepError::InvalidBaseline`], or the
/// probe's error wrapped in [`SweepError::Probe`].
pub fn run_sweep<P: Probe>(
    probe: &mut P,
    config: Config,
) -> Result<SweepResult, SweepError<P::Error>> {
    let mut config = config;
    if !config.min_gain_pct.is_finite() || config.min_gain_pct < 0.0 {
        return Err(SweepError::InvalidConfig);
    }
    if !config.budget_seconds.is_finite() || config.budget_seconds < 0.0 {
        return Err(SweepError::InvalidConfig);
    }
    let start_ns = now_ns(&mut config);
    let baseline = probe.measure(&[]).map_err(SweepError::Probe)?;
    if !is_valid_result(baseline) {
        return Err(SweepError::InvalidBaseline);
    }
    let mut overrides: Vec<Override> = Vec::new();
    let mut trials: Vec<TrialRecord> = Vec::new();
    let knob_list: Vec<Knob> = match &config.knobs {
        Some(ks) => ks.clone(),
        None => tune_catalog::KNOBS.to_vec(),
    };
    let mut current_tok_s = baseline.median_tok_s;
    let mut exact_verified = true;
    let mut budget_exhausted = false;
    let mut invalidated = false;
    'outer: for knob in &knob_list {
        let knob = *knob;
        if !tune_catalog::matches_backend(knob, config.backend) {
            continue;
        }
        if knob.exactness == tune_catalog::ExactnessClass::OrderAffecting
            && !config.allow_order_affecting
        {
            trials.push(TrialRecord {
                knob_name: knob.name.to_owned(),
                candidate_value: knob.candidates.first().copied().unwrap_or("").to_owned(),
                accepted: false,
                reason: RejectionReason::OrderAffectingBlocked,
                gain_pct: 0.0,
                a1_tok_s: 0.0,
                b1_tok_s: 0.0,
                b2_tok_s: 0.0,
                a2_tok_s: 0.0,
            });
            continue;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_value = "";
        let mut best_gain = f64::NEG_INFINITY;
        let mut best_tok_s = current_tok_s;
        for cand in knob.candidates {
            if budget_exceeded(&mut config, start_ns) {
                budget_exhausted = true;
                break 'outer;
            }
            let mut trial_overrides = overrides.clone();
            trial_overrides.push(Override::new(knob.name, *cand));
            let eval = evaluate_abba(
                probe,
                baseline,
                &overrides,
                &trial_overrides,
                config.min_gain_pct,
            )
            .map_err(SweepError::Probe)?;
            let idx = trials.len();
            trials.push(TrialRecord {
                knob_name: knob.name.to_owned(),
                candidate_value: (*cand).to_owned(),
                accepted: false,
                reason: eval.reason,
                gain_pct: eval.mean_gain_pct,
                a1_tok_s: eval.a1_tok_s,
                b1_tok_s: eval.b1_tok_s,
                b2_tok_s: eval.b2_tok_s,
                a2_tok_s: eval.a2_tok_s,
            });
            if eval.current_mismatch {
                invalidated = true;
                break 'outer;
            }
            if eval.passed && eval.mean_gain_pct > best_gain {
                best_idx = Some(idx);
                best_value = cand;
                best_gain = eval.mean_gain_pct;
                best_tok_s = eval.mean_b_tok_s;
            }
        }
        if let Some(win) = best_idx {
            trials[win].accepted = true;
            overrides.push(Override::new(knob.name, best_value));
            current_tok_s = best_tok_s;
            if knob.exactness == tune_catalog::ExactnessClass::OrderAffecting {
                exact_verified = false;
            }
        }
    }
    if invalidated {
        // The kept settings stopped reproducing the baseline hashes: no
        // setting of this sweep is kept or verified.
        overrides.clear();
        for tr in &mut trials {
            tr.accepted = false;
        }
        current_tok_s = baseline.median_tok_s;
        exact_verified = false;
    }
    let overall_gain = if overrides.is_empty() {
        0.0
    } else {
        ((current_tok_s - baseline.median_tok_s) / baseline.median_tok_s) * 100.0
    };
    Ok(SweepResult {
        baseline,
        final_tok_s: current_tok_s,
        median_gain_pct: overall_gain,
        exact_verified,
        budget_exhausted,
        overrides,
        trials,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune_catalog::{ExactnessClass, Knob};
    use std::convert::Infallible;

    const BASE_TOKENS_HASH: [u8; 32] = [0x2a; 32];
    const BASE_LOGITS_HASH: [u8; 32] = [0x5c; 32];

    fn has_override(ovs: &[Override], name: &str, val: &str) -> bool {
        ovs.iter().any(|ov| ov.name == name && ov.value == val)
    }

    fn find_trial<'a>(
        trials: &'a [TrialRecord],
        name: &str,
        val: &str,
    ) -> Option<&'a TrialRecord> {
        trials
            .iter()
            .find(|tr| tr.knob_name == name && tr.candidate_value == val)
    }

    fn custom_knob(
        name: &'static str,
        exactness: ExactnessClass,
        backend: BackendScope,
        candidates: &'static [&'static str],
    ) -> Knob {
        Knob {
            name,
            exactness,
            backend,
            candidates,
            summary: "test",
        }
    }

    /// Upstream: `tune_test.zig:37  test "1-bit logit hash drift is strictly
    /// rejected even at +50% speedup"`.
    #[test]
    fn one_bit_logit_hash_drift_is_strictly_rejected_even_at_plus_fifty_percent_speedup() {
        let mut probe = |ovs: &[Override]| -> Result<ProbeResult, Infallible> {
            let mut logits = BASE_LOGITS_HASH;
            if has_override(ovs, "TF_QWEN_PDL", "1") {
                logits[31] ^= 0x01;
                return Ok(ProbeResult {
                    tokens_sha256: BASE_TOKENS_HASH,
                    logits_sha256: logits,
                    median_tok_s: 150.0,
                    p95_ms: 6.6,
                });
            }
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: 100.0,
                p95_ms: 10.0,
            })
        };
        let subset = vec![tune_catalog::find("TF_QWEN_PDL").expect("knob")];
        let res = run_sweep(
            &mut probe,
            Config {
                knobs: Some(subset),
                ..Config::default()
            },
        )
        .expect("sweep");
        assert_eq!(res.overrides.len(), 0);
        let tr = find_trial(&res.trials, "TF_QWEN_PDL", "1").expect("trial");
        assert!(!tr.accepted);
        assert_eq!(tr.reason, RejectionReason::LogitHashMismatch);
    }

    /// Upstream: `tune_test.zig:59  test "1-bit token hash mismatch is strictly
    /// rejected even when logits match and +50% faster"`.
    #[test]
    fn one_bit_token_hash_mismatch_is_strictly_rejected_even_when_logits_match() {
        let mut probe = |ovs: &[Override]| -> Result<ProbeResult, Infallible> {
            let mut toks = BASE_TOKENS_HASH;
            if has_override(ovs, "TF_GLM_GRAPHS", "1") {
                toks[0] ^= 0x80;
                return Ok(ProbeResult {
                    tokens_sha256: toks,
                    logits_sha256: BASE_LOGITS_HASH,
                    median_tok_s: 150.0,
                    p95_ms: 6.6,
                });
            }
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: 100.0,
                p95_ms: 10.0,
            })
        };
        let subset = vec![tune_catalog::find("TF_GLM_GRAPHS").expect("knob")];
        let res = run_sweep(
            &mut probe,
            Config {
                knobs: Some(subset),
                ..Config::default()
            },
        )
        .expect("sweep");
        assert_eq!(res.overrides.len(), 0);
        let tr = find_trial(&res.trials, "TF_GLM_GRAPHS", "1").expect("trial");
        assert!(!tr.accepted);
        assert_eq!(tr.reason, RejectionReason::TokenMismatch);
    }

    /// Upstream: `tune_test.zig:81  test "A-B-B-A filter rejects noisy B spikes
    /// and upward baseline drift"`.
    #[test]
    fn abba_filter_rejects_noisy_b_spikes_and_upward_baseline_drift() {
        let mut calls = 0usize;
        let mut noise_probe = |ovs: &[Override]| -> Result<ProbeResult, Infallible> {
            let speed = if has_override(ovs, "TF_QWEN_PDL", "1") {
                calls += 1;
                if calls == 1 { 118.0 } else { 101.0 }
            } else {
                100.0
            };
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: speed,
                p95_ms: 10.0,
            })
        };
        let subset = vec![custom_knob(
            "TF_QWEN_PDL",
            ExactnessClass::OrderPreserving,
            BackendScope::Cuda,
            &["1"],
        )];
        let res1 = run_sweep(
            &mut noise_probe,
            Config {
                knobs: Some(subset.clone()),
                min_gain_pct: 2.0,
                ..Config::default()
            },
        )
        .expect("sweep");
        assert_eq!(res1.overrides.len(), 0);
        assert_eq!(res1.trials[0].reason, RejectionReason::AbbaNoise);

        let seq = [100.0f64, 100.0, 106.0, 107.0, 105.0];
        let mut step = 0usize;
        let mut drift_probe = |_: &[Override]| -> Result<ProbeResult, Infallible> {
            let s = seq[step.min(seq.len() - 1)];
            step += 1;
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: s,
                p95_ms: 10.0,
            })
        };
        let res2 = run_sweep(
            &mut drift_probe,
            Config {
                knobs: Some(subset),
                min_gain_pct: 2.0,
                ..Config::default()
            },
        )
        .expect("sweep");
        assert_eq!(res2.overrides.len(), 0);
        assert_eq!(res2.trials[0].reason, RejectionReason::AbbaNoise);
    }

    /// Upstream: `tune_test.zig:123  test "coordinate descent accepts verified
    /// exact multi-knob winners and respects budget"`.
    #[test]
    fn coordinate_descent_accepts_verified_exact_multi_knob_winners_and_respects_budget() {
        let mut probe = |ovs: &[Override]| -> Result<ProbeResult, Infallible> {
            let mut tok_s = 100.0f64;
            if has_override(ovs, "TF_CUDA_SCHED", "spin") {
                tok_s *= 1.12;
            }
            if has_override(ovs, "TF_CUDA_SCHED", "yield") {
                tok_s *= 1.05;
            }
            if has_override(ovs, "TF_CUDA_SCHED", "blocking") {
                tok_s *= 0.97;
            }
            if has_override(ovs, "TF_QWEN_PDL", "1") {
                tok_s *= 1.10;
            }
            if has_override(ovs, "TF_GLM_PDL", "1") {
                tok_s *= 1.01;
            }
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: tok_s,
                p95_ms: 1000.0 / tok_s,
            })
        };
        let subset = vec![
            tune_catalog::find("TF_CUDA_SCHED").expect("knob"),
            tune_catalog::find("TF_QWEN_PDL").expect("knob"),
            tune_catalog::find("TF_GLM_PDL").expect("knob"),
            tune_catalog::find("TF_GLM_VISION_FUSED").expect("knob"),
        ];
        let res = run_sweep(
            &mut probe,
            Config {
                knobs: Some(subset.clone()),
                min_gain_pct: 2.0,
                ..Config::default()
            },
        )
        .expect("sweep");
        assert!(res.exact_verified);
        assert!(!res.budget_exhausted);
        assert_eq!(res.overrides.len(), 2);
        assert!(has_override(&res.overrides, "TF_CUDA_SCHED", "spin"));
        assert!(has_override(&res.overrides, "TF_QWEN_PDL", "1"));
        assert!((res.median_gain_pct - 23.2).abs() < 0.05);
        assert_eq!(
            find_trial(&res.trials, "TF_GLM_PDL", "1")
                .expect("trial")
                .reason,
            RejectionReason::InsufficientGain
        );
        assert_eq!(
            find_trial(&res.trials, "TF_GLM_VISION_FUSED", "0")
                .expect("trial")
                .reason,
            RejectionReason::OrderAffectingBlocked
        );

        let prof = res.to_profile("sm120-dev0", "qwen35-27b", "1.4.0");
        tune_profile::verify_profile(&prof, true).expect("profile verifies");

        // Deterministic budget exhaustion check.
        let clock = std::cell::Cell::new(0i128);
        let mut budget_config = Config {
            knobs: Some(subset),
            budget_seconds: 1.0,
            ..Config::default()
        };
        budget_config.clock = Some(Box::new(move || {
            let cur = clock.get();
            clock.set(cur + 2_000_000_000);
            cur
        }));
        let res_b = run_sweep(&mut probe, budget_config).expect("budget sweep");
        assert!(res_b.budget_exhausted);
    }

    /// Upstream: `tune_test.zig:176  test "order-affecting opt-in marks profile
    /// non-exact and fails exact verification"`.
    #[test]
    fn order_affecting_opt_in_marks_profile_non_exact_and_fails_exact_verification() {
        let mut probe = |ovs: &[Override]| -> Result<ProbeResult, Infallible> {
            let s = if has_override(ovs, "TF_GLM_VISION_FUSED", "1") {
                120.0
            } else {
                100.0
            };
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: s,
                p95_ms: 8.0,
            })
        };
        let subset = vec![tune_catalog::find("TF_GLM_VISION_FUSED").expect("knob")];
        let res = run_sweep(
            &mut probe,
            Config {
                knobs: Some(subset),
                allow_order_affecting: true,
                ..Config::default()
            },
        )
        .expect("sweep");
        assert_eq!(res.overrides.len(), 1);
        assert!(!res.exact_verified);
        let prof = res.to_profile("sm120-dev0", "glm-53", "1.4.0");
        assert_eq!(
            tune_profile::verify_profile(&prof, true),
            Err(tune_profile::VerifyError::NotExactVerified)
        );
    }

    struct LaterDrift {
        fail_on: usize,
        flip_tokens: bool,
        /// The drifting call also reports an unusable rate (0 tok/s).
        invalid_rate: bool,
        calls: usize,
    }

    impl LaterDrift {
        fn measure(&mut self, ovs: &[Override]) -> ProbeResult {
            let mut res = ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: 100.0,
                p95_ms: 10.0,
            };
            if !has_override(ovs, "TF_QWEN_PDL", "1") {
                return res;
            }
            res.median_tok_s = 110.0;
            if ovs.len() != 1 {
                return res;
            }
            self.calls += 1;
            if self.calls == self.fail_on {
                if self.flip_tokens {
                    res.tokens_sha256[3] ^= 0x10;
                } else {
                    res.logits_sha256[30] ^= 0x01;
                }
                if self.invalid_rate {
                    res.median_tok_s = 0.0;
                }
            }
            res
        }
    }

    fn later_knobs() -> Vec<Knob> {
        vec![
            custom_knob(
                "TF_QWEN_PDL",
                ExactnessClass::OrderPreserving,
                BackendScope::Cuda,
                &["1"],
            ),
            custom_knob(
                "TF_GLM_PDL",
                ExactnessClass::OrderPreserving,
                BackendScope::Cuda,
                &["1"],
            ),
        ]
    }

    fn expect_sweep_invalidated(
        fail_on: usize,
        flip_tokens: bool,
        invalid_rate: bool,
        reason: RejectionReason,
    ) {
        let mut ctx = LaterDrift {
            fail_on,
            flip_tokens,
            invalid_rate,
            calls: 0,
        };
        let res = {
            let mut probe = |ovs: &[Override]| -> Result<ProbeResult, Infallible> {
                Ok(ctx.measure(ovs))
            };
            run_sweep(
                &mut probe,
                Config {
                    knobs: Some(later_knobs()),
                    ..Config::default()
                },
            )
            .expect("sweep")
        };
        assert_eq!(ctx.fail_on, ctx.calls);
        assert_eq!(res.overrides.len(), 0);
        assert!(!res.exact_verified);
        assert_eq!(res.final_tok_s, 100.0);
        assert_eq!(res.median_gain_pct, 0.0);
        for tr in &res.trials {
            assert!(!tr.accepted);
        }
        assert_eq!(
            find_trial(&res.trials, "TF_QWEN_PDL", "1")
                .expect("trial")
                .reason,
            RejectionReason::None
        );
        assert_eq!(
            find_trial(&res.trials, "TF_GLM_PDL", "1")
                .expect("trial")
                .reason,
            reason
        );
        let prof = res.to_profile("sm120-dev0", "qwen35-27b", "1.4.0");
        assert_eq!(
            tune_profile::verify_profile(&prof, true),
            Err(tune_profile::VerifyError::NotExactVerified)
        );
    }

    /// Upstream: `tune_test.zig:344  test "a kept setting whose next A1 fails
    /// the token hash invalidates the sweep"`.
    #[test]
    fn a_kept_setting_whose_next_a1_fails_the_token_hash_invalidates_the_sweep() {
        expect_sweep_invalidated(3, true, false, RejectionReason::TokenMismatch);
    }

    /// Upstream: `tune_test.zig:351  test "a kept setting whose later A2 fails
    /// the logit hash invalidates the sweep"`.
    #[test]
    fn a_kept_setting_whose_later_a2_fails_the_logit_hash_invalidates_the_sweep() {
        expect_sweep_invalidated(4, false, false, RejectionReason::LogitHashMismatch);
    }

    /// Upstream: `tune_test.zig:359  test "a kept setting whose next A1 fails
    /// the hash with an unusable rate still invalidates the sweep"`.
    #[test]
    fn a_kept_setting_whose_next_a1_fails_the_hash_with_an_unusable_rate_still_invalidates() {
        expect_sweep_invalidated(3, true, true, RejectionReason::TokenMismatch);
    }

    /// Upstream: `tune_test.zig:366  test "a kept setting whose later A2 fails
    /// the hash with an unusable rate still invalidates the sweep"`.
    #[test]
    fn a_kept_setting_whose_later_a2_fails_the_hash_with_an_unusable_rate_still_invalidates() {
        expect_sweep_invalidated(4, false, true, RejectionReason::LogitHashMismatch);
    }

    /// Port-added: config/result validation and error names pin the edges the
    /// upstream tests leave to callers (non-finite thresholds, non-positive
    /// baseline, probe error propagation, rejection labels).
    #[test]
    fn config_and_baseline_refusals_and_labels() {
        let mut probe = |_: &[Override]| -> Result<ProbeResult, Infallible> {
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: 100.0,
                p95_ms: 1.0,
            })
        };
        let err = run_sweep(
            &mut probe,
            Config {
                min_gain_pct: -1.0,
                ..Config::default()
            },
        )
        .expect_err("negative gain");
        assert!(matches!(err, SweepError::InvalidConfig));
        assert_eq!(err.to_string(), "InvalidConfig");
        let err = run_sweep(
            &mut probe,
            Config {
                budget_seconds: f64::NAN,
                ..Config::default()
            },
        )
        .expect_err("nan budget");
        assert!(matches!(err, SweepError::InvalidConfig));

        let mut bad = |_: &[Override]| -> Result<ProbeResult, Infallible> {
            Ok(ProbeResult {
                tokens_sha256: BASE_TOKENS_HASH,
                logits_sha256: BASE_LOGITS_HASH,
                median_tok_s: 0.0,
                p95_ms: 1.0,
            })
        };
        let err = run_sweep(
            &mut bad,
            Config {
                knobs: Some(Vec::new()),
                ..Config::default()
            },
        )
        .expect_err("invalid baseline");
        assert!(matches!(err, SweepError::InvalidBaseline));
        assert_eq!(err.to_string(), "InvalidBaseline");

        assert_eq!(RejectionReason::None.label(), "none");
        assert_eq!(RejectionReason::TokenMismatch.label(), "token_mismatch");
        assert_eq!(
            RejectionReason::LogitHashMismatch.label(),
            "logit_hash_mismatch"
        );
        assert_eq!(
            RejectionReason::InsufficientGain.label(),
            "insufficient_gain"
        );
        assert_eq!(RejectionReason::AbbaNoise.label(), "abba_noise");
        assert_eq!(
            RejectionReason::OrderAffectingBlocked.label(),
            "order_affecting_blocked"
        );
        assert_eq!(RejectionReason::InvalidMetric.label(), "invalid_metric");
        assert_eq!(
            RejectionReason::BudgetExhausted.label(),
            "budget_exhausted"
        );
    }
}
