//! Host-testable slice of `zig/src/cli/cuda_train_check.zig` (78 lines):
//! the fixed layer/target tables, sample ids, candidate layout, gradient-norm
//! finite-difference reading, acceptance rule and the report lines. The live
//! `check` entry drives `nemotron.train.Trainer` on a CUDA engine, which stays
//! with the CUDA host.

/// Layers whose change is checked, down from the top, so the first wrong
/// backward shows where agreement ends.
///
/// Upstream: `cuda_train_check.zig:8 checked`.
pub const CHECKED_LAYERS: [usize; 11] = [51, 50, 49, 48, 47, 46, 43, 42, 31, 12, 0];

/// Loss changes each change is moved to make along its own gradient; the
/// first, 10x the forward's jitter, decides.
///
/// Upstream: `cuda_train_check.zig:11 targets`.
pub const TARGETS: [f64; 2] = [0.1, 0.05];

/// The worst `|ratio - 1|` still accepted as `ok`.
///
/// Upstream: `cuda_train_check.zig:76 check`.
pub const MAX_RATIO_ERROR: f64 = 0.25;

/// Rows in the checked sample sequence.
///
/// Upstream: `cuda_train_check.zig:21 check` (`ids: [48]u32`).
pub const SAMPLE_ROWS: usize = 48;

/// The answer start row of the checked sequence.
///
/// Upstream: `cuda_train_check.zig:23 check` (`const start = 30`).
pub const START: usize = 30;

/// The deterministic token ids: `1000 + (i * 7919) % 30000`.
///
/// Upstream: `cuda_train_check.zig:21-22 check`.
#[must_use]
pub fn sample_ids() -> [u32; SAMPLE_ROWS] {
    let mut ids = [0u32; SAMPLE_ROWS];
    for (i, v) in ids.iter_mut().enumerate() {
        *v = (1000 + (i * 7919) % 30000) as u32;
    }
    ids
}

/// Nanoseconds to milliseconds, as upstream's `ms`.
///
/// Upstream: `cuda_train_check.zig:13 ms`.
#[must_use]
pub fn millis(nanos: u64) -> f64 {
    nanos as f64 / 1e6
}

/// `layers * block * candidates` floats, zero except `[q * candidates + q %
/// block] = 1` for every `q < layers * block`.
///
/// Upstream: `cuda_train_check.zig:31-34 check`.
#[must_use]
pub fn first_candidates(layers: usize, block: usize, candidates: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; layers * block * candidates];
    if block == 0 || candidates == 0 {
        return out;
    }
    for q in 0..layers * block {
        out[q * candidates + q % block] = 1.0;
    }
    out
}

/// Why a training-check reading refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainCheckError {
    BadGradient,
}

impl std::fmt::Display for TrainCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadGradient")
    }
}

impl std::error::Error for TrainCheckError {}

/// One layer's finite-difference response along its gradient.
///
/// Upstream: `cuda_train_check.zig:59-72 check` (norm2, eta, measured, ratio).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlopeReading {
    pub norm2: f64,
    pub grad_norm: f64,
    pub eta: f64,
    pub measured: f64,
    pub ratio: f64,
}

/// Reads `norm2` from `gb`, computes upstream's `eta = target / norm2` (an
/// f32 there), then the centered response `(up - down) / 2` and its ratio to
/// `target`.
///
/// Upstream: `cuda_train_check.zig:59-72 check`.
///
/// # Errors
/// [`TrainCheckError::BadGradient`] for an empty or non-positive `gb` norm or
/// a non-positive/non-finite `target`.
pub fn measure_slope(
    gb: &[f32],
    down_loss: f64,
    up_loss: f64,
    target: f64,
) -> Result<SlopeReading, TrainCheckError> {
    let mut norm2 = 0.0f64;
    for g in gb {
        norm2 += f64::from(*g) * f64::from(*g);
    }
    if !norm2.is_finite() || norm2 <= 0.0 || !target.is_finite() || target <= 0.0 {
        return Err(TrainCheckError::BadGradient);
    }
    let eta = f64::from((target / norm2) as f32);
    let measured = (up_loss - down_loss) / 2.0;
    let ratio = measured / target;
    Ok(SlopeReading {
        norm2,
        grad_norm: norm2.sqrt(),
        eta,
        measured,
        ratio,
    })
}

/// Whether a target is the deciding first one.
///
/// Upstream: `cuda_train_check.zig:71 check` (`target == targets[0]`).
#[must_use]
pub fn updates_worst(target: f64, index: usize) -> bool {
    index == 0 || target == TARGETS[0]
}

/// The `ok` / `MISMATCH` word for the worst ratio error.
///
/// Upstream: `cuda_train_check.zig:76 check`.
#[must_use]
pub fn status(worst: f64) -> &'static str {
    if worst < MAX_RATIO_ERROR {
        "ok"
    } else {
        "MISMATCH"
    }
}

/// The check's exit code: 0 when the worst ratio error is under the bound.
///
/// Upstream: `cuda_train_check.zig:77 check`.
#[must_use]
pub fn exit_code(worst: f64) -> u8 {
    if worst < MAX_RATIO_ERROR { 0 } else { 1 }
}

/// The forward/gradient timing line.
///
/// Upstream: `cuda_train_check.zig:50 check`.
#[must_use]
pub fn timing_line(
    forward_ms: f64,
    plain_loss: f64,
    with_grad_loss: f64,
    grad_ms: f64,
) -> String {
    format!(
        "forward and loss alone {forward_ms:.1} ms; loss {plain_loss:.5} (with gradients {with_grad_loss:.5}), a step with gradients {grad_ms:.1} ms\n"
    )
}

/// The layer header before its target readings.
///
/// Upstream: `cuda_train_check.zig:61 check`.
#[must_use]
pub fn layer_line(layer: usize, kind: &str, grad_norm: f64) -> String {
    format!("layer {layer:>2} {kind:<9} |g| {grad_norm:.2e}")
}

/// One target's measured/predicted/ratio reading.
///
/// Upstream: `cuda_train_check.zig:72 check`.
#[must_use]
pub fn target_line(target: f64, measured: f64, ratio: f64) -> String {
    format!("  predicted {target:.3} measured {measured:.4} ratio {ratio:.2}")
}

/// The final ok/MISMATCH line.
///
/// Upstream: `cuda_train_check.zig:76 check`.
#[must_use]
pub fn summary_line(worst: f64) -> String {
    format!("{}: worst ratio off 1 by {worst:.3}\n", status(worst))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the fixed tables, sample ids and start row match upstream
    /// (upstream `cuda_train_check.zig:8`, `:11`, `:21-23`).
    #[test]
    fn checked_layers_targets_and_sample_ids_are_fixed() {
        assert_eq!(
            CHECKED_LAYERS,
            [51, 50, 49, 48, 47, 46, 43, 42, 31, 12, 0]
        );
        assert_eq!(TARGETS, [0.1, 0.05]);
        assert_eq!(START, 30);
        let ids = sample_ids();
        assert_eq!(ids.len(), 48);
        assert_eq!(ids[0], 1000);
        assert_eq!(ids[1], 1000 + 7919);
        assert_eq!(ids[2], 16838);
        assert_eq!(ids[47], (1000 + (47 * 7919) % 30000) as u32);
        assert_eq!(millis(1_500_000), 1.5);
        assert_eq!(millis(0), 0.0);
    }

    /// Port-added: `first_candidates` writes one 1 per candidate row and
    /// leaves every other slot zero (upstream `cuda_train_check.zig:31-34`).
    #[test]
    fn first_candidates_sets_one_per_row_in_its_candidate_column() {
        let out = first_candidates(2, 3, 4);
        assert_eq!(out.len(), 24);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[4 + 1], 1.0);
        assert_eq!(out[2 * 4 + 2], 1.0);
        assert_eq!(out[12], 1.0);
        assert_eq!(out[4 * 4 + 1], 1.0);
        assert_eq!(out[5 * 4 + 2], 1.0);
        assert_eq!(out.iter().filter(|v| **v == 1.0).count(), 6);
        assert_eq!(out.iter().filter(|v| **v == 0.0).count(), 18);
        assert!(first_candidates(2, 0, 4).is_empty() || first_candidates(2, 0, 4).iter().all(|v| *v == 0.0));
        assert!(first_candidates(0, 3, 4).is_empty());
    }

    /// Port-added: a linear response reproduces the target, eta rounds
    /// through f32, and degenerate gradients refuse (upstream
    /// `cuda_train_check.zig:59-72`).
    #[test]
    fn slope_measurement_reads_norm_eta_and_ratio() {
        let reading = measure_slope(&[3.0, 4.0], 1.0, 1.2, 0.1).unwrap();
        assert_eq!(reading.norm2, 25.0);
        assert_eq!(reading.grad_norm, 5.0);
        assert_eq!(reading.eta, f64::from(0.004f32));
        assert!((reading.measured - 0.1).abs() < 1e-12);
        assert!((reading.ratio - 1.0).abs() < 1e-12);
        // The first target (0.1) sets worst = |ratio - 1|; both targets run.
        let second = measure_slope(&[3.0, 4.0], 0.5, 0.6, 0.05).unwrap();
        assert_eq!(second.eta, f64::from((0.05f64 / 25.0) as f32));
        assert!(updates_worst(TARGETS[0], 0));
        assert!(updates_worst(TARGETS[0], 1));
        assert!(!updates_worst(TARGETS[1], 1));
        assert_eq!(measure_slope(&[], 0.0, 1.0, 0.1), Err(TrainCheckError::BadGradient));
        assert_eq!(measure_slope(&[0.0, 0.0], 0.0, 1.0, 0.1), Err(TrainCheckError::BadGradient));
        assert_eq!(measure_slope(&[1.0], 0.0, 1.0, 0.0), Err(TrainCheckError::BadGradient));
        assert_eq!(measure_slope(&[f32::NAN], 0.0, 1.0, 0.1), Err(TrainCheckError::BadGradient));
    }

    /// Port-added: the acceptance threshold and report lines match upstream
    /// (upstream `cuda_train_check.zig:50`, `:61`, `:72`, `:76-77`).
    #[test]
    fn acceptance_and_report_lines_match_upstream() {
        assert_eq!(status(0.0), "ok");
        assert_eq!(status(0.249), "ok");
        assert_eq!(status(0.25), "MISMATCH");
        assert_eq!(exit_code(0.1), 0);
        assert_eq!(exit_code(0.3), 1);
        assert_eq!(
            timing_line(12.3, 1.23456, 2.34567, 45.6),
            "forward and loss alone 12.3 ms; loss 1.23456 (with gradients 2.34567), a step with gradients 45.6 ms\n"
        );
        assert!(layer_line(7, "attention", 2.5).starts_with("layer  7 attention |g| "));
        assert_eq!(
            target_line(0.1, 0.0999, 0.999),
            "  predicted 0.100 measured 0.0999 ratio 1.00"
        );
        assert_eq!(summary_line(0.1234), "ok: worst ratio off 1 by 0.123\n");
        assert_eq!(summary_line(0.5), "MISMATCH: worst ratio off 1 by 0.500\n");
    }
}
