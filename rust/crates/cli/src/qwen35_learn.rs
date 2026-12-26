//! Owned 27B trainer qualification host slice. Credit @ZackSample #911 for the
//! directional finite-difference method.
//!
//! Port of `zig/src/cli/qwen35_learn.zig` (137 lines). The live CUDA 27B
//! trainer (`qwen.train.Trainer`), serving passes and gradient steps stay with
//! the CUDA host; the host-testable pieces ported here are argument/example
//! validation, the sequence/schedule plan, the fp64 log-sum-exp serving loss
//! over bf16 logits, the directional finite-difference math, the acceptance
//! thresholds and every report line.

use crate::qwen35_slope::{Fit, Residual};
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;
use tensorfold_core::train_mode::{Nudge, Seq};

/// Hidden size of the owned 27B checkpoint.
///
/// Upstream: `qwen35_learn.zig:7  const D`.
pub const D: usize = 5120;

/// Rows a sequence learns from at most (`train.max_rows`).
///
/// Upstream: `qwen35_learn.zig:101` (`train.max_rows`, `cuda_train.zig:32`).
pub const MAX_ROWS: usize = 512;

/// Shortest accepted example.
///
/// Upstream: `qwen35_learn.zig:101` (`ids.len < 24`).
pub const MIN_IDS: usize = 24;

/// The allowed example length: 24 through `MAX_ROWS + 1`.
///
/// Upstream: `qwen35_learn.zig:101`.
pub const MAX_IDS: usize = MAX_ROWS + 1;

/// The standalone binary's usage line.
///
/// Upstream: `qwen35_learn.zig:96`.
pub const USAGE: &str = "usage: tf-qwen35-learn MODEL IDS_JSON_ARRAY\n";

/// The perturbation fractions whose slopes are read.
///
/// Upstream: `qwen35_learn.zig:68` and `:72`.
pub const FRACTIONS: [f64; 4] = [0.001, 0.002, 0.004, 0.008];

/// Serving/trainer loss tolerance.
///
/// Upstream: `qwen35_learn.zig:115` and `:119` (`1e-3`).
pub const LOSS_TOLERANCE: f64 = 1e-3;

/// Directional-check relative-error threshold.
///
/// Upstream: `qwen35_learn.zig:89` and `:135` (`0.15`).
pub const RELATIVE_ERROR_THRESHOLD: f64 = 0.15;

/// The maximum bytes read from the ids JSON file (`1 << 24`).
///
/// Upstream: `qwen35_learn.zig:32 readIds`.
pub const IDS_FILE_LIMIT: u64 = 1 << 24;

/// A training example's decision row and lessons acting after it.
///
/// Upstream: `qwen35_learn.zig:9  const turn` (`train.Turn` with decide 0,
/// empty bits and whole true).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LearnTurn {
    pub decide: u32,
    pub whole: bool,
}

/// The qualification pass's turn.
///
/// Upstream: `qwen35_learn.zig:9  const turn`.
pub const TURN: LearnTurn = LearnTurn {
    decide: 0,
    whole: true,
};

/// Why a host learn check or plan refused, named as upstream's errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnError {
    BadExample,
    BadGradient,
    NonfiniteLoss,
    NonfiniteGradient,
    GradientMismatch,
    TrainerServingMismatch,
    PackedLossMismatch,
    InvalidIdsJson,
    StreamTooLong,
    Io,
}

impl std::fmt::Display for LearnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LearnError::BadExample => f.write_str("BadExample"),
            LearnError::BadGradient => f.write_str("BadGradient"),
            LearnError::NonfiniteLoss => f.write_str("NonfiniteLoss"),
            LearnError::NonfiniteGradient => f.write_str("NonfiniteGradient"),
            LearnError::GradientMismatch => f.write_str("GradientMismatch"),
            LearnError::TrainerServingMismatch => f.write_str("TrainerServingMismatch"),
            LearnError::PackedLossMismatch => f.write_str("PackedLossMismatch"),
            LearnError::InvalidIdsJson => f.write_str("InvalidIdsJson"),
            LearnError::StreamTooLong => f.write_str("StreamTooLong"),
            LearnError::Io => f.write_str("Io"),
        }
    }
}

impl std::error::Error for LearnError {}

impl From<std::io::Error> for LearnError {
    fn from(_: std::io::Error) -> LearnError {
        LearnError::Io
    }
}

/// One bf16 bit pattern widened to f64.
///
/// Upstream: `qwen35_learn.zig:10  fn bf`.
#[must_use]
pub fn bf(v: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(v) << 16))
}

/// fp64 dot product of two f32 vectors.
///
/// Upstream: `qwen35_learn.zig:13  fn dot`.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        sum += f64::from(*x) * f64::from(*y);
    }
    sum
}

/// The centered finite-difference step abscissae in upstream's order:
/// `m = 1..6`, each with sign `-1` then `+1`.
///
/// Upstream: `qwen35_learn.zig:21-22 slope`.
#[must_use]
pub fn slope_steps(step: f64) -> Vec<f64> {
    let mut xs = Vec::with_capacity(12);
    for m in 1..7 {
        for sign in [-1.0f64, 1.0] {
            xs.push(sign * m as f64 * step);
        }
    }
    xs
}

/// Least-squares slope from the 12 loss samples at those abscissae; a
/// non-finite loss refuses as upstream's `NonfiniteLoss`.
///
/// Upstream: `qwen35_learn.zig:18  fn slope`.
///
/// # Errors
/// [`LearnError::BadExample`] for the wrong sample count, or
/// [`LearnError::NonfiniteLoss`] for a non-finite loss.
pub fn fit_slope(step: f64, losses: &[f64]) -> Result<f64, LearnError> {
    let xs = slope_steps(step);
    if losses.len() != xs.len() {
        return Err(LearnError::BadExample);
    }
    let mut fit = Fit::default();
    for (x, loss) in xs.iter().zip(losses) {
        if !loss.is_finite() {
            return Err(LearnError::NonfiniteLoss);
        }
        fit.add(*x, *loss);
    }
    Ok(fit.slope())
}

/// Reads an ids JSON array from a file, capped at `IDS_FILE_LIMIT` bytes.
///
/// Upstream: `qwen35_learn.zig:31  fn readIds`.
///
/// # Errors
/// [`LearnError::StreamTooLong`] past the cap, [`LearnError::Io`] for a read
/// failure, or [`LearnError::InvalidIdsJson`] for a non-u32-array document.
pub fn read_ids_file(path: &Path) -> Result<Vec<u32>, LearnError> {
    use std::io::Read as _;
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(IDS_FILE_LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > IDS_FILE_LIMIT {
        return Err(LearnError::StreamTooLong);
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| LearnError::InvalidIdsJson)?;
    read_ids(text)
}

/// Parses a JSON array of u32 token ids.
///
/// Upstream: `qwen35_learn.zig:34 readIds`.
///
/// # Errors
/// [`LearnError::InvalidIdsJson`] for invalid JSON, a non-array root, or an
/// element outside u32.
pub fn read_ids(text: &str) -> Result<Vec<u32>, LearnError> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|_| LearnError::InvalidIdsJson)?;
    let array = value.as_array().ok_or(LearnError::InvalidIdsJson)?;
    let mut ids = Vec::with_capacity(array.len());
    for item in array {
        let n = item.as_u64().ok_or(LearnError::InvalidIdsJson)?;
        ids.push(u32::try_from(n).map_err(|_| LearnError::InvalidIdsJson)?);
    }
    Ok(ids)
}

/// Validates the example length bounds (`24 <= len <= max_rows + 1`).
///
/// Upstream: `qwen35_learn.zig:101 main`.
///
/// # Errors
/// [`LearnError::BadExample`] outside the bounds.
pub fn validate_example_len(len: usize) -> Result<(), LearnError> {
    if (MIN_IDS..=MAX_IDS).contains(&len) {
        Ok(())
    } else {
        Err(LearnError::BadExample)
    }
}

/// The qualification pass's sequence: answer starts six tokens before the end,
/// decision row seven before.
///
/// Upstream: `qwen35_learn.zig:111 main`.
///
/// # Errors
/// [`LearnError::BadExample`] when the length is outside the accepted bounds.
pub fn plan_seq(ids: &[u32]) -> Result<Seq<'_>, LearnError> {
    validate_example_len(ids.len())?;
    Ok(Seq {
        ids,
        start: ids.len() - 6,
        decide: ids.len() - 7,
        scale: 1.0,
        nudge: Nudge::default(),
        skip: 0,
        slot: 0,
    })
}

/// `layers / 5`: the lowest layer a pass keeps.
///
/// Upstream: `qwen35_learn.zig:122 main` (`train.keepLow`, `cuda_train.zig:38`).
#[must_use]
pub fn keep_low(layers: usize) -> usize {
    layers / 5
}

/// The four checked rows (`0`, `start-5`, `start-3`, `start-1`).
///
/// Upstream: `qwen35_learn.zig:121 main`.
#[must_use]
pub fn check_rows(start: usize) -> [usize; 4] {
    [
        0,
        start.saturating_sub(5),
        start.saturating_sub(3),
        start.saturating_sub(1),
    ]
}

/// The four checked layers (`keepLow(layers)`, `23`, `31`, `layers - 2`).
///
/// Upstream: `qwen35_learn.zig:122 main`.
#[must_use]
pub fn check_layers(layers: usize) -> [usize; 4] {
    [keep_low(layers), 23, 31, layers.saturating_sub(2)]
}

/// The target-pass nudge for one `(layer, row)` cell.
///
/// Upstream: `qwen35_learn.zig:126 main`.
#[must_use]
pub fn nudge_for(layer: usize, row: usize) -> Nudge {
    let bit = if layer < 64 { 1u64 << layer } else { 0 };
    Nudge {
        layers: [bit, 0, 0],
        rows: [row, 0, 0],
    }
}

/// A separate serving pass computes the loss with an FP64 host log-sum-exp
/// over bf16 logits and no trainer hooks. `logit_rows[row]` is the row produced
/// after feeding `ids[row]`; only rows predicting `ids[row + 1]` at or after
/// `start` count.
///
/// Upstream: `qwen35_learn.zig:39  fn servingLoss`.
///
/// # Errors
/// [`LearnError::BadExample`] for a short id/logit row or `start` past the
/// answer, or [`LearnError::InvalidIdsJson`] for a next token past the vocab.
pub fn serving_loss_from_rows(
    ids: &[u32],
    start: usize,
    logit_rows: &[&[u16]],
) -> Result<f64, LearnError> {
    if ids.len() < 2 || start == 0 || start >= ids.len() || logit_rows.len() < ids.len() - 1 {
        return Err(LearnError::BadExample);
    }
    let mut total = 0.0f64;
    for row in 0..ids.len() - 1 {
        if row + 1 < start {
            continue;
        }
        let logits = logit_rows[row];
        let mut top = f64::NEG_INFINITY;
        for v in logits {
            top = top.max(bf(*v));
        }
        let mut sum = 0.0f64;
        for v in logits {
            sum += (bf(*v) - top).exp();
        }
        let next = ids[row + 1] as usize;
        let target = *logits.get(next).ok_or(LearnError::InvalidIdsJson)?;
        total += top + sum.ln() - bf(target);
    }
    Ok(total / (ids.len() - start) as f64)
}

/// Normalizes the target-pass push gradient into a unit direction and returns
/// `(direction, length)`.
///
/// Upstream: `qwen35_learn.zig:58-63 cell`.
///
/// # Errors
/// [`LearnError::BadGradient`] when the norm is non-finite or not positive.
pub fn normalize_gradient(push: &[f32]) -> Result<(Vec<f32>, f64), LearnError> {
    let length = dot(push, push).sqrt();
    if !length.is_finite() || length <= 0.0 {
        return Err(LearnError::BadGradient);
    }
    let dir = push
        .iter()
        .map(|v| (f64::from(*v) / length) as f32)
        .collect();
    Ok((dir, length))
}

/// The relative slope errors sorted ascending: `slopes[1..4]` against
/// `length`.
///
/// Upstream: `qwen35_learn.zig:81-87 cell`.
///
/// # Errors
/// [`LearnError::BadGradient`] for a non-positive/non-finite length, or
/// [`LearnError::NonfiniteGradient`] for a non-finite relative error.
pub fn relative_errors(slopes: [f64; 4], length: f64) -> Result<[f64; 3], LearnError> {
    if !length.is_finite() || length <= 0.0 {
        return Err(LearnError::BadGradient);
    }
    let mut errors = [0.0f64; 3];
    for (i, slot) in errors.iter_mut().enumerate() {
        let relative = (slopes[i + 1] - length).abs() / length;
        if !relative.is_finite() {
            return Err(LearnError::NonfiniteGradient);
        }
        *slot = relative;
    }
    errors.sort_by(|a, b| a.partial_cmp(b).expect("relative errors are finite"));
    Ok(errors)
}

/// Classifies the median/worst relative error against the 0.15 threshold.
///
/// Upstream: `qwen35_learn.zig:88-89 cell`.
///
/// # Errors
/// The relative-error refusals, or [`LearnError::GradientMismatch`] when the
/// median or worst reaches 0.15.
pub fn directional_verdict(slopes: [f64; 4], length: f64) -> Result<[f64; 3], LearnError> {
    let errors = relative_errors(slopes, length)?;
    if errors[1] >= RELATIVE_ERROR_THRESHOLD || errors[2] >= RELATIVE_ERROR_THRESHOLD {
        return Err(LearnError::GradientMismatch);
    }
    Ok(errors)
}

/// Checks the trainer's packed and two-sequence losses against the independent
/// serving loss.
///
/// Upstream: `qwen35_learn.zig:115-119 main`.
///
/// # Errors
/// [`LearnError::TrainerServingMismatch`] for a non-finite or far trainer
/// loss; [`LearnError::PackedLossMismatch`] for a far packed loss.
pub fn check_losses(serving: f64, trainer: f64, packed: &[f64]) -> Result<(), LearnError> {
    if !trainer.is_finite() || (serving - trainer).abs() > LOSS_TOLERANCE {
        return Err(LearnError::TrainerServingMismatch);
    }
    for p in packed {
        if (p - serving).abs() > LOSS_TOLERANCE {
            return Err(LearnError::PackedLossMismatch);
        }
    }
    Ok(())
}

/// `RESULT residual` line.
///
/// Upstream: `qwen35_learn.zig:66 cell`.
#[must_use]
pub fn residual_line(layer: usize, row: usize, residual: &Residual, gradient: f64) -> String {
    format!(
        "RESULT residual layer {layer} row {row}: norm {:.8e}, largest {:.8e}, trimmed_rms {:.8e}, gradient {gradient:.8e}\n",
        residual.norm, residual.largest, residual.trimmed_rms
    )
}

/// `RESULT step` line.
///
/// Upstream: `qwen35_learn.zig:69 cell`.
#[must_use]
pub fn step_line(
    layer: usize,
    row: usize,
    fraction: f64,
    norm_h: f64,
    trimmed_h: f64,
) -> String {
    format!(
        "RESULT step layer {layer} row {row}: fraction {fraction:.8e}, norm_h {norm_h:.8e}, trimmed_h {trimmed_h:.8e}\n"
    )
}

/// `RESULT norm-slope` line.
///
/// Upstream: `qwen35_learn.zig:79 cell`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn norm_slope_line(
    layer: usize,
    row: usize,
    h: f64,
    slope: f64,
    extrapolated: f64,
    richardson_fine_h: f64,
    relative: f64,
) -> String {
    format!(
        "RESULT norm-slope layer {layer} row {row}: h {h:.8e}, slope {slope:.8e}, Richardson {extrapolated:.8e}, Richardson_fine_h {richardson_fine_h:.8e}, relative {relative:.6}\n"
    )
}

/// `RESULT slope` line.
///
/// Upstream: `qwen35_learn.zig:84 cell`.
#[must_use]
pub fn slope_line(
    layer: usize,
    row: usize,
    h: f64,
    slope: f64,
    extrapolated: f64,
    relative: f64,
) -> String {
    format!(
        "RESULT slope layer {layer} row {row}: h {h:.8e}, slope {slope:.8e}, Richardson {extrapolated:.8e}, relative {relative:.6}\n"
    )
}

/// `RESULT owned 27B` line.
///
/// Upstream: `qwen35_learn.zig:88 cell`.
#[must_use]
pub fn owned_line(layer: usize, row: usize, median: f64, worst: f64) -> String {
    format!("RESULT owned 27B layer {layer} row {row}: median {median:.5}, worst {worst:.5}\n")
}

/// `FAIL owned 27B` line.
///
/// Upstream: `qwen35_learn.zig:129 main`.
#[must_use]
pub fn fail_line(layer: usize, row: usize, error: &str) -> String {
    format!("FAIL owned 27B layer {layer} row {row}: {error}\n")
}

/// The serving/trainer/packed loss PASS line.
///
/// Upstream: `qwen35_learn.zig:120 main`.
#[must_use]
pub fn loss_pass_line(serving: f64) -> String {
    format!("PASS owned serving/trainer/packed loss {serving:.8}\n")
}

/// `RESULT N owned directional checks, F failures` line.
///
/// Upstream: `qwen35_learn.zig:133 main`.
#[must_use]
pub fn totals_line(checks: usize, failures: usize) -> String {
    format!("RESULT {checks} owned directional checks, {failures} failures\n")
}

/// The configured-threshold PASS line.
///
/// Upstream: `qwen35_learn.zig:135 main`.
pub const THRESHOLD_PASS_LINE: &str =
    "PASS configured trimmed-scale directional checks at relative-error threshold 0.15\n";

/// Host-side command preflight for `qwen35-learn MODEL IDS_JSON_ARRAY`: checks
/// arguments, reads/validates the example and the generated sequence, then
/// names the live CUDA trainer gap.
///
/// Upstream: `qwen35_learn.zig:91 main` (up to the CUDA driver open at `:102`).
///
/// # Errors
/// The writers' I/O error.
pub fn host_command(
    args: &[&str],
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> std::io::Result<u8> {
    let _ = out;
    if args.len() != 2 {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    }
    let ids = match read_ids_file(Path::new(args[1])) {
        Ok(ids) => ids,
        Err(e) => {
            writeln!(err, "{e}")?;
            return Ok(1);
        }
    };
    if let Err(e) = validate_example_len(ids.len()) {
        writeln!(err, "{e}")?;
        return Ok(1);
    }
    if let Err(e) = plan_seq(&ids) {
        writeln!(err, "{e}")?;
        return Ok(1);
    }
    writeln!(
        err,
        "tensorfold qwen35-learn: the live CUDA 27B trainer is not available in this build"
    )?;
    Ok(1)
}

/// Renders a sequence of preformatted report lines for tests/callers.
#[must_use]
pub fn join_report(lines: &[String]) -> String {
    let mut out = String::new();
    for line in lines {
        let _ = out.write_str(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35_slope;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen35-learn-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added: bf16 widening and the fp64 dot product match upstream's
    /// helpers (upstream `qwen35_learn.zig:10 bf`, `:13 dot`).
    #[test]
    fn bf_and_dot_widen_and_sum_in_fp64() {
        assert_eq!(bf(0x3f80), 1.0);
        assert_eq!(bf(0x4000), 2.0);
        assert_eq!(bf(0xc000), -2.0);
        assert_eq!(bf(0), 0.0);
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]), 0.5 - 2.0 + 6.0);
        assert_eq!(dot(&[], &[]), 0.0);
        assert_eq!(dot(&[1.0], &[1.0, 2.0]), 1.0);
    }

    /// Port-added: readIds parses only a JSON array of u32s and caps file size
    /// (upstream `qwen35_learn.zig:31-37`).
    #[test]
    fn read_ids_parses_u32_arrays_and_refuses_bad_shapes() {
        assert_eq!(read_ids("[1, 2, 4294967295]").unwrap(), vec![1, 2, u32::MAX]);
        assert_eq!(read_ids("[]").unwrap(), Vec::<u32>::new());
        for bad in ["{}", "[1, \"2\"]", "[1.0]", "[-1]", "[4294967296]", "not json", "null"] {
            assert!(matches!(read_ids(bad), Err(LearnError::InvalidIdsJson)), "{bad}");
        }
        let dir = scratch("ids");
        let path = dir.join("ids.json");
        std::fs::write(&path, "[10, 20, 30]").unwrap();
        assert_eq!(read_ids_file(&path).unwrap(), vec![10, 20, 30]);
        assert!(matches!(
            read_ids_file(&dir.join("missing.json")),
            Err(LearnError::Io)
        ));
        std::fs::write(&path, vec![b'0'; (IDS_FILE_LIMIT + 1) as usize]).unwrap();
        assert!(matches!(read_ids_file(&path), Err(LearnError::StreamTooLong)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: example bounds, sequence plan, schedule rows/layers, nudge
    /// and keepLow match upstream (`qwen35_learn.zig:101-126`).
    #[test]
    fn example_bounds_and_check_schedule_match_upstream() {
        assert_eq!(validate_example_len(23), Err(LearnError::BadExample));
        assert_eq!(validate_example_len(24), Ok(()));
        assert_eq!(validate_example_len(MAX_ROWS + 1), Ok(()));
        assert_eq!(validate_example_len(MAX_ROWS + 2), Err(LearnError::BadExample));
        assert!(plan_seq(&[0; 23]).is_err());
        let ids: Vec<u32> = (100..124).collect();
        let sq = plan_seq(&ids).unwrap();
        assert_eq!(sq.ids, &ids[..]);
        assert_eq!(sq.start, 18);
        assert_eq!(sq.decide, 17);
        assert_eq!(sq.scale, 1.0);
        assert_eq!(sq.skip, 0);
        assert_eq!(sq.slot, 0);
        assert_eq!(check_rows(sq.start), [0, 13, 15, 17]);
        assert_eq!(keep_low(64), 12);
        assert_eq!(check_layers(64), [12, 23, 31, 62]);
        assert_eq!(
            nudge_for(31, 7),
            Nudge {
                layers: [1u64 << 31, 0, 0],
                rows: [7, 0, 0],
            }
        );
        assert_eq!(nudge_for(0, 0).layers[0], 1);
        assert_eq!(nudge_for(64, 0).layers[0], 0);
        assert_eq!(TURN, LearnTurn { decide: 0, whole: true });
        assert_eq!(D, 5120);
    }

    /// Port-added: the 12 finite-difference steps and the least-squares slope
    /// recover a linear response and refuse a non-finite loss (upstream
    /// `qwen35_learn.zig:18-30`).
    #[test]
    fn slope_steps_and_fit_recover_a_linear_response() {
        let xs = slope_steps(0.5);
        assert_eq!(
            xs,
            vec![
                -0.5, 0.5, -1.0, 1.0, -1.5, 1.5, -2.0, 2.0, -2.5, 2.5, -3.0, 3.0
            ]
        );
        let losses: Vec<f64> = xs.iter().map(|x| 2.0 + 3.0 * x).collect();
        let slope = fit_slope(0.5, &losses).unwrap();
        assert!((slope - 3.0).abs() < 1e-12);
        assert_eq!(fit_slope(0.5, &losses[..11]), Err(LearnError::BadExample));
        let mut bad = losses.clone();
        bad[4] = f64::NAN;
        assert_eq!(fit_slope(0.5, &bad), Err(LearnError::NonfiniteLoss));
    }

    /// Port-added: serving loss computes fp64 log-sum-exp over bf16 rows and
    /// averages only the answer rows at or after `start`
    /// (upstream `qwen35_learn.zig:39-54`).
    #[test]
    fn serving_loss_uses_fp64_log_sum_exp_over_answer_rows() {
        // Two answer rows: logits [1, 0] predicting token 1, and [0, 0]
        // predicting token 0.
        let one = (1.0f32.to_bits() >> 16) as u16;
        let zeros = [0u16; 2];
        let row = [one, 0];
        let ids = [5u32, 5, 5, 1, 0];
        let rows: Vec<&[u16]> = vec![&zeros, &zeros, &row, &zeros];
        // start=3 -> predicting rows are row=2 (len-2) and row=3 (len-1)? ids.len=5, rows 0..4, rows counted row+1>=3 -> row 2,3.
        let loss = serving_loss_from_rows(&ids, 3, &rows).unwrap();
        let expect_row2 = 1.0 + (1.0f64 + (-1.0f64).exp()).ln() - bf(0);
        let expect_row3 = (2.0f64).ln() - bf(0);
        let expected = (expect_row2 + expect_row3) / 2.0;
        assert!((loss - expected).abs() < 1e-12, "{loss} vs {expected}");
        // Rows before start are skipped regardless of their logits.
        let rows_early: Vec<&[u16]> = vec![&zeros, &zeros, &row, &zeros];
        let same = serving_loss_from_rows(&[5, 5, 5, 1, 0], 3, &rows_early).unwrap();
        assert_eq!(loss, same);
        assert_eq!(serving_loss_from_rows(&ids, 3, &rows[..3]), Err(LearnError::BadExample));
        assert_eq!(serving_loss_from_rows(&ids, 0, &rows), Err(LearnError::BadExample));
        assert_eq!(serving_loss_from_rows(&ids, 5, &rows), Err(LearnError::BadExample));
        let short_vocab = [0u16; 1];
        let rows_short: Vec<&[u16]> = vec![&short_vocab, &short_vocab, &short_vocab, &short_vocab];
        assert_eq!(
            serving_loss_from_rows(&ids, 3, &rows_short),
            Err(LearnError::InvalidIdsJson)
        );
        assert!((LOSS_TOLERANCE - 1e-3).abs() < 1e-15);
    }

    /// Port-added: gradient normalization and directional error classification
    /// match upstream's threshold and Richardson diagnostics
    /// (`qwen35_learn.zig:55-90`).
    #[test]
    fn directional_checks_classify_relative_errors_and_richardson() {
        let (dir, len) = normalize_gradient(&[3.0, 4.0]).unwrap();
        assert_eq!(len, 5.0);
        assert_eq!(dir, vec![0.6f32, 0.8]);
        assert_eq!(normalize_gradient(&[0.0, 0.0]), Err(LearnError::BadGradient));
        assert_eq!(
            normalize_gradient(&[f32::NAN]),
            Err(LearnError::BadGradient)
        );
        let errors = relative_errors([0.0, 5.0, 4.0, 6.0], 5.0).unwrap();
        assert_eq!(errors, [0.0, 0.2, 0.2]);
        assert_eq!(
            directional_verdict([0.0, 5.0, 4.0, 6.0], 5.0),
            Err(LearnError::GradientMismatch)
        );
        let ok = directional_verdict([0.0, 4.9, 5.1, 4.95], 5.0).unwrap();
        assert!(ok[2] < RELATIVE_ERROR_THRESHOLD);
        let err = directional_verdict([0.0, 4.9, 5.1, 4.95], 5.0).unwrap();
        assert_eq!(err, ok);
        assert_eq!(
            relative_errors([0.0, f64::NAN, 5.0, 5.0], 5.0),
            Err(LearnError::NonfiniteGradient)
        );
        assert_eq!(relative_errors([0.0; 4], 0.0), Err(LearnError::BadGradient));
        let fine = 4.9;
        let coarse = 4.6;
        let extrapolated = qwen35_slope::richardson(fine, coarse);
        assert!((extrapolated - (4.0 * 4.9 - 4.6) / 3.0).abs() < 1e-12);
        let residual = qwen35_slope::residual(&[0x3f80; 200], &mut [0f64; 200]).unwrap();
        assert_eq!(residual.width, 200);
        assert_eq!(
            check_losses(1.0, 1.0005, &[1.0, 0.9995]),
            Ok(())
        );
        assert_eq!(
            check_losses(1.0, 1.002, &[1.0]),
            Err(LearnError::TrainerServingMismatch)
        );
        assert_eq!(
            check_losses(1.0, f64::NAN, &[1.0]),
            Err(LearnError::TrainerServingMismatch)
        );
        assert_eq!(
            check_losses(1.0, 1.0, &[1.0, 1.002]),
            Err(LearnError::PackedLossMismatch)
        );
    }

    /// Port-added: every RESULT/FAIL/PASS line matches upstream's wording and
    /// the host preflight follows main's argument/validation order
    /// (upstream `qwen35_learn.zig:66`, `:69`, `:79`, `:84`, `:88`, `:91-136`).
    #[test]
    fn report_lines_and_host_preflight_match_upstream() {
        let residual = Residual {
            norm: 1.5,
            largest: 2.5,
            trimmed_rms: 1.0,
            width: 4,
        };
        assert!(residual_line(2, 7, &residual, 1.5).starts_with("RESULT residual layer 2 row 7: norm 1.50000000e0"));
        assert!(step_line(2, 7, 0.002, 0.003, 0.004).starts_with("RESULT step layer 2 row 7: fraction 2.00000000e-3"));
        assert!(norm_slope_line(2, 7, 0.003, 1.5, 1.5001, 0.003, 0.001).starts_with("RESULT norm-slope layer 2 row 7: h "));
        assert!(slope_line(2, 7, 0.002, 1.5, 1.5001, 0.001).starts_with("RESULT slope layer 2 row 7: h "));
        assert_eq!(
            owned_line(2, 7, 0.01234, 0.05678),
            "RESULT owned 27B layer 2 row 7: median 0.01234, worst 0.05678\n"
        );
        assert_eq!(
            fail_line(2, 7, "GradientMismatch"),
            "FAIL owned 27B layer 2 row 7: GradientMismatch\n"
        );
        assert_eq!(
            loss_pass_line(1.5),
            "PASS owned serving/trainer/packed loss 1.50000000\n"
        );
        assert_eq!(totals_line(16, 0), "RESULT 16 owned directional checks, 0 failures\n");
        assert_eq!(FRACTIONS, [0.001, 0.002, 0.004, 0.008]);
        assert!(THRESHOLD_PASS_LINE.contains("relative-error threshold 0.15"));

        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(host_command(&[], &mut out, &mut err).unwrap(), 2);
        assert_eq!(String::from_utf8(err).unwrap(), USAGE);
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(host_command(&["m", "missing.json"], &mut out, &mut err).unwrap(), 1);

        let dir = scratch("preflight");
        let path = dir.join("ids.json");
        std::fs::write(&path, "[1, 2, 3]").unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            host_command(&["m", path.to_str().unwrap()], &mut out, &mut err).unwrap(),
            1
        );
        assert_eq!(String::from_utf8(err).unwrap(), "BadExample\n");

        let ids: Vec<u32> = (0..24).collect();
        std::fs::write(&path, serde_json::to_string(&ids).unwrap()).unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            host_command(&["m", path.to_str().unwrap()], &mut out, &mut err).unwrap(),
            1
        );
        assert!(String::from_utf8(err)
            .unwrap()
            .contains("live CUDA 27B trainer is not available in this build"));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            join_report(&[owned_line(1, 2, 0.1, 0.2), totals_line(1, 0)]),
            "RESULT owned 27B layer 1 row 2: median 0.10000, worst 0.20000\nRESULT 1 owned directional checks, 0 failures\n"
        );
    }
}
