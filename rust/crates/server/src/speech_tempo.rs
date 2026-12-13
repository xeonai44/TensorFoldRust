//! A speech take's tempo: waveform-similarity overlap-add (WSOLA) on the
//! finished mono f32 PCM, pitch kept.
//!
//! Port of `zig/src/server/speech_tempo.zig` (282 lines). Allocator
//! parameters become owning `Vec`s.

/// The slowest stretch.
///
/// Upstream: `speech_tempo.zig:5  pub const min_speed`.
pub const MIN_SPEED: f64 = 0.25;
/// The fastest stretch.
///
/// Upstream: `speech_tempo.zig:6  pub const max_speed`.
pub const MAX_SPEED: f64 = 4.0;

/// Why a stretch refused.
///
/// Upstream: `speech_tempo.zig:8  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonFinite,
    InvalidSpeed,
    InvalidSampleRate,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NonFinite => "non-finite sample",
            Error::InvalidSpeed => "invalid speed",
            Error::InvalidSampleRate => "invalid sample rate",
        })
    }
}

impl std::error::Error for Error {}

/// Time-stretches `input` by `1 / speed` using Waveform Similarity
/// Overlap-Add while preserving pitch.
///
/// Upstream: `speech_tempo.zig:11  pub fn stretch`.
///
/// # Errors
/// A non-finite speed outside the range, a zero sample rate, or a
/// non-finite sample.
pub fn stretch(input: &[f32], sample_rate: u32, speed: f64) -> Result<Vec<f32>, Error> {
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(Error::InvalidSpeed);
    }
    if sample_rate == 0 {
        return Err(Error::InvalidSampleRate);
    }
    if input.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    if input.is_empty() || speed == 1.0 {
        return Ok(input.to_vec());
    }

    let target_f = (input.len() as f64 / speed).round();
    let target_len: usize = 1.max(target_f as usize);

    let mut win: usize = 64.max((sample_rate as usize * 30) / 1000);
    win = (win + 3) & !3;
    let max_win = (1.max(input.len() / 2)).min(target_len);
    win = win.min(max_win) & !3;
    if win == 0 {
        win = max_win;
    }

    let hs = 1.max(win / 4);
    let tol = hs.max(sample_rate as usize / 70);
    let max_ana = input.len() - win;
    let cstep: usize = 1.max(sample_rate as usize / 12000);

    // f64 sums keep overlapping finite f32 samples from overflowing before
    // normalization.
    let mut out = vec![0f64; target_len];
    let mut norm = vec![0f64; target_len];
    let mut window = vec![0f32; win];
    fill_hann(&mut window);

    overlap_add(&mut out, &mut norm, 0, &input[..win], &window);
    let mut prev_ana: usize = 0;
    let mut last_syn: usize = 0;
    let mut syn_pos: usize = hs;
    let final_syn = target_len - win;
    let denom_syn: f64 = 1.max(final_syn) as f64;
    let num_ana: f64 = max_ana as f64;
    let mut done = final_syn == 0;
    if done {
        let ana = best_offset(input, win, 0, max_ana, tol, max_ana, cstep);
        overlap_add(
            &mut out,
            &mut norm,
            final_syn,
            &input[ana..ana + win],
            &window,
        );
    }
    while !done {
        if syn_pos >= final_syn {
            syn_pos = final_syn;
            done = true;
        }
        let nom_f = (syn_pos as f64 * num_ana / denom_syn).round();
        let nom = max_ana.min(nom_f as usize);
        let natural = prev_ana + (syn_pos - last_syn);
        let ana = if natural <= max_ana {
            best_offset(input, win, natural, nom, tol, max_ana, cstep)
        } else {
            nom
        };
        overlap_add(
            &mut out,
            &mut norm,
            syn_pos,
            &input[ana..ana + win],
            &window,
        );
        prev_ana = ana;
        last_syn = syn_pos;
        syn_pos += hs;
    }
    let result = out
        .iter()
        .zip(&norm)
        .map(|(&y, &w)| {
            let v = if w > 1e-9 { y / w } else { y };
            v as f32
        })
        .collect();
    Ok(result)
}

/// Fills a Hann window.
///
/// Upstream: `speech_tempo.zig:79  fn fillHann`.
fn fill_hann(window: &mut [f32]) {
    let two_pi = 2.0 * std::f64::consts::PI;
    let n = window.len() as f64;
    for (i, w) in window.iter_mut().enumerate() {
        let phase = two_pi * (i as f64 + 0.5) / n;
        *w = (0.5 * (1.0 - phase.cos())) as f32;
    }
}

/// Adds one windowed frame at `syn_pos`, weighted.
///
/// Upstream: `speech_tempo.zig:88  fn overlapAdd`.
fn overlap_add(out: &mut [f64], norm: &mut [f64], syn_pos: usize, frame: &[f32], window: &[f32]) {
    for i in 0..window.len() {
        let w = f64::from(window[i]);
        out[syn_pos + i] += f64::from(frame[i]) * w;
        norm[syn_pos + i] += w;
    }
}

/// The best-matching analysis offset near `nom`, coarse then fine.
///
/// Upstream: `speech_tempo.zig:96  fn bestOffset`.
fn best_offset(
    input: &[f32],
    win: usize,
    natural: usize,
    nom: usize,
    tol: usize,
    max_ana: usize,
    cstep: usize,
) -> usize {
    let low = nom.saturating_sub(tol);
    let high = max_ana.min(nom + tol);
    let mut ref_energy: f64 = 0.0;
    let mut i = 0;
    while i < win {
        let r = f64::from(input[natural + i]);
        ref_energy += r * r;
        i += cstep;
    }
    if ref_energy <= 1e-12 {
        return nom;
    }

    let mut best_cand = nom;
    let mut best_score = score_at(input, win, natural, nom, nom, tol, cstep);
    let mut cand = low;
    while cand <= high {
        let s = score_at(input, win, natural, cand, nom, tol, cstep);
        if s > best_score {
            best_score = s;
            best_cand = cand;
        }
        cand += cstep;
    }
    if cstep == 1 {
        return best_cand;
    }

    let f_low = low.max(best_cand.saturating_sub(cstep));
    let f_high = high.min(best_cand + cstep);
    let mut fine_best = best_cand;
    let mut fine_score = f64::NEG_INFINITY;
    let mut f_cand = f_low;
    while f_cand <= f_high {
        let s = score_at(input, win, natural, f_cand, nom, tol, 1);
        if s > fine_score {
            fine_score = s;
            fine_best = f_cand;
        }
        f_cand += 1;
    }
    fine_best
}

/// The normalized cross-correlation of a candidate window, with a distance penalty.
///
/// Upstream: `speech_tempo.zig:134  fn scoreAt`.
fn score_at(
    input: &[f32],
    win: usize,
    natural: usize,
    cand: usize,
    nom: usize,
    tol: usize,
    step: usize,
) -> f64 {
    let mut dot: f64 = 0.0;
    let mut e_ref: f64 = 0.0;
    let mut e_cand: f64 = 0.0;
    let mut i = 0;
    while i < win {
        let r = f64::from(input[natural + i]);
        let c = f64::from(input[cand + i]);
        dot += r * c;
        e_ref += r * r;
        e_cand += c * c;
        i += step;
    }
    let sim = (2.0 * dot) / (e_ref + e_cand + 1e-12);
    let dist: f64 = if cand >= nom {
        (cand - nom) as f64
    } else {
        (nom - cand) as f64
    };
    let penalty = 1e-3 * dist / 1.max(tol) as f64;
    sim - penalty
}

/// The fundamental frequency from upward zero crossings in the middle 80%.
///
/// Upstream: `speech_tempo.zig:152  fn measureZeroCrossingF0`.
#[cfg(test)]
fn measure_zero_crossing_f0(samples: &[f32], sample_rate: u32) -> f64 {
    let start = samples.len() / 10;
    let end = samples.len() - samples.len() / 10;
    let mut first_cross: f64 = 0.0;
    let mut last_cross: f64 = 0.0;
    let mut crossings: usize = 0;
    let mut i = start;
    while i + 1 < end {
        let y0 = samples[i];
        let y1 = samples[i + 1];
        if y0 <= 0.0 && y1 > 0.0 {
            let frac = f64::from(-y0) / f64::from(y1 - y0);
            let t = i as f64 + frac;
            if crossings == 0 {
                first_cross = t;
            }
            last_cross = t;
            crossings += 1;
        }
        i += 1;
    }
    if crossings < 2 || last_cross <= first_cross {
        return 0.0;
    }
    let avg_period = (last_cross - first_cross) / (crossings - 1) as f64;
    sample_rate as f64 / avg_period
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn tone(len: usize, sample_rate: u32, f0: f64, amp: f64) -> Vec<f32> {
        (0..len)
            .map(|i| {
                (amp * (2.0 * std::f64::consts::PI * f0 * i as f64 / f64::from(sample_rate)).sin())
                    as f32
            })
            .collect()
    }

    /// Upstream: `speech_tempo.zig:175  test "WSOLA preserves exact output
    /// length and synthetic f0 within 2 percent"`.
    #[test]
    fn preserves_exact_length_and_synthetic_f0() {
        let sr: u32 = 44100;
        let f0 = 220.0;
        let input = tone(sr as usize / 2, sr, f0, 0.5);
        for spd in [0.25, 0.5, 0.75, 1.25, 2.0, 4.0] {
            let stretched = stretch(&input, sr, spd).expect("a stretch");
            let expected_len = (input.len() as f64 / spd).round() as usize;
            assert_eq!(expected_len, stretched.len(), "{spd}");
            let measured = measure_zero_crossing_f0(&stretched, sr);
            let f0_err = (measured - f0).abs() / f0;
            assert!(f0_err <= 0.02, "{spd}: measured {measured}");
            // Overlapped frames add in phase: the level stays the tone's
            // (RMS 0.5 / sqrt 2) away from the ends.
            let middle = &stretched[stretched.len() / 10..stretched.len() - stretched.len() / 10];
            let power: f64 = middle.iter().map(|&y| f64::from(y) * f64::from(y)).sum();
            assert!(
                approx(
                    (power / middle.len() as f64).sqrt(),
                    0.5 / std::f64::consts::SQRT_2,
                    0.01
                ),
                "{spd}"
            );
        }
    }

    /// Upstream: `speech_tempo.zig:200  test "WSOLA retains the nonzero
    /// suffix when the analysis window equals the output"`.
    #[test]
    fn retains_the_nonzero_suffix_when_the_analysis_window_equals_the_output() {
        let mut input = [0f32; 4096];
        input[1024..].fill(1.0);
        let stretched = stretch(&input, 44100, 4.0).expect("a stretch");
        assert_eq!(stretched.len(), 1024);
        assert_eq!(stretched, vec![0.5f32; 1024]);
    }

    /// Upstream: `speech_tempo.zig:211  test "WSOLA phase-aligns capped
    /// endpoint frames"`.
    #[test]
    fn phase_aligns_capped_endpoint_frames() {
        let sample_rate: u32 = 44100;
        let f0: f64 = 150.732421875;
        let input = tone(4096, sample_rate, f0, 0.5);
        let stretched = stretch(&input, sample_rate, 4.0).expect("a stretch");
        assert_eq!(stretched.len(), 1024);
        assert!(approx(
            measure_zero_crossing_f0(&stretched, sample_rate),
            f0,
            f0 * 0.02
        ));
        let power: f64 = stretched
            .iter()
            .map(|&sample| f64::from(sample) * f64::from(sample))
            .sum();
        assert!(approx(
            (power / stretched.len() as f64).sqrt(),
            0.5 / std::f64::consts::SQRT_2,
            0.01
        ));
    }

    /// Upstream: `speech_tempo.zig:227  test "WSOLA preserves pitch for tiny
    /// inputs and outputs"`.
    #[test]
    fn preserves_pitch_for_tiny_inputs_and_outputs() {
        let sample_rate: u32 = 8000;
        let f0 = 1000.0;
        for (input_len, speed, output_len) in [(128usize, 4.0, 32usize), (32, 0.25, 128)] {
            let input = tone(input_len, sample_rate, f0, 0.5);
            let stretched = stretch(&input, sample_rate, speed).expect("a stretch");
            assert_eq!(stretched.len(), output_len);
            assert!(approx(
                measure_zero_crossing_f0(&stretched, sample_rate),
                f0,
                f0 * 0.02
            ));
        }
    }

    /// Upstream: `speech_tempo.zig:246  test "WSOLA keeps subwindow inputs
    /// finite at exact rounded lengths"`.
    #[test]
    fn keeps_subwindow_inputs_finite_at_exact_rounded_lengths() {
        for input_len in [1usize, 2, 3, 7] {
            for speed in [0.25, 4.0] {
                let input: Vec<f32> = (0..input_len)
                    .map(|i| if i % 2 == 0 { 0.25 } else { -0.25 })
                    .collect();
                let stretched = stretch(&input, 44100, speed).expect("a stretch");
                let expected_len = 1.max((input_len as f64 / speed).round() as usize);
                assert_eq!(stretched.len(), expected_len);
                for &sample in &stretched {
                    assert!(sample.is_finite());
                    if input_len == 1 {
                        assert_eq!(sample, 0.25);
                    }
                }
            }
        }
    }

    /// Upstream: `speech_tempo.zig:262  test "WSOLA rejects non-finite
    /// samples and out-of-range speeds and returns exact duplicate at 1.0"`.
    #[test]
    fn rejects_non_finite_samples_and_out_of_range_speeds_and_duplicates_at_one() {
        let sr: u32 = 44100;
        let ok = [0.1f32, -0.2, 0.3, -0.4];
        assert_eq!(stretch(&ok, sr, 1.0).expect("a copy"), ok.to_vec());
        let bad = [0.1f32, f32::NAN, 0.3];
        assert_eq!(stretch(&bad, sr, 1.25), Err(Error::NonFinite));
        assert_eq!(stretch(&ok, sr, 0.24), Err(Error::InvalidSpeed));
        assert_eq!(stretch(&ok, sr, 4.01), Err(Error::InvalidSpeed));
        assert_eq!(stretch(&ok, sr, f64::NAN), Err(Error::InvalidSpeed));
        assert_eq!(stretch(&ok, 0, 1.25), Err(Error::InvalidSampleRate));
    }

    /// Upstream: `speech_tempo.zig:276  test "WSOLA overlap sums stay finite
    /// for extreme finite samples"`.
    #[test]
    fn overlap_sums_stay_finite_for_extreme_finite_samples() {
        let input = [f32::MAX; 128];
        let stretched = stretch(&input, 44100, 2.0).expect("a stretch");
        assert!(stretched.iter().all(|sample| sample.is_finite()));
    }
}
