//! Log-mel rows in float64: periodic Hann frames of a centered, reflect-padded
//! STFT, slaney mel filters, log10.
//!
//! Port of `zig/src/families/qwen3_asr/mel.zig` (140 lines).

use std::f64::consts::PI;

use crate::config::{HOP, N_FFT, SAMPLE_RATE};

const BINS: usize = N_FFT / 2 + 1;

fn hz_to_mel(f: f64) -> f64 {
    let logstep = 27.0 / 6.4f64.ln();
    if f >= 1000.0 {
        15.0 + (f / 1000.0).ln() * logstep
    } else {
        3.0 * f / 200.0
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let logstep = 6.4f64.ln() / 27.0;
    if m >= 15.0 {
        1000.0 * (logstep * (m - 15.0)).exp()
    } else {
        200.0 * m / 3.0
    }
}

/// Slaney-scale triangles over the 201 bins, 0 to 8 kHz, each area-normalized:
/// [bins][mels], float64.
/// Upstream: `mel.zig:18  pub fn filters`.
#[must_use]
pub fn filters(mels: usize) -> Vec<f64> {
    let mut out = vec![0f64; BINS * mels];
    let mut edges = vec![0f64; mels + 2];
    let lo = hz_to_mel(0.0);
    let hi = hz_to_mel(8000.0);
    for (i, e) in edges.iter_mut().enumerate() {
        *e = mel_to_hz(lo + (hi - lo) * i as f64 / (mels + 1) as f64);
    }
    for b in 0..BINS {
        let f = (SAMPLE_RATE / 2) as f64 * b as f64 / (BINS - 1) as f64;
        for m in 0..mels {
            let down = -(edges[m] - f) / (edges[m + 1] - edges[m]);
            let up = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
            let enorm = 2.0 / (edges[m + 2] - edges[m]);
            out[b * mels + m] = down.min(up).max(0.0) * enorm;
        }
    }
    out
}

/// The features of `x` (16 kHz samples): [mels][frames] float32,
/// frames = len / 160.
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    pub data: Vec<f32>,
    pub mels: usize,
    pub frames: usize,
}

impl Features {
    /// Upstream: `mel.zig:49  pub fn at`.
    #[must_use]
    pub fn at(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.frames + frame]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    AudioTooShort,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AudioTooShort")
    }
}

impl std::error::Error for Error {}

/// Sample `i` of x reflect-padded by n_fft / 2 on each side, the edge sample not
/// repeated (frame t centered at t hop).
fn padded(x: &[f32], i: isize) -> f64 {
    let n = x.len() as isize;
    let mut j = i - (N_FFT / 2) as isize;
    if j < 0 {
        j = -j;
    }
    if j >= n {
        j = 2 * (n - 1) - j;
    }
    f64::from(x[j as usize])
}

/// Log-mel features of `x`: log10 power floored at the clip's peak - 8, then
/// (l + 4) / 4; no padding to 30 s.
/// Upstream: `mel.zig:64  pub fn features`.
///
/// # Errors
/// [`Error::AudioTooShort`] when `x.len() <= n_fft / 2`.
pub fn features(x: &[f32], mels: usize) -> Result<Features, Error> {
    if x.len() <= N_FFT / 2 {
        return Err(Error::AudioTooShort);
    }
    let n_frames = x.len() / HOP;
    let fb = filters(mels);
    let mut window = vec![0f64; N_FFT];
    // periodic Hann window of n_fft samples
    for (i, w) in window.iter_mut().enumerate() {
        *w = 0.5 - 0.5 * (2.0 * PI * i as f64 / N_FFT as f64).cos();
    }
    let mut twiddle = vec![(0f64, 0f64); N_FFT];
    for (k, t) in twiddle.iter_mut().enumerate() {
        let a = -2.0 * PI * k as f64 / N_FFT as f64;
        *t = (a.cos(), a.sin());
    }
    let mut logs = vec![0f64; mels * n_frames];
    let mut frame = vec![0f64; N_FFT];
    let mut power = vec![0f64; BINS];
    let mut top = f64::NEG_INFINITY;
    for t in 0..n_frames {
        for (i, v) in frame.iter_mut().enumerate() {
            *v = padded(x, (t * HOP + i) as isize) * window[i];
        }
        for (b, p) in power.iter_mut().enumerate() {
            let mut re = 0f64;
            let mut im = 0f64;
            for (i, &v) in frame.iter().enumerate() {
                let w = twiddle[(b * i) % N_FFT];
                re += v * w.0;
                im += v * w.1;
            }
            *p = re * re + im * im;
        }
        for m in 0..mels {
            let mut s = 0f64;
            for (b, &p) in power.iter().enumerate() {
                s += fb[b * mels + m] * p;
            }
            let l = s.max(1e-10).log10();
            logs[m * n_frames + t] = l;
            top = top.max(l);
        }
    }
    let data: Vec<f32> = logs
        .iter()
        .map(|&l| ((l.max(top - 8.0) + 4.0) / 4.0) as f32)
        .collect();
    Ok(Features {
        data,
        mels,
        frames: n_frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors mel.zig:109 "filters: slaney triangles, each mel's area-normalized peak".
    #[test]
    fn filters_give_slaney_triangles_with_area_normalized_peaks() {
        let fb = filters(128);
        // bin 0 (0 Hz) is only in mel 0's lower edge, at its start: zero
        assert_eq!(fb[0], 0.0);
        let mut nonzero: usize = 0;
        for m in 0..128 {
            let mut any = false;
            for b in 0..BINS {
                any = any || fb[b * 128 + m] > 0.0;
            }
            nonzero += usize::from(any);
        }
        // 128 slaney mels over 201 bins: the lowest are narrower than a bin, so a
        // few see no bin centre
        assert!(nonzero > 100);
    }

    /// Mirrors mel.zig:124 "features: a 440 Hz tone peaks in the mel band that holds
    /// 440 Hz, frames = samples / 160".
    #[test]
    fn features_peak_in_the_mel_band_holding_440hz_with_expected_frames() {
        let x: Vec<f32> = (0..16000)
            .map(|i| (0.5 * (2.0 * PI * 440.0 * i as f64 / 16000.0).sin()) as f32)
            .collect();
        let f = features(&x, 128).unwrap();
        assert_eq!(f.frames, 100);
        let mut best: usize = 0;
        for m in 0..128 {
            if f.at(m, 50) > f.at(best, 50) {
                best = m;
            }
        }
        let lo = mel_to_hz(hz_to_mel(0.0) + (hz_to_mel(8000.0) - hz_to_mel(0.0)) * best as f64 / 129.0);
        let hi =
            mel_to_hz(hz_to_mel(0.0) + (hz_to_mel(8000.0) - hz_to_mel(0.0)) * (best + 2) as f64 / 129.0);
        assert!(lo < 440.0 && 440.0 < hi);
        assert_eq!(features(&x[0..200], 128), Err(Error::AudioTooShort));
    }
}
