//! The SSL teacher's input features on the host: 16 kHz audio, 80 Kaldi
//! log-mel bins a frame, normalised, in pairs.
//!
//! Port of `zig/src/families/zonos3/features.zig` (204 lines).

pub const SOURCE_RATE: usize = 44100;
pub const RATE: usize = 16000;
pub const MEL_BINS: usize = 80;
/// A stacked row.
pub const WIDTH: usize = 2 * MEL_BINS;
const FRAME: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;
/// The resampler: 441 samples in for 160 out.
const IN_STEP: usize = 441;
const OUT_STEP: usize = 160;
const LOWPASS: usize = 6;
const TAPS_BEFORE: usize = 17;
const TAPS: usize = 2 * TAPS_BEFORE + IN_STEP;

/// The sinc kernel of a phase, Hann-windowed over six zero crossings at
/// 0.99 of the output's Nyquist rate (features.zig:20).
fn kernel(phase: usize, out: &mut [f32; TAPS]) {
    let base: f64 = OUT_STEP as f64 * 0.99;
    let shift: f64 = f64::from(-(phase as f32) / OUT_STEP as f32);
    for (j, k) in out.iter_mut().enumerate() {
        let idx = (j as f64 - TAPS_BEFORE as f64) / IN_STEP as f64;
        let mut t = (shift + idx) * base;
        t = t.clamp(-(LOWPASS as f64), LOWPASS as f64);
        let c = (t * std::f64::consts::PI / LOWPASS as f64 / 2.0).cos();
        t *= std::f64::consts::PI;
        let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
        *k = (sinc * c * c * (base / IN_STEP as f64)) as f32;
    }
}

/// 44.1 kHz samples to 16 kHz: `ceil(160 n / 441)` samples
/// (features.zig:34).
pub fn resample(x: &[f32]) -> Vec<f32> {
    let n = (x.len() * OUT_STEP).div_ceil(IN_STEP);
    let mut out = vec![0f32; n];
    let kernels: Vec<[f32; TAPS]> = (0..OUT_STEP)
        .map(|phase| {
            let mut k = [0f32; TAPS];
            kernel(phase, &mut k);
            k
        })
        .collect();
    for (m, o) in out.iter_mut().enumerate() {
        let q = m / OUT_STEP;
        let k = &kernels[m % OUT_STEP];
        let mut acc: f32 = 0.0;
        for (j, w) in k.iter().enumerate() {
            let p = q * IN_STEP + j;
            if p >= TAPS_BEFORE && p - TAPS_BEFORE < x.len() {
                acc = w.mul_add(x[p - TAPS_BEFORE], acc);
            }
        }
        *o = acc;
    }
    out
}

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Triangles in mel space from 20 Hz to Nyquist, over the FFT bins' mel
/// frequencies, `[BINS][MEL_BINS]` (features.zig:59).
fn filters(out: &mut [[f64; MEL_BINS]; BINS]) {
    let lo = mel(20.0);
    let hi = mel(RATE as f64 / 2.0);
    let mut centers = [0f64; MEL_BINS + 2];
    for (i, c) in centers.iter_mut().enumerate() {
        *c = lo + (hi - lo) * i as f64 / (MEL_BINS + 1) as f64;
    }
    let bin_width = RATE as f64 / FFT as f64;
    for (b, row) in out.iter_mut().enumerate() {
        let f = mel(bin_width * b as f64);
        for (m, v) in row.iter_mut().enumerate() {
            let down = (f - centers[m]) / (centers[m + 1] - centers[m]);
            let up = (centers[m + 2] - f) / (centers[m + 2] - centers[m + 1]);
            *v = 0.0f64.max(down.min(up));
        }
    }
}

/// In-place radix-2 FFT of [`FFT`] points (features.zig:76).
fn transform(re: &mut [f64; FFT], im: &mut [f64; FFT]) {
    let mut j: usize = 0;
    for i in 1..FFT {
        let mut bit = FFT >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len: usize = 2;
    while len <= FFT {
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let mut start: usize = 0;
        while start < FFT {
            for k in 0..len / 2 {
                let wr = (angle * k as f64).cos();
                let wi = (angle * k as f64).sin();
                let a = start + k;
                let b = a + len / 2;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Why no features: fewer than two frames of audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioTooShort;

impl std::fmt::Display for AudioTooShort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AudioTooShort")
    }
}

impl std::error::Error for AudioTooShort {}

/// Stacked feature rows `[frames / 2][WIDTH]` of 16 kHz audio; at least two
/// frames of audio (features.zig:109).
///
/// # Errors
/// [`AudioTooShort`] for audio shorter than a frame and a hop.
pub fn rows(audio: &[f32]) -> Result<Vec<f32>, AudioTooShort> {
    if audio.len() < FRAME + HOP {
        return Err(AudioTooShort);
    }
    // an odd last frame has no pair
    let frames = (1 + (audio.len() - FRAME) / HOP) & !1;
    let mut bank = [[0f64; MEL_BINS]; BINS];
    filters(&mut bank);
    let mut window = [0f64; FRAME];
    for (n, w) in window.iter_mut().enumerate() {
        *w = (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (FRAME - 1) as f64).cos())
            .powf(0.85);
    }
    let mut logmel = vec![0f32; frames * MEL_BINS];
    let mut re = [0f64; FFT];
    let mut im = [0f64; FFT];
    let mut power = [0f64; BINS];
    for f in 0..frames {
        let mut mean: f64 = 0.0;
        for (r, x) in re[..FRAME].iter_mut().zip(&audio[f * HOP..][..FRAME]) {
            *r = f64::from(*x) * 32768.0;
            mean += *r;
        }
        mean /= FRAME as f64;
        for r in &mut re[..FRAME] {
            *r -= mean;
        }
        // pre-emphasis, backward so each taps the original previous value
        for n in (1..FRAME).rev() {
            re[n] -= 0.97 * re[n - 1];
        }
        re[0] *= 1.0 - 0.97;
        for (r, w) in re[..FRAME].iter_mut().zip(window) {
            *r *= w;
        }
        re[FRAME..].fill(0.0);
        im.fill(0.0);
        transform(&mut re, &mut im);
        // the publisher's spectrogram holds single-precision complex values
        // before the power
        for b in 0..BINS {
            let r = f64::from(re[b] as f32);
            let i = f64::from(im[b] as f32);
            let mag = r.hypot(i);
            power[b] = mag * mag;
        }
        for m in 0..MEL_BINS {
            let mut acc: f64 = 0.0;
            for (p, row) in power.iter().zip(&bank) {
                acc += row[m] * p;
            }
            logmel[f * MEL_BINS + m] = (acc.max(1.192092955078125e-07)).ln() as f32;
        }
    }
    // each bin to zero mean and unit variance over the frames (n - 1)
    for m in 0..MEL_BINS {
        let mut mean: f64 = 0.0;
        for f in 0..frames {
            mean += f64::from(logmel[f * MEL_BINS + m]);
        }
        mean /= frames as f64;
        let mut ss: f64 = 0.0;
        for f in 0..frames {
            let d = f64::from(logmel[f * MEL_BINS + m]) - mean;
            ss += d * d;
        }
        let scale = 1.0 / (ss / (frames - 1) as f64 + 1e-7).sqrt();
        for f in 0..frames {
            logmel[f * MEL_BINS + m] =
                ((f64::from(logmel[f * MEL_BINS + m]) - mean) * scale) as f32;
        }
    }
    // two frames a row: the buffer already holds them side by side
    Ok(logmel)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (features.zig:166): a constant stays a constant
    /// away from the edges.
    #[test]
    fn the_resampler_keeps_a_constant() {
        let x = vec![0.5f32; 4410];
        let y = resample(&x);
        assert_eq!(y.len(), 1600);
        for v in &y[100..1500] {
            assert!((0.5f32 - *v).abs() <= 2e-3);
        }
    }

    /// Upstream's second walk (features.zig:177): a cosine lands in its own
    /// bin.
    #[test]
    fn the_fft_lands_a_cosine_in_its_bin() {
        let mut re = [0f64; FFT];
        let mut im = [0f64; FFT];
        for (n, r) in re.iter_mut().enumerate() {
            *r = (2.0 * std::f64::consts::PI * 5.0 * n as f64 / FFT as f64).cos();
        }
        transform(&mut re, &mut im);
        assert!((re[5] - FFT as f64 / 2.0).abs() < 1e-9);
        assert!(re[6].abs() < 1e-9);
        assert!(im[5].abs() < 1e-9);
    }

    /// Upstream's third walk (features.zig:188): the frames pair up, and
    /// each bin of a noisy lane is normalised.
    #[test]
    fn the_rows_pair_frames_and_normalize() {
        let mut x = vec![0f32; RATE];
        let mut seed: u32 = 1;
        for v in &mut x {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 0.2;
        }
        let got = rows(&x).unwrap();
        assert_eq!(got.len(), 98 * MEL_BINS);
        let mut mean: f64 = 0.0;
        let mut i = 3usize;
        while i < got.len() {
            mean += f64::from(got[i]);
            i += MEL_BINS;
        }
        assert!((mean / 98.0).abs() < 1e-4);
    }
}
