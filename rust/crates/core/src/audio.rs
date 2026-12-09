//! Audio shared by families and the server: torchaudio's
//! sinc_interp_hann resample in fp32.
//!
//! Port of `zig/src/core/audio.zig` (111 lines).

/// torchaudio.functional.resample(x, from, to) for a float32 waveform
/// (upstream audio.zig:5 resample).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let g = gcd(from, to);
    let orig: usize = (from / g) as usize;
    let new: usize = (to / g) as usize;
    let lpw: f64 = 6.0;
    let base_freq: f64 = orig.min(new) as f64 * 0.99;
    let width: usize = (lpw * orig as f64 / base_freq).ceil() as usize;
    let klen = 2 * width + orig;
    let mut kern = vec![0f32; new * klen];
    let bf: f32 = base_freq as f32;
    let pi: f32 = std::f32::consts::PI;
    let scale: f32 = (base_freq / orig as f64) as f32;
    for k in 0..new {
        for m in 0..klen {
            let idx: f32 = (m as i64 - width as i64) as f32 / orig as f32;
            let mut t: f32 = -(k as f32) / new as f32 + idx;
            t *= bf;
            t = t.clamp(-6.0, 6.0);
            let c = (t * pi / 6.0 / 2.0).cos();
            let window = c * c;
            t *= pi;
            let sinc: f32 = if t == 0.0 { 1.0 } else { t.sin() / t };
            kern[k * klen + m] = sinc * (window * scale);
        }
    }
    let len = x.len();
    let target: usize = ((new * len) as f64 / orig as f64).ceil() as usize;
    let mut out = vec![0f32; target];
    for (n, o) in out.iter_mut().enumerate() {
        let i = n / new;
        let k = n % new;
        let mut acc: f32 = 0.0;
        let kr = &kern[k * klen..][..klen];
        for (m, kv) in kr.iter().enumerate() {
            // padded index -> x index
            let p = (i * orig + m) as i64 - width as i64;
            if p >= 0 && (p as usize) < len {
                acc += kv * x[p as usize];
            }
        }
        *o = acc;
    }
    out
}

fn gcd(a: u32, b: u32) -> u32 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_torchaudios_output_length_and_a_constant_signals_level() {
        // upstream audio.zig:47's test
        let x = vec![0.25f32; 2400];
        let y = resample(&x, 24000, 44100);
        assert_eq!(y.len(), 4410);
        for v in &y[200..y.len() - 200] {
            assert!((*v - 0.25).abs() <= 2e-3, "{v}");
        }
    }

    #[test]
    fn resampling_preserves_sine_frequency_and_amplitude_when_upsampling_and_downsampling() {
        // upstream audio.zig:58's test
        let f0: f64 = 440.0;
        let in_rate: u32 = 44100;
        let out_rate: u32 = 16000;
        let x: Vec<f32> = (0..in_rate as usize / 2)
            .map(|i| {
                (0.5 * (2.0 * std::f64::consts::PI * f0 * i as f64 / in_rate as f64).sin()) as f32
            })
            .collect();
        let down = resample(&x, in_rate, out_rate);
        let expect_len = out_rate as usize / 2;
        assert_eq!(down.len(), expect_len);
        let mut max_err: f32 = 0.0;
        for (i, got) in down[400..down.len() - 400].iter().enumerate() {
            let i = 400 + i;
            let reference: f32 =
                (0.5 * (2.0 * std::f64::consts::PI * f0 * i as f64 / out_rate as f64).sin()) as f32;
            max_err = max_err.max((got - reference).abs());
        }
        assert!(max_err < 0.01, "{max_err}");
        let up = resample(&down, out_rate, in_rate);
        let mut up_err: f32 = 0.0;
        for (i, got) in up[1000..up.len() - 1000].iter().enumerate() {
            let i = 1000 + i;
            let reference: f32 =
                (0.5 * (2.0 * std::f64::consts::PI * f0 * i as f64 / in_rate as f64).sin()) as f32;
            up_err = up_err.max((got - reference).abs());
        }
        assert!(up_err < 0.015, "{up_err}");
    }

    #[test]
    fn resampling_maps_an_impulse_to_a_localized_symmetric_sinc_kernel_with_expected_dc_gain() {
        // upstream audio.zig:89's test
        let mut x = [0f32; 101];
        x[50] = 1.0;
        let y = resample(&x, 24000, 48000);
        assert_eq!(y.len(), 202);
        let mut sum: f64 = 0.0;
        let mut peak_idx: usize = 0;
        let mut peak_val: f32 = -1.0;
        for (i, v) in y.iter().enumerate() {
            sum += *v as f64;
            if *v > peak_val {
                peak_val = *v;
                peak_idx = i;
            }
        }
        assert_eq!(peak_idx, 100);
        assert!((peak_val - 1.0).abs() <= 0.05);
        assert!((sum - 2.0).abs() <= 0.02);
        assert!(y[0].abs() <= 1e-6);
        assert!(y[y.len() - 1].abs() <= 1e-6);
    }
}
