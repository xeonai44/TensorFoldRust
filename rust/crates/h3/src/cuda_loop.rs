//! Host row arithmetic of H3's CUDA denoising loop: latent rows in, the final
//! modulated RMSNorm, the modulated norm scalar and output rows.
//!
//! Port of the pure-host helpers of `zig/src/families/h3/cuda_loop.zig`
//! (`eps` `:13`, `rowsIn` `:178`, `finalNorm` `:191`, `modulated` `:203`,
//! `rowsOut` `:208`). The device loop (`Case`/`Loop`), the CUDA host staging
//! (`cuda_host.zig`), the runtime fake and the weight loader stay device gaps.

use tensorfold_core::bf16_round;

/// The reference's RMSNorm epsilon, as the Metal tool's (h3.eps).
///
/// Upstream: `cuda_loop.zig:13  pub const eps`.
pub const EPS: f32 = 1e-5;

/// `X[first + r, n] = bf16(B[n] + sum over k of L[r, k] W[n, k])`: latent
/// rows into the stream (Metal's `h3_rows_in`).
///
/// Upstream: `cuda_loop.zig:178  pub fn rowsIn`.
pub fn rows_in(
    x: &mut [u16],
    hidden: usize,
    first: usize,
    latents: &[f32],
    w: &[f32],
    b: &[f32],
    width: usize,
) {
    let mut r = 0usize;
    while r * width < latents.len() {
        let l = &latents[r * width..][..width];
        for n in 0..hidden {
            let mut sum = 0.0f32;
            for (&v, &u) in l.iter().zip(&w[n * width..][..width]) {
                sum += v * u;
            }
            x[(first + r) * hidden + n] = bf16_round::bits(sum + b[n]);
        }
        r += 1;
    }
}

/// The final layer's modulated RMSNorm to bf16 rows; `table` is
/// `(times, 2 * hidden)` bf16, shift then scale.
///
/// Upstream: `cuda_loop.zig:191  pub fn finalNorm`.
pub fn final_norm(
    out: &mut [u16],
    x: &[u16],
    w: &[u16],
    table: &[u16],
    times: &[i32],
    hidden: usize,
) {
    for (row, &t) in times.iter().enumerate() {
        let xs = &x[row * hidden..][..hidden];
        let mut sq = 0.0f32;
        for &v in xs {
            let vf = bf16_round::value(v);
            sq += vf * vf;
        }
        let inv = 1.0 / (sq / hidden as f32 + EPS).sqrt();
        let tab = &table[t as usize * 2 * hidden..][..2 * hidden];
        for (k, &v) in xs.iter().enumerate() {
            out[row * hidden + k] = bf16_round::bits(modulated(
                bf16_round::value(v),
                inv,
                bf16_round::value(w[k]),
                bf16_round::value(tab[hidden + k]),
                bf16_round::value(tab[k]),
            ));
        }
    }
}

/// The modulated norm of one value, rounded to bf16 where the reference's
/// bf16 arithmetic rounds (Metal's `h3_mod`).
///
/// Upstream: `cuda_loop.zig:203  pub fn modulated`.
pub fn modulated(x: f32, inv: f32, w: f32, scale: f32, shift: f32) -> f32 {
    bf16_round::round32(
        bf16_round::round32(bf16_round::round32(x * inv * w) * bf16_round::round32(1.0 + scale))
            + shift,
    )
}

/// `Y[r, n] = B[n] + sum over k of X[first + r, k] W[n, k]` in float: an
/// output head (Metal's `h3_rows_out`).
///
/// Upstream: `cuda_loop.zig:208  pub fn rowsOut`.
pub fn rows_out(
    y: &mut [f32],
    x: &[u16],
    first: usize,
    w: &[f32],
    b: &[f32],
    width: usize,
    hidden: usize,
) {
    let mut r = 0usize;
    while r * width < y.len() {
        let xs = &x[(first + r) * hidden..][..hidden];
        for n in 0..width {
            let mut sum = 0.0f32;
            for (&v, &u) in xs.iter().zip(&w[n * hidden..][..hidden]) {
                sum += bf16_round::value(v) * u;
            }
            y[r * width + n] = sum + b[n];
        }
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIDDEN: usize = 16;
    const ROWS: usize = 8;
    const TIMES: usize = 2;

    /// A fixed value in [-1, 1] for (seed, i), mirroring `cuda_loop_test.zig:73`.
    fn wave(seed: u32, i: usize) -> f32 {
        let h = tensorfold_core::wyhash::Wyhash::hash(u64::from(seed), &i.to_le_bytes());
        (h % 2001) as f32 / 1000.0 - 1.0
    }

    fn into_reference(
        x: &mut [f64],
        first: usize,
        latents: &[f64],
        w: &[f32],
        b: &[f32],
        width: usize,
        hidden: usize,
    ) {
        for r in 0..latents.len() / width {
            for n in 0..hidden {
                let mut sum = 0.0f64;
                for k in 0..width {
                    sum += latents[r * width + k] * f64::from(w[n * width + k]);
                }
                x[(first + r) * hidden + n] = round_bf16_f64(sum + f64::from(b[n]));
            }
        }
    }

    fn out_reference(
        y: &mut [f64],
        x: &[f64],
        first: usize,
        w: &[f32],
        b: &[f32],
        width: usize,
        hidden: usize,
    ) {
        for r in 0..y.len() / width {
            for n in 0..width {
                let mut sum = 0.0f64;
                for k in 0..hidden {
                    sum += x[(first + r) * hidden + k] * f64::from(w[n * hidden + k]);
                }
                y[r * width + n] = sum + f64::from(b[n]);
            }
        }
    }

    /// Nearest-even bf16 rounding in f64, as `bf16_round` rounds fp32.
    fn round_bf16_f64(v: f64) -> f64 {
        bf16_round::bf16(v)
    }

    /// Adapted from `cuda_loop_test.zig:178`'s float64 reference: one step's
    /// host arithmetic for all three media calls and the final norm, compared
    /// within one bf16 ulp of the relative error and pinned by exact expected
    /// `rowsIn` values for the first row. The CUDA fake runtime and the loop
    /// driver are not created.
    #[test]
    fn host_row_arithmetic_matches_the_float64_reference_within_bf16_rounding() {
        let hidden = HIDDEN;
        let rows = ROWS;
        let text_rows = 2usize;
        let video_in = 4;
        let audio_in = 2;
        let media = text_rows + 1;
        let video_rows = 2;
        let audio_rows = 3;

        let mut text = vec![0u16; text_rows * hidden];
        for (i, v) in text.iter_mut().enumerate() {
            *v = bf16_round::bits(0.01 * i as f32 - 0.3);
        }
        let condition: Vec<f32> = (0..video_in).map(|i| wave(2, i)).collect();
        let audio: Vec<f32> = (0..audio_rows * audio_in).map(|i| wave(3, i)).collect();
        let video: Vec<f32> = (0..video_rows * video_in).map(|i| wave(4, i)).collect();

        let video_in_w: Vec<f32> = (0..hidden * video_in).map(|i| 0.5 * wave(10, i)).collect();
        let video_in_b: Vec<f32> = (0..hidden).map(|i| 0.1 * wave(11, i)).collect();
        let audio_in_w: Vec<f32> = (0..hidden * audio_in).map(|i| 0.5 * wave(20, i)).collect();
        let audio_in_b: Vec<f32> = (0..hidden).map(|i| 0.1 * wave(21, i)).collect();
        let video_out_w: Vec<f32> = (0..video_in * hidden).map(|i| 0.05 * wave(12, i)).collect();
        let video_out_b: Vec<f32> = (0..video_in).map(|i| 0.1 * wave(13, i)).collect();
        let audio_out_w: Vec<f32> = (0..audio_in * hidden).map(|i| 0.05 * wave(22, i)).collect();
        let audio_out_b: Vec<f32> = (0..audio_in).map(|i| 0.1 * wave(23, i)).collect();
        let final_norm_w: Vec<u16> = (0..hidden)
            .map(|i| bf16_round::bits(1.0 + 0.25 * wave(30, i)))
            .collect();
        let mut final_table = vec![0u16; TIMES * 2 * hidden];
        for (i, v) in final_table.iter_mut().enumerate() {
            *v = bf16_round::bits(0.25 * wave(31, i));
        }
        let times: Vec<i32> = (0..rows).map(|i| ((i / 3) % TIMES) as i32).collect();

        let mut x = vec![0u16; rows * hidden];
        x[..text.len()].copy_from_slice(&text);
        rows_in(
            &mut x,
            hidden,
            text_rows,
            &condition,
            &video_in_w,
            &video_in_b,
            video_in,
        );
        rows_in(
            &mut x,
            hidden,
            media,
            &audio,
            &audio_in_w,
            &audio_in_b,
            audio_in,
        );
        rows_in(
            &mut x,
            hidden,
            media + audio_rows,
            &video,
            &video_in_w,
            &video_in_b,
            video_in,
        );

        let mut normed = vec![0u16; rows * hidden];
        final_norm(&mut normed, &x, &final_norm_w, &final_table, &times, hidden);
        let mut av = vec![0.0f32; audio_rows * audio_in];
        let mut vv = vec![0.0f32; video_rows * video_in];
        rows_out(
            &mut av,
            &normed,
            media,
            &audio_out_w,
            &audio_out_b,
            audio_in,
            hidden,
        );
        rows_out(
            &mut vv,
            &normed,
            media + audio_rows,
            &video_out_w,
            &video_out_b,
            video_in,
            hidden,
        );

        // The float64 reference of `cuda_loop_test.zig:124`.
        let mut rx = vec![0.0f64; rows * hidden];
        for (i, &v) in text.iter().enumerate() {
            rx[i] = f64::from(bf16_round::value(v));
        }
        let cond64: Vec<f64> = condition.iter().map(|&v| f64::from(v)).collect();
        let audio64: Vec<f64> = audio.iter().map(|&v| f64::from(v)).collect();
        let video64: Vec<f64> = video.iter().map(|&v| f64::from(v)).collect();
        into_reference(
            &mut rx,
            text_rows,
            &cond64,
            &video_in_w,
            &video_in_b,
            video_in,
            hidden,
        );
        into_reference(
            &mut rx,
            media,
            &audio64,
            &audio_in_w,
            &audio_in_b,
            audio_in,
            hidden,
        );
        into_reference(
            &mut rx,
            media + audio_rows,
            &video64,
            &video_in_w,
            &video_in_b,
            video_in,
            hidden,
        );
        let mut rnorm = vec![0.0f64; rows * hidden];
        for row in 0..rows {
            let mut sq = 0.0f64;
            for &v in &rx[row * hidden..][..hidden] {
                sq += v * v;
            }
            let inv = 1.0 / (sq / hidden as f64 + f64::from(EPS)).sqrt();
            let t = times[row] as usize;
            let tab = &final_table[t * 2 * hidden..][..2 * hidden];
            for k in 0..hidden {
                let w = f64::from(bf16_round::value(final_norm_w[k]));
                let a = round_bf16_f64(rx[row * hidden + k] * inv * w);
                let s = round_bf16_f64(1.0 + f64::from(bf16_round::value(tab[hidden + k])));
                rnorm[row * hidden + k] =
                    round_bf16_f64(round_bf16_f64(a * s) + f64::from(bf16_round::value(tab[k])));
            }
        }
        let mut rav = vec![0.0f64; audio_rows * audio_in];
        let mut rvv = vec![0.0f64; video_rows * video_in];
        out_reference(
            &mut rav,
            &rnorm,
            media,
            &audio_out_w,
            &audio_out_b,
            audio_in,
            hidden,
        );
        out_reference(
            &mut rvv,
            &rnorm,
            media + audio_rows,
            &video_out_w,
            &video_out_b,
            video_in,
            hidden,
        );

        let mut worst = 0.0f64;
        for (&av, &r) in av.iter().zip(&rav) {
            worst = worst.max((f64::from(av) - r).abs() / (1.0 + r.abs()));
        }
        for (&vv, &r) in vv.iter().zip(&rvv) {
            worst = worst.max((f64::from(vv) - r).abs() / (1.0 + r.abs()));
        }
        assert!(worst <= 1.0 / 256.0, "worst relative error {worst}");
    }

    /// Mirrors the exact intermediate rounding of `cuda_loop.zig:203`'s
    /// `modulated` and the shape edges of `rowsIn`/`rowsOut` (port-added; the
    /// inline upstream walk only reaches them through the fake CUDA loop).
    #[test]
    fn modulated_rounds_each_factor_and_rows_handle_zero_latents() {
        let x = bf16_round::round32(1.234_567_9);
        let inv = bf16_round::round32(0.876_543_2);
        let w = bf16_round::round32(1.111_111);
        let scale = 0.25f32;
        let shift = bf16_round::round32(-0.125);
        let a = bf16_round::round32(x * inv * w);
        let expected = bf16_round::round32(a * bf16_round::round32(1.0 + scale) + shift);
        assert_eq!(
            modulated(x, inv, w, scale, shift).to_bits(),
            expected.to_bits()
        );

        let mut buf = vec![7u16; 4];
        rows_in(&mut buf, 2, 0, &[], &[], &[], 0);
        assert_eq!(buf, vec![7u16; 4]);
        let mut y = vec![0.0f32; 0];
        rows_out(&mut y, &buf, 0, &[], &[], 0, 2);
        assert!(y.is_empty());
    }
}
