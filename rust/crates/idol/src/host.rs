//! The host's part of an Idol denoiser pass: the schedule, the time
//! modulation, the camera token and its velocity.
//!
//! Port of `zig/src/families/idol/host.zig` (167 lines). fp16 values are kept
//! as bit patterns (`u16`) because stable Rust has no `f16` type.

use crate::config as cfg;
use crate::octree::{f16_bits_to_f32, f32_to_f16_bits};

const H: usize = cfg::HIDDEN;

/// The fp32 vectors and small matrices the host reads each timestep.
///
/// Upstream: `host.zig:8  pub const Host`.
pub struct Host<'a> {
    pub t1: &'a [f32],
    pub t1_b: &'a [f32],
    pub t2: &'a [f32],
    pub t2_b: &'a [f32],
    pub ada: &'a [f32],
    pub ada_b: &'a [f32],
    pub cam1: &'a [f32],
    pub cam1_b: &'a [f32],
    pub cam2: &'a [f32],
    pub cam2_b: &'a [f32],
    pub cam_out: &'a [f32],
    pub cam_out_b: &'a [f32],
    /// Each modulated block's own shift table [6144]: the noise refiner's,
    /// then the joint blocks'.
    pub shifts: [&'a [f32]; cfg::MODULATED],
    /// The output's shift table [2, 1024].
    pub head: &'a [f32],
    pub pos: &'a [f32],
}

/// fp16 rounding of `x` back as fp32, ties to even.
///
/// Upstream: `host.zig:28  pub fn half`.
#[must_use]
pub fn half(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

/// `y[o] = sum over k of x[k] w[o, k] + b[o]` in fp32, `w` stored
/// (outputs, inputs).
///
/// Upstream: `host.zig:33  pub fn project`.
pub fn project(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
    assert!(w.len() == x.len() * y.len() && b.len() == y.len());
    for (row, o) in y.iter_mut().enumerate() {
        let ws = &w[row * x.len()..][..x.len()];
        // eight fp32 lanes as upstream's @Vector(8, f32) accumulator
        let mut acc = [0.0f32; 8];
        let mut k = 0usize;
        while k + 8 <= x.len() {
            for (lane, a) in acc.iter_mut().enumerate() {
                *a += ws[k + lane] * x[k + lane];
            }
            k += 8;
        }
        let mut sum = 0.0f32;
        for a in acc {
            sum += a;
        }
        while k < x.len() {
            sum += ws[k] * x[k];
            k += 1;
        }
        *o = sum + b[row];
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// The sampler's times: `t = s u / (1 + (s - 1) u)` for `u` from 1 to 0 in
/// `steps` (`steps + 1` values), in float64.
///
/// Upstream: `host.zig:56  pub fn schedule`.
pub fn schedule(out: &mut [f64], rescale: f64) {
    let steps = out.len().saturating_sub(1);
    for (i, t) in out.iter_mut().enumerate() {
        let u = 1.0 - i as f64 / steps as f64;
        *t = rescale * u / (1.0 + (rescale - 1.0) * u);
    }
}

/// The modulated blocks' six fp16 vectors each (shift, 1 + scale, gate for
/// attention, then for the MLP).
pub const VECTORS: usize = 6;
/// Each vector as fp16 bit patterns.
pub type Mods = [[[u16; H]; VECTORS]; cfg::MODULATED];

/// t_embedder's output [1024] at model time `t` (1000 times the flow time), in
/// fp32.
///
/// Upstream: `host.zig:69  pub fn timeEmbedding`.
pub fn time_embedding(w: &Host, t: f32, out: &mut [f32; H]) {
    let halfdim = cfg::TIME_DIM / 2;
    let mut freq = [0.0f32; cfg::TIME_DIM];
    let lg = (-(10000.0f64).ln()) as f32;
    for i in 0..halfdim {
        let a = t * (lg * i as f32 / halfdim as f32).exp();
        freq[i] = a.cos();
        freq[halfdim + i] = a.sin();
    }
    let mut mid = [0.0f32; H];
    project(w.t1, w.t1_b, &freq, &mut mid);
    for v in &mut mid {
        *v = silu(*v);
    }
    project(w.t2, w.t2_b, &mid, out);
}

/// Every modulated block's vectors and the output's fp32 shift and scale at
/// model time `t`.
///
/// Upstream: `host.zig:85  pub fn modulation`.
pub fn modulation(w: &Host, t: f32, mods: &mut Mods, head: &mut [[f32; H]; 2]) {
    let mut emb = [0.0f32; H];
    time_embedding(w, t, &mut emb);
    let mut act = [0.0f32; H];
    for (o, &v) in act.iter_mut().zip(emb.iter()) {
        *o = silu(v);
    }
    let mut tmod = [0.0f32; 6 * H];
    project(w.ada, w.ada_b, &act, &mut tmod);
    for v in &mut tmod {
        *v = half(*v);
    }
    for (m, shift) in mods.iter_mut().zip(w.shifts.iter()) {
        for i in 0..6 * H {
            let v = half(tmod[i] + half(shift[i]));
            let part = i / H;
            // the scales (parts 1 and 4) enter as fp16(1 + scale)
            let value = if part == 1 || part == 4 {
                half(1.0 + v)
            } else {
                v
            };
            m[part][i % H] = f32_to_f16_bits(value);
        }
    }
    for (p, row) in head.iter_mut().enumerate() {
        for (i, h) in row.iter_mut().enumerate() {
            *h = w.head[p * H + i] + emb[i];
        }
    }
}

/// The camera token: cam_refiner's MLP of the five camera values, in fp32,
/// then fp16.
///
/// Upstream: `host.zig:107  pub fn cameraToken`.
pub fn camera_token(w: &Host, camera: &[f32; cfg::CAMERA_CHANNELS], out: &mut [u16]) {
    assert!(out.len() >= H);
    let mut mid = [0.0f32; H];
    project(w.cam1, w.cam1_b, camera, &mut mid);
    for v in &mut mid {
        *v = gelu(*v);
    }
    let mut tok = [0.0f32; H];
    project(w.cam2, w.cam2_b, &mid, &mut tok);
    for (o, &v) in out.iter_mut().zip(tok.iter()) {
        *o = f32_to_f16_bits(v);
    }
}

/// The camera velocity from the last joint row: `F.layer_norm` (eps 1e-5),
/// modulated by `head`, then cam_out_layer.
///
/// Upstream: `host.zig:117  pub fn cameraVelocity`.
pub fn camera_velocity(
    w: &Host,
    row: &[u16],
    head: &[[f32; H]; 2],
    out: &mut [f32; cfg::CAMERA_CHANNELS],
) {
    assert!(row.len() >= H);
    let mut x = [0.0f32; H];
    let mut mean = 0.0f32;
    for (o, &v) in x.iter_mut().zip(row.iter()) {
        *o = f16_bits_to_f32(v);
        mean += *o;
    }
    mean /= H as f32;
    let mut q = 0.0f32;
    for &v in &x {
        q += (v - mean) * (v - mean);
    }
    let inv = 1.0 / (q / H as f32 + cfg::DEFAULT_EPS).sqrt();
    // shift is the table's first half, scale its second
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((*v - mean) * inv) * (1.0 + head[1][i]) + head[0][i];
    }
    project(w.cam_out, w.cam_out_b, &x, out);
}

/// The latents' fixed position embedding [8192, 1024] in fp16: sin then cos of
/// each axis at 2^k frequencies.
///
/// Upstream: `host.zig:134  pub fn positions`.
pub fn positions(pos: &[f32], out: &mut [u16]) {
    assert!(pos.len() == cfg::LATENT_ROWS * 3 && out.len() == cfg::LATENT_ROWS * H);
    let fd = H / 3 / 2;
    let max_res = 16;
    let mut freqs = [0.0f32; 170];
    assert!(fd <= freqs.len());
    let rest = fd - max_res;
    for (i, f) in freqs.iter_mut().take(fd).enumerate() {
        let e = if i < max_res {
            i as f32
        } else {
            (i - max_res) as f32 / rest as f32 * max_res as f32
        };
        *f = 2.0f32.powf(e);
    }
    for r in 0..cfg::LATENT_ROWS {
        let o = &mut out[r * H..][..H];
        // outer(x.reshape(-1), freqs) then cat(sin, cos) per value: each axis's
        // fd sines, then its fd cosines
        for a in 0..3 {
            for j in 0..fd {
                let ang = pos[r * 3 + a] * freqs[j] * 2.0 * std::f32::consts::PI;
                o[a * 2 * fd + j] = f32_to_f16_bits(ang.sin());
                o[a * 2 * fd + fd + j] = f32_to_f16_bits(ang.cos());
            }
        }
        for v in &mut o[6 * fd..] {
            *v = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors host.zig:156: the schedule runs from 1 to 0, denser at high
    /// noise for rescale 3.
    #[test]
    fn the_schedule_runs_from_1_to_0_denser_at_high_noise_for_rescale_3() {
        let mut t = [0.0f64; 51];
        schedule(&mut t, 3.0);
        assert_eq!(1.0, t[0]);
        assert_eq!(0.0, t[50]);
        assert!((t[25] - 0.75).abs() < 1e-12);
    }

    /// Mirrors host.zig:164: fp16 rounding is to nearest, ties to even.
    #[test]
    fn fp16_rounding_is_to_nearest_ties_to_even() {
        assert_eq!(1.0f32, half(1.0 + 1.0 / 4096.0));
        assert_eq!(1.0 + 1.0 / 512.0, half(1.0 + 3.0 / 2048.0));
    }
}
