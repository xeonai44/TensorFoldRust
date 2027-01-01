//! Ling KDA mixer: k3_kda job (conv, gates, delta, RMS). D=128, 4 taps; host
//! formula plus GPU check.
//!
//! Port of `zig/src/families/ling/kda.zig` (490 lines) and its exact-pool
//! host walk (`kda_exact_pool_test.zig`, 93 lines). The fixture bytes are
//! copied byte-identically from upstream. The serial `mix`, `mix_state` and
//! `mix_f64` formulas and the pool entry point `mix_state_on_pool` (over the
//! port's sequential worker pool) are complete.

pub const DIM: usize = 128;
pub const TAPS: usize = 4;
/// Stack conv window in mixAs. Tiny is 16 heads x 128 = 2048. Wider Lings need
/// a heap window.
pub const MAX_WIDTH: u32 = 2048;
pub const DUMP_H16_R2: &[u8] = include_bytes!("../fixtures/kda_tiny_h16_r2.bin");
pub const DUMP_H16_R4: &[u8] = include_bytes!("../fixtures/kda_tiny_h16_r4.bin");
const Q_SCALE: f32 = 0.088_388_346; // 1/sqrt(128), rounded to f32 as upstream's @floatCast

/// Why the mixer refused (`kda.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    KdaWidthTooWide,
    KdaHistoryShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::KdaWidthTooWide => "KdaWidthTooWide",
            Error::KdaHistoryShape => "KdaHistoryShape",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub heads: u32,
    pub lower_bound: f32,
    pub eps: f32,
    pub stored_rate: bool,
}

impl Shape {
    /// The shape fields from a config.
    ///
    /// Upstream: `kda.zig:20  pub fn of`.
    #[must_use]
    pub fn of(c: &crate::config::Config) -> Shape {
        Shape::new(c.kda_heads, c.lower_bound, c.eps)
    }

    #[must_use]
    pub fn new(heads: u32, lower_bound: f32, eps: f32) -> Shape {
        Shape {
            heads,
            lower_bound,
            eps,
            stored_rate: false,
        }
    }

    #[must_use]
    pub fn width(self) -> u32 {
        self.heads * DIM as u32
    }
}

fn sig_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn sig_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Same round-trip as Metal `float(bfloat(x))` / `k3_kda`'s conv and delta
/// output.
///
/// Upstream: `kda.zig:44  fn roundBf16`.
#[must_use]
pub fn round_bf16(v: f32) -> f32 {
    let bits: u32 = v.to_bits();
    let h: u16 = ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
    f32::from_bits((u32::from(h)) << 16)
}

fn maybe_round_f32(v: f32, to_bf16: bool) -> f32 {
    if to_bf16 { round_bf16(v) } else { v }
}

#[allow(clippy::too_many_arguments)]
fn mix_f32_range(
    to_bf16: bool,
    y: &mut [f32],
    s_state: &mut [f32],
    proj: &[f32],
    fgate: &[f32],
    braw: &[f32],
    g2: &[f32],
    conv_q: &[f32],
    conv_k: &[f32],
    conv_v: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm: &[f32],
    shape: Shape,
    rows: u32,
    windows: &mut [[f32; 3]],
    h_lo: usize,
    h_hi: usize,
) {
    let w = shape.width() as usize;
    let scale: f32 = Q_SCALE;
    let lower: f32 = shape.lower_bound;
    let eps: f32 = shape.eps;

    for r in 0..rows as usize {
        for h in h_lo..h_hi {
            let mut q = [0f32; DIM];
            let mut k = [0f32; DIM];
            let mut v = [0f32; DIM];
            let mut a = [0f32; DIM];
            let rate = if shape.stored_rate {
                a_log[h]
            } else {
                a_log[h].exp()
            };
            for d in 0..DIM {
                let ch_base = h * DIM + d;
                for (part, slot, cw) in [(0usize, 0usize, conv_q), (1, 1, conv_k), (2, 2, conv_v)] {
                    let ch = part * w + ch_base;
                    let x = proj[r * 3 * w + ch];
                    let win = windows[ch];
                    let acc = win[0] * cw[ch_base * TAPS]
                        + win[1] * cw[ch_base * TAPS + 1]
                        + win[2] * cw[ch_base * TAPS + 2]
                        + x * cw[ch_base * TAPS + 3];
                    let value = maybe_round_f32(acc * sig_f32(acc), to_bf16);
                    match slot {
                        0 => q[d] = value,
                        1 => k[d] = value,
                        _ => v[d] = value,
                    }
                    windows[ch] = [win[1], win[2], x];
                }
                let g = fgate[r * w + ch_base] + dt_bias[ch_base];
                a[d] = (lower * sig_f32(rate * g)).exp();
            }
            let beta = sig_f32(braw[r * shape.heads as usize + h]);
            let mut ss_q: f32 = 0.0;
            let mut ss_k: f32 = 0.0;
            for d in 0..DIM {
                ss_q += q[d] * q[d];
                ss_k += k[d] * k[d];
            }
            let rq = (ss_q + 1e-6).sqrt();
            let rk = (ss_k + 1e-6).sqrt();
            for d in 0..DIM {
                q[d] = q[d] / rq * scale;
                k[d] /= rk;
            }
            let sh = &mut s_state[h * DIM * DIM..][..DIM * DIM];
            let mut o = [0f32; DIM];
            for j in 0..DIM {
                let mut p: f32 = 0.0;
                for i in 0..DIM {
                    p += sh[j * DIM + i] * a[i] * k[i];
                }
                let u = (v[j] - p) * beta;
                for i in 0..DIM {
                    sh[j * DIM + i] = sh[j * DIM + i] * a[i] + k[i] * u;
                }
                let mut acc: f32 = 0.0;
                for i in 0..DIM {
                    acc += sh[j * DIM + i] * q[i];
                }
                o[j] = maybe_round_f32(acc, to_bf16);
            }
            let mut var_o: f32 = 0.0;
            for &v_o in &o {
                var_o += v_o * v_o;
            }
            let rstd = 1.0 / (var_o / DIM as f32 + eps).sqrt();
            for v_i in 0..DIM {
                let g2v = sig_f32(g2[r * w + h * DIM + v_i]);
                y[r * w + h * DIM + v_i] =
                    maybe_round_f32(o[v_i] * rstd * o_norm[v_i] * g2v, to_bf16);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mix_f64_range(
    y: &mut [f64],
    s_state: &mut [f64],
    proj: &[f32],
    fgate: &[f32],
    braw: &[f32],
    g2: &[f32],
    conv_q: &[f32],
    conv_k: &[f32],
    conv_v: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm: &[f32],
    shape: Shape,
    rows: u32,
    windows: &mut [[f64; 3]],
) {
    let w = shape.width() as usize;
    let scale: f64 = 1.0 / (DIM as f64).sqrt();
    let lower: f64 = f64::from(shape.lower_bound);
    let eps: f64 = f64::from(shape.eps);

    for r in 0..rows as usize {
        for h in 0..shape.heads as usize {
            let mut q = [0f64; DIM];
            let mut k = [0f64; DIM];
            let mut v = [0f64; DIM];
            let mut a = [0f64; DIM];
            let rate: f64 = if shape.stored_rate {
                f64::from(a_log[h])
            } else {
                f64::from(a_log[h]).exp()
            };
            for d in 0..DIM {
                let ch_base = h * DIM + d;
                for (part, slot, cw) in [(0usize, 0usize, conv_q), (1, 1, conv_k), (2, 2, conv_v)] {
                    let ch = part * w + ch_base;
                    let x = f64::from(proj[r * 3 * w + ch]);
                    let win = windows[ch];
                    let acc = win[0] * f64::from(cw[ch_base * TAPS])
                        + win[1] * f64::from(cw[ch_base * TAPS + 1])
                        + win[2] * f64::from(cw[ch_base * TAPS + 2])
                        + x * f64::from(cw[ch_base * TAPS + 3]);
                    let value = acc * sig_f64(acc);
                    match slot {
                        0 => q[d] = value,
                        1 => k[d] = value,
                        _ => v[d] = value,
                    }
                    windows[ch] = [win[1], win[2], x];
                }
                let g = f64::from(fgate[r * w + ch_base]) + f64::from(dt_bias[ch_base]);
                a[d] = (lower * sig_f64(rate * g)).exp();
            }
            let beta = sig_f64(f64::from(braw[r * shape.heads as usize + h]));
            let mut ss_q: f64 = 0.0;
            let mut ss_k: f64 = 0.0;
            for d in 0..DIM {
                ss_q += q[d] * q[d];
                ss_k += k[d] * k[d];
            }
            let rq = (ss_q + 1e-6).sqrt();
            let rk = (ss_k + 1e-6).sqrt();
            for d in 0..DIM {
                q[d] = q[d] / rq * scale;
                k[d] /= rk;
            }
            let sh = &mut s_state[h * DIM * DIM..][..DIM * DIM];
            let mut o = [0f64; DIM];
            for j in 0..DIM {
                let mut p: f64 = 0.0;
                for i in 0..DIM {
                    p += sh[j * DIM + i] * a[i] * k[i];
                }
                let u = (v[j] - p) * beta;
                for i in 0..DIM {
                    sh[j * DIM + i] = sh[j * DIM + i] * a[i] + k[i] * u;
                }
                let mut acc: f64 = 0.0;
                for i in 0..DIM {
                    acc += sh[j * DIM + i] * q[i];
                }
                o[j] = acc;
            }
            let mut var_o: f64 = 0.0;
            for &v_o in &o {
                var_o += v_o * v_o;
            }
            let rstd = 1.0 / (var_o / DIM as f64 + eps).sqrt();
            for v_i in 0..DIM {
                let g2v = sig_f64(f64::from(g2[r * w + h * DIM + v_i]));
                y[r * w + h * DIM + v_i] = o[v_i] * rstd * f64::from(o_norm[v_i]) * g2v;
            }
        }
    }
}

/// One stream of `rows` through one KDA layer, f32 with the kernel's bf16
/// rounds. `proj` is q|k|v at 3W.
///
/// Upstream: `kda.zig:187  pub fn mix`.
///
/// # Errors
/// [`Error::KdaWidthTooWide`] over 2048 wide.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    y: &mut [f32],
    s_state: &mut [f32],
    proj: &[f32],
    fgate: &[f32],
    braw: &[f32],
    g2: &[f32],
    conv_q: &[f32],
    conv_k: &[f32],
    conv_v: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm: &[f32],
    shape: Shape,
    rows: u32,
) -> Result<(), Error> {
    if shape.width() > MAX_WIDTH {
        return Err(Error::KdaWidthTooWide);
    }
    let mut windows = vec![[0f32; 3]; 3 * shape.width() as usize];
    mix_f32_range(
        true,
        y,
        s_state,
        proj,
        fgate,
        braw,
        g2,
        conv_q,
        conv_k,
        conv_v,
        a_log,
        dt_bias,
        o_norm,
        shape,
        rows,
        &mut windows,
        0,
        shape.heads as usize,
    );
    Ok(())
}

/// Incremental KDA carries the exact three preceding projections beside its
/// recurrent matrix.
///
/// Upstream: `kda.zig:210  pub fn mixState`.
///
/// # Errors
/// [`Error::KdaWidthTooWide`] over 2048 wide or
/// [`Error::KdaHistoryShape`] for a history not `3 * width`.
#[allow(clippy::too_many_arguments)]
pub fn mix_state(
    y: &mut [f32],
    s_state: &mut [f32],
    proj: &[f32],
    fgate: &[f32],
    braw: &[f32],
    g2: &[f32],
    conv_q: &[f32],
    conv_k: &[f32],
    conv_v: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm: &[f32],
    shape: Shape,
    rows: u32,
    history: &mut [[f32; 3]],
) -> Result<(), Error> {
    if shape.width() > MAX_WIDTH {
        return Err(Error::KdaWidthTooWide);
    }
    if history.len() != 3 * shape.width() as usize {
        return Err(Error::KdaHistoryShape);
    }
    mix_f32_range(
        true,
        y,
        s_state,
        proj,
        fgate,
        braw,
        g2,
        conv_q,
        conv_k,
        conv_v,
        a_log,
        dt_bias,
        o_norm,
        shape,
        rows,
        history,
        0,
        shape.heads as usize,
    );
    Ok(())
}

/// Incremental KDA parallelized across independent heads through the GGUF
/// worker pool; byte-equal to [`mix_state`]. Upstream dispatches one head per
/// pool claim (`kda.zig:178  mixStateOnPool`); this port's pool runs each job
/// on the caller in the same head order, so the bytes match exactly.
///
/// Upstream: `kda.zig:178  pub fn mixStateOnPool`.
///
/// # Errors
/// [`Error::KdaWidthTooWide`] over 2048 wide or
/// [`Error::KdaHistoryShape`] for a history not `3 * width`.
#[allow(clippy::too_many_arguments)]
pub fn mix_state_on_pool(
    pool: &crate::cpu_gguf_pool::Pool,
    y: &mut [f32],
    s_state: &mut [f32],
    proj: &[f32],
    fgate: &[f32],
    braw: &[f32],
    g2: &[f32],
    conv_q: &[f32],
    conv_k: &[f32],
    conv_v: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm: &[f32],
    shape: Shape,
    rows: u32,
    history: &mut [[f32; 3]],
) -> Result<(), Error> {
    if shape.width() > MAX_WIDTH {
        return Err(Error::KdaWidthTooWide);
    }
    if history.len() != 3 * shape.width() as usize {
        return Err(Error::KdaHistoryShape);
    }
    pool.run_heads(
        &mut (),
        |_, h_lo, h_hi| {
            mix_f32_range(
                true, y, s_state, proj, fgate, braw, g2, conv_q, conv_k, conv_v, a_log, dt_bias,
                o_norm, shape, rows, history, h_lo, h_hi,
            );
        },
        shape.heads as usize,
        1,
    );
    Ok(())
}

/// Same mixer in float64, no extra rounding: oracle/kda_inner.py (copy of
/// Model.kda, r = identity).
///
/// Upstream: `kda.zig:249  pub fn mixF64`.
///
/// # Errors
/// [`Error::KdaWidthTooWide`] over 2048 wide.
#[allow(clippy::too_many_arguments)]
pub fn mix_f64(
    y: &mut [f64],
    s_state: &mut [f64],
    proj: &[f32],
    fgate: &[f32],
    braw: &[f32],
    g2: &[f32],
    conv_q: &[f32],
    conv_k: &[f32],
    conv_v: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm: &[f32],
    shape: Shape,
    rows: u32,
) -> Result<(), Error> {
    if shape.width() > MAX_WIDTH {
        return Err(Error::KdaWidthTooWide);
    }
    let mut windows = vec![[0f64; 3]; 3 * shape.width() as usize];
    mix_f64_range(
        y,
        s_state,
        proj,
        fgate,
        braw,
        g2,
        conv_q,
        conv_k,
        conv_v,
        a_log,
        dt_bias,
        o_norm,
        shape,
        rows,
        &mut windows,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors kda.zig:295.
    #[test]
    fn a_zero_stream_stays_zero_empty_proj_and_gates_give_y_0() {
        let s = Shape::new(1, -5.0, 1e-6);
        let mut y = [0f32; DIM];
        let mut state = [0f32; DIM * DIM];
        let z3 = [0f32; 3 * DIM];
        let z1 = [0f32; DIM];
        let braw = [0f32; 1];
        let mut conv = [0f32; DIM * TAPS];
        let a = [0f32; 1];
        let on = [1f32; DIM];
        mix(
            &mut y, &mut state, &z3, &z1, &braw, &z1, &conv, &conv, &conv, &a, &z1, &on, s, 1,
        )
        .unwrap();
        assert!(y.iter().all(|&v| v == 0.0));
        let _ = &mut conv;
    }

    /// Mirrors kda.zig:309.
    #[test]
    fn mix_refuses_width_over_2048_so_releasefast_cannot_overrun_the_stack_window() {
        let s = Shape::new(17, -5.0, 1e-6);
        assert!(s.width() > MAX_WIDTH);
        assert_eq!(
            mix(
                &mut [],
                &mut [],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                s,
                1
            ),
            Err(Error::KdaWidthTooWide)
        );
        assert_eq!(
            mix_f64(
                &mut [],
                &mut [],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                s,
                1
            ),
            Err(Error::KdaWidthTooWide)
        );
    }

    fn take_u32(b: &[u8], off: &mut usize) -> u32 {
        let v = u32::from_le_bytes(b[*off..][..4].try_into().unwrap());
        *off += 4;
        v
    }

    fn take_f32(b: &[u8], off: &mut usize) -> f32 {
        f32::from_bits(take_u32(b, off))
    }

    fn take_f32s(b: &[u8], off: &mut usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        for v in &mut out {
            *v = take_f32(b, off);
        }
        out
    }

    fn check_oracle(bytes: &[u8]) {
        assert_eq!(&bytes[0..8], b"TFLINGK1");
        let mut off: usize = 8;
        let heads = take_u32(bytes, &mut off);
        let rows = take_u32(bytes, &mut off);
        let d = take_u32(bytes, &mut off) as usize;
        let tp = take_u32(bytes, &mut off) as usize;
        assert_eq!(DIM, d);
        assert_eq!(TAPS, tp);
        let lower = take_f32(bytes, &mut off);
        let eps = take_f32(bytes, &mut off);
        off += 8; // seed, unused at check time
        let s = Shape::new(heads, lower, eps);
        let w = s.width() as usize;
        let h = heads as usize;
        let proj = take_f32s(bytes, &mut off, rows as usize * 3 * w);
        let fgate = take_f32s(bytes, &mut off, rows as usize * w);
        let braw = take_f32s(bytes, &mut off, rows as usize * h);
        let g2 = take_f32s(bytes, &mut off, rows as usize * w);
        let conv_q = take_f32s(bytes, &mut off, w * TAPS);
        let conv_k = take_f32s(bytes, &mut off, w * TAPS);
        let conv_v = take_f32s(bytes, &mut off, w * TAPS);
        let a_log = take_f32s(bytes, &mut off, h);
        let dt_bias = take_f32s(bytes, &mut off, w);
        let o_norm = take_f32s(bytes, &mut off, DIM);
        let want_n = rows as usize * w;
        let mut want = vec![0f64; want_n];
        for v in &mut want {
            let lo = u64::from_le_bytes(bytes[off..][..8].try_into().unwrap());
            *v = f64::from_bits(lo);
            off += 8;
        }
        assert_eq!(bytes.len(), off);

        let mut got64 = vec![0f64; want_n];
        let mut s64 = vec![0f64; h * DIM * DIM];
        mix_f64(
            &mut got64, &mut s64, &proj, &fgate, &braw, &g2, &conv_q, &conv_k, &conv_v, &a_log,
            &dt_bias, &o_norm, s, rows,
        )
        .unwrap();
        let worst64 = want
            .iter()
            .zip(&got64)
            .map(|(w, g)| (w - g).abs())
            .fold(0.0f64, f64::max);
        assert!(worst64 < 1e-8, "mixF64 worst abs {worst64:e}");

        let mut got_math = vec![0f32; want_n];
        let mut s_math = vec![0f32; h * DIM * DIM];
        let mut windows_math = vec![[0f32; 3]; 3 * w];
        mix_f32_range(
            false,
            &mut got_math,
            &mut s_math,
            &proj,
            &fgate,
            &braw,
            &g2,
            &conv_q,
            &conv_k,
            &conv_v,
            &a_log,
            &dt_bias,
            &o_norm,
            s,
            rows,
            &mut windows_math,
            0,
            s.heads as usize,
        );
        let k = 16i32;
        let ratio = mix_math_ratio(&want, &got_math, w, rows, k);
        assert!(ratio <= 0.5, "mixAs f32 no-bf16 ratio {ratio}");

        let mut got32 = vec![0f32; want_n];
        let mut s32 = vec![0f32; h * DIM * DIM];
        mix(
            &mut got32, &mut s32, &proj, &fgate, &braw, &g2, &conv_q, &conv_k, &conv_v, &a_log,
            &dt_bias, &o_norm, s, rows,
        )
        .unwrap();
        let rates: Vec<f32> = a_log.iter().map(|&v| v.exp()).collect();
        let mut stored_y = vec![0f32; want_n];
        let mut stored_s = vec![0f32; h * DIM * DIM];
        let mut rate_shape = s;
        rate_shape.stored_rate = true;
        mix(
            &mut stored_y,
            &mut stored_s,
            &proj,
            &fgate,
            &braw,
            &g2,
            &conv_q,
            &conv_k,
            &conv_v,
            &rates,
            &dt_bias,
            &o_norm,
            rate_shape,
            rows,
        )
        .unwrap();
        assert_eq!(
            got32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            stored_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            s32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            stored_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    fn mix_math_ratio(want: &[f64], got: &[f32], w: usize, rows: u32, k: i32) -> f64 {
        let u = 2f64.powi(-k);
        let mut worst: f64 = 0.0;
        for r in 0..rows as usize {
            let lo = r * w;
            let rowmax = want[lo..lo + w]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f64, f64::max);
            for (&y, &g) in want[lo..lo + w].iter().zip(&got[lo..lo + w]) {
                let err = (y - f64::from(g)).abs();
                let tol = y.abs() * u + rowmax * u;
                if tol == 0.0 {
                    if err != 0.0 {
                        worst = f64::INFINITY;
                    }
                } else {
                    worst = worst.max(err / tol);
                }
            }
        }
        worst
    }

    /// Mirrors kda.zig:455.
    #[test]
    fn roundbf16_ties_to_even_subnormals_inf_and_nan() {
        let cases: [(u32, u32); 19] = [
            (0x00000000, 0x00000000),
            (0x80000000, 0x80000000),
            (0x3f800000, 0x3f800000),
            (0xbf800000, 0xbf800000),
            (0x3f808000, 0x3f800000),
            (0x3f807fff, 0x3f800000),
            (0x3f808001, 0x3f810000),
            (0x3f818000, 0x3f820000),
            (0x3f817fff, 0x3f810000),
            (0x3f818001, 0x3f820000),
            (0x00000001, 0x00000000),
            (0x00008000, 0x00000000),
            (0x00008001, 0x00010000),
            (0x7f7f0000, 0x7f7f0000),
            (0x7f7fffff, 0x7f800000),
            (0x7f800000, 0x7f800000),
            (0xff800000, 0xff800000),
            (0x7fc00000, 0x7fc00000),
            (0xffc00000, 0xffc00000),
        ];
        for (src, want) in cases {
            let got = round_bf16(f32::from_bits(src)).to_bits();
            assert_eq!(want, got, "src {src:#x}");
        }
    }

    /// Mirrors kda.zig:484.
    #[test]
    fn mixf64_matches_oracle_kda_inner_py_on_tiny_16_heads_x_2_rows() {
        check_oracle(DUMP_H16_R2);
    }

    /// Mirrors kda.zig:488.
    #[test]
    fn mixf64_matches_oracle_kda_inner_py_on_tiny_16_heads_x_4_rows() {
        check_oracle(DUMP_H16_R4);
    }
    /// Mirrors `kda_exact_pool_test.zig:88` "exact KDA pools preserve output
    /// state and history with uneven head counts" over `checkPoolHeads` (:11).
    #[test]
    fn exact_kda_pools_preserve_output_state_and_history_with_uneven_head_counts() {
        use crate::cpu_gguf_pool::Pool;

        fn check_pool_heads(heads: u32) {
            let s = Shape::new(heads, -5.0, 1e-6);
            let w = s.width() as usize;
            let max_rows: usize = 4;
            let mut proj = vec![0f32; max_rows * 3 * w];
            let mut fgate = vec![0f32; max_rows * w];
            let mut braw = vec![0f32; max_rows * s.heads as usize];
            let mut g2 = vec![0f32; max_rows * w];
            let mut cq = vec![0f32; w * TAPS];
            let mut ck = vec![0f32; w * TAPS];
            let mut cv = vec![0f32; w * TAPS];
            let a_log: [f32; 16] = std::array::from_fn(|i| 0.5 + i as f32 / 20.0);
            let mut dt = vec![0f32; w];
            let mut on = [0f32; DIM];
            fn pat(v: &mut [f32], m: i32, half: i32, den: f32) {
                for (i, x) in v.iter_mut().enumerate() {
                    *x = ((i as i32 % m) - half) as f32 / den;
                }
            }
            pat(&mut proj, 29, 14, 19.0);
            pat(&mut fgate, 23, 11, 17.0);
            pat(&mut braw, 17, 8, 13.0);
            pat(&mut g2, 19, 9, 11.0);
            pat(&mut cq, 13, 6, 21.0);
            pat(&mut ck, 15, 7, 23.0);
            pat(&mut cv, 11, 5, 17.0);
            pat(&mut dt, 7, 3, 10.0);
            for (i, x) in on.iter_mut().enumerate() {
                *x = 0.75 + (i % 9) as f32 / 16.0;
            }
            let mut init_s = vec![0f32; s.heads as usize * DIM * DIM];
            pat(&mut init_s, 31, 15, 64.0);
            let mut init_hist = vec![[0f32; 3]; 3 * w];
            for (i, h) in init_hist.iter_mut().enumerate() {
                let g = |off: usize| (((i + off) as i32 % 13) - 6) as f32 / 15.0;
                h[0] = g(0);
                h[1] = g(3);
                h[2] = g(7);
            }
            for rows in [1u32, 4] {
                let mut want_y = vec![0f32; rows as usize * w];
                let mut want_s = init_s.clone();
                let mut want_hist = init_hist.clone();
                mix_state(
                    &mut want_y,
                    &mut want_s,
                    &proj[..rows as usize * 3 * w],
                    &fgate[..rows as usize * w],
                    &braw[..rows as usize * s.heads as usize],
                    &g2[..rows as usize * w],
                    &cq,
                    &ck,
                    &cv,
                    &a_log[..s.heads as usize],
                    &dt,
                    &on,
                    s,
                    rows,
                    &mut want_hist,
                )
                .unwrap();
                for threads in [2usize, 3, 4, 8] {
                    let pool = Pool::create(threads).unwrap();
                    let mut got_y = vec![f32::NAN; rows as usize * w];
                    let mut got_s = init_s.clone();
                    let mut got_hist = init_hist.clone();
                    mix_state_on_pool(
                        &pool,
                        &mut got_y,
                        &mut got_s,
                        &proj[..rows as usize * 3 * w],
                        &fgate[..rows as usize * w],
                        &braw[..rows as usize * s.heads as usize],
                        &g2[..rows as usize * w],
                        &cq,
                        &ck,
                        &cv,
                        &a_log[..s.heads as usize],
                        &dt,
                        &on,
                        s,
                        rows,
                        &mut got_hist,
                    )
                    .unwrap();
                    assert_eq!(
                        want_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "heads {heads} rows {rows} threads {threads} y"
                    );
                    assert_eq!(
                        want_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "heads {heads} rows {rows} threads {threads} state"
                    );
                    assert_eq!(
                        want_hist
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        got_hist
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "heads {heads} rows {rows} threads {threads} history"
                    );
                }
            }
        }

        for heads in [5u32, 16] {
            check_pool_heads(heads);
        }
    }
}
