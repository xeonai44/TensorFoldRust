//! Ling MLA mixer after the linears: unabsorbed python-style
//! (ling_forward.py mla), plus RoPE helpers.
//!
//! Port of `zig/src/families/ling/mla.zig` (276 lines), its three embedded host
//! tests, and the pure RoPE tests of `mla_rope_test.zig` (lines 1-68).

use tensorfold_core::bf16_round;

use crate::config::Config;

pub const LAT: u32 = 512;
pub const ROPE_DIM: u32 = 64;
pub const NOPE: u32 = 128;
pub const VD: u32 = 128;
pub const KEY: u32 = LAT + ROPE_DIM;
pub const QD: u32 = NOPE + ROPE_DIM;
pub const NFREQ: u32 = ROPE_DIM / 2;
pub const THETA_TINY: f64 = 6_000_000.0;
pub const EPS_TINY: f32 = 1e-6;

/// Upstream: `mla.zig:15  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub heads: u32,
    pub eps: f32,
    pub theta: f64,
}

impl Shape {
    /// Upstream: `mla.zig:20  Shape.of`.
    #[must_use]
    pub fn of(c: &Config) -> Shape {
        Shape {
            heads: c.mla_heads,
            eps: c.eps,
            theta: c.rope_theta,
        }
    }

    /// Upstream: `mla.zig:24  Shape.scale`.
    #[must_use]
    pub fn scale(self) -> f64 {
        let _ = self;
        1.0 / f64::from(QD).sqrt()
    }

    /// Upstream: `mla.zig:29  Shape.outWidth`.
    #[must_use]
    pub fn out_width(self) -> u32 {
        self.heads * VD
    }
}

/// `1 / theta ** (arange(0, rope, 2) / rope)`: frequency i is 2i / 64.
///
/// Upstream: `mla.zig:34  pub fn invFreq`.
#[must_use]
pub fn inv_freq(theta: f64, i: usize) -> f64 {
    1.0 / theta.powf((2 * i) as f64 / f64::from(ROPE_DIM))
}

/// One 64-vector at absolute pos: even/odd pairs, then
/// `cat(a*c-b*s, b*c+a*s)`. `out` and `z` are `rope_dim` long.
///
/// Upstream: `mla.zig:39  pub fn rotate`.
pub fn rotate(out: &mut [f64], z: &[f64], pos: u32, theta: f64) {
    assert_eq!(out.len(), ROPE_DIM as usize);
    assert_eq!(z.len(), ROPE_DIM as usize);
    for i in 0..NFREQ as usize {
        let ang = f64::from(pos) * inv_freq(theta, i);
        let c = ang.cos();
        let s = ang.sin();
        let a = z[2 * i];
        let b = z[2 * i + 1];
        out[i] = a * c - b * s;
        out[NFREQ as usize + i] = b * c + a * s;
    }
}

/// T rows of 64 at `pos0 + t`, the chunk/resume case. `out` and `z` are
/// `T * rope_dim`.
///
/// Upstream: `mla.zig:53  pub fn rotateRows`.
pub fn rotate_rows(out: &mut [f64], z: &[f64], rows: u32, pos0: u32, theta: f64) {
    let r = rows as usize;
    assert_eq!(out.len(), r * ROPE_DIM as usize);
    assert_eq!(z.len(), r * ROPE_DIM as usize);
    for t in 0..r {
        let lo = t * ROPE_DIM as usize;
        let (before, rest) = out.split_at_mut(lo);
        let _ = before;
        rotate(
            &mut rest[..ROPE_DIM as usize],
            &z[lo..lo + ROPE_DIM as usize],
            pos0 + t as u32,
            theta,
        );
    }
}

/// (T, H) to (T, H*128): each head gate repeated across the value columns.
///
/// Upstream: `mla.zig:63  pub fn expandGate`.
pub fn expand_gate(out: &mut [u16], g: &[u16], rows: u32, heads: u32) {
    assert_eq!(g.len(), rows as usize * heads as usize);
    assert_eq!(
        out.len(),
        rows as usize * heads as usize * VD as usize
    );
    for t in 0..rows as usize {
        for h in 0..heads as usize {
            let v = g[t * heads as usize + h];
            let lo = (t * heads as usize + h) * VD as usize;
            for d in 0..VD as usize {
                out[lo + d] = v;
            }
        }
    }
}

fn r64(round: bool, v: f64) -> f64 {
    if !round {
        return v;
    }
    bf16_round::bf16(v)
}

fn sig(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[allow(clippy::too_many_arguments)]
fn mix_as(
    round: bool,
    y: &mut [f64],
    q: &[f32],
    kv: &[f32],
    w_rms: &[f32],
    kvb: &[f32],
    g: &[f32],
    s: Shape,
    rows: u32,
    pos0: u32,
) {
    let heads = s.heads as usize;
    let t_n = rows as usize;
    let lat = LAT as usize;
    let rope_dim = ROPE_DIM as usize;
    let nope = NOPE as usize;
    let vd = VD as usize;
    let key = KEY as usize;
    let qd = QD as usize;
    let nfreq = NFREQ as usize;
    assert_eq!(y.len(), t_n * heads * vd);
    assert_eq!(q.len(), t_n * heads * qd);
    assert_eq!(kv.len(), t_n * key);
    assert_eq!(w_rms.len(), lat);
    assert_eq!(kvb.len(), heads * (nope + vd) * lat);
    assert_eq!(g.len(), t_n * heads);

    let mut lat_t = vec![0f64; t_n * lat];
    let mut krope = vec![0f64; t_n * rope_dim];
    let mut qrope = vec![0f64; t_n * heads * rope_dim];
    let mut k_nope = vec![0f64; t_n * heads * nope];
    let mut v = vec![0f64; t_n * heads * vd];

    let eps = f64::from(s.eps);
    let mut z = [0f64; ROPE_DIM as usize];
    let mut out = [0f64; ROPE_DIM as usize];
    for t in 0..t_n {
        let mut ss: f64 = 0.0;
        for i in 0..lat {
            let x = f64::from(kv[t * key + i]);
            ss += x * x;
        }
        let rstd = 1.0 / (ss / f64::from(LAT) + eps).sqrt();
        for i in 0..lat {
            let yn = f64::from(kv[t * key + i]) * rstd;
            lat_t[t * lat + i] = r64(round, r64(round, yn) * f64::from(w_rms[i]));
        }
        for i in 0..rope_dim {
            z[i] = f64::from(kv[t * key + lat + i]);
        }
        rotate(&mut out, &z, pos0 + t as u32, s.theta);
        for i in 0..rope_dim {
            krope[t * rope_dim + i] = r64(round, out[i]);
        }
        for h in 0..heads {
            for i in 0..rope_dim {
                z[i] = f64::from(q[(t * heads + h) * qd + nope + i]);
            }
            rotate(&mut out, &z, pos0 + t as u32, s.theta);
            for i in 0..rope_dim {
                qrope[(t * heads + h) * rope_dim + i] = r64(round, out[i]);
            }
        }
    }

    for h in 0..heads {
        for t in 0..t_n {
            for d in 0..nope {
                let mut acc: f64 = 0.0;
                let w0 = (h * (nope + vd) + d) * lat;
                for c in 0..lat {
                    acc += lat_t[t * lat + c] * f64::from(kvb[w0 + c]);
                }
                k_nope[(t * heads + h) * nope + d] = r64(round, acc);
            }
            for d in 0..vd {
                let mut acc: f64 = 0.0;
                let w0 = (h * (nope + vd) + nope + d) * lat;
                for c in 0..lat {
                    acc += lat_t[t * lat + c] * f64::from(kvb[w0 + c]);
                }
                v[(t * heads + h) * vd + d] = r64(round, acc);
            }
        }
    }

    let sc = s.scale();
    let mut scores = vec![0f64; heads * t_n * t_n];
    for h in 0..heads {
        for t in 0..t_n {
            for k in 0..t_n {
                if k > t {
                    scores[(h * t_n + t) * t_n + k] = f64::NEG_INFINITY;
                    continue;
                }
                let mut p: f64 = 0.0;
                let qb = (t * heads + h) * qd;
                let kb = (k * heads + h) * nope;
                for d in 0..nope {
                    p += f64::from(q[qb + d]) * k_nope[kb + d];
                }
                let qr = (t * heads + h) * rope_dim;
                for d in 0..rope_dim {
                    p += qrope[qr + d] * krope[k * rope_dim + d];
                }
                scores[(h * t_n + t) * t_n + k] = p * sc;
            }
        }
    }

    for h in 0..heads {
        for t in 0..t_n {
            let row_start = (h * t_n + t) * t_n;
            let mut m: f64 = f64::NEG_INFINITY;
            for k in 0..t + 1 {
                m = m.max(scores[row_start + k]);
            }
            let mut den: f64 = 0.0;
            for k in 0..t + 1 {
                scores[row_start + k] = (scores[row_start + k] - m).exp();
                den += scores[row_start + k];
            }
            for k in 0..t + 1 {
                scores[row_start + k] /= den;
            }
            let mut o = [0f64; VD as usize];
            for k in 0..t + 1 {
                let a = scores[row_start + k];
                let vb = (k * heads + h) * vd;
                for d in 0..vd {
                    o[d] += a * v[vb + d];
                }
            }
            let gate = r64(round, sig(f64::from(g[t * heads + h])));
            for d in 0..vd {
                y[(t * heads + h) * vd + d] = r64(round, r64(round, o[d]) * gate);
            }
        }
    }
    let _ = nfreq;
}

/// Unabsorbed MLA in float64, r = identity. Causal over the given rows;
/// `pos0` is RoPE only.
///
/// Upstream: `mla.zig:211  pub fn mixF64`.
#[allow(clippy::too_many_arguments)]
pub fn mix_f64(
    y: &mut [f64],
    q: &[f32],
    kv: &[f32],
    w_rms: &[f32],
    kvb: &[f32],
    g: &[f32],
    s: Shape,
    rows: u32,
    pos0: u32,
) {
    mix_as(false, y, q, kv, w_rms, kvb, g, s, rows, pos0);
}

/// Same mixer with r = bf16 at ling_forward.py's points (RMS, kv_b, rot,
/// attn@v, gate).
///
/// Upstream: `mla.zig:229  pub fn mixBf16`.
#[allow(clippy::too_many_arguments)]
pub fn mix_bf16(
    y: &mut [f64],
    q: &[f32],
    kv: &[f32],
    w_rms: &[f32],
    kvb: &[f32],
    g: &[f32],
    s: Shape,
    rows: u32,
    pos0: u32,
) {
    mix_as(true, y, q, kv, w_rms, kvb, g, s, rows, pos0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse, RopeStyle, Why};

    const TINY_CONFIG: &[u8] = include_bytes!("../fixtures/tiny_config.json");

    fn tiny_config() -> crate::config::Config {
        let mut why = Why::default();
        parse(TINY_CONFIG, &mut why).expect("tiny config")
    }

    #[test]
    fn tiny_mla_geometry_is_16_heads_512_latent_64_rope_128_nope_v_softmax_1_over_sqrt_192() {
        // Mirrors mla.zig:247.
        let c = tiny_config();
        let s = Shape::of(&c);
        assert_eq!(16, s.heads);
        assert_eq!(512, LAT);
        assert_eq!(64, c.rope_dim);
        assert_eq!(128, c.nope);
        assert_eq!(128, c.v_dim);
        assert_eq!(RopeStyle::Gptj, c.rope_style);
        assert_eq!(6_000_000.0, s.theta);
        assert_eq!(s.scale() as f32, c.sm_scale());
    }

    #[test]
    fn expand_gate_repeats_each_head_value_across_128_columns() {
        // Mirrors mla.zig:261.
        let g = [0x3f80u16, 0x4000, 0x4040, 0xc000];
        let mut out = [0u16; 2 * 2 * VD as usize];
        expand_gate(&mut out, &g, 2, 2);
        for d in 0..VD as usize {
            assert_eq!(0x3f80, out[d]);
            assert_eq!(0x4000, out[VD as usize + d]);
            assert_eq!(0x4040, out[2 * VD as usize + d]);
            assert_eq!(0xc000, out[3 * VD as usize + d]);
        }
    }

    #[test]
    fn mix_f64_of_zeros_is_zeros() {
        // Mirrors mla.zig:270.
        let s = Shape {
            heads: 1,
            eps: EPS_TINY,
            theta: THETA_TINY,
        };
        let mut y = [0f64; VD as usize];
        let q = [0f32; QD as usize];
        let kv = [0f32; KEY as usize];
        let w = [1f32; LAT as usize];
        let kvb = [0f32; (NOPE + VD) as usize * LAT as usize];
        let g = [0f32; 1];
        mix_f64(&mut y, &q, &kv, &w, &kvb, &g, s, 1, 0);
        for v in y {
            assert_eq!(0.0, v);
        }
    }

    #[test]
    fn tiny_mla_rope_is_64_gptj_columns_theta_6e6_softmax_1_over_sqrt_192() {
        // Mirrors mla_rope_test.zig:21.
        let c = tiny_config();
        assert_eq!(ROPE_DIM, c.rope_dim);
        assert_eq!(RopeStyle::Gptj, c.rope_style);
        assert_eq!(6_000_000.0, c.rope_theta);
        assert_eq!(192, c.qk_dim());
        assert_eq!((1.0 / 192.0f64.sqrt()) as f32, c.sm_scale());
        assert_eq!(Shape::of(&c).theta, c.rope_theta);
    }

    #[test]
    fn pos_0_writes_gptj_pairs_as_halves_the_identity_rotation() {
        // Mirrors mla_rope_test.zig:30.
        let theta = tiny_config().rope_theta;
        let mut z = [0f64; ROPE_DIM as usize];
        for (i, v) in z.iter_mut().enumerate() {
            *v = i as f64 + 0.25;
        }
        let mut out = [0f64; ROPE_DIM as usize];
        rotate(&mut out, &z, 0, theta);
        for i in 0..NFREQ as usize {
            assert_eq!(z[2 * i], out[i]);
            assert_eq!(z[2 * i + 1], out[NFREQ as usize + i]);
        }
    }

    #[test]
    fn pos_1_8_and_1024_rotate_the_first_pair_by_pos_radians_frequency_0_is_theta_pow_0_is_1() {
        // Mirrors mla_rope_test.zig:43.
        let theta = tiny_config().rope_theta;
        assert_eq!(1.0, inv_freq(theta, 0));
        let mut z = [0f64; ROPE_DIM as usize];
        z[0] = 1.0;
        z[1] = 0.0;
        for pos in [1u32, 8, 1024] {
            let mut out = [0f64; ROPE_DIM as usize];
            rotate(&mut out, &z, pos, theta);
            let p = f64::from(pos);
            assert!((p.cos() - out[0]).abs() < 1e-12);
            assert!((p.sin() - out[NFREQ as usize]).abs() < 1e-12);
            for i in 1..NFREQ as usize {
                assert_eq!(0.0, out[i]);
                assert_eq!(0.0, out[NFREQ as usize + i]);
            }
        }
    }

    #[test]
    fn a_pos0_offset_of_8_on_four_rows_equals_rotating_each_row_at_its_absolute_index() {
        // Mirrors mla_rope_test.zig:60.
        let theta = tiny_config().rope_theta;
        let rows: u32 = 4;
        let pos0: u32 = 8;
        let mut z = [0f64; 4 * ROPE_DIM as usize];
        for (i, v) in z.iter_mut().enumerate() {
            *v = ((i % 17) as f64) * 0.125 - 1.0;
        }
        let mut chunk = [0f64; 4 * ROPE_DIM as usize];
        rotate_rows(&mut chunk, &z, rows, pos0, theta);
        let mut fresh = [0f64; 4 * ROPE_DIM as usize];
        for t in 0..rows as usize {
            let lo = t * ROPE_DIM as usize;
            let mut tmp = [0f64; ROPE_DIM as usize];
            rotate(
                &mut tmp,
                &z[lo..lo + ROPE_DIM as usize],
                pos0 + t as u32,
                theta,
            );
            fresh[lo..lo + ROPE_DIM as usize].copy_from_slice(&tmp);
        }
        assert_eq!(chunk, fresh);
    }

    #[test]
    fn round32_keeps_signalling_nan_and_all_ones_as_nan() {
        // Mirrors mla_rope_test.zig:74.
        for u in [0x7f80_0001u32, 0x7fff_ffff] {
            let v = f32::from_bits(u);
            assert!(v.is_nan());
            let h = bf16_round::bits(v);
            assert_eq!(((u >> 16) | 0x40) as u16, h);
            assert!(bf16_round::value(h).is_nan());
            assert!(bf16_round::round32(v).is_nan());
        }
    }
}
