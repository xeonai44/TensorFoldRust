//! Causal Ling MLA mixer with F32 accumulators and BF16 activation boundaries,
//! without a graphics backend.
//!
//! Port of `zig/src/families/ling/cpu_mla.zig` (172 lines).

use crate::cpu_rows::{round, sigmoid};

pub const LAT: usize = 512;
pub const ROPE_DIM: usize = 64;
pub const NOPE: usize = 128;
pub const VD: usize = 128;
pub const KEY: usize = LAT + ROPE_DIM;
pub const QD: usize = NOPE + ROPE_DIM;
pub const NFREQ: usize = ROPE_DIM / 2;

/// Why an MLA call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    CpuContextCapacity,
    CpuShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::CpuContextCapacity => "CpuContextCapacity",
            Error::CpuShape => "CpuShape",
        })
    }
}

impl std::error::Error for Error {}

/// The MLA head shape (`cpu_mla.zig  Shape`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub heads: u32,
    pub eps: f32,
    pub theta: f64,
}

impl Shape {
    #[must_use]
    pub fn scale(&self) -> f32 {
        1.0 / (QD as f32).sqrt()
    }
}

fn rotate(out: &mut [f32], z: &[f32], pos: u32, theta: f64) {
    for i in 0..NFREQ {
        let angle = f64::from(pos) / theta.powf((2 * i) as f64 / ROPE_DIM as f64);
        let c = angle.cos() as f32;
        let sn = angle.sin() as f32;
        out[i] = z[2 * i] * c - z[2 * i + 1] * sn;
        out[NFREQ + i] = z[2 * i + 1] * c + z[2 * i] * sn;
    }
}

/// Per-stream MLA cache (`cpu_mla.zig  Cache`).
#[derive(Clone, Debug, Default)]
pub struct Cache {
    pub k_nope: Vec<f32>,
    pub value: Vec<f32>,
    pub rope: Vec<f32>,
    pub capacity: u32,
    pub position: u32,
}

impl Cache {
    /// A cache of `capacity` positions and `heads` heads.
    #[must_use]
    pub fn new(heads: u32, capacity: u32) -> Cache {
        let cap = capacity as usize;
        Cache {
            k_nope: vec![0.0; cap * heads as usize * NOPE],
            value: vec![0.0; cap * heads as usize * VD],
            rope: vec![0.0; cap * ROPE_DIM],
            capacity,
            position: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mix_impl(
    y: &mut [f32],
    q: &[f32],
    kv: &[f32],
    w_rms: &[f32],
    kvb: &[f32],
    g: &[f32],
    s: Shape,
    rows: u32,
    pos0: u32,
    cache: Option<&mut Cache>,
) -> Result<(), Error> {
    let h = s.heads as usize;
    let t = rows as usize;
    let past = match &cache {
        Some(c) => {
            let past = c.position as usize;
            if past > c.capacity as usize || t > c.capacity as usize - past {
                return Err(Error::CpuContextCapacity);
            }
            past
        }
        None => 0,
    };
    let total = past + t;
    if y.len() != t * h * VD
        || q.len() != t * h * QD
        || kv.len() != t * KEY
        || w_rms.len() != LAT
        || kvb.len() != h * (NOPE + VD) * LAT
        || g.len() != t * h
    {
        return Err(Error::CpuShape);
    }

    let mut lat_t = vec![0f32; t * LAT];
    let mut qrope = vec![0f32; t * h * ROPE_DIM];
    let mut krope_owned = Vec::new();
    let mut k_nope_owned = Vec::new();
    let mut v_owned = Vec::new();
    let (krope, k_nope, v, cache_pos): (
        &mut [f32],
        &mut [f32],
        &mut [f32],
        Option<&mut u32>,
    ) = match cache {
        Some(c) => {
            let Cache {
                k_nope,
                value,
                rope,
                position,
                ..
            } = c;
            (
                &mut rope[..total * ROPE_DIM],
                &mut k_nope[..total * h * NOPE],
                &mut value[..total * h * VD],
                Some(position),
            )
        }
        None => {
            krope_owned.resize(t * ROPE_DIM, 0.0);
            k_nope_owned.resize(t * h * NOPE, 0.0);
            v_owned.resize(t * h * VD, 0.0);
            (
                &mut krope_owned[..],
                &mut k_nope_owned[..],
                &mut v_owned[..],
                None,
            )
        }
    };
    // Reborrow immutably/mutably in disjoint phases.
    let eps = s.eps;
    for tt in 0..t {
        let mut ss = 0f32;
        for i in 0..LAT {
            let x = kv[tt * KEY + i];
            ss += x * x;
        }
        let rstd = 1.0 / (ss / LAT as f32 + eps).sqrt();
        for i in 0..LAT {
            let yn = kv[tt * KEY + i] * rstd;
            lat_t[tt * LAT + i] = round(round(yn) * w_rms[i]);
        }
        let mut z = [0f32; ROPE_DIM];
        let mut out = [0f32; ROPE_DIM];
        for i in 0..ROPE_DIM {
            z[i] = kv[tt * KEY + LAT + i];
        }
        rotate(&mut out, &z, pos0 + tt as u32, s.theta);
        for i in 0..ROPE_DIM {
            krope[(past + tt) * ROPE_DIM + i] = round(out[i]);
        }
        for head in 0..h {
            for i in 0..ROPE_DIM {
                z[i] = q[(tt * h + head) * QD + NOPE + i];
            }
            rotate(&mut out, &z, pos0 + tt as u32, s.theta);
            for i in 0..ROPE_DIM {
                qrope[(tt * h + head) * ROPE_DIM + i] = round(out[i]);
            }
        }
    }
    for head in 0..h {
        for tt in 0..t {
            for d in 0..NOPE {
                let mut acc = 0f32;
                let w0 = (head * (NOPE + VD) + d) * LAT;
                for c in 0..LAT {
                    acc += lat_t[tt * LAT + c] * kvb[w0 + c];
                }
                k_nope[((past + tt) * h + head) * NOPE + d] = round(acc);
            }
            for d in 0..VD {
                let mut acc = 0f32;
                let w0 = (head * (NOPE + VD) + NOPE + d) * LAT;
                for c in 0..LAT {
                    acc += lat_t[tt * LAT + c] * kvb[w0 + c];
                }
                v[((past + tt) * h + head) * VD + d] = round(acc);
            }
        }
    }

    let sc = s.scale();
    let mut scores = vec![0f32; h * t * total];
    for head in 0..h {
        for tt in 0..t {
            for k in 0..total {
                if k > past + tt {
                    scores[(head * t + tt) * total + k] = f32::NEG_INFINITY;
                    continue;
                }
                let mut p = 0f32;
                let qb = (tt * h + head) * QD;
                let kb = (k * h + head) * NOPE;
                for d in 0..NOPE {
                    p += q[qb + d] * k_nope[kb + d];
                }
                let qr = (tt * h + head) * ROPE_DIM;
                for d in 0..ROPE_DIM {
                    p += qrope[qr + d] * krope[k * ROPE_DIM + d];
                }
                scores[(head * t + tt) * total + k] = p * sc;
            }
        }
    }

    for head in 0..h {
        for tt in 0..t {
            let mut m = f32::NEG_INFINITY;
            let base = (head * t + tt) * total;
            for k in 0..past + tt + 1 {
                m = m.max(scores[base + k]);
            }
            let mut den = 0f32;
            for k in 0..past + tt + 1 {
                scores[base + k] = (scores[base + k] - m).exp();
                den += scores[base + k];
            }
            for k in 0..past + tt + 1 {
                scores[base + k] /= den;
            }
            let mut o = [0f32; VD];
            for k in 0..past + tt + 1 {
                let a = scores[base + k];
                let vb = (k * h + head) * VD;
                for d in 0..VD {
                    o[d] += a * v[vb + d];
                }
            }
            let gate = round(sigmoid(g[tt * h + head]));
            for d in 0..VD {
                y[(tt * h + head) * VD + d] = round(round(o[d]) * gate);
            }
        }
    }
    if let Some(position) = cache_pos {
        *position = total as u32;
    }
    Ok(())
}

/// Initial-history reference path retained for direct comparison with
/// persistent decode.
///
/// Upstream: `cpu_mla.zig:155  pub fn mix`.
///
/// # Errors
/// Shape or context-capacity refusal.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    y: &mut [f32],
    q: &[f32],
    kv: &[f32],
    w: &[f32],
    b: &[f32],
    g: &[f32],
    shape: Shape,
    rows: u32,
    pos0: u32,
) -> Result<(), Error> {
    mix_impl(y, q, kv, w, b, g, shape, rows, pos0, None)
}

/// Append only new K/V rows; old projections and attention state are never
/// recomputed.
///
/// Upstream: `cpu_mla.zig:165  pub fn append`.
///
/// # Errors
/// Shape or context-capacity refusal.
#[allow(clippy::too_many_arguments)]
pub fn append(
    y: &mut [f32],
    q: &[f32],
    kv: &[f32],
    w: &[f32],
    b: &[f32],
    g: &[f32],
    shape: Shape,
    rows: u32,
    cache: &mut Cache,
) -> Result<(), Error> {
    let pos0 = cache.position;
    mix_impl(y, q, kv, w, b, g, shape, rows, pos0, Some(cache))
}
