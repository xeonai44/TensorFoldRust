//! Idol's Gaussians from the Gaussian decoder's rows (idol-sdk's
//! gaussian.py), the 3DGS PLY, and the camera.
//!
//! Port of `zig/src/families/idol/gaussian.zig` (206 lines).

use crate::decoder_config as dc;

const G: usize = dc::PER_ANCHOR;

/// Activated Gaussians, z-up inside [-0.5, 0.5]^3: xyz [n, 3], colour [n, 3],
/// scale [n, 3], quaternion wxyz [n, 4].
///
/// Upstream: `gaussian.zig:8  pub const Gaussians`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gaussians {
    pub xyz: Vec<f32>,
    pub features_dc: Vec<f32>,
    pub scaling: Vec<f32>,
    pub rotation: Vec<f32>,
    pub opacity: Vec<f32>,
}

impl Gaussians {
    #[must_use]
    pub fn alloc(n: usize) -> Gaussians {
        Gaussians {
            xyz: vec![0.0; 3 * n],
            features_dc: vec![0.0; 3 * n],
            scaling: vec![0.0; 3 * n],
            rotation: vec![0.0; 4 * n],
            opacity: vec![0.0; n],
        }
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.opacity.len()
    }
}

/// torch's F.softplus (beta 1, threshold 20).
///
/// Upstream: `gaussian.zig:34  pub fn softplus`.
#[must_use]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// inverse_softplus(torch.tensor(scaling_bias)) and
/// inverse_sigmoid(torch.tensor(opacity_bias)), in fp32.
///
/// Upstream: `gaussian.zig:42  pub fn offsets`.
#[must_use]
pub fn offsets(rep: dc::Representation) -> [f32; 2] {
    let s = rep.scaling_bias as f32;
    let o = rep.opacity_bias as f32;
    let s64 = f64::from(s);
    let o64 = f64::from(o);
    [
        (s64 + (-((-s64).exp_m1())).ln()) as f32,
        (o64 / (1.0 - o64)).ln() as f32,
    ]
}

/// The activation's fixed inputs: representation_config, base_offset_scale
/// and points_offset_perturbation [32, 3].
///
/// Upstream: `gaussian.zig:50  pub const Params`.
pub struct Params<'a> {
    pub rep: dc::Representation,
    pub base_offset_scale: f32,
    pub perturbation: &'a [f32],
}

/// to_representation then Gaussian(): raw rows [anchors, 480] at anchors
/// [anchors, 3] into `out` (anchors x 32).
///
/// Upstream: `gaussian.zig:54  pub fn activate`.
pub fn activate(p: &Params<'_>, raw: &[f32], anchors: &[f32], out: &mut Gaussians) {
    let n = anchors.len() / 3;
    assert!(raw.len() == n * dc::RAW_WIDTH && out.count() == n * G && p.perturbation.len() == G * 3);
    let off = offsets(p.rep);
    let r = p.rep;
    let lr = [
        r.lr_xyz as f32,
        r.lr_features_dc as f32,
        r.lr_scaling as f32,
        r.lr_rotation as f32,
        r.lr_opacity as f32,
    ];
    let size = r.perturbe_size as f32;
    let filter2 = (r.filter * r.filter) as f32;
    for a in 0..n {
        let line = &raw[a * dc::RAW_WIDTH..][..dc::RAW_WIDTH];
        for g in 0..G {
            let i = a * G + g;
            let scale = softplus(line[448 + g] + p.base_offset_scale);
            for ax in 0..3 {
                let o = line[g * 3 + ax] * lr[0] + p.perturbation[g * 3 + ax];
                let offset = ((o.tanh() * 0.5) * size) * scale;
                out.xyz[i * 3 + ax] = (offset + anchors[a * 3 + ax]) * 1.0 + -0.5;
                out.features_dc[i * 3 + ax] = line[96 + g * 3 + ax] * lr[1];
                let s = softplus(line[192 + g * 3 + ax] * lr[2] + off[0]);
                out.scaling[i * 3 + ax] = (s * s + filter2).sqrt();
            }
            let mut q = [0.0f32; 4];
            let mut sq = 0.0f32;
            for (c, v) in q.iter_mut().enumerate() {
                *v = line[288 + g * 4 + c] * lr[3] + if c == 0 { 1.0 } else { 0.0 };
                sq += *v * *v;
            }
            let norm = sq.sqrt().max(1e-12);
            for (c, v) in q.iter().enumerate() {
                out.rotation[i * 4 + c] = v / norm;
            }
            out.opacity[i] = sigmoid(line[416 + g] * lr[4] + off[1]);
        }
    }
}

pub const PROPERTIES: [&str; 17] = [
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
    "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
];
pub const ROW_BYTES: usize = PROPERTIES.len() * 4;

/// The header plyfile writes for `n` vertices of the 17 float properties.
///
/// Upstream: `gaussian.zig:107  pub fn header`.
#[must_use]
pub fn header(n: usize) -> Vec<u8> {
    let mut s = format!("ply\nformat binary_little_endian 1.0\nelement vertex {n}\n");
    for name in PROPERTIES {
        s.push_str(&format!("property float {name}\n"));
    }
    s.push_str("end_header\n");
    s.into_bytes()
}

/// One PLY row as save_ply writes it: (x, -z, y), clamped logit opacity and
/// log scale, the quaternion turned in f64.
///
/// Upstream: `gaussian.zig:120  pub fn row`.
#[must_use]
pub fn row(g: &Gaussians, i: usize) -> [f32; PROPERTIES.len()] {
    let eps: f32 = 1e-6;
    let hi: f32 = (1.0_f64 - 1e-6) as f32;
    let xyz = &g.xyz[i * 3..][..3];
    let mut out = [0.0f32; PROPERTIES.len()];
    out[0] = xyz[0];
    out[1] = -xyz[2];
    out[2] = xyz[1];
    out[3] = 0.0;
    out[4] = 0.0;
    out[5] = 0.0;
    out[6..9].copy_from_slice(&g.features_dc[i * 3..][..3]);
    let o = g.opacity[i].clamp(eps, hi);
    out[9] = (o / (1.0 - o)).ln();
    for a in 0..3 {
        out[10 + a] = g.scaling[i * 3 + a].max(eps).ln();
    }
    let aw: f64 = 0.5_f64.sqrt();
    let ax = aw;
    let ay: f64 = 0.0;
    let az: f64 = 0.0;
    let b = &g.rotation[i * 4..][..4];
    let bw = f64::from(b[0]);
    let bx = f64::from(b[1]);
    let by = f64::from(b[2]);
    let bz = f64::from(b[3]);
    out[13] = (aw * bw - ax * bx - ay * by - az * bz) as f32;
    out[14] = (aw * bx + ax * bw + ay * bz - az * by) as f32;
    out[15] = (aw * by - ax * bz + ay * bw + az * bx) as f32;
    out[16] = (aw * bz + ax * by - ay * bx + az * bw) as f32;
    out
}

/// The whole PLY file in memory: header then every row, little-endian float32.
///
/// Upstream: `gaussian.zig:146  pub fn ply`.
#[must_use]
pub fn ply(g: &Gaussians) -> Vec<u8> {
    let h = header(g.count());
    let mut bytes = h.clone();
    bytes.reserve(g.count() * ROW_BYTES);
    for i in 0..g.count() {
        let r = row(g, i);
        for v in r {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    bytes
}

/// decode_camera: yaw and pitch (radians), radius, vertical field of view
/// (degrees) from the camera latent [5].
///
/// Upstream: `gaussian.zig:160  pub const Camera`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub yaw: f64,
    pub pitch: f64,
    pub radius: f64,
    pub fov: f64,
}

/// Upstream: `gaussian.zig:163  pub fn camera`.
#[must_use]
pub fn camera(c: [f32; 5]) -> Camera {
    let norm = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let mut d = [0.0f64, 0.0, 1.0];
    if norm > 1e-6 {
        for (i, v) in d.iter_mut().enumerate() {
            *v = f64::from(c[i] / norm);
        }
    }
    let inv: f64 = f64::from(c[3]);
    let hw: f64 = f64::from(c[4]);
    let deg = 180.0 / std::f64::consts::PI;
    let radius: f64 = if inv < 1e-3 { 1000.0 } else { 1.0 / inv };
    let fov = if inv < 1e-3 {
        deg * 2.0 * (hw / radius).atan()
    } else {
        deg * 2.0 * (hw * inv).atan()
    };
    Camera {
        yaw: d[0].atan2(d[1]),
        pitch: d[2].clamp(-1.0, 1.0).asin(),
        radius,
        fov,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from_slices(xyz: &[f32], f: &[f32], s: &[f32], q: &[f32], o: &[f32]) -> Gaussians {
        Gaussians {
            xyz: xyz.to_vec(),
            features_dc: f.to_vec(),
            scaling: s.to_vec(),
            rotation: q.to_vec(),
            opacity: o.to_vec(),
        }
    }

    /// Mirrors gaussian.zig:174: the activation offsets are torch's fp32 values
    /// for the released biases.
    #[test]
    fn the_activation_offsets_are_torchs_fp32_values_for_the_released_biases() {
        let o = offsets(dc::RELEASED);
        assert_eq!(f32::from_bits(0xc0b0_9f6b), o[0]);
        assert_eq!(f32::from_bits(0xc00c_9f54), o[1]);
    }

    /// Mirrors gaussian.zig:181: zero rows give unit quaternions, the bias
    /// opacity and the scale floor.
    #[test]
    fn zero_rows_give_unit_quaternions_the_bias_opacity_and_the_scale_floor() {
        let mut raw = [0.0f32; dc::RAW_WIDTH];
        let pert = [0.0f32; G * 3];
        let mut g = Gaussians::alloc(G);
        activate(
            &Params {
                rep: dc::RELEASED,
                base_offset_scale: 0.0,
                perturbation: &pert,
            },
            &raw,
            &[0.5, 0.5, 0.5],
            &mut g,
        );
        assert!((0.1 - g.opacity[5]).abs() < 1e-6);
        assert_eq!(1.0, g.rotation[5 * 4]);
        assert_eq!(0.0, g.xyz[7]);
        assert!((g.scaling[0] - (0.004f32 * 0.004 + 0.0009 * 0.0009).sqrt()).abs() < 1e-6);
        raw[288] = f32::NAN;
        activate(
            &Params {
                rep: dc::RELEASED,
                base_offset_scale: 0.0,
                perturbation: &pert,
            },
            &raw,
            &[0.5, 0.5, 0.5],
            &mut g,
        );
        assert!(g.rotation[0].is_nan());
    }

    /// Mirrors gaussian.zig:199: a PLY row: y-up position, the quaternion turned
    /// about x, clamped logit and log.
    #[test]
    fn a_ply_row_y_up_position_the_quaternion_turned_about_x_clamped_logit_and_log() {
        let g = from_slices(
            &[0.1, 0.2, 0.3],
            &[1.0, 2.0, 3.0],
            &[0.0, 1.0, 2.0],
            &[1.0, 0.0, 0.0, 0.0],
            &[1.0],
        );
        let r = row(&g, 0);
        assert_eq!(&[0.1, -0.3, 0.2, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0], &r[..9]);
        assert!((13.802318 - r[9]).abs() < 1e-5);
        assert!((1e-6f32.ln() - r[10]).abs() < 1e-6);
        let q = 0.5_f64.sqrt() as f32;
        assert_eq!(q, r[13]);
        assert_eq!(r[13], r[14]);
        let h = header(262144);
        assert!(h.starts_with(b"ply\nformat binary_little_endian 1.0\nelement vertex 262144\nproperty float x\n"));
        assert!(h.ends_with(b"property float rot_3\nend_header\n"));
    }

    /// Mirrors gaussian.zig:216: the camera: orthographic below an inverse
    /// distance of 1e-3, else perspective.
    #[test]
    fn the_camera_orthographic_below_an_inverse_distance_of_1e3_else_perspective() {
        let p = camera([0.0, 1.0, 0.0, 0.5, 0.25]);
        assert!((p.yaw - 0.0).abs() < 1e-12);
        assert!((p.radius - 2.0).abs() < 1e-12);
        let want_fov = 2.0 * 0.125f64.atan() * 180.0 / std::f64::consts::PI;
        assert!((p.fov - want_fov).abs() < 1e-9);
        let o = camera([0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(1000.0, o.radius);
        assert!((o.pitch - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }
}
