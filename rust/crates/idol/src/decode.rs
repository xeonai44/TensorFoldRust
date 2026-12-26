//! IdolPipeline.decode on Metal's or CUDA's decoder: the host parts (the
//! activation split across threads and the result/timing shapes).
//!
//! Port of `zig/src/families/idol/decode.zig` (136 lines). The device-side
//! `anchors` and `decode` drives (octree logits and Gaussian rows on Metal or
//! CUDA) are device-only and left out of this host crate.

use crate::decoder_config as dc;
use crate::gaussian as gs;

/// Upstream: `decode.zig:8  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub octree: f64,
    pub octree_gpu: f64,
    pub gaussian: f64,
    pub gaussian_gpu: f64,
    pub activation: f64,
}

/// Upstream: `decode.zig:12  pub const Result`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Result {
    pub anchors: Vec<f32>,
    pub raw: Vec<f32>,
    pub gaussians: gs::Gaussians,
    pub time: Timing,
}

/// `gaussian.activate` split by anchors over up to 8 threads; each Gaussian's
/// values depend on its own row alone.
///
/// Upstream: `decode.zig:91  pub fn activateParallel`.
pub fn activate_parallel(p: &gs::Params<'_>, raw: &[f32], pts: &[f32], g: &mut gs::Gaussians) {
    let n = pts.len() / 3;
    assert!(raw.len() == n * dc::RAW_WIDTH && g.count() == n * dc::PER_ANCHOR);
    if n == 0 {
        return;
    }
    let threads = (n / 512).clamp(1, 8);
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for i in 0..threads {
            let lo = (i * per).min(n);
            let hi = (lo + per).min(n);
            if lo == hi {
                continue;
            }
            let raw_part = &raw[lo * dc::RAW_WIDTH..hi * dc::RAW_WIDTH];
            let pts_part = &pts[lo * 3..hi * 3];
            let handle = scope.spawn(move || {
                let mut part = gs::Gaussians::alloc((hi - lo) * dc::PER_ANCHOR);
                gs::activate(p, raw_part, pts_part, &mut part);
                part
            });
            workers.push((lo, hi, handle));
        }
        for (lo, hi, handle) in workers {
            let part = handle.join().expect("activation worker panicked");
            let g0 = lo * dc::PER_ANCHOR;
            let g1 = hi * dc::PER_ANCHOR;
            g.xyz[g0 * 3..g1 * 3].copy_from_slice(&part.xyz);
            g.features_dc[g0 * 3..g1 * 3].copy_from_slice(&part.features_dc);
            g.scaling[g0 * 3..g1 * 3].copy_from_slice(&part.scaling);
            g.rotation[g0 * 4..g1 * 4].copy_from_slice(&part.rotation);
            g.opacity[g0..g1].copy_from_slice(&part.opacity);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic normal/uniform draw for the upstream-style split test.
    struct Rng(u64);

    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.unit().max(1e-7);
            let u2 = self.unit();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    /// Mirrors decode.zig:116: the parallel activation equals the serial one
    /// byte for byte.
    #[test]
    fn the_parallel_activation_equals_the_serial_one_byte_for_byte() {
        let n = 1500usize;
        let mut rng = Rng(5);
        let mut raw = vec![0.0f32; n * dc::RAW_WIDTH];
        let mut pts = vec![0.0f32; n * 3];
        for v in &mut raw {
            *v = rng.normal();
        }
        for v in &mut pts {
            *v = rng.unit();
        }
        let mut pert = [0.0f32; dc::PER_ANCHOR * 3];
        for v in &mut pert {
            *v = rng.normal();
        }
        let p = gs::Params {
            rep: dc::RELEASED,
            base_offset_scale: -1.0,
            perturbation: &pert,
        };
        let mut one = gs::Gaussians::alloc(n * dc::PER_ANCHOR);
        let mut many = gs::Gaussians::alloc(n * dc::PER_ANCHOR);
        gs::activate(&p, &raw, &pts, &mut one);
        activate_parallel(&p, &raw, &pts, &mut many);
        // upstream compares the 14 contiguous floats per Gaussian
        assert_eq!(one.xyz, many.xyz);
        assert_eq!(one.features_dc, many.features_dc);
        assert_eq!(one.scaling, many.scaling);
        assert_eq!(one.rotation, many.rotation);
        assert_eq!(one.opacity, many.opacity);
        assert_eq!(one, many);
    }
}
