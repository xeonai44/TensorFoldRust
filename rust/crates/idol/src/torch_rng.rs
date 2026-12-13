//! torch's CPU generator and its float32 randn, so the denoiser's starting
//! noise is `torch.Generator("cpu")`'s.
//!
//! Port of `zig/src/families/idol/torch_rng.zig` (114 lines).

/// torch's CPU generator: mt19937 seeded as CPUGeneratorImpl seeds it.
///
/// Upstream: `torch_rng.zig:5  pub const TorchCpu`.
pub struct TorchCpu {
    s: [u32; 624],
    i: usize,
    /// normal_distribution`<double>`'s cached second sample
    spare: Option<f64>,
}

impl TorchCpu {
    /// A generator at `seed`.
    ///
    /// Upstream: `torch_rng.zig:11  pub fn init`.
    pub fn new(seed: u64) -> TorchCpu {
        let mut g = TorchCpu {
            s: [0; 624],
            i: 624,
            spare: None,
        };
        g.s[0] = seed as u32;
        for j in 1..624 {
            g.s[j] = 1_812_433_253u32
                .wrapping_mul(g.s[j - 1] ^ (g.s[j - 1] >> 30))
                .wrapping_add(j as u32);
        }
        g
    }

    fn next(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.s[k] & 0x8000_0000) | (self.s[(k + 1) % 624] & 0x7fff_ffff);
                self.s[k] =
                    self.s[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn uniform(&mut self) -> f32 {
        (self.next() & 0x00ff_ffff) as f32 * f32::from_bits(0x3380_0000)
    }

    /// normal_fill_16: Box-Muller on 8 pairs in place; theta is rounded to
    /// float as torch's scalar_t is.
    fn fill16(d: &mut [f32; 16]) {
        for j in 0..8 {
            let r = (-2.0 * (1.0 - d[j]).ln()).sqrt();
            let theta: f32 = (2.0 * std::f64::consts::PI * f64::from(d[j + 8])) as f32;
            d[j] = r * (f64::from(theta).cos() as f32);
            d[j + 8] = r * (f64::from(theta).sin() as f32);
        }
    }

    /// `torch.randn(out.len(), generator=g)` for float32: normal_fill from 16
    /// values on, else normal_distribution`<double>`.
    ///
    /// Upstream: `torch_rng.zig:49  pub fn randn`.
    pub fn randn(&mut self, out: &mut [f32]) {
        if out.len() >= 16 {
            for v in out.iter_mut() {
                *v = self.uniform();
            }
            let mut i: usize = 0;
            while i + 16 <= out.len() {
                let block: &mut [f32; 16] = (&mut out[i..i + 16]).try_into().expect("16 values");
                Self::fill16(block);
                i += 16;
            }
            if out.len() % 16 != 0 {
                let at = out.len() - 16;
                let block: &mut [f32; 16] = (&mut out[at..]).try_into().expect("16 values");
                for v in block.iter_mut() {
                    *v = self.uniform();
                }
                Self::fill16(block);
            }
            return;
        }
        for v in out.iter_mut() {
            *v = self.normal() as f32;
        }
    }

    fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u_1 = self.uniform53();
        let u_2 = self.uniform53();
        let r = (-2.0 * (-u_2).ln_1p()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u_1;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }

    fn uniform53(&mut self) -> f64 {
        let hi = u64::from(self.next());
        let lo = u64::from(self.next());
        (((hi << 32) | lo) & ((1 << 53) - 1)) as f64 * f64::from_bits(0x3CA0_0000_0000_0000)
    }
}

/// Seed 42's `[8192, 16]` then `[5]` draws, produced by torch 2.5.1+cpu on
/// x86-64 Linux with `ATEN_CPU_CAPABILITY=default` (the scalar path the Mac
/// runs): `g = torch.Generator('cpu').manual_seed(42); torch.randn([8192, 16],
/// generator=g), then [5]`.
#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors torch_rng.zig:93: seed 42's draws match torch's.
    #[test]
    fn seed_42s_draws_match_torchs() {
        let mut latent = vec![0f32; 8192 * 16];
        let mut g = TorchCpu::new(42);
        g.randn(&mut latent);
        let mut camera = [0f32; 5];
        g.randn(&mut camera);
        // the camera (normal_distribution<double>, no float libm): bit-equal,
        // on AVX2 torch too
        let want = [
            0x3fb5a113u32,
            0xbf66bf0d,
            0xbf991081,
            0x3f1039dc,
            0xbf1e8dff,
        ];
        for (x, w) in camera.iter().zip(want) {
            assert_eq!(x.to_bits(), w, "camera {x}");
        }
        // the latent within 3 ulps: torch's float logf, cosf and sinf are
        // libm's (5,854 of 131,072 differ on glibc)
        let ends = [
            0x3ff6a527u32,
            0x3fbe5f54,
            0x3f669567,
            0xc006c0dd,
            0xbf829062,
            0x3e5e3715,
            0x3f1d4a81,
            0xbf31a466,
        ];
        for (k, w) in ends.into_iter().enumerate() {
            let x = latent[if k < 4 { k } else { latent.len() - 8 + k }];
            assert!(
                (i64::from(x.to_bits()) - i64::from(w)).abs() <= 3,
                "end {k}: {x} ({:#x} vs {w:#x})",
                x.to_bits()
            );
        }
        let sum: f64 = latent.iter().map(|&x| f64::from(x)).sum();
        assert!((sum - 22.993_049_482_419_792).abs() < 1e-4, "sum {sum}");
    }
}
