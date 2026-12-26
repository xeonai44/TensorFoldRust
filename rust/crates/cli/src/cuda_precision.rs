//! `check-precision`: ModelOpt projections on real weights and activations
//! against fp64, beside NVIDIA's own math.
//!
//! Host-testable slice of `zig/src/cli/cuda_precision.zig` (230 lines): the
//! stored matrix reader, the row decoder and the error statistics. The live
//! CUDA projection calls, dump-bin reader and `check` entry point remain with
//! the CUDA host.

use std::io::Write;
use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::modelopt_part::{self as part, Act, Kind, Want};
use tensorfold_core::quant::fp8::{e4m3, to_e4m3};
use tensorfold_core::quant::nvfp4::e2m1;

/// bf16 as read back from a dump file, widened. Upstream: `cuda_precision.zig:11
/// fn bf`.
#[must_use]
pub fn bf(v: u16) -> f64 {
    f32::from_bits(u32::from(v) << 16) as f64
}

/// Rounds `x` to bf16 round-to-nearest-even and widens back. Upstream:
/// `cuda_precision.zig:15  fn round16`.
#[must_use]
pub fn round16(x: f64) -> f64 {
    let u = (x as f32).to_bits();
    let rounded = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
    bf(rounded as u16)
}

/// A checkpoint matrix `[n, k]` as stored: bf16, e4m3 times one scale, or
/// NVFP4 codes, block scales and one scale. Upstream: `cuda_precision.zig:22
/// const Matrix`.
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a> {
    pub kind: Kind,
    pub w: &'a [u8],
    pub blocks: &'a [u8],
    pub scale: f64,
    pub in_scale: Option<f64>,
    pub n: usize,
    pub k: usize,
}

impl<'a> Matrix<'a> {
    /// `pre`'s part by its weight's dtype through core's ModelOpt reader; FP8
    /// needs its input_scale (NVIDIA's W8A8). Upstream: `cuda_precision.zig:34
    /// fn open`.
    ///
    /// # Errors
    /// The checkpoint/ModelOpt refusal, or `UnsupportedQuantization`.
    pub fn open(ck: &'a Checkpoint, pre: &str) -> Result<Matrix<'a>, String> {
        let name = format!("{pre}.weight");
        let w = ck.get(&name).map_err(|e| e.to_string())?;
        let kind = part::kind_of(w.dtype).ok_or_else(|| "UnsupportedQuantization".to_string())?;
        // a missing FP8 input_scale is refused by name; NVFP4's is not read
        let p = part::read(
            ck,
            pre,
            Want {
                kind: Some(kind),
                act: if kind == Kind::Fp8 { Act::Required } else { Act::Skip },
                ..Want::default()
            },
        )
        .map_err(|e| e.to_string())?;
        Ok(Matrix {
            kind: p.kind,
            w: p.weight.data,
            blocks: p.blocks.map(|b| b.data).unwrap_or(&[]),
            scale: f64::from(p.scale),
            in_scale: p.act.map(f64::from),
            n: p.n,
            k: p.k,
        })
    }

    /// Row `r`'s values in fp64 over inputs `[c0, c0 + out.len())`.
    /// Upstream: `cuda_precision.zig:47  fn row`.
    pub fn row(&self, r: usize, c0: usize, out: &mut [f64]) {
        for (idx, c) in (c0..c0 + out.len()).enumerate() {
            out[idx] = match self.kind {
                Kind::Bf16 => {
                    let at = (r * self.k + c) * 2;
                    bf(u16::from_le_bytes([self.w[at], self.w[at + 1]]))
                }
                Kind::Fp8 => e4m3(self.w[r * self.k + c]) * self.scale,
                Kind::Nvfp4 => {
                    let byte = self.w[r * (self.k / 2) + c / 2];
                    let code = if c & 1 == 0 { byte & 0xF } else { byte >> 4 };
                    e2m1(code)
                        * e4m3(self.blocks[r * (self.k / 16) + c / 16])
                        * self.scale
                }
            };
        }
    }

    /// The kind's tag spelling as upstream's `@tagName` prints it.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            Kind::Bf16 => "bf16",
            Kind::Fp8 => "fp8",
            Kind::Nvfp4 => "nvfp4",
        }
    }
}

/// Error sums of one projection: fp64 reference against ours (decode rows,
/// prompt rows) and NVIDIA's math. Upstream: `cuda_precision.zig:67 const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub reference: f64,
    pub err: [f64; 3],
    pub worst: [f64; 3],
    pub count: usize,
}

impl Stats {
    /// Upstream: `cuda_precision.zig:73  fn add`.
    pub fn add(&mut self, reference: f64, got: [f64; 3]) {
        self.reference += reference * reference;
        self.count += 1;
        for i in 0..3 {
            let d = got[i] - reference;
            self.err[i] += d * d;
            self.worst[i] = self.worst[i].max(d.abs());
        }
    }

    /// Relative RMS and worst errors against the reference RMS, in column
    /// order. Upstream computes them inline in `print` (`cuda_precision.zig:82`).
    #[must_use]
    pub fn relative(&self) -> (f64, [f64; 3], [f64; 3]) {
        let n = self.count as f64;
        let rms = (self.reference / n).sqrt();
        let mut rel = [0.0f64; 3];
        let mut worst = [0.0f64; 3];
        for i in 0..3 {
            rel[i] = (self.err[i] / n).sqrt() / rms;
            worst[i] = self.worst[i] / rms;
        }
        (rms, rel, worst)
    }

    /// Upstream: `cuda_precision.zig:82  fn print`.
    ///
    /// # Errors
    /// The writer's I/O error.
    pub fn print(&self, out: &mut dyn Write, name: &str, kind: &str) -> std::io::Result<()> {
        let (rms, rel, worst) = self.relative();
        writeln!(
            out,
            "{name:<22} {kind:<6} {:>9} {:>10.3e} | {:>9.3e} {:>9.3e} {:>9.3e} | {:>9.3e} {:>9.3e} {:>9.3e}",
            self.count, rms, rel[0], rel[1], rel[2], worst[0], worst[1], worst[2]
        )
    }
}

/// The reference-vs-NVIDIA rounding helper for an FP8 input: `a / si` rounded
/// through e4m3 then scaled back. Upstream's inline `toE4m3(a / si) * si`.
#[must_use]
pub fn quantize_input(a: f64, in_scale: Option<f64>) -> f64 {
    match in_scale {
        Some(si) => to_e4m3(a / si) * si,
        None => a,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: bf16 widening and round-to-nearest-even round16.
    #[test]
    fn bf_widens_and_round16_rounds_nearest_even() {
        assert_eq!(bf(0x3F80), 1.0);
        assert_eq!(bf(0x4000), 2.0);
        assert_eq!(round16(1.0), 1.0);
        // 1 + 2^-8 is exactly halfway between bf16 neighbours and ties to even
        let half = 1.0 + 1.0 / 256.0;
        assert_eq!(round16(half), 1.0);
        assert_eq!(round16(1.0 + 3.0 / 256.0), 1.0 + 2.0 / 128.0);
    }

    /// Port-added: Matrix::row decodes each stored kind with the upstream
    /// arithmetic.
    #[test]
    fn matrix_row_decodes_bf16_fp8_and_nvfp4() {
        let bf_w = (1.5f32.to_bits() >> 16) as u16;
        let bf_w = bf_w.to_le_bytes();
        let bf16 = Matrix {
            kind: Kind::Bf16,
            w: &bf_w,
            blocks: &[],
            scale: 1.0,
            in_scale: None,
            n: 1,
            k: 1,
        };
        let mut out = [0.0];
        bf16.row(0, 0, &mut out);
        assert_eq!(out[0], 1.5);
        assert_eq!(bf16.kind_name(), "bf16");

        const E4M3_TWO: u8 = 0x40;
        const E4M3_ONE: u8 = 0x38;
        assert_eq!(e4m3(E4M3_TWO), 2.0);
        assert_eq!(e4m3(E4M3_ONE), 1.0);
        let fp8 = Matrix {
            kind: Kind::Fp8,
            w: &[E4M3_TWO],
            blocks: &[],
            scale: 0.5,
            in_scale: Some(1.0),
            n: 1,
            k: 1,
        };
        fp8.row(0, 0, &mut out);
        assert_eq!(out[0], 1.0);

        // one NVFP4 pair: low nibble code 2 (1.0), high nibble code 0 (0.0);
        // blocks are e4m3 1.0 for the 16-group and scale 2.0 -> [2.0, 0.0]
        let mut packed = [0u8; 8];
        packed[0] = 0x02;
        let block = E4M3_ONE;
        let nv = Matrix {
            kind: Kind::Nvfp4,
            w: &packed,
            blocks: &[block],
            scale: 2.0,
            in_scale: None,
            n: 1,
            k: 16,
        };
        let mut row = [0.0; 16];
        nv.row(0, 0, &mut row);
        assert_eq!(row[0], 2.0);
        assert_eq!(row[1], 0.0);
        assert_eq!(nv.kind_name(), "nvfp4");
    }

    /// Port-added: Stats accumulates reference RMS and per-column errors, and
    /// quantize_input applies the FP8 activation scale.
    #[test]
    fn stats_and_input_quantization_follow_the_reference() {
        let mut s = Stats::default();
        s.add(2.0, [2.0, 2.0, 2.0]);
        s.add(0.0, [0.0, 0.5, -0.25]);
        assert_eq!(s.count, 2);
        let (rms, rel, worst) = s.relative();
        assert!((rms - 2f64.sqrt()).abs() < 1e-12);
        assert_eq!(rel[0], 0.0);
        assert!(rel[1] > 0.0 && rel[2] > 0.0);
        assert_eq!(worst[0], 0.0);
        assert!((worst[1] - 0.5 / rms).abs() < 1e-12);
        let mut out = Vec::new();
        s.print(&mut out, "1.in_proj", "bf16").unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("1.in_proj"), "{text}");
        assert!(text.contains("bf16"), "{text}");
        assert_eq!(quantize_input(2.0, None), 2.0);
        assert_eq!(quantize_input(2.0, Some(1.0)), 2.0);
    }
}
