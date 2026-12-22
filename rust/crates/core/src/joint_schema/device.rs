//! The head's weights as a device backend uploads them: one 256-aligned
//! buffer, staged here, and its BF16 scalars.
//!
//! Port of `zig/src/core/joint_schema/device.zig` (85 lines).

use crate::joint_schema::tensors::{self, Weights};
use tensorfold_safetensors::{SafeTensors, Tensor};

/// The head's scalars as its BF16 module computes them: exp(clamp(p, ln 100))
/// and sigmoid(gate), each rounded.
///
/// Upstream: `device.zig:6  pub const Scalars`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scalars {
    pub prior_scale: f32,
    pub joint_scale: f32,
    pub gate: f32,
}

/// Round to BF16 (nearest, ties to even).
/// Upstream: `device.zig:8  fn r16`.
fn r16(v: f32) -> f32 {
    let u = v.to_bits();
    f32::from_bits(((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) << 16)
}

/// A BF16 scalar tensor's value.
fn scalar(t: &Tensor<'_>) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(t.data[..2].try_into().expect("2 bytes"))) << 16)
}

/// The head's three scalars, rounded as the BF16 module computes them.
///
/// Upstream: `device.zig:17  pub fn scalars`.
pub fn scalars(w: &Weights<'_>) -> Scalars {
    let cap: f32 = (100f64).ln() as f32;
    let capped = |p: f32| r16(r16(p.min(cap)).exp());
    Scalars {
        prior_scale: capped(scalar(&w.prior_logit_scale)),
        joint_scale: capped(scalar(&w.joint_logit_scale)),
        gate: r16(1.0 / (1.0 + (-scalar(&w.residual_gate)).exp())),
    }
}

/// Each tensor's bytes, 256-aligned, summed: the one buffer a backend's upload
/// allocates.
///
/// Upstream: `device.zig:32  pub fn bytes`.
pub fn bytes(host: &Weights<'_>) -> usize {
    let mut size = Sizer::default();
    let _ = tensors::fill_of(host.cfg, &mut size).expect("the sizer takes every tensor");
    size.at
}

/// The shapes the host loader checked give each tensor's bytes.
///
/// Upstream: `device.zig:39  const Sizer`.
#[derive(Default)]
struct Sizer {
    at: usize,
}

impl tensors::Source for Sizer {
    type Item = u64;
    type Error = std::convert::Infallible;

    fn take(&mut self, _name: &str, shape: &[usize]) -> Result<u64, Self::Error> {
        let mut n: usize = 2;
        for d in shape {
            n *= d;
        }
        let here = self.at;
        self.at += n.next_multiple_of(256);
        Ok(here as u64)
    }
}

/// A named tensor source for staging: a mapped safetensors file or a fake.
pub trait Tensors {
    fn get(&self, name: &str) -> Option<Tensor<'_>>;
}

impl Tensors for SafeTensors<'_> {
    fn get(&self, name: &str) -> Option<Tensor<'_>> {
        SafeTensors::get(self, name)
    }
}

/// A tensor the file does not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingTensor(pub String);

impl std::fmt::Display for MissingTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MissingTensor({})", self.0)
    }
}

impl std::error::Error for MissingTensor {}

/// The head's tensors as device addresses: each named tensor of `file` copied
/// into `staging`, addressed from `base`.
///
/// Upstream: `device.zig:52  pub fn stage`.
///
/// # Errors
/// [`MissingTensor`] when the file lacks one.
///
/// # Panics
/// When `staging` is shorter than [`bytes`].
pub fn stage<F: Tensors>(
    host: &Weights<'_>,
    file: &F,
    staging: &mut [u8],
    base: u64,
) -> Result<tensors::WeightsOf<u64>, MissingTensor> {
    let mut put = Put { file, staging, base, at: 0 };
    tensors::fill_of(host.cfg, &mut put)
}

/// The staging source: each tensor's bytes placed, its address handed back.
///
/// Upstream: `device.zig:57  fn Put`.
struct Put<'a, F: Tensors> {
    file: &'a F,
    staging: &'a mut [u8],
    base: u64,
    at: usize,
}

impl<F: Tensors> tensors::Source for Put<'_, F> {
    type Item = u64;
    type Error = MissingTensor;

    fn take(&mut self, name: &str, _shape: &[usize]) -> Result<u64, MissingTensor> {
        let t = self.file.get(name).ok_or_else(|| MissingTensor(name.to_string()))?;
        self.staging[self.at..][..t.data.len()].copy_from_slice(t.data);
        let here = self.at;
        self.at += t.data.len().next_multiple_of(256);
        Ok(self.base + here as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint_schema::config::Config;
    use tensorfold_safetensors::DType;

    /// Clef-Flash's weights with the three scalars served: everything else is a
    /// listing leaf.
    fn listed() -> Weights<'static> {
        let mut listing = tensors::Listing::default();
        tensors::fill(Config::CLEF_FLASH, &mut listing).unwrap()
    }

    /// Mirrors `device.zig:74`: Clef-Flash's scalars as its BF16 head rounds
    /// them.
    #[test]
    fn clef_flashs_scalars_as_its_bf16_head_rounds_them() {
        let two: &'static [u8] = &[0x13, 0x40]; // bf16 2.296875
        let minus: &'static [u8] = &[0x00, 0xc0]; // bf16 -2
        let mut w = listed();
        w.prior_logit_scale = Tensor { dtype: DType::BF16, shape: &[], data: two };
        w.joint_logit_scale = Tensor { dtype: DType::BF16, shape: &[], data: two };
        w.residual_gate = Tensor { dtype: DType::BF16, shape: &[], data: minus };
        let s = scalars(&w);
        assert_eq!(s.prior_scale, 9.9375);
        assert_eq!(s.joint_scale, 9.9375);
        assert_eq!(s.gate, 0.119_140_625);
    }

    /// The port adds this walk (upstream has none): the upload size is the
    /// aligned sum and staging addresses each tensor from its base.
    #[test]
    fn the_upload_sizes_align_and_stage_from_the_base() {
        struct Every;
        impl Tensors for Every {
            fn get(&self, _name: &str) -> Option<Tensor<'_>> {
                static TWO: [u8; 2] = [0x13, 0x40];
                Some(Tensor { dtype: DType::BF16, shape: &[], data: &TWO })
            }
        }
        let w = listed();
        let total = bytes(&w);
        assert!(total >= 122 * 256);
        assert_eq!(total % 256, 0);
        let mut staging = vec![0u8; total];
        let staged = stage(&w, &Every, &mut staging, 4096).unwrap();
        assert_eq!(staged.hidden_norm.weight, 4096); // the first tensor sits at the base
        assert_eq!(staging[0..2], [0x13, 0x40]);
        assert_eq!(staging[2..256], [0u8; 254]);
        assert!(staged.residual_gate < 4096 + total as u64);
        assert_eq!(staged.residual_gate % 256, 0);
        struct None;
        impl Tensors for None {
            fn get(&self, _name: &str) -> Option<Tensor<'_>> {
                Option::None
            }
        }
        assert_eq!(
            stage(&w, &None, &mut staging, 0).err(),
            Some(MissingTensor("hidden_norm.weight".to_string()))
        );
    }
}
