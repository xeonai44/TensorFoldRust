//! NVFP4 as ModelOpt stores it: e2m1 codes two to a byte, an e4m3 scale per
//! 16 inputs, an fp32 scale per tensor, and the four-tensor linear read.
//!
//! Port of `zig/src/core/nvfp4.zig` (126 lines).
//!
//! Adaptations from upstream:
//! - Zig's `ckpt.Tensor` becomes the port's borrowed
//!   [`tensorfold_safetensors::Tensor`] (`shape: &[usize]`, `data: &[u8]`),
//!   and `Meta.shape` borrows its shape instead of carrying a rank plus a
//!   fixed-capacity shape array.
//! - `Linear::read` borrows `&Checkpoint` and returns tensors' byte slices
//!   tied to it; no allocator argument is needed (tensor names are owned
//!   `String`s built per lookup).
//! - Upstream's fixed 256-byte name buffer is kept: `stored` answers `false`
//!   when a name does not fit, and `read` refuses with [`Error::NoSpaceLeft`].
//! - The arithmetic in `dims` is checked; an overflow refuses as
//!   `BadNvfp4` instead of trapping.

use crate::checkpoint::Checkpoint;
use crate::quant::nvfp4;
use tensorfold_safetensors::{DType, Tensor};

/// Inputs sharing one e4m3 scale (upstream `nvfp4.zig:9 group`, which is
/// `quant.nvfp4.group`).
pub const GROUP: usize = nvfp4::GROUP;

/// Upstream's 256-byte name buffer (`nvfp4.zig:37,53`).
const NAME_BUF: usize = 256;

/// Why the tensors are not ModelOpt NVFP4: upstream's `error.BadNvfp4`, plus
/// the checkpoint's missing-tensor refusal and the name buffer's overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadNvfp4,
    MissingTensor,
    NoSpaceLeft,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadNvfp4 => "BadNvfp4",
            Error::MissingTensor => "MissingTensor",
            Error::NoSpaceLeft => "NoSpaceLeft",
        })
    }
}

impl std::error::Error for Error {}

/// A stored tensor's dtype and shape, as a header lists it
/// (upstream `nvfp4.zig:12 Meta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meta<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
}

/// A linear's `[n, k]` (upstream `nvfp4.zig:17 Dims`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub n: usize,
    pub k: usize,
}

/// The linear's `[n, k]` from codes U8 `[n, k / 2]`, scales F8_E4M3
/// `[n, k / 16]` and fp32 scalars; else [`Error::BadNvfp4`]
/// (upstream `nvfp4.zig:20 dims`).
///
/// # Errors
/// [`Error::BadNvfp4`] for any dtype, rank, packed width or scale shape
/// outside that rule.
pub fn dims(
    weight: Meta<'_>,
    scale: Meta<'_>,
    scale2: Meta<'_>,
    input_scale: Option<Meta<'_>>,
) -> Result<Dims, Error> {
    if weight.dtype != DType::U8 || weight.shape.len() != 2 {
        return Err(Error::BadNvfp4);
    }
    if scale.dtype != DType::F8E4M3 || scale.shape.len() != 2 {
        return Err(Error::BadNvfp4);
    }
    let n = weight.shape[0];
    let k = weight.shape[1].checked_mul(2).ok_or(Error::BadNvfp4)?;
    let scale_width = scale.shape[1].checked_mul(GROUP);
    if k % GROUP != 0 || scale.shape[0] != n || scale_width != Some(k) {
        return Err(Error::BadNvfp4);
    }
    if !scalar(scale2) {
        return Err(Error::BadNvfp4);
    }
    if let Some(s) = input_scale
        && !scalar(s)
    {
        return Err(Error::BadNvfp4);
    }
    Ok(Dims { n, k })
}

/// One fp32 scalar: shape `[]` or `[1]` (upstream `nvfp4.zig:31 scalar`).
fn scalar(m: Meta<'_>) -> bool {
    m.dtype == DType::F32 && (m.shape.is_empty() || (m.shape.len() == 1 && m.shape[0] == 1))
}

/// `{module}.{tail}` as upstream's `bufPrint` into `[256]u8` spells it; a
/// name longer than the buffer refuses with [`Error::NoSpaceLeft`].
fn name(module: &str, tail: &str) -> Result<String, Error> {
    let len = module.len() + 1 + tail.len();
    if len > NAME_BUF {
        return Err(Error::NoSpaceLeft);
    }
    let mut out = String::with_capacity(len);
    out.push_str(module);
    out.push('.');
    out.push_str(tail);
    Ok(out)
}

/// Whether `module` (a linear's name without `.weight`) is stored as NVFP4:
/// its tensors say, not config.json (upstream `nvfp4.zig:36 stored`).
pub fn stored(ck: &Checkpoint, module: &str) -> bool {
    let Ok(scale) = name(module, "weight_scale") else {
        return false;
    };
    ck.contains(&scale)
}

/// One NVFP4 linear's stored bytes, as the checkpoint maps them
/// (upstream `nvfp4.zig:44 Linear`).
#[derive(Clone, Copy, Debug)]
pub struct Linear<'a> {
    pub n: usize,
    pub k: usize,
    /// `[n, k/2]`: input `2j` in byte `j`'s low nibble.
    pub codes: &'a [u8],
    /// `[n, k/16]` e4m3.
    pub scales: &'a [u8],
    /// `weight_scale_2`.
    pub global: f32,
}

impl<'a> Linear<'a> {
    /// `module`'s four tensors, marked as used; `input_scale` is the W4A4
    /// math's static scale, unread by W4A16 (upstream `nvfp4.zig:52 read`).
    ///
    /// # Errors
    /// [`Error::NoSpaceLeft`] for a name longer than the 256-byte buffer,
    /// [`Error::MissingTensor`] for an absent one, or [`Error::BadNvfp4`]
    /// when the four headers are not ModelOpt NVFP4.
    pub fn read(ck: &'a Checkpoint, module: &str) -> Result<Linear<'a>, Error> {
        let w = fetch(ck, &name(module, "weight")?)?;
        let s = fetch(ck, &name(module, "weight_scale")?)?;
        let g = fetch(ck, &name(module, "weight_scale_2")?)?;
        let a = fetch(ck, &name(module, "input_scale")?)?;
        let d = match dims(meta(&w), meta(&s), meta(&g), Some(meta(&a))) {
            Ok(d) => d,
            Err(e) => {
                eprintln!(
                    "{module}: not ModelOpt NVFP4 ({:?} {:?}, {:?} {:?})",
                    w.dtype, w.shape, s.dtype, s.shape
                );
                return Err(e);
            }
        };
        let global = f32::from_le_bytes(
            g.data
                .get(..4)
                .ok_or(Error::BadNvfp4)?
                .try_into()
                .map_err(|_| Error::BadNvfp4)?,
        );
        Ok(Linear {
            n: d.n,
            k: d.k,
            codes: w.data,
            scales: s.data,
            global,
        })
    }
}

/// The tensor `name` from the checkpoint, marked used; any checkpoint
/// refusal is reported as the missing-tensor error.
fn fetch<'a>(ck: &'a Checkpoint, name: &str) -> Result<Tensor<'a>, Error> {
    ck.get(name).map_err(|_| Error::MissingTensor)
}

/// A tensor's header metadata (upstream `nvfp4.zig:69 meta`).
fn meta<'a>(t: &Tensor<'a>) -> Meta<'a> {
    Meta {
        dtype: t.dtype,
        shape: t.shape,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::quant::nvfp4 as quant_nvfp4;
    use std::fs;

    /// Upstream `nvfp4.zig:73`'s test.
    #[test]
    fn dims_refuse_what_is_not_modelopt_nvfp4() {
        let w = Meta {
            dtype: DType::U8,
            shape: &[4, 16],
        };
        let s = Meta {
            dtype: DType::F8E4M3,
            shape: &[4, 2],
        };
        let g = Meta {
            dtype: DType::F32,
            shape: &[],
        };
        let d = dims(w, s, g, Some(g)).unwrap();
        assert_eq!(d, Dims { n: 4, k: 32 });
        assert_eq!(
            dims(
                Meta {
                    dtype: DType::BF16,
                    shape: &[4, 16]
                },
                s,
                g,
                Some(g)
            ),
            Err(Error::BadNvfp4)
        );
        assert_eq!(
            dims(
                w,
                Meta {
                    dtype: DType::F8E4M3,
                    shape: &[4, 3]
                },
                g,
                Some(g)
            ),
            Err(Error::BadNvfp4)
        );
        assert_eq!(
            dims(
                w,
                Meta {
                    dtype: DType::U8,
                    shape: &[4, 2]
                },
                g,
                Some(g)
            ),
            Err(Error::BadNvfp4)
        );
        assert_eq!(
            dims(
                w,
                s,
                Meta {
                    dtype: DType::F32,
                    shape: &[2]
                },
                None
            ),
            Err(Error::BadNvfp4)
        );
    }

    /// Upstream `nvfp4.zig:85`'s test: a hand-built `model.safetensors`
    /// folder, the four tensors marked used, and the codes decoded through
    /// `quant::nvfp4::reference`.
    #[test]
    fn a_linear_read_from_a_checkpoint_folder_decodes_as_core_quants_reference() {
        // n = 2, k = 32: codes 2 x 16 bytes, scales 2 x 2, two fp32 scalars
        let header = concat!(
            r#"{"l.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[0,32]},"#,
            r#""l.weight_scale":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[32,36]},"#,
            r#""l.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[36,40]},"#,
            r#""l.input_scale":{"dtype":"F32","shape":[],"data_offsets":[40,44]}}"#
        );
        let mut data = Vec::with_capacity(8 + header.len() + 44);
        data.extend_from_slice(&(header.len() as u64).to_le_bytes());
        data.extend_from_slice(header.as_bytes());
        let mut body = [0u8; 44];
        for (i, b) in body[..32].iter_mut().enumerate() {
            *b = ((i * 7 + 3) & 0xff) as u8; // every nibble value appears
        }
        body[32..36].copy_from_slice(&[0x38, 0x40, 0x30, 0xb8]); // 1.0, 2.0, 0.5, -1.0
        body[36..40].copy_from_slice(&0.25f32.to_le_bytes());
        body[40..44].copy_from_slice(&3.0f32.to_le_bytes());
        data.extend_from_slice(&body);

        let dir = std::env::temp_dir().join(format!("tf-core-nvfp4-linear-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.safetensors"), &data).unwrap();

        let ck = Checkpoint::open(&dir).unwrap();
        assert!(stored(&ck, "l"));
        assert!(!stored(&ck, "m"));
        let l = Linear::read(&ck, "l").unwrap();
        assert_eq!(ck.unused(), 0);
        assert_eq!(l.global, 0.25);
        let mut out = [0f64; 64];
        let weight_shape = [l.n, l.k / 2];
        let scale_shape = [l.n, l.k / GROUP];
        let h = quant_nvfp4::Host {
            weight: Tensor {
                dtype: DType::U8,
                shape: &weight_shape,
                data: l.codes,
            },
            scale: Tensor {
                dtype: DType::F8E4M3,
                shape: &scale_shape,
                data: l.scales,
            },
            global: std::slice::from_ref(&l.global),
        };
        quant_nvfp4::reference(&h, &mut out).unwrap();
        // byte 0 is 3: input 0 is code 3 (1.5), input 1 code 0; inputs 16.. take the second scale (2.0)
        assert_eq!(out[0], 1.5 * 1.0 * 0.25);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[16], quant_nvfp4::e2m1(body[8] & 0xf) * 2.0 * 0.25);
        assert_eq!(out[32 + 31], -quant_nvfp4::e2m1(body[16 + 15] >> 4) * 0.25); // row 1, scale -1.0
        ck.close();
        let _ = fs::remove_dir_all(&dir);
    }
}
