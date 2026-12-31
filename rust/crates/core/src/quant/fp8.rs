//! Block-FP8 weights (e4m3 codes, a scale_inv a 128 x 128 block) on the
//! host: code values and fp64 references.
//!
//! Port of `zig/src/core/quant/fp8.zig` (198 lines): the e4m3 code table and
//! its rounding, the block-scaled host view and its fp64 reference, the
//! ModelOpt scale reshaping, and the scale widening.

use crate::modelopt::Why;
use crate::quant::convert;
use crate::quant::types::{self, DType, Tensor};

/// Rows and columns one scale_inv entry covers.
pub const BLOCK: usize = 128;

/// What a kernel reads of a ModelOpt FP8 projection: the codes' address and
/// the projection's one scale (upstream fp8.zig:13 Matrix).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Matrix {
    pub codes: u64,
    pub scale: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub n: u32,
    pub k: u32,
    pub matrix: Matrix,
}

/// An e4m3 code's value; 0x7f and 0xff are NaN, as the GPU's conversion
/// reads them (upstream fp8.zig:18 e4m3).
pub fn e4m3(b: u8) -> f64 {
    if b & 0x7f == 0x7f {
        return f64::NAN;
    }
    let sign: f64 = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f64;
    sign * if e == 0 {
        m / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f64.powi(e - 7)
    }
}

/// x rounded to the nearest e4m3 value (ties to even), saturating at 448,
/// as an FP8 activation quantizer does (upstream fp8.zig:27 toE4m3).
pub fn to_e4m3(x: f64) -> f64 {
    let a = x.abs().min(448.0);
    if a == 0.0 {
        return 0.0;
    }
    // below 2^-6 the step is the subnormals' 2^-9
    let e = a.log2().floor().max(-6.0);
    let step = 2f64.powf(e - 3.0);
    let mut q = (a / step).round();
    if ((a / step - (a / step).trunc() - 0.5).abs() < 1e-12) && (q as i64) % 2 == 1 {
        q -= 1.0;
    }
    (q * step).min(448.0).copysign(x)
}

/// Stored e4m3 [..., N, K] and fp32/bf16/fp16 scales [..., ceil(N / 128),
/// ceil(K / 128)] (upstream fp8.zig:38 Host).
#[derive(Clone, Debug)]
pub struct Host<'a> {
    pub weight: Tensor<'a>,
    pub scale_inv: Tensor<'a>,
}

impl Host<'_> {
    /// The weight's whole element count (upstream fp8.zig:51 elements).
    pub fn elements(&self) -> usize {
        numel(&self.weight)
    }
}

fn numel(t: &Tensor<'_>) -> usize {
    t.shape.iter().product()
}

/// ModelOpt's FP8_PB_WO scales [Rb, 1, Cb, 1] as the [Rb, Cb] that
/// `reference` and the packers read: the same bytes (upstream fp8.zig:41
/// blockScales).
pub fn block_scales(t: &Tensor<'_>) -> Result<Tensor<'static>, types::Error> {
    if t.shape.len() == 2 {
        // the same bytes, the caller's lifetime (nothing is copied)
        let shape: &'static [usize] = Box::leak(t.shape.to_vec().into_boxed_slice());
        return Ok(Tensor {
            dtype: t.dtype,
            shape,
            data: unsafe { std::mem::transmute::<&[u8], &'static [u8]>(t.data) },
        });
    }
    if t.shape.len() != 4 || t.shape[1] != 1 || t.shape[3] != 1 {
        return Err(types::Error::UnexpectedTensor);
    }
    let shape: &'static [usize] = Box::leak(vec![t.shape[0], t.shape[2]].into_boxed_slice());
    Ok(Tensor {
        dtype: t.dtype,
        shape,
        data: unsafe { std::mem::transmute::<&[u8], &'static [u8]>(t.data) },
    })
}

/// fp64 dequantization of the host's rows (a stack's leading dimensions
/// folded), code * scale_inv, into `out` [rows, K] (upstream fp8.zig:56
/// reference).
pub fn reference(h: Host<'_>, out: &mut [f64]) -> Result<(), types::Error> {
    let rank = h.weight.shape.len();
    if rank < 2
        || h.scale_inv.shape.len() != rank
        || h.weight.dtype != DType::F8E4M3
        || !convert::table_dtype(h.scale_inv.dtype)
    {
        return Err(types::Error::UnexpectedTensor);
    }
    let n = h.weight.shape[rank - 2];
    let k = h.weight.shape[rank - 1];
    if n == 0 || k == 0 {
        return Err(types::Error::UnexpectedTensor);
    }
    for d in 0..rank - 2 {
        if h.weight.shape[d] == 0 || h.weight.shape[d] != h.scale_inv.shape[d] {
            return Err(types::Error::UnexpectedTensor);
        }
    }
    let nb = h.scale_inv.shape[rank - 2];
    let kb = h.scale_inv.shape[rank - 1];
    if nb != n.div_ceil(BLOCK) || kb != k.div_ceil(BLOCK) || out.len() != numel(&h.weight) {
        return Err(types::Error::UnexpectedTensor);
    }
    let stack = numel(&h.weight) / (n * k);
    if numel(&h.scale_inv) != stack * nb * kb {
        return Err(types::Error::UnexpectedTensor);
    }
    for e in 0..stack {
        for r in 0..n {
            for c in 0..k {
                let at = (e * n + r) * k + c;
                let s = convert::load(
                    h.scale_inv.dtype,
                    h.scale_inv.data,
                    (e * nb + r / BLOCK) * kb + c / BLOCK,
                );
                out[at] = e4m3(h.weight.data[at]) * s as f64;
            }
        }
    }
    Ok(())
}

/// The tensor beside `{module}.weight` that holds a block-FP8 projection's
/// scales.
pub const SCALE_TAIL: &str = "weight_scale_inv";

/// Scale blocks along a dimension of `n`: a last partial block takes a
/// scale of its own (upstream fp8.zig:79 blocks).
pub fn blocks(n: usize) -> usize {
    n.div_ceil(BLOCK)
}

/// A tensor source the format readers pull from (upstream's `store` with
/// its `get(name) !Tensor`).
pub trait Store {
    fn get(&self, name: &str) -> Result<Tensor<'_>, types::Error>;
}

/// `{module}.weight`, e4m3 [n, k] (upstream fp8.zig:84 weight).
pub fn weight<'a, S: Store>(
    store: &'a S,
    module: &str,
    n: usize,
    k: usize,
    why: Option<&mut Why>,
) -> Result<Tensor<'a>, types::Error> {
    checked(store, module, "weight", DType::F8E4M3, &[n, k], why)
}

/// `{module}.weight_scale_inv` of `dtype` [ceil(n/128), ceil(k/128)]
/// (upstream fp8.zig:89 scales).
pub fn scales<'a, S: Store>(
    store: &'a S,
    module: &str,
    n: usize,
    k: usize,
    dtype: DType,
    why: Option<&mut Why>,
) -> Result<Tensor<'a>, types::Error> {
    if !convert::table_dtype(dtype) {
        return Err(types::Error::UnexpectedTensor);
    }
    checked(store, module, SCALE_TAIL, dtype, &[blocks(n), blocks(k)], why)
}

/// A block-FP8 projection [n, k] as stored: views into the store's bytes,
/// nothing copied (upstream fp8.zig:95 read).
pub fn read<'a, S: Store>(
    store: &'a S,
    module: &str,
    n: usize,
    k: usize,
    dtype: DType,
    mut why: Option<&mut Why>,
) -> Result<Host<'a>, types::Error> {
    // the weight's refusal goes to the same reason slot as the scales' (upstream fp8.zig:95 read)
    let weight = weight(store, module, n, k, why.as_deref_mut())?;
    let scale_inv = scales(store, module, n, k, dtype, why)?;
    Ok(Host { weight, scale_inv })
}

/// An enum name as upstream's `{t}` prints it (lower-case header spelling).
fn dtype_text(dtype: DType) -> String {
    dtype.as_str().to_ascii_lowercase()
}

/// A shape as upstream's `{any}` prints a slice: `{ 2, 3 }`.
fn shape_text(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("{{ {} }}", dims.join(", "))
}

fn checked<'a, S: Store>(
    store: &'a S,
    module: &str,
    tail: &str,
    dtype: DType,
    shape: &[usize],
    mut why: Option<&mut Why>,
) -> Result<Tensor<'a>, types::Error> {
    let name = format!("{module}.{tail}");
    let t = store.get(&name)?;
    let size = shape[0]
        .checked_mul(shape[1])
        .ok_or(types::Error::UnexpectedTensor)?;
    if t.dtype == dtype && t.shape == shape && t.data.len() == size * dtype.size() {
        return Ok(t);
    }
    let reason = if t.dtype == dtype && t.shape == shape {
        format!(
            "{name}: {} bytes, {} {} needs {}",
            t.data.len(),
            dtype_text(dtype),
            shape_text(shape),
            size * dtype.size()
        )
    } else {
        format!(
            "{name}: {} {}, expected {} {}",
            dtype_text(t.dtype),
            shape_text(t.shape),
            dtype_text(dtype),
            shape_text(shape)
        )
    };
    if let Some(w) = why.as_mut() {
        w.set(reason);
    } else {
        eprintln!("{reason}");
    }
    Err(types::Error::UnexpectedTensor)
}

/// The scale_inv as f32 into `out`: exact (f32 bit for bit), an f16 NaN
/// stays a NaN; `finite` refuses NaN and infinity (upstream fp8.zig:115
/// widen).
pub fn widen(scale_inv: &Tensor<'_>, out: &mut [f32], finite: bool) -> Result<(), WidenError> {
    let dtype = scale_inv.dtype;
    if !convert::table_dtype(dtype)
        || out.len() != numel(scale_inv)
        || scale_inv.data.len() != out.len() * dtype.size()
    {
        return Err(WidenError::UnexpectedTensor);
    }
    for (i, v) in out.iter_mut().enumerate() {
        if dtype == DType::F32 {
            // NaN payloads too
            *v = f32::from_le_bytes(scale_inv.data[4 * i..][..4].try_into().expect("4 bytes"));
        } else {
            *v = convert::load(dtype, scale_inv.data, i);
        }
        if finite && !v.is_finite() {
            return Err(WidenError::UnsupportedQuantization);
        }
    }
    Ok(())
}

/// The widening's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidenError {
    UnexpectedTensor,
    UnsupportedQuantization,
}

impl std::fmt::Display for WidenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WidenError::UnexpectedTensor => "UnexpectedTensor",
            WidenError::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for WidenError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_codes_and_their_rounding() {
        // upstream fp8.zig:130's test
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0xc0), -2.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x01), 2f64.powi(-9));
        assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
        for i in 0..256u32 {
            let b = i as u8;
            if b & 0x7f == 0x7f {
                continue;
            }
            assert_eq!(e4m3(b), to_e4m3(e4m3(b)));
        }
        assert_eq!(to_e4m3(1.0625), 1.0); // halfway between 1 and 1.125: to even
        assert_eq!(to_e4m3(1.1875), 1.25);
        assert_eq!(to_e4m3(-1e6), -448.0);
    }

    #[test]
    fn a_block_fp8_stack_against_hand_decoded_values() {
        // upstream fp8.zig:146's test
        let mut codes = [0x38u8; 2 * 2 * 130];
        codes[129] = 0xc0;
        codes[260 + 130 + 128] = 0x40;
        let inv: [f32; 4] = [0.5, 4.0, 1.0, 8.0];
        let inv_bytes: Vec<u8> = inv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = Host {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[2, 2, 130],
                data: &codes,
            },
            scale_inv: Tensor {
                dtype: DType::F32,
                shape: &[2, 1, 2],
                data: &inv_bytes,
            },
        };
        let mut out = vec![0f64; codes.len()];
        reference(h, &mut out).unwrap();
        assert_eq!(out[0], 0.5);
        assert_eq!(out[129], -8.0);
        assert_eq!(out[260], 1.0);
        assert_eq!(out[260 + 130 + 128], 16.0);
    }

    #[test]
    fn modelopts_block_scales_read_as_two_dimensions() {
        // upstream fp8.zig:164's test
        let mut codes = [0x38u8; 2 * 130];
        codes[129] = 0xc0;
        let inv: [f32; 2] = [0.5, 4.0];
        let inv_bytes: Vec<u8> = inv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scale = Tensor {
            dtype: DType::F32,
            shape: &[1, 1, 2, 1],
            data: &inv_bytes,
        };
        let h = Host {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[2, 130],
                data: &codes,
            },
            scale_inv: block_scales(&scale).unwrap(),
        };
        let mut out = vec![0f64; codes.len()];
        reference(h, &mut out).unwrap();
        assert_eq!(out[0], 0.5);
        assert_eq!(out[129], -8.0);
        let wide = Tensor {
            dtype: DType::F32,
            shape: &[1, 2, 1, 1],
            data: &inv_bytes,
        };
        assert!(matches!(block_scales(&wide), Err(types::Error::UnexpectedTensor)));
    }

    #[test]
    fn a_reference_refuses_an_unsupported_f64_scale_before_loading_it() {
        // upstream fp8.zig:181's test
        let codes = [0x38u8];
        let inv = [1f64];
        let inv_bytes: Vec<u8> = inv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = Host {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[1, 1],
                data: &codes,
            },
            scale_inv: Tensor {
                dtype: DType::F64,
                shape: &[1, 1],
                data: &inv_bytes,
            },
        };
        let mut out = [0f64; 1];
        assert_eq!(reference(h, &mut out), Err(types::Error::UnexpectedTensor));
    }

    #[test]
    fn a_reference_refuses_an_empty_projection() {
        // upstream fp8.zig:192's test
        let h = Host {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[0, 1],
                data: &[],
            },
            scale_inv: Tensor {
                dtype: DType::F32,
                shape: &[0, 1],
                data: &[],
            },
        };
        assert_eq!(reference(h, &mut []), Err(types::Error::UnexpectedTensor));
    }
}
