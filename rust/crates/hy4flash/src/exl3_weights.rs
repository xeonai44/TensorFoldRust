//! Split routed experts from the standard Hy4-flash EXL3 checkpoint.
//!
//! Port of `zig/src/families/hy4_flash/exl3_weights.zig` (386 lines). The
//! upstream `anytype` header source becomes the safe [`Source`] trait; the
//! tensors, geometry and reference decoder ride the core's EXL3 modules.

use tensorfold_core::exl3_format::{self, Codebook, Width};
use tensorfold_core::exl3_layout::{self, Group};
use tensorfold_core::exl3_load::Parts;
use tensorfold_core::quant::convert;
use tensorfold_safetensors::{DType, Tensor};

/// Every refusal this module's checks raise (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnsupportedHy4Expert,
    UnsupportedHy4Linear,
    BadHy4Trellis,
    BadHy4ExpertScales,
    BadHy4ExpertMarker,
    BadHy4LinearShape,
    NonFiniteHy4Bf16,
    InexactHy4Bf16,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnsupportedHy4Expert => "UnsupportedHy4Expert",
            Error::UnsupportedHy4Linear => "UnsupportedHy4Linear",
            Error::BadHy4Trellis => "BadHy4Trellis",
            Error::BadHy4ExpertScales => "BadHy4ExpertScales",
            Error::BadHy4ExpertMarker => "BadHy4ExpertMarker",
            Error::BadHy4LinearShape => "BadHy4LinearShape",
            Error::NonFiniteHy4Bf16 => "NonFiniteHy4Bf16",
            Error::InexactHy4Bf16 => "InexactHy4Bf16",
        })
    }
}

impl std::error::Error for Error {}

/// The header-only source the readers check names and tensors against
/// (upstream's `anytype`).
pub trait Source<'a> {
    fn has(&self, name: &str) -> bool;
    fn get(&self, name: &str) -> Result<Tensor<'a>, Error>;
}

/// One projection's tensors and EXL3 geometry.
///
/// Upstream: `exl3_weights.zig:6  pub const Projection`.
#[derive(Clone, Debug)]
pub struct Projection<'a> {
    pub parts: Parts<'a>,
    pub geometry: Group,
}

/// One expert's gate, up and down projections.
///
/// Upstream: `exl3_weights.zig:11  pub const Expert`.
#[derive(Clone, Debug)]
pub struct Expert<'a> {
    pub gate: Projection<'a>,
    pub up: Projection<'a>,
    pub down: Projection<'a>,
}

/// Upstream: `exl3_weights.zig:13  pub fn readExpert`.
pub fn read_expert<'a>(
    source: &impl Source<'a>,
    layer: usize,
    expert: usize,
    latent: usize,
    intermediate: usize,
) -> Result<Expert<'a>, Error> {
    Ok(Expert {
        gate: read(source, layer, expert, "gate", latent, intermediate)?,
        up: read(source, layer, expert, "up", latent, intermediate)?,
        down: read(source, layer, expert, "down", intermediate, latent)?,
    })
}

fn read<'a>(
    source: &impl Source<'a>,
    layer: usize,
    expert: usize,
    name: &str,
    k: usize,
    n: usize,
) -> Result<Projection<'a>, Error> {
    let prefix = format!("model.layers.{layer}.mlp.experts.{expert}.{name}_proj");
    for suffix in ["mcg", "bias", "weight", "su", "sv"] {
        if source.has(&format!("{prefix}.{suffix}")) {
            return Err(Error::UnsupportedHy4Expert);
        }
    }
    validate(
        tensor(source, &prefix, "trellis")?,
        tensor(source, &prefix, "suh")?,
        tensor(source, &prefix, "svh")?,
        tensor(source, &prefix, "mul1")?,
        k,
        n,
    )
}

fn tensor<'a>(
    source: &impl Source<'a>,
    prefix: &str,
    suffix: &str,
) -> Result<Tensor<'a>, Error> {
    source.get(&format!("{prefix}.{suffix}"))
}

fn validate<'a>(
    trellis: Tensor<'a>,
    suh: Tensor<'a>,
    svh: Tensor<'a>,
    marker: Tensor<'a>,
    k: usize,
    n: usize,
) -> Result<Projection<'a>, Error> {
    if trellis.dtype != DType::I16 || trellis.rank() != 3 || k % 128 != 0 || n % 128 != 0 {
        return Err(Error::BadHy4Trellis);
    }
    let g = Group::from_shape(trellis.shape).map_err(|_| Error::BadHy4Trellis)?;
    if g.k() as usize != k || g.n() as usize != n || trellis.data.len() as u64 != g.trellis_bytes() {
        return Err(Error::BadHy4Trellis);
    }
    if !suh.is(DType::F16, &[k])
        || !svh.is(DType::F16, &[n])
        || suh.data.len() != 2 * k
        || svh.data.len() != 2 * n
    {
        return Err(Error::BadHy4ExpertScales);
    }
    if (!marker.is(DType::I32, &[]) && !marker.is(DType::I32, &[1]))
        || marker.data.len() != 4
    {
        return Err(Error::BadHy4ExpertMarker);
    }
    let magic = u32::from_le_bytes([
        marker.data[0],
        marker.data[1],
        marker.data[2],
        marker.data[3],
    ]);
    if exl3_layout::from_marker(magic) != Ok(Codebook::Mul1) {
        return Err(Error::BadHy4ExpertMarker);
    }
    Ok(Projection {
        parts: Parts {
            trellis,
            suh,
            svh,
            bias: None,
            suh_packed: false,
        },
        geometry: g,
    })
}

/// Whether `prefix` is a full-EXL3 dense group: the trellis is the group's
/// marker tensor.
///
/// Upstream: `exl3_weights.zig:75  pub fn hasLinear`.
pub fn has_linear<'a>(source: &impl Source<'a>, prefix: &str) -> bool {
    source.has(&format!("{prefix}.trellis"))
}

/// One dense projection: the expert's tensor set, outputs padded to whole
/// 128-column blocks.
///
/// Upstream: `exl3_weights.zig:82  pub fn readLinear`.
pub fn read_linear<'a>(
    source: &impl Source<'a>,
    prefix: &str,
    k: usize,
    n_logical: usize,
) -> Result<Projection<'a>, Error> {
    if k == 0 || k % 128 != 0 || n_logical == 0 {
        return Err(Error::BadHy4LinearShape);
    }
    if n_logical > usize::MAX - 127 {
        return Err(Error::BadHy4LinearShape);
    }
    for suffix in ["mcg", "bias", "weight", "su", "sv"] {
        if source.has(&format!("{prefix}.{suffix}")) {
            return Err(Error::UnsupportedHy4Linear);
        }
    }
    // kv_a_proj_with_mqa stores 640 columns for its logical 576:
    // alignForward gives the stored width.
    let n_stored = n_logical.div_ceil(128) * 128;
    validate(
        tensor(source, prefix, "trellis")?,
        tensor(source, prefix, "suh")?,
        tensor(source, prefix, "svh")?,
        tensor(source, prefix, "mul1")?,
        k,
        n_stored,
    )
}

fn halves_into_i16(dst: &mut [i16], bytes: &[u8]) {
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
    }
}

fn halves_into_u16(dst: &mut [u16], bytes: &[u8]) {
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
    }
}

/// The group as torch's row-major [n_logical, k] BF16; the load refuses if
/// any decoder value is not exact.
///
/// Upstream: `exl3_weights.zig:106  pub fn dequantizeBf16RowMajor`.
pub fn dequantize_bf16_row_major(
    p: &Projection<'_>,
    n_logical: usize,
) -> Result<Vec<u16>, Error> {
    let k = p.geometry.k() as usize;
    let n_stored = p.geometry.n() as usize;
    if k == 0
        || k % 128 != 0
        || n_stored == 0
        || n_stored % 128 != 0
        || n_logical == 0
        || n_logical > n_stored
    {
        return Err(Error::BadHy4LinearShape);
    }
    let elems = k.checked_mul(n_stored).ok_or(Error::BadHy4LinearShape)?;
    let words = usize::try_from(p.geometry.trellis_bytes() / 2)
        .map_err(|_| Error::BadHy4Trellis)?;
    let suh_bytes = 2usize.checked_mul(k).ok_or(Error::BadHy4LinearShape)?;
    let svh_bytes = 2usize
        .checked_mul(n_stored)
        .ok_or(Error::BadHy4LinearShape)?;
    if p.parts.trellis.data.len() != words * 2 {
        return Err(Error::BadHy4Trellis);
    }
    if p.parts.suh.data.len() != suh_bytes || p.parts.svh.data.len() != svh_bytes {
        return Err(Error::BadHy4ExpertScales);
    }
    let mut trellis = vec![0i16; words];
    let mut suh = vec![0u16; k];
    let mut svh = vec![0u16; n_stored];
    halves_into_i16(&mut trellis, p.parts.trellis.data);
    halves_into_u16(&mut suh, p.parts.suh.data);
    halves_into_u16(&mut svh, p.parts.svh.data);
    let mut dq = vec![0f64; elems];
    let scratch_elems = 2usize.checked_mul(elems).ok_or(Error::BadHy4LinearShape)?;
    let mut scratch = vec![0f64; scratch_elems];
    exl3_format::dequantize(
        Width {
            halves: p.geometry.k2() as u16,
        },
        Codebook::Mul1,
        &trellis,
        p.geometry.k_tiles as usize,
        p.geometry.n_tiles as usize,
        &suh,
        &svh,
        &mut dq,
        &mut scratch,
    );
    bf16_row_major(&dq, k, n_stored, n_logical)
}

/// One BF16 word only where widening it back reproduces `v`'s f64 bits
/// exactly, signed zero included.
fn exact_bf16(v: f64) -> Result<u16, Error> {
    if !v.is_finite() {
        return Err(Error::NonFiniteHy4Bf16);
    }
    let bits = convert::bf16(v as f32);
    let widened = f32::from_bits(u32::from(bits) << 16);
    let back = f64::from(widened);
    if back.to_bits() != v.to_bits() {
        return Err(Error::InexactHy4Bf16);
    }
    Ok(bits)
}

/// The reference decoder's [k, n_stored] f64 matrix as [n_logical, k] BF16,
/// refusing every inexact element.
fn bf16_row_major(
    dq: &[f64],
    k: usize,
    n_stored: usize,
    n_logical: usize,
) -> Result<Vec<u16>, Error> {
    let elems = k.checked_mul(n_stored).ok_or(Error::BadHy4LinearShape)?;
    if n_logical == 0 || n_logical > n_stored || dq.len() != elems {
        return Err(Error::BadHy4LinearShape);
    }
    // dequantize lays out W[k * n_stored + col]; mla_weights.splitBf16 wants [n_logical, k].
    let mut out = vec![0u16; n_logical * k];
    for row in 0..n_logical {
        for col in 0..k {
            out[row * k + col] = exact_bf16(dq[col * n_stored + row])?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed<'a>(
        dtype: DType,
        shape: &'a [usize],
        bytes: &'a [u8],
    ) -> Tensor<'a> {
        Tensor {
            dtype,
            shape,
            data: bytes,
        }
    }

    struct Named<'a> {
        names: &'a [&'a str],
        tensors: &'a [Tensor<'a>],
    }

    impl<'a> Source<'a> for Named<'a> {
        fn has(&self, name: &str) -> bool {
            self.names.contains(&name)
        }

        fn get(&self, name: &str) -> Result<Tensor<'a>, Error> {
            self.names
                .iter()
                .zip(self.tensors)
                .find(|(n, _)| **n == name)
                .map(|(_, t)| t.clone())
                .ok_or(Error::MissingTensor)
        }
    }

    /// Upstream: `exl3_weights.zig:169`.
    #[test]
    fn hy4_orders_exl3_axes_as_input_then_output_and_requires_fp16_scales_and_mul1() {
        let words = [0u8; 8 * 16 * 64 * 2];
        let input = [0u8; 128 * 2];
        let output = [0u8; 256 * 2];
        let magic = [0x2d, 0xd1, 0xdc, 0x83];
        let s_trellis = [8usize, 16, 64];
        let s_in = [128usize];
        let s_out = [256usize];
        let s_one = [1usize];
        let s_none: [usize; 0] = [];
        let trellis = fixed(DType::I16, &s_trellis, &words);
        let suh = fixed(DType::F16, &s_in, &input);
        let svh = fixed(DType::F16, &s_out, &output);
        let marker = fixed(DType::I32, &s_one, &magic);
        let p = validate(trellis.clone(), suh.clone(), svh.clone(), marker.clone(), 128, 256).unwrap();
        assert_eq!(8, p.geometry.k2());
        let _ = validate(trellis.clone(), suh.clone(), svh.clone(), fixed(DType::I32, &s_none, &magic), 128, 256).unwrap();
        assert_eq!(
            Err(Error::BadHy4Trellis),
            validate(trellis.clone(), suh.clone(), svh.clone(), marker.clone(), 256, 128).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadHy4ExpertScales),
            validate(trellis.clone(), suh.clone(), suh.clone(), marker.clone(), 128, 256).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadHy4ExpertMarker),
            validate(trellis.clone(), suh.clone(), svh.clone(), fixed(DType::U32, &s_one, &magic), 128, 256)
                .map(|_| ())
        );
        let wrong = [0xedu8, 0x1f, 0xac, 0xcb];
        assert_eq!(
            Err(Error::BadHy4ExpertMarker),
            validate(trellis, suh, svh, fixed(DType::I32, &s_none, &wrong), 128, 256)
                .map(|_| ())
        );
    }

    const GROUP_MAGIC: [u8; 4] = [0x2d, 0xd1, 0xdc, 0x83];
    const WRONG_MAGIC: [u8; 4] = [0xed, 0x1f, 0xac, 0xcb];

    /// Upstream: `exl3_weights.zig:194`.
    #[test]
    fn has_linear_keys_on_the_trellis_alone() {
        let words = [0u8; 8 * 8 * 32 * 2];
        let scales = [0u8; 128 * 2];
        let s_words = [8usize, 8, 32];
        let s_scales = [128usize];
        let s_none: [usize; 0] = [];
        let tensors = [
            fixed(DType::I16, &s_words, &words),
            fixed(DType::F16, &s_scales, &scales),
            fixed(DType::F16, &s_scales, &scales),
            fixed(DType::I32, &s_none, &GROUP_MAGIC),
        ];
        let src = Named {
            names: &["p.trellis", "p.suh", "p.svh", "p.mul1"],
            tensors: &tensors,
        };
        assert!(has_linear(&src, "p"));
        assert!(!has_linear(&src, "q"));
        assert_eq!(Err(Error::MissingTensor), tensor(&src, "q", "trellis").map(|_| ()));
    }

    /// Upstream: `exl3_weights.zig:215`.
    #[test]
    fn read_linear_takes_the_exact_128_multiple_pads_576_to_640_and_refuses_stray_suffixes() {
        let words = [0u8; 8 * 8 * 32 * 2];
        let scales = [0u8; 128 * 2];
        let scales_640 = [0u8; 640 * 2];
        let words_640 = [0u8; 8 * 40 * 32 * 2];
        let s_8_8 = [8usize, 8, 32];
        let s_8_40 = [8usize, 40, 32];
        let s_128 = [128usize];
        let s_640 = [640usize];
        let s_none: [usize; 0] = [];
        let i16_8_8 = fixed(DType::I16, &s_8_8, &words);
        let i16_8_40 = fixed(DType::I16, &s_8_40, &words_640);
        let f16_128 = fixed(DType::F16, &s_128, &scales);
        let f16_640 = fixed(DType::F16, &s_640, &scales_640);
        let mul1 = fixed(DType::I32, &s_none, &GROUP_MAGIC);

        let exact_tensors = [i16_8_8.clone(), f16_128.clone(), f16_128.clone(), mul1.clone()];
        let exact = Named {
            names: &["p.trellis", "p.suh", "p.svh", "p.mul1"],
            tensors: &exact_tensors,
        };
        let p = read_linear(&exact, "p", 128, 128).unwrap();
        assert_eq!(128, p.geometry.k());
        assert_eq!(128, p.geometry.n());

        let pad_tensors = [i16_8_40, f16_128.clone(), f16_640, mul1.clone()];
        let pad = Named {
            names: &["kv_a.trellis", "kv_a.suh", "kv_a.svh", "kv_a.mul1"],
            tensors: &pad_tensors,
        };
        let q = read_linear(&pad, "kv_a", 128, 576).unwrap();
        assert_eq!(40, q.geometry.n_tiles);
        assert_eq!(640, q.geometry.n());
        assert_eq!(4, q.geometry.k2());

        let bad_marker_tensors = [
            i16_8_8.clone(),
            f16_128.clone(),
            f16_128.clone(),
            fixed(DType::I32, &s_none, &WRONG_MAGIC),
        ];
        let bad_marker = Named {
            names: &["p.trellis", "p.suh", "p.svh", "p.mul1"],
            tensors: &bad_marker_tensors,
        };
        assert_eq!(
            Err(Error::BadHy4ExpertMarker),
            read_linear(&bad_marker, "p", 128, 128).map(|_| ())
        );

        let bad_dim_tensors = [
            fixed(DType::I16, &[8, 9, 32], &[0u8; 0]),
            f16_128.clone(),
            f16_128.clone(),
            mul1,
        ];
        let bad_dim = Named {
            names: &["p.trellis", "p.suh", "p.svh", "p.mul1"],
            tensors: &bad_dim_tensors,
        };
        assert_eq!(
            Err(Error::BadHy4Trellis),
            read_linear(&bad_dim, "p", 128, 128).map(|_| ())
        );

        assert_eq!(
            Err(Error::BadHy4LinearShape),
            read_linear(&exact, "p", 100, 128).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadHy4LinearShape),
            read_linear(&exact, "p", 128, 0).map(|_| ())
        );

        let strays = [
            ("p.weight", Error::UnsupportedHy4Linear),
            ("p.bias", Error::UnsupportedHy4Linear),
        ];
        for (extra, want) in strays {
            let stray = Stray {
                base: &exact,
                extra,
            };
            assert_eq!(Err(want), read_linear(&stray, "p", 128, 128).map(|_| ()));
        }
    }

    struct Stray<'a, 'b> {
        base: &'b Named<'a>,
        extra: &'a str,
    }

    impl<'a> Source<'a> for Stray<'a, '_> {
        fn has(&self, name: &str) -> bool {
            name == self.extra || self.base.has(name)
        }

        fn get(&self, name: &str) -> Result<Tensor<'a>, Error> {
            self.base.get(name)
        }
    }

    /// Upstream: `exl3_weights.zig:267`.
    #[test]
    fn read_linear_refuses_an_n_logical_whose_128_column_alignment_would_overflow() {
        let src = Named {
            names: &[],
            tensors: &[],
        };
        assert_eq!(
            Err(Error::BadHy4LinearShape),
            read_linear(&src, "p", 128, usize::MAX).map(|_| ())
        );
    }

    /// Upstream: `exl3_weights.zig:286`.
    #[test]
    fn exact_bf16_keeps_an_exact_nonzero_value_and_signed_zero_and_refuses_lossy_or_nonfinite_values() {
        assert_eq!(Ok(0x3FC0), exact_bf16(1.5));
        assert_eq!(Ok(0xC000), exact_bf16(-2.0));
        assert_eq!(Ok(0x0000), exact_bf16(0.0));
        assert_eq!(Ok(0x8000), exact_bf16(f64::from_bits(0x8000_0000_0000_0000)));
        assert_eq!(Ok(0x3380), exact_bf16(2f64.powi(-24))); // normal in bf16
        assert_eq!(Err(Error::InexactHy4Bf16), exact_bf16(1.0 + 2f64.powi(-9)));
        assert_eq!(Err(Error::InexactHy4Bf16), exact_bf16(1.0 + 2f64.powi(-8)));
        assert_eq!(
            Err(Error::InexactHy4Bf16),
            exact_bf16(1.0 + 3.0 * 2f64.powi(-8))
        );
        assert_eq!(Err(Error::InexactHy4Bf16), exact_bf16(1.0 + 2f64.powi(-30)));
        assert_eq!(Err(Error::InexactHy4Bf16), exact_bf16(65504.0));
        assert_eq!(Err(Error::NonFiniteHy4Bf16), exact_bf16(f64::INFINITY));
        assert_eq!(Err(Error::NonFiniteHy4Bf16), exact_bf16(f64::NAN));
    }

    /// Upstream: `exl3_weights.zig:306`.
    #[test]
    fn bf16_row_major_transposes_the_fp64_reference_truncates_the_pad_and_keeps_exact_values() {
        let k: usize = 128;
        let n_stored: usize = 256;
        let n_logical: usize = 200;
        let negative_zero = f64::from_bits(0x8000_0000_0000_0000);
        let mut dq = vec![0f64; k * n_stored];
        for col in 0..k {
            for row in 0..n_stored {
                dq[col * n_stored + row] = ((row * 7 + col) % 200) as f64;
            }
        }
        dq[3 * n_stored + 5] = negative_zero;
        // Inexact values in the ignored padded columns are never read:
        // truncation precedes the exactness check.
        dq[7 * n_stored + n_logical] = 1.0 + 2f64.powi(-9);
        dq[9 * n_stored + n_stored - 1] = 1.0 + 3.0 * 2f64.powi(-8);

        let got = bf16_row_major(&dq, k, n_stored, n_logical).unwrap();
        assert_eq!(n_logical * k, got.len());
        for row in 0..n_logical {
            for col in 0..k {
                let want: u16 = if col == 3 && row == 5 {
                    0x8000
                } else {
                    convert::bf16(dq[col * n_stored + row] as f32)
                };
                assert_eq!(want, got[row * k + col]);
            }
        }
        assert_eq!(
            Err(Error::BadHy4LinearShape),
            bf16_row_major(&dq, k, n_stored, n_stored + 16).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadHy4LinearShape),
            bf16_row_major(&dq[1..], k, n_stored, n_logical).map(|_| ())
        );

        let mut bad = dq.clone();
        bad[7 * n_stored + 9] = 1.0 + 2f64.powi(-9);
        assert_eq!(
            Err(Error::InexactHy4Bf16),
            bf16_row_major(&bad, k, n_stored, n_logical).map(|_| ())
        );
    }

    const S_TRELLIS: [usize; 3] = [8, 16, 32];
    const S_K: [usize; 1] = [128];
    const S_N: [usize; 1] = [256];

    struct Packed {
        trellis: Vec<u8>,
        suh: Vec<u8>,
        svh: Vec<u8>,
    }

    impl Packed {
        fn projection(&self) -> Projection<'_> {
            Projection {
                parts: Parts {
                    trellis: fixed(DType::I16, &S_TRELLIS, &self.trellis),
                    suh: fixed(DType::F16, &S_K, &self.suh),
                    svh: fixed(DType::F16, &S_N, &self.svh),
                    bias: None,
                    suh_packed: false,
                },
                geometry: Group::from_shape(&S_TRELLIS).unwrap(),
            }
        }
    }

    fn packed_fixture(svh_bits: u16) -> Packed {
        let k: usize = 128;
        let n_stored: usize = 256;
        let words = k / 16 * (n_stored / 16) * 32;
        let mut trellis = vec![0u8; words * 2];
        for i in 0..words {
            let v = ((i.wrapping_mul(2654435761)) & 0xffff) as u16;
            trellis[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        let mut suh = vec![0u8; 2 * k];
        let mut svh = vec![0u8; 2 * n_stored];
        for i in 0..k {
            suh[i * 2..i * 2 + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        for i in 0..n_stored {
            svh[i * 2..i * 2 + 2].copy_from_slice(&svh_bits.to_le_bytes());
        }
        Packed { trellis, suh, svh }
    }

    /// Upstream: `exl3_weights.zig:361`.
    #[test]
    fn dequantize_bf16_row_major_accepts_an_exact_aligned_zero_projection() {
        let n_logical: usize = 200;
        let f = packed_fixture(0x0000); // svh +0.0: every product is a signed zero
        let p = f.projection();
        let got = dequantize_bf16_row_major(&p, n_logical).unwrap();
        assert_eq!(n_logical * 128, got.len());
        for word in got {
            assert_eq!(0, word & 0x7fff);
        }
    }

    /// Upstream: `exl3_weights.zig:374`.
    #[test]
    fn dequantize_bf16_row_major_refuses_decoder_output_that_bf16_cannot_hold_exactly() {
        let f = packed_fixture(0xbc00); // svh -0.5: the rotated decode is not BF16-representable
        let p = f.projection();
        assert_eq!(
            Err(Error::InexactHy4Bf16),
            dequantize_bf16_row_major(&p, 200).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadHy4LinearShape),
            dequantize_bf16_row_major(&p, 256 + 16).map(|_| ())
        );
    }
}
