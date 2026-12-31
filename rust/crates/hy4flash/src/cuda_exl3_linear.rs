//! Host checks for Hy4-flash's dense EXL3 linear: the F16 router
//! conversion, the padded-row slice descriptor and the linear's shape gate.
//!
//! Port of the host subset of `zig/src/families/hy4_flash/cuda_exl3_linear.zig`
//! (154 lines): `OutDType`, `Exl3`, `Linear`, `paddedSlice`, `sliceCopy`,
//! `exactRouterBits` and `f16BytesToBf16`. The device `run`/`reserve`/`load`/
//! `loadRouter` calls stay with the unported CUDA driver and uploader.
//!
//! Labelled adaptations: Zig's `f16` parameter is passed as the exact `f64`
//! value (Rust's `f16` primitive is unstable; `tensorfold_core::exl3_format::
//! f64_of_f16_bits` decodes the bits); `cuda.abi.Memcpy2D` is the host
//! [`SliceCopy`] with the same fields plus the device-to-device type tags
//! (2) the upstream struct defaults to; `cuda.exl3.Weight` is
//! `tensorfold_cuda::exl3::Weight`.

use tensorfold_core::quant::convert;
use tensorfold_cuda::exl3::Weight;

/// y's element type, as both `cuda.vit.Gemms` and `cuda.exl3.Dense` take it
/// (`cuda_exl3_linear.zig:8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutDType {
    Bf16,
    F32,
}

/// Bytes an output element takes, for the strided row slice's pitches
/// (`cuda_exl3_linear.zig:11  fn elemBytes`).
fn elem_bytes(out: OutDType) -> usize {
    match out {
        OutDType::Bf16 => 2,
        OutDType::F32 => 4,
    }
}

/// One uploaded EXL3 group and the widths its rows are written at
/// (`cuda_exl3_linear.zig:16  pub const Exl3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exl3 {
    pub weight: Weight,
    pub out_logical: usize,
    pub out_padded: usize,
}

/// One Hy4-flash dense linear: a device pointer to a plain BF16 weight, or
/// the stored EXL3 group (`cuda_exl3_linear.zig:18  pub const Linear`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linear {
    /// Device pointer to `[n_logical, k]` BF16 for `cuda.vit.Gemms`.
    Bf16(u64),
    /// The stored EXL3 group; its width may exceed the logical one (kv_a:
    /// 576 of 640).
    Exl3(Exl3),
}

/// Why a linear's padded slice or router row is refused (upstream's error
/// names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4RouterWeight,
    InexactHy4RouterWeight,
    NonFiniteHy4RouterWeight,
    Exl3Shape,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadHy4RouterWeight => "BadHy4RouterWeight",
            Error::InexactHy4RouterWeight => "InexactHy4RouterWeight",
            Error::NonFiniteHy4RouterWeight => "NonFiniteHy4RouterWeight",
            Error::Exl3Shape => "Exl3Shape",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl Linear {
    /// Whether this projection needs the padded-to-logical slice, with its
    /// geometry checked (`cuda_exl3_linear.zig:28  Linear.paddedSlice`).
    ///
    /// # Errors
    /// [`Error::Exl3Shape`] when the logical width, k or stored width does
    /// not match the group.
    pub fn padded_slice(&self, n_logical: usize, k: usize) -> Result<bool, Error> {
        let Linear::Exl3(e) = self else {
            return Ok(false);
        };
        if e.out_logical != n_logical {
            return Err(Error::Exl3Shape);
        }
        if e.weight.k as usize != k {
            return Err(Error::Exl3Shape);
        }
        if e.out_padded != e.weight.n as usize {
            return Err(Error::Exl3Shape);
        }
        if e.out_padded < e.out_logical {
            return Err(Error::Exl3Shape);
        }
        Ok(e.out_padded != e.out_logical)
    }
}

/// Module-level spelling so both `linear.padded_slice(...)` and
/// `padded_slice(&linear, ...)` compile, as upstream's
/// `pub const paddedSlice = Linear.paddedSlice` (`cuda_exl3_linear.zig:88`).
///
/// # Errors
/// [`Error::Exl3Shape`] when the logical width, k or stored width does not
/// match the group.
pub fn padded_slice(linear: &Linear, n_logical: usize, k: usize) -> Result<bool, Error> {
    linear.padded_slice(n_logical, k)
}

/// The `CUDA_MEMCPY2D` row slice from `[rows, out_padded]` to
/// `[rows, out_logical]` (`cuda_exl3_linear.zig:80  pub fn sliceCopy`).
///
/// Labelled adaptation: the host struct carries the same fields as
/// `cuda.abi.Memcpy2D`, with the source/destination memory-type tags (2,
/// device) that upstream's struct defaults set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceCopy {
    pub src: u64,
    pub src_pitch: usize,
    pub dst: u64,
    pub dst_pitch: usize,
    pub width: usize,
    pub height: usize,
    pub src_type: i32,
    pub dst_type: i32,
}

/// Device-to-device memory type tag in `CUDA_MEMCPY2D`.
const MEMCPY_D2D: i32 = 2;

/// One row slice copy descriptor (`cuda_exl3_linear.zig:80  pub fn sliceCopy`).
#[must_use]
pub fn slice_copy(
    pad_scratch: u64,
    y: u64,
    rows: usize,
    out_logical: usize,
    out_padded: usize,
    elem_bytes: usize,
) -> SliceCopy {
    SliceCopy {
        src: pad_scratch,
        src_pitch: out_padded * elem_bytes,
        dst: y,
        dst_pitch: out_logical * elem_bytes,
        width: out_logical * elem_bytes,
        height: rows,
        src_type: MEMCPY_D2D,
        dst_type: MEMCPY_D2D,
    }
}

/// One F16 value (as its exact `f64` value) as BF16 only where widening the
/// BF16 bits back reproduces it exactly; signed zero survives
/// (`cuda_exl3_linear.zig:131  pub fn exactRouterBits`).
///
/// # Errors
/// [`Error::NonFiniteHy4RouterWeight`] for a non-finite value,
/// [`Error::InexactHy4RouterWeight`] when BF16 would round it.
pub fn exact_router_bits(v: f64) -> Result<u16, Error> {
    if !v.is_finite() {
        return Err(Error::NonFiniteHy4RouterWeight);
    }
    let bits = convert::bf16(v as f32);
    let widened = f32::from_bits(u32::from(bits) << 16);
    let back = f64::from(widened);
    let source = v;
    if back.to_bits() != source.to_bits() {
        return Err(Error::InexactHy4RouterWeight);
    }
    Ok(bits)
}

/// A little-endian F16 word as its exact `f64` value (upstream `f16At` plus
/// the widening `@floatCast`).
fn f16_value(bits: u16) -> f64 {
    tensorfold_core::exl3_format::f64_of_f16_bits(bits)
}

/// Little-endian F16 bytes to BF16 words: every element is validated before
/// any word is written (`cuda_exl3_linear.zig:142  pub fn f16BytesToBf16`).
///
/// # Errors
/// [`Error::BadHy4RouterWeight`] for an odd byte length or a mismatched
/// destination, and the router refusals of [`exact_router_bits`] for a
/// non-finite or lossy element. On error `dst` is left untouched.
pub fn f16_bytes_to_bf16(dst: &mut [u16], src_f16_bytes: &[u8]) -> Result<(), Error> {
    if src_f16_bytes.len() % 2 != 0 || dst.len() != src_f16_bytes.len() / 2 {
        return Err(Error::BadHy4RouterWeight);
    }
    for i in 0..dst.len() {
        let at = i * 2;
        let bits = u16::from_le_bytes([src_f16_bytes[at], src_f16_bytes[at + 1]]);
        let _ = exact_router_bits(f16_value(bits))?;
    }
    for (i, word) in dst.iter_mut().enumerate() {
        let at = i * 2;
        let bits = u16::from_le_bytes([src_f16_bytes[at], src_f16_bytes[at + 1]]);
        *word = exact_router_bits(f16_value(bits))?;
    }
    Ok(())
}

/// The element bytes of an output dtype; kept for the unported device `run`.
#[must_use]
pub fn output_elem_bytes(out: OutDType) -> usize {
    elem_bytes(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::exl3_format::f64_of_f16_bits;
    use tensorfold_cuda::exl3::{Codebook, strides};

    fn h(bits: u16) -> [u8; 2] {
        bits.to_le_bytes()
    }

    fn f16_of(bits: u16) -> f64 {
        f64_of_f16_bits(bits)
    }

    fn concat<const N: usize>(parts: [[u8; 2]; N]) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 * N);
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }

    /// Mirrors `cuda_exl3_linear_test.zig:22  test "exactRouterBits keeps
    /// exact normals, zeros and subnormals and refuses lossy or nonfinite
    /// values"`.
    #[test]
    fn exact_router_bits_keeps_exact_normals_zeros_and_subnormals_and_refuses_lossy_or_nonfinite_values()
     {
        assert_eq!(exact_router_bits(f16_of(0x3C00)), Ok(0x3F80)); // 1
        assert_eq!(exact_router_bits(f16_of(0xBC00)), Ok(0xBF80)); // -1
        assert_eq!(exact_router_bits(f16_of(0x3E00)), Ok(0x3FC0)); // 1.5
        assert_eq!(exact_router_bits(f16_of(0x3800)), Ok(0x3F00)); // 0.5
        assert_eq!(exact_router_bits(f16_of(0x4000)), Ok(0x4000)); // 2
        assert_eq!(exact_router_bits(f16_of(0x0000)), Ok(0x0000)); // +0
        assert_eq!(exact_router_bits(f16_of(0x8000)), Ok(0x8000)); // -0 keeps its sign
        // f16 subnormals are normal in bf16: 2^-24, 2^-23 and 3*2^-24
        assert_eq!(exact_router_bits(f16_of(0x0001)), Ok(0x3380));
        assert_eq!(exact_router_bits(f16_of(0x0002)), Ok(0x3400));
        assert_eq!(exact_router_bits(f16_of(0x0003)), Ok(0x3440));
        // 1+2^-10 sits below bf16's step, 1+2^-8 is the step's tie, and 1023*2^-24 needs ten bits
        assert_eq!(
            exact_router_bits(f16_of(0x3C01)),
            Err(Error::InexactHy4RouterWeight)
        );
        assert_eq!(
            exact_router_bits(f16_of(0x3C04)),
            Err(Error::InexactHy4RouterWeight)
        );
        assert_eq!(
            exact_router_bits(f16_of(0x3C05)),
            Err(Error::InexactHy4RouterWeight)
        );
        assert_eq!(
            exact_router_bits(f16_of(0x03FF)),
            Err(Error::InexactHy4RouterWeight)
        );
        assert_eq!(
            exact_router_bits(f16_of(0x7BFF)),
            Err(Error::InexactHy4RouterWeight)
        ); // 65504
        assert_eq!(
            exact_router_bits(f16_of(0x7C00)),
            Err(Error::NonFiniteHy4RouterWeight)
        );
        assert_eq!(
            exact_router_bits(f16_of(0xFC00)),
            Err(Error::NonFiniteHy4RouterWeight)
        );
        assert_eq!(
            exact_router_bits(f16_of(0x7E00)),
            Err(Error::NonFiniteHy4RouterWeight)
        );
    }

    /// Mirrors `cuda_exl3_linear_test.zig:46  test "f16BytesToBf16 fills
    /// exact rows and leaves dst untouched when one word is inexact"`.
    #[test]
    fn f16_bytes_to_bf16_fills_exact_rows_and_leaves_dst_untouched_when_one_word_is_inexact() {
        let src = concat([
            h(0x3C00),
            h(0xBC00),
            h(0x0000),
            h(0x8000),
            h(0x0001),
            h(0x3E00),
        ]);
        let mut dst = [0xAAAAu16; 6];
        f16_bytes_to_bf16(&mut dst, &src).expect("exact rows");
        assert_eq!(dst, [0x3F80, 0xBF80, 0x0000, 0x8000, 0x3380, 0x3FC0]);

        let lossy = concat([h(0x3C00), h(0x3C04), h(0x3C00)]);
        let mut kept = [0xAAAAu16; 3];
        assert_eq!(
            f16_bytes_to_bf16(&mut kept, &lossy),
            Err(Error::InexactHy4RouterWeight)
        );
        assert_eq!(kept, [0xAAAA, 0xAAAA, 0xAAAA]);

        let infinite = concat([h(0x3C00), h(0x7C00)]);
        let mut blocked = [0xAAAAu16; 2];
        assert_eq!(
            f16_bytes_to_bf16(&mut blocked, &infinite),
            Err(Error::NonFiniteHy4RouterWeight)
        );
        assert_eq!(blocked, [0xAAAA, 0xAAAA]);

        let odd = [0x00u8, 0x3C, 0x00];
        let mut one = [0u16; 1];
        assert_eq!(
            f16_bytes_to_bf16(&mut one, &odd),
            Err(Error::BadHy4RouterWeight)
        );
        let mut short = [0u16; 2];
        assert_eq!(
            f16_bytes_to_bf16(&mut short, &[0x00, 0x3C]),
            Err(Error::BadHy4RouterWeight)
        );
        let mut long = [0u16; 1];
        assert_eq!(
            f16_bytes_to_bf16(&mut long, &src),
            Err(Error::BadHy4RouterWeight)
        );
    }

    fn weight(k: u32, n: u32) -> Weight {
        let st = strides(k as usize, n as usize, 4, false);
        Weight {
            trellis: 0x1000,
            suh: 0x2000,
            svh: 0x3000,
            bias: 0,
            k,
            n,
            halves: 4,
            codebook: Codebook::Mul1,
            stride_k: st.k as u64,
            stride_nb: st.nb as u64,
            sk: 0,
            wk: 0,
        }
    }

    /// Mirrors `cuda_exl3_linear_test.zig:87  test "paddedSlice dispatches on
    /// the stored width and refuses a mismatched shape"`.
    #[test]
    fn padded_slice_dispatches_on_the_stored_width_and_refuses_a_mismatched_shape() {
        let padded = Linear::Exl3(Exl3 {
            weight: weight(2048, 640),
            out_logical: 576,
            out_padded: 640,
        });
        assert_eq!(padded_slice(&padded, 576, 2048), Ok(true));
        assert_eq!(padded.padded_slice(576, 2048), Ok(true)); // the method spelling matches the module alias

        let exact = Linear::Exl3(Exl3 {
            weight: weight(2048, 512),
            out_logical: 512,
            out_padded: 512,
        });
        assert_eq!(padded_slice(&exact, 512, 2048), Ok(false));

        assert_eq!(padded_slice(&Linear::Bf16(7), 576, 2048), Ok(false));

        assert_eq!(padded_slice(&padded, 640, 2048), Err(Error::Exl3Shape)); // the logical width must match
        assert_eq!(padded_slice(&padded, 576, 1024), Err(Error::Exl3Shape)); // and so must k
        let short = Linear::Exl3(Exl3 {
            weight: weight(2048, 512),
            out_logical: 576,
            out_padded: 512,
        });
        assert_eq!(padded_slice(&short, 576, 2048), Err(Error::Exl3Shape)); // stored below logical
        let mismatched = Linear::Exl3(Exl3 {
            weight: weight(2048, 640),
            out_logical: 576,
            out_padded: 768,
        });
        assert_eq!(padded_slice(&mismatched, 576, 2048), Err(Error::Exl3Shape)); // out_padded must equal weight.n
    }

    /// Mirrors `cuda_exl3_linear_test.zig:106  test "the kv_a padded row
    /// slice copies 576 of 640 columns per row"`.
    #[test]
    fn the_kv_a_padded_row_slice_copies_576_of_640_columns_per_row() {
        let c = slice_copy(0x8000, 0x9000, 3, 576, 640, 2);
        assert_eq!(c.src, 0x8000);
        assert_eq!(c.dst, 0x9000);
        assert_eq!(c.src_pitch, 640 * 2); // rows sit 640 bf16 apart in the scratch
        assert_eq!(c.dst_pitch, 576 * 2); // and 576 apart in y
        assert_eq!(c.width, 576 * 2);
        assert_eq!(c.height, 3);
        assert_eq!(c.src_type, 2);
        assert_eq!(c.dst_type, 2);

        // an f32 output stretches every pitch and the row width by two
        let w = slice_copy(0x8000, 0x9000, 2, 576, 640, 4);
        assert_eq!(w.src_pitch, 640 * 4);
        assert_eq!(w.dst_pitch, 576 * 4);
        assert_eq!(w.width, 576 * 4);
        assert_eq!(w.height, 2);

        // with no pad, one row's pitch is its width: the copy is the whole row
        let one = slice_copy(1, 2, 1, 128, 128, 2);
        assert_eq!(one.width, one.src_pitch);
        assert_eq!(one.width, one.dst_pitch);
        assert_eq!(output_elem_bytes(OutDType::Bf16), 2);
        assert_eq!(output_elem_bytes(OutDType::F32), 4);
    }
}
