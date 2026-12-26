//! The picture tf-idol-generate encodes: float32 `pixels` [3, 1024, 1024]
//! (DINOv3's CHW) or `image` [1024, 1024, 3].
//!
//! Port of `zig/src/families/idol/picture.zig` (83 lines).

use tensorfold_safetensors::{DType, Tensor};

/// The picture's side, the 1,024 x 1,024 IdolPipeline.preprocess returns.
///
/// Upstream: `picture.zig:6  pub const side`.
pub const SIDE: usize = 1024;
/// Upstream: `picture.zig:7  pub const chw`.
pub const CHW: [usize; 3] = [3, SIDE, SIDE];
/// Upstream: `picture.zig:8  pub const hwc`.
pub const HWC: [usize; 3] = [SIDE, SIDE, 3];

/// What `layouts` refused.
///
/// Upstream: `picture.zig:10  pub const Error` (without `OutOfMemory`, which
/// owning `Vec`s cannot report; allocation failure aborts in Rust).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPixels,
    BadImage,
    MissingPicture,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadPixels => "BadPixels",
            Error::BadImage => "BadImage",
            Error::MissingPicture => "MissingPicture",
        })
    }
}

impl std::error::Error for Error {}

/// The picture as [0] CHW and [1] HWC; each name must hold exactly its own
/// layout (an HWC `pixels` is refused).
///
/// Upstream: `picture.zig:13  pub fn layouts`.
///
/// # Errors
/// [`Error::BadPixels`] for a malformed `pixels`, [`Error::BadImage`] for a
/// malformed `image`, and [`Error::MissingPicture`] when neither is given.
pub fn layouts(
    pixels: Option<Tensor<'_>>,
    image: Option<Tensor<'_>>,
) -> Result<[Vec<f32>; 2], Error> {
    let n = 3 * SIDE * SIDE;
    if let Some(t) = &pixels {
        if !t.is(DType::F32, &CHW) || t.data.len() != n * 4 {
            return Err(Error::BadPixels);
        }
    }
    if pixels.is_none() {
        if let Some(t) = &image {
            if !t.is(DType::F32, &HWC) || t.data.len() != n * 4 {
                return Err(Error::BadImage);
            }
        }
    }
    let from_pixels = pixels.is_some();
    let given = pixels.or(image).ok_or(Error::MissingPicture)?;
    let src: Vec<f32> = given
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut planar = vec![0.0f32; n];
    let mut packed = vec![0.0f32; n];
    if from_pixels {
        planar.copy_from_slice(&src);
        for i in 0..SIDE * SIDE {
            for c in 0..3 {
                packed[i * 3 + c] = src[c * SIDE * SIDE + i];
            }
        }
    } else {
        packed.copy_from_slice(&src);
        for i in 0..SIDE * SIDE {
            for c in 0..3 {
                planar[c * SIDE * SIDE + i] = src[i * 3 + c];
            }
        }
    }
    Ok([planar, packed])
}

/// What `layouts` refused, for the user.
///
/// Upstream: `picture.zig:40  pub fn explain`.
#[must_use]
pub fn explain(e: Error) -> &'static str {
    match e {
        Error::BadPixels => "`pixels` must be float32 [3, 1024, 1024] (channels first)",
        Error::BadImage => "`image` must be float32 [1024, 1024, 3] (channels last)",
        Error::MissingPicture => "holds neither `pixels` [3, 1024, 1024] nor `image` [1024, 1024, 3]",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor<'a>(data: &'a [u8], dtype: DType, shape: &'a [usize]) -> Tensor<'a> {
        Tensor {
            dtype,
            shape,
            data,
        }
    }

    /// Mirrors picture.zig:55: a picture is read in its own layout, and the
    /// other layout's shape is refused under either name.
    #[test]
    fn a_picture_is_read_in_its_own_layout_and_the_other_layouts_shape_is_refused_under_either_name() {
        let n = 3 * SIDE * SIDE;
        let mut values = Vec::with_capacity(n);
        let mut bytes = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = (i % 4093) as f32;
            values.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        // pixels as CHW: [0] is the tensor itself, and [1] is its transpose
        let ok = layouts(Some(tensor(&bytes, DType::F32, &CHW)), None).expect("CHW pixels");
        assert_eq!(values.as_slice(), ok[0].as_slice());
        let at = 5 * SIDE + 7;
        for c in 0..3 {
            assert_eq!(values[c * SIDE * SIDE + at], ok[1][at * 3 + c]);
        }

        // the same values as image (HWC) give the same pair back the other way
        let mut packed_bytes = Vec::with_capacity(n * 4);
        for v in &ok[1] {
            packed_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let back = layouts(None, Some(tensor(&packed_bytes, DType::F32, &HWC)))
            .expect("HWC image");
        assert_eq!(ok[0].as_slice(), back[0].as_slice());
        assert_eq!(ok[1].as_slice(), back[1].as_slice());

        // 3,145,728 values in the wrong layout, or the wrong dtype, are refused
        // rather than read
        let flat = [3 * SIDE * SIDE];
        assert_eq!(
            Err(Error::BadPixels),
            layouts(Some(tensor(&bytes, DType::F32, &HWC)), None)
        );
        assert_eq!(
            Err(Error::BadPixels),
            layouts(Some(tensor(&bytes, DType::F32, &flat)), None)
        );
        assert_eq!(
            Err(Error::BadPixels),
            layouts(Some(tensor(&bytes[..bytes.len() / 2], DType::BF16, &CHW)), None)
        );
        assert_eq!(
            Err(Error::BadImage),
            layouts(None, Some(tensor(&bytes, DType::F32, &CHW)))
        );
        // a malformed pixels is not passed over for a well-formed image
        assert_eq!(
            Err(Error::BadPixels),
            layouts(
                Some(tensor(&bytes, DType::F32, &HWC)),
                Some(tensor(&bytes, DType::F32, &HWC))
            )
        );
        assert_eq!(Err(Error::MissingPicture), layouts(None, None));
    }
}
