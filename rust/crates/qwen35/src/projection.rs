//! The Python loader's `_float`, `_conv` and `_halves`, and torch's `1 + w`
//! norms: read and checked.
//!
//! Port of `zig/src/families/qwen3_5/weights/projection.zig:21-76` (the
//! shared-format half; `projection` itself waits on `core/modelopt.zig`'s
//! `algo`/`read`).

use std::borrow::Cow;

use tensorfold_core::quant::convert;
use tensorfold_safetensors::{DType, Tensor};

use crate::host::{self, Projection};
use crate::table::{Error as TableError, Table};

/// The projection's refusals: the table's, the conversion's, and its own.
#[derive(Debug)]
pub enum Error {
    Table(TableError),
    Convert(convert::Error),
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Table(e) => e.fmt(f),
            Error::Convert(e) => e.fmt(f),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
        }
    }
}

impl std::error::Error for Error {}

impl From<TableError> for Error {
    fn from(e: TableError) -> Self {
        Error::Table(e)
    }
}

impl From<convert::Error> for Error {
    fn from(e: convert::Error) -> Self {
        Error::Convert(e)
    }
}

fn refuse(key: &str, what: &str) -> Error {
    eprintln!("{key}: {what}");
    Error::UnexpectedTensor
}

/// The tensor's elements (`shape` product).
fn numel(t: &Tensor<'_>) -> usize {
    t.shape.iter().product()
}

/// The tensor widened to fp32, borrowing at fp32 and owning otherwise (the
/// source's data lifetime, not the local reference's).
fn widen<'a>(src: &Tensor<'a>) -> Result<Cow<'a, [u8]>, convert::Error> {
    if src.dtype == DType::F32 {
        Ok(Cow::Borrowed(src.data))
    } else {
        Ok(Cow::Owned(convert::float32(src)?.into_owned()))
    }
}

/// `_float`: the tensor widened to fp32 (projection.zig:22 float).
///
/// # Errors
/// The table's refusal, a non-float tensor, or the conversion's.
pub fn float<'a>(t: &'a mut Table, key: &str) -> Result<Tensor<'a>, Error> {
    let src = t.get(key)?;
    if !convert::is_float(src.dtype) {
        return Err(refuse(key, "not a floating tensor"));
    }
    match widen(&src)? {
        Cow::Borrowed(data) => Ok(Tensor {
            dtype: DType::F32,
            shape: src.shape,
            data,
        }),
        Cow::Owned(v) => Ok(Tensor {
            dtype: DType::F32,
            shape: src.shape,
            data: Box::leak(v.into_boxed_slice()),
        }),
    }
}

/// A zero-centred RMS weight as torch's Qwen3_5RMSNorm applies it:
/// `1.0 + float(w)` in fp32, not rounded back (projection.zig:29 centred).
///
/// # Errors
/// As [`float`].
pub fn centred<'a>(t: &'a mut Table, key: &str) -> Result<Tensor<'a>, Error> {
    let w = float(t, key)?;
    let out: Vec<f32> = (0..numel(&w))
        .map(|i| 1.0 + convert::load(DType::F32, w.data, i))
        .collect();
    let data: &'a [u8] = Box::leak(
        out.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .into_boxed_slice(),
    );
    Ok(Tensor {
        dtype: DType::F32,
        shape: w.shape,
        data,
    })
}

/// HF's Conv1d weight (channels, 1, kernel) as (channels, kernel), the same
/// bytes; none for any other layout (projection.zig:50 squeezed).
pub fn squeezed(w: Tensor<'_>) -> Option<Tensor<'_>> {
    if w.shape.len() != 3 || w.shape[1] != 1 {
        return None;
    }
    let shape: &[usize] = Box::leak(vec![w.shape[0], w.shape[2]].into_boxed_slice());
    Some(Tensor {
        dtype: w.dtype,
        shape,
        data: w.data,
    })
}

/// `_conv`: a depthwise conv weight as fp32 (channels, kernel); a trailing 1
/// is squeezed, HF's middle 1 for bf16 (projection.zig:37 conv).
///
/// # Errors
/// The table's refusal, a non-float tensor, or a layout the kernels do not
/// take.
pub fn conv<'a>(t: &'a mut Table, key: &str) -> Result<Tensor<'a>, Error> {
    let bf16 = matches!(t.quant, tensorfold_core::quant::aggregate::Config::Bf16(_));
    let w = float(t, key)?;
    if bf16 {
        return squeezed(w)
            .ok_or_else(|| refuse(key, "a bf16 conv weight must be (channels, 1, kernel)"));
    }
    let w = if w.shape.len() == 3 && w.shape[2] == 1 {
        // the trailing unit is squeezed: the first two dims stay
        Tensor {
            dtype: w.dtype,
            shape: &w.shape[..2],
            data: w.data,
        }
    } else if w.shape.len() == 3 && w.shape[1] == 1 {
        return Err(refuse(
            key,
            "still in the unsanitized (channels, 1, kernel) layout",
        ));
    } else {
        w
    };
    if w.shape.len() != 2 {
        return Err(refuse(key, "conv weight must be (channels, kernel)"));
    }
    Ok(w)
}

/// `_halves`: a fused `[embedding | hidden]` projection split in two along K,
/// words and group tables alike (projection.zig:74 halves).
///
/// # Errors
/// The split's refusal.
pub fn halves(fused: Projection<'_>) -> Result<[Projection<'static>; 2], host::SliceError> {
    host::halves(fused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fz-projection-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A table over one written shard.
    fn table(
        d: &std::path::Path,
        entries: &[FixtureEntry<'_>],
        quant: tensorfold_core::quant::aggregate::Config,
    ) -> Table {
        let path = d.join("model.safetensors");
        checkpoint_fixture::write(&path, entries).unwrap();
        Table::open(&[path.to_str().unwrap().to_owned()], "", quant).unwrap()
    }

    /// The float read widens a bf16 tensor to fp32, the centred norm adds one,
    /// and the conv squeezes HF's middle unit at bf16 (projection.zig:22-50).
    #[test]
    fn the_float_and_centred_reads_and_the_conv_layout() {
        let d = temp_dir("reads");
        let half: [u8; 4] = [0x00, 0x3f, 0x00, 0x40]; // bf16 0.5, 2.0
        // conv [channels, 1, kernel] bf16: 2 channels, kernel 2
        let conv_bytes = [0u8; 8];
        let entries = [
            FixtureEntry {
                name: "x.weight",
                dtype: "BF16",
                shape: &[2],
                bytes: &half,
            },
            FixtureEntry {
                name: "conv.weight",
                dtype: "BF16",
                shape: &[2, 1, 2],
                bytes: &conv_bytes,
            },
        ];
        let quant = tensorfold_core::quant::aggregate::Config::Bf16(());
        let mut t = table(&d, &entries, quant);
        let f = float(&mut t, "x.weight").unwrap();
        assert_eq!(f.dtype, DType::F32);
        assert_eq!(convert::load(DType::F32, f.data, 0), 0.5);
        assert_eq!(convert::load(DType::F32, f.data, 1), 2.0);
        let c = centred(&mut t, "x.weight").unwrap();
        assert_eq!(convert::load(DType::F32, c.data, 0), 1.5);
        assert_eq!(convert::load(DType::F32, c.data, 1), 3.0);
        let squeezed_conv = conv(&mut t, "conv.weight").unwrap();
        assert_eq!(squeezed_conv.shape, [2, 2]);
        // a rank-3 tensor is not a conv of bf16 unless its middle dim is one
        let tall = Tensor {
            dtype: DType::BF16,
            shape: &[2, 2, 2],
            data: &[0; 8],
        };
        assert!(squeezed(tall).is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
