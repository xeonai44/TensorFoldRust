//! The dense format: float weights with no scale table.
//!
//! Port of `zig/src/core/quant/dense.zig` (196 lines). The registry is a
//! trait, the widened or shared weight a `Cow`, and the cuts the ported quant
//! slice's views, tied to the source they share.

use super::convert;
use super::slice;
use super::types::{self, Tensor};
use tensorfold_safetensors::DType;

/// The dense format's id and decoder (dense.zig:12-13).
pub const ID: types::Format = types::Format::Dense;
pub const DECODER: types::Decoder = types::Decoder::Dense;

/// A float weight is not named by the config: nothing here declares it
/// (dense.zig:16 Config).
pub type Config = ();

/// A tensor registry the dense reader queries (upstream's `t: anytype`).
pub trait Source {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error>;
    fn has(&self, key: &str) -> bool;
}

/// No config names a dense weight (dense.zig:18 detect).
pub fn detect(_src: &types::Sources) -> Option<Config> {
    None
}

/// A dense weight: its dtype, shape and bytes, shared or widened.
#[derive(Clone, Debug)]
pub struct Weight<'a> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: std::borrow::Cow<'a, [u8]>,
}

impl Weight<'_> {
    /// The weight as the shared [`Tensor`] view.
    pub fn tensor(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }
}

/// A dense projection (dense.zig:24 Host).
#[derive(Clone, Debug)]
pub struct Host<'a> {
    pub weight: Weight<'a>,
}

/// The weight as a tensor borrowing it for `'a`.
fn view<'a>(w: &'a Weight<'a>) -> Tensor<'a> {
    Tensor {
        dtype: w.dtype,
        shape: &w.shape,
        data: w.data.as_ref(),
    }
}

fn from_sliced<'a>(s: slice::Sliced<'a>) -> Weight<'a> {
    Weight {
        dtype: s.dtype,
        shape: s.shape,
        data: s.data,
    }
}

/// Whether `key` holds a float matrix with no table of scales beside it
/// (dense.zig:27 matches).
pub fn matches(t: &impl Source, key: &str) -> bool {
    let Ok(w) = t.get(&format!("{key}.weight")) else {
        return false;
    };
    convert::is_float(w.dtype) && w.shape.len() == 2 && !t.has(&format!("{key}.scales"))
}

/// The float weight widened to fp32 (dense.zig:34 read).
///
/// # Errors
/// The registry's refusal or the widening's.
pub fn read<'a>(t: &'a impl Source, key: &str) -> Result<Host<'a>, DenseError> {
    let w = t.get(&format!("{key}.weight"))?;
    Ok(Host { weight: widen(&w)? })
}

/// The float weight in its stored dtype when that is BF16 or FP16 (shared,
/// not copied), else widened as [`read`] does (dense.zig:40 readStored).
///
/// # Errors
/// The registry's refusal or the widening's.
pub fn read_stored<'a>(t: &'a impl Source, key: &str) -> Result<Host<'a>, DenseError> {
    let w = t.get(&format!("{key}.weight"))?;
    if w.dtype == DType::BF16 || w.dtype == DType::F16 {
        return Ok(Host {
            weight: Weight {
                dtype: w.dtype,
                shape: w.shape.to_vec(),
                data: std::borrow::Cow::Borrowed(w.data),
            },
        });
    }
    Ok(Host { weight: widen(&w)? })
}

/// The fp32 bytes: borrowed at fp32, owned otherwise (the source's data
/// lifetime, not the local reference's).
fn widen<'a>(t: &Tensor<'a>) -> Result<Weight<'a>, DenseError> {
    let data = if t.dtype == DType::F32 {
        std::borrow::Cow::Borrowed(t.data)
    } else {
        std::borrow::Cow::Owned(convert::float32(t)?.into_owned())
    };
    Ok(Weight {
        dtype: DType::F32,
        shape: t.shape.to_vec(),
        data,
    })
}

/// Why a dense read refused.
#[derive(Debug)]
pub enum DenseError {
    Registry(types::Error),
    Convert(convert::Error),
}

impl std::fmt::Display for DenseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DenseError::Registry(e) => e.fmt(f),
            DenseError::Convert(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for DenseError {}

impl From<types::Error> for DenseError {
    fn from(e: types::Error) -> Self {
        DenseError::Registry(e)
    }
}

impl From<convert::Error> for DenseError {
    fn from(e: convert::Error) -> Self {
        DenseError::Convert(e)
    }
}

impl Host<'_> {
    /// The host with owned bytes, so a cut can replace its source
    /// (the port's stand-in for upstream's arena copy).
    pub fn into_owned(self) -> Host<'static> {
        Host {
            weight: Weight {
                dtype: self.weight.dtype,
                shape: self.weight.shape,
                data: std::borrow::Cow::Owned(self.weight.data.into_owned()),
            },
        }
    }
}

/// Output rows N of a projection (dense.zig:46 rows).
pub fn rows(h: &Host<'_>) -> usize {
    h.weight.shape[0]
}

/// The weight's bytes (dense.zig:50 bytes).
pub fn bytes(h: &Host<'_>) -> usize {
    h.weight.data.len()
}

/// Both halves along K, copied (dense.zig:55 halves).
pub fn halves<'a>(p: &'a Host<'a>) -> [Host<'a>; 2] {
    let half = p.weight.shape[1] / 2;
    let t = view(&p.weight);
    [
        Host {
            weight: from_sliced(slice::take_cols(&t, 0, half)),
        },
        Host {
            weight: from_sliced(slice::take_cols(&t, half, p.weight.shape[1])),
        },
    ]
}

/// The output rows `spans` of a projection (dense.zig:61 sliceRows).
pub fn slice_rows<'a>(p: &'a Host<'a>, spans: &[slice::Span]) -> Host<'a> {
    Host {
        weight: from_sliced(slice::take_rows(&view(&p.weight), spans)),
    }
}

/// One rank's whole columns of a projection (dense.zig:65 sliceCols).
///
/// # Errors
/// [`slice::UnevenSplit`] when the columns do not split evenly.
pub fn slice_cols<'a>(
    p: &'a Host<'a>,
    r: slice::Rank,
    what: &str,
) -> Result<Host<'a>, slice::UnevenSplit> {
    let width = slice::even(p.weight.shape[1], r.world, what)?;
    Ok(Host {
        weight: from_sliced(slice::take_cols(
            &view(&p.weight),
            r.rank * width,
            (r.rank + 1) * width,
        )),
    })
}

/// A rank's experts of a stack (dense.zig:70 sliceStack).
pub fn slice_stack<'a>(p: &'a Host<'a>, r: slice::Rank, part: usize) -> Host<'a> {
    Host {
        weight: from_sliced(slice::take_experts(&view(&p.weight), r, part)),
    }
}

/// An uploaded projection (dense.zig:74 Device).
#[derive(Clone, Copy, Debug)]
pub struct Device {
    pub weight: types::Buf,
}

/// The weight on the device (dense.zig:76 upload).
///
/// # Errors
/// The uploader's own.
pub fn upload<U: types::Uploader>(
    u: &mut U,
    h: &Host<'_>,
) -> Result<Device, Box<dyn std::error::Error>> {
    Ok(Device {
        weight: types::tensor(u, &h.weight.tensor())?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Registry(&'static str);

    static FLOATS: [u8; 16] = [0; 16];

    impl Source for Registry {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            let dtype = match self.0 {
                "float" | "scaled" => DType::F32,
                "other" => DType::U32,
                _ => DType::BF16,
            };
            if key == format!("{}.weight", self.0) {
                Ok(Tensor {
                    dtype,
                    shape: &[2, 2],
                    data: &FLOATS,
                })
            } else {
                Err(types::Error::UnexpectedTensor)
            }
        }
        fn has(&self, key: &str) -> bool {
            self.0 == "scaled" && key == "scaled.scales"
        }
    }

    /// A float weight without a scale table matches; one with it, or a
    /// non-float weight, does not (dense.zig:27).
    #[test]
    fn a_float_weight_without_scales_matches() {
        assert!(matches(&Registry("float"), "float"));
        assert!(!matches(&Registry("scaled"), "scaled"));
        assert!(!matches(&Registry("other"), "other"));
    }

    /// The read widens to fp32; the stored read shares bf16 and fp16.
    #[test]
    fn the_read_widens_and_the_stored_read_shares() {
        let h = read(&Registry("float"), "float").unwrap();
        assert_eq!(h.weight.tensor().dtype, DType::F32);
        assert_eq!(rows(&h), 2);
        assert_eq!(bytes(&h), 16);
        let h = read_stored(&Registry("half"), "half").unwrap();
        assert_eq!(h.weight.tensor().dtype, DType::BF16);
    }

    /// The cuts: halves along K, row spans, one rank's columns and its
    /// experts.
    #[test]
    fn the_cuts_split_on_their_own_boundaries() {
        let h = Host {
            weight: Weight {
                dtype: DType::F32,
                shape: vec![2, 4],
                data: std::borrow::Cow::Owned((0u8..32).collect()),
            },
        };
        let [first, second] = halves(&h);
        assert_eq!(first.weight.shape, [2, 2]);
        assert_eq!(second.weight.shape, [2, 2]);
        let row = slice_rows(&h, &[slice::Span { from: 1, to: 2 }]);
        assert_eq!(row.weight.shape, [1, 4]);
        let col = slice_cols(&h, slice::Rank { rank: 1, world: 2 }, "test").unwrap();
        assert_eq!(col.weight.shape, [2, 2]);
        let stack = slice_stack(&h, slice::Rank { rank: 0, world: 2 }, 1);
        assert_eq!(stack.weight.shape[0], 2);
    }

    /// The upload goes through the uploader.
    #[test]
    fn the_upload_hands_the_weight_to_the_uploader() {
        struct Fake;
        impl types::Uploader for Fake {
            fn put(&mut self, t: &Tensor<'_>) -> Result<types::Buf, Box<dyn std::error::Error>> {
                let mut shape = [1usize; tensorfold_safetensors::MAX_RANK];
                shape[..t.shape.len()].copy_from_slice(t.shape);
                Ok(types::Buf {
                    ptr: 0x1000,
                    len: t.data.len(),
                    dtype: t.dtype,
                    rank: t.shape.len() as u8,
                    shape,
                })
            }
        }
        let h = Host {
            weight: Weight {
                dtype: DType::BF16,
                shape: vec![2, 2],
                data: std::borrow::Cow::Borrowed(&FLOATS),
            },
        };
        let d = upload(&mut Fake, &h).unwrap();
        assert_eq!(d.weight.ptr, 0x1000);
        assert_eq!(d.weight.len, 16);
    }
}
