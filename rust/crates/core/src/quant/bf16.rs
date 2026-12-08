//! Weights kept as stored: BF16 [N, K] projections of an unquantized
//! checkpoint, multiplied by rocBLAS as torch does.
//!
//! Port of `zig/src/core/quant/bf16.zig` (191 lines).

use crate::quant::convert;
use crate::quant::slice::{self, Rank, Span};
use crate::quant::types::{self, Buf, Decoder, Format, Tensor, Uploader};

pub const ID: Format = Format::Bf16;
pub const DECODER: Decoder = Decoder::Bf16;

/// The format has no settings: the checkpoint declares it by declaring no
/// quantization at all (upstream bf16.zig:16 Config).
pub type Config = ();

/// A tensor source with named lookups (upstream's `t: anytype` with its
/// `get`/`has`).
pub trait Source {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error>;
    fn has(&self, key: &str) -> bool;
}

/// A config with neither `quantization` nor `quantization_config` (root or
/// text tower): its weights are as trained (upstream bf16.zig:19 detect).
pub fn detect(src: &types::Sources) -> Option<Config> {
    if !src.quantization.is_empty() || declares(&src.root) {
        return None;
    }
    if let Some(serde_json::Value::Object(t)) = src.root.get("text_config") {
        if declares(t) {
            return None;
        }
    }
    Some(())
}

fn declares(o: &serde_json::Map<String, serde_json::Value>) -> bool {
    for key in ["quantization", "quantization_config"] {
        if let Some(v) = o.get(key) {
            if !v.is_null() {
                return true;
            }
        }
    }
    false
}

/// The stored BF16 projection.
#[derive(Clone, Debug)]
pub struct Host<'a> {
    pub weight: Tensor<'a>,
}

/// Whether `key` holds a BF16 matrix with no table of scales beside it
/// (upstream bf16.zig:36 matches).
pub fn matches(t: &impl Source, key: &str) -> bool {
    let Ok(w) = t.get(&format!("{key}.weight")) else {
        return false;
    };
    w.dtype == tensorfold_safetensors::dtype::DType::BF16
        && w.shape.len() == 2
        && !t.has(&format!("{key}.scales"))
}

/// Why a stored weight cannot be a bf16 projection, or None when it can
/// (upstream bf16.zig:43 unfit).
pub fn unfit(w: &Tensor<'_>) -> Option<&'static str> {
    if w.dtype != tensorfold_safetensors::dtype::DType::BF16 {
        return Some("a bf16 checkpoint's projection must be BF16");
    }
    if w.shape.len() != 2 {
        return Some("a bf16 projection must be [N, K]");
    }
    None
}

/// The BF16 weight as mapped; any other dtype or rank is refused by name
/// (upstream bf16.zig:50 read).
pub fn read<'a>(t: &'a impl Source, key: &str) -> Result<Host<'a>, types::Error> {
    let name = format!("{key}.weight");
    let w = t.get(&name)?;
    if let Some(why) = unfit(&w) {
        return types::refuse(&name, why);
    }
    Ok(Host { weight: w })
}

pub fn rows(h: &Host<'_>) -> usize {
    h.weight.shape[0]
}

pub fn bytes(h: &Host<'_>) -> usize {
    h.weight.data.len()
}

/// Both halves along K, copied (upstream bf16.zig:68 halves).
pub fn halves(p: &Host<'_>) -> Result<[Host<'static>; 2], slice::UnevenSplit> {
    let half = p.weight.shape[1] / 2;
    Ok([
        Host {
            weight: slice::leak(slice::take_cols(&p.weight, 0, half)),
        },
        Host {
            weight: slice::leak(slice::take_cols(&p.weight, half, p.weight.shape[1])),
        },
    ])
}

pub fn slice_rows(p: &Host<'_>, spans: &[Span]) -> Host<'static> {
    Host {
        weight: slice::leak(slice::take_rows(&p.weight, spans)),
    }
}

pub fn slice_cols(p: &Host<'_>, r: Rank, what: &str) -> Result<Host<'static>, slice::UnevenSplit> {
    let width = slice::even(p.weight.shape[1], r.world, what)?;
    Ok(Host {
        weight: slice::leak(slice::take_cols(
            &p.weight,
            r.rank * width,
            (r.rank + 1) * width,
        )),
    })
}

pub fn slice_stack(p: &Host<'_>, r: Rank, part: usize) -> Host<'static> {
    Host {
        weight: slice::leak(slice::take_experts(&p.weight, r, part)),
    }
}

/// The uploaded BF16 weight (upstream bf16.zig:89 Device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Device {
    pub weight: Buf,
}

pub fn upload<U: Uploader>(u: &mut U, h: Host<'_>) -> Result<Device, Box<dyn std::error::Error>> {
    Ok(Device {
        weight: u.put(&h.weight)?,
    })
}

/// What the products read: the BF16 weight's address (upstream bf16.zig:96
/// Matrix).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Matrix {
    pub weight: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub n: u32,
    pub k: u32,
    pub matrix: Matrix,
}

/// The projection's (N, K) and address; a stack is refused (upstream
/// bf16.zig:100 view).
pub fn view(d: Device, stacked: bool) -> Result<View, types::Error> {
    if stacked || d.weight.dtype != tensorfold_safetensors::dtype::DType::BF16 {
        return Err(types::Error::UnexpectedTensor);
    }
    Ok(View {
        n: u32::try_from(d.weight.dim(0)).map_err(|_| types::Error::UnexpectedTensor)?,
        k: u32::try_from(d.weight.dim(1)).map_err(|_| types::Error::UnexpectedTensor)?,
        matrix: Matrix {
            weight: d.weight.ptr,
        },
    })
}

pub fn elements(h: &Host<'_>) -> usize {
    h.weight.shape.iter().product()
}

/// The weight as fp64, row by row (BF16 widens exactly) (upstream
/// bf16.zig:110 reference).
pub fn reference(h: &Host<'_>, out: &mut [f64]) -> Result<(), types::Error> {
    if out.len() != elements(h) {
        return Err(types::Error::UnexpectedTensor);
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o = convert::load(tensorfold_safetensors::dtype::DType::BF16, h.weight.data, i) as f64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::dtype::DType;

    fn sources(text: &str) -> types::Sources {
        let root = serde_json::from_str::<serde_json::Value>(text)
            .expect("the walk passes JSON")
            .as_object()
            .expect("an object")
            .clone();
        let q = root
            .get("quantization")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        types::Sources {
            root,
            quantization: q,
        }
    }

    #[test]
    fn bf16_is_detected_only_when_the_config_declares_no_quantization_anywhere() {
        // upstream bf16.zig:125's test
        let plain = sources(r#"{"model_type": "qwen3_5", "text_config": {"hidden_size": 8}}"#);
        assert!(detect(&plain).is_some());
        let nulls = sources(r#"{"quantization_config": null, "text_config": {"quantization": null}}"#);
        assert!(detect(&nulls).is_some());
        for text in [
            r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
            r#"{"quantization_config": {"quant_method": "fp8"}}"#,
            r#"{"text_config": {"quantization_config": {"quant_method": "awq"}}}"#,
            r#"{"text_config": {"quantization": {"bits": 8}}}"#,
        ] {
            assert!(detect(&sources(text)).is_none(), "{text}");
        }
    }

    struct Fake<'a> {
        w: Tensor<'a>,
        scales: bool,
    }

    impl Source for Fake<'_> {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            if !key.ends_with(".weight") {
                return Err(types::Error::UnexpectedTensor);
            }
            Ok(Tensor {
                dtype: self.w.dtype,
                shape: self.w.shape,
                data: self.w.data,
            })
        }
        fn has(&self, key: &str) -> bool {
            self.scales && key.ends_with(".scales")
        }
    }

    #[test]
    fn a_bf16_projection_is_read_as_stored_another_dtype_or_rank_is_refused_by_name() {
        // upstream bf16.zig:156's test
        let data: [u16; 6] = [0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0];
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = Tensor {
            dtype: DType::BF16,
            shape: &[2, 3],
            data: &bytes,
        };
        let ok = Fake { w: w.clone(), scales: false };
        assert!(matches(&ok, "x"));
        let h = read(&ok, "x").unwrap();
        assert_eq!(h.weight.data.as_ptr(), w.data.as_ptr());
        let mut out = [0f64; 6];
        reference(&h, &mut out).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let low = slice_rows(&h, &[Span { from: 1, to: 2 }]);
        let words: Vec<u16> = low
            .weight
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, data[3..]);
        assert!(unfit(&w).is_none());
        let cube = Tensor {
            dtype: w.dtype,
            shape: &[2, 3, 1],
            data: w.data,
        };
        assert!(!matches(&Fake { w: cube.clone(), scales: false }, "x"));
        assert!(unfit(&cube).is_some());
        let wide = Tensor {
            dtype: DType::F32,
            shape: &[1, 3],
            data: w.data,
        };
        assert!(!matches(&Fake { w: wide.clone(), scales: false }, "x"));
        assert!(unfit(&wide).is_some());
        assert!(!matches(&Fake { w: w.clone(), scales: true }, "x"));
    }

    #[test]
    fn a_view_is_the_weights_address_and_shape_a_stack_is_refused() {
        // upstream bf16.zig:184's test
        let d = Device {
            weight: Buf {
                ptr: 4096,
                len: 12,
                dtype: DType::BF16,
                rank: 2,
                shape: [2, 3, 1, 1, 1],
            },
        };
        let v = view(d, false).unwrap();
        assert_eq!(v.n, 2);
        assert_eq!(v.k, 3);
        assert_eq!(v.matrix.weight, 4096);
        assert!(view(d, true).is_err());
    }
}
