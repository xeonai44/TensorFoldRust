//! What the loader hands the GPU, still on the host: the Python TextModel's
//! layers with the bytes its kernels read.
//!
//! Port of `zig/src/families/qwen3_5/weights/host.zig` (the projection union,
//! its slice dispatches, the stored FP8 tensor and the layer shapes).

use tensorfold_core::quant::slice;
use tensorfold_core::quant::{aggregate, bf16, dense, mlx_dequant};
use tensorfold_safetensors::Tensor;

/// A projection as its format read it from the checkpoint
/// (host.zig:10 Projection).
#[derive(Clone, Debug)]
pub enum Projection<'a> {
    Mlx(mlx_dequant::Packed<'a>),
    Nvfp4(tensorfold_core::quant::nvfp4::Host<'a>),
    Dense(dense::Host<'a>),
    Bf16(bf16::Host<'a>),
    Fp8(StoredFp8<'a>),
}

impl Projection<'_> {
    /// Output rows N.
    pub fn rows(&self) -> usize {
        match self {
            Projection::Mlx(h) => mlx_dequant::rows(&h.host()),
            Projection::Nvfp4(h) => tensorfold_core::quant::nvfp4::rows(h),
            Projection::Dense(h) => dense::rows(h),
            Projection::Bf16(h) => bf16::rows(h),
            Projection::Fp8(h) => h.rows(),
        }
    }

    /// The host bytes the projection holds.
    pub fn bytes(&self) -> usize {
        match self {
            Projection::Mlx(h) => mlx_dequant::bytes(&h.host()),
            Projection::Nvfp4(h) => tensorfold_core::quant::nvfp4::bytes(h),
            Projection::Dense(h) => dense::bytes(h),
            Projection::Bf16(h) => bf16::bytes(h),
            Projection::Fp8(h) => h.bytes(),
        }
    }
}

/// The shared formats' projection as this family reads it
/// (host.zig:41 read).
///
/// # Errors
/// The aggregator's read refusal.
pub fn read<'a, R: aggregate::Registry>(
    t: &'a R,
    key: &str,
) -> Result<Projection<'a>, aggregate::ReadError> {
    Ok(match aggregate::read(t, key)? {
        aggregate::Host::Mlx(x) => Projection::Mlx(x),
        aggregate::Host::Dense(x) => Projection::Dense(x),
        aggregate::Host::Bf16(x) => Projection::Bf16(x),
    })
}

/// The split's refusal: the quant slice's, or the MLX cut's geometry.
#[derive(Debug)]
pub enum SliceError {
    UnevenSplit,
    Mlx(mlx_dequant::Error),
    Nvfp4(tensorfold_core::quant::nvfp4::Error),
}

impl std::fmt::Display for SliceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SliceError::UnevenSplit => f.write_str("UnevenSplit"),
            SliceError::Mlx(e) => e.fmt(f),
            SliceError::Nvfp4(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SliceError {}

impl From<slice::UnevenSplit> for SliceError {
    fn from(_: slice::UnevenSplit) -> Self {
        SliceError::UnevenSplit
    }
}

impl From<mlx_dequant::Error> for SliceError {
    fn from(e: mlx_dequant::Error) -> Self {
        SliceError::Mlx(e)
    }
}

impl From<tensorfold_core::quant::nvfp4::Error> for SliceError {
    fn from(e: tensorfold_core::quant::nvfp4::Error) -> Self {
        SliceError::Nvfp4(e)
    }
}

/// A tensor owning its bytes (the port's arena stand-in).
pub(crate) fn tensor_static(t: Tensor<'_>) -> Tensor<'static> {
    Tensor {
        dtype: t.dtype,
        shape: Box::leak(t.shape.to_vec().into_boxed_slice()),
        data: Box::leak(t.data.to_vec().into_boxed_slice()),
    }
}

/// A projection owning its bytes: every borrowed format is copied into the
/// caller's lifetime (the port's stand-in for upstream's arena).
pub fn projection_static(p: Projection<'_>) -> Projection<'static> {
    match p {
        Projection::Mlx(x) => {
            Projection::Mlx(mlx_dequant::Packed::from_host(host_static(x.host())))
        }
        Projection::Dense(x) => Projection::Dense(x.into_owned()),
        Projection::Bf16(x) => Projection::Bf16(bf16::Host {
            weight: tensor_static(x.weight),
        }),
        Projection::Nvfp4(x) => Projection::Nvfp4(nvfp4_static(x)),
        Projection::Fp8(x) => Projection::Fp8(StoredFp8 {
            weight: tensor_static(x.weight),
            scale: tensor_static(x.scale),
        }),
    }
}

/// The aggregator's host owning its bytes.
pub fn aggregate_static(h: aggregate::Host<'_>) -> aggregate::Host<'static> {
    match h {
        aggregate::Host::Mlx(x) => {
            aggregate::Host::Mlx(mlx_dequant::Packed::from_host(host_static(x.host())))
        }
        aggregate::Host::Dense(x) => aggregate::Host::Dense(x.into_owned()),
        aggregate::Host::Bf16(x) => aggregate::Host::Bf16(bf16::Host {
            weight: tensor_static(x.weight),
        }),
    }
}

/// The routed experts owning their bytes.
pub fn routed_static(
    r: tensorfold_core::quant::experts::Routed<'_>,
) -> tensorfold_core::quant::experts::Routed<'static> {
    use tensorfold_core::quant::experts::{Experts, Routed, Separate};
    Routed {
        router: tensor_static(r.router),
        rows32: tensor_static(r.rows32),
        experts: Experts {
            fused: aggregate_static(r.experts.fused),
            gated: r.experts.gated,
            down: aggregate_static(r.experts.down),
            width: r.experts.width,
            dims: r.experts.dims,
            count: r.experts.count,
            separate: r.experts.separate.map(|s| Separate {
                gate_up: packed_static(s.gate_up),
                down: packed_static(s.down),
            }),
        },
        top_k: r.top_k,
        remap: r.remap,
    }
}

/// A packed MLX linear owning its bytes.
fn packed_static(p: mlx_dequant::Packed<'_>) -> mlx_dequant::Packed<'static> {
    mlx_dequant::Packed::from_host(host_static(p.host()))
}

/// A host owning its bytes.
fn host_static(h: mlx_dequant::Host<'_>) -> mlx_dequant::Host<'static> {
    mlx_dequant::Host {
        words: tensor_static(h.words),
        scales: tensor_static(h.scales),
        biases: tensor_static(h.biases),
        bits: h.bits,
        group: h.group,
    }
}

/// The NVFP4 host owning its bytes.
fn nvfp4_static(
    h: tensorfold_core::quant::nvfp4::Host<'_>,
) -> tensorfold_core::quant::nvfp4::Host<'static> {
    tensorfold_core::quant::nvfp4::Host {
        weight: tensor_static(h.weight),
        scale: tensor_static(h.scale),
        global: Box::leak(h.global.to_vec().into_boxed_slice()),
    }
}

/// A fused projection as its two halves along K
/// (host.zig:50 halves). Each half owns its bytes: the MLX ones rebuild the
/// packed view, the dense ones are converted, the BF16 ones are the format's
/// leaked cuts.
///
/// # Errors
/// [`SliceError`] for a shape that does not split.
pub fn halves(p: Projection<'_>) -> Result<[Projection<'static>; 2], SliceError> {
    Ok(match p {
        Projection::Mlx(x) => {
            let [a, b] = mlx_dequant::halves(&x.host())?;
            [
                Projection::Mlx(mlx_dequant::Packed::from_host(a)),
                Projection::Mlx(mlx_dequant::Packed::from_host(b)),
            ]
        }
        Projection::Dense(x) => {
            let [a, b] = dense::halves(&x);
            [
                Projection::Dense(a.into_owned()),
                Projection::Dense(b.into_owned()),
            ]
        }
        Projection::Bf16(x) => {
            let [a, b] = bf16::halves(&x)?;
            [Projection::Bf16(a), Projection::Bf16(b)]
        }
        Projection::Nvfp4(x) => {
            let [a, b] = tensorfold_core::quant::nvfp4::halves(&x)?;
            [
                Projection::Nvfp4(nvfp4_static(a)),
                Projection::Nvfp4(nvfp4_static(b)),
            ]
        }
        Projection::Fp8(x) => {
            let [a, b] = fp8_halves(x)?;
            [Projection::Fp8(a), Projection::Fp8(b)]
        }
    })
}

/// A fused FP8 `[N, K]` projection's two halves along K: contiguous code
/// halves, the projection's one scale shared (host.zig:61 fp8Halves).
///
/// # Errors
/// [`SliceError`] for an odd K.
fn fp8_halves(p: StoredFp8<'_>) -> Result<[StoredFp8<'static>; 2], SliceError> {
    let k = p.weight.shape[1];
    if k % 2 != 0 {
        return Err(SliceError::UnevenSplit);
    }
    // the one scale is shared by leaking its bytes once
    let scale_shape: &'static [usize] = Box::leak(p.scale.shape.to_vec().into_boxed_slice());
    let scale_data: &'static [u8] = Box::leak(p.scale.data.to_vec().into_boxed_slice());
    let scale = || Tensor {
        dtype: p.scale.dtype,
        shape: scale_shape,
        data: scale_data,
    };
    Ok([
        StoredFp8 {
            weight: slice::leak(slice::take_cols(&p.weight, 0, k / 2)),
            scale: scale(),
        },
        StoredFp8 {
            weight: slice::leak(slice::take_cols(&p.weight, k / 2, k)),
            scale: scale(),
        },
    ])
}

/// Output rows `spans`: a column-split projection's share on one rank
/// (host.zig:71 sliceRows). The FP8 tensor has no row split.
///
/// # Errors
/// [`SliceError`] for the FP8 format.
pub fn slice_rows(
    p: Projection<'_>,
    spans: &[slice::Span],
) -> Result<Projection<'static>, SliceError> {
    Ok(match p {
        Projection::Mlx(x) => Projection::Mlx(mlx_dequant::Packed::from_host(
            mlx_dequant::slice_rows(&x.host(), spans)?,
        )),
        Projection::Dense(x) => Projection::Dense(dense::slice_rows(&x, spans).into_owned()),
        Projection::Bf16(x) => Projection::Bf16(bf16::slice_rows(&x, spans)),
        Projection::Nvfp4(x) => Projection::Nvfp4(nvfp4_static(
            tensorfold_core::quant::nvfp4::slice_rows(&x, spans)?,
        )),
        Projection::Fp8(_) => return Err(SliceError::UnevenSplit),
    })
}

/// One rank's input groups of a row-split projection
/// (host.zig:82 sliceCols). The FP8 tensor has no column split.
///
/// # Errors
/// [`SliceError`] for an uneven split or the FP8 format.
pub fn slice_cols(
    p: Projection<'_>,
    r: slice::Rank,
    what: &str,
) -> Result<Projection<'static>, SliceError> {
    Ok(match p {
        Projection::Mlx(x) => Projection::Mlx(mlx_dequant::Packed::from_host(
            mlx_dequant::slice_cols(&x.host(), r, what)?,
        )),
        Projection::Dense(x) => Projection::Dense(dense::slice_cols(&x, r, what)?.into_owned()),
        Projection::Bf16(x) => Projection::Bf16(bf16::slice_cols(&x, r, what)?),
        Projection::Nvfp4(x) => Projection::Nvfp4(nvfp4_static(
            tensorfold_core::quant::nvfp4::slice_cols(&x, r, what)?,
        )),
        Projection::Fp8(_) => return Err(SliceError::UnevenSplit),
    })
}

/// A ModelOpt FP8 projection as the checkpoint stores it: E4M3 codes one a
/// byte and one f32 scale (host.zig:101 StoredFp8; the scale is the stored
/// tensor here, its bytes the f32 slice upstream holds).
#[derive(Clone, Debug)]
pub struct StoredFp8<'a> {
    pub weight: Tensor<'a>,
    /// The projection's one scale.
    pub scale: Tensor<'a>,
}

impl StoredFp8<'_> {
    pub fn rows(&self) -> usize {
        self.weight.shape[0]
    }

    pub fn bytes(&self) -> usize {
        self.weight.data.len() + self.scale.data.len()
    }
}

/// A dense MLP's three projections (host.zig:119 DenseMlp).
#[derive(Clone, Debug)]
pub struct DenseMlp<'a> {
    pub gate: Projection<'a>,
    pub up: Projection<'a>,
    pub down: Projection<'a>,
}

/// A gated delta-net layer's tensors (host.zig:124 Linear; the norms, conv,
/// a_log, dt_bias and gnorm are fp32).
#[derive(Clone, Debug)]
pub struct Linear<'a> {
    pub input_norm: Tensor<'a>,
    pub post_norm: Tensor<'a>,
    pub qkv: Projection<'a>,
    pub z: Projection<'a>,
    pub a: Projection<'a>,
    pub b: Projection<'a>,
    pub conv: Tensor<'a>,
    pub a_log: Tensor<'a>,
    pub dt_bias: Tensor<'a>,
    pub gnorm: Tensor<'a>,
    pub out: Projection<'a>,
    pub mlp: Mlp<'a>,
}

/// A full-attention layer's tensors (host.zig:139 Full).
#[derive(Clone, Debug)]
pub struct Full<'a> {
    pub input_norm: Tensor<'a>,
    pub post_norm: Tensor<'a>,
    pub q: Projection<'a>,
    pub k: Projection<'a>,
    pub v: Projection<'a>,
    pub o: Projection<'a>,
    pub q_norm: Tensor<'a>,
    pub k_norm: Tensor<'a>,
    pub mlp: Mlp<'a>,
}

/// A layer's MLP: a dense one or the routed experts (host.zig:121 Mlp).
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "mirrors upstream's union; one layer lives on the host at a time"
)]
pub enum Mlp<'a> {
    Dense(DenseMlp<'a>),
    Routed(tensorfold_core::quant::experts::Routed<'a>),
}

/// The MTP head (host.zig:165 Mtp; the arena and io are Rust's own, and the
/// side table is not kept: the head's tensors own their bytes).
#[derive(Clone, Debug)]
pub struct Mtp<'a> {
    pub fc_e_norm: Tensor<'a>,
    pub fc_h_norm: Tensor<'a>,
    pub fc_e: Projection<'a>,
    pub fc_h: Projection<'a>,
    pub q_norm: Tensor<'a>,
    pub k_norm: Tensor<'a>,
    pub q: Projection<'a>,
    pub k: Projection<'a>,
    pub v: Projection<'a>,
    pub o: Projection<'a>,
    pub final_norm: Tensor<'a>,
    /// None ties with the main model's output head.
    pub head: Option<Projection<'a>>,
    pub input_norm: Option<Tensor<'a>>,
    pub post_norm: Option<Tensor<'a>>,
    pub mlp: Option<Mlp<'a>>,
    pub gated: bool,
}

/// One layer's tensors (host.zig:154 Layer; the port owns its bytes).
#[derive(Clone, Debug)]
pub struct Layer<'a> {
    pub body: Body<'a>,
}

/// One layer's body (host.zig:151 Body).
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "mirrors upstream's union; the loader keeps it on the host once"
)]
pub enum Body<'a> {
    Linear(Linear<'a>),
    Full(Full<'a>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::DType;

    struct Map;

    static FLOATS: [u8; 16] = [0; 16];
    static WORDS: [u8; 64] = [0; 64];
    static TABLE: [u8; 8] = [0; 8];

    impl aggregate::Registry for Map {
        fn get(&self, key: &str) -> Result<Tensor<'_>, tensorfold_core::quant::types::Error> {
            match key {
                "d.weight" => Ok(Tensor {
                    dtype: DType::F32,
                    shape: &[2, 2],
                    data: &FLOATS,
                }),
                "q.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &[2, 8],
                    data: &WORDS,
                }),
                "q.scales" | "q.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &[2, 2],
                    data: &TABLE,
                }),
                _ => Err(tensorfold_core::quant::types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.starts_with("q.")
        }
        fn width(
            &self,
            key: &str,
        ) -> Result<tensorfold_core::quant::mlx_widths::Width, tensorfold_core::quant::types::Error>
        {
            if key == "q" {
                Ok(tensorfold_core::quant::mlx_widths::Width { bits: 4, group: 32 })
            } else {
                Err(tensorfold_core::quant::types::Error::UnexpectedTensor)
            }
        }
    }

    /// The read wraps each format and dispatches its rows and bytes, and a
    /// stored FP8 projection counts its scale (host.zig:18-37).
    #[test]
    fn a_projection_reads_each_format_and_counts_its_bytes() {
        let t = Map;
        let dense = read(&t, "d").unwrap();
        assert_eq!(dense.rows(), 2);
        assert_eq!(dense.bytes(), 16);
        let mlx = read(&t, "q").unwrap();
        assert_eq!(mlx.rows(), 2);
        assert!(mlx.bytes() > 0);
        let fp8 = Projection::Fp8(StoredFp8 {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[4, 8],
                data: &WORDS,
            },
            scale: Tensor {
                dtype: DType::F32,
                shape: &[1],
                data: &[0; 4],
            },
        });
        assert_eq!(fp8.rows(), 4);
        assert_eq!(fp8.bytes(), 64 + 4);
    }

    /// The slice dispatches each format's own cut, the FP8 tensor splitting
    /// its code columns and refusing an odd K (host.zig:50-98).
    #[test]
    fn the_slices_dispatch_each_format() {
        let t = Map;
        let [a, b] = halves(read(&t, "d").unwrap()).unwrap();
        assert_eq!(a.rows(), 2);
        assert_eq!(b.rows(), 2);
        let cut = slice_rows(read(&t, "d").unwrap(), &[slice::Span { from: 1, to: 2 }]).unwrap();
        assert_eq!(cut.rows(), 1);
        let share = slice_cols(
            read(&t, "d").unwrap(),
            slice::Rank { rank: 1, world: 2 },
            "test",
        )
        .unwrap();
        assert_eq!(share.bytes(), 8);
        // the MLX projection halves its words too
        let [a, _] = halves(read(&t, "q").unwrap()).unwrap();
        assert_eq!(a.rows(), 2);
        // the FP8 halves share the scale and refuse an odd K
        let fp8 = Projection::Fp8(StoredFp8 {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[4, 8],
                data: &WORDS,
            },
            scale: Tensor {
                dtype: DType::F32,
                shape: &[1],
                data: &[0; 4],
            },
        });
        let [a, b] = halves(fp8).unwrap();
        assert_eq!(a.bytes(), 16 + 4);
        assert_eq!(b.bytes(), 16 + 4);
        let odd = Projection::Fp8(StoredFp8 {
            weight: Tensor {
                dtype: DType::F8E4M3,
                shape: &[4, 7],
                data: &WORDS,
            },
            scale: Tensor {
                dtype: DType::F32,
                shape: &[1],
                data: &[0; 4],
            },
        });
        assert!(halves(odd).is_err());
    }
}
