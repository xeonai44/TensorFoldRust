//! What the loader hands the GPU, still on the host: the Python TextModel's
//! layers with the bytes its kernels read.
//!
//! Port of `zig/src/families/qwen3_5/weights/host.zig:7-38, 100-162` (the
//! projection union, the stored FP8 tensor and the layer shapes). The slice
//! dispatches (`halves`, `sliceRows`, `sliceCols`) need the aggregator's
//! ownership design and are the next unit.

use tensorfold_core::quant::{aggregate, bf16, dense, mlx_dequant};
use tensorfold_safetensors::Tensor;

/// A projection as its format read it from the checkpoint
/// (host.zig:10 Projection).
#[derive(Clone, Debug)]
pub enum Projection<'a> {
    Mlx(mlx_dequant::Packed<'a>),
    Dense(dense::Host<'a>),
    Bf16(bf16::Host<'a>),
    Fp8(StoredFp8<'a>),
}

impl Projection<'_> {
    /// Output rows N.
    pub fn rows(&self) -> usize {
        match self {
            Projection::Mlx(h) => mlx_dequant::rows(&h.host()),
            Projection::Dense(h) => dense::rows(h),
            Projection::Bf16(h) => bf16::rows(h),
            Projection::Fp8(h) => h.rows(),
        }
    }

    /// The host bytes the projection holds.
    pub fn bytes(&self) -> usize {
        match self {
            Projection::Mlx(h) => mlx_dequant::bytes(&h.host()),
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
}
