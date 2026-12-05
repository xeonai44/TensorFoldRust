//! Header-checked borrowed checkpoint views preserve the declared affine
//! format and tensor dtype.
//!
//! Port of `zig/src/families/flashnext/weights.zig` (75 lines). The
//! checkpoint's tensors borrow the shards (upstream's `ckpt.Tensor`), so
//! the reader's views borrow the checkpoint the same way.

use crate::affine::{Header, Shape, Spec};
use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_safetensors::Tensor;
use tensorfold_core::DType;

/// Upstream: weights.zig:6  Matrix.
pub enum Matrix<'a> {
    Raw(Tensor<'a>),
    Quantized {
        weight: Tensor<'a>,
        scales: Tensor<'a>,
        biases: Tensor<'a>,
        shape: Shape,
        spec: Spec,
    },
}

/// Why a view refused (upstream's error set).
#[derive(Debug, PartialEq)]
pub enum Error {
    InvalidFlashFloatingTensor,
    InvalidFlashMatrix,
    DisabledPackedProjection,
    MissingTensor,
    UnexpectedTensor,
    Affine(crate::affine::MetadataError),
    Config(crate::config::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::InvalidFlashFloatingTensor => "invalid flash floating tensor",
            Error::InvalidFlashMatrix => "invalid flash matrix",
            Error::DisabledPackedProjection => "a packed projection is disabled",
            Error::MissingTensor => "the checkpoint has no tensor",
            Error::UnexpectedTensor => "a tensor is not what the reader expects",
            Error::Affine(e) => return write!(f, "{e}"),
            Error::Config(e) => return write!(f, "{e}"),
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

impl From<crate::affine::MetadataError> for Error {
    fn from(e: crate::affine::MetadataError) -> Error {
        Error::Affine(e)
    }
}

impl From<crate::config::Error> for Error {
    fn from(e: crate::config::Error) -> Error {
        Error::Config(e)
    }
}

/// A tensor's header (the affine metadata's reads).
fn header<'a>(t: &'a Tensor<'a>) -> Header<'a> {
    Header { dtype: t.dtype, shape: t.shape, bytes: t.data.len() }
}

/// Upstream: weights.zig:19  Reader.
pub struct Reader<'c, 'cf> {
    pub checkpoint: &'c Checkpoint,
    pub config: &'cf crate::config::Config,
}

impl<'c, 'cf> Reader<'c, 'cf> {
    pub fn new(checkpoint: &'c Checkpoint, config: &'cf crate::config::Config) -> Reader<'c, 'cf> {
        Reader { checkpoint, config }
    }

    /// Upstream: weights.zig:25  tensor.
    fn tensor(&self, path: &str, suffix: &str) -> Result<Tensor<'c>, Error> {
        self.checkpoint
            .get(&format!("{path}.{suffix}"))
            .map_err(|_| Error::MissingTensor)
    }

    /// Upstream: weights.zig:31  plain.
    pub fn plain(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<Tensor<'c>, Error> {
        self.checkpoint
            .expect(name, dtype, shape)
            .map_err(|_| Error::UnexpectedTensor)
    }

    /// Upstream: weights.zig:35  floating.
    pub fn floating(&self, name: &str, shape: &[usize]) -> Result<Tensor<'c>, Error> {
        let t = self.checkpoint.get(name).map_err(|_| Error::MissingTensor)?;
        if t.dtype != DType::BF16 && t.dtype != DType::F16 && t.dtype != DType::F32 {
            return Err(Error::InvalidFlashFloatingTensor);
        }
        if !t.is(t.dtype, shape) {
            return Err(Error::InvalidFlashFloatingTensor);
        }
        Ok(t)
    }

    /// Upstream: weights.zig:42  matrix — raw floating storage, or the
    /// quantized trio whose header metadata proves the declared shape.
    pub fn matrix(&self, path: &str, experts: usize, n: usize, k: usize) -> Result<Matrix<'c>, Error> {
        let weight = self.tensor(path, "weight")?;
        let rank: usize = if experts == 1 { 2 } else { 3 };
        if experts == 0 || n == 0 || k == 0 || weight.shape.len() != rank {
            return Err(Error::InvalidFlashMatrix);
        }
        if weight.dtype != DType::U32 {
            if weight.dtype != DType::BF16 && weight.dtype != DType::F16 && weight.dtype != DType::F32 {
                return Err(Error::InvalidFlashMatrix);
            }
            if weight.shape[rank - 2] != n
                || weight.shape[rank - 1] != k
                || (rank == 3 && weight.shape[0] != experts)
            {
                return Err(Error::InvalidFlashMatrix);
            }
            return Ok(Matrix::Raw(weight));
        }
        let spec = self
            .config
            .quantization(path)?
            .ok_or(Error::DisabledPackedProjection)?;
        let scales = self.tensor(path, "scales")?;
        let biases = self.tensor(path, "biases")?;
        let shape = crate::affine::matrix(header(&weight), header(&scales), header(&biases), spec)?;
        if shape.experts != experts || shape.n != n || shape.k != k {
            return Err(Error::InvalidFlashMatrix);
        }
        Ok(Matrix::Quantized { weight, scales, biases, shape, spec })
    }

    /// Upstream: weights.zig:66  bodyReadout.
    pub fn body_readout(&self, embedding: bool) -> Result<Matrix<'c>, Error> {
        self.matrix(
            if embedding {
                "language_model.model.embed_tokens"
            } else {
                "language_model.lm_head"
            },
            1,
            self.config.vocab,
            self.config.hidden,
        )
    }

    /// Upstream: weights.zig:71  hc.
    pub fn hc(&self, path: &str, inject: bool) -> Result<HyperConnection<'c>, Error> {
        let wide = self.config.wide()?;
        Ok(HyperConnection {
            norm: self.floating(&format!("{path}.hc_norm.weight"), &[wide])?,
            down: self.matrix_path(path, "input_mix_weight_down", self.config.hc_lowrank, wide)?,
            up: self.matrix_path(path, "input_mix_weight_up", wide, self.config.hc_lowrank)?,
            inject: if inject {
                Some(self.matrix_path(path, "block_inject_weight", self.config.hc_count, wide)?)
            } else {
                None
            },
        })
    }

    /// Upstream: weights.zig:80  matrixPath.
    fn matrix_path(&self, path: &str, suffix: &str, n: usize, k: usize) -> Result<Matrix<'c>, Error> {
        self.matrix(&format!("{path}.{suffix}"), 1, n, k)
    }
}

/// Upstream: weights.zig:87  HyperConnection.
pub struct HyperConnection<'a> {
    pub norm: Tensor<'a>,
    pub down: Matrix<'a>,
    pub up: Matrix<'a>,
    pub inject: Option<Matrix<'a>>,
}
