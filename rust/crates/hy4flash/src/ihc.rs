//! FP32 weights and parameters for Hy4-flash's independent hyper-connections.
//!
//! Port of `zig/src/families/hy4_flash/ihc.zig` (63 lines).

use tensorfold_safetensors::{DType, Tensor};

use crate::loader::{Error as LoaderError, Loaded};

/// Upstream: `ihc.zig:4  pub const streams`.
pub const STREAMS: usize = 4;

/// Upstream: `ihc.zig:5  pub const Which`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Attention(u32),
    FeedForward(u32),
    Head,
}

/// Upstream: `ihc.zig:7  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub rows: u32,
    pub width: u32,
    pub gates: u32,
    pub eps: f32,
    pub gate_eps: f32,
    pub post_magnitude: f32,
}

/// The module's refusals (upstream `ihc.zig`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4IhcShape,
    BadHy4IhcLayer,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadHy4IhcShape => "BadHy4IhcShape",
            Error::BadHy4IhcLayer => "BadHy4IhcLayer",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl Shape {
    /// Upstream: `ihc.zig:15  Shape.check`.
    ///
    /// # Errors
    /// [`Error::BadHy4IhcShape`] outside the kernel's bounds.
    pub fn check(self) -> Result<(), Error> {
        if self.rows == 0
            || self.rows > u16::MAX as u32
            || self.width == 0
            || self.width > 8192
            || (self.gates != STREAMS as u32 && self.gates != 2 * STREAMS as u32)
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.gate_eps.is_finite()
            || self.gate_eps < 0.0
            || !self.post_magnitude.is_finite()
            || self.post_magnitude < 0.0
        {
            return Err(Error::BadHy4IhcShape);
        }
        Ok(())
    }
}

/// Upstream: `ihc.zig:24  pub const Weights`.
#[derive(Clone, Debug)]
pub struct Weights<'a> {
    pub project: Tensor<'a>,
    pub bias: Tensor<'a>,
    pub scale: Tensor<'a>,
    pub shape: Shape,
}

impl<'a> Weights<'a> {
    /// Upstream: `ihc.zig:31  Weights.read`.
    ///
    /// # Errors
    /// [`Error::BadHy4IhcShape`], [`Error::BadHy4IhcLayer`], or a checkpoint
    /// refusal.
    pub fn read(model: &'a Loaded, which: Which, rows: u32) -> Result<Weights<'a>, LoaderError> {
        let config = &model.config.text_config;
        if config.hc_mult != STREAMS as u32 {
            return Err(LoaderError::Ihc(Error::BadHy4IhcShape));
        }
        let base = match which {
            Which::Attention(layer) => block_prefix(
                layer,
                config.num_hidden_layers,
                "hc_attn_layer",
            )?,
            Which::FeedForward(layer) => block_prefix(
                layer,
                config.num_hidden_layers,
                "hc_mlp_layer",
            )?,
            Which::Head => "model.hc_head.hc_head_".to_owned(),
        };
        let gates: u32 = if which == Which::Head {
            STREAMS as u32
        } else {
            2 * STREAMS as u32
        };
        let shape = Shape {
            rows,
            width: config.hidden_size,
            gates,
            eps: config.rms_norm_eps,
            gate_eps: config.hc_eps,
            post_magnitude: config.hc_magnitude,
        };
        shape.check()?;
        let project = model.checkpoint.expect(
            &format!("{base}fn"),
            DType::F32,
            &[gates as usize, STREAMS * shape.width as usize],
        )?;
        let bias = model
            .checkpoint
            .expect(&format!("{base}base"), DType::F32, &[gates as usize])?;
        let scale = model.checkpoint.expect(
            &format!("{base}scale"),
            DType::F32,
            &[(gates / STREAMS as u32) as usize],
        )?;
        Ok(Weights {
            project,
            bias,
            scale,
            shape,
        })
    }
}

fn block_prefix(layer: u32, layers: u32, name: &str) -> Result<String, Error> {
    if layer >= layers {
        return Err(Error::BadHy4IhcLayer);
    }
    Ok(format!("model.layers.{layer}.{name}.hc_pre.hc_"))
}
