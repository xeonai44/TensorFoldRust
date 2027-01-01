//! Gemma 4 CUDA load admission for the E-series per-layer linears.
//!
//! Port of the host half of `zig/src/families/gemma4/cuda_weights.zig`
//! (`requireAffineInputs` at `:206`, and its call from `load` at `:200`)
//! plus both inline walks (`:362` and `:377`). The device weight loader,
//! packing and kernel launches stay CUDA gaps.

use crate::config::{self, Config};

/// A CUDA admission refusal. The two E-series refusals keep upstream names;
/// dense and config refusals carry [`config::Error`] unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Config(config::Error),
    GemmaLayerInputBf16NotServed,
    GemmaESeriesImagesNotServed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => write!(f, "{e}"),
            Error::GemmaLayerInputBf16NotServed => f.write_str("GemmaLayerInputBf16NotServed"),
            Error::GemmaESeriesImagesNotServed => f.write_str("GemmaESeriesImagesNotServed"),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

/// The CUDA E-series reads its per-layer linears and token table at an MLX
/// affine width only (a BF16 one: dense rows, next).
///
/// Upstream: `cuda_weights.zig:206  pub fn requireAffineInputs`.
///
/// # Errors
/// [`Error::GemmaLayerInputBf16NotServed`] when any per-layer input linear or
/// the token table is stored as BF16.
pub fn require_affine_inputs(c: &Config) -> Result<(), Error> {
    if c.geo.layer_input == 0 {
        return Ok(());
    }
    let ws = &c.widths;
    if ws.model_project.is_none() || ws.layer_table.is_none() {
        return Err(Error::GemmaLayerInputBf16NotServed);
    }
    for i in 0..c.geo.layers {
        if ws.layer_gate[i].is_none() || ws.layer_project[i].is_none() {
            return Err(Error::GemmaLayerInputBf16NotServed);
        }
    }
    Ok(())
}

/// The admission `cuda_weights.zig:200  load` performs before opening any
/// checkpoint or touching the device: the E-series needs affine per-layer
/// inputs and serves no images; every other geometry must be dense.
///
/// # Errors
/// The first refusal in upstream order.
pub fn require_cuda_load(c: &Config, images: bool) -> Result<(), Error> {
    if c.geo.layer_input != 0 {
        require_affine_inputs(c)?;
    } else {
        c.require_dense()?;
    }
    if c.geo.layer_input != 0 && images {
        return Err(Error::GemmaESeriesImagesNotServed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widths::FAST;

    /// The release's E4B config, byte-identical to
    /// `zig/src/families/gemma4/fixtures/config_e4b.json`.
    const FIXTURE_E4B: &str = include_str!("../tests/fixtures/config_e4b.json");

    /// Mirrors `cuda_weights.zig:362` "an E-series checkpoint with BF16
    /// per-layer linears is refused before a weight is read or the device is
    /// touched". Labelled adaptation: the safe host seam is the admission
    /// gate itself, since the device loader is unported.
    #[test]
    fn an_e_series_checkpoint_with_bf16_per_layer_linears_is_refused_before_a_weight_is_read() {
        let bf16 = FIXTURE_E4B.replace(
            "\"mode\": \"affine\"",
            "\"mode\": \"affine\", \"layers.3.per_layer_input_gate\": false",
        );
        assert_ne!(bf16, FIXTURE_E4B);
        let c = config::parse(bf16.as_bytes()).expect("the edited E4B config parses");
        assert_eq!(
            require_cuda_load(&c, false),
            Err(Error::GemmaLayerInputBf16NotServed)
        );
        assert_eq!(
            require_cuda_load(&c, true),
            Err(Error::GemmaLayerInputBf16NotServed)
        );
    }

    /// Mirrors `cuda_weights.zig:377` "the CUDA E-series takes affine
    /// per-layer linears and refuses a BF16 one by name".
    #[test]
    fn the_cuda_e_series_takes_affine_per_layer_linears_and_refuses_a_bf16_one_by_name() {
        let mut c = config::parse(FIXTURE_E4B.as_bytes()).expect("the release E4B config");
        assert_eq!(require_affine_inputs(&c), Ok(()));
        c.widths.layer_gate[7] = None;
        assert_eq!(
            require_affine_inputs(&c),
            Err(Error::GemmaLayerInputBf16NotServed)
        );
        c.widths.layer_gate[7] = Some(FAST);
        c.widths.model_project = None;
        assert_eq!(
            require_affine_inputs(&c),
            Err(Error::GemmaLayerInputBf16NotServed)
        );
    }

    /// Port-added: the image refusal and dense path of `load`'s admission
    /// gate, including a missing projection or token table on the E-series.
    #[test]
    fn port_added_cuda_load_admission_covers_images_dense_and_every_bf16_input_field() {
        let mut c = config::parse(FIXTURE_E4B.as_bytes()).expect("the release E4B config");
        assert_eq!(require_cuda_load(&c, false), Ok(()));
        assert_eq!(
            require_cuda_load(&c, true),
            Err(Error::GemmaESeriesImagesNotServed)
        );
        c.widths.layer_table = None;
        assert_eq!(
            require_cuda_load(&c, false),
            Err(Error::GemmaLayerInputBf16NotServed)
        );
        let mut e = config::parse(FIXTURE_E4B.as_bytes()).expect("the release E4B config");
        e.widths.layer_project[41] = None;
        assert_eq!(
            require_affine_inputs(&e),
            Err(Error::GemmaLayerInputBf16NotServed)
        );
        // A dense geometry skips the affine-input rule and keeps requireDense's order.
        let mut dense = config::parse(FIXTURE_E4B.as_bytes()).expect("the release E4B config");
        dense.geo.layer_input = 0;
        dense.geo.shared_layers = 0;
        dense.geo.keys_are_values = true;
        assert_eq!(require_cuda_load(&dense, true), Ok(()));
        dense.geo.shared_layers = 2;
        assert_eq!(
            require_cuda_load(&dense, false),
            Err(Error::Config(config::Error::GemmaSharedKvNotServed))
        );
        dense.geo.shared_layers = 0;
        dense.geo.keys_are_values = false;
        assert_eq!(
            require_cuda_load(&dense, false),
            Err(Error::Config(config::Error::GemmaKeysNotValues))
        );
        assert_eq!(
            Error::GemmaESeriesImagesNotServed.to_string(),
            "GemmaESeriesImagesNotServed"
        );
        assert_eq!(
            Error::GemmaLayerInputBf16NotServed.to_string(),
            "GemmaLayerInputBf16NotServed"
        );
    }
}
