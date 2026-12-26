//! A native Gemma 4 dense model's host state: the admitted config, the image
//! tower tag, the drafter's taps and the fused-path choice.
//!
//! Port of `zig/src/families/gemma4/model.zig` (237 lines) — the host
//! config/model part. The Metal device, checkpoint, weights, kernels,
//! pipelines and vision tower stay device-bound gaps.

use crate::config::{Config, MAX_LAYERS};
use crate::image::Layout;
use crate::vision_unified;

/// The image input kind: the 31B's tower (encoder) or the 12B's embedder
/// (model.zig:17 `Tower`). The device objects stay in the Metal tranche.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tower {
    Encoder,
    Embedder,
}

impl Tower {
    /// The patches' order the processor writes for this input (model.zig:35
    /// `layout`).
    #[must_use]
    pub fn layout(self) -> Layout {
        match self {
            Tower::Encoder => Layout::Patches,
            Tower::Embedder => Layout::Merged,
        }
    }
}

/// Why the model host operation refused (model.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGemmaTaps,
    NoGemmaVision,
    UnexpectedGemmaVisionTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGemmaTaps => "BadGemmaTaps",
            Error::NoGemmaVision => "NoGemmaVision",
            Error::UnexpectedGemmaVisionTensor => "UnexpectedGemmaVisionTensor",
        })
    }
}

impl std::error::Error for Error {}

impl From<vision_unified::Error> for Error {
    fn from(e: vision_unified::Error) -> Self {
        match e {
            vision_unified::Error::UnexpectedGemmaVisionTensor => {
                Error::UnexpectedGemmaVisionTensor
            }
            vision_unified::Error::GemmaImageGrid => {
                // model.zig has no image-grid refusal; this arm keeps the
                // conversion total for the shared admission helpers
                Error::UnexpectedGemmaVisionTensor
            }
        }
    }
}

/// The model's host record (model.zig:54 `Model`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub config: Config,
    /// A drafter's tapped layers: each layer's index among the taps (-1:
    /// untapped), and how many there are (model.zig:71 `tap_of`, `taps`).
    pub tap_of: [i8; MAX_LAYERS],
    pub taps: u32,
    /// One-row windows take the fused pipelines when every linear is 4/64
    /// (model.zig:74 `fuse`).
    pub fuse: bool,
    /// The image input, once loadVision read it (model.zig:76 `vision`).
    pub vision: Option<Tower>,
}

impl Model {
    /// The host model around `config`: taps cleared, no vision, the fused
    /// path chosen by the widths (model.zig:78 `load`'s host fields).
    #[must_use]
    pub fn new(config: Config) -> Model {
        let fuse = config.widths.all_fast(config.geo.layers);
        Model {
            config,
            tap_of: [-1; MAX_LAYERS],
            taps: 0,
            fuse,
            vision: None,
        }
    }

    /// The drafter's taps, in its feature order: each a layer whose output
    /// (layer scalar applied) it reads (model.zig:183 `setTaps`).
    ///
    /// # Errors
    /// [`Error::BadGemmaTaps`] for an empty list, more than eight taps, a
    /// layer out of range or a duplicate.
    pub fn set_taps(&mut self, layers: &[u32]) -> Result<(), Error> {
        if layers.is_empty() || layers.len() > 8 {
            return Err(Error::BadGemmaTaps);
        }
        let mut tap_of = [-1i8; MAX_LAYERS];
        for (t, &l) in layers.iter().enumerate() {
            let l = l as usize;
            if l >= self.config.geo.layers || tap_of[l] >= 0 {
                return Err(Error::BadGemmaTaps);
            }
            tap_of[l] = t as i8;
        }
        self.tap_of = tap_of;
        self.taps = layers.len() as u32;
        Ok(())
    }

    /// The loaded image tower's patch order (model.zig:35 `Tower.layout`).
    #[must_use]
    pub fn tower_layout(&self) -> Option<Layout> {
        self.vision.map(Tower::layout)
    }

    /// The checkpoint's image input admission (model.zig:164 `loadVision`):
    /// the 12B's embedder requires the embedder tensor and the trained
    /// output width, the 31B's tower requires its input projection.
    ///
    /// A failed admission leaves `vision` as it was, so deinit frees nothing
    /// that was never made (model.zig:209's invariant). The device checkpoint
    /// tensor-shape and pipeline checks stay a Metal gap.
    ///
    /// # Errors
    /// [`Error::NoGemmaVision`] when the checkpoint has no tower,
    /// [`Error::UnexpectedGemmaVisionTensor`] for a wrong embedder geometry.
    pub fn load_vision(&mut self, tensor_names: &[&str]) -> Result<(), Error> {
        if self.vision.is_some() {
            return Ok(());
        }
        if self.config.geo.unified() {
            if !vision_unified::present(tensor_names) {
                return Err(Error::NoGemmaVision);
            }
            if self.config.geo.hidden != vision_unified::WIDTH {
                return Err(Error::UnexpectedGemmaVisionTensor);
            }
            self.vision = Some(Tower::Embedder);
            return Ok(());
        }
        if !tensor_names.contains(&"vision_tower.patch_embedder.input_proj.weight") {
            return Err(Error::NoGemmaVision);
        }
        self.vision = Some(Tower::Encoder);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, DENSE31B, E4B, UNIFIED12B};

    const FIXTURE_E4B: &str = include_str!("../tests/fixtures/config_e4b.json");
    const FIXTURE_12B: &str = include_str!("../tests/fixtures/config_12b.json");

    /// Mirrors model.zig:209 (host part): a tower that fails to load leaves
    /// the model without one, so deinit frees nothing that was never made.
    /// Adapted to the host admission seam (the safetensors directory read and
    /// Embedder.load pipelines stay a device gap).
    #[test]
    fn a_tower_that_fails_to_load_leaves_the_model_without_one_so_deinit_frees_nothing_that_was_never_made()
    {
        let mut config = config::parse(FIXTURE_12B.as_bytes()).unwrap();
        config.geo.hidden = vision_unified::WIDTH + 1; // a width the embedder cannot project to: Embedder.load refuses it
        let mut m = Model::new(config);
        assert_eq!(
            m.load_vision(&[vision_unified::PRESENT_TENSOR]),
            Err(Error::UnexpectedGemmaVisionTensor)
        );
        assert!(m.vision.is_none());
        assert_eq!(m.tower_layout(), None);
        // the same name without the tensor is NoGemmaVision, also leaving it null
        assert_eq!(m.load_vision(&["model.norm.weight"]), Err(Error::NoGemmaVision));
        assert!(m.vision.is_none());
    }

    /// Port-added: the tower tag chooses the merged or patch layout, and the
    /// embedder is admitted at its trained width.
    #[test]
    fn port_added_the_tower_tag_chooses_the_layout_and_the_embedder_is_admitted_at_its_width() {
        let config = config::parse(FIXTURE_12B.as_bytes()).unwrap();
        let mut m = Model::new(config);
        assert!(m.fuse); // the 12B fixture is uniform 4-bit
        m.load_vision(&[vision_unified::PRESENT_TENSOR]).unwrap();
        assert_eq!(m.vision, Some(Tower::Embedder));
        assert_eq!(m.tower_layout(), Some(Layout::Merged));
        assert_eq!(Tower::Encoder.layout(), Layout::Patches);
        m.load_vision(&[]).unwrap(); // already loaded stays loaded

        let mut dense = Model::new(Config {
            geo: DENSE31B,
            ..config::parse(FIXTURE_E4B.as_bytes()).unwrap()
        });
        assert_eq!(dense.load_vision(&[]), Err(Error::NoGemmaVision));
        dense
            .load_vision(&["vision_tower.patch_embedder.input_proj.weight"])
            .unwrap();
        assert_eq!(dense.tower_layout(), Some(Layout::Patches));
        assert_eq!(DENSE31B.hidden, 5376);
        assert_eq!(E4B.layers, 42);
        assert_eq!(UNIFIED12B.layers, 48);
    }

    /// Port-added: the drafter's taps are validated and kept in feature
    /// order, as model.zig:183 setTaps.
    #[test]
    fn port_added_the_drafters_taps_are_validated_and_kept_in_feature_order() {
        let mut m = Model::new(config::parse(FIXTURE_E4B.as_bytes()).unwrap());
        m.set_taps(&[3, 7]).unwrap();
        assert_eq!(m.taps, 2);
        assert_eq!(m.tap_of[3], 0);
        assert_eq!(m.tap_of[7], 1);
        assert_eq!(m.tap_of[0], -1);
        assert_eq!(m.set_taps(&[]), Err(Error::BadGemmaTaps));
        assert_eq!(m.set_taps(&[1; 9]), Err(Error::BadGemmaTaps));
        assert_eq!(m.set_taps(&[42]), Err(Error::BadGemmaTaps));
        assert_eq!(m.set_taps(&[3, 3]), Err(Error::BadGemmaTaps));
        // a refused call leaves the previous taps intact
        assert_eq!(m.taps, 2);
        assert_eq!(m.tap_of[3], 0);
    }
}
