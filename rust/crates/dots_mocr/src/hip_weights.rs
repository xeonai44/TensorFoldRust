//! One owner for the checkpoint's unchanged BF16 tensors on HIP, admitted before
//! device allocation: the aligned layout of `hip_weights.zig` (109 lines).
//!
//! Host subset: `Placement`, `Layout::init` and the weight-budget admission that
//! runs before any runtime call. `hip.DeviceBuffer` allocation, shard upload and
//! `Weights::load`/`get`/`deinit` stay device gaps.

use crate::config::Config;
use crate::weights::{self, Spec, WeightError};

/// One tensor's spec and its 256-byte aligned offset in the shared buffer.
///
/// Upstream: `hip_weights.zig:9  pub const Placement`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub spec: Spec,
    pub offset: usize,
}

/// The admitted layout of every inventory tensor.
///
/// Upstream: `hip_weights.zig:11  pub const Layout`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Layout {
    pub tensors: Vec<Placement>,
    pub bytes: usize,
}

impl Layout {
    /// `c` must have passed config admission; every tensor starts on a 256-byte boundary.
    ///
    /// Upstream: `hip_weights.zig:17  Layout.init`.
    ///
    /// # Errors
    /// [`WeightError::DotsExtent`] if the aligned offsets or total overflow `usize`
    /// (unreachable for an admitted config; Zig returns `error.Overflow`).
    pub fn init(c: &Config) -> Result<Layout, WeightError> {
        let specs = weights::inventory(c);
        let mut tensors = Vec::with_capacity(specs.len());
        let mut bytes = 0usize;
        for s in specs {
            let pad = (256 - bytes % 256) % 256;
            let offset = bytes.checked_add(pad).ok_or(WeightError::DotsExtent)?;
            let size = s.bytes();
            let end = offset.checked_add(size).ok_or(WeightError::DotsExtent)?;
            tensors.push(Placement { spec: s, offset });
            bytes = end;
        }
        Ok(Layout { tensors, bytes })
    }

    /// The placement of `name`, if the inventory holds it.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Placement> {
        self.tensors.iter().find(|p| p.spec.name == name)
    }

    /// The budget admission `Weights.load` performs before inspecting the
    /// checkpoint or touching the runtime (`hip_weights.zig:46`).
    ///
    /// # Errors
    /// [`WeightError::DotsWeightsDoNotFit`] when the aligned bytes exceed `budget`.
    pub fn fit(&self, budget: usize) -> Result<(), WeightError> {
        if self.bytes > budget {
            return Err(WeightError::DotsWeightsDoNotFit);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};

    /// Mirrors `hip_weights.zig:92` test "dots HIP weights: layout is complete, disjoint, aligned and admitted before runtime calls".
    #[test]
    fn dots_hip_weights_layout_is_complete_disjoint_aligned_and_admitted_before_runtime_calls() {
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        let layout = Layout::init(&c).unwrap();
        assert_eq!(643, layout.tensors.len());
        assert_eq!(6_078_358_528, layout.bytes);
        let mut end = 0usize;
        for place in &layout.tensors {
            assert_eq!(0, place.offset % 256);
            assert!(place.offset >= end);
            end = place.offset + place.spec.bytes();
        }
        assert_eq!(layout.bytes, end);
        assert_eq!(
            Err(WeightError::DotsWeightsDoNotFit),
            layout.fit(layout.bytes - 1)
        );
        assert_eq!(Ok(()), layout.fit(layout.bytes));
        // Port-added: name lookup and the aligned placement of the first tensors.
        assert_eq!(0, layout.get("model.embed_tokens.weight").unwrap().offset);
        let head = layout.get("lm_head.weight").unwrap();
        assert_eq!(head.offset % 256, 0);
        assert!(head.offset >= 256 * 151_936);
        assert_eq!(None, layout.get("missing.weight"));
    }
}
