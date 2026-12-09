//! Header-only spans for complete routed experts and PLE rows, retaining
//! their stored component layouts.
//!
//! Port of `zig/src/core/fsr/catalog.zig` (98 lines).

use crate::fsr_arena::Expert;
use crate::fsr_reader::Span;
use crate::fsr_rows::Shard;

/// The component suffixes of a stored projection.
pub const SUFFIXES: [&str; 3] = ["weight", "scales", "biases"];
/// The routed projections.
pub const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// The routed experts' spans and per-component strides.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Experts {
    pub spans: Vec<Expert<9>>,
    pub strides: [usize; 9],
}

/// A tensor source by name (upstream's `source.span`).
pub trait Source {
    fn span(&mut self, name: &str) -> Result<Span, CatalogError>;
}

/// The catalog's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogError {
    InvalidPoolShape,
    BadExpertTensor,
    InvalidExpertStride,
    InvalidPleRecipe,
    InvalidRowTable,
    InconsistentRowWidth,
    MissingTensor,
}

impl std::fmt::Display for CatalogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CatalogError::InvalidPoolShape => "InvalidPoolShape",
            CatalogError::BadExpertTensor => "BadExpertTensor",
            CatalogError::InvalidExpertStride => "InvalidExpertStride",
            CatalogError::InvalidPleRecipe => "InvalidPleRecipe",
            CatalogError::InvalidRowTable => "InvalidRowTable",
            CatalogError::InconsistentRowWidth => "InconsistentRowWidth",
            CatalogError::MissingTensor => "MissingTensor",
        })
    }
}

impl std::error::Error for CatalogError {}

fn layer_path(layer: usize, layers: usize, mtp: Option<&str>, proj: &str, suffix: &str) -> String {
    if layer < layers {
        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.{suffix}")
    } else {
        format!("{}.layers.0.mlp.switch_mlp.{proj}.{suffix}", mtp.expect("a draft layer"))
    }
}

/// Every routed expert's component spans, a block a layer (the draft layer
/// last), `count` experts the block (upstream catalog.zig:9 experts).
pub fn experts<S: Source>(
    source: &mut S,
    layers: usize,
    count: usize,
    mtp: Option<&str>,
) -> Result<Experts, CatalogError> {
    if layers == 0 || count == 0 {
        return Err(CatalogError::InvalidPoolShape);
    }
    let blocks = layers + usize::from(mtp.is_some());
    let mut spans = vec![[Span::default(); 9]; blocks.checked_mul(count).ok_or(CatalogError::BadExpertTensor)?];
    let mut strides = [0usize; 9];
    for layer in 0..blocks {
        for (pi, proj) in PROJECTIONS.iter().enumerate() {
            for (ci, suffix) in SUFFIXES.iter().enumerate() {
                let span = source.span(&layer_path(layer, layers, mtp, proj, suffix))?;
                if span.length == 0 || span.length % count != 0 {
                    return Err(CatalogError::BadExpertTensor);
                }
                let stride = span.length / count;
                if stride % if ci == 0 { 4 } else { 2 } != 0 {
                    return Err(CatalogError::InvalidExpertStride);
                }
                strides[3 * pi + ci] = strides[3 * pi + ci].max(stride);
                for expert in 0..count {
                    let mut part = span;
                    part.length = stride;
                    part.offset += (expert * stride) as u64;
                    spans[layer * count + expert][3 * pi + ci] = part;
                }
            }
        }
    }
    Ok(Experts { spans, strides })
}

/// The physical strides alone, for locality-only tracing (upstream
/// catalog.zig:39 expertStrides).
pub fn expert_strides<S: Source>(
    source: &mut S,
    layers: usize,
    count: usize,
    mtp: Option<&str>,
) -> Result<[usize; 9], CatalogError> {
    if layers == 0 || count == 0 {
        return Err(CatalogError::InvalidPoolShape);
    }
    let mut out = [0usize; 9];
    for layer in 0..layers + usize::from(mtp.is_some()) {
        for (pi, proj) in PROJECTIONS.iter().enumerate() {
            for (ci, suffix) in SUFFIXES.iter().enumerate() {
                let span = source.span(&layer_path(layer, layers, mtp, proj, suffix))?;
                if span.length == 0 || span.length % count != 0 {
                    return Err(CatalogError::BadExpertTensor);
                }
                out[3 * pi + ci] = out[3 * pi + ci].max(span.length / count);
            }
        }
    }
    Ok(out)
}

/// The PLE table's shards: each one's rows and its three component spans
/// (upstream catalog.zig:57 ple).
pub fn ple<S: Source>(
    source: &mut S,
    spelling: &str,
    shards: usize,
    width: usize,
    bits: usize,
    group: usize,
) -> Result<Vec<Shard>, CatalogError> {
    if shards == 0 || width == 0 || group == 0 || width % group != 0 {
        return Err(CatalogError::InvalidPleRecipe);
    }
    if !(2..=8).contains(&bits) || bits == 7 || width * bits % 32 != 0 {
        return Err(CatalogError::InvalidPleRecipe);
    }
    let sizes = [width * bits / 8, width / group * 2, width / group * 2];
    let mut out = Vec::with_capacity(shards);
    for i in 0..shards {
        let mut shard = Shard::default();
        for (j, (suffix, size)) in SUFFIXES.iter().zip(sizes).enumerate() {
            let path = format!(
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.{spelling}{i}.{suffix}"
            );
            let span = source.span(&path)?;
            if span.length == 0 || span.length % size != 0 {
                return Err(CatalogError::InvalidRowTable);
            }
            let n = span.length / size;
            if j == 0 {
                shard.rows = n;
            } else if shard.rows != n {
                return Err(CatalogError::InconsistentRowWidth);
            }
            shard.parts[j] = span;
        }
        out.push(shard);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Src {
        count: usize,
    }

    impl Source for Src {
        fn span(&mut self, name: &str) -> Result<Span, CatalogError> {
            if !name.contains("switch_mlp") {
                return Err(CatalogError::MissingTensor);
            }
            Ok(Span {
                file: if name.starts_with("mtp.") { 1 } else { 0 },
                offset: 128,
                length: self.count * 8,
            })
        }
    }

    #[test]
    fn slices_every_component_and_includes_the_draft_layer_without_touching_payload() {
        // upstream catalog.zig:78's test
        let got = experts(&mut Src { count: 4 }, 2, 4, Some("mtp")).unwrap();
        assert_eq!(got.spans.len(), 12);
        for (i, expert) in got.spans.iter().enumerate() {
            for span in expert {
                assert_eq!(span.offset, 128 + (i % 4 * 8) as u64);
                assert_eq!(span.length, 8);
                assert_eq!(span.file, if i < 8 { 0 } else { 1 });
            }
        }
        assert_eq!(got.strides, [8; 9]);
        assert_eq!(
            expert_strides(&mut Src { count: 4 }, 2, 4, Some("mtp")).unwrap(),
            got.strides
        );
        assert_eq!(
            experts(&mut Src { count: 3 }, 2, 5, None).err(),
            Some(CatalogError::BadExpertTensor)
        );
    }

    #[test]
    fn the_ple_recipe_checks_its_widths_and_shards() {
        struct Ple;
        impl Source for Ple {
            fn span(&mut self, _name: &str) -> Result<Span, CatalogError> {
                // four rows, each component 4 bytes a row (an 8-wide 4-bit
                // weight packs 4 bytes; its scales and biases are 4)
                Ok(Span { file: 0, offset: 0, length: 4 * 4 })
            }
        }
        let shards = ple(&mut Ple, "shard_", 2, 8, 4, 4).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].rows, 4);
        assert_eq!(ple(&mut Ple, "shard_", 2, 5, 4, 4).err(), Some(CatalogError::InvalidPleRecipe));
        assert_eq!(ple(&mut Ple, "shard_", 0, 4, 4, 4).err(), Some(CatalogError::InvalidPleRecipe));
        assert_eq!(ple(&mut Ple, "shard_", 2, 4, 7, 4).err(), Some(CatalogError::InvalidPleRecipe));
    }
}
