//! The prompt path's weights, bf16 read in place: the text encoder's first
//! layers and the transformer's front end.
//!
//! Port of `zig/src/families/h3/prompt_weights.zig` (219 lines). The host
//! layout rules are ported: index parsing ([`names_from_index`],
//! [`selected_files`]), checkpoint name filters ([`TextNames`],
//! [`FrontNames`]) and the host shard shape/alignment check ([`Shards`]).
//! `open`/`loadText`/`loadRefiner` map Metal buffers and read ahead through
//! `read_ahead`; that device mapping stays a documented gap.

use std::collections::{HashMap, HashSet};

use serde_json::Value;
use tensorfold_safetensors::{DType, Entry, Header};

use crate::picture_prompt::{self as rules, RELEASED_REFINER};
use crate::report;

/// Why a prompt weight lookup failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    H3UnexpectedTensor,
    H3UnalignedTensor,
    H3BadShardIndex,
    H3TokenOutOfRange,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::H3UnexpectedTensor => "H3UnexpectedTensor",
            Error::H3UnalignedTensor => "H3UnalignedTensor",
            Error::H3BadShardIndex => "H3BadShardIndex",
            Error::H3TokenOutOfRange => "H3TokenOutOfRange",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// One mapped shard's host header and data start
/// (upstream `prompt_weights.zig:13  pub const Shards`' `files` viewed as
/// layout metadata only).
#[derive(Clone, Debug)]
pub struct Shard {
    pub names: Header,
    /// The byte offset of the shard's data region (`tensors.Tensors.data`).
    pub data: usize,
}

/// The offset of a tensor inside its shard's buffer
/// (upstream `prompt_weights.zig:23  pub fn take`'s `Ref.offset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offset(pub usize);

/// The shards of a checkpoint folder that hold the tensors it was opened
/// for (upstream `prompt_weights.zig:13  pub const Shards`; host layout view
/// without Metal buffers).
#[derive(Clone, Debug, Default)]
pub struct Shards {
    pub files: Vec<Shard>,
    pub ahead: u64,
}

impl Shards {
    /// The tensor `name`: bf16 of `shape`, starting on 8 bytes in its file
    /// (upstream `prompt_weights.zig:23  pub fn take`).
    ///
    /// # Errors
    /// [`Error::H3UnexpectedTensor`] for a dtype/rank/shape mismatch,
    /// [`Error::H3UnalignedTensor`] off an 8-byte start, [`Error::MissingTensor`]
    /// when no shard holds the name.
    pub fn take(&self, name: &str, shape: rules::Shape) -> Result<Offset> {
        for f in &self.files {
            if let Some(e) = f.names.get(name) {
                let rank: usize = if shape[1] == 0 { 1 } else { 2 };
                if e.dtype != DType::BF16
                    || e.shape.len() != rank
                    || e.shape[..rank] != shape[..rank]
                {
                    report::say(format_args!(
                        "h3 prompt: {name} is {:?} {:?}; the prompt path reads bf16 {:?}",
                        e.dtype,
                        e.shape,
                        &shape[..rank]
                    ));
                    return Err(Error::H3UnexpectedTensor);
                }
                let offset = f.data + e.start;
                if offset % 8 != 0 {
                    report::say(format_args!(
                        "h3 prompt: {name} starts at byte {offset}, not on 8"
                    ));
                    return Err(Error::H3UnalignedTensor);
                }
                return Ok(Offset(offset));
            }
        }
        report::say(format_args!("h3 prompt: no tensor {name}"));
        Err(Error::MissingTensor)
    }

    /// The bytes of a tensor `take` returned, on the host
    /// (upstream `prompt_weights.zig:42  pub fn bytes`, as a slice view).
    ///
    /// # Errors
    /// [`Error::H3UnexpectedTensor`] when the view runs past the buffer.
    pub fn bytes(bytes: &[u8], offset: Offset, n: usize) -> Result<&[u8]> {
        let start = offset.0;
        if start > bytes.len() || n > bytes.len() - start {
            return Err(Error::H3UnexpectedTensor);
        }
        Ok(&bytes[start..][..n])
    }
}

fn weight_map(text: &str) -> Result<serde_json::Map<String, Value>> {
    let doc: Value = serde_json::from_str(text).map_err(|_| Error::H3BadShardIndex)?;
    let object = doc.as_object().ok_or(Error::H3BadShardIndex)?;
    let map = object.get("weight_map").ok_or(Error::H3BadShardIndex)?;
    map.as_object()
        .cloned()
        .ok_or(Error::H3BadShardIndex)
}

/// The index's names, for the text model's prefix
/// (upstream `prompt_weights.zig:82  pub fn names`).
///
/// # Errors
/// [`Error::H3BadShardIndex`] for a malformed index.
pub fn names_from_index(text: &str) -> Result<Vec<String>> {
    let map = weight_map(text)?;
    Ok(map.keys().cloned().collect())
}

/// The shard files an index names for the weights `wanted` accepts, in
/// first-mention order; a file name with a path separator or a non-string
/// value is refused (upstream `prompt_weights.zig:48  pub fn open`, the
/// `weight_map` filter).
///
/// # Errors
/// [`Error::H3BadShardIndex`] for a malformed index or file name,
/// [`Error::MissingTensor`] when no declared name is accepted.
pub fn selected_files(text: &str, wanted: impl Fn(&str) -> bool) -> Result<Vec<String>> {
    let map = weight_map(text)?;
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    for (name, file) in &map {
        let file = file.as_str().ok_or(Error::H3BadShardIndex)?;
        if file.contains('/') {
            return Err(Error::H3BadShardIndex);
        }
        if wanted(name) && seen.insert(file.to_owned()) {
            files.push(file.to_owned());
        }
    }
    if files.is_empty() {
        return Err(Error::MissingTensor);
    }
    Ok(files)
}

/// The names of the text model's embedding and of its layers below
/// `layers`, under `prefix` (upstream `prompt_weights.zig:124  const TextNames`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextNames<'a> {
    pub prefix: &'a str,
    pub layers: usize,
}

impl TextNames<'_> {
    /// Whether `name` belongs to the first `layers` text layers or embedding
    /// (upstream `prompt_weights.zig:128  pub fn accepts`).
    #[must_use]
    pub fn accepts(&self, name: &str) -> bool {
        let Some(rest) = name.strip_prefix(self.prefix) else {
            return false;
        };
        if rest == "embed_tokens.weight" {
            return true;
        }
        let Some(rest) = rest.strip_prefix("layers.") else {
            return false;
        };
        let Some(dot) = rest.find('.') else {
            return false;
        };
        let Ok(i) = rest[..dot].parse::<usize>() else {
            return false;
        };
        i < self.layers
    }
}

/// The names the refiner takes: condition_proj, its `blocks` blocks' tensors
/// and its final norm (upstream `prompt_weights.zig:180  pub const FrontNames`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontNames {
    pub blocks: usize,
}

impl FrontNames {
    /// Whether `name` belongs to the refiner front end
    /// (upstream `prompt_weights.zig:183  pub fn accepts`).
    #[must_use]
    pub fn accepts(&self, name: &str) -> bool {
        if name == "condition_proj.weight" || name == "condition_proj.bias" {
            return true;
        }
        let Some(rest) = name.strip_prefix("token_refiner.") else {
            return false;
        };
        if rest == "final_norm.weight" {
            return true;
        }
        let Some(rest) = rest.strip_prefix("blocks.") else {
            return false;
        };
        let Some(dot) = rest.find('.') else {
            return false;
        };
        let Ok(i) = rest[..dot].parse::<usize>() else {
            return false;
        };
        if i >= self.blocks {
            return false;
        }
        // blockTensors' names are the same at every geometry
        let field = &rest[dot + 1..];
        rules::block_tensors(RELEASED_REFINER)
            .iter()
            .any(|s| s.1 == field)
    }
}

/// The text model row slice for `id` (upstream `prompt_weights.zig:117
/// pub fn row`, as a host slice of the embedding bytes).
///
/// # Errors
/// [`Error::H3TokenOutOfRange`] past the vocabulary.
pub fn text_row(
    embed_bytes: &[u8],
    vocab: u32,
    hidden: u32,
    id: u32,
) -> Result<&[u8]> {
    if id >= vocab {
        return Err(Error::H3TokenOutOfRange);
    }
    let row = hidden as usize * 2;
    let total = vocab as usize * row;
    if embed_bytes.len() < total {
        return Err(Error::H3UnexpectedTensor);
    }
    Ok(&embed_bytes[id as usize * row..][..row])
}

/// The key map's host names paired with their entries, for tests and host
/// tooling.
pub type NamedHeader = HashMap<String, Entry>;

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::parse_header;

    /// Port-added: the text name filter accepts only the prefix's embedding
    /// and layers below the configured count.
    #[test]
    fn text_names_accept_embedding_and_layers_below_the_count() {
        let n = TextNames {
            prefix: "model.language_model.",
            layers: 2,
        };
        assert!(n.accepts("model.language_model.embed_tokens.weight"));
        assert!(n.accepts("model.language_model.layers.0.self_attn.q_proj.weight"));
        assert!(n.accepts("model.language_model.layers.1.mlp.gate_proj.weight"));
        assert!(!n.accepts("model.language_model.layers.2.mlp.gate_proj.weight"));
        assert!(!n.accepts("model.language_model.layers.x.mlp.gate_proj.weight"));
        assert!(!n.accepts("model.language_model.norm.weight"));
        assert!(!n.accepts("model.visual.embed_tokens.weight"));
    }

    /// Port-added: the refiner front-end filter takes condition_proj, the
    /// final norm and known block fields below the block count.
    #[test]
    fn front_names_accept_condition_proj_blocks_and_final_norm() {
        let n = FrontNames { blocks: 2 };
        assert!(n.accepts("condition_proj.weight"));
        assert!(n.accepts("condition_proj.bias"));
        assert!(n.accepts("token_refiner.final_norm.weight"));
        assert!(n.accepts("token_refiner.blocks.1.mlp.fc2.weight"));
        assert!(!n.accepts("token_refiner.blocks.2.mlp.fc2.weight"));
        assert!(!n.accepts("token_refiner.blocks.0.not_a_field"));
        assert!(!n.accepts("token_refiner.blocks.x.mlp.fc2.weight"));
        assert!(!n.accepts("other.weight"));
    }

    /// Port-added: the shard index reader returns the key order and the
    /// filtered shard files, refusing path separators and empty selections.
    #[test]
    fn the_shard_index_names_and_files_are_checked() {
        let index = r#"{"weight_map":{
            "a.weight":"model-00001-of-00002.safetensors",
            "b.weight":"model-00002-of-00002.safetensors",
            "c.weight":"model-00001-of-00002.safetensors"
        }}"#;
        assert_eq!(
            names_from_index(index).unwrap(),
            ["a.weight", "b.weight", "c.weight"]
        );
        assert_eq!(
            selected_files(index, |n| n != "b.weight").unwrap(),
            ["model-00001-of-00002.safetensors"]
        );
        assert_eq!(
            selected_files(index, |n| n == "b.weight").unwrap(),
            ["model-00002-of-00002.safetensors"]
        );
        assert_eq!(
            Err(Error::MissingTensor),
            selected_files(index, |_| false)
        );
        let bad = r#"{"weight_map":{"a.weight":"dir/model.safetensors"}}"#;
        assert_eq!(Err(Error::H3BadShardIndex), selected_files(bad, |_| true));
        assert_eq!(Err(Error::H3BadShardIndex), names_from_index("[]"));
        assert_eq!(Err(Error::H3BadShardIndex), names_from_index("{"));
    }

    /// Port-added: take checks BF16, rank/shape and 8-byte alignment before
    /// returning the offset.
    #[test]
    fn take_checks_shape_dtype_alignment_and_missing_names() {
        let header = parse_header(
            r#"{"w":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]},
                "v":{"dtype":"BF16","shape":[8],"data_offsets":[64,80]},
                "f":{"dtype":"F32","shape":[4,8],"data_offsets":[80,208]}}"#,
            208,
        )
        .unwrap();
        let shards = Shards {
            files: vec![Shard {
                names: header,
                data: 16,
            }],
            ahead: 0,
        };
        assert_eq!(shards.take("w", [4, 8]), Ok(Offset(16)));
        assert_eq!(shards.take("v", [8, 0]), Ok(Offset(80)));
        assert_eq!(
            Err(Error::H3UnexpectedTensor),
            shards.take("w", [8, 4])
        );
        assert_eq!(
            Err(Error::H3UnexpectedTensor),
            shards.take("f", [4, 8])
        );
        assert_eq!(Err(Error::MissingTensor), shards.take("none", [4, 8]));
        let unaligned = Shards {
            files: vec![Shard {
                names: parse_header(
                    r#"{"w":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]}}"#,
                    64,
                )
                .unwrap(),
                data: 12,
            }],
            ahead: 0,
        };
        assert_eq!(
            Err(Error::H3UnalignedTensor),
            unaligned.take("w", [4, 8])
        );
        let bytes = vec![0u8; 96];
        assert_eq!(Shards::bytes(&bytes, Offset(16), 8), Ok(&bytes[16..24]));
        assert_eq!(
            Err(Error::H3UnexpectedTensor),
            Shards::bytes(&bytes, Offset(90), 8)
        );
    }

    /// Port-added: the embedding row slice checks the vocabulary and width.
    #[test]
    fn text_row_slices_the_embedding_and_refuses_out_of_range_ids() {
        let bytes: Vec<u8> = (0..64u8).collect();
        assert_eq!(text_row(&bytes, 4, 8, 2), Ok(&bytes[32..48]));
        assert_eq!(Err(Error::H3TokenOutOfRange), text_row(&bytes, 4, 8, 4));
        assert_eq!(Err(Error::H3UnexpectedTensor), text_row(&bytes[..32], 4, 8, 0));
    }
}
