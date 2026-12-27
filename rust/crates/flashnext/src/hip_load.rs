//! Flash Next's checkpoint onto a HIP rank: the pure-host helpers from
//! `zig/src/families/flashnext/hip/load.zig` (draft vocabulary ids/spans and
//! the MTP head's names under the index's root).
//!
//! Port of the host subset of `load.zig` (454 lines): `stemName`,
//! `draft_ids`/`draftIds`/`draftSpans` and `MtpNames`/`mtpNames` with their
//! three host tests. `Tables` lives in `hip_checkpoint`; `load`/`Weights` and
//! `aroundOne` stay device/mapped-checkpoint gaps.

use crate::hip_tensors;
#[cfg(test)]
use crate::index;
use crate::proposal_table;
use tensorfold_core::proposal_legacy;
use tensorfold_core::proposal_vocab;

/// The draft vocabulary's size (`load.zig:310  draftIds`'s `.vocab`).
pub const DRAFT_VOCAB: u32 = 248_320;

/// Flash Next's draft vocabulary table text (`proposal_table.zig:2`).
pub const DRAFT_IDS: &str = proposal_table::TEXT;

/// A tensor's name under a stem: the join every name the loader reads is
/// built with (`load.zig:20  fn stemName`).
#[must_use]
pub fn stem_name(stem: &str, name: &str) -> String {
    format!("{stem}.{name}")
}

/// One contiguous stored-row span of the draft vocabulary: the shared
/// `core.quant.Span` (`load.zig:13  const Span = quant.Span`;
/// `core/quant/slice.zig:15` keeps `usize` endpoints).
pub use tensorfold_core::quant::slice::Span;

/// The draft vocabulary as token ids (`load.zig:309  pub fn draftIds`).
///
/// # Errors
/// The legacy recipe's refusal, surfaced as [`proposal_vocab::Error`]
/// (`InvalidTile`, `BadDraftVocab`, `DraftIdPastVocab` or
/// `DraftVocabExhausted`).
pub fn draft_ids() -> Result<Vec<u32>, proposal_vocab::Error> {
    proposal_legacy::ids(DRAFT_IDS, proposal_legacy::Parse::new(DRAFT_VOCAB))
}

/// The draft head's rows: contiguous stored-row spans of the family's draft
/// vocabulary, ascending (`load.zig:295  fn draftSpans`; upstream keeps this
/// helper file-private, exposed here for the loader and tests).
///
/// # Errors
/// The legacy recipe's refusal.
pub fn draft_spans() -> Result<Vec<Span>, proposal_vocab::Error> {
    let logical = draft_ids()?;
    let mut list: Vec<Span> = Vec::new();
    for id in logical {
        let at = id as usize;
        if let Some(last) = list.last_mut()
            && last.to == at
        {
            last.to += 1;
        } else {
            list.push(Span {
                from: at,
                to: at + 1,
            });
        }
    }
    Ok(list)
}

/// The MTP head's six names as the loader reads them: each `tensors.mtp`
/// suffix under the index's root (`load.zig:335  pub const MtpNames`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpNames {
    pub norm_embedding: String,
    pub norm_hidden: String,
    pub fc_embedding: String,
    pub fc_hidden: String,
    pub layer0: String,
    pub mixer: String,
}

/// The MTP head's names under `root` (`index.mtpRoot` of the checkpoint's
/// weight map); the loader reads only these (`load.zig:345  pub fn mtpNames`).
#[must_use]
pub fn mtp_names(root: &str) -> MtpNames {
    use hip_tensors::mtp;
    MtpNames {
        norm_embedding: stem_name(root, mtp::NORM_EMBEDDING),
        norm_hidden: stem_name(root, mtp::NORM_HIDDEN),
        fc_embedding: stem_name(root, mtp::FC_EMBEDDING),
        fc_hidden: stem_name(root, mtp::FC_HIDDEN),
        layer0: stem_name(root, mtp::LAYER0),
        mixer: stem_name(root, mtp::MIXER),
    }
}

/// A tiny index over a weight map, so `index.mtpRoot` can be checked over each
/// spelling of the head (`load.zig:358  fn mtpRootOf`, a test helper upstream).
#[cfg(test)]
fn mtp_root_of(json: &str) -> Result<&'static str, tensorfold_core::checkpoint_names::NamesError> {
    let root: serde_json::Value =
        serde_json::from_str(json).map_err(|_| tensorfold_core::checkpoint_names::NamesError::BadIndex)?;
    let map = tensorfold_core::checkpoint_names::weight_map(&root)?;
    Ok(index::mtp_root(&map))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `load.zig:313` test "the draft ids are one allocation of the
    /// vocabulary's length".
    #[test]
    fn hip_load_draft_ids_have_vocabulary_length() {
        let ids = draft_ids().unwrap();
        assert_eq!(79_591, ids.len());
    }

    /// Mirrors `load.zig:319` test "Flash Next proposal: HIP IDs and
    /// contiguous stored-row spans retain the original table".
    #[test]
    fn hip_load_draft_ids_hash_and_spans_cover_table() {
        let ids = draft_ids().unwrap();
        let hash = proposal_vocab::ids_hash(&ids);
        assert_eq!(
            "998317c397023e24afeb9b6839ba54d8611bd3a4dddab4f7288344fd191b6ed8",
            std::str::from_utf8(&hash).unwrap()
        );
        let spans = draft_spans().unwrap();
        let mut at = 0usize;
        for span in &spans {
            for id in span.from..span.to {
                assert_eq!(id as u32, ids[at]);
                at += 1;
            }
        }
        assert_eq!(ids.len(), at);
    }

    /// Mirrors `load.zig:363` test "the MTP head's HIP names follow the
    /// index's root, so oMLX's top-level mtp.* resolves".
    #[test]
    fn hip_load_mtp_names_follow_index_root() {
        let mlx_json = r#"{"metadata":{"total_size":1},"weight_map":{"language_model.lm_head.weight":"m.safetensors","language_model.mtp.pre_fc_norm_hidden.weight":"m.safetensors"}}"#;
        let omlx_json = r#"{"metadata":{"total_size":1},"weight_map":{"language_model.lm_head.weight":"m.safetensors","mtp.pre_fc_norm_hidden.weight":"m.safetensors"}}"#;
        let mlx_lm = mtp_root_of(mlx_json).unwrap();
        let omlx = mtp_root_of(omlx_json).unwrap();
        assert_eq!("language_model.mtp", mlx_lm);
        assert_eq!("mtp", omlx);
        let lm = mtp_names(mlx_lm);
        assert_eq!("language_model.mtp.pre_fc_norm_embedding.weight", lm.norm_embedding);
        assert_eq!("language_model.mtp.pre_fc_norm_hidden.weight", lm.norm_hidden);
        assert_eq!("language_model.mtp.fc_embedding", lm.fc_embedding);
        assert_eq!("language_model.mtp.fc_hidden", lm.fc_hidden);
        assert_eq!("language_model.mtp.layers.0", lm.layer0);
        assert_eq!("language_model.mtp.hyper_connection_mixer", lm.mixer);
        let om = mtp_names(omlx);
        assert_eq!("mtp.pre_fc_norm_embedding.weight", om.norm_embedding);
        assert_eq!("mtp.pre_fc_norm_hidden.weight", om.norm_hidden);
        assert_eq!("mtp.fc_embedding", om.fc_embedding);
        assert_eq!("mtp.fc_hidden", om.fc_hidden);
        assert_eq!("mtp.layers.0", om.layer0);
        assert_eq!("mtp.hyper_connection_mixer", om.mixer);
    }

    /// Port-added: the loader's name join always inserts exactly one dot.
    #[test]
    fn hip_load_stem_name_joins_with_dot() {
        assert_eq!("root.leaf", stem_name("root", "leaf"));
    }
}
