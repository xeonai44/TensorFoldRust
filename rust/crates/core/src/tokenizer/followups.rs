//! Bounded host follow-ups for the core tokenizer surfaces left open by
//! ADR-530/ADR-534.
//!
//! Two host-safe slices that do not depend on the unmerged host engine:
//! - `addTokens`' added-token id assignment and its saturated `m + 1` guard
//!   (`zig/src/core/tokenizer/tokenizer.zig:455` and the `addPastLastId` walk
//!   at `tokenizer.zig:519`), bounded by the dense id-table cap
//!   `models.max_id` (`model.zig:14`).
//! - `overrideSplit`'s fast-path availability recomputation
//!   (`tokenizer.zig:122`), mirroring `fast_bpe_test.zig:251`.

use super::fast_bpe::{BpeModel, FastPath};
use super::fast_split;

/// Highest token id a tokenizer file may name (`model.zig:14  max_id`):
/// the dense id-to-token table is indexed by id, so larger ids refuse.
pub const MAX_ID: u32 = (1 << 24) - 1;

/// Refusals from added-token id assignment (`tokenizer.zig:469`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddedIdError {
    InvalidTokenizer,
}

impl std::fmt::Display for AddedIdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidTokenizer")
    }
}

impl std::error::Error for AddedIdError {}

/// Selects the id for one added-token content exactly as `addTokens`
/// (`tokenizer.zig:468`) does before the dense-table cap:
/// existing vocabulary id, else `model_size`, else `max + 1` when `max` has
/// reached the model size, refusing when `max + 1` would reach `2^32 - 1`
/// (`m < maxInt(u32) - 1`, line 468) so the u32 arithmetic cannot wrap.
///
/// # Errors
/// [`AddedIdError::InvalidTokenizer`] when the next id would be past
/// `u32::MAX - 1` (the upstream guard that keeps `m + 1` from wrapping).
pub fn next_added_id(
    existing_id: Option<u32>,
    model_size: u32,
    max: Option<u32>,
) -> Result<u32, AddedIdError> {
    if let Some(id) = existing_id {
        return Ok(id);
    }
    match max {
        Some(m) => {
            if m >= model_size || model_size == 0 {
                if m < u32::MAX - 1 {
                    Ok(m + 1)
                } else {
                    Err(AddedIdError::InvalidTokenizer)
                }
            } else {
                Ok(model_size)
            }
        }
        None => Ok(model_size),
    }
}

/// [`next_added_id`] plus the bounded dense-table cap `id > models.max_id`
/// (`tokenizer.zig:469`), refusing ids a tokenizer file may not name.
///
/// # Errors
/// [`AddedIdError::InvalidTokenizer`] when the selected id wraps or exceeds
/// [`MAX_ID`].
pub fn added_id_for(
    existing_id: Option<u32>,
    model_size: u32,
    max: Option<u32>,
) -> Result<u32, AddedIdError> {
    let id = next_added_id(existing_id, model_size, max)?;
    if id > MAX_ID {
        return Err(AddedIdError::InvalidTokenizer);
    }
    Ok(id)
}

/// Mirrors the id-assignment loop of `addTokens` (`tokenizer.zig:458`-`:472`):
/// empty contents are skipped, a repeated content keeps its first id, existing
/// model ids come from `existing`, and new ids follow the running maximum.
///
/// # Errors
/// [`AddedIdError::InvalidTokenizer`] for a wrapped or past-[`MAX_ID`] id.
pub fn assign_added_ids<'a>(
    contents: &[&'a str],
    mut existing: impl FnMut(&str) -> Option<u32>,
    model_size: u32,
) -> Result<Vec<(&'a str, u32)>, AddedIdError> {
    let mut assigned: Vec<(&'a str, u32)> = Vec::new();
    let mut max: Option<u32> = None;
    for &content in contents {
        if content.is_empty() || assigned.iter().any(|(seen, _)| *seen == content) {
            continue;
        }
        let id = added_id_for(existing(content), model_size, max)?;
        max = Some(max.map_or(id, |m| m.max(id)));
        assigned.push((content, id));
    }
    Ok(assigned)
}

/// Recomputes fast-path availability for a Split `pattern` as
/// `Tokenizer.overrideSplit` does (`tokenizer.zig:122`-`:132`): detect the
/// fast scanner for `pattern` (`fast_split.zig:16  detect`), then check the
/// model's ByteLevel fast-path preconditions (`fast_bpe.zig:40  detect`).
#[must_use]
pub fn fast_path_for_split(model: &BpeModel, pattern: &str) -> Option<FastPath> {
    fast_split::detect(pattern).and_then(|kind| FastPath::detect(model, Some(kind)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;
    use crate::tokenizer::fast_bpe::{self, byte_chars};
    use serde_json::{Map, Value, json};

    /// Mirrors `tokenizer.zig:519`-`:536` "an added token whose new id would
    /// be 2^32 - 1 or more is refused, not wrapped": a WordLevel model whose
    /// `"a"` was hoisted to `2^32 - 2` refuses both added-token lists instead
    /// of wrapping `m + 1`; the bounded `MAX_ID` guard catches the hoisted id
    /// first and the saturated `m + 1` guard is pinned directly.
    #[test]
    fn added_token_ids_past_last_u32_are_refused_not_wrapped() {
        let model_size = 1;
        let existing = |content: &str| (content == "a").then_some(u32::MAX - 1);
        for contents in [&["a", "b", "c"][..], &["a", "b"][..]] {
            assert_eq!(
                assign_added_ids(contents, existing, model_size),
                Err(AddedIdError::InvalidTokenizer)
            );
        }
        // The saturated `m + 1` guard: 2^32 - 1 would wrap a u32.
        assert_eq!(
            next_added_id(None, model_size, Some(u32::MAX - 1)),
            Err(AddedIdError::InvalidTokenizer)
        );
        assert_eq!(
            next_added_id(None, model_size, Some(u32::MAX - 2)),
            Ok(u32::MAX - 1)
        );
        // With the dense-table cap, a hoisted existing id refuses immediately.
        assert_eq!(
            added_id_for(Some(u32::MAX - 1), model_size, None),
            Err(AddedIdError::InvalidTokenizer)
        );
        assert_eq!(added_id_for(Some(MAX_ID), model_size, None), Ok(MAX_ID));
        assert_eq!(
            added_id_for(Some(MAX_ID + 1), model_size, None),
            Err(AddedIdError::InvalidTokenizer)
        );
    }

    /// Port-added: the normal `addTokens` id walk (existing model id, then
    /// `model_size`, then increments), duplicate/empty skipping, and the
    /// zero-size model path.
    #[test]
    fn assign_added_ids_walks_existing_model_gaps_and_duplicates() {
        let existing = |content: &str| (content == "a").then_some(0);
        let ids = assign_added_ids(&["a", "b", "c", "b", "", "d"], existing, 1).expect("ids");
        assert_eq!(ids, vec![("a", 0), ("b", 1), ("c", 2), ("d", 3)]);
        let empty_model = assign_added_ids(&["x", "y"], |_| None, 0).expect("ids");
        assert_eq!(empty_model, vec![("x", 0), ("y", 1)]);
        // A model id below size with max below size allocates from size first.
        let gap = assign_added_ids(&["a", "b"], existing, 5);
        assert_eq!(gap, Ok(vec![("a", 0), ("b", 5)]));
    }

    /// Mirrors `fast_bpe_test.zig:251` "overrideSplit updates fast path
    /// availability cleanly": the o200k split qualifies, a custom ` ?\S+|\s+`
    /// split drops the fast path while the tokenizer (here the ADR-003
    /// `tokenizers`-crate reference built from the equivalent JSON) still
    /// encodes `"hello world"` to non-empty ids, and restoring the o200k
    /// pattern re-enables the fast path.
    #[test]
    fn override_split_fast_path_availability_updates_cleanly() {
        let vocab: Map<String, Value> = byte_chars
            .iter()
            .enumerate()
            .map(|(b, &cp)| {
                (
                    char::from_u32(cp).expect("codepoint").to_string(),
                    Value::from(b as u64),
                )
            })
            .collect();
        let model = BpeModel::from_parts(
            vocab
                .iter()
                .map(|(token, id)| (token.clone(), id.as_u64().expect("id") as u32)),
            Vec::new(),
            false,
        );
        assert!(fast_path_for_split(&model, fast_split::O200K_PATTERN).is_some());

        let custom = " ?\\S+|\\s+";
        assert!(fast_path_for_split(&model, custom).is_none());
        let json = json!({
            "added_tokens": [],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": custom}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
                "vocab": Value::Object(vocab), "merges": []}
        })
        .to_string();
        let reference = Tokenizer::for_tests(
            tokenizers::Tokenizer::from_bytes(json.as_bytes()).expect("custom split parses"),
        );
        let custom_ids = reference.encode("hello world");
        assert!(!custom_ids.is_empty());

        let fast = fast_path_for_split(&model, fast_split::O200K_PATTERN).expect("fast path");
        let mut encoded = Vec::new();
        fast_bpe::encode_slice(&fast, &model, b"hello world", &mut encoded);
        assert!(!encoded.is_empty());
    }
}
