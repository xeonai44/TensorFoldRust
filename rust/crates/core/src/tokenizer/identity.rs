//! The tokenizer's identity: a digest of the vocabulary, the merges and the added tokens as loaded.
//!
//! Port of `zig/src/core/tokenizer/identity.zig` (85 lines) and its inline walk
//! (`:45`). The digest byte layout is the upstream one: the dense id-to-token
//! table (missing ids as `u32::MAX` with no bytes), the merges as native-endian
//! `[rank, left, right, merged]` `u32` words sorted by rank, then each added
//! token's six `u32` header words and content.
//!
//! The `tokenizers` crate exposes the vocabulary and added-token flags through
//! public getters, but its BPE `merges` map and the added-token load order are
//! private. [`identity`] therefore reads the crate's serialized tokenizer JSON
//! (`to_string(false)`, which emits merges in rank order and added tokens with
//! their flags): the digest is byte-exact for vocabulary and merges, while
//! added tokens are hashed in the crate's ascending-id serialization order
//! rather than the file's original order. [`identity_from_parts`] is the
//! faithful model-input digest for callers that hold the loaded tables in the
//! upstream order.

use std::collections::HashMap;

use crate::sha2::{Digest, Sha256};
use serde_json::Value;

use super::Tokenizer;

/// The digest domain prefix (upstream `identity.zig:10`).
pub const DOMAIN: &[u8] = b"tensorfold tokenizer identity 1";

/// One merge as loaded: its rank and the left, right and merged token ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    pub rank: u32,
    pub left: u32,
    pub right: u32,
    pub merged: u32,
}

/// One added token as loaded, in the order it is hashed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Added {
    pub id: u32,
    pub content: String,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
}

/// Why the `tokenizers`-crate adapter could not read the digest inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdentityError {
    Serialize(String),
    Parse(String),
    Model(String),
}

impl std::fmt::Display for IdentityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IdentityError::Serialize(e) => write!(f, "tokenizer serialize failed: {e}"),
            IdentityError::Parse(e) => write!(f, "tokenizer JSON parse failed: {e}"),
            IdentityError::Model(e) => write!(f, "tokenizer model is not digestible: {e}"),
        }
    }
}

impl std::error::Error for IdentityError {}

/// A digest of every id's token, the merges in rank order and the added tokens
/// with their flags, as loaded.
///
/// Upstream: `identity.zig:8  pub fn identity` over the loaded tables.
pub fn identity_from_parts(
    vocabulary: &[Option<&str>],
    merges: &[Merge],
    added: &[Added],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(DOMAIN);
    for token in vocabulary {
        let n: u32 = match token {
            Some(x) => x.len() as u32,
            None => u32::MAX,
        };
        h.update(n.to_ne_bytes());
        if let Some(x) = token {
            h.update(x.as_bytes());
        }
    }
    let mut words: Vec<[u32; 4]> = merges
        .iter()
        .map(|m| [m.rank, m.left, m.right, m.merged])
        .collect();
    words.sort_unstable_by_key(|m| m[0]);
    for m in words {
        for w in m {
            h.update(w.to_ne_bytes());
        }
    }
    for x in added {
        let head = [
            x.id,
            x.content.len() as u32,
            u32::from(x.special),
            u32::from(x.lstrip),
            u32::from(x.rstrip),
            u32::from(x.normalized),
        ];
        for w in head {
            h.update(w.to_ne_bytes());
        }
        h.update(x.content.as_bytes());
    }
    h.finalize().into()
}

/// The digest of a loaded tokenizer through the `tokenizers` crate's public
/// surface and its serialized model/added-token tables.
///
/// Labelled adaptation: upstream reads `t.id_to_token.tokens`, `t.model.merges`
/// and `t.added` directly. The crate's BPE merges have no public getter, so
/// merges are reconstructed from `to_string(false)`'s rank-ordered pair list
/// and the vocabulary; added tokens come from that JSON's `added_tokens`
/// (ascending id) because the crate does not expose their original load order.
pub fn identity(tokenizer: &Tokenizer) -> Result<[u8; 32], IdentityError> {
    let text = tokenizer
        .inner
        .to_string(false)
        .map_err(|e| IdentityError::Serialize(e.to_string()))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|e| IdentityError::Parse(e.to_string()))?;
    let vocab_map = tokenizer.inner.get_vocab(true);
    let max_id = vocab_map.values().copied().max();
    let mut dense: Vec<Option<String>> = match max_id {
        Some(max) => {
            let len = usize::try_from(max)
                .ok()
                .and_then(|m| m.checked_add(1))
                .ok_or_else(|| IdentityError::Model("vocabulary id range overflows".into()))?;
            vec![None; len]
        }
        None => Vec::new(),
    };
    for (token, &id) in &vocab_map {
        let at = usize::try_from(id)
            .map_err(|_| IdentityError::Model("vocabulary id overflows".into()))?;
        if at < dense.len() {
            dense[at] = Some(token.clone());
        }
    }
    let vocabulary: Vec<Option<&str>> = dense.iter().map(|t| t.as_deref()).collect();

    let model = value
        .get("model")
        .and_then(Value::as_object)
        .ok_or_else(|| IdentityError::Model("no model object".into()))?;
    let prefix_len = model
        .get("continuing_subword_prefix")
        .and_then(Value::as_str)
        .map(str::len)
        .unwrap_or(0);
    let merge_list = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or_else(|| IdentityError::Model("model has no merges array".into()))?;
    let mut by_pair: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for (rank, pair) in merge_list.iter().enumerate() {
        let pair = pair
            .as_array()
            .filter(|p| p.len() == 2)
            .ok_or_else(|| IdentityError::Model("merge is not a pair".into()))?;
        let left = pair[0]
            .as_str()
            .ok_or_else(|| IdentityError::Model("merge left is not a string".into()))?;
        let right = pair[1]
            .as_str()
            .ok_or_else(|| IdentityError::Model("merge right is not a string".into()))?;
        let left_id = *vocab_map
            .get(left)
            .ok_or_else(|| IdentityError::Model(format!("merge token {left:?} not in vocab")))?;
        let right_id = *vocab_map
            .get(right)
            .ok_or_else(|| IdentityError::Model(format!("merge token {right:?} not in vocab")))?;
        if right.len() < prefix_len || !right.is_char_boundary(prefix_len) {
            return Err(IdentityError::Model(
                "merge right token is shorter than the prefix".into(),
            ));
        }
        let joined = format!("{left}{}", &right[prefix_len..]);
        let merged = *vocab_map
            .get(&joined)
            .ok_or_else(|| IdentityError::Model(format!("merged token {joined:?} not in vocab")))?;
        // upstream's map is keyed by the pair; a repeated pair keeps the later rank
        by_pair.insert(
            (left_id, right_id),
            (
                u32::try_from(rank)
                    .map_err(|_| IdentityError::Model("merge rank overflows".into()))?,
                merged,
            ),
        );
    }
    let merges: Vec<Merge> = by_pair
        .into_iter()
        .map(|((left, right), (rank, merged))| Merge {
            rank,
            left,
            right,
            merged,
        })
        .collect();

    let added_list = value
        .get("added_tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| IdentityError::Model("no added_tokens array".into()))?;
    let mut added = Vec::with_capacity(added_list.len());
    for item in added_list {
        let content = item
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| IdentityError::Model("added token has no content".into()))?
            .to_string();
        let id = item
            .get("id")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| IdentityError::Model("added token has no id".into()))?;
        let flag = |name: &str| item.get(name).and_then(Value::as_bool).unwrap_or(false);
        added.push(Added {
            id,
            content,
            special: flag("special"),
            lstrip: flag("lstrip"),
            rstrip: flag("rstrip"),
            normalized: flag("normalized"),
        });
    }
    Ok(identity_from_parts(&vocabulary, &merges, &added))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Tokenizer {
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        Tokenizer::for_tests(inner)
    }

    /// Mirrors `identity.zig:45`.
    #[test]
    fn identity_follows_the_vocabulary_the_merges_and_the_added_tokens_as_loaded_not_the_files_spelling()
     {
        let head = r#"{"added_tokens":[{"id":7,"content":"<|end|>","single_word":false,
 "lstrip":false,"rstrip":false,"normalized":false,"special":true}],
 "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
 "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
 "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"",
 "end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"#;
        // Labelled adaptation: the tokenizers crate accepts only a homogeneous
        // merges array (all pairs or all "left right" strings), while upstream's
        // walk mixes both spellings in one file; the plain/respelled cases below
        // keep the same three merges in the two accepted spellings.
        let plain = r#""vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":[["Ġ","a"],["a","b"],["Ġa","b"]]}}"#;
        // the same vocabulary and merges, in another order and spelling
        let respelled = r#""vocab":{"b":1, "a":0,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":["Ġ a","a b","Ġa b"]}}"#;
        // the first two merges' ranks swapped
        let reranked = r#""vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":["a b","Ġ a","Ġa b"]}}"#;
        // one token's spelling changed
        let renamed = r#""vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"d":6},"merges":[["Ġ","a"],["a","b"],["Ġa","b"]]}}"#;
        let cases = [
            (plain, true),
            (respelled, true),
            (reranked, false),
            (renamed, false),
        ];
        let mut first: Option<[u8; 32]> = None;
        for (tail, same) in cases {
            let json = format!("{head}{tail}");
            let tokenizer = parse(&json);
            let id = identity(&tokenizer).unwrap();
            if let Some(f) = first {
                assert_eq!(same, f == id);
            } else {
                first = Some(id);
            }
        }
    }

    /// Port-added: the model-input digest hashes holes, explicit merge order and
    /// the added-token order/flags, and matches a hand-built SHA-256 stream.
    #[test]
    fn identity_from_parts_hashes_holes_merges_and_added_order_explicitly() {
        let vocab = [Some("a"), None, Some("b")];
        let merges = [Merge {
            rank: 1,
            left: 2,
            right: 0,
            merged: 0,
        }];
        let one = Added {
            id: 5,
            content: "<x>".into(),
            special: true,
            lstrip: false,
            rstrip: true,
            normalized: false,
        };
        let two = Added {
            id: 6,
            content: "<y>".into(),
            special: false,
            lstrip: true,
            rstrip: false,
            normalized: true,
        };
        let a = identity_from_parts(&vocab, &merges, &[one.clone(), two.clone()]);
        let b = identity_from_parts(&vocab, &merges, &[two.clone(), one.clone()]);
        assert_ne!(a, b);
        let mut h = Sha256::new();
        h.update(DOMAIN);
        for token in vocab {
            match token {
                Some(x) => {
                    h.update((x.len() as u32).to_ne_bytes());
                    h.update(x.as_bytes());
                }
                None => h.update(u32::MAX.to_ne_bytes()),
            }
        }
        for w in [1u32, 2, 0, 0] {
            h.update(w.to_ne_bytes());
        }
        for x in [&one, &two] {
            for w in [
                x.id,
                x.content.len() as u32,
                u32::from(x.special),
                u32::from(x.lstrip),
                u32::from(x.rstrip),
                u32::from(x.normalized),
            ] {
                h.update(w.to_ne_bytes());
            }
            h.update(x.content.as_bytes());
        }
        let expected: [u8; 32] = h.finalize().into();
        assert_eq!(a, expected);
    }
}
