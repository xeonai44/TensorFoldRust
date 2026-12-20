//! Explicit legacy recipes share artifact maps without claiming response
//! calibration or changing their support.
//!
//! Port of `zig/src/core/proposal_legacy.zig` (55 lines).

use std::collections::HashSet;

use sha2::{Digest, Sha256};

use crate::proposal_vocab::{
    Artifact, Binding, Document, Error, Identity, Provenance, SourceKind, ids_hash,
};

/// A legacy recipe's parse (proposal_legacy.zig:4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parse<'a> {
    pub vocab: u32,
    pub skip_past_vocab: bool,
    pub delimiters: &'a str,
    pub tile: u32,
}

impl<'a> Parse<'a> {
    /// The defaults around a vocabulary (proposal_legacy.zig:4).
    #[must_use]
    pub fn new(vocab: u32) -> Parse<'a> {
        Parse {
            vocab,
            skip_past_vocab: false,
            delimiters: " \t\r\n",
            tile: 1,
        }
    }
}

/// Legacy tiling adds real token ids only for a recipe that already did so;
/// calibrated artifacts never call this (proposal_legacy.zig:7).
///
/// # Errors
/// [`Error::InvalidTile`], [`Error::BadDraftVocab`],
/// [`Error::DraftIdPastVocab`] or [`Error::DraftVocabExhausted`].
pub fn ids(text: &str, recipe: Parse<'_>) -> Result<Vec<u32>, Error> {
    if recipe.tile == 0 {
        return Err(Error::InvalidTile);
    }
    let mut listed: HashSet<u32> = HashSet::new();
    for token in text
        .split(|c: char| recipe.delimiters.contains(c))
        .filter(|s| !s.is_empty())
    {
        let id: u32 = token.parse().map_err(|_| Error::BadDraftVocab)?;
        if id >= recipe.vocab {
            if recipe.skip_past_vocab {
                continue;
            }
            return Err(Error::DraftIdPastVocab);
        }
        listed.insert(id);
    }
    if listed.is_empty() {
        return Err(Error::BadDraftVocab);
    }
    let mut candidate: u32 = 0;
    while listed.len() % recipe.tile as usize != 0 {
        if candidate >= recipe.vocab {
            return Err(Error::DraftVocabExhausted);
        }
        listed.insert(candidate);
        candidate += 1;
    }
    let mut out: Vec<u32> = listed.into_iter().collect();
    out.sort_unstable();
    Ok(out)
}

/// A legacy artifact's model shape (proposal_legacy.zig:33).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub vocab: u32,
    pub hidden: u32,
    pub format: String,
    pub group: u32,
    pub scale_recipe: String,
}

/// Trusted built-in metadata only; checkpoint admission remains the existing
/// owner's and no calibration is invented (proposal_legacy.zig:36).
///
/// # Errors
/// [`Error::InvalidIds`] for an empty, out-of-range or unsorted list.
pub fn artifact(logical: &[u32], layout: &Layout) -> Result<Artifact, Error> {
    if logical.is_empty() || logical.len() > layout.vocab as usize || layout.hidden == 0 {
        return Err(Error::InvalidIds);
    }
    for (i, id) in logical.iter().enumerate() {
        if *id >= layout.vocab || (i > 0 && logical[i - 1] >= *id) {
            return Err(Error::InvalidIds);
        }
    }
    let hash = ids_hash(logical);
    let hash_text = String::from_utf8(hash.to_vec()).expect("hex is UTF-8");
    let binding = Binding {
        name: "admitted-legacy-table".to_owned(),
        revision: "legacy".to_owned(),
        sha256: hash_text.clone(),
    };
    let identity = Identity {
        target: binding.clone(),
        drafter: binding.clone(),
        head: binding.clone(),
        tokenizer: binding.clone(),
        recipe: binding.clone(),
        vocab: layout.vocab,
        hidden: layout.hidden,
        format: layout.format.clone(),
        group: layout.group,
        scale_recipe: layout.scale_recipe.clone(),
    };
    let document = Document {
        version: 1,
        identity,
        ids: logical.to_vec(),
        ids_sha256: hash_text,
        candidate_size: logical.len() as u32,
        mandatory_ids: Vec::new(),
        coverage: Vec::new(),
        provenance: Provenance {
            corpus_sha256: String::new(),
            prompts_sha256: String::new(),
            responses_sha256: String::new(),
            calibration_sha256: String::new(),
            selection_sha256: String::new(),
            heldout_sha256: String::new(),
            settings_sha256: String::new(),
            collector: binding,
            mandatory_source: "existing admitted recipe".to_owned(),
            policy_version: 0,
            source_kind: SourceKind::LegacyTable,
        },
    };
    let encoded = serde_json::to_vec(&document).map_err(|_| Error::UnexpectedToken)?;
    let mut fingerprint = [0u8; 32];
    fingerprint.copy_from_slice(&Sha256::digest(&encoded));
    Ok(Artifact {
        document,
        fingerprint,
    })
}
