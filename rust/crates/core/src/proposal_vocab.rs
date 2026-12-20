//! Immutable, identity-bound proposal IDs and measured coverage; no serving
//! policy or GPU allocation.
//!
//! Port of `zig/src/core/proposal_vocab.zig` (202 lines). The strict JSON
//! walk is serde's own strictness (`deny_unknown_fields`, typed integers, no
//! duplicate fields) over the same document.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The most artifact bytes read (proposal_vocab.zig:3).
pub const MAX_BYTES: usize = 16 << 20;

/// The artifact's refusals, upstream's error set by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ArtifactSize,
    UnsupportedVersion,
    InvalidProvenance,
    IdentityMismatch,
    InvalidIds,
    MandatoryMismatch,
    MandatoryMissing,
    ChecksumMismatch,
    InvalidIdentity,
    InvalidCoverage,
    InvalidTile,
    MissingField,
    UnexpectedToken,
    BadDraftVocab,
    DraftIdPastVocab,
    DraftVocabExhausted,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ArtifactSize => "ArtifactSize",
            Error::UnsupportedVersion => "UnsupportedVersion",
            Error::InvalidProvenance => "InvalidProvenance",
            Error::IdentityMismatch => "IdentityMismatch",
            Error::InvalidIds => "InvalidIds",
            Error::MandatoryMismatch => "MandatoryMismatch",
            Error::MandatoryMissing => "MandatoryMissing",
            Error::ChecksumMismatch => "ChecksumMismatch",
            Error::InvalidIdentity => "InvalidIdentity",
            Error::InvalidCoverage => "InvalidCoverage",
            Error::InvalidTile => "InvalidTile",
            Error::MissingField => "MissingField",
            Error::UnexpectedToken => "UnexpectedToken",
            Error::BadDraftVocab => "BadDraftVocab",
            Error::DraftIdPastVocab => "DraftIdPastVocab",
            Error::DraftVocabExhausted => "DraftVocabExhausted",
        })
    }
}

impl std::error::Error for Error {}

/// One identity component (proposal_vocab.zig:4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub name: String,
    pub revision: String,
    pub sha256: String,
}

/// What an artifact's ids mean (proposal_vocab.zig:5).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub target: Binding,
    pub drafter: Binding,
    pub head: Binding,
    pub tokenizer: Binding,
    pub recipe: Binding,
    pub vocab: u32,
    pub hidden: u32,
    pub format: String,
    pub group: u32,
    pub scale_recipe: String,
}

/// A coverage row's split (proposal_vocab.zig:17).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Calibration,
    Selection,
    Heldout,
}

/// One measured bucket (proposal_vocab.zig:18).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    pub split: Split,
    pub bucket: String,
    pub tokens: u64,
    pub covered: u64,
}

/// Where a document's ids came from (proposal_vocab.zig:30).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    CommittedResponseIds,
    LegacyTable,
}

/// The document's provenance (proposal_vocab.zig:19).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub corpus_sha256: String,
    pub prompts_sha256: String,
    pub responses_sha256: String,
    pub calibration_sha256: String,
    pub selection_sha256: String,
    pub heldout_sha256: String,
    pub settings_sha256: String,
    pub collector: Binding,
    pub mandatory_source: String,
    pub policy_version: u32,
    pub source_kind: SourceKind,
}

/// The artifact document (proposal_vocab.zig:32).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub version: u32,
    pub identity: Identity,
    pub ids: Vec<u32>,
    pub ids_sha256: String,
    pub candidate_size: u32,
    pub mandatory_ids: Vec<u32>,
    pub provenance: Provenance,
    pub coverage: Vec<Coverage>,
}

/// An immutable artifact: its document and the input's SHA256
/// (proposal_vocab.zig:42).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Artifact {
    pub document: Document,
    pub fingerprint: [u8; 32],
}

impl Artifact {
    /// Whether the ids are a legacy table.
    #[must_use]
    pub fn is_legacy(&self) -> bool {
        self.document.provenance.source_kind == SourceKind::LegacyTable
    }

    /// The ordered logical ids (proposal_vocab.zig:53).
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.document.ids
    }

    /// Whether the document's identity is `expected`
    /// (proposal_vocab.zig:56).
    #[must_use]
    pub fn matches(&self, expected: &Identity) -> bool {
        same_identity(&self.document.identity, expected)
    }

    /// The document's identity (proposal_vocab.zig:59).
    #[must_use]
    pub fn identity(&self) -> &Identity {
        &self.document.identity
    }

    /// Only logical columns map to global ids; a backend's padded columns
    /// never denote tokens (proposal_vocab.zig:63).
    #[must_use]
    pub fn global(&self, index: usize) -> Option<u32> {
        self.ids().get(index).copied()
    }

    /// The logical column of a global id, the ids sorted
    /// (proposal_vocab.zig:66).
    #[must_use]
    pub fn column(&self, id: u32) -> Option<usize> {
        let ids = self.ids();
        let (mut lo, mut hi) = (0usize, ids.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ids[mid] < id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < ids.len() && ids[lo] == id {
            Some(lo)
        } else {
            None
        }
    }

    /// The ids padded to whole `tile`s (proposal_vocab.zig:75).
    ///
    /// # Errors
    /// [`Error::InvalidTile`] for a zero or overflowing tile.
    pub fn physical_count(&self, tile: u32) -> Result<u32, Error> {
        if tile == 0 {
            return Err(Error::InvalidTile);
        }
        let n = self.ids().len() as u32;
        let tiles = n / tile + u32::from(n % tile != 0);
        tiles.checked_mul(tile).ok_or(Error::InvalidTile)
    }

    /// How many committed ids the artifact maps (proposal_vocab.zig:81).
    #[must_use]
    pub fn count_covered(&self, committed: &[u32]) -> usize {
        committed
            .iter()
            .filter(|id| self.column(**id).is_some())
            .count()
    }
}

/// The lowercase hex of a SHA256 digest.
const HEX: &[u8; 16] = b"0123456789abcdef";

/// SHA256 of the ordered logical ids as little-endian u32 values, no padding
/// or text encoding (proposal_vocab.zig:121).
#[must_use]
pub fn ids_hash(ids: &[u32]) -> [u8; 64] {
    let mut sha = Sha256::new();
    for id in ids {
        sha.update(id.to_le_bytes());
    }
    let digest = sha.finalize();
    let mut out = [0u8; 64];
    for (i, b) in digest.iter().enumerate() {
        out[2 * i] = HEX[(b >> 4) as usize];
        out[2 * i + 1] = HEX[(b & 15) as usize];
    }
    out
}

/// The caller supplies the actual checkpoint/tokenizer/head/recipe identity
/// and its complete mandatory id set (proposal_vocab.zig:89).
///
/// # Errors
/// Every refusal of the artifact's format, identity, ids, checksums and
/// coverage.
pub fn load(bytes: &[u8], expected: &Identity, mandatory: &[u32]) -> Result<Artifact, Error> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES {
        return Err(Error::ArtifactSize);
    }
    let d: Document = serde_json::from_slice(bytes).map_err(|e| {
        if e.to_string().contains("missing field") {
            Error::MissingField
        } else {
            Error::UnexpectedToken
        }
    })?;
    if d.version != 1 || d.provenance.policy_version != 1 {
        return Err(Error::UnsupportedVersion);
    }
    if d.provenance.source_kind != SourceKind::CommittedResponseIds {
        return Err(Error::InvalidProvenance);
    }
    validate_identity(&d.identity)?;
    validate_identity(expected)?;
    if !same_identity(&d.identity, expected) {
        return Err(Error::IdentityMismatch);
    }
    if d.ids.is_empty()
        || d.ids.len() > d.identity.vocab as usize
        || d.candidate_size as usize != d.ids.len()
    {
        return Err(Error::InvalidIds);
    }
    ordered(&d.ids, d.identity.vocab)?;
    ordered(&d.mandatory_ids, d.identity.vocab)?;
    if d.mandatory_ids != mandatory {
        return Err(Error::MandatoryMismatch);
    }
    let mut a = Artifact {
        document: d,
        fingerprint: [0; 32],
    };
    for id in mandatory {
        if a.column(*id).is_none() {
            return Err(Error::MandatoryMissing);
        }
    }
    let hash = ids_hash(&a.document.ids);
    if !digest(&a.document.ids_sha256) || hash.as_slice() != a.document.ids_sha256.as_bytes() {
        return Err(Error::ChecksumMismatch);
    }
    let p = &a.document.provenance;
    for h in [
        &p.corpus_sha256,
        &p.prompts_sha256,
        &p.responses_sha256,
        &p.calibration_sha256,
        &p.selection_sha256,
        &p.heldout_sha256,
        &p.settings_sha256,
    ] {
        if !digest(h) {
            return Err(Error::InvalidProvenance);
        }
    }
    binding(&p.collector)?;
    if p.mandatory_source != a.document.identity.recipe.name {
        return Err(Error::InvalidProvenance);
    }
    coverage(&a.document.coverage)?;
    a.fingerprint.copy_from_slice(&Sha256::digest(bytes));
    Ok(a)
}

/// A digest: 64 lowercase hex digits (proposal_vocab.zig:153).
fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// A text: one to 4096 bytes without a NUL (proposal_vocab.zig:158).
fn text(s: &str) -> bool {
    !s.is_empty() && s.len() <= 4096 && !s.contains('\0')
}

/// One binding's checks (proposal_vocab.zig:161).
fn binding(b: &Binding) -> Result<(), Error> {
    if !text(&b.name) || !text(&b.revision) || !digest(&b.sha256) {
        return Err(Error::InvalidIdentity);
    }
    Ok(())
}

/// An identity's bounds (proposal_vocab.zig:164).
fn validate_identity(i: &Identity) -> Result<(), Error> {
    for b in [&i.target, &i.drafter, &i.head, &i.tokenizer, &i.recipe] {
        binding(b)?;
    }
    if i.vocab == 0
        || i.vocab > 1 << 24
        || i.hidden == 0
        || i.hidden > 1 << 20
        || !text(&i.format)
        || !text(&i.scale_recipe)
        || i.group > 1 << 20
    {
        return Err(Error::InvalidIdentity);
    }
    Ok(())
}

fn same_binding(a: &Binding, b: &Binding) -> bool {
    a.name == b.name && a.revision == b.revision && a.sha256 == b.sha256
}

fn same_identity(a: &Identity, b: &Identity) -> bool {
    same_binding(&a.target, &b.target)
        && same_binding(&a.drafter, &b.drafter)
        && same_binding(&a.head, &b.head)
        && same_binding(&a.tokenizer, &b.tokenizer)
        && same_binding(&a.recipe, &b.recipe)
        && a.vocab == b.vocab
        && a.hidden == b.hidden
        && a.format == b.format
        && a.group == b.group
        && a.scale_recipe == b.scale_recipe
}

/// Strictly increasing ids below the vocabulary (proposal_vocab.zig:178).
fn ordered(ids: &[u32], vocab: u32) -> Result<(), Error> {
    for (n, id) in ids.iter().enumerate() {
        if *id >= vocab || (n > 0 && ids[n - 1] >= *id) {
            return Err(Error::InvalidIds);
        }
    }
    Ok(())
}

/// Every split's rows are distinct and its wildcard row is the sum
/// (proposal_vocab.zig:181).
fn coverage(rows: &[Coverage]) -> Result<(), Error> {
    if rows.len() < 6 || rows.len() > 4096 {
        return Err(Error::InvalidCoverage);
    }
    let mut totals = [0u64; 3];
    let mut covered = [0u64; 3];
    let mut overall: [Option<&Coverage>; 3] = [None, None, None];
    for (n, row) in rows.iter().enumerate() {
        if !text(&row.bucket) || row.tokens == 0 || row.covered > row.tokens {
            return Err(Error::InvalidCoverage);
        }
        for prior in &rows[..n] {
            if prior.split == row.split && prior.bucket == row.bucket {
                return Err(Error::InvalidCoverage);
            }
        }
        let split = row.split as usize;
        if row.bucket == "*" {
            overall[split] = Some(row);
        } else {
            totals[split] = totals[split]
                .checked_add(row.tokens)
                .ok_or(Error::InvalidCoverage)?;
            covered[split] = covered[split]
                .checked_add(row.covered)
                .ok_or(Error::InvalidCoverage)?;
        }
    }
    for (n, maybe) in overall.iter().enumerate() {
        let row = maybe.ok_or(Error::InvalidCoverage)?;
        if row.tokens != totals[n] || row.covered != covered[n] {
            return Err(Error::InvalidCoverage);
        }
    }
    Ok(())
}

pub use crate::proposal_legacy as legacy;
