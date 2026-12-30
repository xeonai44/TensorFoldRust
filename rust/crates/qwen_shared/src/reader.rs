//! Owned EXLR8 mappings (format and releases by Kindling AI): manifest format
//! recognition, hash verification, the pinned Tessa head identity and arena
//! bound formulas.
//!
//! Port of the pure helpers of `zig/src/families/qwen_shared/exlr8_reader.zig`
//! (`manifestFormat`, `verifyHash`, `tessa_head`, `arenaBound` byte formulas).
//! The live `Reader`'s directory walk, safetensors mapping, dense matrix checks
//! and device-facing methods need a device and checkpoint files on disk and are
//! not part of this slice.

use sha2::{Digest, Sha256};
use tensorfold_core::exlr8_shapes::TESSA_VOCAB;

use crate::plan::{Plan, PlanError, Problem, Role};

/// Upstream: `exlr8_reader.zig:4  pub const default_profile`.
pub const DEFAULT_PROFILE: &str = "bit235";
/// With no `--variant`, a release without bit235 serves its K4 manifest.
pub const DEFAULT_VARIANT: &str = "k4";

/// Some `exlr8_reader.zig:29  pub fn selected`: reads one manifest entry's
/// `format`/`name` tags. JSON manifests are parsed whole (4 MiB cap);
/// safetensors manifests expose the same tags through `View.meta`.
fn manifest_tags(path: &std::path::Path, json: bool) -> std::io::Result<serde_json::Map<String, serde_json::Value>> {
    use serde_json::Value;
    if json {
        use std::io::Read;
        let file = std::fs::File::open(path)?;
        let mut bytes = Vec::new();
        file.take((4 << 20) + 1).read_to_end(&mut bytes)?;
        if bytes.len() > 4 << 20 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "manifest exceeds 4 MiB",
            ));
        }
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        return match value {
            Value::Object(map) => Ok(map),
            _ => Ok(serde_json::Map::new()),
        };
    }
    let bytes = std::fs::read(path)?;
    let view = tensorfold_core::exlr8_metadata::View::parse(&bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut tags = serde_json::Map::new();
    for key in ["format", "name"] {
        if let Some(value) = view.meta.get(key) {
            if let Some(text) = value.as_str() {
                tags.insert(key.to_owned(), serde_json::Value::String(text.to_owned()));
            }
        }
    }
    Ok(tags)
}

/// The manifest name `open` reads: `wanted` when present, else bit235, else
/// k4, else the first found (`exlr8_reader.zig:38  pub fn selected`).
///
/// # Errors
/// The manifests directory's read errors (a missing directory is `None`),
/// a manifest read failure, or malformed JSON/metadata.
pub fn selected(
    root: &std::path::Path,
    wanted: Option<&str>,
) -> std::io::Result<Option<String>> {
    let path = root.join("manifests");
    let dir = match std::fs::read_dir(&path) {
        Ok(dir) => dir,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut fallback: Option<String> = None;
    for item in dir {
        let item = item?;
        let file_name = item.file_name();
        let Some(file_name) = file_name.to_str() else {
            continue;
        };
        let json = file_name.ends_with(".json");
        let tensors = file_name.ends_with(".safetensors");
        if !file_name.starts_with("exlr8-manifest-") || (!json && !tensors) {
            continue;
        }
        let tags = manifest_tags(&item.path(), json)?;
        let Some(format) = tags.get("format").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if !manifest_format(format) {
            continue;
        }
        let name = tags
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(file_name)
            .to_owned();
        if name == wanted.unwrap_or(DEFAULT_PROFILE) {
            return Ok(Some(name));
        }
        let preferred = wanted.is_none() && name == DEFAULT_VARIANT;
        if fallback.is_none() || preferred {
            fallback = Some(name);
        }
    }
    Ok(fallback)
}

/// Whether `root` carries a Qwen EXLR8 manifest release
/// (`exlr8_reader.zig:29  Reader.probe`).
///
/// # Errors
/// The selected manifest walk's errors.
pub fn probe(root: &std::path::Path) -> std::io::Result<bool> {
    Ok(selected(root, None)?.is_some())
}

/// Upstream: `exlr8_reader.zig:6  pub fn manifestFormat`.
#[must_use]
pub fn manifest_format(text: &str) -> bool {
    text == "exlr8-v2-manifest" || text == "exlr8-v4-manifest"
}

/// Upstream: `exlr8_reader.zig:307  pub fn verifyHash`.
///
/// # Errors
/// [`PlanError::QwenExlr8Hash`] for a missing, malformed, missized or mismatched
/// digest line.
pub fn verify_hash(
    line: &str,
    relative: &str,
    bytes: &[u8],
    why: &mut Problem,
) -> Result<(), PlanError> {
    let mut fields = line.split_whitespace();
    let Some(hex) = fields.next() else {
        return Err(PlanError::QwenExlr8Hash);
    };
    let Some(second) = fields.next() else {
        return Err(PlanError::QwenExlr8Hash);
    };
    if fields.next().is_some() || hex.len() != 64 {
        return Err(PlanError::QwenExlr8Hash);
    }
    if second != relative {
        let Ok(size) = second.parse::<usize>() else {
            why.set(relative, "sha256", "hash filename");
            return Err(PlanError::QwenExlr8Hash);
        };
        if size != bytes.len() {
            why.set(relative, "sha256", "hash size");
            return Err(PlanError::QwenExlr8Hash);
        }
    }
    let mut wanted = [0u8; 32];
    if decode_hex(hex, &mut wanted).is_err() {
        return Err(PlanError::QwenExlr8Hash);
    }
    let actual: [u8; 32] = Sha256::digest(bytes).into();
    if actual != wanted {
        why.set(relative, "sha256", "file digest");
        return Err(PlanError::QwenExlr8Hash);
    }
    Ok(())
}

fn decode_hex(hex: &str, out: &mut [u8; 32]) -> Result<(), ()> {
    let b = hex.as_bytes();
    if b.len() != 64 {
        return Err(());
    }
    for i in 0..32 {
        let hi = hex_val(b[2 * i]).ok_or(())?;
        let lo = hex_val(b[2 * i + 1]).ok_or(())?;
        out[i] = hi << 4 | lo;
    }
    Ok(())
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// The publisher's file identity at kindlingai/ornith-1.5-9b-exlr8-tessa
/// revision e3d1ebe79b.
///
/// Upstream: `exlr8_reader.zig:319  pub const tessa_head`.
pub mod tessa_head {
    use super::{PlanError, Problem, TESSA_VOCAB, verify_hash};

    pub const FILE: &str = TESSA_VOCAB.file;
    pub const SHA256: &str = TESSA_VOCAB.sha256;
    pub const BYTES: usize = TESSA_VOCAB.bytes;

    /// Upstream: `exlr8_reader.zig:324  pub fn verify`.
    ///
    /// # Errors
    /// [`PlanError::QwenExlr8Hash`] when the file size or digest disagrees.
    pub fn verify(data: &[u8], why: &mut Problem) -> Result<(), PlanError> {
        if data.len() != BYTES {
            why.set(FILE, "sha256", "pinned publisher file size");
            return Err(PlanError::QwenExlr8Hash);
        }
        verify_hash(&format!("{SHA256} 2606375888"), FILE, data, why)
    }
}

/// Bytes a packed head entry takes in the arena.
///
/// Upstream: `exlr8_reader.zig:236  arenaBound` packed-head branch.
#[must_use]
pub fn packed_head_bytes(n: usize, k: usize) -> usize {
    n * k / 2 + n * (k / 32) * 2 + n.div_ceil(32) * 8 + 1024
}

/// Bytes a trellis matrix entry takes in the arena (including its jobs at
/// `size_of::<Job>()` each).
///
/// Upstream: `exlr8_reader.zig:236  arenaBound` matrix branch.
#[must_use]
pub fn matrix_bytes(n: usize, k: usize, width: u8) -> usize {
    let job = std::mem::size_of::<tensorfold_core::exlr8_job::Job>();
    n * k * width as usize / 8
        + 2 * (n + k)
        + k
        + (n / 128) * (k / 128) * 8
        + (n / 128) * job
        + 6 * 256
}

/// Bytes a plain BF16 tensor entry takes in the arena.
///
/// Upstream: `exlr8_reader.zig:236  arenaBound` plain branch.
#[must_use]
pub fn plain_bytes(shape: &[usize]) -> usize {
    let mut size = 2usize;
    for &dim in shape {
        size = size.saturating_mul(dim);
    }
    size + 256
}

/// The arena bound: every vision/mtp entry skipped, each entry's bytes summed
/// and the total aligned to 256.
///
/// Upstream: `exlr8_reader.zig:233  pub fn arenaBound`.
#[must_use]
pub fn arena_bound(plan: &Plan) -> usize {
    let mut bytes = 0usize;
    for e in &plan.entries {
        if e.role == Role::Vision || e.role == Role::Mtp {
            continue;
        }
        let size = if e.packed_head {
            packed_head_bytes(e.shape[0], e.shape[1])
        } else if e.matrix() {
            matrix_bytes(e.shape[0], e.shape[1], e.width)
        } else {
            plain_bytes(&e.shape)
        };
        bytes = bytes.saturating_add(size);
    }
    bytes.div_ceil(256) * 256
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Entry, Role};
    use sha2::Digest;

    /// Port-added: manifest format recognition matches upstream's two manifest formats.
    #[test]
    fn port_added_manifest_format_recognises_only_the_two_release_formats() {
        assert!(manifest_format("exlr8-v2-manifest"));
        assert!(manifest_format("exlr8-v4-manifest"));
        assert!(!manifest_format("exlr8-manifest"));
        assert!(!manifest_format(""));
    }

    /// Port-added: verify_hash accepts a matching digest (with name or byte size) and refuses mismatches.
    #[test]
    fn port_added_verify_hash_accepts_matching_digest_and_refuses_mismatches() {
        let data = b"exlr8 test bytes";
        let digest = Sha256::digest(data);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let mut why = Problem::default();
        let rel = "dense/exlr8-dense-000.safetensors";
        verify_hash(&format!("{hex}  {rel}\n"), rel, data, &mut why).unwrap();
        verify_hash(&format!("{hex}  {}", data.len()), rel, data, &mut why).unwrap();
        assert!(verify_hash(&format!("{hex}  wrong"), rel, data, &mut why).is_err());
        assert_eq!(why.text(), format!("EXLR8 {rel}: sha256: hash filename"));
        assert!(verify_hash(&format!("{}  {}", hex, data.len() + 1), rel, data, &mut why).is_err());
        assert_eq!(why.text(), format!("EXLR8 {rel}: sha256: hash size"));
        let bad_digest = format!("{}  {rel}", "0".repeat(64));
        assert!(verify_hash(&bad_digest, rel, data, &mut why).is_err());
        assert_eq!(why.text(), format!("EXLR8 {rel}: sha256: file digest"));
        assert!(verify_hash("short a b", rel, data, &mut why).is_err());
        assert!(verify_hash(&hex, rel, data, &mut why).is_err());
    }

    /// Port-added: the pinned Tessa head refuses a file of the wrong size before hashing.
    #[test]
    fn port_added_tessa_head_refuses_wrong_size() {
        let mut why = Problem::default();
        assert_eq!(
            tessa_head::verify(b"not the file", &mut why),
            Err(PlanError::QwenExlr8Hash)
        );
        assert_eq!(
            why.text(),
            format!("EXLR8 {}: sha256: pinned publisher file size", tessa_head::FILE)
        );
        assert_eq!(tessa_head::BYTES, 2_606_375_888);
    }

    /// Port-added: arena bounds sum entry formulas, skip extras and align to 256.
    #[test]
    fn port_added_arena_bound_sums_entries_skips_extras_and_aligns() {
        let plan = Plan {
            entries: vec![
                Entry {
                    file: "a".into(),
                    stored: "t".into(),
                    canonical: "a".into(),
                    role: Role::Target,
                    layer: Some(0),
                    shape: vec![128, 128],
                    width: 2,
                    packed_head: false,
                },
                Entry {
                    file: "v".into(),
                    stored: "lm_head".into(),
                    canonical: "lm_head.weight".into(),
                    role: Role::Vocab,
                    layer: None,
                    shape: vec![128, 128],
                    width: 0,
                    packed_head: true,
                },
                Entry {
                    file: "m".into(),
                    stored: "mtp.fc.weight".into(),
                    canonical: "mtp.fc.weight".into(),
                    role: Role::Mtp,
                    layer: None,
                    shape: vec![128, 256],
                    width: 0,
                    packed_head: false,
                },
            ],
            physical: 1,
            matrices: 1,
            profile: "bit235".into(),
            dims: tensorfold_core::exlr8_shapes::ALL[0],
            unselected: 0,
        };
        let want = (matrix_bytes(128, 128, 2) + packed_head_bytes(128, 128)).div_ceil(256) * 256;
        assert_eq!(arena_bound(&plan), want);
    }

    fn temp_root(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen-shared-selected-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("manifests")).unwrap();
        dir
    }

    fn write_manifest(root: &std::path::Path, file: &str, format: &str, name: &str) {
        std::fs::write(
            root.join("manifests").join(file),
            format!("{{\"format\":\"{format}\",\"name\":\"{name}\"}}"),
        )
        .unwrap();
    }

    /// Port-added: `selected` prefers bit235, honours an explicit variant,
    /// falls back to k4 and ignores non-manifest files
    /// (`exlr8_reader.zig:38`).
    #[test]
    fn port_added_selected_prefers_bit235_honours_variant_and_falls_back_to_k4() {
        let root = temp_root("preference");
        assert_eq!(None, selected(&root, None).unwrap());
        assert!(!probe(&root).unwrap());
        write_manifest(&root, "exlr8-manifest-k4.json", "exlr8-v2-manifest", "k4");
        std::fs::write(root.join("manifests/other.json"), "{\"format\":\"exlr8-v2-manifest\"}")
            .unwrap();
        write_manifest(&root, "exlr8-manifest-bad.json", "other-format", "bit235");
        assert_eq!(Some("k4".to_owned()), selected(&root, None).unwrap());
        assert_eq!(Some("k4".to_owned()), selected(&root, Some("k4")).unwrap());
        // selected still returns the fallback; `open` is what refuses a
        // requested variant the release lacks.
        assert_eq!(Some("k4".to_owned()), selected(&root, Some("bit235")).unwrap());
        write_manifest(&root, "exlr8-manifest-bit235.json", "exlr8-v4-manifest", "bit235");
        assert_eq!(Some("bit235".to_owned()), selected(&root, None).unwrap());
        assert_eq!(Some("bit235".to_owned()), selected(&root, Some("bit235")).unwrap());
        assert!(probe(&root).unwrap());
        let _ = std::fs::remove_dir_all(&root);
    }
}
