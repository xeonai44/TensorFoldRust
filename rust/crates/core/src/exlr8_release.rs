//! Published EXLR8 SHA256 and size sidecars, including packed manifests and
//! flat release files.
//!
//! Port of `zig/src/core/exlr8_release.zig` (73 lines).

use sha2::{Digest, Sha256};
use std::path::Path;

/// A release path outside the EXLR8 layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotAnExlr8File;

impl std::fmt::Display for NotAnExlr8File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NotAnExlr8File")
    }
}

impl std::error::Error for NotAnExlr8File {}

/// A malformed published sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadExlr8Hash;

impl std::fmt::Display for BadExlr8Hash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadExlr8Hash")
    }
}

impl std::error::Error for BadExlr8Hash {}

/// Where the release publishes a file's SHA256 and size, relative to its
/// root (exlr8_release.zig:7).
///
/// # Errors
/// [`NotAnExlr8File`] for a path outside the release's layout (a `..` or an
/// absolute one included).
pub fn hash_path(rel: &str) -> Result<String, NotAnExlr8File> {
    if rel.contains("..") || Path::new(rel).is_absolute() {
        return Err(NotAnExlr8File);
    }
    let base = rel.rsplit('/').next().unwrap_or(rel);
    if rel.starts_with("experts/") {
        return Ok(format!("hashes/{base}.sha256"));
    }
    if rel.starts_with("dense/") {
        return Ok(format!("hashes/dense/{base}.sha256"));
    }
    if rel.starts_with("manifests/") || rel.starts_with("index-slices/") {
        return Ok(format!("hashes/{rel}.sha256"));
    }
    if base == rel && base.starts_with("exlr8-") && base.ends_with(".safetensors") {
        return Ok(format!("hashes/{}.sha256", &base[..base.len() - 12]));
    }
    Err(NotAnExlr8File)
}

/// A published sidecar: the digest and the size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Published {
    pub sha256: [u8; 32],
    pub size: u64,
}

/// Parses a published sidecar: 64 hex digits and a size, whitespace apart.
///
/// # Errors
/// [`BadExlr8Hash`] for anything else.
pub fn parse_published(text: &str) -> Result<Published, BadExlr8Hash> {
    let mut it = text
        .split([' ', '\t', '\r', '\n'])
        .filter(|part| !part.is_empty());
    let hex = it.next().ok_or(BadExlr8Hash)?;
    let size = it.next().ok_or(BadExlr8Hash)?;
    let size = size.parse::<u64>().map_err(|_| BadExlr8Hash)?;
    if it.next().is_some() {
        return Err(BadExlr8Hash);
    }
    if hex.len() != 64 {
        return Err(BadExlr8Hash);
    }
    let mut sha256 = [0u8; 32];
    for (i, byte) in sha256.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| BadExlr8Hash)?;
    }
    Ok(Published { sha256, size })
}

/// Why a file check is refused: the path's, the sidecar's or the read's.
#[derive(Debug)]
pub enum CheckError {
    Path(NotAnExlr8File),
    Hash(BadExlr8Hash),
    Io(std::io::Error),
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CheckError::Path(e) => e.fmt(f),
            CheckError::Hash(e) => e.fmt(f),
            CheckError::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for CheckError {}

impl From<NotAnExlr8File> for CheckError {
    fn from(e: NotAnExlr8File) -> Self {
        CheckError::Path(e)
    }
}

impl From<BadExlr8Hash> for CheckError {
    fn from(e: BadExlr8Hash) -> Self {
        CheckError::Hash(e)
    }
}

impl From<std::io::Error> for CheckError {
    fn from(e: std::io::Error) -> Self {
        CheckError::Io(e)
    }
}

fn empty_sha() -> [u8; 32] {
    Sha256::new().finalize().into()
}

/// Hashes the whole file and compares it with its published sha256 and size:
/// true when both match (exlr8_release.zig:33).
///
/// # Errors
/// The path's, the sidecar's, or the file's read.
pub fn check_file(root: &Path, rel: &str) -> Result<bool, CheckError> {
    let text = std::fs::read_to_string(root.join(hash_path(rel)?))?;
    let want = parse_published(&text)?;
    let file = std::fs::File::open(root.join(rel))?;
    let len = file.metadata()?.len();
    if len != want.size {
        return Ok(false);
    }
    if len == 0 {
        return Ok(want.sha256 == empty_sha());
    }
    // SAFETY: the file is opened read-only and nothing writes it here.
    let map = unsafe { memmap2::MmapOptions::new().len(len as usize).map(&file) }?;
    let got: [u8; 32] = Sha256::digest(&map).into();
    Ok(want.sha256 == got)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: the published hash lines and their paths parse,
    /// anything else is refused (exlr8_release.zig:60).
    #[test]
    fn the_hash_paths_and_sidecars_parse() {
        assert_eq!(
            hash_path("experts/exlr8-layer-040.k3.safetensors").unwrap(),
            "hashes/exlr8-layer-040.k3.safetensors.sha256"
        );
        assert_eq!(
            hash_path("dense/exlr8-vocab.safetensors").unwrap(),
            "hashes/dense/exlr8-vocab.safetensors.sha256"
        );
        assert_eq!(
            hash_path("manifests/exlr8-manifest-qh225.safetensors").unwrap(),
            "hashes/manifests/exlr8-manifest-qh225.safetensors.sha256"
        );
        assert_eq!(
            hash_path("exlr8-dense-text-000.safetensors").unwrap(),
            "hashes/exlr8-dense-text-000.sha256"
        );
        assert_eq!(
            hash_path("exlr8-vocab.safetensors").unwrap(),
            "hashes/exlr8-vocab.sha256"
        );
        assert_eq!(hash_path("other/file.safetensors"), Err(NotAnExlr8File));
        assert_eq!(hash_path("../x").unwrap_err(), NotAnExlr8File);
        let p = parse_published(
            "4326bf6b023d5ae27e981ff0e62f7f3f7d3aa6bbc1ad54bac6754f838d118a1f 13303812\n",
        )
        .unwrap();
        assert_eq!(p.size, 13303812);
        assert_eq!(p.sha256[0], 0x43);
        assert_eq!(
            parse_published("4326bf 13303812").unwrap_err(),
            BadExlr8Hash
        );
        assert_eq!(parse_published("").unwrap_err(), BadExlr8Hash);
    }

    /// A file checks true only against its whole digest and size, and an
    /// empty one against the empty digest (exlr8_release.zig:33).
    #[test]
    fn a_file_checks_against_its_sidecar() {
        let dir = std::env::temp_dir().join(format!("fz-exlr8-rel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("hashes")).unwrap();
        std::fs::create_dir_all(dir.join("dense")).unwrap();
        std::fs::create_dir_all(dir.join("hashes/dense")).unwrap();
        let bytes = b"a published file";
        std::fs::write(dir.join("dense/x.safetensors"), bytes).unwrap();
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let sidecar = dir.join("hashes/dense/x.safetensors.sha256");
        std::fs::write(&sidecar, format!("{hex} {}\n", bytes.len())).unwrap();
        assert!(check_file(&dir, "dense/x.safetensors").unwrap());
        // a wrong size is false, not an error
        std::fs::write(&sidecar, format!("{hex} {}\n", bytes.len() + 1)).unwrap();
        assert!(!check_file(&dir, "dense/x.safetensors").unwrap());
        // a wrong digest is false
        std::fs::write(&sidecar, format!("{} {}\n", "0".repeat(64), bytes.len())).unwrap();
        assert!(!check_file(&dir, "dense/x.safetensors").unwrap());
        // the empty file is the empty digest
        std::fs::write(dir.join("dense/empty.safetensors"), b"").unwrap();
        let empty: String = empty_sha().iter().map(|b| format!("{b:02x}")).collect();
        std::fs::write(
            dir.join("hashes/dense/empty.safetensors.sha256"),
            format!("{empty} 0\n"),
        )
        .unwrap();
        assert!(check_file(&dir, "dense/empty.safetensors").unwrap());
        // a missing sidecar is an error
        std::fs::write(dir.join("dense/none.safetensors"), b"x").unwrap();
        assert!(check_file(&dir, "dense/none.safetensors").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
