//! Kindling AI's EXLR8 specifications define these units; the core validates
//! their immutable bytes and codebooks.
//!
//! Port of `families/qwen4/exlr8_experts.zig` (235 lines), first part: the
//! profile selection. The `Source`/`Owner` reads follow.

use std::path::Path;

use crate::fields::{Problem, UnsupportedQwen4};

/// A profile's name is one path component of at most a hundred bytes
/// (exlr8_experts.zig:85).
fn fail(p: &mut Problem, file: &str, what: &str) -> UnsupportedQwen4 {
    p.reject(&format!(
        "EXLR8 {file}: {what}; see FORMAT.md expert units and release card"
    ))
}

/// Whether `dir/rel` exists (exlr8_experts.zig:113 exists).
fn exists(dir: &Path, rel: &str) -> bool {
    std::fs::metadata(dir.join(rel)).is_ok()
}

/// The profile to read: the named one, or the single documented JSON one; a
/// null variant prefers a supported JSON profile when the release also ships
/// packed profiles (exlr8_experts.zig:78 profile).
///
/// # Errors
/// A bad or unknown name, a packed default with no JSON alternative, or
/// several manifests with none named.
pub fn profile(
    dir: &Path,
    variant: Option<&str>,
    p: &mut Problem,
) -> Result<String, UnsupportedQwen4> {
    if let Some(v) = variant {
        if v.is_empty() || v.len() > 100 || v.contains(['/', '\\', '\0']) || v == "." || v == ".." {
            return Err(fail(p, v, "BadExlr8ProfileName"));
        }
        for ext in ["json", "safetensors"] {
            let rel = format!("manifests/exlr8-manifest-{v}.{ext}");
            if exists(dir, &rel) {
                return Ok(v.to_owned());
            }
        }
        return Err(fail(p, v, "UnknownExlr8Profile"));
    }
    if exists(dir, "manifests/exlr8-manifest-k4.safetensors") {
        for name in ["k3", "k2"] {
            let rel = format!("manifests/exlr8-manifest-{name}.json");
            if exists(dir, &rel) {
                return Ok(name.to_owned());
            }
        }
        return Err(p.reject(
            "EXLR8 packed K4 default is unsupported; select a supported JSON profile with --variant",
        ));
    }
    let mut found: Option<String> = None;
    let entries =
        std::fs::read_dir(dir.join("manifests")).map_err(|_| fail(p, "manifests", "CannotOpen"))?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let (Some(stem), true) = (
            name.strip_prefix("exlr8-manifest-"),
            name.ends_with(".json"),
        ) else {
            continue;
        };
        if found.is_some() {
            return Err(p.reject(
                "EXLR8 manifests: --variant is required by the multi-manifest release card",
            ));
        }
        found = Some(stem.trim_end_matches(".json").to_owned());
    }
    found.ok_or_else(|| p.reject("EXLR8 manifests: no documented profile file"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fz-qwen4-exlr8-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("manifests")).unwrap();
        d
    }

    /// The named variant wins, else the single JSON manifest, with a packed
    /// K4 default refused unless a JSON alternative ships
    /// (exlr8_experts.zig:78).
    #[test]
    fn the_profile_is_selected() {
        let mut p = Problem::new();
        // a named one that exists
        let d = temp_dir("named");
        std::fs::write(d.join("manifests/exlr8-manifest-k4.json"), b"{}").unwrap();
        assert_eq!(profile(&d, Some("k4"), &mut p).unwrap(), "k4");
        // one that does not
        assert!(profile(&d, Some("nope"), &mut p).is_err());
        // a bad name refuses
        for bad in ["", "a/b", "..", &"x".repeat(101)] {
            assert!(profile(&d, Some(bad), &mut p).is_err(), "{bad}");
        }
        // none named: the single manifest
        assert_eq!(profile(&d, None, &mut p).unwrap(), "k4");
        // two manifests need a choice
        std::fs::write(d.join("manifests/exlr8-manifest-k2.json"), b"{}").unwrap();
        assert!(profile(&d, None, &mut p).is_err());
        std::fs::remove_dir_all(&d).unwrap();
        // a packed K4 default is refused, but a JSON k3 beside it is taken
        let d = temp_dir("packed");
        std::fs::write(d.join("manifests/exlr8-manifest-k4.safetensors"), b"x").unwrap();
        assert!(profile(&d, None, &mut p).is_err());
        std::fs::write(d.join("manifests/exlr8-manifest-k3.json"), b"{}").unwrap();
        assert_eq!(profile(&d, None, &mut p).unwrap(), "k3");
        std::fs::remove_dir_all(&d).unwrap();
        // none at all refuses
        let d = temp_dir("none");
        assert!(profile(&d, None, &mut p).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
