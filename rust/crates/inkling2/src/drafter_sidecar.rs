//! Bundled DFlash2 sidecar auto-detection (`<pack>/drafter/` or
//! `<pack>/dflash2/`) for Inkling 2 Mini.
//!
//! Port of `zig/src/families/inkling2/drafter_sidecar.zig` (116 lines).

use std::path::{Path, PathBuf};

/// The sidecar subdirectories, in priority order (drafter_sidecar.zig:4).
pub const SUBDIRS: [&str; 2] = ["drafter", "dflash2"];

/// The environment switch, default on (drafter_sidecar.zig:6).
pub const AUTO_ENV: &str = "TF_INK_AUTO_DRAFTER";

/// The most config bytes read (drafter_sidecar.zig:15's read limit).
const CONFIG_LIMIT: usize = 1 << 22;

/// Whether the bundled drafter auto-loads (drafter_sidecar.zig:7
/// autoEnabled).
///
/// # Errors
/// A present value that is not a number.
pub fn auto_enabled() -> Result<bool, std::num::ParseIntError> {
    let v = match std::env::var(AUTO_ENV) {
        Ok(text) => text.parse::<u32>()?,
        Err(_) => 1,
    };
    Ok(v != 0)
}

/// Whether `dir` holds both a DFlash2 `config.json` (`dflash_config`
/// object) and `model.safetensors` (drafter_sidecar.zig:12
/// isBundledDFlash2).
pub fn is_bundled_dflash2(dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    if bytes.len() > CONFIG_LIMIT {
        return false;
    }
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    if !doc.is_object() {
        return false;
    }
    let Some(df) = doc.get("dflash_config") else {
        return false;
    };
    if !df.is_object() {
        return false;
    }
    dir.join("model.safetensors").exists()
}

/// The first valid bundled sidecar under `pack_dir`, or none
/// (drafter_sidecar.zig:29 detect).
pub fn detect(pack_dir: &Path) -> Option<PathBuf> {
    for sub in SUBDIRS {
        let cand = pack_dir.join(sub);
        if is_bundled_dflash2(&cand) {
            return Some(cand);
        }
    }
    None
}

/// A resolved drafter path and whether it was automatic
/// (drafter_sidecar.zig:38 Resolved).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    pub dir: Option<PathBuf>,
    pub automatic: bool,
}

/// The explicit switch wins, then the drafter name, then the enabled
/// bundled sidecar (drafter_sidecar.zig:44 resolveWith).
pub fn resolve_with(
    pack_dir: &Path,
    explicit: Option<&Path>,
    drafter_name: Option<&str>,
    drafts: bool,
    auto_on: bool,
) -> Resolved {
    if !drafts {
        return Resolved::default();
    }
    if let Some(d) = explicit {
        return if d == Path::new("none") {
            Resolved::default()
        } else {
            Resolved {
                dir: Some(d.to_path_buf()),
                automatic: false,
            }
        };
    }
    if let Some(n) = drafter_name {
        if n == "none" {
            return Resolved::default();
        }
    }
    if !auto_on {
        return Resolved::default();
    }
    match detect(pack_dir) {
        Some(found) => Resolved {
            dir: Some(found),
            automatic: true,
        },
        None => Resolved::default(),
    }
}

/// [`resolve_with`] at the environment's switch (drafter_sidecar.zig:61
/// resolve).
///
/// # Errors
/// A non-numeric [`AUTO_ENV`] value.
pub fn resolve(
    pack_dir: &Path,
    explicit: Option<&Path>,
    drafter_name: Option<&str>,
    drafts: bool,
) -> Result<Resolved, std::num::ParseIntError> {
    Ok(resolve_with(
        pack_dir,
        explicit,
        drafter_name,
        drafts,
        auto_enabled()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-sidecar-{tag}-{}-{now}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    /// Upstream's walk (drafter_sidecar.zig:72): bundled `drafter/` and
    /// `dflash2/` detected, priority, explicit overrides, and plain packs
    /// untouched.
    #[test]
    fn the_sidecar_detects_drafter_then_dflash2_and_keeps_overrides() {
        let root = scratch("detect");
        std::fs::create_dir_all(root.join("plain")).unwrap();
        assert_eq!(detect(&root.join("plain")), None);

        // a config without weights stays undetected
        write(
            &root.join("only_df2/dflash2/config.json"),
            "{\"dflash_config\":{}}",
        );
        assert_eq!(detect(&root.join("only_df2")), None);
        write(&root.join("only_df2/dflash2/model.safetensors"), "");
        let got = resolve_with(&root.join("only_df2"), None, None, true, true);
        assert!(got.automatic);
        assert_eq!(got.dir, Some(root.join("only_df2/dflash2")));

        // drafter/ takes priority when both exist
        write(
            &root.join("only_df2/drafter/config.json"),
            "{\"dflash_config\":{}}",
        );
        write(&root.join("only_df2/drafter/model.safetensors"), "");
        let both = resolve_with(&root.join("only_df2"), None, None, true, true);
        assert!(both.automatic);
        assert_eq!(both.dir, Some(root.join("only_df2/drafter")));

        // explicit, "none" for either, no drafts, and auto off
        let ov = resolve_with(
            &root.join("only_df2"),
            Some(Path::new("/custom/df2")),
            None,
            true,
            true,
        );
        assert!(!ov.automatic);
        assert_eq!(ov.dir, Some(PathBuf::from("/custom/df2")));
        assert_eq!(
            resolve_with(
                &root.join("only_df2"),
                Some(Path::new("none")),
                None,
                true,
                true
            )
            .dir,
            None
        );
        assert_eq!(
            resolve_with(&root.join("only_df2"), None, Some("none"), true, true).dir,
            None
        );
        assert_eq!(
            resolve_with(&root.join("only_df2"), None, None, false, true).dir,
            None
        );
        assert_eq!(
            resolve_with(&root.join("only_df2"), None, None, true, false).dir,
            None
        );

        // a non-dflash2 config is ignored
        write(
            &root.join("bad/drafter/config.json"),
            "{\"model_type\":\"other\"}",
        );
        write(&root.join("bad/drafter/model.safetensors"), "");
        assert_eq!(detect(&root.join("bad")), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
