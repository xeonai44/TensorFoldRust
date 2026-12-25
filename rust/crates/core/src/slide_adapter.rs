//! A family's Living Weights learner behind the lane host's learn hook:
//! lessons in, learn events out; and `--slide`'s startup refusals.
//!
//! Port of `zig/src/native/slide_adapter.zig` (196 lines): `max_neurons`,
//! `refusal`, `folderShard`, `pocketUsage` and `finalPocketUsage`. The
//! learner `Adapter` generic over the backend's `Learner`/`Example`/`Lesson`
//! needs the per-backend learner type and is not ported here.

use std::path::Path;

/// Neurons a learn event carries at most; a fact takes about ten.
///
/// Upstream: `slide_adapter.zig:8  const max_neurons`.
pub const MAX_NEURONS: usize = 64;

/// What `--slide`'s refusal reads from the family's `Checks`: linked and
/// plainShared files (this trait), and the copy to make.
pub trait SlideChecks {
    /// A family-specific refusal (`Checks.slideRefusal`).
    fn slide_refusal(&self, _dir: &Path) -> Result<Option<String>, String> {
        Ok(None)
    }

    /// The first unquantized shared-expert shard (`Checks.plainShared`).
    fn plain_shared(&self, _dir: &Path) -> Result<Option<String>, String> {
        Ok(None)
    }

    /// The first file that is a link to shared data (`Checks.linked`).
    fn linked(&self, dir: &Path) -> Result<Option<String>, String>;
}

/// Why `--slide` cannot learn into `dir`, or `None`.
///
/// Upstream: `slide_adapter.zig:13  pub fn refusal`.
///
/// # Errors
/// The family check's or index read's error.
pub fn refusal<C: SlideChecks>(
    checks: &C,
    dir: &Path,
    copy: &str,
) -> Result<Option<String>, String> {
    if let Some(why) = checks.slide_refusal(dir)? {
        return Ok(Some(why));
    }
    let at = dir.display();
    if let Some(name) = checks.plain_shared(dir)? {
        return Ok(Some(format!(
            "--slide adds learned neurons beside every shared expert, and {name} in {at} is unquantized, as TensorFold 1.0.3 to 1.0.6 saved their lessons: serve this folder without --slide (what it learned stays), or teach a fresh copy"
        )));
    }
    if let Some(name) = checks.linked(dir)? {
        return Ok(Some(format!(
            "--slide rewrites the model's own files, and {name} in {at} is a link to data another file shares (a Hugging Face cache's blob, or a hard link), so learning would change that file too: serve a copy made with {copy}"
        )));
    }
    if let Some(name) = folder_shard(dir)? {
        return Ok(Some(format!(
            "--slide rewrites the model's own shards, and {name} in {at} sits in a folder, where the checks for links do not look: serve this folder without --slide"
        )));
    }
    Ok(None)
}

/// The first shard the index places in a folder (`shard_edit` writes only the
/// shards beside it), or `None`.
///
/// Upstream: `slide_adapter.zig:25  fn folderShard`.
///
/// # Errors
/// An unreadable index or malformed JSON other than a missing file.
pub fn folder_shard(dir: &Path) -> Result<Option<String>, String> {
    let path = dir.join("model.safetensors.index.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let index: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let Some(map) = index
        .as_object()
        .and_then(|o| o.get("weight_map"))
        .and_then(|v| v.as_object())
    else {
        return Ok(None);
    };
    for value in map.values() {
        if let Some(name) = value.as_str() {
            if name.contains('/') {
                return Ok(Some(name.to_string()));
            }
        }
    }
    Ok(None)
}

/// Serving receipts describe pocket neurons only; routed lessons and bare
/// adapters cannot advertise them.
///
/// Upstream: `slide_adapter.zig:42  pub fn pocketUsage`.
#[must_use]
pub fn pocket_usage<L: PocketUsageDecl>(l: &L) -> bool {
    L::AUDIT && l.whole() && l.pocket_method()
}

/// The learner fields `pocket_usage` reads (`Audit != void`, `whole`,
/// `method == .pocket`).
pub trait PocketUsageDecl {
    const AUDIT: bool;
    fn whole(&self) -> bool;
    fn pocket_method(&self) -> bool;
}

/// Final backend and learner capability, before the family applies it to
/// capture.
///
/// Upstream: `slide_adapter.zig:50  pub fn finalPocketUsage`.
pub fn final_pocket_usage(loaded: &mut impl FinalPocketUsage, learner_supported: bool) -> bool {
    let supported = loaded.pocket_usage() && learner_supported;
    loaded.set_usage_enabled(supported);
    supported
}

/// The loaded family's declared usage capability and its capture switch
/// (`setUsageEnabled`).
pub trait FinalPocketUsage {
    fn pocket_usage(&self) -> bool;
    fn set_usage_enabled(&mut self, enabled: bool);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoLinks;
    impl SlideChecks for NoLinks {
        fn linked(&self, _dir: &Path) -> Result<Option<String>, String> {
            Ok(None)
        }
    }

    /// A unique temporary directory under the system temp dir, removed on drop.
    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new() -> TempDir {
            let base = std::env::temp_dir().join(format!(
                "tf-slide-adapter-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            std::fs::create_dir_all(&base).unwrap();
            TempDir(base)
        }
        fn write(&self, name: &str, data: &str) {
            std::fs::write(self.0.join(name), data).unwrap();
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Upstream: `slide_adapter_test.zig` "slide refusal: a shard the index
    /// places in a folder is refused at startup, before any save".
    #[test]
    fn slide_refusal_refuses_a_shard_the_index_places_in_a_folder_before_any_save() {
        let tmp = TempDir::new();
        assert_eq!(refusal(&NoLinks, &tmp.0, "a copy").unwrap(), None);
        tmp.write(
            "model.safetensors.index.json",
            "{\"weight_map\":{\"a\":\"model.safetensors\"}}",
        );
        assert_eq!(refusal(&NoLinks, &tmp.0, "a copy").unwrap(), None);
        tmp.write(
            "model.safetensors.index.json",
            "{\"weight_map\":{\"a\":\"model.safetensors\",\"b\":\"sub/b.safetensors\"}}",
        );
        let why = refusal(&NoLinks, &tmp.0, "a copy").unwrap().unwrap();
        assert!(why.contains("sub/b.safetensors"), "{why}");
        assert!(why.contains("sits in a folder"), "{why}");
        assert!(why.contains("serve this folder without --slide"), "{why}");
    }

    /// Port-added walk: each check's words and its order before the folder check.
    #[test]
    fn slide_refusal_orders_family_plain_and_link_checks_before_the_folder_shard() {
        struct PlainShared;
        impl SlideChecks for PlainShared {
            fn plain_shared(&self, _dir: &Path) -> Result<Option<String>, String> {
                Ok(Some("backbone.embeddings".into()))
            }
            fn linked(&self, _dir: &Path) -> Result<Option<String>, String> {
                Ok(Some("ignored.safetensors".into()))
            }
        }
        let tmp = TempDir::new();
        let why = refusal(&PlainShared, &tmp.0, "`cp -cRL`").unwrap().unwrap();
        assert!(why.starts_with(
            "--slide adds learned neurons beside every shared expert, and backbone.embeddings in "
        ));
        assert!(why.contains("is unquantized, as TensorFold 1.0.3 to 1.0.6"));
        struct Linked;
        impl SlideChecks for Linked {
            fn linked(&self, _dir: &Path) -> Result<Option<String>, String> {
                Ok(Some("model.safetensors".into()))
            }
        }
        let why = refusal(&Linked, &tmp.0, "`cp -cRL`").unwrap().unwrap();
        assert!(why.contains("is a link to data another file shares"));
        assert!(why.contains("serve a copy made with `cp -cRL`"));
    }

    /// Upstream: `slide_adapter_test.zig` "lesson adapter: usage capability
    /// requires an audited whole pocket learner".
    #[test]
    fn usage_capability_requires_an_audited_whole_pocket_learner() {
        struct Audited {
            whole: bool,
            pocket: bool,
        }
        impl PocketUsageDecl for Audited {
            const AUDIT: bool = true;
            fn whole(&self) -> bool {
                self.whole
            }
            fn pocket_method(&self) -> bool {
                self.pocket
            }
        }
        struct NoAudit;
        impl PocketUsageDecl for NoAudit {
            const AUDIT: bool = false;
            fn whole(&self) -> bool {
                true
            }
            fn pocket_method(&self) -> bool {
                true
            }
        }
        assert!(pocket_usage(&Audited {
            whole: true,
            pocket: true
        }));
        assert!(!pocket_usage(&Audited {
            whole: false,
            pocket: true
        }));
        assert!(!pocket_usage(&Audited {
            whole: true,
            pocket: false
        }));
        assert!(!pocket_usage(&NoAudit));
    }

    /// Upstream: `slide_adapter_test.zig` "lesson adapter: unsupported final
    /// usage disables backend capture".
    #[test]
    fn unsupported_final_usage_disables_backend_capture() {
        struct Loaded {
            pocket_usage: bool,
            captured: bool,
        }
        impl FinalPocketUsage for Loaded {
            fn pocket_usage(&self) -> bool {
                self.pocket_usage
            }
            fn set_usage_enabled(&mut self, enabled: bool) {
                self.captured = enabled;
            }
        }
        let mut loaded = Loaded {
            pocket_usage: true,
            captured: true,
        };
        assert!(!final_pocket_usage(&mut loaded, false));
        assert!(!loaded.captured);
        assert!(final_pocket_usage(&mut loaded, true));
        assert!(loaded.captured);
        let mut bare = Loaded {
            pocket_usage: false,
            captured: true,
        };
        assert!(!final_pocket_usage(&mut bare, true));
        assert!(!bare.captured);
    }

    /// Port-added walk: the neuron buffer ceiling stays upstream's 64.
    #[test]
    fn max_neurons_is_sixty_four() {
        assert_eq!(MAX_NEURONS, 64);
    }
}
