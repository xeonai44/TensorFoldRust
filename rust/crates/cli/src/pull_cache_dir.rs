//! Cache-folder diagnostics for `pull`: the setting that chose the cache and
//! the first plain file blocking the folder, named before any request.
//!
//! Port of the host helpers `hub.cacheSource` (`zig/src/cli/hub.zig:65`),
//! `hub.blockedBy` (`:74`) and `pull.cacheFolder`'s message
//! (`zig/src/cli/pull.zig:36`). Upstream's `pull.run` calls these before its
//! revision request; wiring them into `pull.rs` is left to that module's
//! concurrent edit, so this module exposes the exact helpers and messages.

use crate::pull_auth::{Auth, EnvMap};
use std::path::{Path, PathBuf};
use tensorfold_core::credential::WITHHELD;

/// The setting that chose [`hub::cache_dir_with`]'s folder, in its order, for
/// a message naming a folder that cannot be made.
///
/// Upstream: `zig/src/cli/hub.zig:65  pub fn cacheSource`.
#[must_use]
pub fn cache_source(env: Option<&EnvMap>, override_dir: Option<&str>) -> &'static str {
    if override_dir.is_some() {
        return "the cache folder given to this command";
    }
    let get = |name: &str| -> Option<&String> { env.and_then(|m| m.get(name)) };
    if get("HF_HUB_CACHE").is_some() {
        return "HF_HUB_CACHE";
    }
    if get("HF_HOME").is_some() {
        return "HF_HOME";
    }
    "HOME (the default ~/.cache/huggingface/hub)"
}

/// The first leading part of `path` that exists but is not a folder: why a
/// folder under it fails with NotDir.
///
/// Upstream: `zig/src/cli/hub.zig:74  pub fn blockedBy`.
#[must_use]
pub fn blocked_by(path: &Path) -> Option<PathBuf> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        match std::fs::metadata(&current) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return Some(current);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(_) => continue,
        }
    }
    None
}

/// The error name upstream's `{t}` prints for the I/O failures `cacheFolder`
/// names.
fn cause_name(error: &std::io::Error) -> String {
    match error.raw_os_error() {
        Some(20) => "NotDir".to_string(), // ENOTDIR
        Some(2) => "FileNotFound".to_string(),
        Some(13) => "AccessDenied".to_string(),
        _ => match error.kind() {
            std::io::ErrorKind::NotADirectory => "NotDir".to_string(),
            std::io::ErrorKind::NotFound => "FileNotFound".to_string(),
            std::io::ErrorKind::PermissionDenied => "AccessDenied".to_string(),
            _ => error.to_string(),
        },
    }
}

/// The refusal text `pull.cacheFolder` prints when a cache folder cannot be
/// made, naming the blocked plain file and the setting that chose the cache.
/// Paths that reflect the token are printed as `[withheld]`.
///
/// Upstream: `zig/src/cli/pull.zig:36  fn cacheFolder`.
#[must_use]
pub fn cache_folder_message(auth: &Auth, path: &Path, source: &str, cause: &str) -> String {
    let shown_path = path.to_string_lossy();
    let shown_path = if auth.reflects(&shown_path) {
        WITHHELD
    } else {
        shown_path.as_ref()
    };
    match blocked_by(path) {
        Some(file) => {
            let shown_file = file.to_string_lossy();
            let shown_file = if auth.reflects(&shown_file) {
                WITHHELD
            } else {
                shown_file.as_ref()
            };
            format!(
                "tensorfold pull: the model cache folder {shown_path} cannot be made: {shown_file} is a file, not a folder ({cause}; the cache comes from {source}); move that file or set HF_HUB_CACHE to a folder\n"
            )
        }
        None => format!(
            "tensorfold pull: the model cache folder {shown_path} cannot be made ({cause}; the cache comes from {source})\n"
        ),
    }
}

/// Make `path` a folder, following symlinked parents and targets; on failure
/// return the exact `cacheFolder` diagnostic. Upstream's `hub.ensureDirPath`
/// is Rust's `create_dir_all`.
///
/// Upstream: `zig/src/cli/pull.zig:36  fn cacheFolder`.
///
/// # Errors
/// The formatted refusal text naming the folder, blocked file, error and
/// cache source.
pub fn ensure_cache_folder(auth: &Auth, path: &Path, source: &str) -> Result<(), String> {
    match std::fs::create_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e) => Err(cache_folder_message(auth, path, source, &cause_name(&e))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub;

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(tag: &str) -> TempRoot {
            let path = std::env::temp_dir().join(format!(
                "tf-pull-cache-dir-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempRoot(path)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// One pull's environment, cache root and refusal text: token init then
    /// cache folder creation, as `pull.runWithProgress` orders them.
    struct Case {
        root: PathBuf,
        env: EnvMap,
    }

    impl Case {
        fn init(root: &Path) -> Case {
            let mut env = EnvMap::new();
            env.insert("HF_ENDPOINT".into(), "http://127.0.0.1:1".into());
            env.insert("HOME".into(), root.to_string_lossy().into_owned());
            Case {
                root: root.to_path_buf(),
                env,
            }
        }

        fn path(&self, rel: &str) -> String {
            self.root.join(rel).to_string_lossy().into_owned()
        }

        /// Pull's pre-request refusals: a bad token file, else a blocked cache
        /// folder. `Ok(())` means both passed and a request would be next.
        fn refused(&self) -> Result<(), String> {
            let mut err = Vec::new();
            let auth = match Auth::init(Some(&self.env), &mut err) {
                Ok(Some(auth)) => auth,
                Ok(None) => return Err(String::from_utf8(err).unwrap()),
                Err(_) => return Err(String::from_utf8(err).unwrap()),
            };
            let root = hub::cache_dir_with(Some(&self.env), None);
            let source = cache_source(Some(&self.env), None);
            ensure_cache_folder(&auth, &root, source)
        }
    }

    fn expect_has(text: &str, part: &str) {
        assert!(text.contains(part), "missing {part:?} in: {text}");
    }

    /// Upstream: `pull_cache_dir_test.zig:42  test "pull names HOME's .cache when it is a plain file"`.
    #[test]
    fn pull_names_homes_cache_when_it_is_a_plain_file() {
        let tmp = TempRoot::new("home-cache");
        let c = Case::init(&tmp.0);
        std::fs::write(tmp.0.join(".cache"), "not a folder\n").unwrap();
        let text = c.refused().unwrap_err();
        expect_has(
            &text,
            &format!("{} is a file, not a folder", c.path(".cache")),
        );
        expect_has(&text, "HOME");
    }

    /// Upstream: `pull_cache_dir_test.zig:57  test "pull names the default hub folder when it is a plain file, and says HOME chose it"`.
    #[test]
    fn pull_names_the_default_hub_folder_when_it_is_a_plain_file_and_says_home_chose_it() {
        let tmp = TempRoot::new("default-hub");
        let c = Case::init(&tmp.0);
        std::fs::create_dir_all(tmp.0.join(".cache/huggingface")).unwrap();
        std::fs::write(tmp.0.join(".cache/huggingface/hub"), "").unwrap();
        // spelled as hub.cacheDir joins it: one separator throughout, as the diagnostic prints it on every system
        let hub_path = format!(
            "{}{}.cache{}huggingface{}hub",
            c.root.to_string_lossy(),
            std::path::MAIN_SEPARATOR,
            std::path::MAIN_SEPARATOR,
            std::path::MAIN_SEPARATOR
        );
        let text = c.refused().unwrap_err();
        expect_has(
            &text,
            &format!(
                "the model cache folder {hub_path} cannot be made: {hub_path} is a file, not a folder"
            ),
        );
        expect_has(&text, "the cache comes from HOME");
    }

    /// Upstream: `pull_cache_dir_test.zig:75  test "pull names a file inside HF_HUB_CACHE and says HF_HUB_CACHE chose it"`.
    #[test]
    fn pull_names_a_file_inside_hf_hub_cache_and_says_hf_hub_cache_chose_it() {
        let tmp = TempRoot::new("hub-cache");
        let mut c = Case::init(&tmp.0);
        std::fs::write(tmp.0.join("plain"), "").unwrap();
        let hub = c.path("plain/hub");
        c.env.insert("HF_HUB_CACHE".into(), hub);
        let text = c.refused().unwrap_err();
        expect_has(
            &text,
            &format!("{} is a file, not a folder", c.path("plain")),
        );
        expect_has(&text, "the cache comes from HF_HUB_CACHE");
    }

    /// Upstream: `pull_cache_dir_test.zig:91  test "pull names HF_HOME when it is a plain file, from the token path it reads first"`.
    #[test]
    fn pull_names_hf_home_when_it_is_a_plain_file_from_the_token_path_it_reads_first() {
        let tmp = TempRoot::new("hf-home");
        let mut c = Case::init(&tmp.0);
        std::fs::write(tmp.0.join("hf-home"), "").unwrap();
        let hf_home = c.path("hf-home");
        c.env.insert("HF_HOME".into(), hf_home);
        let text = c.refused().unwrap_err();
        expect_has(
            &text,
            &format!("{} is a file, not a folder", c.path("hf-home")),
        );
        // Windows opens a path through a file as not found, which the token read takes as no token: the cache refuses next
        let origin = if cfg!(windows) {
            "the cache comes from HF_HOME"
        } else {
            "the path comes from HF_HOME"
        };
        expect_has(&text, origin);
    }

    /// Upstream: `pull_cache_dir_test.zig:109  test "blockedBy finds the first plain file on a path, and nothing on a clear or missing one"`.
    #[test]
    fn blocked_by_finds_the_first_plain_file_on_a_path_and_nothing_on_a_clear_or_missing_one() {
        let tmp = TempRoot::new("blocked-by");
        let c = Case::init(&tmp.0);
        std::fs::create_dir_all(tmp.0.join("a/b")).unwrap();
        std::fs::write(tmp.0.join("a/b/f"), "").unwrap();
        assert_eq!(
            blocked_by(Path::new(&c.path("a/b/f/g/h"))),
            Some(PathBuf::from(c.path("a/b/f")))
        );
        assert_eq!(blocked_by(Path::new(&c.path("a/b"))), None);
        assert_eq!(blocked_by(Path::new(&c.path("a/missing/x"))), None);
    }

    /// Port-added: the cache source follows cacheDir's precedence, including an
    /// explicit override, and a credential-bearing path is withheld.
    #[test]
    fn cache_source_precedence_and_withheld_diagnostics() {
        let mut env = EnvMap::new();
        env.insert("HF_HUB_CACHE".into(), "/hub".into());
        env.insert("HF_HOME".into(), "/home".into());
        assert_eq!(cache_source(Some(&env), None), "HF_HUB_CACHE");
        assert_eq!(
            cache_source(Some(&env), Some("/given")),
            "the cache folder given to this command"
        );
        env.remove("HF_HUB_CACHE");
        assert_eq!(cache_source(Some(&env), None), "HF_HOME");
        env.remove("HF_HOME");
        assert_eq!(
            cache_source(Some(&env), None),
            "HOME (the default ~/.cache/huggingface/hub)"
        );
        assert_eq!(cache_source(None, None), cache_source(Some(&env), None));

        let tmp = TempRoot::new("withheld");
        let secret = "hf_secret_cache_token_12345";
        let file = tmp.0.join(secret);
        std::fs::write(&file, "not a folder").unwrap();
        let auth = Auth {
            bearer: Some(format!("Bearer {secret}")),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        };
        let msg = ensure_cache_folder(&auth, &file.join("child"), "HF_HOME").unwrap_err();
        assert!(msg.contains(WITHHELD), "{msg}");
        assert!(!msg.contains(secret), "{msg}");
        assert!(msg.contains("is a file, not a folder"), "{msg}");
        assert!(msg.contains("the cache comes from HF_HOME"), "{msg}");
    }
}
