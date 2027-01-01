//! Host-only cache-folder diagnostics and completion-ref publication.
//!
//! Port of the pure host surfaces of `zig/src/cli/hub.zig:66-90`
//! (`cacheSource`, `blockedBy`) and `zig/src/cli/pull.zig:28-46,243-268`
//! (`cacheFolder`, `revokeRefs`, `publishRefs`). The live pull driver in
//! `pull.rs` is untouched by this tranche (it is a concurrently reserved
//! file); this module carries the validation helpers and their mirrored walks.

use crate::hub;
use crate::pull_auth::{Auth, EnvMap};
use std::fs;
use std::io;
use std::path::Path;
use tensorfold_core::credential::WITHHELD;

/// The setting that chose `cache_dir_with`'s folder, in the same order.
///
/// Upstream: `hub.zig:66  pub fn cacheSource`.
#[must_use]
pub fn cache_source(env: Option<&EnvMap>, override_dir: Option<&str>) -> &'static str {
    if override_dir.is_some() {
        return "the cache folder given to this command";
    }
    let has = |name: &str| env.is_some_and(|m| m.contains_key(name));
    if has("HF_HUB_CACHE") {
        return "HF_HUB_CACHE";
    }
    if has("HF_HOME") {
        return "HF_HOME";
    }
    "HOME (the default ~/.cache/huggingface/hub)"
}

/// The first leading part of `path` that exists but is not a folder: why a
/// folder under it fails with NotDir. Stops at the first missing component.
///
/// Upstream: `hub.zig:74  pub fn blockedBy`.
#[must_use]
pub fn blocked_by(path: &str) -> Option<String> {
    let mut cur = std::path::PathBuf::new();
    for component in Path::new(path).components() {
        cur.push(component);
        match fs::metadata(&cur) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return Some(cur.to_string_lossy().into_owned());
                }
            }
            Err(_) => return None,
        }
    }
    None
}

/// The refusal printed when a cache folder cannot be made, naming the
/// blocking file, the error and the setting, with credentials withheld.
///
/// Upstream: `pull.zig:36  fn cacheFolder` / `pull.zig:40`.
#[must_use]
pub fn cache_folder_message(auth: &Auth, path: &str, source: &str, error: &str) -> String {
    let shown_path = if auth.reflects(path) { WITHHELD } else { path };
    match blocked_by(path) {
        Some(file) => {
            let shown_file = if auth.reflects(&file) {
                WITHHELD.to_string()
            } else {
                file
            };
            format!(
                "tensorfold pull: the model cache folder {shown_path} cannot be made: {shown_file} is a file, not a folder ({error}; the cache comes from {source}); move that file or set HF_HUB_CACHE to a folder"
            )
        }
        None => format!(
            "tensorfold pull: the model cache folder {shown_path} cannot be made ({error}; the cache comes from {source})"
        ),
    }
}

/// Makes `path`, following symlinked parents/targets, and returns the exact
/// refusal naming any blocking file, error and setting.
///
/// Upstream: `pull.zig:36  fn cacheFolder` (the `ensureDirPath` refusal set).
///
/// # Errors
/// The refusal text when the folder cannot be created.
pub fn ensure_cache_folder(auth: &Auth, path: &Path, source: &str) -> Result<(), String> {
    let display = path.to_string_lossy().into_owned();
    if blocked_by(&display).is_some() {
        return Err(cache_folder_message(auth, &display, source, "NotDir"));
    }
    match fs::create_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let name = match e.kind() {
                io::ErrorKind::NotADirectory => "NotDir",
                io::ErrorKind::PermissionDenied => "AccessDenied",
                io::ErrorKind::NotFound => "FileNotFound",
                _ => "NotDir",
            };
            Err(cache_folder_message(auth, &display, source, name))
        }
    }
}

/// Withdraws both refs aliases before repairing a shared snapshot, reading
/// them before any mutation.
///
/// Upstream: `pull.zig:243  pub fn revokeRefs`.
///
/// # Errors
/// `BadRevision` for a non-revisable name or non-sha, or the refs read/remove
/// I/O error.
pub fn revoke_refs(refs: &Path, revision: &str, sha: &str) -> io::Result<()> {
    if !hub::revision_ok(revision) || !hub::hex_sha(sha) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "BadRevision"));
    }
    let names = ["main", revision];
    let mut remove = [false; 2];
    for (i, name) in names.iter().enumerate() {
        if i == 1 && *name == "main" {
            continue;
        }
        let path = refs.join(name);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        remove[i] = text.trim_matches(|c| matches!(c, ' ' | '\r' | '\n')) == sha;
    }
    for (i, yes) in remove.iter().enumerate() {
        if *yes {
            fs::remove_file(refs.join(names[i]))?;
        }
    }
    Ok(())
}

/// Publishes the requested revision only after every snapshot file passed
/// the ordinary download checks.
///
/// Upstream: `pull.zig:261  pub fn publishRefs`.
///
/// # Errors
/// `BadRevision` or the refs write I/O error.
pub fn publish_refs(refs: &Path, revision: &str, sha: &str) -> io::Result<()> {
    if !hub::revision_ok(revision) || !hub::hex_sha(sha) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "BadRevision"));
    }
    fs::write(refs.join(revision), sha)?;
    if revision != "main" {
        fs::write(refs.join("main"), sha)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tf-pull-cache-{tag}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn env(pairs: &[(&str, &str)]) -> EnvMap {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn root_env(root: &Path) -> EnvMap {
        env(&[
            ("HF_ENDPOINT", "http://127.0.0.1:1"),
            ("HOME", &root.to_string_lossy()),
        ])
    }

    fn refused(_root: &Path, m: &EnvMap, override_dir: Option<&str>) -> String {
        let hub_path = hub::cache_dir_with(Some(m), override_dir);
        let source = cache_source(Some(m), override_dir);
        ensure_cache_folder(&Auth::default(), &hub_path, source).unwrap_err()
    }

    /// Upstream: `pull_cache_dir_test.zig:42  test "pull names HOME's .cache when it is a plain file"`.
    #[test]
    fn pull_names_homes_cache_when_it_is_a_plain_file() {
        let tmp = TempDir::new("home-cache");
        let m = root_env(&tmp.0);
        fs::write(tmp.0.join(".cache"), "not a folder\n").unwrap();
        let text = refused(&tmp.0, &m, None);
        assert!(
            text.contains(&format!(
                "{} is a file, not a folder",
                tmp.0.join(".cache").display()
            )),
            "{text}"
        );
        assert!(text.contains("HOME"), "{text}");
    }

    /// Upstream: `pull_cache_dir_test.zig:57  test "pull names the default hub folder when it is a plain file, and says HOME chose it"`.
    #[test]
    fn pull_names_the_default_hub_folder_when_it_is_a_plain_file_and_says_home_chose_it() {
        let tmp = TempDir::new("default-hub");
        let m = root_env(&tmp.0);
        fs::create_dir_all(tmp.0.join(".cache/huggingface")).unwrap();
        fs::write(tmp.0.join(".cache/huggingface/hub"), "").unwrap();
        let hub_path = tmp.0.join(".cache/huggingface/hub");
        let text = refused(&tmp.0, &m, None);
        assert!(
            text.contains(&format!(
                "the model cache folder {} cannot be made: {} is a file, not a folder",
                hub_path.display(),
                hub_path.display()
            )),
            "{text}"
        );
        assert!(text.contains("the cache comes from HOME"), "{text}");
    }

    /// Upstream: `pull_cache_dir_test.zig:75  test "pull names a file inside HF_HUB_CACHE and says HF_HUB_CACHE chose it"`.
    #[test]
    fn pull_names_a_file_inside_hf_hub_cache_and_says_hf_hub_cache_chose_it() {
        let tmp = TempDir::new("hub-cache");
        let mut m = root_env(&tmp.0);
        fs::write(tmp.0.join("plain"), "").unwrap();
        let hub_override = tmp.0.join("plain/hub");
        m.insert(
            "HF_HUB_CACHE".into(),
            hub_override.to_string_lossy().into_owned(),
        );
        let text = refused(&tmp.0, &m, None);
        assert!(
            text.contains(&format!(
                "{} is a file, not a folder",
                tmp.0.join("plain").display()
            )),
            "{text}"
        );
        assert!(text.contains("the cache comes from HF_HUB_CACHE"), "{text}");
    }

    /// Upstream: `pull_cache_dir_test.zig:91  test "pull names HF_HOME when it is a plain file, from the token path it reads first"`.
    #[test]
    fn pull_names_hf_home_when_it_is_a_plain_file_from_the_token_path_it_reads_first() {
        let tmp = TempDir::new("hf-home");
        let mut m = root_env(&tmp.0);
        fs::write(tmp.0.join("hf-home"), "").unwrap();
        m.insert(
            "HF_HOME".into(),
            tmp.0.join("hf-home").to_string_lossy().into_owned(),
        );
        let text = crate::pull_auth::token(Some(&m)).unwrap_err().0;
        assert!(
            text.contains(&format!(
                "{} is a file, not a folder",
                tmp.0.join("hf-home").display()
            )),
            "{text}"
        );
        if cfg!(not(target_os = "windows")) {
            assert!(text.contains("the path comes from HF_HOME"), "{text}");
        } else {
            let refused = refused(&tmp.0, &m, None);
            assert!(
                refused.contains("the cache comes from HF_HOME"),
                "{refused}"
            );
        }
    }

    /// Upstream: `pull_cache_dir_test.zig:109  test "blockedBy finds the first plain file on a path, and nothing on a clear or missing one"`.
    #[test]
    fn blocked_by_finds_the_first_plain_file_on_a_path_and_nothing_on_a_clear_or_missing_one() {
        let tmp = TempDir::new("blocked");
        fs::create_dir_all(tmp.0.join("a/b")).unwrap();
        fs::write(tmp.0.join("a/b/f"), "").unwrap();
        let leaf = tmp.0.join("a/b/f/g/h");
        assert_eq!(
            blocked_by(&leaf.to_string_lossy()),
            Some(tmp.0.join("a/b/f").to_string_lossy().into_owned())
        );
        assert_eq!(blocked_by(&tmp.0.join("a/b").to_string_lossy()), None);
        assert_eq!(
            blocked_by(&tmp.0.join("a/missing/x").to_string_lossy()),
            None
        );
    }

    /// Upstream: `pull_repair_test.zig:153  test "pull reports a blocked cache root with credential redaction instead of throwing NotDir"`.
    #[test]
    fn pull_reports_a_blocked_cache_root_with_credential_redaction_instead_of_throwing_notdir() {
        let tmp = TempDir::new("blocked-root");
        let secret = "hf_secret_dir_token_12345";
        let file_root = tmp.0.join(secret);
        fs::write(&file_root, "not a directory").unwrap();
        let auth = Auth {
            bearer: Some(format!("Bearer {secret}")),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        };
        let m = env(&[("HF_TOKEN", secret)]);
        let source = cache_source(Some(&m), None);
        let msg = ensure_cache_folder(&auth, &file_root, source).unwrap_err();
        assert!(msg.contains("NotDir"), "{msg}");
        assert!(msg.contains("[withheld]"), "{msg}");
        assert!(!msg.contains(secret), "{msg}");

        if cfg!(not(target_os = "windows")) {
            let dangling = tmp.0.join("dangling_root");
            std::os::unix::fs::symlink("missing_target", &dangling).unwrap();
            let msg2 = ensure_cache_folder(&auth, &dangling, source).unwrap_err();
            assert!(msg2.contains("NotDir"), "{msg2}");
        }
    }

    /// Upstream: `pull_repair_test.zig:221  test "pull reports a blocked repo directory cleanly instead of throwing NotDir"`.
    #[test]
    fn pull_reports_a_blocked_repo_directory_cleanly_instead_of_throwing_notdir() {
        let tmp = TempDir::new("blocked-repo");
        let repo = tmp.0.join("models--Org--Flash");
        fs::create_dir_all(&repo).unwrap();
        let blobs = repo.join("blobs");
        fs::write(&blobs, "not a directory").unwrap();
        let msg = ensure_cache_folder(&Auth::default(), &blobs, "HOME").unwrap_err();
        assert!(msg.contains("NotDir"), "{msg}");
        assert!(msg.contains("model cache folder"), "{msg}");
    }

    /// Upstream: `pull_repair_test.zig:13` / `:49` / `:83` ref publication and
    /// revocation parts, without the live pull loop (no network).
    #[test]
    fn revoke_refs_withdraws_completion_before_a_repair_and_republish_restores_it() {
        let tmp = TempDir::new("refs");
        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
        let other = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2";
        publish_refs(&tmp.0, "main", sha).unwrap();
        assert_eq!(fs::read_to_string(tmp.0.join("main")).unwrap(), sha);
        revoke_refs(&tmp.0, "main", sha).unwrap();
        assert!(!tmp.0.join("main").exists());
        publish_refs(&tmp.0, "main", sha).unwrap();
        publish_refs(&tmp.0, "release", other).unwrap();
        assert_eq!(fs::read_to_string(tmp.0.join("release")).unwrap(), other);
        assert_eq!(fs::read_to_string(tmp.0.join("main")).unwrap(), other);
        // a failing same-revision repair revokes both aliases, and a successful one republishes them
        revoke_refs(&tmp.0, "release", other).unwrap();
        assert!(!tmp.0.join("release").exists());
        assert!(!tmp.0.join("main").exists());
        publish_refs(&tmp.0, "release", other).unwrap();
        assert_eq!(fs::read_to_string(tmp.0.join("release")).unwrap(), other);
        assert_eq!(fs::read_to_string(tmp.0.join("main")).unwrap(), other);
        // a ref naming another revision is never removed
        fs::write(tmp.0.join("main"), sha).unwrap();
        revoke_refs(&tmp.0, "main", other).unwrap();
        assert_eq!(fs::read_to_string(tmp.0.join("main")).unwrap(), sha);
        // bad revision/sha refuse before touching anything
        for (rev, digest) in [("../main", sha), ("", sha), ("main", "short")] {
            assert_eq!(
                revoke_refs(&tmp.0, rev, digest).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                publish_refs(&tmp.0, rev, digest).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    /// Upstream: `pull_repair_test.zig:49` and `:83`: a ref that cannot be
    /// read leaves the snapshot/refs untouched and no directories are created.
    #[test]
    fn unreadable_ref_leaves_the_other_alias_untouched() {
        let tmp = TempDir::new("refs-read");
        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
        publish_refs(&tmp.0, "main", sha).unwrap();
        publish_refs(&tmp.0, "release", sha).unwrap();
        fs::remove_file(tmp.0.join("main")).unwrap();
        fs::create_dir(tmp.0.join("main")).unwrap();
        let err = revoke_refs(&tmp.0, "release", sha).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::IsADirectory);
        assert_eq!(fs::read_to_string(tmp.0.join("release")).unwrap(), sha);
    }
}
