//! A model argument as a checkpoint directory: a path, or a Hugging Face
//! repo id already in the local cache.
//!
//! Port of `zig/src/server/hub.zig` (237 lines). The port takes the
//! environment as a map rather than Zig's `Environ.Map`, and resolves paths
//! with `std::path`; no network access is performed (the native engine never
//! downloads a checkpoint).

use crate::gguf_refusal;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tensorfold_core::checkpoint_names::revision_ok;

/// ``owner/name`` with Hugging Face's allowed characters.
///
/// Upstream: `hub.zig:5  pub fn isRepoId`.
pub fn is_repo_id(text: &str) -> bool {
    let Some(slash) = text.find('/') else {
        return false;
    };
    if text.rfind('/') != Some(slash) {
        return false;
    }
    for part in [&text[..slash], &text[slash + 1..]] {
        if part.is_empty() || part.len() > 96 {
            return false;
        }
        if !part
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'-' | b'_' | b'.'))
        {
            return false;
        }
    }
    true
}

/// Whether `path` is an existing directory.
///
/// Upstream: `hub.zig:16  pub fn isDir`.
pub fn is_dir(path: &str) -> bool {
    Path::new(path).is_dir()
}

/// A 40-hex git sha, the only text a cached ref may name.
///
/// Upstream: `hub.zig:23  fn hexSha`.
fn hex_sha(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|ch| ch.is_ascii_hexdigit())
}

/// A small cache file's contents, or none when absent, unreadable or past
/// 256 bytes.
///
/// Upstream: `hub.zig:30  fn readSmall`.
fn read_small(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 256 {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() > 256 {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// The checkpoint config's presence as `checkpoint_config.optional` checks
/// it: a regular `config.json` within the 64 MiB read bound. The core helper
/// is compiled on macOS only, so the same bounded test lives here for every
/// host; a config.json directory (the upstream test's sha_c case) is absent.
///
/// Upstream: `checkpoint_config.zig:43  pub fn optional`.
fn has_config(dir: &Path) -> bool {
    let path = dir.join("config.json");
    match std::fs::metadata(&path) {
        Ok(meta) => meta.is_file() && meta.len() <= (64 << 20),
        Err(_) => false,
    }
}

/// The newest snapshot directory holding a config.json, for a cache with no
/// refs/main.
///
/// Upstream: `hub.zig:36  fn newestSnapshot`.
fn newest_snapshot(snapshots: &Path) -> Option<PathBuf> {
    let dir = std::fs::read_dir(snapshots).ok()?;
    let mut newest: Option<PathBuf> = None;
    let mut newest_mtime: Option<u128> = None;
    for entry in dir.flatten() {
        let kind = match entry.file_type() {
            Ok(k) => k,
            Err(_) => continue,
        };
        if !kind.is_dir() {
            continue;
        }
        let snapshot = snapshots.join(entry.file_name());
        if !has_config(&snapshot) {
            continue;
        }
        let mtime = std::fs::metadata(&snapshot)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        if newest_mtime.is_none_or(|prev| mtime > prev) {
            newest_mtime = Some(mtime);
            newest = Some(snapshot);
        }
    }
    newest
}

fn env_get<'a>(env: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name).map(String::as_str)
}

fn hub_cache(env: &HashMap<String, String>, home: &str) -> PathBuf {
    if let Some(hub) = env_get(env, "HF_HUB_CACHE") {
        return PathBuf::from(hub);
    }
    if let Some(h) = env_get(env, "HF_HOME") {
        return Path::new(h).join("hub");
    }
    Path::new(home).join(".cache").join("huggingface").join("hub")
}

/// The checkpoint directory for ``model``, or none with ``problem`` set (no
/// downloads: the cache must hold it). An absent environment map means no
/// variables (HOME falls back to the empty path, as upstream's empty home).
///
/// Upstream: `hub.zig:61  pub fn resolve`.
pub fn resolve(
    env: Option<&HashMap<String, String>>,
    model: &str,
    problem: &mut String,
) -> Option<PathBuf> {
    let home = env
        .and_then(|e| env_get(e, "HOME").or_else(|| env_get(e, "USERPROFILE")))
        .unwrap_or("");
    let expanded: PathBuf = if let Some(rest) = model.strip_prefix("~/") {
        Path::new(home).join(rest)
    } else {
        PathBuf::from(model)
    };
    let expanded_text = expanded.to_string_lossy().into_owned();
    if expanded.is_dir() {
        return Some(expanded);
    }
    if let Some(why) = gguf_refusal::for_path(&expanded_text) {
        *problem = why.to_string();
        return None;
    }
    let (id, wanted) = match model.find('@') {
        Some(i) => (&model[..i], Some(&model[i + 1..])),
        None => (model, None),
    };
    let revision_ok = wanted.is_none_or(revision_ok);
    if !is_repo_id(id) || !revision_ok {
        *problem = format!(
            "{model} is neither a directory nor a Hugging Face repo id (owner/name[@revision])"
        );
        return None;
    }
    let hub = hub_cache(env.unwrap_or(&HashMap::new()), home);
    let slash = id.find('/').expect("repo id checked");
    let repo = format!("models--{}--{}", &id[..slash], &id[slash + 1..]);
    let snapshots = hub.join(&repo).join("snapshots");
    if let Some(w) = wanted {
        if !hex_sha(w) {
            if let Some(text) = read_small(&hub.join(&repo).join("refs").join(w)) {
                let rev = text.trim_matches(|c| c == ' ' || c == '\r' || c == '\n');
                if hex_sha(rev) {
                    let snapshot = snapshots.join(rev);
                    if snapshot.is_dir() {
                        return Some(snapshot);
                    }
                }
            }
        }
        let snapshot = snapshots.join(w);
        if snapshot.is_dir() {
            return Some(snapshot);
        }
        *problem = format!(
            "{id}@{w} is not in the Hugging Face cache; the native engine does not download: run tensorfold pull {id}@{w} first"
        );
        return None;
    }
    let ref_path = hub.join(&repo).join("refs").join("main");
    let ref_text = match read_small(&ref_path) {
        Some(text) => text,
        None => match newest_snapshot(&snapshots) {
            Some(snapshot) => return Some(snapshot),
            None => {
                *problem = format!(
                    "{id} is not in the Hugging Face cache; the native engine does not download: run tensorfold pull {id} first"
                );
                return None;
            }
        },
    };
    let rev = ref_text.trim_matches(|c| c == ' ' || c == '\r' || c == '\n');
    // The ref names the snapshot dir: only a 40-hex git sha is ever joined
    // into a cache path.
    if !hex_sha(rev) {
        *problem = format!(
            "{id}'s cached ref does not name a revision; run tensorfold pull {id}"
        );
        return None;
    }
    let snapshot = snapshots.join(rev);
    if !snapshot.is_dir() {
        *problem = format!("{id}'s cached snapshot is missing; run tensorfold pull {id}");
        return None;
    }
    Some(snapshot)
}

/// The name a server answers to: --name, else the repo's or directory's last
/// part.
///
/// Upstream: `hub.zig:138  pub fn servedName`.
pub fn served_name(name: &str, model: &str, dir: &str) -> String {
    if !name.is_empty() {
        return name.to_string();
    }
    // A model that resolved as itself is a directory: keep its name whole,
    // '@' included.
    let model_trim = model.trim_end_matches('/');
    let dir_trim = dir.trim_end_matches('/');
    let local = model_trim == dir_trim;
    let bare = if local {
        model
    } else if let Some(i) = model.find('@') {
        &model[..i]
    } else {
        model
    };
    let source = if is_repo_id(bare) {
        bare.trim_end_matches('/')
    } else {
        dir.trim_end_matches('/')
    };
    source
        .rsplit('/')
        .next()
        .unwrap_or(source)
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-hub-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn env_with(root: &Path) -> HashMap<String, String> {
        let mut env = HashMap::new();
        env.insert("HF_HUB_CACHE".into(), root.to_string_lossy().into_owned());
        env
    }

    /// Upstream: `hub.zig:143  test "repo ids"`.
    #[test]
    fn repo_ids() {
        assert!(is_repo_id("TensorFold/Qwen3.8-27B-MLX-4bit"));
        assert!(!is_repo_id("/models/x") && !is_repo_id("a/b/c") && !is_repo_id("plain"));
        assert_eq!(served_name("", "/models/x/", "/models/x/"), "x");
        assert_eq!(served_name("", "models/x@7b", "models/x@7b"), "x@7b");
        assert_eq!(
            served_name("", "Org/Repo@snap2", "/h/models--Org--Repo/snapshots/abc"),
            "Repo"
        );
    }

    /// Upstream: `hub.zig:155  test "hub revisions: server rejects invalid
    /// revisions and accepts named refs"`.
    #[test]
    fn hub_revisions_server_rejects_invalid_revisions_and_accepts_named_refs() {
        let root = temp_root("named");
        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        std::fs::create_dir_all(root.join("models--Org--Repo/snapshots").join(sha)).unwrap();
        std::fs::create_dir_all(root.join("models--Org--Repo/refs")).unwrap();
        std::fs::write(
            root.join("models--Org--Repo/refs/release-1.2_3"),
            format!("{sha}\n"),
        )
        .unwrap();
        let env = env_with(&root);
        let mut problem = String::new();
        for revision in ["", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a..b", "a@b"] {
            let model = format!("Org/Repo@{revision}");
            assert!(
                resolve(Some(&env), &model, &mut problem).is_none(),
                "{revision}"
            );
            assert!(problem.contains("repo id"), "{revision}: {problem}");
        }
        let named = resolve(Some(&env), "Org/Repo@release-1.2_3", &mut problem).unwrap();
        assert_eq!(
            named,
            root.join("models--Org--Repo").join("snapshots").join(sha)
        );
        let named_text = named.to_string_lossy().into_owned();
        assert_eq!(
            served_name("", "Org/Repo@release-1.2_3", &named_text),
            "Repo"
        );
        assert_eq!(resolve(Some(&env), &named_text, &mut problem), Some(named));
        std::fs::create_dir_all(root.join("models/x@7b")).unwrap();
        let local = root.join("models/x@7b");
        let local_text = local.to_string_lossy().into_owned();
        assert_eq!(resolve(Some(&env), &local_text, &mut problem), Some(local));
        assert_eq!(served_name("", &local_text, &local_text), "x@7b");
        let _ = std::fs::remove_dir_all(&root);
    }

    fn check_pinned_snapshot(present: bool) {
        let root = temp_root("pinned");
        let sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        if present {
            std::fs::create_dir_all(root.join("models--Org--Repo/snapshots").join(sha_a)).unwrap();
        }
        let snap_b = root.join("models--Org--Repo/snapshots").join(sha_b);
        std::fs::create_dir_all(&snap_b).unwrap();
        std::fs::write(snap_b.join("config.json"), "{}").unwrap();
        std::fs::create_dir_all(root.join("models--Org--Repo/refs")).unwrap();
        std::fs::write(
            root.join("models--Org--Repo/refs").join(sha_a),
            format!("{sha_b}\n"),
        )
        .unwrap();
        let env = env_with(&root);
        let mut problem = String::new();
        let model = format!("Org/Repo@{sha_a}");
        let pinned = resolve(Some(&env), &model, &mut problem);
        if present {
            let pinned = pinned.expect("pinned snapshot");
            assert_eq!(
                pinned,
                root.join("models--Org--Repo").join("snapshots").join(sha_a)
            );
            assert_eq!(
                served_name("", &model, &pinned.to_string_lossy()),
                "Repo"
            );
        } else {
            assert!(pinned.is_none());
            assert!(problem.contains(&model), "{problem}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `hub.zig:205  test "hub revisions: a full SHA ignores a
    /// conflicting cached ref"`.
    #[test]
    fn hub_revisions_a_full_sha_ignores_a_conflicting_cached_ref() {
        check_pinned_snapshot(true);
    }

    /// Upstream: `hub.zig:209  test "hub revisions: a missing full SHA never
    /// falls back to another snapshot"`.
    #[test]
    fn hub_revisions_a_missing_full_sha_never_falls_back_to_another_snapshot() {
        check_pinned_snapshot(false);
    }

    /// Upstream: `hub.zig:213  test "resolve takes REPO@REVISION and the
    /// no-refs/main fallback"`.
    #[test]
    fn resolve_takes_repo_revision_and_the_no_refs_main_fallback() {
        let root = temp_root("fallback");
        let repo = root.join("models--Org--Repo");
        let sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let sha_c = "cccccccccccccccccccccccccccccccccccccccc";
        for sha in [sha_a, sha_b] {
            std::fs::create_dir_all(repo.join("snapshots").join(sha)).unwrap();
        }
        std::fs::write(repo.join("snapshots").join(sha_b).join("config.json"), "{}").unwrap();
        // The newest entry's config is a directory, not a readable file: the
        // fallback must skip it, as info does.
        std::fs::create_dir_all(repo.join("snapshots").join(sha_c).join("config.json")).unwrap();
        let env = env_with(&root);
        let mut problem = String::new();
        let newest = resolve(Some(&env), "Org/Repo", &mut problem).expect("newest snapshot");
        assert!(newest.to_string_lossy().ends_with(sha_b));
        let pinned = resolve(Some(&env), &format!("Org/Repo@{sha_a}"), &mut problem)
            .expect("pinned snapshot");
        assert!(pinned.to_string_lossy().ends_with(sha_a));
        let named = resolve(Some(&env), "Org/Repo@snap2", &mut problem);
        assert!(named.is_none());
        let bad = resolve(Some(&env), "Org/Repo@../etc", &mut problem);
        assert!(bad.is_none());
        let dot = resolve(Some(&env), "Org/Repo@.", &mut problem);
        assert!(dot.is_none() && problem.contains("repo id"), "{problem}");
        let refs = repo.join("refs");
        std::fs::create_dir_all(&refs).unwrap();
        std::fs::write(refs.join("main"), sha_a).unwrap();
        std::fs::write(refs.join("snap2"), sha_a).unwrap();
        let main_hit = resolve(Some(&env), "Org/Repo", &mut problem).expect("main ref");
        assert!(main_hit.to_string_lossy().ends_with(sha_a));
        let via_ref =
            resolve(Some(&env), "Org/Repo@snap2", &mut problem).expect("named ref");
        assert!(via_ref.to_string_lossy().ends_with(sha_a));
        let _ = std::fs::remove_dir_all(&root);
    }
}
