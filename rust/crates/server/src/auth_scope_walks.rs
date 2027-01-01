//! Mirrored host walks of the remaining three `zig/src/server/auth_scope_test.zig`
//! (249 lines, 10 walks) cases: key-file flags/environment/plain lines and
//! first-key precedence (`:167`), scopes following the file across reloads
//! with an invalid file closing every key (`:191`), and one key carrying one
//! scope set (`:219`).
//!
//! The other seven upstream walks are mirrored in `auth_scope.rs` tests
//! (`:35`, `:74`, `:108`, `:135`, `:148`, `:157`, `:245`).
//!
//! Adaptations: upstream's `KeyFile` temp dir and `fchmodat(0600)` become a
//! unique temp dir under `std::env::temp_dir` with Unix mode 0600; the global
//! SIGHUP `reload_requested` flag is replaced by waiting past the port's
//! one-second stat-stamp guard (so this test never steals another test's
//! forced reload), then rewriting the file before the next match.

#![cfg(unix)]

use crate::auth::Auth;
use crate::auth_scope::{FULL, Scopes};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SERIAL: AtomicU64 = AtomicU64::new(0);

fn inference() -> Scopes {
    Scopes {
        inference: true,
        ..Scopes::default()
    }
}

fn read_scope() -> Scopes {
    Scopes {
        read: true,
        ..Scopes::default()
    }
}

/// Upstream: `auth_scope_test.zig:13  const KeyFile` (mode 0600, temp file).
struct KeyFile {
    dir: PathBuf,
    path: PathBuf,
}

impl KeyFile {
    fn new(content: &str) -> KeyFile {
        let id = SERIAL.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tf-auth-scope-walks-{}-{}-{}",
            std::process::id(),
            id,
            crate::clock::now_ns()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("keys");
        let file = KeyFile { dir, path };
        file.write(content);
        file
    }

    fn write(&self, content: &str) {
        std::fs::write(&self.path, content).expect("write keys");
        std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o600))
            .expect("chmod 600");
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for KeyFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Wait past `auth::Auth`'s one-second stat-stamp guard so the next match
/// rereads the rewritten file without setting the process-global SIGHUP flag.
fn past_stat_guard() {
    std::thread::sleep(Duration::from_millis(1100));
}

/// Mirrors `auth_scope_test.zig:167  test "auth scopes: flags, environment and plain file lines keep every route; the first configured key wins"`.
#[test]
fn flags_environment_and_plain_file_lines_keep_every_route_the_first_configured_key_wins() {
    let file = KeyFile::new("ops: file-secret\nplain-secret\nworker[inference]: app-secret\n");
    let store = Auth::init(
        &["cli-secret".into()],
        "env-secret",
        Some(file.path()),
        false,
    )
    .expect("key store");
    for key in ["cli-secret", "env-secret", "file-secret", "plain-secret"] {
        let (_, _, scopes) = store
            .match_identity(None, Some(key))
            .unwrap_or_else(|| panic!("{key} matches"));
        assert!(scopes.eql(FULL), "{key} keeps every route");
        let bearer = format!("Bearer {key}");
        let (_, _, scopes) = store
            .match_identity(Some(&bearer), None)
            .unwrap_or_else(|| panic!("{bearer} matches"));
        assert!(scopes.eql(FULL), "{key} via Bearer keeps every route");
    }
    let (label, _, _) = store
        .match_identity(None, Some("plain-secret"))
        .expect("plain line");
    assert_eq!(label, "file-2");
    let (label, _, scopes) = store
        .match_identity(Some("Bearer app-secret"), None)
        .expect("worker");
    assert_eq!(label, "worker");
    assert!(scopes.eql(inference()));
    let (label, _, scopes) = store
        .match_identity(Some("Bearer app-secret"), Some("cli-secret"))
        .expect("first configured key");
    assert_eq!(label, "cli-1");
    assert!(scopes.admin);
    let (label, _, _) = store
        .match_identity(Some("Bearer app-secret"), Some("unknown"))
        .expect("worker with an unknown second header");
    assert_eq!(label, "worker");
    assert!(
        store
            .match_identity(Some("Bearer unknown"), Some("also-unknown"))
            .is_none()
    );
    assert_eq!(
        store.match_(None, Some("file-secret")).as_deref(),
        Some("ops")
    );
}

/// Mirrors `auth_scope_test.zig:191  test "auth scopes: a key's scopes follow the file across reloads and an invalid file closes every key"`.
#[test]
fn a_keys_scopes_follow_the_file_across_reloads_an_invalid_file_closes_every_key() {
    let file = KeyFile::new("worker[inference]: app-secret\nmonitor[read]: read-secret\n");
    let store =
        Auth::init(&["cli-secret".into()], "", Some(file.path()), false).expect("key store");
    let first = store
        .match_identity(Some("Bearer app-secret"), None)
        .expect("worker");
    assert!(first.2.eql(inference()));
    assert!(
        store
            .match_identity(None, Some("read-secret"))
            .expect("monitor")
            .2
            .eql(read_scope())
    );

    past_stat_guard();
    file.write("worker[read]: app-secret\n");
    let (label, _, scopes) = store
        .match_identity(None, Some("app-secret"))
        .expect("reloaded worker");
    assert!(scopes.eql(read_scope()));
    assert_eq!(label, "worker");
    // A request keeps what it matched.
    assert!(first.2.eql(inference()));
    assert_eq!(first.0, "worker");

    past_stat_guard();
    file.write("worker[all]: app-secret\n");
    assert!(store.match_identity(None, Some("app-secret")).is_none());
    assert!(store.match_identity(None, Some("cli-secret")).is_none());

    past_stat_guard();
    file.write("worker[inference,read]: new-secret\n");
    let (_, _, scopes) = store
        .match_identity(None, Some("new-secret"))
        .expect("new secret");
    assert!(scopes.eql(Scopes {
        inference: true,
        read: true,
        admin: false,
    }));
    assert!(store.match_identity(None, Some("app-secret")).is_none());
    assert!(
        store
            .match_identity(None, Some("cli-secret"))
            .expect("static key stands")
            .2
            .admin
    );
}

/// Mirrors `auth_scope_test.zig:219  test "auth scopes: one key cannot carry two scope sets, so no full copy shadows a restricted line"`.
#[test]
fn one_key_cannot_carry_two_scope_sets_no_full_copy_shadows_a_restricted_line() {
    let file = KeyFile::new("one[inference]: same-secret\ntwo[read]: same-secret\n");
    let problem = Auth::init(&[], "", Some(file.path()), false)
        .err()
        .expect("different scopes refused");
    assert_eq!(problem, "the same API key cannot have different scopes");

    file.write("one[inference]: same-secret\nsame-secret\n");
    let problem = Auth::init(&[], "", Some(file.path()), false)
        .err()
        .expect("plain full copy refused");
    assert_eq!(problem, "the same API key cannot have different scopes");

    file.write("one[inference]: same-secret\n");
    assert!(Auth::init(&["same-secret".into()], "", Some(file.path()), false).is_err());
    assert!(Auth::init(&[], "same-secret", Some(file.path()), false).is_err());

    file.write(
        "one[inference]: same-secret\ntwo[inference]: same-secret\nops: other\nops-again: other\n",
    );
    let store = Auth::init(&[], "", Some(file.path()), false).expect("key store");
    let (label, _, scopes) = store
        .match_identity(None, Some("same-secret"))
        .expect("same secret");
    assert_eq!(label, "one");
    assert!(scopes.eql(inference()));
    assert_eq!(store.match_(None, Some("other")).as_deref(), Some("ops"));

    for text in ["x[read: key\n", "x[]: key\n", "bad label[read]: key\n"] {
        file.write(text);
        assert!(
            Auth::init(&[], "", Some(file.path()), false).is_err(),
            "{text:?} must be refused"
        );
    }
}
