//! Host walks of `zig/src/platform/rank_auth_test.zig` that need no socket
//! pair or live peer: the proof binding, the injected key-file setting and
//! the key-file/explanation rules.
//!
//! Labelled adaptations:
//! - `Secret.fromEnv` over the process environment becomes `from_env_value`
//!   over injected text, so no process environment is mutated.
//! - `auth.explain(error.OutOfMemory) == null` has no Rust counterpart
//!   (`AuthError` has no allocator-failure variant); every named refusal is
//!   still checked.
//! - The temporary key files use a unique temp directory with mode 0600 and a
//!   symlink, as upstream's `/tmp/tf-rank-auth-key-<pid>` files do.

use std::os::unix::fs::{PermissionsExt, symlink};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::rank_auth::{self, AuthError, MAKE_KEY, Purpose, Role, Secret};
use crate::rank_key;

static SERIAL: AtomicU64 = AtomicU64::new(0);

fn temp_slot(tag: &str) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let n = SERIAL.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("tf-rank-auth-key-{}-{n}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("key");
    let link = dir.join("key.link");
    (dir, path, link)
}

fn plant(path: &std::path::Path, bytes: &[u8]) {
    let _ = std::fs::remove_file(path);
    std::fs::write(path, bytes).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
}

/// Mirrors `rank_auth_test.zig:259` "rank auth: a proof binds the key, the
/// end, the link, the rank, the world and both nonces".
#[test]
fn a_proof_binds_key_end_link_rank_world_and_both_nonces() {
    let k = Secret::from_bytes(b"a shared rank secret for the tests")
        .unwrap()
        .key;
    let other = Secret::from_bytes(b"b shared rank secret for the tests")
        .unwrap()
        .key;
    let a = rank_key::nonce().unwrap();
    let b = rank_key::nonce().unwrap();
    let p = rank_auth::proof(&k, Role::Connector, Purpose::Flashnext, 1, 2, &a, &b);
    assert!(rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Connector, Purpose::Flashnext, 1, 2, &a, &b)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&other, Role::Connector, Purpose::Flashnext, 1, 2, &a, &b)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(
            &Secret::NONE.key,
            Role::Connector,
            Purpose::Flashnext,
            1,
            2,
            &a,
            &b
        )
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Acceptor, Purpose::Flashnext, 1, 2, &a, &b)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Connector, Purpose::Rocm, 1, 2, &a, &b)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Connector, Purpose::Flashnext, 2, 2, &a, &b)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Connector, Purpose::Flashnext, 1, 3, &a, &b)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Connector, Purpose::Flashnext, 1, 2, &b, &a)
    ));
    assert!(!rank_key::same(
        &p,
        &rank_auth::proof(&k, Role::Connector, Purpose::Flashnext, 1, 2, &a, &a)
    ));
}

/// Mirrors `rank_auth_test.zig:276` "rank auth: the key comes from the file
/// the setting names, and no setting means no key" over injected setting text.
#[test]
fn key_comes_from_named_file_and_no_setting_means_no_key() {
    assert!(!Secret::from_env_value(None).unwrap().keyed);
    for blank in [Some(""), Some(" \t")] {
        assert!(!Secret::from_env_value(blank).unwrap().keyed, "{blank:?}");
    }
    // a control character: refused before any file is opened
    assert_eq!(
        Secret::from_env_value(Some("/nonexistent/rank\nsecret")).err(),
        Some(AuthError::SecretUnreadable)
    );
    assert_eq!(
        Secret::from_env_value(Some("/nonexistent/rank-secret")).err(),
        Some(AuthError::SecretUnreadable)
    );
    assert!(rank_auth::explain(&AuthError::SecretUnreadable).is_some());
}

/// Mirrors `rank_auth_test.zig:324` "rank auth: a missing, different or short
/// key names serve --rank-secret and a command that makes a key" over the
/// pure-host refusals and key-file reads (no socket pair).
#[test]
fn missing_different_or_short_key_names_rank_secret_and_key_command() {
    for e in [
        AuthError::RankAuthKeyRequired,
        AuthError::RankAuthWrongKey,
        AuthError::RankAuthPeerHasKey,
        AuthError::RankAuthPeerHasNoKey,
    ] {
        let text = rank_auth::explain(&e).unwrap();
        assert!(text.contains("serve --rank-secret FILE"), "{text}");
        assert!(text.contains(MAKE_KEY), "{text}");
    }
    let (dir, path, link) = temp_slot("short");
    let short = [b'k'; 31];
    plant(&path, &short);
    assert_eq!(
        Secret::from_file(path.to_str().unwrap()).err(),
        Some(AuthError::SecretTooShort)
    );
    let why = rank_auth::explain(&AuthError::SecretTooShort).unwrap();
    assert!(why.contains("fewer than 32 bytes"), "{why}");
    assert!(why.contains(MAKE_KEY), "{why}");
    // 32 bytes, read through a symbolic link as a Kubernetes or secret-manager
    // mount gives it: the same key
    let long = [b'k'; 32];
    plant(&path, &long);
    let _ = std::fs::remove_file(&link);
    symlink(&path, &link).unwrap();
    let through = Secret::from_file(link.to_str().unwrap()).unwrap();
    assert!(through.keyed);
    assert_eq!(
        through.key,
        Secret::from_file(path.to_str().unwrap()).unwrap().key
    );
    let _ = std::fs::remove_dir_all(&dir);
}
