//! Security regressions for checkpoint index reads and Living Weights
//! edits: malformed or escaping indexes are refused before any write and
//! atomic writes never follow a predictable temporary symlink.
//!
//! Port of `zig/src/core/checkpoint_security_test.zig` (197 lines, 8 walks).
//! Labelled adaptations: `std.testing.tmpDir` becomes a unique temp directory
//! guard; `edit.create` maps to `shard_edit::create` with `shard_edit::New`;
//! the final walk calls `atomic_file::replace` directly, which is what
//! `originals_files.zig:110 writeWhole` delegates to
//! (`platform/atomic_file.zig:66 replace`).

#![cfg(test)]

use crate::atomic_file;
use crate::checkpoint::{self, Checkpoint, OpenError};
use crate::shard_edit::{self, New, Replacement, ShardEditError};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use tensorfold_safetensors::DType;

/// A temporary directory removed on drop (`std.testing.tmpDir`).
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-ckpt-sec-{}-{}-{tag}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn list(dir: &Path) -> Result<Vec<PathBuf>, OpenError> {
    checkpoint::shard_files(dir)
}

fn write_index(dir: &Path, weight_map: &str) {
    fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{weight_map}}}"),
    )
    .expect("write index");
}

fn replacement<'a>(name: &'a str, bytes: &'a [u8], drop: &'a [&'a str]) -> Replacement<'a> {
    Replacement {
        name,
        dtype: DType::U8,
        shape: &[4],
        bytes,
        drop,
    }
}

/// Upstream `:15` "security: malformed checkpoint indexes return an error
/// without trapping".
#[test]
fn malformed_checkpoint_indexes_return_an_error_without_trapping() {
    let tmp = TempDir::new("malformed-index");
    let dir = tmp.path();
    for json in [
        "[]",
        "null",
        "{}",
        "{\"weight_map\":[]}",
        "{\"weight_map\":null}",
        "{\"weight_map\":{\"a\":42}}",
        "{\"weight_map\":{\"a\":null}}",
    ] {
        fs::write(dir.join("model.safetensors.index.json"), json).unwrap();
        assert!(
            matches!(list(dir), Err(OpenError::BadIndex)),
            "expected BadIndex for {json}"
        );
    }
}

/// Upstream `:35` "security: checkpoint shard names cannot escape their model
/// folder".
#[test]
fn checkpoint_shard_names_cannot_escape_their_model_folder() {
    let tmp = TempDir::new("escaping-names");
    let dir = tmp.path();
    for name in [
        "../outside.safetensors",
        "/tmp/outside.safetensors",
        "sub/../outside.safetensors",
        "..\\outside.safetensors",
        "C:\\outside.safetensors",
        "C:outside.safetensors",
        "model.safetensors\u{0}extra",
        "",
        ".",
        "..",
    ] {
        let json = serde_json::json!({ "weight_map": { "a": name } }).to_string();
        fs::write(dir.join("model.safetensors.index.json"), json).unwrap();
        assert!(
            matches!(list(dir), Err(OpenError::BadIndex)),
            "expected BadIndex for {name:?}"
        );
    }
}

/// Upstream `:55` "security: a checkpoint shard may sit in a folder inside its
/// model folder".
#[test]
fn a_checkpoint_shard_may_sit_in_a_folder_inside_its_model_folder() {
    let tmp = TempDir::new("inside-folder");
    let dir = tmp.path();
    fs::create_dir_all(dir.join("sub")).unwrap();
    let shard = dir.join("sub").join("model.safetensors");
    shard_edit::create(
        &shard,
        &[],
        &[New {
            name: "a",
            dtype: DType::U8,
            shape: &[4],
            bytes: b"here",
        }],
    )
    .unwrap();
    write_index(dir, "{\"a\":\"sub/model.safetensors\"}");
    let files = list(dir).unwrap();
    assert_eq!(1, files.len());
    let expected = dir.join("sub").join("model.safetensors");
    assert_eq!(expected, files[0]);
    let model = Checkpoint::open(dir).unwrap();
    assert_eq!(b"here", model.get("a").unwrap().data);
}

/// Upstream `:76` "security: an unreadable checkpoint index is not silently
/// ignored".
#[test]
fn an_unreadable_checkpoint_index_is_not_silently_ignored() {
    let tmp = TempDir::new("unreadable-index");
    let dir = tmp.path();
    fs::write(dir.join("model.safetensors"), "unused").unwrap();
    fs::create_dir_all(dir.join("model.safetensors.index.json")).unwrap();
    assert!(list(dir).is_err());
}

/// Upstream `:89` "security: a checkpoint index cannot redirect Living Weights
/// into another folder".
#[test]
fn a_checkpoint_index_cannot_redirect_living_weights_into_another_folder() {
    let tmp = TempDir::new("redirect-victim");
    let root = tmp.path();
    fs::create_dir_all(root.join("model")).unwrap();
    let dir = root.join("model");
    let victim = root.join("victim.safetensors");
    shard_edit::create(
        &victim,
        &[],
        &[New {
            name: "a.weight",
            dtype: DType::U8,
            shape: &[4],
            bytes: b"safe",
        }],
    )
    .unwrap();
    let before = fs::read(&victim).unwrap();
    write_index(&dir, "{\"a.weight\":\"../victim.safetensors\"}");
    let changed = shard_edit::overwrite(&dir, &[replacement("a.weight", b"evil", &[])]);
    assert!(matches!(changed, Err(ShardEditError::BadIndex)));
    let after = fs::read(&victim).unwrap();
    assert_eq!(before, after);
}

/// Upstream `:111` "security: Living Weights refuse an index with a shard in a
/// folder before writing to it".
#[test]
fn living_weights_refuse_an_index_with_a_shard_in_a_folder_before_writing_to_it() {
    let tmp = TempDir::new("folder-shard-edit");
    let dir = tmp.path();
    fs::create_dir_all(dir.join("sub")).unwrap();
    let shard = dir.join("sub").join("model.safetensors");
    shard_edit::create(
        &shard,
        &[],
        &[New {
            name: "a.weight",
            dtype: DType::U8,
            shape: &[4],
            bytes: b"safe",
        }],
    )
    .unwrap();
    let before = fs::read(&shard).unwrap();
    write_index(dir, "{\"a.weight\":\"sub/model.safetensors\"}");
    let evil = [replacement("a.weight", b"evil", &[])];
    assert!(matches!(
        shard_edit::overwrite(dir, &evil),
        Err(ShardEditError::BadIndex)
    ));
    assert!(matches!(
        shard_edit::grow(dir, &evil),
        Err(ShardEditError::BadIndex)
    ));
    assert!(matches!(
        shard_edit::bake(dir, &evil),
        Err(ShardEditError::BadIndex)
    ));
    let after = fs::read(&shard).unwrap();
    assert_eq!(before, after);
}

/// Upstream `:135` "security: Living Weights keep to the model folder's own
/// shards, so a linked folder cannot redirect them".
#[cfg(unix)]
#[test]
fn living_weights_keep_to_the_model_folders_own_shards_so_a_linked_folder_cannot_redirect_them() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new("linked-folder");
    let root = tmp.path();
    fs::create_dir_all(root.join("model")).unwrap();
    fs::create_dir_all(root.join("outside")).unwrap();
    let dir = root.join("model");
    let victim = root.join("outside").join("victim.safetensors");
    shard_edit::create(
        &victim,
        &[],
        &[New {
            name: "a.weight",
            dtype: DType::U8,
            shape: &[4],
            bytes: b"safe",
        }],
    )
    .unwrap();
    let before = fs::read(&victim).unwrap();
    symlink("../outside", dir.join("sub")).unwrap();
    write_index(&dir, "{\"a.weight\":\"sub/victim.safetensors\"}");
    let changed = shard_edit::overwrite(&dir, &[replacement("a.weight", b"evil", &[])]);
    let after = fs::read(&victim).unwrap();
    assert_eq!(before, after);
    assert!(matches!(changed, Err(ShardEditError::BadIndex)));
}

/// Upstream `:161` "security: shard and snapshot atomic writes cannot follow
/// preexisting temporary symlinks".
#[cfg(unix)]
#[test]
fn shard_and_snapshot_atomic_writes_cannot_follow_preexisting_temporary_symlinks() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new("tmp-symlink");
    let dir = tmp.path();
    fs::write(dir.join("outside"), "preserve unrelated content").unwrap();
    fs::write(dir.join("config.json"), "{}").unwrap();
    symlink("outside", dir.join("config.json.tmp")).unwrap();
    shard_edit::set_config(dir, &[("learned", 1)]).unwrap();
    assert_eq!(
        "preserve unrelated content",
        fs::read_to_string(dir.join("outside")).unwrap()
    );
    assert_eq!(Some(1), shard_edit::config_int(dir, "learned").unwrap());
    let target = dir.join("snapshot.json");
    symlink("outside", dir.join("snapshot.json.tmp")).unwrap();
    // Upstream: originals.writeWhole(a, target, "snapshot") ->
    // platform.atomic_file.replace(a, target, &.{bytes}).
    atomic_file::replace(&target, &[b"snapshot"]).unwrap();
    assert_eq!(
        "preserve unrelated content",
        fs::read_to_string(dir.join("outside")).unwrap()
    );
    assert_eq!(
        "snapshot",
        fs::read_to_string(dir.join("snapshot.json")).unwrap()
    );
}
