//! Regression tests for the checkpoint audit findings CKPT-1 to CKPT-3; each
//! fails without its fix.
//!
//! Port of `zig/src/core/audit_ckpt_regressions_test.zig` (206 lines, 6 walks).
//! Labelled adaptations: `std.testing.tmpDir` becomes a unique temp directory
//! guard; the detached matcher thread receives an owned `Config` clone and name
//! instead of borrowing page-allocated Zig memory.

#![cfg(test)]

use crate::checkpoint_identity;
use crate::dfloat11_config::{self, Config, Error as Dfloat11Error};
use crate::torch_pth::{Archive, Error as PthError};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// A temporary directory removed on drop (`std.testing.tmpDir`).
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-ckpt-audit-{}-{}-{tag}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A minimal one-tensor safetensors file (`writeMinimalSafetensors`).
fn write_minimal_safetensors(dir: &Path, sub_path: &str, payload: &[u8]) {
    let hdr = format!(
        "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        payload.len(),
        payload.len()
    );
    let mut buf = Vec::new();
    buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(payload);
    std::fs::write(dir.join(sub_path), buf).expect("write safetensors");
}

/// Upstream `:25` "CKPT-1: checkpoint_identity enumerates unindexed numbered
/// model-*.safetensors shards".
#[test]
fn ckpt_1_checkpoint_identity_enumerates_unindexed_numbered_shards() {
    let tmp = TempDir::new("ckpt1-numbered");
    let dir = tmp.path();
    std::fs::write(dir.join("config.json"), "{\"model_type\":\"llama\"}").unwrap();
    write_minimal_safetensors(dir, "model-00001-of-00002.safetensors", b"AAAA");
    write_minimal_safetensors(dir, "model-00002-of-00002.safetensors", b"BBBB");

    let names = checkpoint_identity::shard_names(dir).expect("shard names");
    assert_eq!(2, names.len());
    assert_eq!("model-00001-of-00002.safetensors", names[0]);
    assert_eq!("model-00002-of-00002.safetensors", names[1]);

    let id1 = checkpoint_identity::identity(dir).expect("first identity");
    // Changing only the second numbered shard must change the checkpoint identity!
    write_minimal_safetensors(dir, "model-00002-of-00002.safetensors", b"BBBBCCCC");
    let id2 = checkpoint_identity::identity(dir).expect("second identity");
    assert_ne!(id1, id2);
}

/// Upstream `:50` "CKPT-1: a model.safetensors beside other model*.safetensors
/// files stays the one file, as before".
#[test]
fn ckpt_1_model_safetensors_beside_other_model_files_stays_the_one_file() {
    let tmp = TempDir::new("ckpt1-single");
    let dir = tmp.path();
    std::fs::write(dir.join("config.json"), "{\"model_type\":\"llama\"}").unwrap();
    write_minimal_safetensors(dir, "model.safetensors", b"AAAA");
    write_minimal_safetensors(dir, "model.fp16.safetensors", b"BBBB");
    write_minimal_safetensors(dir, "model-00001-of-00001.safetensors", b"CCCC");

    let names = checkpoint_identity::shard_names(dir).expect("shard names");
    assert_eq!(1, names.len());
    assert_eq!("model.safetensors", names[0]);
}

/// Upstream `:67` "CKPT-1: without model.safetensors or an index, only the
/// numbered shards are read, not other model*.safetensors".
#[test]
fn ckpt_1_without_single_model_only_numbered_shards_are_read() {
    let tmp = TempDir::new("ckpt1-only-numbered");
    let dir = tmp.path();
    std::fs::write(dir.join("config.json"), "{\"model_type\":\"llama\"}").unwrap();
    for name in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.fp16.safetensors",
        "model-x-of-2.safetensors",
    ] {
        write_minimal_safetensors(dir, name, b"AAAA");
    }

    let names = checkpoint_identity::shard_names(dir).expect("shard names");
    assert_eq!(2, names.len());
    assert_eq!("model-00002-of-00002.safetensors", names[1]);
}

/// `name` against `cfg` on its own thread; `None` when it is still matching
/// after two seconds (exponential time).
fn match_within(cfg: &Config, name: &str) -> Option<bool> {
    let cfg = cfg.clone();
    let name = name.to_string();
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let found = matches!(cfg.group(&name), Ok(Some(_)));
        let _ = tx.send(found);
    });
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(found) => {
            handle.join().expect("matcher thread");
            Some(found)
        }
        // the slow match keeps running on its own clone; dropping the handle
        // detaches it
        Err(_) => None,
    }
}

/// Upstream `:112` "CKPT-2: DFloat11 matching takes polynomial time on 24
/// \d+ atoms against 80 digits".
#[test]
fn ckpt_2_dfloat11_matching_takes_polynomial_time_on_24_atoms_against_80_digits() {
    let pattern = format!("a{}x", "\\d+".repeat(24));
    let mut dict = serde_json::Map::new();
    dict.insert(pattern, serde_json::json!(["w"]));
    let root = serde_json::json!({
        "dfloat11_config": {
            "bytes_per_thread": 8,
            "pattern_dict": serde_json::Value::Object(dict),
            "threads_per_block": [512],
            "version": "0.2.0"
        }
    });
    let cfg_json = serde_json::to_string(&root).expect("serialize config");
    let parsed: Config = dfloat11_config::parse(&cfg_json)
        .expect("parse config")
        .expect("dfloat11_config present");

    let evil = format!("a{}y", "1".repeat(80));
    let found = match_within(&parsed, &evil).expect("matcher too slow");
    assert!(!found);
    let good = format!("a{}x", "1".repeat(40));
    assert!(matches!(parsed.group(&good), Ok(Some(_))));
}

/// Upstream `:130` "CKPT-2: a name of any length matches; a pattern past 2048
/// bytes is refused by name, not silently unmatched".
#[test]
fn ckpt_2_any_name_length_matches_but_a_pattern_past_2048_bytes_is_refused() {
    let cfg_json = r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"x\\d+y":["w"]},"threads_per_block":[512],"version":"0.2.0"}}"#;
    let cfg = dfloat11_config::parse(cfg_json)
        .expect("parse config")
        .expect("dfloat11_config present");

    let mut long = vec![b'7'; 3000];
    long[0] = b'x';
    let last = long.len() - 1;
    long[last] = b'y';
    let long = std::str::from_utf8(&long).expect("digits");
    assert!(matches!(cfg.group(long), Ok(Some(_))));

    let big = "a".repeat(2049); // one byte past the longest pattern a config may hold
    let mut dict = serde_json::Map::new();
    dict.insert(big, serde_json::json!(["w"]));
    let root = serde_json::json!({
        "dfloat11_config": {
            "bytes_per_thread": 8,
            "pattern_dict": serde_json::Value::Object(dict),
            "threads_per_block": [512],
            "version": "0.2.0"
        }
    });
    let text = serde_json::to_string(&root).expect("serialize config");
    assert_eq!(
        dfloat11_config::parse(&text),
        Err(Dfloat11Error::UnsupportedDfloat11Pattern)
    );
}

/// The stored ZIP around one `archive/data.pkl` entry (upstream `:170`-`:204`).
fn bomb_zip(pkl: &[u8]) -> Vec<u8> {
    let entry_name = b"archive/data.pkl";
    let crc = crc32fast::hash(pkl);
    let len = u32::try_from(pkl.len()).expect("pickle fits u32");
    let mut zip = Vec::new();
    // Local file header
    zip.extend_from_slice(b"PK\x03\x04");
    zip.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    zip.extend_from_slice(&crc.to_le_bytes());
    zip.extend_from_slice(&len.to_le_bytes());
    zip.extend_from_slice(&len.to_le_bytes());
    zip.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&[0, 0]);
    zip.extend_from_slice(entry_name);
    zip.extend_from_slice(pkl);
    let cd_offset = u32::try_from(zip.len()).expect("offset fits u32");
    // Central directory header
    zip.extend_from_slice(b"PK\x01\x02");
    zip.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    zip.extend_from_slice(&crc.to_le_bytes());
    zip.extend_from_slice(&len.to_le_bytes());
    zip.extend_from_slice(&len.to_le_bytes());
    zip.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&[0; 16]);
    zip.extend_from_slice(entry_name);
    let cd_size = u32::try_from(zip.len()).expect("size fits u32") - cd_offset;
    // End of central directory
    zip.extend_from_slice(b"PK\x05\x06");
    zip.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 0]);
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&[0, 0]);
    zip
}

/// Upstream `:148` "CKPT-3: PyTorch pickle VM enforces container/opcode budget
/// on repeated EMPTY_DICT bomb".
#[test]
fn ckpt_3_pickle_vm_enforces_container_budget_on_repeated_empty_dict_bomb() {
    // Build a tiny hostile pickle: PROTO 2 + 70,000 EMPTY_DICT ('}') + STOP ('.').
    let mut pkl = vec![0x80, 0x02];
    pkl.extend(std::iter::repeat_n(b'}', 70_000));
    pkl.push(b'.');

    let zip = bomb_zip(&pkl);
    let tmp = TempDir::new("ckpt3-bomb");
    let path = tmp.path().join("bomb.pth");
    std::fs::write(&path, zip).expect("write bomb.pth");
    assert!(matches!(
        Archive::open(&path),
        Err(PthError::PickleBudgetExceeded)
    ));
}
