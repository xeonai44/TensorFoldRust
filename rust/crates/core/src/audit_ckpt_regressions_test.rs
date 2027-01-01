//! Regression walks for the checkpoint audit findings CKPT-1 to CKPT-3.
//!
//! Port of `zig/src/core/audit_ckpt_regressions_test.zig` (206 lines, 6
//! walks). Each walk fails without its fix. Labelled adaptation: CKPT-2's
//! `matchWithin` spawns a thread with a two-second deadline because Zig's
//! backtracking matcher could run exponentially; the port's DP matcher is
//! O(atoms * name), so the same calls run directly.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::checkpoint_identity;
#[cfg(target_os = "macos")]
use crate::dfloat11_config;
use crate::torch_pth::{Archive, Error as TorchError};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let path = std::env::temp_dir().join(format!(
            "tf-audit-ckpt-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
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

/// Writes one minimal `U8` safetensors file with the given payload (`:7`).
fn write_minimal_safetensors(dir: &Path, name: &str, payload: &[u8]) {
    let hdr = format!(
        "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        payload.len(),
        payload.len()
    );
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.extend_from_slice(payload);
    std::fs::write(dir.join(name), bytes).expect("write safetensors");
}

fn put16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// One stored ZIP member around `data` (`torch.save` layout).
fn stored_zip(name: &[u8], data: &[u8]) -> Vec<u8> {
    let crc = crc32fast::hash(data);
    let mut out = Vec::new();
    let local = out.len() as u32;
    // Local file header.
    out.extend_from_slice(b"PK\x03\x04");
    for value in [20u16, 0, 0, 0, 0] {
        put16(&mut out, value);
    }
    for value in [crc, data.len() as u32, data.len() as u32] {
        put32(&mut out, value);
    }
    put16(&mut out, name.len() as u16);
    put16(&mut out, 0);
    out.extend_from_slice(name);
    out.extend_from_slice(data);
    let cd_offset = out.len() as u32;
    // Central directory header.
    out.extend_from_slice(b"PK\x01\x02");
    for value in [20u16, 20, 0, 0, 0, 0] {
        put16(&mut out, value);
    }
    for value in [crc, data.len() as u32, data.len() as u32] {
        put32(&mut out, value);
    }
    put16(&mut out, name.len() as u16);
    for value in [0u16, 0, 0, 0] {
        put16(&mut out, value);
    }
    put32(&mut out, 0);
    put32(&mut out, local);
    out.extend_from_slice(name);
    let cd_size = out.len() as u32 - cd_offset;
    // End of central directory.
    out.extend_from_slice(b"PK\x05\x06");
    for value in [0u16, 0, 1, 1] {
        put16(&mut out, value);
    }
    put32(&mut out, cd_size);
    put32(&mut out, cd_offset);
    put16(&mut out, 0);
    out
}

/// Mirrors `audit_ckpt_regressions_test.zig:27` CKPT-1: unindexed numbered
/// shards are enumerated in name order, and changing only the second shard
/// changes the checkpoint identity.
#[test]
fn ckpt_1_checkpoint_identity_enumerates_unindexed_numbered_model_shards() {
    let tmp = TempDir::new("ckpt1-shards");
    let dir = tmp.path();
    std::fs::write(dir.join("config.json"), "{\"model_type\":\"llama\"}").unwrap();
    write_minimal_safetensors(dir, "model-00001-of-00002.safetensors", b"AAAA");
    write_minimal_safetensors(dir, "model-00002-of-00002.safetensors", b"BBBB");
    let names = checkpoint_identity::shard_names(dir).expect("shard names");
    assert_eq!(names.len(), 2);
    assert_eq!(names[0], "model-00001-of-00002.safetensors");
    assert_eq!(names[1], "model-00002-of-00002.safetensors");
    let id1 = checkpoint_identity::identity(dir).expect("identity 1");
    write_minimal_safetensors(dir, "model-00002-of-00002.safetensors", b"BBBBCCCC");
    let id2 = checkpoint_identity::identity(dir).expect("identity 2");
    assert_ne!(id1, id2);
}

/// Mirrors `audit_ckpt_regressions_test.zig:49` CKPT-1: `model.safetensors`
/// beside other `model*.safetensors` files stays the one file.
#[test]
fn ckpt_1_a_model_safetensors_beside_other_model_files_stays_the_one_file() {
    let tmp = TempDir::new("ckpt1-single");
    let dir = tmp.path();
    std::fs::write(dir.join("config.json"), "{\"model_type\":\"llama\"}").unwrap();
    write_minimal_safetensors(dir, "model.safetensors", b"AAAA");
    write_minimal_safetensors(dir, "model.fp16.safetensors", b"BBBB");
    write_minimal_safetensors(dir, "model-00001-of-00001.safetensors", b"CCCC");
    let names = checkpoint_identity::shard_names(dir).expect("shard names");
    assert_eq!(names.len(), 1);
    assert_eq!(names[0], "model.safetensors");
}

/// Mirrors `audit_ckpt_regressions_test.zig:65` CKPT-1: without
/// `model.safetensors` or an index only the numbered shards are read.
#[test]
fn ckpt_1_without_single_file_or_index_only_numbered_shards_are_read() {
    let tmp = TempDir::new("ckpt1-numbered");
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
    assert_eq!(names.len(), 2);
    assert_eq!(names[1], "model-00002-of-00002.safetensors");
}

/// Mirrors `audit_ckpt_regressions_test.zig:145` CKPT-2: 24 `\d+` atoms
/// against 80 digits finish and do not match; a matching name is found.
#[cfg(target_os = "macos")]
#[test]
fn ckpt_2_dfloat11_matching_takes_polynomial_time_on_many_digit_runs() {
    let cfg_json = r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{
"a\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+x":["w"]
},"threads_per_block":[512],"version":"0.2.0"}}"#;
    let parsed = dfloat11_config::parse(cfg_json)
        .expect("parsed")
        .expect("present");
    let evil = "a11111111111111111111111111111111111111111111111111111111111111111111111111111111y";
    assert_eq!(parsed.group(evil), Ok(None));
    assert!(
        parsed
            .group("a1111111111111111111111111111111111111111x")
            .expect("grouped")
            .is_some()
    );
}

/// Mirrors `audit_ckpt_regressions_test.zig:162` CKPT-2: a name of any length
/// matches; a pattern past 2048 bytes is refused by name.
#[cfg(target_os = "macos")]
#[test]
fn ckpt_2_a_long_name_matches_and_a_pattern_past_2048_bytes_is_refused() {
    let cfg = dfloat11_config::parse(
        r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"x\\d+y":["w"]},"threads_per_block":[512],"version":"0.2.0"}}"#,
    )
    .expect("parsed")
    .expect("present");
    let mut long = vec![b'7'; 3000];
    long[0] = b'x';
    let last = long.len() - 1;
    long[last] = b'y';
    let long = std::str::from_utf8(&long).unwrap();
    assert!(cfg.group(long).expect("grouped").is_some());
    let big = "a".repeat(2049);
    let text = format!(
        "{{\"dfloat11_config\":{{\"bytes_per_thread\":8,\"pattern_dict\":{{\"{big}\":[\"w\"]}},\"threads_per_block\":[512],\"version\":\"0.2.0\"}}}}"
    );
    assert_eq!(
        dfloat11_config::parse(&text),
        Err(dfloat11_config::Error::UnsupportedDfloat11Pattern)
    );
}

/// Mirrors `audit_ckpt_regressions_test.zig:184` CKPT-3: the PyTorch pickle VM
/// enforces its container budget on a repeated `EMPTY_DICT` bomb.
#[test]
fn ckpt_3_pytorch_pickle_vm_enforces_container_budget_on_repeated_empty_dict_bomb() {
    let mut pickle = Vec::new();
    pickle.extend_from_slice(&[0x80, 0x02]);
    pickle.extend(std::iter::repeat_n(b'}', 70_000));
    pickle.push(b'.');
    let zip = stored_zip(b"archive/data.pkl", &pickle);
    let tmp = TempDir::new("ckpt3-bomb");
    let path = tmp.path().join("bomb.pth");
    std::fs::write(&path, zip).expect("write bomb");
    match Archive::open(&path) {
        Ok(_) => panic!("bomb accepted"),
        Err(error) => assert_eq!(error, TorchError::PickleBudgetExceeded),
    }
}
