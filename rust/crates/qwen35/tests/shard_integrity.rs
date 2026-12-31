//! Host walks of `zig/src/families/qwen3_5/weights/shard_integrity_test.zig`.
//!
//! The upstream file's two walks are mirrored over synthetic safetensors files:
//! releasing an uploaded layer keeps both the heap/mapped copy's bytes and the
//! next layer's, and a malformed header refuses through `Shard::open` while
//! unsupported layouts stay out of the index.
//!
//! Labelled adaptations:
//! - Upstream's `no_mmap` loop builds a `std.Io.Threaded` with
//!   `disable_memory_mapping`; the Rust shard only has its `memmap2` mapped
//!   path, so the single mapped pass is exercised (releasing pages keeps the
//!   bytes on every platform; Linux `madvise` is unported as `shard.rs:70`
//!   documents).
//! - `TempDir` uses a per-process counter instead of `std.testing.tmpDir`.
//! - Upstream's `expectError` becomes `matches!` on the safetensors error since
//!   `Error` is not `From`-comparable by value in the assertion helper.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::quant::aggregate;
use tensorfold_qwen35::shard::Shard;
use tensorfold_qwen35::table::Table;
use tensorfold_safetensors::Error as SafetensorsError;

const LAYER0: &str = "language_model.model.layers.0.";
const LAYER1: &str = "language_model.model.layers.1.";

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-shard-integrity-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }

    fn path(&self) -> PathBuf {
        self.0.join("model.safetensors")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_image(dir: &TempDir, json: &str, payload: usize) {
    let mut bytes = Vec::with_capacity(8 + json.len() + payload);
    bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(json.as_bytes());
    bytes.resize(8 + json.len() + payload, 0);
    std::fs::write(dir.path(), bytes).expect("write safetensors");
}

/// Mirrors `shard_integrity_test.zig:9  test "Qwen shard integrity: releasing an uploaded layer keeps a heap copy's bytes and the next layer's"`.
#[test]
fn releasing_an_uploaded_layer_keeps_a_heap_copys_bytes_and_the_next_layers() {
    let tmp = TempDir::new();
    // layer 0's 5000 bytes end mid-page and layer 1 starts on that page, as a
    // converted checkpoint packs them
    let n0 = 5000usize;
    let n1 = 1usize << 20;
    let header = format!(
        "{{\"{LAYER0}w\":{{\"dtype\":\"U8\",\"shape\":[5000],\"data_offsets\":[0,5000]}},\
         \"{LAYER1}w\":{{\"dtype\":\"U8\",\"shape\":[1048576],\"data_offsets\":[5000,1053576]}}}}"
    );
    let data: Vec<u8> = (0..n0 + n1)
        .map(|i| (i.wrapping_mul(31).wrapping_add(7)) as u8)
        .collect();
    let mut bytes = Vec::with_capacity(8 + header.len() + data.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(tmp.path(), bytes).expect("write safetensors");
    let path = tmp.path().to_str().expect("utf8 path").to_owned();
    let table = Table::open(&[path], "", aggregate::Config::Bf16(())).expect("table open");
    let first = table.get(&format!("{LAYER0}w")).expect("layer 0");
    assert_eq!(first.data, &data[..n0]);
    // the HIP loader's order: layer 0 uploaded, its pages released
    // (`Checkpoint::release(0)`), then layer 1 read
    table.release(LAYER0);
    assert_eq!(
        table.get(&format!("{LAYER1}w")).expect("layer 1").data,
        &data[n0..]
    );
    assert_eq!(
        table
            .get(&format!("{LAYER0}w"))
            .expect("layer 0 again")
            .data,
        &data[..n0]
    );
}

/// Mirrors `shard_integrity_test.zig:44  test "Qwen shard integrity: a malformed header refuses through Shard.open, unsupported layouts stay left out"`.
#[test]
fn a_malformed_header_refuses_through_shard_open_and_unsupported_layouts_stay_left_out() {
    let tmp = TempDir::new();
    let path = tmp.path();
    let cases: [(&str, usize, SafetensorsError); 8] = [
        ("[]", 0, SafetensorsError::BadSafetensors),
        ("{\"x\":0}", 0, SafetensorsError::BadSafetensors),
        ("{\"x\":{\"dtype\":4}}", 0, SafetensorsError::BadSafetensors),
        (
            "{\"x\":{\"dtype\":\"BF16\",\"shape\":[-1],\"data_offsets\":[0,0]}}",
            0,
            SafetensorsError::BadSafetensors,
        ),
        (
            "{\"x\":{\"dtype\":\"F32\",\"shape\":[9223372036854775807,4],\"data_offsets\":[0,0]}}",
            0,
            SafetensorsError::BadSafetensors,
        ),
        (
            "{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0]}}",
            1,
            SafetensorsError::BadSafetensors,
        ),
        (
            "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
            3,
            SafetensorsError::BadSafetensors,
        ),
        (
            "{\"x\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\
             \"y\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}}",
            3,
            SafetensorsError::OverlappingTensors,
        ),
    ];
    for (json, payload, want) in cases {
        write_image(&tmp, json, payload);
        match Shard::open(&path) {
            Err(err) => assert_eq!(err, want, "header {json}"),
            Ok(_) => panic!("malformed header accepted: {json}"),
        }
    }
    // an unnamed dtype is left out before its shape is read, as before; a rank
    // past five likewise
    write_image(
        &tmp,
        "{\"q9\":{\"dtype\":\"Q9\",\"shape\":\"none\"},\
         \"p\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,1],\"data_offsets\":[0,1]},\
         \"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}",
        2,
    );
    let shard = Shard::open(&path).expect("shard open");
    assert_eq!(shard.names.len(), 1);
    assert_eq!(shard.get("a").expect("a").data.len(), 2);
}
