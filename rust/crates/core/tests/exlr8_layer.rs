//! The real Qwen4 index dimensions drive sparse synthetic files through the
//! production expert loader.
//!
//! Port of `zig/src/core/exlr8_layer_test.zig` (139 lines).

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use tensorfold_core::exlr8_codebooks::{Codebook, Trellis};
use tensorfold_core::exlr8_experts::Proj;
use tensorfold_core::exlr8_layer::{Error, Layer, Unit};
use tensorfold_core::exlr8_layer_fixture as fixture;
use tensorfold_core::exlr8_metadata::Store;
use tensorfold_core::exlr8_pack::Pack;
use tensorfold_core::exlr8_profiles::Document;

/// A fresh fixture directory under the system temp dir.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tf-exlr8-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The layer root as the loader takes it.
fn root(dir: &Path) -> &str {
    dir.to_str().unwrap()
}

/// The lowercase hex of the sha256 over the values' fp32 bits.
fn values_digest(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for v in values {
        hash.update(v.to_bits().to_le_bytes());
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Upstream: `exlr8_layer_test.zig:9  test "EXLR8 expert layers: Qwen4 hidden
/// 2048, width 512, 256 experts loads mul1 and pmcgx without GLM metadata"`.
#[test]
fn qwen_dimensions_load_mul1_and_pmcgx_without_glm_metadata() {
    for book in [Codebook::Mul1, Codebook::Pmcgx] {
        let dir = temp_dir(&format!("qwen-{}", book.name()));
        let t = Trellis::init(8, book).unwrap();
        fixture::layer(&dir, 2048, 512, 256, t).unwrap();
        let layer = Layer::open(root(&dir), 0).unwrap();
        assert_eq!(layer.shape.hidden, 2048);
        assert_eq!(layer.shape.intermediate, 512);
        assert_eq!(layer.shape.experts, 256);
        for e in 0..256 {
            for u in 0..4 {
                assert_eq!(layer.entry(e, Proj::Gate, u, 4).unwrap().len, 131072);
            }
        }
        let document = Document::parse(
            "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}",
        )
        .unwrap();
        match layer.selected(&document, 255, Proj::Down, 3).unwrap() {
            Unit::Trellis(half) => assert_eq!(half.book, book),
            Unit::Native(_) => panic!("a trellis unit"),
        }
        for p in [Proj::Gate, Proj::Up, Proj::Down] {
            let half = layer.half(0, p, 0, 4).unwrap();
            assert!(half.verify());
            let mut packed = Pack::init();
            let _ = packed.half(&half).unwrap();
            assert_eq!(half.block.len(), 16);
            assert_eq!(half.chan.len(), 128);
            assert_eq!(half.book, book);
            let t = half.spec().unwrap();
            let mut values = [0f32; 256];
            t.decode(&half.trellis[..t.tile_bytes()], &mut values, 16)
                .unwrap();
            let want = if book == Codebook::Mul1 {
                "e24c0798dc46e799"
            } else {
                "e407108ab19f224c"
            };
            assert_eq!(&values_digest(&values)[..16], want);
            assert!(layer.half(255, p, 3, 4).unwrap().verify());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Upstream: `exlr8_layer_test.zig:51  test "EXLR8 expert layers: half widths
/// and unrounded integer codebooks pass through the same unit reader"`.
#[test]
fn half_widths_and_unrounded_integer_codebooks_pass_through_the_same_unit_reader() {
    for h in [1u8, 3, 5, 7, 9, 11, 12] {
        let dir = temp_dir(&format!("widths-{h}"));
        let t = Trellis::init(h, Codebook::Pmul1xF16).unwrap();
        fixture::layer(&dir, 128, 128, 2, t).unwrap();
        let layer = Layer::open(root(&dir), 0).unwrap();
        match layer.unit(0, Proj::Up, 0, Store::Trellis(h)).unwrap() {
            Unit::Trellis(half) => {
                assert_eq!(half.spec().unwrap().halves, h);
                assert_eq!(half.book, Codebook::Pmul1xF16);
                assert!(half.verify());
            }
            Unit::Native(_) => panic!("a trellis unit"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Upstream: `exlr8_layer_test.zig:72  test "EXLR8 expert layers: first use
/// rejects a corrupt unit and an offset into another projection"`.
#[test]
fn first_use_rejects_a_corrupt_unit_and_an_offset_into_another_projection() {
    for wrong_projection in [false, true] {
        let dir = temp_dir(&format!("corrupt-{wrong_projection}"));
        fixture::layer(
            &dir,
            128,
            128,
            2,
            Trellis::init(8, Codebook::Pmcgx).unwrap(),
        )
        .unwrap();
        let root = root(&dir);
        let (position, next_projection) = {
            let layer = Layer::open(root, 0).unwrap();
            let entry = layer.entry(0, Proj::Gate, 0, 4).unwrap();
            let next = layer.entry(0, Proj::Up, 0, 4).unwrap().off;
            let pairs = layer.index.get("k4.index").unwrap();
            let position = if wrong_projection {
                pairs.data.as_ptr() as usize - layer.index.memory.as_ptr() as usize
            } else {
                entry.off
            };
            (position, next)
        };
        let path = if wrong_projection {
            dir.join("experts/exlr8-layer-000.index.safetensors")
        } else {
            dir.join("experts/exlr8-layer-000.k4.safetensors")
        };
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(position as u64)).unwrap();
        if wrong_projection {
            f.write_all(&(next_projection as u64).to_le_bytes())
                .unwrap();
        } else {
            f.write_all(&[0xff]).unwrap();
        }
        drop(f);
        let layer = Layer::open(root, 0).unwrap();
        let Err(err) = layer.half(0, Proj::Gate, 0, 4) else {
            panic!("a corrupt unit is refused");
        };
        if wrong_projection {
            assert_eq!(err, Error::BadExlr8Offset);
        } else {
            assert_eq!(err, Error::Exlr8ChecksumMismatch);
        }
        drop(layer);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Upstream: `exlr8_layer_test.zig:106  test "EXLR8 expert files: mixed ids
/// bind the full reader checksum and native stores ignore trellis padding"`.
#[test]
fn mixed_ids_bind_the_full_reader_checksum_and_native_stores_ignore_trellis_padding() {
    let dir = temp_dir("books");
    fixture::layer_books(
        &dir,
        128,
        128,
        2,
        Trellis::init(8, Codebook::Mcg).unwrap(),
        true,
    )
    .unwrap();
    let layer_root = root(&dir);
    let id_offset = {
        let layer = Layer::open(layer_root, 0).unwrap();
        assert_eq!(layer.half(0, Proj::Gate, 0, 4).unwrap().book, Codebook::Mcg);
        assert_eq!(
            layer.half(1, Proj::Down, 0, 4).unwrap().book,
            Codebook::Pmcgx
        );
        let selection = layer.selections[8][0][0].as_ref().unwrap();
        selection.ids.unwrap().as_ptr() as usize
            - layer.files[8].as_ref().unwrap().memory.as_ptr() as usize
    };
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join("experts/exlr8-layer-000.k4.safetensors"))
        .unwrap();
    f.seek(SeekFrom::Start(id_offset as u64)).unwrap();
    f.write_all(&[1]).unwrap();
    drop(f);
    let corrupt = Layer::open(layer_root, 0).unwrap();
    let Err(err) = corrupt.half(0, Proj::Gate, 0, 4) else {
        panic!("a corrupt codebook id is refused");
    };
    assert_eq!(err, Error::Exlr8ChecksumMismatch);
    drop(corrupt);
    for store in [Store::Mxfp4, Store::Fp8b32] {
        let native_dir = temp_dir(&format!("native-{}", store.name()));
        fixture::native(&native_dir, store).unwrap();
        let layer = Layer::open(root(&native_dir), 0).unwrap();
        assert!(layer.signs_in.is_empty());
        for p in [Proj::Gate, Proj::Up, Proj::Down] {
            match layer.unit(1, p, 0, store).unwrap() {
                Unit::Native(native) => assert!(native.verify()),
                Unit::Trellis(_) => panic!("a native unit"),
            }
        }
        std::fs::remove_dir_all(&native_dir).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
