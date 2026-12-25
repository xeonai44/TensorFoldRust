//! A saved bank is checked before use: its geometry, its data's CRC and its
//! files' owner-only modes.
//!
//! Port of the bank-level and safetensors-validation witnesses of
//! `zig/src/living/memory/validate_test.zig` (261 lines). The unit-metadata
//! and whitener-metadata witnesses already live in `unit_store.rs`'s tests.
//! Upstream's allocator-injected bridge overflow test has no counterpart here
//! (Rust's allocation is infallible).

use super::bank::Bank;
use super::bank_test::{taught_in, Mock, TempDir};
use super::store;
use super::types::TeachChunkInput;
use super::Error;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

#[test]
fn bank_validate_a_bank_written_for_another_geometry_of_the_same_sizes_is_refused_by_name() {
    let tmp = TempDir::new("validate-geometry");
    let _b = taught_in(&tmp.path, true);
    let mut other = Mock::new();
    other.arch.rope_theta = 1_000_000.0; // every tensor the same size, every stored K rotated for another model
    let mut b = Bank::new(&tmp.path, Box::new(other));
    assert_eq!(Err(Error::LivingWeightsArchMismatch), b.load_if_present());
    assert!(!b.has_units());
}

#[test]
fn bank_validate_a_flipped_byte_in_a_saved_tensor_is_refused_by_name_before_any_value_is_used() {
    let tmp = TempDir::new("validate-crc");
    let _b = taught_in(&tmp.path, true);
    let path = Path::new(&tmp.path).join(store::FILE_NAME);
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut len = [0u8; 8];
        f.read_exact(&mut len).unwrap();
        let data = 8 + u64::from_le_bytes(len);
        f.seek(SeekFrom::Start(data + 64)).unwrap();
        let mut byte = [0u8; 1];
        f.read_exact(&mut byte).unwrap();
        byte[0] ^= 0x10;
        f.seek(SeekFrom::Start(data + 64)).unwrap();
        f.write_all(&byte).unwrap();
    }
    let mut b = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert_eq!(Err(Error::LivingWeightsCorrupt), b.load_if_present());
}

#[test]
fn bank_validate_the_base_file_and_the_journal_are_created_readable_by_their_owner_alone() {
    if cfg!(windows) {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempDir::new("validate-modes");
        let mut b = taught_in(&tmp.path, true);
        let more = [40u32, 41, 42, 43];
        b.teach_chunk(TeachChunkInput {
            parent_id: 8,
            body_ids: &more,
            gate_ids: &more,
            is_small_fact: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
        b.save().unwrap(); // into the journal
        for name in [store::FILE_NAME, store::DELTA_FILE_NAME] {
            let meta = std::fs::metadata(Path::new(&tmp.path).join(name)).unwrap();
            assert_eq!(0o600, meta.permissions().mode() & 0o777);
        }
    }
}

#[test]
fn bank_validate_base_replacement_never_follows_a_pre_positioned_temporary_link() {
    if cfg!(windows) {
        return;
    }
    #[cfg(unix)]
    {
        let tmp = TempDir::new("validate-temp-link");
        let dir = Path::new(&tmp.path);
        let before = b"target must stay byte-for-byte unchanged";
        let target = dir.join("target.safetensors");
        std::fs::write(&target, before).unwrap();
        let link = dir.join(format!("{}.tmp", store::FILE_NAME));
        let _ = std::os::unix::fs::symlink(&target, &link);
        let path = dir.join(store::FILE_NAME);
        let _ = store::write_file_atomic(path.to_str().unwrap(), &[], &[]);
        assert_eq!(before.as_slice(), std::fs::read(&target).unwrap().as_slice());
    }
}

#[test]
fn bank_validate_an_oversized_sparse_base_is_refused_before_allocation() {
    let tmp = TempDir::new("validate-sparse");
    let path = Path::new(&tmp.path).join(store::FILE_NAME);
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .unwrap();
    file.set_len(8 * 1024 * 1024 * 1024 + 16).unwrap();
    drop(file);
    assert_eq!(
        Err(store::Error::BadSafetensors),
        store::read_file(path.to_str().unwrap()).map(|_| ())
    );
}

fn raw_safetensors(header: &str, data: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(8 + header.len() + data.len());
    raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(data);
    raw
}

fn expect_bad_safetensors(header: &str, data: &[u8]) {
    let raw = raw_safetensors(header, data);
    assert_eq!(
        Err(store::Error::BadSafetensors),
        store::parse_owned_bytes(raw).map(|_| ())
    );
}

#[test]
fn safetensors_validation_dtype_byte_products_and_copy_lengths_reject_overflow() {
    if std::mem::size_of::<usize>() != 8 {
        return;
    }
    expect_bad_safetensors(
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[4611686018427387904],\"data_offsets\":[0,0]}}",
        &[],
    );
    let raw = raw_safetensors(
        "{\"f\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]},\"b\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[0,0]}}",
        &[],
    );
    let lf = store::parse_owned_bytes(raw).unwrap();
    assert_eq!(
        Err(store::Error::BadTensorShape),
        lf.copy_f32("f", usize::MAX / 4 + 1).map(|_| ())
    );
    assert_eq!(
        Err(store::Error::BadTensorShape),
        lf.copy_bf16("b", usize::MAX / 2 + 1).map(|_| ())
    );
}

#[test]
fn safetensors_validation_tensor_ranges_reject_aliases_gaps_and_uncovered_bytes() {
    expect_bad_safetensors(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        &[0, 0, 0, 0],
    );
    expect_bad_safetensors(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}",
        &[0, 0, 0, 0, 0, 0, 0, 0],
    );
    expect_bad_safetensors(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}",
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    expect_bad_safetensors(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        &[0, 0, 0, 0, 0, 0, 0, 0],
    );
}

#[test]
fn safetensors_validation_unsorted_adjacent_and_zero_length_ranges_remain_valid() {
    let raw = raw_safetensors(
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[2,4]},\"z\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[4,4]},\"b\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}",
        &[10, 11, 20, 21],
    );
    let lf = store::parse_owned_bytes(raw).unwrap();
    assert_eq!(Some(&[20u8, 21][..]), lf.get_tensor("a").map(|t| t.bytes.as_slice()));
    assert_eq!(Some(&[10u8, 11][..]), lf.get_tensor("b").map(|t| t.bytes.as_slice()));
    assert_eq!(Some(0), lf.get_tensor("z").map(|t| t.bytes.len()));
}
