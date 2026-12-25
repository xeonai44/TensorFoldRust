//! Crash-safe delta replay and base-file validation rejections.
//!
//! Port of `zig/src/living/memory/replay_test.zig` (303 lines).

use super::bank::Bank;
use super::bank_test::{taught_in, Mock, TempDir, FACT_IDS};
use super::journal::{self, DeltaOp};
use super::store::{self, MetaKV, TensorSpec};
use super::types::TeachChunkInput;
use super::Error;
use std::path::Path;

fn rewrite_base(dir: &str, replacement: Option<(&str, &str)>) {
    let path = Path::new(dir).join(store::FILE_NAME);
    let lf = store::read_file(path.to_str().unwrap()).unwrap();
    let meta: Vec<MetaKV<'_>> = lf
        .meta
        .iter()
        .filter(|(k, _)| k.as_str() != "data_crc32")
        .map(|(k, v)| MetaKV {
            key: k.as_str(),
            value: match replacement {
                Some((rk, rv)) if rk == k => rv,
                _ => v.as_str(),
            },
        })
        .collect();
    let tensors: Vec<TensorSpec<'_>> = lf
        .tensors
        .iter()
        .map(|(name, t)| TensorSpec {
            name: name.as_str(),
            dtype: t.dtype,
            shape: &t.shape[..t.rank as usize],
            bytes: &t.bytes,
        })
        .collect();
    store::write_file_atomic(path.to_str().unwrap(), &meta, &tensors).unwrap();
}

fn rewrite_unit(payload: &[u8], replacement: (&str, &str)) -> Vec<u8> {
    let lf = store::parse_owned_bytes(payload.to_vec()).unwrap();
    let meta: Vec<MetaKV<'_>> = lf
        .meta
        .iter()
        .filter(|(k, _)| k.as_str() != "data_crc32")
        .map(|(k, v)| MetaKV {
            key: k.as_str(),
            value: if k == replacement.0 { replacement.1 } else { v.as_str() },
        })
        .collect();
    let tensors: Vec<TensorSpec<'_>> = lf
        .tensors
        .iter()
        .map(|(name, t)| TensorSpec {
            name: name.as_str(),
            dtype: t.dtype,
            shape: &t.shape[..t.rank as usize],
            bytes: &t.bytes,
        })
        .collect();
    store::serialize_to_bytes(&meta, &tensors).unwrap()
}

fn expect_load_error(dir: &str, expected: Error) {
    let mut back = Bank::new(dir, Box::new(Mock::new()));
    assert_eq!(Err(expected), back.load_if_present());
}

fn saved_base(dir: &str) -> Bank {
    taught_in(dir, true)
}

fn isolated_add(dir: &str, b: &mut Bank) -> Vec<u8> {
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &FACT_IDS,
        gate_ids: &FACT_IDS,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.save().unwrap();
    let path = Path::new(dir).join(store::DELTA_FILE_NAME);
    let frames = journal::read_delta_frames(path.to_str().unwrap(), b.journal_gen).unwrap();
    assert_eq!(1, frames.len());
    let payload = frames[0].payload.clone();
    std::fs::remove_file(&path).unwrap();
    payload
}

fn append_add_then_valid(dir: &str, generation: u64, malformed: &[u8], valid: &[u8]) {
    let path = Path::new(dir).join(store::DELTA_FILE_NAME);
    let p = path.to_str().unwrap();
    journal::append_delta_frame(p, generation, DeltaOp::AddUnit, malformed).unwrap();
    journal::append_delta_frame(p, generation, DeltaOp::AddUnit, valid).unwrap();
}

fn malformed_add_case(unit_meta: Option<&str>, expected: Error) {
    let tmp = TempDir::new("replay-malformed");
    let mut b = saved_base(&tmp.path);
    let valid = isolated_add(&tmp.path, &mut b);
    let malformed = match unit_meta {
        Some(value) => {
            let meta = [MetaKV { key: "unit", value }];
            store::serialize_to_bytes(&meta, &[]).unwrap()
        }
        None => store::serialize_to_bytes(&[], &[]).unwrap(),
    };
    append_add_then_valid(&tmp.path, b.journal_gen, &malformed, &valid);
    expect_load_error(&tmp.path, expected);
}

#[test]
fn bank_replay_malformed_add_records_before_a_valid_add_are_not_skipped() {
    let semantic_meta = [MetaKV { key: "unit", value: "{" }];
    let semantic = store::serialize_to_bytes(&semantic_meta, &[]).unwrap();
    for malformed in [b"not a safetensors add".as_slice(), semantic.as_slice()] {
        let tmp = TempDir::new("replay-skip");
        let mut b = saved_base(&tmp.path);
        let valid = isolated_add(&tmp.path, &mut b);
        append_add_then_valid(&tmp.path, b.journal_gen, malformed, &valid);
        let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
        assert!(back.load_if_present().is_err());
    }
}

#[test]
fn bank_replay_add_metadata_and_unit_failures_propagate_ahead_of_a_valid_frame() {
    malformed_add_case(None, Error::MissingMetadata);
    malformed_add_case(Some("{}"), Error::BadLivingWeights);
}

#[test]
fn bank_replay_every_tombstone_has_exactly_its_serialized_payload_size() {
    let cases: [(DeltaOp, usize); 6] = [
        (DeltaOp::ForgetParent, 3),
        (DeltaOp::ForgetParent, 5),
        (DeltaOp::ReinforceParent, 0),
        (DeltaOp::ReinforceParent, 8),
        (DeltaOp::SupersedeParent, 7),
        (DeltaOp::SupersedeParent, 9),
    ];
    for (op, len) in cases {
        let tmp = TempDir::new("replay-tombstone");
        let b = saved_base(&tmp.path);
        let path = Path::new(&tmp.path).join(store::DELTA_FILE_NAME);
        let payload = [0u8; 9];
        journal::append_delta_frame(
            path.to_str().unwrap(),
            b.journal_gen,
            op,
            &payload[..len],
        )
        .unwrap();
        expect_load_error(&tmp.path, Error::BadDeltaFrame);
    }
}

#[test]
fn bank_load_counters_are_present_range_checked_and_never_advanced_past_their_domain() {
    let replacements = [
        ("next_uid", "4294967296"),
        ("next_epoch", "not-an-epoch"),
        (
            "units",
            "[{\"uid\":4294967295,\"pid\":7,\"tok\":5,\"nl\":0,\"nbl\":0,\"ns\":0,\"rk\":0,\"cv\":false,\"sm\":true,\"st\":false,\"dg\":false,\"nsemb\":0,\"ep\":1,\"sup\":0,\"rf\":1}]",
        ),
        (
            "units",
            "[{\"uid\":1,\"pid\":7,\"tok\":5,\"nl\":0,\"nbl\":0,\"ns\":0,\"rk\":0,\"cv\":false,\"sm\":true,\"st\":false,\"dg\":false,\"nsemb\":0,\"ep\":18446744073709551615,\"sup\":0,\"rf\":1}]",
        ),
    ];
    for (key, value) in replacements {
        let tmp = TempDir::new("replay-counters");
        let _b = saved_base(&tmp.path);
        rewrite_base(&tmp.path, Some((key, value)));
        expect_load_error(&tmp.path, Error::BadLivingWeights);
    }
}

#[test]
fn bank_replay_maximum_unit_and_epoch_values_cannot_wrap_the_next_counters() {
    let cases = [(u32::MAX, 2u64), (2u32, u64::MAX)];
    for (uid, epoch) in cases {
        let tmp = TempDir::new("replay-wrap");
        let mut b = saved_base(&tmp.path);
        let valid = isolated_add(&tmp.path, &mut b);
        let unit_json = format!(
            "{{\"uid\":{uid},\"pid\":8,\"tok\":5,\"nl\":0,\"nbl\":0,\"ns\":0,\"rk\":0,\"cv\":false,\"sm\":true,\"st\":false,\"dg\":false,\"nsemb\":0,\"ep\":{epoch},\"sup\":0,\"rf\":1}}"
        );
        let malformed = rewrite_unit(&valid, ("unit", &unit_json));
        append_add_then_valid(&tmp.path, b.journal_gen, &malformed, &valid);
        expect_load_error(&tmp.path, Error::BadLivingWeights);
    }
}

#[test]
fn bank_teach_exhausted_unit_and_epoch_counters_fail_before_compilation() {
    let tmp = TempDir::new("replay-exhausted");
    let mut b = taught_in(&tmp.path, false);
    let input = TeachChunkInput {
        parent_id: 8,
        body_ids: &FACT_IDS,
        gate_ids: &FACT_IDS,
        is_small_fact: true,
        ..TeachChunkInput::default()
    };
    let count = b.units.len();
    b.next_unit_id = u32::MAX;
    assert_eq!(Err(Error::UnitIdExhausted), b.teach_chunk(input));
    b.next_unit_id = 2;
    b.next_epoch = u64::MAX;
    assert_eq!(Err(Error::EpochExhausted), b.teach_chunk(input));
    assert_eq!(count, b.units.len());
}

#[test]
fn bank_load_prefix_metadata_matches_saved_ids_before_state_allocation() {
    let tmp = TempDir::new("replay-prefix");
    let original = saved_base(&tmp.path);
    let mut good = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(good.load_if_present().unwrap());
    assert_eq!(original.prefix_ids, good.prefix_ids);
    let op = original.prefix_state.as_ref().unwrap();
    let gp = good.prefix_state.as_ref().unwrap();
    for (want, got) in op.kv_k.iter().zip(gp.kv_k.iter()) {
        assert_eq!(want, got);
    }
    for (want, got) in op.kv_v.iter().zip(gp.kv_v.iter()) {
        assert_eq!(want, got);
    }
    for (want, got) in op.rec_state.iter().zip(gp.rec_state.iter()) {
        assert_eq!(want, got);
    }
    for (want, got) in op.rec_conv.iter().zip(gp.rec_conv.iter()) {
        assert_eq!(want, got);
    }
    rewrite_base(&tmp.path, Some(("prefix_len", "100000000")));
    let mut bad = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert_eq!(Err(Error::BadLivingWeights), bad.load_if_present());
}

#[test]
fn bank_load_whitener_sizes_obey_the_writer_limits() {
    let replacements = [
        ("lex_k", "17"),
        ("lex_cal", "561"),
        ("sem_k", "33"),
        ("sem_cal", "481"),
    ];
    for (key, value) in replacements {
        let tmp = TempDir::new("replay-whitener");
        let _b = saved_base(&tmp.path);
        rewrite_base(&tmp.path, Some((key, value)));
        expect_load_error(&tmp.path, Error::BadLivingWeights);
    }
}

#[test]
fn bank_load_unit_count_cannot_exceed_the_minimum_persisted_kv_payload() {
    let tmp = TempDir::new("replay-unit-count");
    let _b = saved_base(&tmp.path);
    let path = Path::new(&tmp.path).join(store::FILE_NAME);
    let lf = store::read_file(path.to_str().unwrap()).unwrap();
    let original = lf.get_meta("units").unwrap().to_string();
    let one = &original[1..original.len() - 1];
    let mut many = String::from("[");
    for i in 0..2048 {
        if i != 0 {
            many.push(',');
        }
        many.push_str(one);
    }
    many.push(']');
    rewrite_base(&tmp.path, Some(("units", &many)));
    expect_load_error(&tmp.path, Error::BadLivingWeights);
}
