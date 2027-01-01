//! Host-only boundary walks from `zig/src/families/deepseek_v41/boundary_test.zig`.
//!
//! Mirrors all eight device-free walks over the already-ported config,
//! pack and EXL3 layout host surfaces. The Zig file's arena/IO types map to
//! owned Rust types and positional reads; no production code changes.

use tensorfold_core::exl3_layout::{self, Split};

use crate::config::{Config, ConfigError};
use crate::pack::{Error as PackError, Info, Pack, Span};
use tensorfold_core::DType;

/// Mirrors `boundary_test.zig:5` "shared config requires checkpoint fields
/// rather than guessing".
#[test]
fn shared_config_requires_checkpoint_fields_rather_than_guessing() {
    assert_eq!(Config::parse("{}"), Err(ConfigError::MissingField));
}

/// Mirrors `boundary_test.zig:10` "shared config rejects zero divisor
/// before shape arithmetic".
#[test]
fn shared_config_rejects_zero_divisor_before_shape_arithmetic() {
    let c = Config {
        o_groups: 0,
        ..Config::default()
    };
    assert_eq!(c.validate(), Err(ConfigError::BadConfig));
}

/// Mirrors `boundary_test.zig:15` "shared config rejects huge numeric
/// integers without a float cast trap".
#[test]
fn shared_config_rejects_huge_numeric_integers_without_a_float_cast_trap() {
    assert_eq!(
        Config::parse(r#"{"hidden_size":1e100}"#),
        Err(ConfigError::BadConfig)
    );
}

/// Mirrors `boundary_test.zig:18` "failed shard admission publishes no
/// partial names or file owner".
#[test]
fn failed_shard_admission_publishes_no_partial_names_or_file_owner() {
    let mut p = Pack::new();
    let good = r#"{"a":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#;
    p.add_header("a.safetensors", good, 4).unwrap();
    let bad = r#"{"b":{"dtype":"I32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"I32","shape":[1],"data_offsets":[4,8]}}"#;
    assert_eq!(
        p.add_header("bad.safetensors", bad, 8),
        Err(PackError::DuplicateTensor)
    );
    assert_eq!(p.files.len(), 1);
    assert!(!p.has("b"));
}

/// Mirrors `boundary_test.zig:28` "EXL3 shape and rank admission rejects
/// narrowing and zero world".
#[test]
fn exl3_shape_and_rank_admission_rejects_narrowing_and_zero_world() {
    assert_eq!(
        exl3_layout::Group::from_shape(&[u32::MAX as usize, 8, 16]),
        Err(exl3_layout::Error::BadTrellis)
    );
    let g = exl3_layout::Group::from_shape(&[8, 8, 16]).unwrap();
    assert_eq!(
        g.part(Split::Row, 0, 0),
        Err(exl3_layout::Error::SplitNotOnBlocks)
    );
}

/// Mirrors `boundary_test.zig:36` "markers are one scalar int32 codebook
/// selector".
#[test]
fn markers_are_one_scalar_int32_codebook_selector() {
    let mut p = Pack::new();
    p.add_header(
        "bad",
        r#"{"x.mul1":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#,
        4,
    )
    .unwrap();
    assert_eq!(p.marker("x"), Err(PackError::BadMarker));
    let mut both = Pack::new();
    both.add_header(
        "both",
        r#"{"x.mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]},"x.mcg":{"dtype":"I32","shape":[],"data_offsets":[4,8]}}"#,
        8,
    )
    .unwrap();
    assert_eq!(both.marker("x"), Err(PackError::BadMarker));
}

/// Mirrors `boundary_test.zig:47` "span byte multiplication rejects
/// overflow before IO".
#[test]
fn span_byte_multiplication_rejects_overflow_before_io() {
    let p = Pack::new();
    let info = Info {
        file: 0,
        dtype: DType::I32,
        rank: 0,
        shape: [1; 5],
        start: 0,
        nbytes: 4,
    };
    let span = Span {
        offset: 0,
        len: u64::MAX,
        stride: 0,
        count: 2,
    };
    assert_eq!(p.read(info, span, &mut []), Err(PackError::BadSpan));
}

/// Mirrors `boundary_test.zig:54` "index names are safe basenames and an
/// invalid entry publishes no map".
#[test]
fn index_names_are_safe_basenames_and_an_invalid_entry_publishes_no_map() {
    let mut p = Pack::new();
    assert_eq!(
        p.use_index(r#"{"weight_map":{"a":"ok.safetensors","b":"../outside.safetensors"}}"#),
        Err(PackError::BadIndex)
    );
    assert_eq!(p.owner.len(), 0);
}
