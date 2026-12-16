//! Locally serialized containers, including hostile lengths. No downloaded
//! fixtures or GPU dependencies.
//!
//! Port of `zig/src/core/gguf_test.zig` (466 lines), upstream's suite for the
//! GGUF container. `Document` needs no `deinit` (its drop is the vectors');
//! two walks are not expressible in Rust and are recorded here instead: the
//! induced-allocation-failure walk (`Vec` aborts rather than failing) becomes
//! a plain parse of the same fixture, and the mutation-between-validation-
//! and-indexing walk (a custom allocator rewrites the input mid-parse) has no
//! analogue because the document borrows the bytes immutably -- the second
//! pass still re-checks each tensor's range before slicing, so an
//! out-of-range record is an error, never an out-of-bounds slice.

use crate::gguf::{self as g, Limits, MetadataKind, TensorKind, Value};
use crate::gguf_tensor as tensor;
use crate::gguf_test_fixture::Fixture;
use crate::gguf_value;
use crate::gguf_views as views;

/// Parse a fixture with the default limits.
fn parse(b: &Fixture) -> Result<g::Document<'_>, g::Error> {
    g::Document::parse(b.slice(), Limits::default())
}

/// The fixture must be refused with exactly `err`.
fn refused(b: &Fixture, err: g::Error) {
    match parse(b) {
        Ok(_) => panic!("TestExpectedError: expected {err}"),
        Err(actual) => assert_eq!(actual, err),
    }
}

/// The fixture must be refused with exactly `err` under custom `limits`.
fn limited(b: &Fixture, limits: Limits, err: g::Error) {
    match g::Document::parse(b.slice(), limits) {
        Ok(_) => panic!("TestExpectedError: expected {err}"),
        Err(actual) => assert_eq!(actual, err),
    }
}

/// Upstream: `gguf_test.zig:17  test "GGUF: every metadata type and borrowed
/// arrays, including embedded zero tokens"`.
#[test]
fn every_metadata_type_and_borrowed_arrays_including_embedded_zero_tokens() {
    let mut b = Fixture::init(0, 13);
    let values = [
        Value::Uint8(255),
        Value::Int8(-128),
        Value::Uint16(65535),
        Value::Int16(-32768),
        Value::Uint32(0xffff_ffff),
        Value::Int32(-2147483648),
        Value::Float32(-1.25),
        Value::Boolean(true),
        Value::String(b"a\x00b"),
        Value::Uint64(0xffff_ffff_ffff_ffff),
        Value::Int64(-9223372036854775808),
        Value::Float64(1.0 / 3.0),
    ];
    let keys: [&[u8]; 12] = [
        b"u8", b"i8", b"u16", b"i16", b"u32", b"i32", b"f32", b"bool", b"string", b"u64", b"i64",
        b"f64",
    ];
    for (key, value) in keys.iter().zip(values) {
        b.kv(key, value);
    }
    b.array(b"nested", MetadataKind::Array, 1);
    b.int(MetadataKind::String as u32);
    b.int(2u64);
    b.string(b"first");
    b.string(b"second");
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    for (key, value) in keys.iter().zip(values) {
        let actual = doc.get(key).unwrap();
        assert_eq!(
            std::mem::discriminant(&value),
            std::mem::discriminant(&actual)
        );
        match value {
            Value::String(x) => {
                let Value::String(y) = actual else {
                    panic!("tag")
                };
                assert_eq!(x, y);
            }
            _ => assert_eq!(value, actual),
        }
    }
    let outer = match doc.get(b"nested").unwrap() {
        Value::Array(a) => a,
        _ => panic!("array"),
    };
    let array = match outer.at(0).unwrap() {
        Value::Array(a) => a,
        _ => panic!("array"),
    };
    let mut it = array.iter();
    assert_eq!(it.next(), Ok(Some(Value::String(b"first"))));
    assert_eq!(it.next(), Ok(Some(Value::String(b"second"))));
    assert_eq!(it.next(), Ok(None));
    assert_eq!(array.at(2), Err(gguf_value::Error::ArrayIndexOutOfBounds));
    let Value::String(s) = doc.get(b"string").unwrap() else {
        panic!("string")
    };
    let start = b.bytes.as_ptr() as usize;
    assert!(s.as_ptr() as usize >= start);
    assert!(s.as_ptr() as usize + s.len() <= start + b.len);
    assert_eq!(doc.get(b"absent"), None);
    assert_eq!(doc.config(), Err(views::Error::MissingArchitecture));
}

/// Upstream: `gguf_test.zig:55  test "GGUF: architecture scoped config,
/// dimensions, rope, norm and complete tokenizer views"`.
#[test]
fn architecture_scoped_config_dimensions_rope_norm_and_complete_tokenizer_views() {
    let mut b = Fixture::init(0, 28);
    b.kv(b"general.architecture", Value::String(b"test"));
    let keys: [&[u8]; 10] = [
        b"test.block_count",
        b"test.embedding_length",
        b"test.feed_forward_length",
        b"test.attention.head_count",
        b"test.attention.head_count_kv",
        b"test.attention.key_length",
        b"test.attention.value_length",
        b"test.context_length",
        b"test.rope.dimension_count",
        b"test.rope.scaling.original_context_length",
    ];
    let dims = [4u32, 256, 512, 8, 2, 32, 64, 4096, 32, 1024];
    for (k, v) in keys.iter().zip(dims) {
        b.kv(k, Value::Uint32(v));
    }
    b.kv(b"test.rope.freq_base", Value::Float32(10000.0));
    b.kv(b"test.rope.scaling.type", Value::String(b"linear"));
    b.kv(b"test.rope.scaling.factor", Value::Float64(4.0));
    b.kv(b"test.rope.scaling.finetuned", Value::Boolean(true));
    b.kv(
        b"test.attention.layer_norm_rms_epsilon",
        Value::Float32(0.00001),
    );
    b.kv(
        b"test.attention.layer_norm_epsilon",
        Value::Float64(0.00002),
    );
    b.kv(b"other.block_count", Value::Uint32(999));
    b.kv(b"tokenizer.ggml.model", Value::String(b"gpt2"));
    b.kv(b"tokenizer.ggml.pre", Value::String(b"test"));
    b.array(b"tokenizer.ggml.tokens", MetadataKind::String, 2);
    b.string(b"\x00");
    b.string(b"two");
    b.array(b"tokenizer.ggml.scores", MetadataKind::Float32, 2);
    b.int((-1.0f32).to_bits());
    b.int(0.5f32.to_bits());
    b.array(b"tokenizer.ggml.token_type", MetadataKind::Int32, 2);
    b.int(1i32);
    b.int(3i32);
    b.array(b"tokenizer.ggml.merges", MetadataKind::String, 1);
    b.string(b"a b");
    b.kv(b"tokenizer.ggml.bos_token_id", Value::Uint32(0));
    b.kv(b"tokenizer.ggml.eos_token_id", Value::Uint32(1));
    b.kv(b"tokenizer.ggml.add_bos_token", Value::Boolean(true));
    b.kv(b"tokenizer.ggml.add_eos_token", Value::Boolean(false));
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    let c = doc.config().unwrap();
    assert_eq!(c.architecture, b"test");
    let actual = [
        c.layers,
        c.embedding,
        c.feed_forward,
        c.heads,
        c.kv_heads,
        c.key_length,
        c.value_length,
        c.context,
        c.rope_dimensions,
        c.rope_original_context,
    ];
    for (got, want) in actual.iter().zip(dims) {
        assert_eq!(*got, Some(u64::from(want)));
    }
    assert_eq!(c.rope_base, Some(10000.0));
    assert_eq!(c.rope_scaling, Some(b"linear".as_slice()));
    assert_eq!(c.rope_factor, Some(4.0));
    assert!(c.rope_finetuned.unwrap());
    assert_eq!(c.rms_epsilon, Some(f64::from(0.00001f32)));
    assert_eq!(c.layer_norm_epsilon, Some(0.00002));
    let tok = doc.tokenizer().unwrap();
    assert_eq!(tok.model, Some(b"gpt2".as_slice()));
    assert_eq!(tok.pre, Some(b"test".as_slice()));
    assert_eq!(tok.tokens.unwrap().at(0), Ok(Value::String(b"\x00")));
    assert_eq!(tok.scores.unwrap().at(1), Ok(Value::Float32(0.5)));
    assert_eq!(tok.types.unwrap().at(1), Ok(Value::Int32(3)));
    assert_eq!(tok.merges.unwrap().at(0), Ok(Value::String(b"a b")));
    assert_eq!(tok.bos, Some(0));
    assert_eq!(tok.eos, Some(1));
    assert!(tok.add_bos.unwrap() && !tok.add_eos.unwrap());
}

/// Upstream: `gguf_test.zig:110  test "GGUF: tensor lengths follow row
/// geometry and sorted ranges, with custom alignment"`.
#[test]
fn tensor_lengths_follow_row_geometry_and_sorted_ranges_with_custom_alignment() {
    let mut b = Fixture::init(2, 1);
    b.kv(b"general.alignment", Value::Uint32(64));
    b.tensor(b"later", &[32, 2], TensorKind::Q8_0, 64);
    b.tensor(b"first", &[4, 2, 1, 1], TensorKind::F32, 0);
    b.finish(64, 132);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.alignment, 64);
    assert_eq!(doc.data_offset % 64, 0);
    assert_eq!(doc.tensors[0].name, b"first");
    assert_eq!(doc.get_tensor(b"first").unwrap().bytes.len(), 32);
    assert_eq!(doc.get_tensor(b"later").unwrap().bytes.len(), 68);
    assert_eq!(doc.get_tensor(b"missing"), None);
    assert_eq!(
        &b.slice()[doc.data_offset + 64..],
        doc.get_tensor(b"later").unwrap().bytes
    );
}

/// Every tensor kind, in id order (the gaps have no variant).
const KINDS: [TensorKind; 20] = [
    TensorKind::F32,
    TensorKind::F16,
    TensorKind::Q4_0,
    TensorKind::Q4_1,
    TensorKind::Q5_0,
    TensorKind::Q5_1,
    TensorKind::Q8_0,
    TensorKind::Q8_1,
    TensorKind::Q2K,
    TensorKind::Q3K,
    TensorKind::Q4K,
    TensorKind::Q5K,
    TensorKind::Q6K,
    TensorKind::Q8K,
    TensorKind::I8,
    TensorKind::I16,
    TensorKind::I32,
    TensorKind::I64,
    TensorKind::F64,
    TensorKind::Bf16,
];

/// Upstream: `gguf_test.zig:127  test "GGUF: every supported block size and
/// raw dtype has an exact bounded byte view"`.
#[test]
fn every_supported_block_size_and_raw_dtype_has_an_exact_bounded_byte_view() {
    for kind in KINDS {
        let layout = kind.block();
        let mut b = Fixture::init(1, 0);
        b.tensor(b"w", &[layout.values as u64, 2], kind, 0);
        b.finish(32, 2 * layout.bytes);
        let doc = parse(&b).unwrap();
        assert_eq!(doc.tensors[0].bytes.len(), 2 * layout.bytes);
        b.len -= 1;
        refused(&b, g::Error::TensorOutsideFile);
    }
}

/// Upstream: `gguf_test.zig:141  test "GGUF: Q6_K row views preserve rank,
/// offset and bounds"`.
#[test]
fn q6_k_row_views_preserve_rank_offset_and_bounds() {
    let stride = 2 * TensorKind::Q6K.block().bytes;
    let mut b = Fixture::init(1, 0);
    b.tensor(b"w", &[512, 3], TensorKind::Q6K, 32);
    b.finish(32, 32 + 3 * stride);
    let doc = parse(&b).unwrap();
    let matrix = doc.get_tensor(b"w").unwrap();
    for i in 0..3 {
        let row = matrix.row(i).unwrap();
        assert_eq!(row.rank, 1);
        assert_eq!(row.shape, [512, 1, 1, 1]);
        assert_eq!(row.kind, TensorKind::Q6K);
        assert_eq!(row.offset, 32 + i * stride);
        assert_eq!(row.len, stride);
        assert_eq!(row.bytes.as_ptr(), matrix.bytes[i * stride..].as_ptr());
    }
    assert_eq!(matrix.row(3), Err(tensor::Error::InvalidTensorRow));
    assert_eq!(
        matrix.row(0).unwrap().row(0),
        Err(tensor::Error::InvalidTensorRow)
    );
    let mut malformed = matrix;
    malformed.shape[0] = 256;
    assert_eq!(malformed.row(1), Err(tensor::Error::InvalidTensorRow));
    malformed = matrix;
    malformed.bytes = &matrix.bytes[..matrix.len - 1];
    assert_eq!(malformed.row(0), Err(tensor::Error::InvalidTensorRow));
}

/// Upstream: `gguf_test.zig:168  test "GGUF: malformed headers, length words,
/// booleans and alignment fail by name"`.
#[test]
fn malformed_headers_length_words_booleans_and_alignment_fail_by_name() {
    let mut b = Fixture::init(0, 0);
    b.finish(32, 0);
    b.bytes[0] = b'X';
    refused(&b, g::Error::BadGgufMagic);
    b.bytes[0] = b'G';
    b.set(4, 2u32);
    refused(&b, g::Error::UnsupportedGgufVersion);
    let b = Fixture::init(0, 0);
    refused(&b, g::Error::TruncatedAlignmentPadding);
    let mut b = Fixture::init(0, 1);
    b.int(u64::MAX);
    b.len = 64;
    refused(&b, g::Error::Value(gguf_value::Error::TruncatedInput));
    let mut b = Fixture::init(0, 1);
    b.string(b"x");
    b.int(123u32);
    b.finish(32, 0);
    refused(&b, g::Error::Value(gguf_value::Error::UnknownMetadataType));
    let mut b = Fixture::init(0, 1);
    b.string(b"x");
    b.int(7u32);
    b.int(2u8);
    b.finish(32, 0);
    refused(&b, g::Error::Value(gguf_value::Error::InvalidBoolean));
    for a in [0u32, 3] {
        let mut b = Fixture::init(0, 1);
        b.kv(b"general.alignment", Value::Uint32(a));
        b.finish(32, 0);
        refused(&b, g::Error::InvalidAlignment);
    }
    let mut b = Fixture::init(0, 1);
    b.kv(b"general.alignment", Value::Uint64(32));
    b.finish(32, 0);
    refused(&b, g::Error::InvalidAlignmentType);
}

/// Upstream: `gguf_test.zig:205  test "GGUF: counts, strings, arrays and
/// tensor geometry are refused before allocator use"`. The failing allocator
/// is gone with the port's `Vec` storage; the refusals are the same.
#[test]
fn counts_strings_arrays_and_tensor_geometry_are_refused_before_allocation() {
    let b = Fixture::init(u64::MAX, 0);
    refused(&b, g::Error::TensorCountExceedsFile);
    let b = Fixture::init(0, u64::MAX);
    refused(&b, g::Error::MetadataCountExceedsFile);
    let mut b = Fixture::init(0, 1);
    b.array(b"a", MetadataKind::Uint64, u64::MAX);
    b.finish(32, 0);
    refused(
        &b,
        g::Error::Value(gguf_value::Error::ArrayCountExceedsFile),
    );
    let mut b = Fixture::init(0, 1);
    b.string(b"a");
    b.int(8u32);
    b.int(u64::MAX);
    b.finish(32, 0);
    refused(&b, g::Error::Value(gguf_value::Error::TruncatedInput));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"w", &[u64::MAX, 2], TensorKind::F32, 0);
    b.finish(32, 0);
    refused(&b, g::Error::Tensor(tensor::Error::TensorShapeOverflow));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"w", &[32], TensorKind::Q8_0, u64::MAX - 31);
    b.finish(32, 34);
    refused(&b, g::Error::TensorOutsideFile);
}

/// Upstream: `gguf_test.zig:237  test "GGUF: policy caps apply to metadata
/// bytes, entries, tensors, arrays and depth"`.
#[test]
fn policy_caps_apply_to_metadata_bytes_entries_tensors_arrays_and_depth() {
    let mut b = Fixture::init(0, 1);
    b.kv(b"a", Value::String(b"payload"));
    b.finish(32, 0);
    limited(
        &b,
        Limits {
            metadata_bytes: 16,
            ..Limits::default()
        },
        g::Error::Value(gguf_value::Error::MetadataTooLarge),
    );
    limited(
        &b,
        Limits {
            metadata_entries: 0,
            ..Limits::default()
        },
        g::Error::TooManyMetadataEntries,
    );
    let mut b = Fixture::init(1, 0);
    b.tensor(b"w", &[1], TensorKind::F32, 0);
    b.finish(32, 4);
    limited(
        &b,
        Limits {
            tensors: 0,
            ..Limits::default()
        },
        g::Error::TooManyTensors,
    );
    let mut b = Fixture::init(0, 1);
    b.array(b"a", MetadataKind::Uint8, 2);
    b.int(42u16);
    b.finish(32, 0);
    limited(
        &b,
        Limits {
            array_elements: 1,
            ..Limits::default()
        },
        g::Error::Value(gguf_value::Error::TooManyArrayElements),
    );
    limited(
        &b,
        Limits {
            depth: 0,
            ..Limits::default()
        },
        g::Error::Value(gguf_value::Error::ArrayNestingTooDeep),
    );
}

/// Upstream: `gguf_test.zig:255  test "GGUF: invalid names, rank, row blocks,
/// dtypes, offsets, duplicates and overlap"`.
#[test]
fn invalid_names_rank_row_blocks_dtypes_offsets_duplicates_and_overlap() {
    let mut b = Fixture::init(1, 0);
    b.tensor(b"", &[1], TensorKind::F32, 0);
    b.finish(32, 4);
    refused(&b, g::Error::Tensor(tensor::Error::InvalidTensorName));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"x", &[], TensorKind::F32, 0);
    b.finish(32, 64);
    refused(&b, g::Error::Tensor(tensor::Error::InvalidTensorRank));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"x", &[0], TensorKind::F32, 0);
    b.finish(32, 4);
    refused(&b, g::Error::Tensor(tensor::Error::ZeroTensorDimension));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"x", &[16, 2], TensorKind::Q8_0, 0);
    b.finish(32, 34);
    refused(&b, g::Error::Tensor(tensor::Error::InvalidBlockShape));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"x", &[1], TensorKind::F32, 1);
    b.finish(32, 8);
    refused(&b, g::Error::UnalignedTensorOffset);
    let mut b = Fixture::init(1, 0);
    b.tensor(b"x", &[1], TensorKind::F32, 0);
    b.set(b.len - 12, 0xffff_ffffu32);
    b.finish(32, 4);
    refused(&b, g::Error::Tensor(tensor::Error::UnsupportedTensorType));
    let mut b = Fixture::init(2, 0);
    b.tensor(b"x", &[9], TensorKind::F32, 0);
    b.tensor(b"y", &[1], TensorKind::F32, 32);
    b.finish(32, 36);
    refused(&b, g::Error::OverlappingTensors);
    let mut b = Fixture::init(2, 0);
    b.tensor(b"x", &[1], TensorKind::F32, 0);
    b.tensor(b"x", &[1], TensorKind::F32, 32);
    b.finish(32, 36);
    refused(&b, g::Error::DuplicateTensorName);
    let mut b = Fixture::init(0, 2);
    b.kv(b"x", Value::Uint8(1));
    b.kv(b"x", Value::Uint8(2));
    b.finish(32, 0);
    refused(&b, g::Error::DuplicateMetadataKey);
    let mut b = Fixture::init(0, 1);
    b.kv(b"x\x00y", Value::Uint8(1));
    b.finish(32, 0);
    refused(&b, g::Error::InvalidMetadataKey);
}

/// Upstream: `gguf_test.zig:302  test "GGUF: all truncated prefixes and
/// deterministic mutations return safely"`.
#[test]
fn all_truncated_prefixes_and_deterministic_mutations_return_safely() {
    let b = Fixture::rich();
    for n in 0..b.len {
        if g::Document::parse(&b.bytes[..n], Limits::default()).is_ok() {
            panic!("TruncationAccepted at {n}");
        }
    }
    let original = b;
    for i in 0..original.len {
        for v in [0u8, 1, 127, 255] {
            let mut b = original.clone();
            b.bytes[i] = v;
            if let Ok(doc) = parse(&b) {
                for tensor in &doc.tensors {
                    assert_eq!(tensor.bytes.len(), tensor.len);
                }
            }
        }
    }
}

/// Upstream: `gguf_test.zig:324  fn allocationTrial` and `:330  test "GGUF:
/// every index allocation failure releases all prior allocations"`. `Vec`
/// aborts on allocation failure, so the induced-failure walk has no analogue;
/// the trial itself stays as a plain parse.
#[test]
fn a_rich_container_parses_with_its_tensor_attached() {
    let b = Fixture::rich();
    let doc = parse(&b).unwrap();
    assert_eq!(doc.get_tensor(b"w").unwrap().bytes.len(), 34);
}

/// Upstream: `gguf_test.zig:333  test "GGUF: typed views refuse wrong kinds,
/// mismatched vocabulary and out of range ids"`.
#[test]
fn typed_views_refuse_wrong_kinds_mismatched_vocabulary_and_out_of_range_ids() {
    let mut b = Fixture::init(0, 1);
    b.kv(b"general.architecture", Value::Uint32(4));
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.config(), Err(views::Error::MetadataTypeMismatch));
    drop(doc);
    let mut b = Fixture::init(0, 2);
    b.kv(b"general.architecture", Value::String(b"test"));
    b.kv(b"test.block_count", Value::Int64(-1));
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.config(), Err(views::Error::MetadataTypeMismatch));
    drop(doc);
    let mut b = Fixture::init(0, 1);
    b.array(b"tokenizer.ggml.tokens", MetadataKind::Uint8, 1);
    b.int(0u8);
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.tokenizer(), Err(views::Error::MetadataTypeMismatch));
    drop(doc);
    let mut b = Fixture::init(0, 2);
    b.array(b"tokenizer.ggml.tokens", MetadataKind::String, 0);
    b.array(b"tokenizer.ggml.scores", MetadataKind::Float32, 1);
    b.int(0u32);
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.tokenizer(), Err(views::Error::TokenizerLengthMismatch));
    drop(doc);
    let mut b = Fixture::init(0, 2);
    b.array(b"tokenizer.ggml.tokens", MetadataKind::String, 1);
    b.string(b"only");
    b.kv(b"tokenizer.ggml.eos_token_id", Value::Uint32(1));
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.tokenizer(), Err(views::Error::TokenIdOutsideVocabulary));
    drop(doc);
    let mut b = Fixture::init(0, 1);
    b.kv(b"general.architecture", Value::String(b"test"));
    b.finish(32, 0);
    let doc = parse(&b).unwrap();
    assert_eq!(doc.config().unwrap().kv_heads, None);
    assert_eq!(doc.tokenizer().unwrap().tokens, None);
}

/// Upstream: `gguf_test.zig:378  test "GGUF: bounded nested arrays and
/// invalid element kinds or string lengths"`.
#[test]
fn bounded_nested_arrays_and_invalid_element_kinds_or_string_lengths() {
    let mut b = Fixture::init(0, 1);
    b.array(b"a", MetadataKind::Array, 1);
    for _ in 0..16 {
        b.int(MetadataKind::Array as u32);
        b.int(1u64);
    }
    b.finish(32, 0);
    refused(&b, g::Error::Value(gguf_value::Error::ArrayNestingTooDeep));
    let mut b = Fixture::init(0, 1);
    b.array(b"a", MetadataKind::String, 1);
    b.int(u64::MAX);
    b.finish(32, 0);
    refused(&b, g::Error::Value(gguf_value::Error::TruncatedInput));
    let mut b = Fixture::init(0, 1);
    b.array(b"a", MetadataKind::String, 1);
    b.set(b.len - 12, 99u32);
    b.finish(32, 0);
    refused(&b, g::Error::Value(gguf_value::Error::UnknownMetadataType));
    let mut b = Fixture::init(1, 0);
    b.tensor(b"w", &[u64::MAX], TensorKind::F32, 0);
    b.finish(32, 0);
    refused(&b, g::Error::Tensor(tensor::Error::TensorShapeOverflow));
}

/// Upstream: `gguf_test.zig:402  test "GGUF: mapped file owns bytes until
/// close and rejects short files"`. `close` is the file's drop.
#[test]
fn mapped_file_owns_bytes_until_drop_and_rejects_short_files() {
    let dir = std::env::temp_dir().join(format!("tensorfold-gguf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("small.gguf");
    let b = Fixture::rich();
    std::fs::write(&path, b.slice()).unwrap();
    let file = g::File::open(&path, Limits::default()).unwrap();
    assert_eq!(file.document().get_tensor(b"w").unwrap().bytes.len(), 34);
    drop(file);
    std::fs::write(&path, b"GGUF").unwrap();
    assert!(matches!(
        g::File::open(&path, Limits::default()),
        Err(g::Error::TruncatedInput)
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}
