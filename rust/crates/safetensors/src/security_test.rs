//! Security pins for safetensors headers: overlap refusal, legal empty and
//! unsorted layouts, bounded header lengths and multi-namespace selection.
//!
//! Mirrors the four walks of `zig/src/core/safetensors_security_test.zig`
//! (44 lines).

use crate::safetensors::{
    Error, MAX_HEADER_BYTES, header_size, parse_header, parse_header_prefixes,
};

/// Mirrors `safetensors_security_test.zig:4`: distinct safetensors cannot
/// alias the same mutable bytes.
#[test]
fn distinct_safetensors_cannot_alias_the_same_mutable_bytes() {
    let invalid = [
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\
         \"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[2,6]},\
         \"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
    ];
    for json in invalid {
        assert_eq!(
            parse_header(json, 6).map(|_| ()),
            Err(Error::OverlappingTensors),
            "{json}"
        );
    }
}

/// Mirrors `safetensors_security_test.zig:16`: empty tensors and unsorted
/// adjacent safetensors remain readable.
#[test]
fn empty_tensors_and_unsorted_adjacent_headers_remain_readable() {
    let json = "{\"b\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[2,4]},\
                \"empty\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[2,2]},\
                \"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}";
    let parsed = parse_header(json, 4).unwrap();
    assert_eq!(parsed.len(), 3);
    assert!(parsed.contains_key("a") && parsed.contains_key("b") && parsed.contains_key("empty"));
}

/// Mirrors `safetensors_security_test.zig:26`: header lengths are bounded
/// before allocation or addition.
#[test]
fn header_lengths_are_bounded_before_allocation_or_addition() {
    assert_eq!(header_size(2, 10), Ok(2));
    assert_eq!(
        header_size(MAX_HEADER_BYTES, MAX_HEADER_BYTES + 8),
        Ok(MAX_HEADER_BYTES as usize)
    );
    for (len, size) in [
        (0u64, 0u64),
        (0, 7),
        (3, 10),
        (u64::MAX, u64::MAX),
        (MAX_HEADER_BYTES + 1, MAX_HEADER_BYTES + 9),
    ] {
        assert_eq!(
            header_size(len, size),
            Err(Error::BadSafetensors),
            "{len}/{size}"
        );
    }
}

/// Mirrors `safetensors_security_test.zig:35`: multiple text namespaces share
/// validation while unrelated vision layouts are skipped.
#[test]
fn multiple_text_namespaces_share_validation_and_skip_unrelated_vision_layouts() {
    let json = "{\"vision.x\":{\"shape\":[1,1,1,1,1,1]},\
                \"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\
                \"language_model.x\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[4,6]}}";
    let entries = parse_header_prefixes(json, 6, &["language_model.", "lm_head."]).unwrap();
    assert_eq!(entries.len(), 2);
    assert!(entries.iter().any(|(n, _)| n == "language_model.x"));
    assert!(entries.iter().any(|(n, _)| n == "lm_head.weight"));
}
