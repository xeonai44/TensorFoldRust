//! The GGUF subset's own bounds: tensor offsets and metadata arrays, refused
//! rather than wrapping or recursing.
//!
//! Host mirror of `zig/src/core/glp_container_test.zig` (50 lines, 2 walks).
//! Existing `glp_container.rs` tests pin nearby behaviours; this module keeps
//! the upstream walks' exact values: the wrapping-offset tensor and nested
//! array depths 4 (accepted) and 8 (refused with the sentence).

use crate::glp_container::{self as gguf, Array, Entry, Problem, Tensor, Value};

/// Upstream: `zig/src/core/glp_container_test.zig:6  test "a tensor offset
/// that would wind past the address space is refused, not wrapped"`.
#[test]
fn a_tensor_offset_that_would_wind_past_the_address_space_is_refused_not_wrapped() {
    let bytes = vec![0u8; 64];
    let dims = [8u64];
    let file = gguf::File {
        entries: Vec::new(),
        tensors: Vec::new(),
        data_start: 8,
        alignment: 32,
        bytes: &bytes,
    };
    let t = Tensor {
        name: b"direction.10",
        dims: dims.to_vec(),
        kind: gguf::F32_TYPE,
        offset: u64::MAX - 15,
    };
    // data_start + offset is eight bytes short of the end, where a start + size
    // check would wrap into the file.
    assert!(file.bytes_of(&t).is_none());
    let inside = Tensor {
        name: b"direction.10",
        dims: dims.to_vec(),
        kind: gguf::F32_TYPE,
        offset: 0,
    };
    assert_eq!(file.bytes_of(&inside).expect("inside bytes").len(), 32);
}

/// A container whose only metadata value is `depth` arrays inside one another.
///
/// Upstream: `glp_container_test.zig:38  fn nested`.
fn nested(depth: u8) -> Vec<u8> {
    let mut value = Value::U32(1);
    for _ in 0..depth {
        let elem = value.kind();
        value = Value::Array(Array {
            elem,
            items: vec![value],
        });
    }
    let entries = [Entry {
        key: b"general.notes",
        value,
    }];
    gguf::write(&entries, &[]).expect("container")
}

/// Upstream: `zig/src/core/glp_container_test.zig:18  test "metadata arrays
/// nested past the limit are refused"`.
#[test]
fn metadata_arrays_nested_past_the_limit_are_refused() {
    // Four arrays inside one another parse; eight do not recurse.
    for depth in [4u8, 8] {
        let bytes = nested(depth);
        let mut problem = Problem::default();
        if depth == 4 {
            gguf::parse(&bytes, &mut problem).expect("depth 4 parses");
            continue;
        }
        assert_eq!(gguf::parse(&bytes, &mut problem), Err(gguf::Error::BadGguf));
        assert!(
            problem.text().contains("nests arrays deeper than"),
            "problem: {}",
            problem.text()
        );
    }
}
