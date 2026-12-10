//! Kimi's safetensors names taken from core's own reader, so a program that
//! links core owns the file once.
//!
//! Port of `zig/src/families/kimi_k3/core_safetensors.zig` (6 lines).

/// The checkpoint index's names (upstream `checkpoint_index.zig`).
pub use tensorfold_core::checkpoint_names as index;
pub use tensorfold_safetensors::{DType, header_size, parse_header_prefix};

#[cfg(test)]
mod tests {
    use super::*;

    /// The alias resolves to core's one reader.
    #[test]
    fn the_safetensors_names_are_core_ones() {
        let _: DType = DType::U8;
        assert_eq!(header_size(0, 8).unwrap(), 0);
        assert!(parse_header_prefix("{}", 0, None).unwrap().is_empty());
        assert!(index::plain_name("model.safetensors"));
    }
}
