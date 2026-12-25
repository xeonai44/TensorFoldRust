//! Validate untrusted index structure and portable shard names before any
//! filesystem operation.
//!
//! Port of `zig/src/core/checkpoint_index.zig` (32 lines). The upstream
//! module is a thin re-export of `checkpoint_config.index`'s validators plus
//! its own read bound; this crate's implementation lives in
//! [`crate::checkpoint_names`] (the port of `checkpoint_names.zig`), so this
//! module re-exports it instead of duplicating the code.

/// The shared checkpoint-index read bound: 64 MiB.
///
/// Upstream: `checkpoint_index.zig:4  pub const max_bytes = 64 << 20`.
pub const MAX_BYTES: usize = 64 << 20;

pub use crate::checkpoint_names::{
    NamesError as Error, plain_name, plain_weight_map, shard_name, weight_map,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_read_bound_is_64_mib_and_validators_are_the_checkpoint_names_ones() {
        assert_eq!(MAX_BYTES, 64 << 20);
        assert!(plain_name("model.safetensors"));
        assert!(shard_name("tensors/native-QB.safetensors"));
        let index = json!({"weight_map": {"a": "model.safetensors"}});
        assert_eq!(weight_map(&index).unwrap().len(), 1);
        assert!(plain_weight_map(&index).is_ok());
    }
}
