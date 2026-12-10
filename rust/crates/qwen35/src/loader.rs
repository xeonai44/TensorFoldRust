//! Qwen3.5 / Qwen3.6 text checkpoints on the host for the GPU backends:
//! configuration, tensor index, projections, cuts.
//!
//! Port of `zig/src/families/qwen3_5/loader.zig` (24 lines): the weights
//! chain's module index.

pub use crate::checkpoint::Checkpoint;
/// The projection helpers (upstream `weights/projection.zig`).
pub use crate::projection;
/// The family's Spec as the loader names it.
pub use crate::spec::Spec;
pub use crate::table::Table;
/// The loader's configuration (upstream `weights/config.zig`).
pub use crate::weights_config as config;
pub use crate::weights_config::Config;
pub use crate::{checkpoint, host, shard, slicing, table};

#[cfg(test)]
mod tests {
    use super::*;

    /// The index resolves to the landed modules and their central types.
    #[test]
    fn the_loader_index_resolves() {
        let _: Option<Config> = None;
        let _: Option<Spec> = None;
        let _: Option<Checkpoint> = None;
        let _: Option<Table> = None;
        let _: Option<host::Projection> = None;
        let _: Option<slicing::Error> = None;
        let _: Option<shard::Shard> = None;
        // the config module is the weights loader's, with its ModelOpt check
        let _ = config::is_model_opt;
        // the checkpoint module carries its prefix
        assert_eq!(checkpoint::PREFIX, "language_model.model.");
    }
}
