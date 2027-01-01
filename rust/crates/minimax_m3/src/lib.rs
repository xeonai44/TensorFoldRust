//! MiniMax-M3: the host side (port of `zig/src/families/minimax_m3`).

pub mod budget;
pub mod config;
pub mod cuda_dspark_host;
pub mod cuda_exl3;
pub mod cuda_host;
pub mod cuda_kernels;
pub mod cuda_native;
pub mod cuda_sampler;
pub mod cuda_shard;
pub mod cuda_vision;
pub mod dflash2_config;
pub mod dspark;
pub mod expert_choice;
pub mod grouped_slots;
pub mod hold_batch;
pub mod names;
pub mod prefill_steps;
pub mod prompt_pass;
pub mod prompt_tail;
pub mod residency;
pub mod round_costs;
pub mod snapshot;
pub mod state;
pub mod vision;
pub mod weights;

#[cfg(test)]
mod root_tests {
    /// Mirrors minimax_m3.zig:16: the root's host modules all resolve and carry
    /// their release shapes. (The port keeps the root at lib.rs; the Zig root's
    /// `model`/`forward`/`backend`/`drafter` re-exports need a device and stay
    /// gaps.)
    #[test]
    fn root_modules_resolve_with_the_release_shapes() {
        let fixture = include_str!("../fixtures/config_fixture.json");
        let parsed = crate::config::parse(fixture.as_bytes()).expect("the release");
        assert_eq!(parsed.layers, 60);
        let c = crate::config::Config::default();
        assert_eq!(crate::state::row_bytes(&c), 2304);
        assert_eq!(crate::state::slots(&c, 129), 256);
        assert_eq!(
            crate::budget::caches(256u64 << 30, 240u64 << 30, None, 24u64 << 30),
            Ok((192u64 << 30) - (24u64 << 30) - crate::budget::MARGIN)
        );
        assert_eq!(crate::snapshot::bytes(&c, 100), 60 * 100 * 2304);
        assert_eq!(
            crate::state::cache_bytes(&c, 100),
            200_064 * 2 + 60 * 128 * 2304
        );
        assert_eq!(crate::vision::moved(39), 78);
        assert_eq!(
            crate::prefill_steps::chunk_end(29, 0, 8, &[3, 20], &[11]),
            3
        );
        assert_eq!(
            crate::residency::warm(false),
            crate::residency::Warm::Queue
        );
        assert_eq!(crate::weights::module_dims(1, 4, 2), [4, 2]);
    }
}
