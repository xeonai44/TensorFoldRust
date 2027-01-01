//! Host predicates for Nemotron-H's decode attention and Bolt's dense head.
//!
//! Port of the host-only helpers deferred by the ADR-556 audit:
//! `families/nemotron/decode_attention.zig:29` `enabled`, `:34`
//! `serialForSegment` and `:40` `gpuRoundEnabled`, plus
//! `families/nemotron/weights_bolt.zig:12` `denseHead`. The Metal/CUDA
//! pipelines, encoders and weight loader stay device-side gaps.

use crate::config::Config;

/// Decode attention through the serial Metal pipelines is enabled only
/// without tensor units and without Bolt's row kernels
/// (`decode_attention.zig:29  pub fn enabled`).
#[must_use]
pub fn enabled(tensor_units: bool, bolt: bool) -> bool {
    !tensor_units && !bolt
}

/// Host multi-row verification uses one-row attention for either cache layout
/// (`decode_attention.zig:34  pub fn serialForSegment`). `paged` is ignored
/// upstream as well.
#[must_use]
pub fn serial_for_segment(verify: bool, paged: bool, lone: bool, tree: bool, gpu: bool) -> bool {
    let _ = paged;
    verify && !lone && !tree && !gpu
}

/// Generation 13 routes lone greedy drafts through host verification instead
/// of the GPU-only round driver (`decode_attention.zig:40
/// pub fn gpuRoundEnabled`).
#[must_use]
pub fn gpu_round_enabled(generation: u32) -> bool {
    generation != 13
}

/// The one checkpoint question [`dense_head`] asks. Labelled adaptation: the
/// Rust `Checkpoint` lives behind the macOS Metal host, so the predicate is
/// generic over this trait and implemented for it where available.
pub trait TensorPresence {
    /// Whether the checkpoint names tensor `name`.
    fn has(&self, name: &str) -> bool;
}

#[cfg(target_os = "macos")]
impl TensorPresence for tensorfold_core::checkpoint_metal::Checkpoint {
    fn has(&self, name: &str) -> bool {
        tensorfold_core::checkpoint_metal::Checkpoint::has(self, name)
    }
}

/// MLX quantizes a module only where `{path}.scales` exists: Bolt's `lm_head`
/// stays bf16 and is read as a dense head (`weights_bolt.zig:12
/// pub fn denseHead`).
#[must_use]
pub fn dense_head<P: TensorPresence + ?Sized>(c: &Config, ck: &P) -> bool {
    c.bolt && !ck.has("lm_head.scales")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An in-memory checkpoint header for the dense-head walk.
    struct Presence(&'static [&'static str]);

    impl TensorPresence for Presence {
        fn has(&self, name: &str) -> bool {
            self.0.contains(&name)
        }
    }

    /// Port-added: the three predicates over every flag they read; upstream
    /// `decode_attention.zig` has no inline walk.
    #[test]
    fn decode_attention_predicates_follow_tensor_units_bolt_flags_and_generation() {
        assert!(enabled(false, false));
        assert!(!enabled(true, false));
        assert!(!enabled(false, true));
        assert!(!enabled(true, true));

        for paged in [false, true] {
            for verify in [false, true] {
                for lone in [false, true] {
                    for tree in [false, true] {
                        for gpu in [false, true] {
                            assert_eq!(
                                verify && !lone && !tree && !gpu,
                                serial_for_segment(verify, paged, lone, tree, gpu),
                                "paged={paged} verify={verify} lone={lone} tree={tree} gpu={gpu}"
                            );
                        }
                    }
                }
            }
        }
        // the host one-row path for a plain verified multi-row segment
        assert!(serial_for_segment(true, true, false, false, false));
        assert!(serial_for_segment(true, false, false, false, false));
        assert!(!serial_for_segment(false, false, false, false, false));
        assert!(!serial_for_segment(true, false, true, false, false));
        assert!(!serial_for_segment(true, false, false, true, false));
        assert!(!serial_for_segment(true, false, false, false, true));

        assert!(!gpu_round_enabled(13));
        for generation in [0, 1, 12, 14, 42, u32::MAX] {
            assert!(gpu_round_enabled(generation), "{generation}");
        }
    }

    /// Mirrors `weights_test.zig:394`-`:400` (the dense-head half of "an
    /// unquantized bf16 lm_head loads as Bolt's dense head, and is refused for
    /// Lightning as before"): Lightning never reads a dense head, while Bolt
    /// does only when `lm_head.scales` is absent.
    #[test]
    fn dense_head_is_bolt_only_and_only_without_lm_head_scales() {
        let mut lightning = Config::new_for_tests();
        lightning.bolt = false;
        let mut bolt = Config::new_for_tests();
        bolt.bolt = true;

        let weight_only = Presence(&["lm_head.weight"]);
        let quantized = Presence(&["lm_head.weight", "lm_head.scales"]);
        let empty = Presence(&[]);

        assert!(!dense_head(&lightning, &weight_only));
        assert!(!dense_head(&lightning, &quantized));
        assert!(!dense_head(&lightning, &empty));

        assert!(dense_head(&bolt, &weight_only));
        assert!(!dense_head(&bolt, &quantized));
        assert!(dense_head(&bolt, &empty));
    }
}
