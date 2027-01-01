//! Host-only predicates of GLM's kernel selection and FP8 weight layout.
//!
//! Port of `kernels.zig:281`-`:283` `splitKda` and `fp8.zig:13`-`:15`
//! `isExpert`. The kernel tables, FP8 expert loads and Metal dispatches stay
//! device/loader gaps.

/// The `PREFIX` of `weights.zig:78` (matching `weights.rs:26`).
pub const PREFIX: &str = "model.language_model.";

/// The serving checkpoint's tensor-presence question [`is_expert`] asks; the
/// Rust weight loader exposes names through its own reader instead of a
/// checkpoint object.
pub trait TensorNames {
    /// Whether the checkpoint names tensor `name`.
    fn has(&self, name: &str) -> bool;
}

/// Whether a GPU name selects the split-KDA schedule: contains `"Ultra"`.
///
/// Upstream: `kernels.zig:281  pub fn splitKda`.
#[must_use]
pub fn split_kda(gpu: &str) -> bool {
    gpu.contains("Ultra")
}

/// Whether layer `i`'s expert `e`'s `proj` is stored as the FP8 checkpoint's
/// codes and block scales (`<prefix>layers.<i>.mlp.experts.<e>.<proj>.
/// weight_scale_inv`).
///
/// Upstream: `fp8.zig:13  pub fn isExpert`.
#[must_use]
pub fn is_expert<P: TensorNames + ?Sized>(l: &P, i: usize, e: usize, proj: &str) -> bool {
    l.has(&format!(
        "{PREFIX}layers.{i}.mlp.experts.{e}.{proj}.weight_scale_inv"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    struct Names(HashSet<String>);

    impl TensorNames for Names {
        fn has(&self, name: &str) -> bool {
            self.0.contains(name)
        }
    }

    /// Port-added: `kernels.zig` has no inline walk for `splitKda`; the Ultra
    /// substring and the other GPU names are pinned.
    #[test]
    fn port_added_split_kda_matches_ultra_only() {
        assert!(split_kda("Apple M5 Ultra"));
        assert!(split_kda("Ultra"));
        assert!(!split_kda("Apple M5 Max"));
        assert!(!split_kda(""));
        assert!(!split_kda("ultra"));
    }

    /// Port-added: `fp8.zig` has no inline walk for `isExpert`; the exact
    /// prefixed name is the only one admitted.
    #[test]
    fn port_added_is_expert_matches_prefixed_scale_inv_name_only() {
        let names = Names(HashSet::from([
            "model.language_model.layers.3.mlp.experts.7.gate_proj.weight_scale_inv".to_string(),
        ]));
        assert!(is_expert(&names, 3, 7, "gate_proj"));
        assert!(!is_expert(&names, 3, 7, "up_proj"));
        assert!(!is_expert(&names, 3, 8, "gate_proj"));
        assert!(!is_expert(&names, 4, 7, "gate_proj"));
        let bare = Names(HashSet::from([
            "layers.3.mlp.experts.7.gate_proj.weight_scale_inv".to_string(),
        ]));
        assert!(!is_expert(&bare, 3, 7, "gate_proj"));
    }
}
