//! The documented TF_GLM_* defaults a CUDA rank reads from the environment,
//! pinned without a device.
//!
//! Port of `zig/src/families/glm/env_defaults_test.zig` (29 lines, 2 walks):
//! `TF_GLM_PREFILL_REDUCE` unset splits each rank's own rows without a ring,
//! and `TF_GLM_DENSE_BITS` unset or 0 keeps bf16 while 5 is refused by name.

#[cfg(test)]
mod tests {
    use crate::cuda_ranks::{BadSetting, Settings};

    fn absent(_: &str) -> Option<String> {
        None
    }

    fn dense_zero(key: &str) -> Option<String> {
        if key == "TF_GLM_DENSE_BITS" {
            Some("0".to_owned())
        } else {
            None
        }
    }

    fn dense_five(key: &str) -> Option<String> {
        if key == "TF_GLM_DENSE_BITS" {
            Some("5".to_owned())
        } else {
            None
        }
    }

    /// Mirrors `env_defaults_test.zig:17`.
    #[test]
    fn env_defaults_tf_glm_prefill_reduce_unset_splits_each_ranks_own_rows_without_a_ring() {
        let mut problem = String::new();
        let s = Settings::read(absent, &mut problem).unwrap();
        assert!(s.split && !s.ring);
    }

    /// Mirrors `env_defaults_test.zig:23`.
    #[test]
    fn env_defaults_tf_glm_dense_bits_unset_keeps_bf16_0_spells_bf16_and_5_is_refused_by_name() {
        let mut problem = String::new();
        assert_eq!(16, Settings::read(absent, &mut problem).unwrap().dense_bits);
        assert_eq!(
            16,
            Settings::read(dense_zero, &mut problem).unwrap().dense_bits
        );
        assert_eq!(Err(BadSetting), Settings::read(dense_five, &mut problem));
        assert_eq!(problem, "TF_GLM_DENSE_BITS: 4, 6, 8 or 16");
    }
}
