//! The CUDA H3 library's exported host surface: ABI version, stage names,
//! shape record and profiling fields.
//!
//! Port of the pure host pieces of `zig/src/families/h3/cuda_lib.zig` (180
//! lines). The `extern "C"` entry points (`tf_h3_open`, `tf_h3_forward`,
//! `tf_h3_close`, `tf_h3_set_weight`, host allocation) wrap the CUDA model and
//! are FFI/device paths not ported here; weight-set admission waits for the
//! CUDA weights module.

/// Input layout version: this library accepts a complete single-device
/// sequence.
///
/// Upstream: `cuda_lib.zig:10  tf_h3_abi_version`.
pub const ABI_VERSION: u32 = 1;

/// The transformer stages a forward profiles, in order.
///
/// Upstream: `cuda.zig:24  pub const stages`.
pub const STAGES: [&str; 9] = [
    "norms",
    "q k v gate",
    "heads",
    "routing",
    "attention",
    "gate mix",
    "attention out",
    "mlp in",
    "mlp out",
];

/// The weights' stored bit width reported by the shape record.
///
/// Upstream: `cuda_lib.zig:35  tf_h3_shape`.
pub const WEIGHT_BITS: u32 = 16;

/// A model's shape record: hidden, inner, heads, mlp, blocks, the load's
/// seconds in thousandths, and the weights' bits (16).
///
/// Upstream: `cuda_lib.zig:35  tf_h3_shape`.
#[must_use]
pub fn shape(
    hidden: usize,
    inner: usize,
    heads: usize,
    mlp: usize,
    blocks: usize,
    loaded_seconds: f64,
) -> [u32; 7] {
    [
        hidden as u32,
        inner as u32,
        heads as u32,
        mlp as u32,
        blocks as u32,
        (loaded_seconds * 1000.0) as u32,
        WEIGHT_BITS,
    ]
}

/// The profile switch and per-stage seconds since profiling was turned on.
///
/// Upstream: `cuda_lib.zig:49  tf_h3_profile` / `cuda_lib.zig:60  tf_h3_spent`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub on: bool,
    pub spent: [f64; STAGES.len()],
}

impl Default for Profile {
    fn default() -> Self {
        Profile {
            on: false,
            spent: [0.0; STAGES.len()],
        }
    }
}

impl Profile {
    /// With `on`, a forward waits for the GPU after every stage and adds up
    /// where the time went; switching resets the counters.
    ///
    /// Upstream: `cuda_lib.zig:49  tf_h3_profile`.
    pub fn set(&mut self, on: bool) {
        self.on = on;
        self.spent = [0.0; STAGES.len()];
    }

    /// Copies the stages' seconds into `out` and returns how many there are.
    ///
    /// Upstream: `cuda_lib.zig:60  tf_h3_spent`.
    pub fn spent(&self, out: &mut [f64; STAGES.len()]) -> usize {
        *out = self.spent;
        STAGES.len()
    }

    /// The stage names in the same order as [`Self::spent`].
    #[must_use]
    pub fn names() -> [&'static str; STAGES.len()] {
        STAGES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_lib.zig:91 test "h3 library: single-device C ABI has no
    /// rank inputs or exchange state"` for the host stage/shape/profile
    /// surface (the C ABI wrappers and `Model` layout are not ported).
    #[test]
    fn the_single_device_abi_has_nine_stages_and_its_shape_and_profile() {
        assert_eq!(ABI_VERSION, 1);
        assert_eq!(STAGES.len(), 9);
        assert_eq!(
            shape(128, 128, 1, 256, 0, 0.25),
            [128, 128, 1, 256, 0, 250, 16]
        );
        let mut profile = Profile::default();
        assert!(!profile.on);
        profile.set(true);
        assert!(profile.on);
        let mut spent = [1.0f64; 9];
        assert_eq!(profile.spent(&mut spent), 9);
        for (i, s) in spent.iter().enumerate() {
            assert_eq!(*s, 0.0);
            assert_eq!(Profile::names()[i], STAGES[i]);
        }
    }

    /// Port-added: switching profile off resets the spent counters.
    #[test]
    fn switching_profile_off_clears_the_spent_stages() {
        let mut profile = Profile {
            on: true,
            spent: [0.5; 9],
        };
        profile.set(false);
        assert!(!profile.on);
        assert_eq!(profile.spent, [0.0; 9]);
    }
}
