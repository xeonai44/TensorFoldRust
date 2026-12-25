//! GPU-family and backend defaults for the existing exact grouped shared-round
//! path.
//!
//! Port of `zig/src/families/flashnext/gx_shared.zig` (53 lines). The strict
//! environment row is the core registry's `TF_FN_GX_SHARED`; the Metal
//! loader wiring assertion stays an upstream source check and the Rust Metal
//! loader wiring is documented as a gap.

use tensorfold_core::environment;
use tensorfold_core::environment_read::{self, ReadEnvironment};

const NAME: &str = "TF_FN_GX_SHARED";

/// The device generation is applegpu_gN from the existing Metal detector, not
/// an MTLGPUFamily number.
///
/// Upstream: `gx_shared.zig:8  pub fn defaultFor`.
#[must_use]
pub fn default_for(backend: &str, generation: u32) -> bool {
    backend == "metal" && generation == 15
}

/// Upstream: `gx_shared.zig:12  pub fn parse`.
///
/// # Errors
/// [`environment::Error`] for a malformed text.
pub fn parse(
    backend: &str,
    generation: u32,
    raw: Option<&str>,
) -> Result<bool, environment::Error> {
    environment_read::value::<bool>(NAME, raw, default_for(backend, generation))
}

/// The same over an injected environment (the upstream `on` reads the process
/// environment; this seam makes the policy testable).
///
/// # Errors
/// [`environment::Error`] for a malformed text.
pub fn on_with<E: ReadEnvironment>(
    env: &E,
    backend: &str,
    generation: u32,
) -> Result<bool, environment::Error> {
    let raw = env.get(NAME);
    parse(backend, generation, raw.as_deref())
}

/// Upstream: `gx_shared.zig:16  pub fn on`.
///
/// # Errors
/// [`environment::Error`] for a malformed text.
pub fn on(backend: &str, generation: u32) -> Result<bool, environment::Error> {
    environment_read::read::<bool>(NAME, default_for(backend, generation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::environment_valid_cases::{GX_SHARED_DEFAULTS, VALID};

    /// Mirrors gx_shared.zig:19.
    #[test]
    fn flash_next_grouped_shared_defaults_follow_backend_and_gpu_generation_for_unset_and_blank() {
        for c in GX_SHARED_DEFAULTS {
            for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
                assert_eq!(
                    c.enabled,
                    parse(c.backend, c.generation, raw).unwrap(),
                    "backend {:?} generation {} raw {:?}",
                    c.backend,
                    c.generation,
                    raw
                );
            }
        }
    }

    /// Mirrors gx_shared.zig:28.
    #[test]
    fn flash_next_grouped_shared_registered_0_and_1_override_every_backend_default() {
        for c in GX_SHARED_DEFAULTS {
            let mut checked = 0usize;
            for v in VALID.iter().filter(|v| v.name == NAME) {
                assert_eq!(
                    v.n != 0,
                    parse(c.backend, c.generation, Some(v.raw)).unwrap(),
                    "backend {:?} generation {} raw {:?}",
                    c.backend,
                    c.generation,
                    v.raw
                );
                checked += 1;
            }
            assert_eq!(2, checked);
        }
    }

    /// Mirrors gx_shared.zig:39; the upstream test also asserts the Zig Metal
    /// loader (`engine_load.zig:540`) calls `gx_shared.on("metal", ...)`; the
    /// Rust Metal loader wiring is the documented gap, so only the policy
    /// half runs here.
    #[test]
    fn flash_next_grouped_shared_strict_flags_and_actual_metal_loader_retain_one_policy() {
        for raw in [
            "2", "-1", "true", "false", "on", "yes", "00", "1 ", " 0",
        ] {
            assert!(parse("metal", 17, Some(raw)).is_err());
            assert!(parse("cuda", 15, Some(raw)).is_err());
        }
    }

    /// Mirrors gx_shared.zig:48.
    #[test]
    fn flash_next_grouped_shared_m5_default_is_off_and_m3_alone_opts_in() {
        assert!(!parse("metal", 17, None).unwrap());
        assert!(parse("metal", 15, None).unwrap());
        for generation in [0u32, 9, 10, 13, 14, 16, 18] {
            assert!(!parse("metal", generation, None).unwrap());
        }
    }
}
