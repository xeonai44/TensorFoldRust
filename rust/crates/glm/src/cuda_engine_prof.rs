//! GLM profiler lifetime operation used by unwind and close.
//!
//! Port of the host helpers of `zig/src/families/glm/cuda_engine_prof.zig`
//! (23 lines): `heatRoot` (`TF_HEAT_ROOT`, empty/unset falling back to
//! `heat.default_root`) and `verifyLabel` (`verify N rows`, capped at eight).
//! `freeProfs` walks the CUDA `Engine`'s `profs`/`prompt_profs` slots, which
//! are device-engine fields and stay a documented gap.

use tensorfold_core::environment_read::{Process, ReadEnvironment};
use tensorfold_core::heat::DEFAULT_ROOT;

/// `TF_HEAT_ROOT`'s zones folder, else `heat.default_root` (`cuda_engine_prof.zig:15
/// pub fn heatRoot`).
#[must_use]
pub fn heat_root() -> String {
    heat_root_with(&Process)
}

/// The injectable form of [`heat_root`]: unset or empty text is
/// `heat.default_root` (`cuda_engine_prof.zig:16-17`).
#[must_use]
pub fn heat_root_with<E: ReadEnvironment>(env: &E) -> String {
    match env.get("TF_HEAT_ROOT") {
        Some(s) if !s.is_empty() => s,
        _ => DEFAULT_ROOT.to_string(),
    }
}

/// The profiler label of a shared verify `rows` rows wide, capped at eight
/// (`cuda_engine_prof.zig:20  pub fn verifyLabel`).
///
/// # Panics
/// `rows == 0`: upstream's `@min(rows, l.len) - 1` underflows.
#[must_use]
pub fn verify_label(rows: usize) -> &'static str {
    const LABELS: [&str; 8] = [
        "verify 1 row",
        "verify 2 rows",
        "verify 3 rows",
        "verify 4 rows",
        "verify 5 rows",
        "verify 6 rows",
        "verify 7 rows",
        "verify 8 rows",
    ];
    let at = rows
        .min(LABELS.len())
        .checked_sub(1)
        .expect("verifyLabel rows underflow");
    LABELS[at]
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(Option<&'static str>);
    impl ReadEnvironment for Fake {
        fn get(&self, name: &str) -> Option<String> {
            (name == "TF_HEAT_ROOT")
                .then(|| self.0.map(str::to_owned))
                .flatten()
        }
    }

    /// Port-added: upstream `cuda_engine_prof.zig` has no inline test; pins
    /// `heatRoot`'s unset/empty/value branches.
    #[test]
    fn heat_root_takes_the_switch_or_the_default_when_unset_or_empty() {
        assert_eq!(DEFAULT_ROOT, heat_root_with(&Fake(None)));
        assert_eq!(DEFAULT_ROOT, heat_root_with(&Fake(Some(""))));
        assert_eq!(
            "/tmp/glm-zones",
            heat_root_with(&Fake(Some("/tmp/glm-zones")))
        );
    }

    /// Port-added: `verifyLabel` names one to eight rows and caps past eight.
    #[test]
    fn verify_label_names_one_to_eight_rows_and_caps_past_eight() {
        assert_eq!("verify 1 row", verify_label(1));
        assert_eq!("verify 2 rows", verify_label(2));
        assert_eq!("verify 8 rows", verify_label(8));
        assert_eq!("verify 8 rows", verify_label(9));
        assert_eq!("verify 8 rows", verify_label(usize::MAX));
    }

    #[test]
    #[should_panic(expected = "verifyLabel rows underflow")]
    fn verify_label_zero_panics_like_the_upstream_underflow() {
        let _ = verify_label(0);
    }
}
