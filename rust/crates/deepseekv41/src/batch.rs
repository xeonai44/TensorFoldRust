//! Batched decode windows over several slots: the host pure knobs of
//! `zig/src/families/deepseek_v41/batch.zig` (535 lines).
//!
//! The batch's forward/capture/graph code is the GPU target's and is outside
//! this workspace slice; the module's own host test (`batch.zig:533
//! test { _ = @import("batch_prof.zig"); }`) is already ported as
//! [`crate::batch_prof`].

/// With taps (drafts): each slot's taps rows of a round's earlier forwards,
/// `[S, seg_max, taps width]` bf16.
///
/// Upstream: `batch.zig:31  pub const taps_stash_role`.
pub const TAPS_STASH_ROLE: &str = "s.rows.taps";

/// `TF_DSV41_ROWS_CAP`'s default: rows one forward takes (a bucket).
///
/// Upstream: `batch.zig:34  pub fn capFromEnv`.
pub const DEFAULT_ROWS_CAP: u32 = 16;

/// The module's refusal (upstream `error.InvalidEnvironment` from the env
/// read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::environment::Error> for Error {
    fn from(_: tensorfold_core::environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// `TF_DSV41_ROWS_CAP`: rows one forward takes (a bucket; default 16).
///
/// Upstream: `batch.zig:34  pub fn capFromEnv`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a value outside the registered buckets.
pub fn cap_from_env() -> Result<u32, Error> {
    Ok(tensorfold_core::environment_read::read::<u32>(
        "TF_DSV41_ROWS_CAP",
        DEFAULT_ROWS_CAP,
    )?)
}

/// The env read over an injectable getter (the test seam).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a value outside the registered buckets.
pub fn cap_from_get(get: &dyn Fn(&str) -> Option<String>) -> Result<u32, Error> {
    let raw = get("TF_DSV41_ROWS_CAP");
    Ok(tensorfold_core::environment_read::value::<u32>(
        "TF_DSV41_ROWS_CAP",
        raw.as_deref(),
        DEFAULT_ROWS_CAP,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `batch.zig:533 test { _ = @import("batch_prof.zig"); }`: the
    /// imported host tests are live (they live in [`crate::batch_prof`]), and
    /// this module's role constant is pinned.
    #[test]
    fn batch_host_test_imports_batch_prof() {
        assert_eq!(TAPS_STASH_ROLE, "s.rows.taps");
        let prof = crate::batch_prof::WinProf::default();
        assert_eq!(prof.windows, 0);
        assert!(prof.ns.iter().all(|ns| *ns == 0));
    }

    /// Port-added: `TF_DSV41_ROWS_CAP` defaults to 16 and takes the registered
    /// bucket values only.
    #[test]
    fn port_added_cap_from_get_buckets() {
        assert_eq!(cap_from_get(&|_| None), Ok(16));
        assert_eq!(
            cap_from_get(&|_| Some("32".to_string())),
            Ok(32)
        );
        assert_eq!(cap_from_get(&|_| Some("9".to_string())), Err(Error::InvalidEnvironment));
    }
}
