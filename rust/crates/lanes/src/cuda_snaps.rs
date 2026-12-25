//! A CUDA family's prompt cache rules, budget and copies from the family's
//! `snap_*` declarations.
//!
//! Port of `zig/src/native/cuda_snaps.zig` (287 lines). `cache_rules` and
//! `Snaps` are the existing `snap_rules` port; this module adds the CUDA
//! request-start and wait rules over the same family trait.

pub use crate::snap_rules::{cache_rules, SnapFamily, Snaps};
use tensorfold_core::environment_read;
use tensorfold_core::profile;
use tensorfold_core::prompt_rules::Rules;

/// The extra declarations `cuda_snaps.zig` reads past `SnapFamily`.
pub trait CudaSnapFamily: SnapFamily {
    /// The family's own wait before a warm pass's first chunk (0: none).
    const WARM_QUIET_NS: u64 = 0;
    /// `snap_cut_invariant`: rows do not depend on where a pass cuts.
    const SNAP_CUT_INVARIANT: bool = false;
    /// `prompt_rows`: the family's static prompt pass size.
    const PROMPT_ROWS: u32 = 0;
    /// `request_starts`: the family offers message-start cuts.
    const REQUEST_STARTS: bool = false;
    /// The profile setting that turns request starts on (None: no switch).
    const REQUEST_STARTS_SWITCH: Option<&'static str> = None;
    /// `request_starts_default_on`: starts on when the switch is unset.
    const REQUEST_STARTS_DEFAULT_ON: bool = false;
    /// `request_min_chunk`: spacing of opted-in message starts.
    const REQUEST_MIN_CHUNK: Option<u32> = None;
    /// `snap_repeat_min`: repeated raw prompts keep near their end.
    const REPEAT_MIN: Option<u32> = None;
    /// `snap_ready`: bytes the family sets aside for its states.
    const SNAP_READY: bool = false;
}

/// The family's own wait before a warm pass's first chunk (0: it declares
/// none).
///
/// Upstream: `cuda_snaps.zig:10  pub fn warmQuiet`.
#[must_use]
pub fn warm_quiet<F: CudaSnapFamily>() -> u64 {
    F::WARM_QUIET_NS
}

/// Native CUDA families own their grid, independently of the server's
/// template chunk starts.
///
/// Upstream: `cuda_snaps.zig:15  pub fn passRules`.
#[must_use]
pub fn pass_rules<F: CudaSnapFamily>(prompt_rows: u32) -> Rules {
    let mut rules = cache_rules::<F>();
    rules.chunk = prompt_rows;
    if let Some(min) = F::REPEAT_MIN {
        rules.repeat_min = match std::env::var("TF_FLASHNEXT_REPEAT_CACHE") {
            Ok(v) => {
                if v == "0" {
                    0
                } else {
                    min
                }
            }
            Err(_) => min,
        };
    }
    // Opt-in until a served A/B shows the extra marks pay:
    // TF_PROMPT_INTERMEDIATE=1 enables the family's ladder.
    if rules.intermediate > 0
        && !environment_read::read::<bool>("TF_PROMPT_INTERMEDIATE", false).unwrap_or(false)
    {
        rules.intermediate = 0;
    }
    // A chunk-invariant family resumes at every request start, so its cache
    // cuts there too; others keep it off.
    if !F::SNAP_CUT_INVARIANT {
        rules.chunk_starts = false;
    }
    rules
}

/// Request-start spacing: invariant families use their grid; other families
/// retain their opt-in switch.
///
/// Upstream: `cuda_snaps.zig:29  pub fn requestStep`.
#[must_use]
pub fn request_step<F: CudaSnapFamily>() -> u32 {
    if F::SNAP_CUT_INVARIANT {
        return F::GRID.unwrap_or(F::PROMPT_ROWS);
    }
    let Some(switch) = F::REQUEST_STARTS_SWITCH else {
        return 0; // each family names its own opt-in, so it turns on alone
    };
    request_step_for::<F>(profile::lookup(switch).as_deref())
}

/// An invariant family keeps every message start (1); an opted-in family
/// keeps each or its `request_min_chunk` apart.
///
/// Upstream: `cuda_snaps.zig:39  pub fn requestMinimum`.
#[must_use]
pub fn request_minimum<F: CudaSnapFamily>() -> u32 {
    if F::SNAP_CUT_INVARIANT {
        return 1;
    }
    if request_step::<F>() == 0 {
        return 256;
    }
    F::REQUEST_MIN_CHUNK.unwrap_or(1)
}

/// Only exact 1 turns message starts on; the family's
/// `request_starts_default_on` cannot override an explicit other value.
///
/// Upstream: `cuda_snaps.zig:47  pub fn requestStepFor`.
#[must_use]
pub fn request_step_for<F: CudaSnapFamily>(value: Option<&str>) -> u32 {
    match value {
        Some(v) => {
            if v != "1" {
                return 0;
            }
        }
        None => {
            if !F::REQUEST_STARTS_DEFAULT_ON {
                return 0;
            }
        }
    }
    if F::REQUEST_STARTS {
        F::GRID.unwrap_or(0)
    } else {
        0
    }
}

/// A family's own `snap_ready` hook (upstream `F.snap_ready(target, cache)`).
pub trait SnapReady {
    fn snap_ready(&self, cache: u64) -> Result<u64, String>;
}

/// The cache's bytes less what the family sets aside for its states
/// (`snap_ready`, as Nemotron's spare buffers).
///
/// Upstream: `cuda_snaps.zig:56  pub fn cacheBudget`.
///
/// # Errors
/// The family's `snap_ready` error, or `CacheUnderflow` when the reserve is
/// past the cache.
pub fn cache_budget<F: CudaSnapFamily, T: SnapReady>(target: &T, cache: u64) -> Result<u64, String> {
    if !F::SNAP_READY {
        return Ok(cache);
    }
    let ready = target.snap_ready(cache)?;
    cache.checked_sub(ready).ok_or_else(|| "CacheUnderflow".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Saved, StoreError};
    use tensorfold_core::prompt_rules::Warm;

    /// A family that keeps no rows of its own; tests fill the declarations.
    #[derive(Default)]
    struct Family;
    impl SnapFamily for Family {
        const LOOKAHEAD: u32 = 1;
        fn snap_bytes(&self, _at: u32) -> u64 {
            0
        }
        fn snap_save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Err(StoreError::Unsupported)
        }
        fn snap_restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn snap_drop(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }
    impl CudaSnapFamily for Family {}

    struct Glm;
    impl SnapFamily for Glm {
        const GRID: Option<u32> = Some(2048);
        fn snap_bytes(&self, _at: u32) -> u64 {
            0
        }
        fn snap_save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Err(StoreError::Unsupported)
        }
        fn snap_restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn snap_drop(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }
    impl CudaSnapFamily for Glm {
        const PROMPT_ROWS: u32 = 2048;
        const REQUEST_STARTS: bool = true;
        const REQUEST_STARTS_SWITCH: Option<&'static str> = Some("TF_GLM_REQUEST_STARTS");
        const REQUEST_MIN_CHUNK: Option<u32> = Some(256);
    }

    struct WarmFamily;
    impl SnapFamily for WarmFamily {
        const WARM_QUIET: bool = true;
        fn snap_bytes(&self, _at: u32) -> u64 {
            0
        }
        fn snap_save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Err(StoreError::Unsupported)
        }
        fn snap_restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn snap_drop(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }
    impl CudaSnapFamily for WarmFamily {
        const WARM_QUIET_NS: u64 = 1;
    }

    struct Ladder;
    impl SnapFamily for Ladder {
        const INTERMEDIATE: Option<(u32, u8)> = Some((8192, 4));
        fn snap_bytes(&self, _at: u32) -> u64 {
            0
        }
        fn snap_save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Err(StoreError::Unsupported)
        }
        fn snap_restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn snap_drop(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }
    impl CudaSnapFamily for Ladder {}

    /// Upstream: `cuda_snaps.zig` "a family with snap_grid keeps on its chunk
    /// starts, any other at any row as Nemotron does" (the declaration half;
    /// the Store marks half rides `prompt_cache`'s mirrored tests).
    #[test]
    fn a_family_with_snap_grid_keeps_on_its_chunk_starts_any_other_at_any_row() {
        let any = cache_rules::<Family>();
        assert!(!any.planned && any.min_prompt == 0 && any.lookahead == 1 && any.warm == Warm::Off);
        assert_eq!(cache_rules::<WarmFamily>().warm, Warm::Waits);
        assert_eq!(cache_rules::<Glm>().warm, Warm::Off);
        assert!(!any.planned && any.intermediate == 0);
        let ladder = cache_rules::<Ladder>();
        assert_eq!(ladder.intermediate, 8192);
        assert_eq!(ladder.intermediate_most, 4);
        assert_eq!(warm_quiet::<WarmFamily>(), 1);
        assert_eq!(warm_quiet::<Family>(), 0);
        assert_eq!(warm_quiet::<Glm>(), 0);
    }

    /// Upstream: `cuda_snaps.zig` "the ladder stays off unless
    /// TF_PROMPT_INTERMEDIATE is set".
    #[test]
    fn the_ladder_stays_off_unless_tf_prompt_intermediate_is_set() {
        // Safety: this test is the only reader/writer of the variable and restores it.
        unsafe {
            let before = std::env::var("TF_PROMPT_INTERMEDIATE").ok();
            std::env::remove_var("TF_PROMPT_INTERMEDIATE");
            assert_eq!(pass_rules::<Ladder>(512).intermediate, 0);
            std::env::set_var("TF_PROMPT_INTERMEDIATE", "0");
            assert_eq!(pass_rules::<Ladder>(512).intermediate, 0);
            std::env::set_var("TF_PROMPT_INTERMEDIATE", "1");
            assert_eq!(pass_rules::<Ladder>(512).intermediate, 8192);
            match before {
                Some(v) => std::env::set_var("TF_PROMPT_INTERMEDIATE", v),
                None => std::env::remove_var("TF_PROMPT_INTERMEDIATE"),
            }
        }
    }

    /// Upstream: `cuda_snaps.zig` "only a family whose passes cut at request
    /// starts asks the server for them".
    #[test]
    fn only_a_family_whose_passes_cut_at_request_starts_asks_the_server_for_them() {
        struct Grid;
        impl SnapFamily for Grid {
            const GRID: Option<u32> = Some(2048);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Grid {}
        struct Qwen;
        impl SnapFamily for Qwen {
            const GRID: Option<u32> = Some(4096);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Qwen {
            const REQUEST_STARTS: bool = true;
        }
        assert_eq!(request_step_for::<Grid>(Some("1")), 0);
        assert_eq!(request_step_for::<Family>(Some("1")), 0);
        struct Glm2;
        impl SnapFamily for Glm2 {
            const GRID: Option<u32> = Some(2048);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Glm2 {
            const REQUEST_STARTS: bool = true;
        }
        assert_eq!(request_step_for::<Glm2>(Some("1")), 2048);
        assert_eq!(request_step_for::<Qwen>(Some("1")), 4096);
    }

    /// Upstream: `cuda_snaps.zig` "request starts: snap_cut_invariant: a
    /// chunk-invariant family keeps every message start by default".
    #[test]
    fn request_starts_snap_cut_invariant_keeps_every_message_start_by_default() {
        struct Nemotron;
        impl SnapFamily for Nemotron {
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Nemotron {
            const SNAP_CUT_INVARIANT: bool = true;
            const PROMPT_ROWS: u32 = 2048;
        }
        struct WithGrid;
        impl SnapFamily for WithGrid {
            const GRID: Option<u32> = Some(4096);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for WithGrid {
            const SNAP_CUT_INVARIANT: bool = true;
            const PROMPT_ROWS: u32 = 2048;
            const REQUEST_MIN_CHUNK: Option<u32> = Some(256); // ignored: invariant keeps every start
        }
        assert_eq!(request_step::<Nemotron>(), 2048);
        assert_eq!(request_step::<WithGrid>(), 4096);
        assert_eq!(request_minimum::<Nemotron>(), 1);
        assert_eq!(request_minimum::<WithGrid>(), 1);
        assert!(pass_rules::<Nemotron>(2048).chunk_starts);
        assert!(pass_rules::<WithGrid>(4096).chunk_starts);
    }

    /// Upstream: `cuda_snaps.zig` "request starts: unset keeps CUDA's main
    /// prefill contract (starts default-on), explicit 0 turns them off".
    #[test]
    fn request_starts_unset_keeps_cudas_main_prefill_contract_and_zero_turns_them_off() {
        struct Qwen;
        impl SnapFamily for Qwen {
            const GRID: Option<u32> = Some(4096);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Qwen {
            const REQUEST_STARTS: bool = true;
            const REQUEST_STARTS_DEFAULT_ON: bool = true;
        }
        assert_eq!(request_step_for::<Qwen>(None), 4096);
        assert_eq!(request_step_for::<Qwen>(Some("0")), 0);
    }

    /// Upstream: `cuda_snaps.zig` "request starts: opt in is explicit,
    /// eligible and independent of cache rules".
    #[test]
    fn request_starts_opt_in_is_explicit_eligible_and_independent_of_cache_rules() {
        struct Qwen;
        impl SnapFamily for Qwen {
            const GRID: Option<u32> = Some(4096);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Qwen {
            const REQUEST_STARTS: bool = true;
            const REQUEST_STARTS_DEFAULT_ON: bool = true;
        }
        struct Disabled;
        impl SnapFamily for Disabled {
            const GRID: Option<u32> = Some(4096);
            fn snap_bytes(&self, _: u32) -> u64 {
                0
            }
            fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
                Err(StoreError::Unsupported)
            }
            fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
                Ok(())
            }
            fn snap_drop(&mut self, _: Saved) {}
            fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
        }
        impl CudaSnapFamily for Disabled {}
        assert_eq!(request_step_for::<Qwen>(None), 4096);
        for v in [Some(""), Some("0"), Some("off"), Some("on"), Some("true"), Some("2")] {
            assert_eq!(request_step_for::<Qwen>(v), 0, "{v:?}");
        }
        assert_eq!(request_step_for::<Qwen>(Some("1")), 4096);
        assert_eq!(request_step_for::<Disabled>(Some("1")), 0);
        let before = cache_rules::<Qwen>();
        let _ = request_step_for::<Qwen>(Some("1"));
        assert_eq!(before, cache_rules::<Qwen>());
        assert_eq!(
            profile::entry(profile::Switch::TfQwenRequestStarts).class,
            profile::Class::Arithmetic
        );
    }

    struct Ready(u64);
    impl SnapReady for Ready {
        fn snap_ready(&self, cache: u64) -> Result<u64, String> {
            if self.0 > cache {
                Err("SnapReadyPastCache".into())
            } else {
                Ok(self.0)
            }
        }
    }
    struct WithReady;
    impl SnapFamily for WithReady {
        fn snap_bytes(&self, _: u32) -> u64 {
            0
        }
        fn snap_save(&mut self, _: *mut core::ffi::c_void, _: u32) -> Result<Saved, StoreError> {
            Err(StoreError::Unsupported)
        }
        fn snap_restore(&mut self, _: *mut core::ffi::c_void, _: &Saved) -> Result<(), StoreError> {
            Ok(())
        }
        fn snap_drop(&mut self, _: Saved) {}
        fn saved_ptr(_: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }
    impl CudaSnapFamily for WithReady {
        const SNAP_READY: bool = true;
    }

    /// Port-added walk: a family's `snap_ready` reserve subtracts from the
    /// cache only when it declares the hook.
    #[test]
    fn cache_budget_subtracts_the_familys_reserve_only_when_declared() {
        assert_eq!(cache_budget::<Family, _>(&Ready(999), 100), Ok(100));
        assert_eq!(cache_budget::<WithReady, _>(&Ready(30), 100), Ok(70));
        assert_eq!(
            cache_budget::<WithReady, _>(&Ready(101), 100),
            Err("SnapReadyPastCache".into())
        );
    }
}
