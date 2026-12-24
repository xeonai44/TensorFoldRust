//! A family's prompt cache rules and copies from its `snap_*` declarations:
//! backend-neutral, for CUDA and Metal alike.
//!
//! Port of `zig/src/native/snap_rules.zig` (39 lines): Zig's `@hasDecl`
//! checks become a trait with defaults, so a family declares only what it has.

use crate::prompt_cache::{Saved, Snapshots, StoreError};
use tensorfold_core::profile;
use tensorfold_core::prompt_rules::{Rules, Warm};

/// A family's `snap_*` declarations as the prompt cache reads them.
///
/// Upstream: `snap_rules.zig:5  cacheRules`'s `@hasDecl(F, ...)` checks and
/// `:25  Snaps`'s vtable (a declaration a family lacks is a default here).
pub trait SnapFamily {
    /// `snap_lookahead` (1: any row, the head one token on).
    const LOOKAHEAD: u32 = 1;
    /// `warm_quiet`: a background reply's pass waits for its mark.
    const WARM_QUIET: bool = false;
    /// `warm_usable`.
    const WARM_USABLE: bool = false;
    /// `snap_fork` (opt-in, a family at a time after its device check).
    const FORK: bool = false;
    /// `snap_tail`: the profile setting that turns the tail on at "1".
    const TAIL: Option<&'static str> = None;
    /// `snap_intermediate`: a chunk-invariant family's opt-in ladder (tokens,
    /// most).
    const INTERMEDIATE: Option<(u32, u8)> = None;
    /// `snap_grid`: a planned family's own chunk rows.
    const GRID: Option<u32> = None;

    /// The most new storage a save at `at` takes.
    fn snap_bytes(&self, at: u32) -> u64;
    /// Copy the live state after `at` prompt tokens.
    fn snap_save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError>;
    /// Make the live state the saved one.
    fn snap_restore(
        &mut self,
        owner: *mut core::ffi::c_void,
        saved: &Saved,
    ) -> Result<(), StoreError>;
    /// Free a copy.
    fn snap_drop(&mut self, saved: Saved);
    /// The saved state's opaque pointer, for the backend's own restore (the
    /// port's `Saved` is a box, so the family bridges it).
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
    where
        Self: Sized;

    /// `snap_charged` (None: the bytes).
    fn snap_charged(&mut self, _saved: &Saved, at: u32) -> u64 {
        self.snap_bytes(at)
    }
    /// `snap_spare` (None: none).
    fn snap_spare(&mut self) -> u64 {
        0
    }
    /// `snap_trim` (None: none).
    fn snap_trim(&mut self, _room: u64) {}
    /// `snap_reuses` (None: never).
    fn snap_reuses(&mut self, _at: u32) -> bool {
        false
    }
}

/// A family's cache rules: any row the head one token on, then its own
/// declarations over that.
///
/// Upstream: `snap_rules.zig:6  pub fn cacheRules`.
pub fn cache_rules<F: SnapFamily>() -> Rules {
    let mut rules = Rules { lookahead: 1, min_prompt: 0, ..Rules::default() };
    rules.lookahead = F::LOOKAHEAD;
    if F::WARM_QUIET {
        rules.warm = Warm::Waits;
    }
    rules.warm_usable = F::WARM_USABLE;
    rules.fork = F::FORK; // opt-in, a family at a time after its device check
    if let Some(name) = F::TAIL {
        rules.tail = profile::lookup(name).is_some_and(|v| v == "1");
    }
    if let Some((tokens, most)) = F::INTERMEDIATE {
        // a chunk-invariant family's opt-in ladder of intermediate checkpoints
        rules.intermediate = tokens;
        rules.intermediate_most = most;
    }
    if let Some(grid) = F::GRID {
        rules.planned = true;
        rules.grid = grid;
    }
    rules
}

/// The family's `snap_*` copies as the tree's snapshot source.
///
/// Upstream: `snap_rules.zig:25  pub fn Snaps`.
pub struct Snaps<F: SnapFamily>(pub F);

impl<F: SnapFamily> Snapshots for Snaps<F> {
    fn bytes(&self, at: u32) -> u64 {
        self.0.snap_bytes(at)
    }
    fn save(
        &mut self,
        owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<Saved, StoreError> {
        self.0.snap_save(owner, at)
    }
    fn restore(
        &mut self,
        owner: *mut core::ffi::c_void,
        saved: &Saved,
    ) -> Result<(), StoreError> {
        self.0.snap_restore(owner, saved)
    }
    fn drop_saved(&mut self, saved: Saved) {
        self.0.snap_drop(saved);
    }
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
    where
        Self: Sized,
    {
        F::saved_ptr(saved)
    }
    fn charged(&mut self, saved: &Saved, at: u32) -> u64 {
        self.0.snap_charged(saved, at)
    }
    fn has_spare(&self) -> bool {
        true
    }
    fn has_trim(&self) -> bool {
        true
    }
    fn has_reuses(&self) -> bool {
        true
    }
    fn spare(&mut self) -> u64 {
        self.0.snap_spare()
    }
    fn trim(&mut self, room: u64) {
        self.0.snap_trim(room);
    }
    fn reuses(&mut self, at: u32) -> bool {
        self.0.snap_reuses(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct State {
        at: u32,
    }

    /// A family that keeps its states as their positions.
    #[derive(Default)]
    struct Family {
        live: u32,
        restored: Option<u32>,
        trimmed: u64,
    }

    impl SnapFamily for Family {
        const LOOKAHEAD: u32 = 2;
        const GRID: Option<u32> = Some(8);
        const TAIL: Option<&'static str> = Some("TF_SNAP_TEST_TAIL");

        fn snap_bytes(&self, _at: u32) -> u64 {
            100
        }
        fn snap_save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            self.live += 1;
            Ok(Box::new(State { at }))
        }
        fn snap_restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            saved: &Saved,
        ) -> Result<(), StoreError> {
            self.restored = saved.downcast_ref::<State>().map(|s| s.at);
            Ok(())
        }
        fn snap_drop(&mut self, _saved: Saved) {
            self.live -= 1;
        }
        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
        where
            Self: Sized,
        {
            saved.downcast_ref::<State>().unwrap() as *const State as *mut State
                as *mut core::ffi::c_void
        }
        fn snap_trim(&mut self, room: u64) {
            self.trimmed = room;
        }
    }

    /// Mirrors `cuda_snaps.zig`'s family rules: the declarations fill the
    /// rules over the any-row default, and the tail reads the profile setting.
    #[test]
    fn a_familys_declarations_fill_its_rules() {
        let rules = cache_rules::<Family>();
        assert_eq!((rules.lookahead, rules.min_prompt), (2, 0));
        assert_eq!((rules.planned, rules.grid), (true, 8));
        assert_eq!(rules.warm, Warm::Off);
        assert!(!rules.fork && !rules.warm_usable);
        // the tail switch: unset is off, "1" is on, anything else off
        let name = "TF_SNAP_TEST_TAIL";
        // Safety: this test is the only reader of the variable, and it restores it.
        unsafe {
            let before = std::env::var(name).ok();
            std::env::remove_var(name);
            assert!(!cache_rules::<Family>().tail);
            std::env::set_var(name, "1");
            assert!(cache_rules::<Family>().tail);
            std::env::set_var(name, "0");
            assert!(!cache_rules::<Family>().tail);
            match before {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
    }

    /// The vtable forwards every copy to the family, the optional ones to
    /// their defaults.
    #[test]
    fn the_snapshot_source_forwards_the_familys_copies() {
        let mut s = Snaps(Family::default());
        assert_eq!(s.bytes(4), 100);
        let saved = s.save(std::ptr::null_mut(), 4).unwrap();
        assert_eq!(s.0.live, 1);
        assert_eq!(s.charged(&saved, 4), 100); // the default is bytes
        s.restore(std::ptr::null_mut(), &saved).unwrap();
        assert_eq!(s.0.restored, Some(4));
        assert!(!s.reuses(4));
        assert_eq!(s.spare(), 0);
        s.trim(64);
        assert_eq!(s.0.trimmed, 64);
        assert!(!<Family as SnapFamily>::saved_ptr(&saved).is_null());
        s.drop_saved(saved);
        assert_eq!(s.0.live, 0);
    }
}
