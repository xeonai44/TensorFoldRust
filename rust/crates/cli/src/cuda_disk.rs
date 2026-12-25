//! Nemotron's CUDA kept states on disk (`--learn-conversations`): the store
//! open's option builder, the shared attach dispatch and the probe-cache input
//! key.
//!
//! Port of `zig/src/native/cuda_disk.zig`'s pure host rules (`open`,
//! `attachKept`'s staging/dispatch, `probeInputs`, and the `serves`/
//! `keptDisk` dispatch, lines 200-452). The device copy image, probe pass and
//! identity components ride the CUDA/Nemotron runtime layer.

use tensorfold_engine::open::{Open, Spill};
use tensorfold_core::persistence_policy;

/// `--checkpoint-slots`: the RAM store's states at most (`max(keep, 0)`).
///
/// Upstream: `disk_spill.zig:7  pub fn slots` (reached by `cuda_disk.open`).
#[must_use]
pub fn slots(o: &Open<'_>) -> Option<usize> {
    o.keep.map(|n| n.max(0) as usize)
}

/// GiB as bytes, truncating (`@intFromFloat(g * (1 << 30))`).
///
/// Upstream: `cuda_disk.zig:309  const gibs`.
#[must_use]
pub fn gib_bytes(g: f64) -> u64 {
    (g * (1u64 << 30) as f64) as u64
}

/// The rows store options `open(o, root, id, ...)` builds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowsOpen {
    pub root: String,
    pub identity: u64,
    pub cap: u64,
    pub floor: u64,
    pub daily: u64,
    pub max_age_s: u64,
    pub reclaim_others: bool,
    pub lookahead: u32,
    pub planned: bool,
    pub grid: u32,
    pub spill: Spill,
    pub slots: Option<usize>,
    pub staging_bytes: Option<u64>,
    pub longest: u32,
}

/// The store's options: `--learn-*` capacities, the store's rules, `--spill-gib`
/// and `--checkpoint-slots`; `staging` overrides the store's default permit
/// when a module declares one; `longest` prices a whole state at the served
/// window.
///
/// Upstream: `cuda_disk.zig:293  fn open`.
#[must_use]
#[allow(clippy::too_many_arguments)] // upstream's open(o, root, id, ...) carries the same eight inputs
pub fn open_options(
    o: &Open<'_>,
    root: &str,
    identity: u64,
    lookahead: u32,
    planned: bool,
    grid: u32,
    staging: Option<u64>,
    longest: u32,
) -> RowsOpen {
    RowsOpen {
        root: root.to_string(),
        identity,
        cap: gib_bytes(o.learn_gib),
        floor: gib_bytes(o.learn_min_free_gib),
        daily: gib_bytes(o.learn_daily_gib),
        max_age_s: o.learn_max_age_s,
        reclaim_others: o.learn_reclaim_others,
        lookahead,
        planned,
        grid,
        spill: o.spill,
        slots: slots(o),
        staging_bytes: staging,
        longest,
    }
}

/// The staging permit for a disk module that declares `staging` or leaves the
/// store's default.
///
/// Upstream: `cuda_disk.zig:280  fn stagingOf`.
#[must_use]
pub fn staging_of(declared: Option<u64>, default: u64) -> u64 {
    declared.unwrap_or(default)
}

/// What `attachKept` does for a disk module: a module that declares `attach`
/// opens the store itself; otherwise the shared path probes and opens it.
///
/// Upstream: `cuda_disk.zig:257  pub fn attachKept`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachPath {
    ModuleOwn,
    Shared,
}

#[must_use]
pub fn attach_path(has_attach: bool) -> AttachPath {
    if has_attach { AttachPath::ModuleOwn } else { AttachPath::Shared }
}

/// The qwen probe cache's lookup key: the resolved policy key extended with
/// the prompt files' hash (`cuda_kept.promptHash`).
///
/// Upstream: `cuda_disk.zig:445  fn probeInputs`.
#[must_use]
pub fn probe_inputs(policy: u64, prompted: u64) -> u64 {
    persistence_policy::extend(policy, "qwen-probe-cache-inputs-v1", &[prompted])
}

/// The disk module of a family's kept states: Nemotron's own or a `kept_disk`
/// declaration; `None` for a family without one.
///
/// Upstream: `cuda_disk.zig:250  pub fn keptDisk` (the declaration choice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptDisk {
    KeptView,
    Family,
    None,
}

#[must_use]
pub fn kept_disk(has_kept_view: bool, has_kept_disk: bool) -> KeptDisk {
    if has_kept_view {
        KeptDisk::KeptView
    } else if has_kept_disk {
        KeptDisk::Family
    } else {
        KeptDisk::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn open<'a>(model_type: &'a str) -> Open<'a> {
        Open::new(Path::new("d"), model_type)
    }

    /// Mirrors `cuda_disk.zig` "CUDA disk open: --spill-gib's mode and --checkpoint-slots reach the store".
    #[test]
    fn cuda_disk_open_spill_gib_mode_and_checkpoint_slots_reach_the_store() {
        for (mode, keep) in [(Spill::Evicted, Some(3)), (Spill::Finish, None)] {
            let mut o = open("nemotron_h");
            o.keep = keep;
            o.learn = Some("/learn");
            o.learn_conversations = true;
            o.spill = mode;
            let opts = open_options(&o, "/learn", 7, 1, false, 0, Some(3 << 30), 0);
            assert_eq!(opts.spill, mode);
            assert_eq!(opts.staging_bytes, Some(3 << 30));
            assert_eq!(opts.slots, keep.map(|n| n as usize));
            assert_eq!(opts.identity, 7);
            assert_eq!(opts.cap, gib_bytes(o.learn_gib));
        }
    }

    /// Mirrors `cuda_disk.zig` "CUDA disk open: attachKept passes a disk module's staging permit, else the store's default".
    #[test]
    fn cuda_disk_open_attach_kept_passes_a_disk_modules_staging_permit_else_the_stores_default() {
        assert_eq!(staging_of(None, 1 << 30), 1 << 30);
        assert_eq!(staging_of(Some(3 << 30), 1 << 30), 3 << 30);
        assert_eq!(attach_path(true), AttachPath::ModuleOwn);
        assert_eq!(attach_path(false), AttachPath::Shared);
        assert_eq!(kept_disk(true, false), KeptDisk::KeptView);
        assert_eq!(kept_disk(false, true), KeptDisk::Family);
        assert_eq!(kept_disk(false, false), KeptDisk::None);
    }

    /// Mirrors `cuda_disk.zig` "probe cache: lookup binds the declared drafter and config before the cached probe".
    #[test]
    fn probe_cache_lookup_binds_the_declared_drafter_and_config_before_the_cached_probe() {
        let a = probe_inputs(65, 100);
        let b = probe_inputs(65, 101);
        let c = probe_inputs(66, 100);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_eq!(a, probe_inputs(65, 100));
        // the policy extension's own words are part of the key
        assert_ne!(a, persistence_policy::extend(65, "other", &[100]));
    }
}
