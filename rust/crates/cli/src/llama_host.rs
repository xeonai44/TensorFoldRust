//! Llama on Metal served by the lane host: the host-side drafter refusals and cache-fit callback.
//!
//! Port of `zig/src/native/llama.zig`'s host-visible rules (lines 181-314):
//! `drafterDir`, `undrafted`, `drafterRefusal`, `fitCache` and its tests.
//! The device model load, Metal backend and lane wiring are a device gap.

use crate::llama_config::{Config, Qualified, Role};
use tensorfold_engine::open::Open;
use tensorfold_lanes::prompt_cache::{Snapshots, Store};

/// The names of the checkpoints qualified for `role`, comma-separated.
///
/// Upstream: `llama.zig:224  fn qualifiedNames`.
#[must_use]
pub fn qualified_names(role: Role) -> String {
    let mut names = String::new();
    for q in &crate::llama_config::QUALIFIED {
        if q.role == role {
            if !names.is_empty() {
                names.push_str(", ");
            }
            names.push_str(q.name);
        }
    }
    names
}

/// --drafter's refusal for a target its drafts were not measured to pay for (Nanbeige4.3-33B-INT4 on the M5 Ultra).
///
/// Upstream: `llama.zig:236  fn undrafted`.
#[must_use]
pub fn undrafted(q: &Qualified) -> Option<String> {
    if q.drafted {
        return None;
    }
    Some(format!(
        "--drafter: {} is served without a drafter: its drafts were measured slower than decoding without them; serve it without --drafter",
        q.name
    ))
}

/// --drafter's directory when drafts are on; one width (bf16 as published), so --drafter-bits is unread, as in Gemma 4.
///
/// Upstream: `llama.zig:244  fn drafterDir`.
#[must_use]
pub fn drafter_dir<'a>(o: &Open<'a>) -> Option<&'a str> {
    if o.drafts { o.drafter } else { None }
}

/// Why a drafter cannot serve: tokens that are not the model's.
///
/// Upstream: `llama.zig:248  fn drafterRefusal`.
#[must_use]
pub fn drafter_refusal(dir: &str, target: &Config, drafter: &Config) -> Option<String> {
    let mut same = drafter.vocab <= target.vocab && drafter.eos_count == target.eos_count;
    if same {
        for &e in &drafter.eos[..drafter.eos_count] {
            if !target.is_eos(e) {
                same = false;
                break;
            }
        }
    }
    if !same {
        return Some(format!(
            "--drafter: {dir} does not share the model's tokens (vocabulary {} against {}, or other end tokens); a drafter is a smaller Llama on the served model's tokenizer",
            drafter.vocab, target.vocab
        ));
    }
    None
}

/// The host state `fitCache` reads (upstream `Host.cache` and `Host.cache_cap`).
pub struct CacheHost<S: Snapshots> {
    pub cache: Option<Store<S>>,
    pub cache_cap: u64,
}

/// Metal.room's fit: the kept states' budget is what the streams leave, at most the cap; the least valuable go first.
///
/// Upstream: `llama.zig:263  fn fitCache`.
///
/// `restoring` is the opaque saved pointer (`F::saved_ptr`) of the entry this pass
/// restores, never evicted.
pub fn fit_cache<S: Snapshots>(
    h: &mut CacheHost<S>,
    bytes: u64,
    restoring: Option<usize>,
    prompt: &[u32],
) {
    let Some(store) = h.cache.as_mut() else {
        return;
    };
    let budget = h.cache_cap.min(bytes);
    store.set_budget(budget);
    store.give_back(restoring, prompt, |held| held <= budget);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_engine::open::Open;
    use tensorfold_lanes::prompt_cache::{Rules, Saved, StoreError};

    struct CacheFixture {
        live: Arc<AtomicUsize>,
    }
    impl Snapshots for CacheFixture {
        fn bytes(&self, at: u32) -> u64 {
            100 + u64::from(at)
        }
        fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(at))
        }
        fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &Saved) -> Result<(), StoreError> {
            Ok(())
        }
        fn drop_saved(&mut self, _saved: Saved) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            saved
                .downcast_ref::<u32>()
                .map_or(std::ptr::null_mut(), |v| v as *const u32 as *mut core::ffi::c_void)
        }
    }
    fn fixture() -> CacheFixture {
        CacheFixture { live: Arc::new(AtomicUsize::new(0)) }
    }
    fn store_of(f: CacheFixture, rules: Rules, budget: u64) -> Store<CacheFixture> {
        Store::new(f, rules, budget)
    }

    /// Upstream: `llama.zig` "llama host: the default options serve the drafter, whatever --drafter-bits holds".
    #[test]
    fn the_default_options_serve_the_drafter_whatever_drafter_bits_holds() {
        let mut plain = Open::new(std::path::Path::new("m"), "llama");
        plain.drafter = Some("d");
        assert_eq!(plain.drafter_bits, 4);
        assert_eq!(drafter_dir(&plain), Some("d"));
        let mut bf16 = Open::new(std::path::Path::new("m"), "llama");
        bf16.drafter = Some("d");
        bf16.drafter_bits = 0;
        assert_eq!(drafter_dir(&bf16), Some("d"));
        let mut off = Open::new(std::path::Path::new("m"), "llama");
        off.drafter = Some("d");
        off.drafts = false;
        assert_eq!(drafter_dir(&off), None);
    }

    /// Upstream: `llama.zig` "llama host: --drafter is refused by name for Nanbeige4.3-33B-INT4 and served for the bf16 release".
    #[test]
    fn drafter_is_refused_by_name_for_nanbeige43_33b_int4_and_served_for_the_bf16_release() {
        for q in &crate::llama_config::QUALIFIED {
            if q.role != Role::Served {
                continue;
            }
            let why = undrafted(q);
            if q.name == "Nanbeige4.3-33B-INT4" {
                let why = why.expect("refused");
                assert!(why.contains("--drafter: Nanbeige4.3-33B-INT4 is served without a drafter"));
            } else {
                assert!(why.is_none());
            }
        }
    }

    /// Upstream: `llama.zig` "llama host: cache callback updates the owned store rather than a temporary value".
    #[test]
    fn cache_callback_updates_the_owned_store_rather_than_a_temporary_value() {
        let mut h = CacheHost {
            cache: Some(store_of(fixture(), Rules { min_prompt: 0, ..Default::default() }, 500)),
            cache_cap: 500,
        };
        fit_cache(&mut h, 200, None, &[]);
        assert_eq!(h.cache.as_ref().unwrap().budget(), 200);
        fit_cache(&mut h, 800, None, &[]);
        assert_eq!(h.cache.as_ref().unwrap().budget(), 500);
    }

    /// Upstream: `llama.zig` "llama host: cache callback evicts from the real store and preserves the restored entry".
    #[test]
    fn cache_callback_evicts_from_the_real_store_and_preserves_the_restored_entry() {
        let f = fixture();
        let live = f.live.clone();
        let mut h = CacheHost {
            cache: Some(store_of(f, Rules { min_prompt: 0, ..Default::default() }, 1000)),
            cache_cap: 1000,
        };
        let s = h.cache.as_mut().unwrap();
        assert!(s.keep(&[1, 1, 1, 1, 9], 4, std::ptr::null_mut(), &[], &[]));
        assert!(s.keep(&[2, 2, 2, 2, 2, 2, 9], 6, std::ptr::null_mut(), &[], &[]));
        assert_eq!(s.held(), 210);
        let kept = CacheFixture::saved_ptr(&s.entries()[0].saved) as usize;
        fit_cache(&mut h, 110, Some(kept), &[1, 1, 1, 1, 9]);
        let s = h.cache.as_ref().unwrap();
        assert_eq!(s.budget(), 110);
        assert_eq!(s.held(), 104);
        assert_eq!(s.entries().len(), 1);
        assert_eq!(CacheFixture::saved_ptr(&s.entries()[0].saved) as usize, kept);
        assert_eq!(live.load(Ordering::SeqCst), 1);
        assert_eq!(s.counts.evicted, 1);
        fit_cache(&mut h, 110, Some(kept), &[1, 1, 1, 1, 9]);
        assert_eq!(h.cache.as_ref().unwrap().counts.evicted, 1);
        fit_cache(&mut h, 0, None, &[]);
        let s = h.cache.as_ref().unwrap();
        assert_eq!(s.held(), 0);
        assert_eq!(s.entries().len(), 0);
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert_eq!(s.counts.evicted, 2);
    }

    /// Upstream: `llama.zig` "llama host: cache callback with no configured cache leaves no state to mutate".
    #[test]
    fn cache_callback_with_no_configured_cache_leaves_no_state_to_mutate() {
        let mut h: CacheHost<CacheFixture> = CacheHost { cache: None, cache_cap: 0 };
        fit_cache(&mut h, 0, None, &[]);
        assert!(h.cache.is_none());
    }
}
