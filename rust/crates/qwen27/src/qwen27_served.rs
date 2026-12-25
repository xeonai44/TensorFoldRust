//! Qwen3.8-27B on the lane host: the host-visible prompt-cache and room helpers.
//!
//! Port of `zig/src/native/qwen27_served.zig`'s host-testable surface
//! (lines 138-310): `keepEnd`, `takeRoom`, `cacheRules` and `Left`. The
//! Metal host, lane backend, startup and device wiring remain a device gap.

use crate::qwen27_resume::{checkpoint_fits, pin_reply_history};
use tensorfold_lanes::cache_modes;
use tensorfold_lanes::prompt_cache::{Rules, Snapshots, Store};
use tensorfold_lanes::stream::Stream;

/// The prompt bank may capture marks without splitting; only request starts are guaranteed cold cuts.
///
/// Upstream: `qwen27_served.zig:225  pub fn cacheRules`.
#[must_use]
pub fn cache_rules(chunk: u32, message_starts: u8) -> Rules {
    Rules {
        warm: tensorfold_core::prompt_rules::Warm::On,
        chunk,
        chunk_marks: false,
        message_starts,
        ..Default::default()
    }
}

/// A new slot's bytes against the room it found, plus the kept states' bytes freed since (their buffers' own sizes).
///
/// Upstream: `qwen27_served.zig:198  const Left`.
fn fits(free: usize, held: u64, store_held: u64, bytes: usize) -> bool {
    (free as u64)
        .saturating_add(held.saturating_sub(store_held))
        >= bytes as u64
}

/// Whether a new slot's `bytes` fit in `free`, once kept prompt states (never the one `restoring`) give theirs back.
///
/// Upstream: `qwen27_served.zig:186  pub fn takeRoom`.
///
/// `restoring` is the opaque saved pointer (`F::saved_ptr`) of the entry the
/// pass resumes, never evicted.
pub fn take_room<F: Snapshots>(
    cache: Option<&mut Store<F>>,
    free: usize,
    bytes: usize,
    restoring: Option<usize>,
    prompt: &[u32],
) -> bool {
    let Some(store) = cache else {
        return free >= bytes;
    };
    let held = store.held();
    let ok = store.give_back(restoring, prompt, |current| {
        fits(free, held, current, bytes)
    });
    let freed = held.saturating_sub(store.held());
    if freed > 0 {
        eprintln!(
            "Qwen3.8-27B: kept prompt states gave {:.1} GiB back for a stream's slot",
            tensorfold_core::cuda_kv_pool::to_gib(freed)
        );
    }
    if !ok {
        eprintln!(
            "Qwen3.8-27B: a slot needs {:.1} GiB and {:.1} GiB is free beside the weights and the margin: the request waits for a stream to end",
            tensorfold_core::cuda_kv_pool::to_gib(bytes as u64),
            tensorfold_core::cuda_kv_pool::to_gib(free as u64 + freed),
        );
    }
    ok
}

/// The reply-end snapshot, retaining a matching pre-reply cache state too when both fit.
///
/// Upstream: `qwen27_served.zig:127  pub fn keepEnd`.
pub fn keep_end<F: Snapshots>(store: &mut Store<F>, s: &Stream<'_>, stands: u32) {
    let prompt = s.prompt_len as u32;
    let tokens = &s.context;
    if tokens.len() == prompt as usize
        || stands + 1 < tokens.len() as u32
        || stands > tokens.len() as u32
    {
        return;
    }
    let spans = cache_modes::reply(s.decode_spans, prompt, stands);
    // an image prompt's rows go by their images (the request's cache key), as its lookups and marks do
    let mut keyed = tokens.clone();
    if s.key.len() == prompt as usize {
        keyed[..prompt as usize].copy_from_slice(s.key);
    }
    // Keep the history too when both copies fit; otherwise the reply end keeps its ordinary priority.
    let history = if s.history_len > 0 {
        let n = keyed.len().min(s.history_len as usize + 1);
        store.find(&keyed[..n], s.chunks, &spans)
    } else {
        None
    };
    let pin = history.and_then(|id| {
        let e = store.entry(id);
        if pin_reply_history(store, e, s.history_len, stands) {
            Some(id)
        } else {
            None
        }
    });
    let borrowed = pin.and_then(|id| store.reborrow(store.entry(id).serial));
    let previous_gen = store.request_gen();
    if s.reuse.generation != 0 {
        store.set_request_gen(s.reuse.generation);
    }
    let _ = store.keep_born(
        &keyed,
        prompt,
        stands,
        s as *const Stream<'_> as *mut core::ffi::c_void,
        s.chunks,
        &spans,
    );
    store.set_request_gen(previous_gen);
    if let Some(id) = borrowed {
        store.release(id);
    }
}

/// The constrained checkpoint hook's admission (upstream `Host.checkpoint`):
/// a fallback never displaces a kept state or spends room promised to later marks.
///
/// Upstream: `qwen27_served.zig:108  fn checkpoint`.
pub fn checkpoint_room<F: Snapshots>(
    store: &mut Store<F>,
    s: &Stream<'_>,
    at: u32,
) -> bool {
    let key = if !s.key.is_empty() { s.key } else { s.prompt() };
    checkpoint_fits(store, key, at, s.reuse.marks, s.decode_spans)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen27_resume::Standing;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_lanes::prompt_cache::{Saved, StoreError};
    use tensorfold_lanes::stream::{Reuse, Spec};

    struct FakeStates {
        live: Arc<AtomicUsize>,
    }

    impl Snapshots for FakeStates {
        fn bytes(&self, at: u32) -> u64 {
            u64::from(at) << 16
        }

        fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(at))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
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

    fn store_of(live: Arc<AtomicUsize>, rules: Rules, budget: u64) -> Store<FakeStates> {
        Store::new(FakeStates { live }, rules, budget)
    }

    /// Upstream: `qwen27_served_test.zig` "--prompt-cache-gib 40: a later 192k-token slot takes its room back from kept states, never the one it restores".
    #[test]
    fn prompt_cache_gib_40_a_later_192k_token_slot_takes_its_room_back_from_kept_states_never_the_one_it_restores() {
        let g: u64 = 1 << 30;
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live.clone(), Rules::default(), 40 * g);
        let mut tokens = vec![0u32; 200_000];
        for (k, at) in [100_000u32, 150_000, 190_000].into_iter().enumerate() {
            for (i, t) in tokens.iter_mut().enumerate() {
                *t = (k * 1_000_000 + i) as u32;
            }
            assert!(store.keep(&tokens[..at as usize + 1], at, std::ptr::null_mut(), &[], &[]));
        }
        let restoring = FakeStates::saved_ptr(&store.entries()[2].saved) as usize;
        let slot: usize = 12_900_000_000;
        assert!(!take_room::<FakeStates>(None, 4 * g as usize, slot, None, &tokens));
        assert!(take_room(Some(&mut store), 4 * g as usize, slot, Some(restoring), &tokens));
        assert_eq!(store.entries().len(), 1);
        assert_eq!(FakeStates::saved_ptr(&store.entries()[0].saved) as usize, restoring);
        assert!(!take_room(Some(&mut store), 0, 2 * slot, Some(restoring), &tokens));
        assert_eq!(live.load(Ordering::SeqCst), 1);
    }

    /// Upstream: `qwen27_served_test.zig` "a reply's end keeps its prompt's born: newest conversations precede redundant history under pressure".
    #[test]
    fn a_replys_end_keeps_its_prompts_born_newest_conversations_precede_redundant_history_under_pressure() {
        let at: u32 = 5000;
        for keep_others in [false, true] {
            for roomy in [false, true] {
                let rows: u64 = 3 * u64::from(at) + if roomy { 107 } else { 100 };
                let live = Arc::new(AtomicUsize::new(0));
                let mut store = store_of(
                    live.clone(),
                    Rules { warm: tensorfold_core::prompt_rules::Warm::On, ..Default::default() },
                    rows << 16,
                );
                store.set_keep_others(keep_others);
                let other: Vec<u32> = (0..at + 7).collect();
                assert!(store.keep(&other, at, std::ptr::null_mut(), &[], &[]));
                let tokens: Vec<u32> = (0..at + 107).map(|i| 1_000_000 + i).collect();
                let prompt = &tokens[..at as usize + 7];
                assert!(store.keep(prompt, at, std::ptr::null_mut(), &[], &[]));
                let mut s = Stream::init(Spec {
                    history_len: at,
                    ..Spec::new("reply", prompt, 100)
                });
                s.context.extend_from_slice(&tokens[at as usize + 7..]);
                keep_end(&mut store, &s, tokens.len() as u32);
                let newest_other = store.find(&other, &[], &[]);
                assert_eq!(newest_other.is_some(), roomy || keep_others);
                if let Some(id) = newest_other {
                    assert_eq!(store.entry(id).at, at);
                }
                let reply = store.entries()[store.entries().len() - 1].at;
                assert_eq!(reply, tokens.len() as u32);
                let born = store.entries()[store.entries().len() - 1].born;
                assert_eq!(born, at + 7);
                assert_eq!(store.entries().len(), if roomy { 3 } else { 2 });
                assert_eq!(store.entries().len(), live.load(Ordering::SeqCst));
                if roomy || !keep_others {
                    let history = store.find(prompt, &[], &[]).expect("history evicted");
                    assert_eq!(store.entry(history).at, at);
                    let plan = store.begin(prompt, at, &[], &[], std::ptr::null_mut(), &[]);
                    assert_eq!(plan.from, at);
                    assert_eq!(store.counts.hits, 1);
                } else {
                    assert!(store.find(prompt, &[], &[]).is_none());
                }
            }
        }
    }

    /// Upstream: `qwen27_served_test.zig` "Qwen27 interior state uses a guaranteed cold request cut".
    #[test]
    fn qwen27_interior_state_uses_a_guaranteed_cold_request_cut() {
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live, cache_rules(2048, 0), 32 << 30);
        let mut tokens = vec![7u32; 128 * 1024 + 64];
        let mut starts = Vec::new();
        let mut at: u32 = 2048;
        while (at as usize) < tokens.len() {
            starts.push(at);
            at += 2048;
        }
        let len = tokens.len() as u32;
        let p = store.begin_user(&tokens, len - 8, 16, len - 8, &[], &starts, std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, vec![16, 129024, len - 8]);
        for &m in &p.marks {
            assert!(store.keep(&tokens, m, std::ptr::null_mut(), &starts, &[]));
        }
        let last = tokens.len() - 512;
        tokens[last] += 1;
        let followup = store.begin_user(&tokens, len - 8, 16, len - 8, &[], &starts, std::ptr::null_mut(), &[]);
        assert_eq!(followup.from, 129024);
        assert!(store.held() <= store.budget());
    }

    /// Port-added: `keepEnd` restores the store's request generation after a reply keep.
    #[test]
    fn keep_end_restores_the_stores_request_generation_after_a_reply_keep() {
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live, Rules::default(), 1 << 30);
        store.set_request_gen(99);
        let tokens = vec![5u32; 120];
        let mut s = Stream::init(Spec::new("gen", &tokens[..100], 20));
        s.reuse = Reuse { generation: 7, ..Reuse::default() };
        s.context.extend_from_slice(&tokens[100..]);
        keep_end(&mut store, &s, 119);
        assert_eq!(store.request_gen(), 99);
        assert_eq!(store.entries().len(), 1);
    }

    /// Port-added: `keepEnd` and the checkpoint admission follow the slot's standing and marks.
    #[test]
    fn keep_end_keeps_the_reply_end_and_checkpoint_room_follows_the_streams_key_and_marks() {
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live, Rules { min_prompt: 0, ..Default::default() }, 1 << 30);
        let prompt = vec![1u32; 48];
        let mut s = Stream::init(Spec::new("reply", &prompt, 8));
        s.context.extend_from_slice(&[2, 3, 4, 5, 6, 7, 8, 9]);
        keep_end(&mut store, &s, 55);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.entries()[0].at, 55);
        let marks = [32u32];
        let s2 = Stream::init(Spec {
            reuse: Reuse { marks: &marks, ..Reuse::default() },
            ..Spec::new("chk", &prompt, 1)
        });
        assert!(checkpoint_room(&mut store, &s2, 32));
        let _ = Standing::default();
    }
}
