//! TF_KV_SHARE: GLM's side of the shared prompt store (native/cuda_prompt_pages.zig) over rank 0's KV pages.
//!
//! Port of `zig/src/families/glm/cuda_share.zig` (164 lines). The pure
//! admission and advice functions are ported; the engine/store attachment
//! helpers (`of`, `begin`, `Keeps`, `marks`, `images`) depend on the CUDA
//! engine's paged sequences and the prompt store's vtable and stay in the
//! device tranche.

use tensorfold_core::kv_pool::{self, Budget, Layout};
use tensorfold_lanes::stream::Image;

/// Image passes require the server's content key; text without a key retains its token identity.
///
/// Upstream: `cuda_share.zig:12  pub fn cacheKey` (the stream's fields as slices).
pub fn cache_key<'a>(
    key: &'a [u32],
    prompt: &'a [u32],
    images: &[Image<'_>],
) -> Option<&'a [u32]> {
    if !key.is_empty() {
        if key.len() == prompt.len() {
            return Some(key);
        }
        return None;
    }
    if images.is_empty() { Some(prompt) } else { None }
}

/// Whether a stream's prompt may be kept in the shared store (cuda_share.zig:19 cacheable).
pub fn cacheable(
    key: &[u32],
    prompt: &[u32],
    images: &[Image<'_>],
    prompt_logprobs: bool,
    untaught: bool,
    embedding: bool,
) -> bool {
    !prompt_logprobs
        && !untaught
        && !embedding
        && cache_key(key, prompt, images).is_some()
}

/// The store's advice for a startup plan (upstream's anonymous struct return).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Advice {
    pub states: usize,
    pub gib: Option<u64>,
    pub most: usize,
}

/// Below 4 states a stream: that many, the --prompt-cache-gib they need beside TF_KV_SHARE (null: none), and the most.
///
/// Upstream: `cuda_share.zig:23  pub fn advice`.
pub fn advice(
    states: usize,
    parallel: usize,
    l: &Layout,
    planned: Option<Budget>,
) -> Option<Advice> {
    let want = 4 * parallel;
    if states >= want {
        return None;
    }
    let Some(b) = planned else {
        return Some(Advice {
            states: want,
            gib: Some(kv_pool::holding_gib(want, l.snap_bytes)),
            most: want,
        });
    };
    let mut named = b; // TF_KV_SHARE=want: its slots come before the windows past the engine's own (kv_pool.plan)
    named.snaps = Some(want);
    if !b.asked {
        named.cache = u64::MAX; // and an unasked cache is sized after them (budgetOf)
    }
    if kv_pool::plan(l, &named).is_ok_and(|p| p.snaps >= want) {
        return Some(Advice {
            states: want,
            gib: None,
            most: want,
        });
    }
    let h = kv_pool::holding(l, &b, want);
    Some(Advice {
        states: want,
        gib: h.0,
        most: h.1,
    })
}

/// More kept states than a startup plan sets slots aside for (kv_pool.most_snaps): refused by name at start.
///
/// Upstream: `cuda_share.zig:41  pub fn tooMany`.
pub fn too_many(states: usize) -> bool {
    states > kv_pool::MOST_SNAPS
}

/// TF_GLM_KV_SHARE is TF_KV_SHARE now: a value that asked for a store is refused; empty and 0 asked for none.
///
/// Upstream: `cuda_share.zig:49  pub fn moved`.
pub fn moved(v: &str) -> bool {
    !v.is_empty() && v.parse::<usize>().unwrap_or(1) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn under_4_planned_states_a_glm_stream_the_advice_names_4_a_stream_and_a_cache_only_if_they_need_it() {
        // upstream cuda_share.zig:56
        let mib: u64 = 1 << 20;
        let g: u64 = 1 << 30;
        let l = Layout {
            fixed_bytes: 340 * mib,
            token_bytes: 13_056,
            page_tokens: 512,
            snap_bytes: 180 * mib,
            ..Layout::default()
        };
        assert_eq!(None, advice(16, 4, &l, None));
        let a = advice(13, 4, &l, None).unwrap();
        assert_eq!(16, a.states);
        assert_eq!(Some(3), a.gib);
        assert_eq!(32, advice(0, 8, &l, None).unwrap().states);
        let tight = Budget {
            room: 16 * g + g / 2,
            engine: 0,
            lanes: 4,
            fixed: true,
            cache: 16 * g,
            snaps: Some(16),
            window: 1_048_576 + 8,
            engine_paged: true,
            slots_only: true,
            ..Budget::default()
        };
        let t = advice(15, 4, &l, Some(tight)).unwrap();
        assert_eq!(None, t.gib);
        assert_eq!(15, t.most);
        let mut wide = tight;
        wide.room = 24 * g;
        let w = advice(15, 4, &l, Some(wide)).unwrap();
        assert_eq!(None, w.gib);
        assert_eq!(16, w.most);
        let mut strip = tight;
        strip.room = 16 * g + 11 * g / 16;
        assert_eq!(None, advice(15, 4, &l, Some(strip)).unwrap().gib);
        let now3 = Layout {
            fixed_bytes: 327 * mib,
            token_bytes: 13_056,
            page_tokens: 512,
            snap_bytes: 168 * mib,
            ..Layout::default()
        };
        let eight = Budget {
            room: 41 * g + 992 * mib,
            engine: 0,
            lanes: 8,
            fixed: true,
            cache: 3 * g / 2,
            snaps: Some(8),
            window: 1_048_576 + 8,
            engine_paged: true,
            slots_only: true,
            ..Budget::default()
        };
        let j = advice(8, 8, &now3, Some(eight)).unwrap();
        assert_eq!(None, j.gib);
        assert_eq!(32, j.most);
        let mut small = eight;
        small.snaps = Some(32);
        small.asked = true;
        small.cache = 2 * g;
        assert_eq!(12, kv_pool::plan(&now3, &small).unwrap().snaps);
        assert_eq!(Some(6), advice(12, 8, &now3, Some(small)).unwrap().gib);
    }

    #[test]
    fn up_to_64_states_is_a_plans_65_is_refused() {
        // upstream cuda_share.zig:94
        assert!(!too_many(64) && too_many(65) && !too_many(0));
    }

    #[test]
    fn tf_glm_kv_share_a_count_or_anything_else_is_refused_empty_and_0_asked_for_nothing() {
        // upstream cuda_share.zig:103
        assert!(moved("16"));
        assert!(moved("on"));
        assert!(!moved(""));
        assert!(!moved("0"));
    }

    #[test]
    fn cache_key_and_cacheable_follow_the_streams_content_key_and_image_rule() {
        // port-added: covers cacheKey/cacheable (cuda_share.zig:12-21)
        let prompt = [1u32, 2, 3];
        let key = [4u32, 5, 6];
        let pic = Image {
            pixels: &[],
            gh: 0,
            gw: 0,
            at: 1,
            tokens: 1,
            content_size: None,
            hash: 0,
        };
        assert_eq!(Some(&key[..]), cache_key(&key, &prompt, &[pic]));
        assert_eq!(None, cache_key(&key[..2], &prompt, &[pic]));
        assert_eq!(Some(&prompt[..]), cache_key(&[], &prompt, &[]));
        assert_eq!(None, cache_key(&[], &prompt, &[pic]));
        assert!(cacheable(&key, &prompt, &[pic], false, false, false));
        assert!(!cacheable(&key, &prompt, &[pic], true, false, false));
        assert!(!cacheable(&key, &prompt, &[pic], false, true, false));
        assert!(!cacheable(&key, &prompt, &[pic], false, false, true));
    }
}
