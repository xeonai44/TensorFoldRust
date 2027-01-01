//! Gemma 4's pool-dependent admission predicate for a request.
//!
//! Port of the host `admits` of `families/gemma4/cuda_shared.zig:26`-`:30`
//! plus the private page arithmetic it calls (`pagesFor` `:11`, `pagesOf`
//! `:15`), over `cuda_pages::TOKENS` 256 and `cuda_native::MAX_WINDOW` 16.
//! Labelled adaptation: the CUDA `Gemma`/`Model` fields are passed explicitly
//! as the host context length, slot capacity, free-slot flags and the real
//! core `kv_pool::Pool`; attach/save/restore/drop copies and lane opening stay
//! device gaps. The separate `cuda_shared.rs` host module is reserved by the
//! concurrent ADR-556 slice and is not recreated here.

use tensorfold_core::kv_pool::Pool;

use crate::cuda_native::MAX_WINDOW;
use crate::cuda_pages::TOKENS;

/// Pages a request holds at most: its prompt, its reply and one verify
/// window in whole pages of 256 positions (`cuda_shared.zig:11  pagesFor`).
fn pages_for(prompt: usize, max_new: usize) -> usize {
    pages_of(
        prompt
            .saturating_add(max_new)
            .saturating_add(MAX_WINDOW as usize),
    )
}

/// Pages that hold `n` positions (`cuda_shared.zig:15  pagesOf`).
fn pages_of(n: usize) -> usize {
    n.div_ceil(TOKENS)
}

/// Whether a request with `prompt` tokens and `max_new` reply tokens is
/// admitted under the current slot and pool state (`cuda_shared.zig:26
/// pub fn admits`).
///
/// Upstream's three rules, in order:
/// 1. a request past the context window (including the verify window) returns
///    `true` before any slot or pool check;
/// 2. with no free slot among the first `slots` entries it returns `false`;
/// 3. with a pool attached it asks `pool.fits(pagesFor(prompt, max_new))`,
///    otherwise it admits.
///
/// Labelled adaptations: saturating addition replaces trapping upstream `+`
/// near `usize::MAX`, and a `free` slice shorter than `slots` treats the
/// missing entries as not free instead of indexing out of bounds.
#[must_use]
pub fn admits(
    context: usize,
    slots: usize,
    free: &[bool],
    pool: Option<&Pool>,
    prompt: usize,
    max_new: usize,
) -> bool {
    if prompt
        .saturating_add(max_new)
        .saturating_add(MAX_WINDOW as usize)
        > context
    {
        return true;
    }
    let slots = slots.min(free.len());
    if !free[..slots].iter().any(|&is_free| is_free) {
        return false;
    }
    match pool {
        Some(pool) => pool.fits(pages_for(prompt, max_new)),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the page formula behind `admits` (`cuda_shared.zig:183`,
    /// the deferred `cuda_shared` walk) checked through the private helpers.
    #[test]
    fn pages_for_counts_whole_256_position_pages_with_the_16_row_verify_window() {
        assert_eq!(TOKENS, 256);
        assert_eq!(MAX_WINDOW, 16);
        assert_eq!(pages_of(0), 0);
        assert_eq!(pages_of(1), 1);
        assert_eq!(pages_of(256), 1);
        assert_eq!(pages_of(257), 2);
        assert_eq!(pages_for(1, 1), 1);
        assert_eq!(pages_for(200, 40), 1);
        assert_eq!(pages_for(200, 41), 2);
        assert_eq!(pages_for(32768, 0), 129);
    }

    /// Port-added: a request past the context window (with the verify window)
    /// returns `true` before the free-slot and pool checks; at the exact
    /// boundary those checks still run.
    #[test]
    fn admits_past_context_returns_true_before_slot_or_pool_checks() {
        let no_pages = Pool::init(0, 4096);
        let no_free = [false, false];
        // 80 + 5 + 16 = 101 > 100
        assert!(admits(100, 2, &no_free, Some(&no_pages), 80, 5));
        // 80 + 4 + 16 = 100: at context, so the free-slot check refuses
        assert!(!admits(100, 2, &no_free, Some(&no_pages), 80, 4));
        assert!(admits(0, 1, &[true], None, 0, 1));
        // even with a free slot and a pool that could fit, past context is true
        let plenty = Pool::init(8, 4096);
        assert!(admits(100, 2, &[true, true], Some(&plenty), 80, 5));
    }

    /// Port-added: no free slot among the first `slots` entries refuses even
    /// without a pool or with a pool that fits; a free slot after `slots` is
    /// ignored, and a short `free` slice cannot panic.
    #[test]
    fn admits_checks_free_slots_only_up_to_the_models_slot_count() {
        let plenty = Pool::init(8, 4096);
        assert!(!admits(4096, 2, &[false, false], None, 10, 1));
        assert!(!admits(4096, 2, &[false, false], Some(&plenty), 10, 1));
        assert!(!admits(4096, 2, &[false, false, true], None, 10, 1));
        assert!(admits(4096, 3, &[false, false, true], None, 10, 1));
        assert!(admits(4096, 2, &[true, false], None, 10, 1));
        // labelled short-slice rule: missing entries count as not free
        assert!(admits(4096, 4, &[false, true], None, 10, 1));
        assert!(!admits(4096, 4, &[false], None, 10, 1));
        assert!(!admits(4096, 0, &[true], None, 10, 1));
    }

    /// Port-added: with a pool attached `admits` asks `fits` for the whole
    /// pages including the verify window (1 page at reply 40, 2 at reply 41);
    /// without a pool a free slot is enough; overflow saturates past context.
    #[test]
    fn admits_with_pool_checks_whole_pages_including_the_verify_window() {
        let one = Pool::init(1, 4096);
        let two = Pool::init(2, 4096);
        let free = [true];
        assert!(admits(4096, 1, &free, Some(&one), 200, 40));
        assert!(!admits(4096, 1, &free, Some(&one), 200, 41));
        assert!(admits(4096, 1, &free, Some(&two), 200, 40));
        assert!(admits(4096, 1, &free, Some(&two), 200, 41));
        assert!(admits(4096, 1, &free, None, 200, 41));
        // 32768 + 0 + 16 = 129 pages: 128 pages are not enough, 129 are
        let p128 = Pool::init(128, 4096);
        let p129 = Pool::init(129, 4096);
        assert!(!admits(40000, 1, &free, Some(&p128), 32768, 0));
        assert!(admits(40000, 1, &free, Some(&p129), 32768, 0));
        // labelled saturating overflow: past any finite context => true
        assert!(admits(100, 1, &[false], None, usize::MAX, 1));
        assert!(admits(usize::MAX, 1, &free, None, usize::MAX, 1));
    }
}
