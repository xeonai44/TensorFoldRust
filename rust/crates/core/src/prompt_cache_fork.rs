//! A miss's fork: where a prompt parts from the kept prompt sharing the
//! longest prefix, so a later pass resumes there.
//!
//! Port of `zig/src/core/prompt_cache_fork.zig` (52 lines). The store-level
//! walks of `prompt_cache_fork_test.zig` live beside the prompt-cache store
//! in `tensorfold_lanes::prompt_cache::tests::fork_store_walks`.

/// A kept prompt entry the fork reads (upstream's `E`).
pub trait ForkEntry {
    fn expired(&self) -> bool;
    fn salt(&self) -> Option<u64>;
    fn last(&self) -> &[u32];
}

/// The salt's kept entry sharing the longest prefix, its last prompt the
/// fork mark; empty when none shares (upstream prompt_cache_fork.zig:6
/// longestShared).
pub fn longest_shared<'a, E: ForkEntry>(entries: &[&'a E], prompt: &[u32], salt: Option<u64>) -> &'a [u32] {
    let mut best: Option<&'a E> = None;
    let mut best_n: usize = 0;
    for e in entries {
        if e.expired() || e.salt() != salt || e.last().is_empty() {
            continue;
        }
        let n = e
            .last()
            .iter()
            .zip(prompt)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| e.last().len().min(prompt.len()));
        if n == 0 || n >= prompt.len() || n <= best_n {
            continue;
        }
        best = Some(e);
        best_n = n;
    }
    best.map_or(&[], |b| b.last())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct E {
        expired: bool,
        salt: Option<u64>,
        last: Vec<u32>,
    }

    impl ForkEntry for E {
        fn expired(&self) -> bool {
            self.expired
        }
        fn salt(&self) -> Option<u64> {
            self.salt
        }
        fn last(&self) -> &[u32] {
            &self.last
        }
    }

    #[test]
    fn the_longest_shared_kept_prompt_is_the_fork_and_a_whole_prompt_match_is_not() {
        // upstream prompt_cache_fork.zig:16's test
        let a = vec![1u32, 2, 3, 4, 5];
        let b = vec![1u32, 2, 9, 4, 5];
        let one = E { expired: false, salt: None, last: a.clone() };
        let two = E { expired: false, salt: None, last: b };
        let gone = E { expired: true, salt: None, last: a.clone() };
        let kept = [&one, &two, &gone];
        let prompt = [1u32, 2, 3, 4, 50];
        assert_eq!(longest_shared(&kept, &prompt, None), &a[..]); // four of five tokens shared
        let whole = [1u32, 2, 3, 4, 5];
        assert_eq!(longest_shared(&kept[..1], &whole, None).len(), 0);
        let none = [9u32, 9];
        assert_eq!(longest_shared(&kept, &none, None).len(), 0);
    }

    #[test]
    fn the_fork_learns_from_the_request_salts_entries_only() {
        // upstream prompt_cache_fork.zig:31's test
        let a = vec![1u32, 2, 3, 4, 5];
        let b = vec![1u32, 2, 9, 4, 5];
        let one = E { expired: false, salt: Some(7), last: a.clone() };
        let two = E { expired: false, salt: Some(8), last: b.clone() };
        let open = E { expired: false, salt: None, last: b.clone() };
        let kept = [&one, &two];
        let prompt = [1u32, 2, 3, 4, 50];
        // two salts sharing a prefix: each salt's fork comes only from its own entries
        assert_eq!(longest_shared(&kept, &prompt, Some(7)), &a[..]);
        assert_eq!(longest_shared(&kept, &prompt, Some(8)), &b[..]);
        // one salt alone: the other salt's longer match never shapes its mark
        assert_eq!(longest_shared(&kept[..1], &prompt, Some(8)).len(), 0);
        assert_eq!(longest_shared(&kept[..1], &prompt, Some(7)), &a[..]);
        // a salted entry is not a candidate for an unsalted request
        assert_eq!(longest_shared(&kept, &prompt, None).len(), 0);
        assert_eq!(longest_shared(&[&one, &open], &prompt, None), &b[..]);
    }
}
