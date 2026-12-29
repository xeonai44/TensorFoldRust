//! A query's reuse identity (C6, #2444): the key's length, the request's chunk
//! schedule, and where a pass may cut.
//!
//! Port of `zig/src/core/prompt_radix_query.zig` (65 lines).

use crate::prompt_cache::Rules;
use crate::prompt_cuts;

/// What the schedule rules read of a query: its key's words, the prompt's
/// length, and the request's own chunk starts.
///
/// Upstream: `prompt_radix_query.zig:7  pub fn Schedule(comptime Query: type)`
/// (the fields its functions read).
pub trait Query {
    fn key(&self) -> &[u32];
    fn prompt_len(&self) -> u32;
    fn starts(&self) -> &[u32];
}

/// Whether the key names the prompt's rows one word each: otherwise nothing is
/// reused or kept.
///
/// Upstream: `prompt_radix_query.zig:10  pub fn keyed`.
pub fn keyed<Q: Query>(q: &Q) -> bool {
    q.key().len() == q.prompt_len() as usize
}

/// The chunk start at or before `w`: a planned store's request starts if
/// given, else its grid; unplanned, `w`.
///
/// Upstream: `prompt_radix_query.zig:15  pub fn startAt`.
pub fn start_at<Q: Query>(r: Rules, q: &Q, w: u32) -> u32 {
    if !r.planned {
        return w;
    }
    if !q.starts().is_empty() {
        return prompt_cuts::floor_start(q.starts(), w);
    }
    w - w % r.grid
}

/// Whether a pass may cut and resume at `at`: a page edge on the request's
/// chunk schedule.
///
/// Upstream: `prompt_radix_query.zig:22  pub fn usable`.
pub fn usable<Q: Query>(r: Rules, q: &Q, at: u32) -> bool {
    at > 0 && at % r.page == 0 && start_at(r, q, at) == at
}

/// The mark a wanted position `w` gives: its chunk start on a page edge, or
/// none when that is no start.
///
/// Upstream: `prompt_radix_query.zig:27  pub fn markAt`.
pub fn mark_at<Q: Query>(r: Rules, q: &Q, w: u32) -> Option<u32> {
    let start = start_at(r, q, w);
    let m = start - start % r.page;
    if m > 0 && usable(r, q, m) { Some(m) } else { None }
}

/// The predicate the tree's walks take: whether a position is a resume point
/// for `q`.
///
/// Upstream: `prompt_radix_query.zig:34  pub const Resumable`.
pub struct Resumable<Q: Query> {
    pub r: Rules,
    pub q: Q,
}

impl<Q: Query> Resumable<Q> {
    pub fn ok(&self, at: u32) -> bool {
        usable(self.r, &self.q, at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's test query (`prompt_radix_query.zig:45`).
    struct Q<'a> {
        key: &'a [u32],
        prompt_len: u32,
        starts: &'a [u32],
    }

    impl Query for Q<'_> {
        fn key(&self) -> &[u32] {
            self.key
        }
        fn prompt_len(&self) -> u32 {
            self.prompt_len
        }
        fn starts(&self) -> &[u32] {
            self.starts
        }
    }

    /// Mirrors `prompt_radix_query.zig:48`: a planned store cuts on its grid, or
    /// on a request's own starts in place of it; an unplanned one anywhere.
    #[test]
    fn a_planned_store_cuts_on_its_grid_or_on_a_requests_own_starts() {
        let grid = Rules { page: 4, planned: true, grid: 8, ..Rules::default() };
        let none = Q { key: &[], prompt_len: 0, starts: &[] };
        assert_eq!(mark_at(grid, &none, 21), Some(16));
        assert!(usable(grid, &none, 16) && !usable(grid, &none, 12));
        let own = Q { key: &[], prompt_len: 0, starts: &[12, 6, 20] };
        // a page-aligned start off the grid
        assert_eq!(mark_at(grid, &own, 15), Some(12));
        // a grid point inside its chunk is not
        assert!(usable(grid, &own, 12) && !usable(grid, &own, 16));
        // the start at 6 floors to 4, inside its chunk
        assert_eq!(mark_at(grid, &own, 7), None);
        let pages = Rules { page: 4, ..Rules::default() };
        // unplanned: starts do not bind
        assert_eq!(mark_at(pages, &own, 23), Some(20));
        assert_eq!(mark_at(pages, &none, 3), None);
    }

    /// Mirrors `prompt_radix_query.zig:62`: a key of another length than the
    /// prompt is not keyed.
    #[test]
    fn a_key_of_another_length_than_the_prompt_is_not_keyed() {
        assert!(keyed(&Q { key: &[1, 2], prompt_len: 2, starts: &[] }));
        assert!(!keyed(&Q { key: &[1, 2, 3], prompt_len: 2, starts: &[] }));
    }

    /// Mirrors `zig/src/core/prompt_radix_query_test.zig` (12 store walks: 9
    /// planned/grid/image and 3 namespace-gated): the paged store under a
    /// query's reuse identity (`Query::{key,prompt_len,starts,images,prefilled,
    /// namespace}`).
    mod store_walks {
        use crate::prompt_cache::{Rules, Saved, Snapshots, StoreError};
        use crate::prompt_radix_make::Decl;
        use crate::prompt_radix_tree::RadixTree;
        use std::cell::Cell;
        use std::rc::Rc;
        use tensorfold_core::prompt_radix::{Identity, Key, Ns, Query as RadixQuery};
        use tensorfold_core::session_pool::{Family, Layout, Pool};
        use tensorfold_core::session_store::{Limits, Policy, Store};

        const FAMS: [Family<'static>; 0] = [];

        /// A family as the tests see it: a state is the position it was kept at.
        #[derive(Clone, Default)]
        struct Fake {
            live: Rc<Cell<u32>>,
        }

        struct State {
            #[allow(dead_code)]
            at: u32,
        }

        impl Snapshots for Fake {
            fn bytes(&self, _at: u32) -> u64 {
                1
            }
            fn save(
                &mut self,
                _owner: *mut core::ffi::c_void,
                at: u32,
            ) -> Result<Saved, StoreError> {
                self.live.set(self.live.get() + 1);
                Ok(Box::new(State { at }))
            }
            fn restore(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _saved: &Saved,
            ) -> Result<(), StoreError> {
                Ok(())
            }
            fn drop_saved(&mut self, _saved: Saved) {
                self.live.set(self.live.get() - 1);
            }
            fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
            where
                Self: Sized,
            {
                saved.downcast_ref::<State>().unwrap() as *const State as *mut State
                    as *mut core::ffi::c_void
            }
        }

        fn seq(n: usize) -> Vec<u32> {
            (1..=n as u32).collect()
        }

        fn store(rules: Rules) -> (Fake, Store<'static>) {
            let pool = Pool::init(Layout { families: &FAMS, page: 4 }, 64 * 4, 1, 0).unwrap();
            let fake = Fake::default();
            let mut s = Store::new(pool, Policy::default());
            s.rules = rules;
            let tree = RadixTree::new(
                Box::new(fake.clone()),
                Decl::default(),
                4,
                rules.lookahead as usize,
                1,
                true,
            );
            s = s.with_radix(Box::new(tree));
            (fake, s)
        }

        fn take(s: &mut Store<'_>, ids: &[u32]) -> Vec<u32> {
            ids.iter().map(|k| s.pool.book.take_at(*k).unwrap()).collect()
        }

        fn planned() -> Rules {
            Rules {
                page: 4,
                planned: true,
                grid: 8,
                lookahead: 0,
                min_gap: 1,
                min_prompt: 0,
                ..Rules::default()
            }
        }

        fn text() -> Rules {
            Rules {
                page: 4,
                lookahead: 0,
                min_gap: 1,
                min_prompt: 0,
                ..Rules::default()
            }
        }

        fn with_starts<'a>(prompt: &'a [u32], starts: &'a [u32]) -> RadixQuery<'a> {
            RadixQuery { starts, ..RadixQuery::of(prompt) }
        }

        fn image(at: u32, tokens: u32, hash: u64) -> Identity {
            Identity { at, tokens, gh: 2, gw: 2, hash }
        }

        fn with_images<'a>(prompt: &'a [u32], ims: &'a [Identity]) -> RadixQuery<'a> {
            RadixQuery { images: ims, ..RadixQuery::of(prompt) }
        }

        /// Ids a resume of `q` adopts, given back at once.
        fn adopted(s: &mut Store<'_>, q: &RadixQuery<'_>) -> Vec<u32> {
            let mut adopt = Vec::new();
            let plan = s
                .begin(q, q.prompt_len, &[], std::ptr::null_mut(), &mut adopt)
                .unwrap();
            let _ = plan;
            let out = adopt.clone();
            s.pool.book.drop(&adopt).unwrap();
            out
        }

        /// Upstream `prompt_radix_query_test.zig:69`.
        #[test]
        fn a_requests_own_start_off_the_grid_is_kept_and_resumed_without_starts_the_grid_alone_decides() {
            let (_f, mut s) = store(planned());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(20);
            let mine = take(&mut s, &[0, 1, 2]);
            let mut path = vec![0u32; 3];
            assert!(!s
                .keep(&RadixQuery::of(&prompt), 12, std::ptr::null_mut(), &mine, &mut path)
                .held); // 12 is off the grid of 8
            let own = with_starts(&prompt, &[12]);
            assert!(s
                .keep(&own, 12, std::ptr::null_mut(), &mine, &mut path)
                .held); // the request's own start
            assert_eq!(s.find_prompt(&own).unwrap().at, 12);
            assert!(s.find_prompt(&RadixQuery::of(&prompt)).is_none()); // a request on the grid never resumes inside its chunk at 12
        }

        /// Upstream `prompt_radix_query_test.zig:85`.
        #[test]
        fn a_grid_point_inside_a_requests_own_chunk_is_never_its_resume_point_nor_a_mark_it_keeps() {
            let (_f, mut s) = store(planned());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(24);
            let mine = take(&mut s, &[0, 1, 2, 3]);
            let mut path = vec![0u32; 4];
            assert!(s
                .keep(&RadixQuery::of(&prompt), 16, std::ptr::null_mut(), &mine, &mut path)
                .held); // on the grid
            let own = with_starts(&prompt, &[12, 20]); // chunks [12, 20) and [20, ...): 16 is inside one
            assert!(s.find_prompt(&own).is_none());
            assert!(!s.keep(&own, 16, std::ptr::null_mut(), &mine, &mut path).held);
            let marks = s.marks(&own, 0, 23, &[], &[]);
            assert_eq!(marks, [20]); // the history's 23 floors to the start at 20
        }

        /// Upstream `prompt_radix_query_test.zig:104`.
        #[test]
        fn a_key_of_another_length_than_its_prompt_reuses_nothing_and_keeps_nothing() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(12);
            let mine = take(&mut s, &[0, 1]);
            let mut path = vec![0u32; 2];
            assert!(s
                .keep(&RadixQuery::of(&prompt), 8, std::ptr::null_mut(), &mine, &mut path)
                .held);
            let mut q = RadixQuery::of(&prompt);
            q.prompt_len = 11; // the key names more rows than the prompt has
            assert!(!s.keep(&q, 4, std::ptr::null_mut(), &mine[..1], &mut path[..1]).held);
            let mut adopt = Vec::new();
            let plan = s
                .begin(&q, 12, &[], std::ptr::null_mut(), &mut adopt)
                .unwrap();
            assert_eq!(plan.from, 0);
            assert!(plan.marks.is_empty());
            assert!(adopt.is_empty());
        }

        /// Upstream `prompt_radix_query_test.zig:127`.
        #[test]
        fn a_keep_past_the_rows_its_pass_prefills_is_refused_the_store_holds_prefilled_rows_only() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(12);
            let mine = take(&mut s, &[0, 1]);
            let mut path = vec![0u32; 2];
            let mut q = RadixQuery::of(&prompt);
            q.prefilled = Some(6); // rows past 6 were decoded
            assert!(!s.keep(&q, 8, std::ptr::null_mut(), &mine, &mut path).held);
            assert!(s
                .keep(&q, 4, std::ptr::null_mut(), &mine[..1], &mut path[..1])
                .held);
        }

        /// Upstream `prompt_radix_query_test.zig:143`.
        #[test]
        fn a_page_only_store_resumes_only_at_a_page_edge_on_the_requests_chunk_schedule() {
            let (_f, mut s) = store(planned());
            s.page_only = true;
            s.limit(Limits { pages: 32, snaps: 0 });
            let prompt = seq(25);
            let mine = take(&mut s, &[0, 1, 2, 3, 4, 5]);
            let mut path = vec![0u32; 6];
            assert!(s
                .keep(&RadixQuery::of(&prompt), 24, std::ptr::null_mut(), &mine, &mut path)
                .held);
            let q = with_starts(&prompt, &[12, 20]);
            let mut adopt = Vec::new();
            let plan = s
                .begin(&q, 25, &[], std::ptr::null_mut(), &mut adopt)
                .unwrap();
            assert_eq!(plan.from, 20); // 24 is inside the chunk from 20; 20 is a start
            assert_eq!(adopt.len(), 5);
            s.pool.book.drop(&adopt).unwrap();
        }

        /// Upstream `prompt_radix_query_test.zig:186`.
        #[test]
        fn two_images_under_one_key_at_one_position_are_two_branches_the_text_before_them_stays_shared() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(13); // rows 4..8 are an image's: equal key words, other pictures
            let a = [image(4, 4, 0xa)];
            let b = [image(4, 4, 0xb)];
            let mine_a = take(&mut s, &[0, 1, 2]);
            let mine_b = take(&mut s, &[3, 4, 5]);
            let mut path = vec![0u32; 3];
            assert!(s
                .keep(&with_images(&prompt, &a), 12, std::ptr::null_mut(), &mine_a, &mut path)
                .held);
            assert!(s
                .keep(&with_images(&prompt, &b), 12, std::ptr::null_mut(), &mine_b, &mut path)
                .held);
            assert_eq!(path, [0, 4, 5]); // page 0 is text: shared; the image's pages are b's own
            s.pool.book.drop(&mine_a).unwrap();
            s.pool.book.drop(&mine_b).unwrap();
            assert_eq!(adopted(&mut s, &with_images(&prompt, &a)), [0, 1, 2]);
            assert_eq!(adopted(&mut s, &with_images(&prompt, &b)), [0, 4, 5]);
            let c = [image(4, 4, 0xc)];
            assert!(s.find_prompt(&with_images(&prompt, &c)).is_none()); // a third picture: nothing past the text resumes
        }

        /// Upstream `prompt_radix_query_test.zig:211`.
        #[test]
        fn with_a_lookahead_word_an_image_starting_at_a_page_edge_makes_the_page_before_it_another_page() {
            let (_f, mut s) = store(Rules {
                page: 4,
                lookahead: 1,
                min_gap: 1,
                min_prompt: 0,
                ..Rules::default()
            });
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(10);
            let a = [image(4, 4, 0xa)];
            let b = [image(4, 4, 0xb)];
            let mine_a = take(&mut s, &[0, 1]);
            let mine_b = take(&mut s, &[2, 3]);
            let mut path = vec![0u32; 2];
            assert!(s
                .keep(&with_images(&prompt, &a), 8, std::ptr::null_mut(), &mine_a, &mut path)
                .held);
            assert!(s
                .keep(&with_images(&prompt, &b), 8, std::ptr::null_mut(), &mine_b, &mut path)
                .held);
            assert_eq!(path, mine_b); // page 0 reads row 4, the image's first: not shared
        }

        /// Upstream `prompt_radix_query_test.zig:231`.
        #[test]
        fn a_node_split_across_an_image_keeps_it_on_both_sides_so_another_picture_there_matches_neither() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 8 });
            let one = seq(13);
            let mut two = seq(13);
            two[10] = 99; // diverges inside the third page: the node splits after its second page
            let a = [image(6, 4, 0xa)]; // rows 6..10 cross the split at 8
            let mine1 = take(&mut s, &[0, 1, 2]);
            let mine2 = take(&mut s, &[3, 4, 5]);
            let mut path = vec![0u32; 3];
            assert!(s
                .keep(&with_images(&one, &a), 12, std::ptr::null_mut(), &mine1, &mut path)
                .held);
            assert!(s
                .keep(&with_images(&two, &a), 12, std::ptr::null_mut(), &mine2, &mut path)
                .held);
            assert_eq!(path, [0, 1, 5]);
            let b = [image(6, 4, 0xb)];
            let key = Key {
                tokens: &one[..12],
                images: &b,
                ns: Ns::default(),
            };
            let mut held = [0u32; 3];
            let mut last: Option<u32> = None;
            assert_eq!(
                s.tree
                    .as_ref()
                    .unwrap()
                    .held_prefix(key, 3, Some(&mut held), &mut last),
                1
            ); // page 1 holds rows 6, 7 of a
            s.pool.book.drop(&mine1).unwrap();
            s.pool.book.drop(&mine2).unwrap();
            // both sides kept the image: each original branch still resumes whole
            assert_eq!(adopted(&mut s, &with_images(&one, &a)), [0, 1, 2]);
            assert_eq!(adopted(&mut s, &with_images(&two, &a)), [0, 1, 5]);
        }

        /// Upstream `prompt_radix_query_test.zig:260`.
        #[test]
        fn with_a_lookahead_word_a_split_at_an_images_first_row_keeps_it_in_the_heads_last_window_and_the_tail() {
            let (_f, mut s) = store(Rules {
                page: 4,
                lookahead: 1,
                min_gap: 1,
                min_prompt: 0,
                ..Rules::default()
            });
            s.limit(Limits { pages: 32, snaps: 8 });
            let one = seq(14);
            let mut two = seq(14);
            two[10] = 99; // the node splits after its second page, at row 8
            let a = [image(8, 4, 0xa)]; // rows 8..12 start at the cut
            let mine1 = take(&mut s, &[0, 1, 2]);
            let mine2 = take(&mut s, &[3, 4, 5]);
            let mut path = vec![0u32; 3];
            assert!(s
                .keep(&with_images(&one, &a), 12, std::ptr::null_mut(), &mine1, &mut path)
                .held);
            assert!(s
                .keep(&with_images(&two, &a), 12, std::ptr::null_mut(), &mine2, &mut path)
                .held);
            assert_eq!(path, [0, 1, 5]);
            let b = [image(8, 4, 0xb)];
            let key = Key {
                tokens: &one[..13],
                images: &b,
                ns: Ns::default(),
            };
            let mut held = [0u32; 3];
            let mut last: Option<u32> = None;
            assert_eq!(
                s.tree
                    .as_ref()
                    .unwrap()
                    .held_prefix(key, 3, Some(&mut held), &mut last),
                1
            ); // page 1 reads row 8: a's
            s.pool.book.drop(&mine1).unwrap();
            s.pool.book.drop(&mine2).unwrap();
            assert_eq!(adopted(&mut s, &with_images(&one, &a)), [0, 1, 2]);
            assert_eq!(adopted(&mut s, &with_images(&two, &a)), [0, 1, 5]);
        }

        /// Upstream `prompt_radix_query_test.zig:289` (namespace-gated; the
        /// Rust `Query`/`Key` carries `namespace` and the tree keys on it).
        #[test]
        fn a_longer_prompt_in_another_namespace_never_counts_as_the_same_conversation_moving_past_a_reused_state() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 2 });
            let p = seq(9);
            let mut q = seq(9);
            q[0] = 50; // another conversation, in the same namespace
            let longer = seq(13);
            let ns1 = RadixQuery { namespace: 1, ..RadixQuery::of(&p) };
            let other = RadixQuery { namespace: 1, ..RadixQuery::of(&q) };
            let ns2 = RadixQuery { namespace: 2, ..RadixQuery::of(&longer) };
            let m1 = take(&mut s, &[0, 1]);
            let m2 = take(&mut s, &[2, 3]);
            let m3 = take(&mut s, &[4, 5, 6]);
            let mut path = vec![0u32; 3];
            assert!(s
                .keep(&ns1, 8, std::ptr::null_mut(), &m1, &mut path[..2])
                .held);
            let _ = adopted(&mut s, &ns1); // resumed once: worth more than an entry nobody asked for
            assert!(s
                .keep(&other, 8, std::ptr::null_mut(), &m2, &mut path[..2])
                .held);
            assert!(s
                .keep(&ns2, 12, std::ptr::null_mut(), &m3, &mut path)
                .held); // a third state: one of the two goes
            assert!(s.find_prompt(&ns1).is_some()); // the reused one stays: namespace 2's words don't extend its conversation
            assert!(s.find_prompt(&other).is_none());
        }

        /// Upstream `prompt_radix_query_test.zig:323`.
        #[test]
        fn two_namespaces_never_share_a_page_whatever_their_words() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(9);
            let q1 = RadixQuery { namespace: 1, ..RadixQuery::of(&prompt) };
            let q2 = RadixQuery { namespace: 2, ..RadixQuery::of(&prompt) };
            let mine1 = take(&mut s, &[0, 1]);
            let mine2 = take(&mut s, &[2, 3]);
            let mut path = vec![0u32; 2];
            assert!(s
                .keep(&q1, 8, std::ptr::null_mut(), &mine1, &mut path)
                .held);
            assert!(s
                .keep(&q2, 8, std::ptr::null_mut(), &mine2, &mut path)
                .held);
            assert_eq!(path, mine2);
            assert!(s.find_prompt(&RadixQuery::of(&prompt)).is_none()); // the default namespace holds neither
        }

        /// Upstream `prompt_radix_query_test.zig:346` (namespace-gated).
        #[test]
        fn a_shared_cut_planned_in_one_namespace_never_flags_another_namespaces_state_at_the_same_words() {
            let (_f, mut s) = store(text());
            s.limit(Limits { pages: 32, snaps: 8 });
            let prompt = seq(13);
            let ns1 = RadixQuery { namespace: 1, ..RadixQuery::of(&prompt) };
            let ns2 = RadixQuery { namespace: 2, ..RadixQuery::of(&prompt) };
            let mut adopt = Vec::new();
            let plan = s
                .begin(&ns1, 12, &[8], std::ptr::null_mut(), &mut adopt)
                .unwrap(); // namespace 1 plans a shared cut at 8
            assert!(plan.marks.contains(&8));
            let mine = take(&mut s, &[0, 1]);
            let mut path = vec![0u32; 2];
            assert!(s
                .keep(&ns2, 8, std::ptr::null_mut(), &mine, &mut path)
                .held);
            let found = s.find_prompt(&ns2).unwrap();
            let tree = s
                .tree
                .as_ref()
                .unwrap()
                .as_any()
                .downcast_ref::<RadixTree>()
                .unwrap();
            let shared = tree
                .tree
                .nodes
                .get(found.node as usize)
                .and_then(|n| n.entry.as_ref())
                .map(|e| e.shared)
                .unwrap_or(false);
            assert!(!shared); // namespace 2's state is its own conversation's
        }
    }
}
