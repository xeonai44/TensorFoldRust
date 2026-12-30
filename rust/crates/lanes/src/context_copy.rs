//! A lone head window's context copy, sharing existing nodes before appending
//! its unmatched continuation.
//!
//! Port of `zig/src/core/lanes/context_copy.zig` (42 lines).

use crate::Error;
use crate::engine::Engine;
use crate::windows::Plan;

/// Upstream: `context_copy.zig:6  pub fn extend`.
pub fn extend(e: &mut Engine<'_>, p: &mut Plan<'_>, copy: &[u32]) -> Result<(), Error> {
    let first = p.count();
    let room_limit = e.cfg.family_width.min(e.cfg.batch_rows) as i64;
    // Safety: the plan's stream is live under the crate invariants.
    let draft_room = unsafe { (*p.stream).draft_room() };
    let limit: usize = room_limit.min(draft_room).max(1) as usize;
    let room = limit.saturating_sub(first + 1);
    if room == 0 {
        return Ok(());
    }
    let arena = e.arena();
    let mut tokens_owned: Vec<u32> = Vec::new();
    let tokens: &[u32] = if p.held > 0 {
        if !e.backend.has_held() {
            return Ok(());
        }
        let held: &'static mut [u32] = arena.alloc_slice_fill_default(p.held as usize);
        let mut slices: [&mut [u32]; 1] = [held];
        if !e.backend.held_drafts(p.stream, &mut slices)? {
            return Ok(());
        }
        tokens_owned.extend_from_slice(held);
        tokens_owned.extend_from_slice(p.tokens);
        &tokens_owned
    } else {
        p.tokens
    };
    let mut parent: i32 = -1;
    let mut shared: usize = 0;
    'follow: for &token in copy {
        for (i, &t) in tokens.iter().enumerate() {
            let up = match p.parents {
                Some(ps) => ps[i],
                None => i as i32 - 1,
            };
            if up == parent && t == token {
                parent = i as i32;
                shared += 1;
                continue 'follow;
            }
        }
        break;
    }
    let extra = &copy[shared..copy.len().min(shared + room)];
    if extra.is_empty() {
        return Ok(());
    }
    let mut parents = vec![0i32; first + extra.len()];
    for i in 0..first {
        parents[i] = match p.parents {
            Some(ps) => ps[i],
            None => i as i32 - 1,
        };
    }
    for (i, up) in parents[first..].iter_mut().enumerate() {
        let at = first + i;
        *up = if at == first { parent } else { at as i32 - 1 };
    }
    let mut joined: Vec<u32> = tokens.to_vec();
    joined.extend_from_slice(extra);
    p.tokens = arena.alloc_slice_copy(&joined);
    p.parents = Some(arena.alloc_slice_copy(&parents));
    p.held = 0;
    p.branch_from = (first + 1) as u32;
    p.context_copy = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, DraftRequest, Feed, FixedClock, Verified, Window};
    use crate::config::{Config, Cost, Model};
    use crate::engine::Engine;
    use crate::fake::Fake;
    use crate::stream::{Held, Spec, Stream};
    use crate::windows::{self, Copy, Kind};
    use std::cell::Cell;
    use std::rc::Rc;

    /// A fake target whose optional `probabilities` slot answers the walk's
    /// three fixed chances (`context_copy_price_test.zig:5`).
    struct ProbBackend {
        inner: Fake,
        calls: Rc<Cell<usize>>,
    }

    impl Backend for ProbBackend {
        fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
            self.inner.prefill(s)
        }
        fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
            self.inner.first(s, position)
        }
        fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
            self.inner.queue(s, feed, position)
        }
        fn read(&mut self, handle: u64) -> Result<u32, Error> {
            self.inner.read(handle)
        }
        fn verify(
            &mut self,
            windows: &[Window<'_>],
            out: &mut [Verified<'_>],
        ) -> Result<(), Error> {
            self.inner.verify(windows, out)
        }
        fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
            self.inner.keep(windows, paths)
        }
        fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
            self.inner.draft(requests)
        }
        fn release(&mut self, s: *mut Stream<'_>) {
            self.inner.release(s);
        }
        fn has_probabilities(&self) -> bool {
            true
        }
        fn probabilities(&mut self, _s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
            self.calls.set(self.calls.get() + 1);
            let values = [0.9, 0.005, 0.001];
            for (slot, value) in out.iter_mut().zip(values) {
                *slot = value;
            }
            Ok(true)
        }
    }

    /// Port-added (upstream's `context_copy_price_test.zig` drives the whole
    /// priced engine path): a context copy shares its matching prefix and appends
    /// the unmatched continuation inside the window's room.
    #[test]
    fn extend_shares_the_matching_prefix_then_appends_the_rest() {
        let cfg = Config::new(
            &Model {
                exact_width: 16,
                drafts: 4,
                batch_rows: 32,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap();
        let mut target = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut s = Stream::init(Spec {
            id: "copy",
            prompt: &[1, 2, 3],
            max_new: 32,
            drafts: true,
            ..Spec::new("copy", &[1, 2, 3], 32)
        });
        s.pending = Some(4);
        let ids: &'static [u32] = Box::leak(vec![5u32, 6].into_boxed_slice());
        let parents: &'static [i32] = Box::leak(vec![-1i32, 0].into_boxed_slice());
        let mut p = Plan {
            stream: &mut s,
            position: 3,
            kind: Kind::Head,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens: ids,
            forced: &[],
            parents: Some(parents),
            branch_from: 0,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[],
        };
        extend(&mut e, &mut p, &[5, 6, 7, 8]).unwrap();
        assert!(p.context_copy);
        assert_eq!(p.tokens, &[5, 6, 7, 8]);
        assert_eq!(p.parents, Some(&[-1i32, 0, 1, 2][..]));
        assert_eq!(p.branch_from, 3);
        // a copy that already matches every node adds nothing
        let before = p.tokens;
        extend(&mut e, &mut p, &[5, 6]).unwrap();
        assert_eq!(p.tokens, before);
    }

    /// Mirrors `context_copy_price_test.zig:15` test "context copy: price away
    /// a full head's weak tail before offering a useful continuation".
    #[test]
    fn price_away_a_full_heads_weak_tail_before_offering_a_useful_continuation() {
        let costs = [
            Cost { width: 1, ms: 10.0 },
            Cost { width: 2, ms: 10.1 },
            Cost { width: 3, ms: 10.3 },
            Cost { width: 4, ms: 10.5 },
        ];
        let cfg = Config::new(
            &Model {
                exact_width: 4,
                batch_rows: 4,
                drafts: 3,
                mtp: true,
                speculate: true,
                draft_probabilities: true,
                context_copies: true,
                window_costs: &costs,
                ..Model::default()
            },
            4,
            3,
        )
        .unwrap();
        let calls = Rc::new(Cell::new(0usize));
        let mut probe = ProbBackend {
            inner: Fake::new(),
            calls: calls.clone(),
        };
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut probe, &mut clock);
        e.alone = true;
        let mut stream = Box::new(Stream::init(Spec::new("copy-room", &[1, 2], 32)));
        stream.proposal_depth = Some(3);
        stream.next = Some(Held {
            count: 3,
            tokens: Some(vec![10, 11, 12]),
            parents: Some(vec![-1, 0, 1]),
        });
        let copy = Copy {
            tokens: &[10, 20, 21],
            recalled: false,
        };
        let mut plans = [windows::plan(&mut e, &mut *stream, Some(copy)).unwrap()];
        assert_eq!(plans[0].count(), 3);
        windows::allocate(&mut e, &mut plans).unwrap();
        assert_eq!(plans[0].tokens, &[10, 20, 21]);
        assert_eq!(plans[0].parents, Some(&[-1i32, 0, 1][..]));
        assert!(plans[0].context_copy && plans[0].branch_from == 2);
        assert_eq!(calls.get(), 2);
        assert!(plans[0].count() < cfg.family_width as usize);
    }
}
