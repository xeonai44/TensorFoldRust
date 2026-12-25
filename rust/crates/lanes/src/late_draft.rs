//! A single-slot backend may start its next draft after the host publishes this
//! round's tokens.
//!
//! Port of `zig/src/core/lanes/late_draft.zig` (39 lines). The retained request
//! owns its follow and row tokens in fixed 128-entry arrays, as upstream does,
//! so the host can overwrite its caller's buffers after `put`.

use crate::backend::{DraftRequest, Feed};
use crate::stream::Stream;
use crate::Error;

/// Upstream: `late_draft.zig:5  pub const State`.
pub struct State {
    request: Option<Request>,
    follow: [u32; 128],
    rows: [u32; 128],
}

#[derive(Clone, Copy)]
struct Request {
    stream: *mut Stream<'static>,
    first: Option<Feed>,
    start: u64,
    position: u64,
    depth: u32,
    early: bool,
    rows_len: usize,
    follow_len: usize,
}

impl Default for State {
    fn default() -> State {
        State {
            request: None,
            follow: [0; 128],
            rows: [0; 128],
        }
    }
}

impl State {
    /// Whether a request is retained (upstream `l.request != null`).
    pub fn has_request(&self) -> bool {
        self.request.is_some()
    }

    /// The retained request's stream pointer, when one is queued.
    pub fn retained_stream(&self) -> Option<*mut Stream<'static>> {
        self.request.map(|r| r.stream)
    }

    /// Upstream: `late_draft.zig:11  pub fn put`.
    pub fn put(&mut self, enabled: bool, r: &DraftRequest<'_, '_>) -> bool {
        // Safety: the request's stream is live under the crate invariants.
        let s = unsafe { &*r.stream };
        if !enabled
            || s.sampling.is_some()
            || s.grammar.is_some()
            || s.logprobs.is_some()
            || r.early
            || r.first.is_some()
            || r.lanes.is_some()
            || r.plan.is_some()
            || r.ranks
        {
            return false;
        }
        let Some(rows) = r.rows else {
            return false;
        };
        if rows.is_empty() || rows.len() > self.rows.len() || rows.len() != r.follow.len() {
            return false;
        }
        debug_assert!(self.request.is_none());
        if s.finished {
            return true;
        }
        let n = rows.len();
        self.rows[..n].copy_from_slice(rows);
        self.follow[..n].copy_from_slice(r.follow);
        // Safety: the retained pointer is only used while the caller keeps
        // its stream live (the live-list check guards flush).
        let stream: *mut Stream<'static> =
            unsafe { std::mem::transmute::<*mut Stream<'_>, *mut Stream<'static>>(r.stream) };
        self.request = Some(Request {
            stream,
            first: r.first,
            start: r.start,
            position: r.position,
            depth: r.depth,
            early: false,
            rows_len: n,
            follow_len: n,
        });
        true
    }

    /// Upstream: `late_draft.zig:25  pub fn cancel`.
    pub fn cancel(&mut self, s: *const Stream<'_>) {
        if let Some(r) = self.request {
            if std::ptr::eq(r.stream as *const (), s as *const ()) {
                self.request = None;
            }
        }
    }

    /// Upstream: `late_draft.zig:31  pub fn flush`.
    ///
    /// The `live` list is checked before dereferencing the retained stream, as
    /// upstream's ownership invariant requires after a detach/release.
    pub fn flush(
        &mut self,
        live: &[*mut Stream<'_>],
        mut ask: impl FnMut(&DraftRequest<'_, '_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let Some(r) = self.request else {
            return Ok(());
        };
        self.request = None;
        let live_has = live
            .iter()
            .any(|&x| std::ptr::eq(x as *const (), r.stream as *const ()));
        // Safety: the retained stream is only dereferenced after the live-list
        // ownership check (upstream does the same).
        if !live_has || unsafe { (*r.stream).finished } {
            return Ok(());
        }
        let request = DraftRequest {
            stream: r.stream,
            follow: &self.follow[..r.follow_len],
            first: r.first,
            rows: Some(&self.rows[..r.rows_len]),
            start: r.start,
            position: r.position,
            depth: r.depth,
            early: r.early,
            lanes: None,
            ranks: false,
            plan: None,
        };
        ask(&request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::{Spec, Stream};

    /// Mirrors `late_draft_test.zig:95` test "late draft: retained rows own their
    /// bytes and an ask failure clears the request".
    #[test]
    fn retained_rows_own_their_bytes_and_an_ask_failure_clears_the_request() {
        let mut s = Stream::init(Spec::new("owned", &[1], 48));
        let mut state = State::default();
        let mut follow = [7u32, 8];
        let mut rows = [0u32, 3];
        let request = DraftRequest {
            stream: &mut s,
            follow: &follow,
            first: None,
            rows: Some(&rows),
            start: 1,
            position: 3,
            depth: 15,
            early: false,
            lanes: None,
            ranks: false,
            plan: None,
        };
        assert!(state.put(true, &request));
        follow.fill(99);
        rows.fill(99);
        let live = [&mut s as *mut Stream<'_>];
        let mut calls = 0usize;
        state
            .flush(&live, |r| {
                calls += 1;
                assert_eq!(r.follow, [7, 8]);
                assert_eq!(r.rows, Some(&[0u32, 3][..]));
                Ok(())
            })
            .unwrap();
        assert!(!state.has_request());
        follow = [7, 8];
        rows = [0, 3];
        let request = DraftRequest {
            stream: &mut s,
            follow: &follow,
            first: None,
            rows: Some(&rows),
            start: 1,
            position: 3,
            depth: 15,
            early: false,
            lanes: None,
            ranks: false,
            plan: None,
        };
        assert!(state.put(true, &request));
        let live = [&mut s as *mut Stream<'_>];
        let err = state
            .flush(&live, |_| Err(Error::Backend("InjectedDraftFailure".into())))
            .unwrap_err();
        assert_eq!(err, Error::Backend("InjectedDraftFailure".into()));
        assert!(!state.has_request());
        assert_eq!(calls, 1);
        assert!(!state.put(false, &request));
    }

    /// Mirrors the put/cancel ownership walks of `late_draft_test.zig:55`: cancel
    /// drops only its own stream's request, and a request whose stream left the
    /// live list is discarded without dereferencing it.
    #[test]
    fn cancel_and_dead_streams_drop_the_retained_request() {
        let mut a = Stream::init(Spec::new("a", &[1], 48));
        let mut b = Stream::init(Spec::new("b", &[1], 48));
        let follow = [7u32, 8];
        let rows = [0u32, 3];
        let req_a = DraftRequest {
            stream: &mut a,
            follow: &follow,
            first: None,
            rows: Some(&rows),
            start: 1,
            position: 3,
            depth: 4,
            early: false,
            lanes: None,
            ranks: false,
            plan: None,
        };
        let req_b = DraftRequest {
            stream: &mut b,
            follow: &follow,
            first: None,
            rows: Some(&rows),
            start: 1,
            position: 3,
            depth: 4,
            early: false,
            lanes: None,
            ranks: false,
            plan: None,
        };
        let mut state = State::default();
        assert!(state.put(true, &req_a));
        state.cancel(&b);
        assert!(state.has_request());
        state.cancel(&a);
        assert!(!state.has_request());
        assert!(state.put(true, &req_b));
        let live: [*mut Stream<'_>; 0] = [];
        let mut asked = false;
        state
            .flush(&live, |_| {
                asked = true;
                Ok(())
            })
            .unwrap();
        assert!(!asked);
        assert!(!state.has_request());
    }
}
