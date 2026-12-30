//! Opt-in drafted admission commits and hands off its first token before
//! preparing initial drafts.
//!
//! Port of `zig/src/core/lanes/open_first.zig` (65 lines) and its tests
//! (`open_first_test.zig`, 240 lines).

use crate::backend::{DraftRequest, Feed};
use crate::engine::{Engine, OpenReach};
use crate::events::{f, Value};
use crate::root_copy;
use crate::stream::{Held, Stream};
use crate::trail;
use crate::Error;
use tensorfold_engine::LogprobRow;

/// Upstream: `open_first.zig:11  pub fn opened`.
pub fn opened<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
    reach: OpenReach,
    hook: Option<&mut dyn FnMut()>,
) -> Result<(), Error> {
    // Safety: the stream pointer, under the crate invariants.
    let cancelled = unsafe { (*s).is_cancelled() };
    if cancelled {
        e.backend.release(s);
        return Err(Error::Cancelled);
    }
    // Safety: the stream's prompt and round state.
    let (prompt_len, id) = unsafe {
        let x = &mut *s;
        x.context.truncate(x.prompt_len);
        x.rows.clear();
        x.pending = None;
        x.cache_len = x.prompt_len as u64;
        (x.prompt_len, x.id)
    };
    let position = prompt_len as u64;
    // Safety: the stream pointer.
    let drawn = unsafe { e.draw_first(s, position) }?;
    let mut feed = Feed::Handle(drawn);
    if let Some(t) = e.forced_next(s)? {
        feed = Feed::Value(t);
    }
    let depth = e.first_depth(s, reach)?;
    let value = e.read_feed(feed)?;
    if e.log.is_some() {
        // Safety: the stream pointer.
        let (grammar, logprobs) = unsafe {
            let x = &*s;
            (x.grammar, x.logprobs)
        };
        let _ = (grammar, logprobs);
        let actual = match feed {
            Feed::Handle(_) => value,
            Feed::Value(_) => e.backend.read(drawn)?,
        };
        trail::event(
            e,
            &[
                f("ev", Value::Str("first")),
                f("stream", Value::Str(id)),
                f("position", Value::Int(position as i64)),
                f("drawn", Value::Int(actual as i64)),
                f("token", Value::Int(value as i64)),
            ],
        )?;
    }
    let mut row = [LogprobRow::default(); 1];
    // Safety: the stream's logprob setting.
    let wants_rows = unsafe { (*s).logprobs.is_some() };
    if wants_rows {
        row[0] = e.backend.first_row(s)?.for_token(value);
    }
    // Safety: the stream pointer.
    unsafe {
        let x = &mut *s;
        x.commit(&[value], if wants_rows { &row } else { &[] })?;
        x.pending = Some(value);
    }
    // Safety: the stream's finish flag.
    let finished = unsafe { (*s).finished };
    if finished {
        let outcome = (|| -> Result<(), Error> {
            trail::resolve(e)?;
            trail::finish(e, s)
        })();
        e.release(s);
        if let Some(h) = hook {
            h();
        }
        outcome?;
        return Ok(());
    }
    trail::resolve(e)?;
    if let Some(h) = hook {
        h();
    }
    // Safety: the stream pointer.
    if unsafe { (*s).is_cancelled() } {
        e.release(s);
        return Err(Error::Cancelled);
    }
    let base = DraftRequest {
        first: Some(Feed::Value(value)),
        rows: None,
        start: prompt_len as u64,
        position: position + 1,
        ..DraftRequest::new(s, &[], prompt_len as u64, position + 1, depth)
    };
    let requests = root_copy::prepare(e, &[base])?;
    if let Err(err) = e.backend.draft_in(&requests[0..1]) {
        if err == Error::Cancelled {
            e.release(s);
        }
        return Err(err);
    }
    let held_depth = if e.backend.proposals() {
        // Safety: the stream pointer.
        unsafe { (*s).proposal_depth.unwrap_or(requests[0].depth) }
    } else {
        requests[0].depth
    };
    // Safety: the stream pointer.
    unsafe {
        let x = &mut *s;
        x.drop_held();
        x.next = Some(Held {
            count: held_depth,
            ..Held::default()
        });
    }
    if held_depth > 0 && e.backend.has_tree() {
        if let Some(held) = e.backend.tree(s)? {
            // Safety: the stream pointer.
            unsafe {
                (*s).next = Some(held);
            }
        }
    }
    trail::event(
        e,
        &[
            f("ev", Value::Str("draft")),
            f("stream", Value::Str(id)),
            f("depth", Value::Int(requests[0].depth as i64)),
            f("position", Value::Int((position + 1) as i64)),
            f("follow", Value::U32s(&[value])),
            f("rows", Value::Null),
        ],
    )?;
    e.live.push(s);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Model};
    use crate::fake::{self, Fake};
    use crate::stream::{CancelCheck, Spec};
    use crate::FixedClock;
    use std::sync::{Arc, Mutex};

    const IDS: [u32; 3] = [3, 1, 4];

    #[derive(Default)]
    struct State {
        hooks: usize,
        drafts: usize,
        releases: usize,
        committed_in_draft: bool,
        hook_in_draft: bool,
        fail_draft: bool,
        cancel: bool,
        selected: u32,
    }

    struct CancelProbe(Arc<Mutex<State>>);
    impl CancelCheck for CancelProbe {
        fn is_cancelled(&mut self) -> bool {
            let s = self.0.lock().unwrap();
            s.cancel && s.hooks > 0
        }
    }

    fn config() -> Config {
        Config::new(
            &Model {
                exact_width: 8,
                hidden_rows: true,
                mtp: true,
                speculate: true,
                drafts: 7,
                ..Model::default()
            },
            8,
            7,
        )
        .unwrap()
    }

    fn probe_backend(state: &Arc<Mutex<State>>, early: bool) -> Fake {
        let mut target = Fake::new();
        target.first_before_draft = early;
        let st = state.clone();
        target.draft_hook = Some(Box::new(move |req| {
            let mut s = st.lock().unwrap();
            s.drafts += 1;
            // Safety: the request's stream pointer is live.
            s.committed_in_draft =
                unsafe { (*req[0].stream).emitted().len() == 1 };
            s.hook_in_draft = s.hooks == 1;
            if let Some(Feed::Value(v)) = req[0].first {
                s.selected = v;
            }
            if s.fail_draft {
                return Err(Error::Backend("InitialDraftFailed".into()));
            }
            Ok(())
        }));
        let st = state.clone();
        target.release_hook = Some(Box::new(move || {
            st.lock().unwrap().releases += 1;
        }));
        target
    }

    /// Mirrors `open_first_test.zig:96` test "opt-in commits and hands off
    /// before draft; default retains old ordering".
    #[test]
    fn opt_in_commits_and_hands_off_before_draft_default_retains_old_ordering() {
        for early in [true, false] {
            let state = Arc::new(Mutex::new(State::default()));
            let mut target = probe_backend(&state, early);
            let cfg = config();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            let mut s = Box::new(Stream::init(Spec::new("order", &IDS, 8)));
            let st = state.clone();
            let mut hook = move || st.lock().unwrap().hooks += 1;
            let ptr = &mut *s as *mut Stream<'_>;
            unsafe { e.add_stream_committed(ptr, &mut hook) }.unwrap();
            let p = state.lock().unwrap();
            assert_eq!(early, p.committed_in_draft);
            assert_eq!(early, p.hook_in_draft);
            assert_eq!(usize::from(early), p.hooks);
            assert_eq!(s.emitted().len(), 1);
            drop(p);
            unsafe { e.discard(ptr) };
            assert_eq!(state.lock().unwrap().releases, 1);
        }
    }

    /// Mirrors `open_first_test.zig:102` test "max-one and EOS terminate
    /// successfully without preparing any drafts".
    #[test]
    fn max_one_and_eos_terminate_without_preparing_drafts() {
        for eos in [false, true] {
            let state = Arc::new(Mutex::new(State {
                fail_draft: true,
                ..State::default()
            }));
            let mut target = probe_backend(&state, true);
            let cfg = config();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            let token = fake::next(&IDS, None, IDS.len() as u64);
            let eos_list: &'static [u32] = if eos {
                Box::leak(vec![token].into_boxed_slice())
            } else {
                &[]
            };
            let mut s = Box::new(Stream::init(Spec {
                max_new: if eos { 8 } else { 1 },
                eos: eos_list,
                ..Spec::new("terminal", &IDS, if eos { 8 } else { 1 })
            }));
            let st = state.clone();
            let mut hook = move || st.lock().unwrap().hooks += 1;
            let ptr = &mut *s as *mut Stream<'_>;
            unsafe { e.add_stream_committed(ptr, &mut hook) }.unwrap();
            let p = state.lock().unwrap();
            assert!(s.finished);
            assert_eq!(p.drafts, 0);
            assert_eq!(p.hooks, 1);
            assert_eq!(p.releases, 1);
            assert_eq!(e.active_count(), 0);
        }
    }

    /// Mirrors `open_first_test.zig:119` test "forced first and its logprob are
    /// committed exactly once before a later draft failure".
    #[test]
    fn forced_first_and_logprob_commit_once_before_draft_failure() {
        let state = Arc::new(Mutex::new(State {
            fail_draft: true,
            ..State::default()
        }));
        let mut target = probe_backend(&state, true);
        let cfg = config();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut s = Box::new(Stream::init(Spec {
            logprobs: Some(2),
            ..Spec::new("forced", &IDS, 8)
        }));
        s.force.push(42);
        let st = state.clone();
        let mut hook = move || st.lock().unwrap().hooks += 1;
        let ptr = &mut *s as *mut Stream<'_>;
        let err = unsafe { e.add_stream_committed(ptr, &mut hook) }.unwrap_err();
        assert_eq!(err, Error::Backend("InitialDraftFailed".into()));
        assert_eq!(s.emitted(), &[42]);
        assert_eq!(state.lock().unwrap().selected, 42);
        assert_eq!(s.rows.len(), 1);
        assert_eq!(s.rows[0].token, 42);
        assert_eq!(state.lock().unwrap().hooks, 1);
        unsafe { e.discard(ptr) };
        assert_eq!(state.lock().unwrap().releases, 1);
    }

    /// Mirrors `open_first_test.zig:140` test "cancellation at handoff releases
    /// once and skips initial drafts".
    #[test]
    fn cancellation_at_handoff_releases_once_and_skips_drafts() {
        let state = Arc::new(Mutex::new(State {
            cancel: true,
            ..State::default()
        }));
        let mut target = probe_backend(&state, true);
        let cfg = config();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut s = Box::new(Stream::init(Spec {
            cancel_check: Some(Box::new(CancelProbe(state.clone()))),
            ..Spec::new("cancel", &IDS, 8)
        }));
        let st = state.clone();
        let mut hook = move || st.lock().unwrap().hooks += 1;
        let ptr = &mut *s as *mut Stream<'_>;
        let err = unsafe { e.add_stream_committed(ptr, &mut hook) }.unwrap_err();
        assert_eq!(err, Error::Cancelled);
        let p = state.lock().unwrap();
        assert_eq!(p.hooks, 1);
        assert_eq!(p.releases, 1);
        assert_eq!(p.drafts, 0);
    }

    /// Mirrors `open_first_test.zig:158` test "stepped prefill uses the same
    /// committed handoff only after its final chunk".
    #[test]
    fn stepped_prefill_uses_handoff_only_after_final_chunk() {
        let state = Arc::new(Mutex::new(State::default()));
        let mut target = probe_backend(&state, true);
        target.prefill_chunks = 2;
        target.stepped();
        let cfg = config();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut s = Box::new(Stream::init(Spec::new("step", &IDS, 8)));
        let st = state.clone();
        let mut hook = move || st.lock().unwrap().hooks += 1;
        let ptr = &mut *s as *mut Stream<'_>;
        let done = unsafe { e.fill_stream_committed_with(ptr, true, Some(&mut hook), 0) }
            .unwrap();
        assert!(!done);
        assert_eq!(state.lock().unwrap().hooks, 0);
        loop {
            let done =
                unsafe { e.fill_stream_committed_with(ptr, false, Some(&mut hook), 0) }
                    .unwrap();
            if done {
                break;
            }
        }
        let p = state.lock().unwrap();
        assert_eq!(p.hooks, 1);
        assert!(p.committed_in_draft && p.hook_in_draft);
        drop(p);
        unsafe { e.discard(ptr) };
    }

    /// Mirrors `open_first_test.zig:178` test "capability alone does not reorder
    /// admissions without active request drafting".
    #[test]
    fn capability_alone_does_not_reorder_without_request_drafting() {
        for family_mtp in [false, true] {
            let state = Arc::new(Mutex::new(State::default()));
            let mut target = probe_backend(&state, true);
            let cfg = Config::new(
                &Model {
                    exact_width: 8,
                    hidden_rows: true,
                    mtp: family_mtp,
                    speculate: family_mtp,
                    drafts: 7,
                    ..Model::default()
                },
                8,
                7,
            )
            .unwrap();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            let mut s = Box::new(Stream::init(Spec {
                drafts: !family_mtp,
                ..Spec::new("no-draft", &IDS, 8)
            }));
            let st = state.clone();
            let mut hook = move || st.lock().unwrap().hooks += 1;
            let ptr = &mut *s as *mut Stream<'_>;
            unsafe { e.add_stream_committed(ptr, &mut hook) }.unwrap();
            let p = state.lock().unwrap();
            assert_eq!(p.hooks, 0);
            assert_eq!(p.drafts, 0);
            assert_eq!(s.emitted().len(), 1);
            drop(p);
            unsafe { e.discard(ptr) };
            assert_eq!(state.lock().unwrap().releases, 1);
        }
    }
}
