//! Prompts in pieces on the lane core: a stream begun, its prompt rows run in
//! pieces, then its first token.
//!
//! Port of `zig/src/core/lanes/pieces.zig` (145 lines) and the
//! `join`/`finishStreams` walks of `engine_test.zig:469-580`.

use crate::backend::{Begun, DraftRequest, Piece};
use crate::engine::{Engine, OpenReach};
use crate::events::{f, Value};
use crate::root_copy;
use crate::stream::{Held, Stream};
use crate::trail;
use crate::Error;

/// A stream whose prompt runs in pieces between rounds: `piece`s, then
/// `finishStream`; a failed begin holds nothing.
/// Upstream: `pieces.zig:15  pub fn beginStream`.
pub fn begin_stream<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) -> Result<Begun, Error> {
    // Safety: the stream pointer.
    let id = unsafe { (*s).id };
    trail::event(
        e,
        &[f("ev", Value::Str("add")), f("stream", Value::Str(id))],
    )?;
    if !e.backend.has_pieces() {
        return Err(Error::NoPieces);
    }
    let b = e.backend.begin(s)?;
    // Safety: the stream's cache account.
    unsafe {
        let x = &mut *s;
        x.cached = b.cached as u32;
        x.cache_why = b.why;
    }
    Ok(b)
}

/// Prompt rows `[start, end)` of a begun stream (`save`: the prompt's snapshot
/// right after them). Upstream: `pieces.zig:24  pub fn piece`.
pub fn piece<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
    start: u64,
    end: u64,
    save: bool,
) -> Result<(), Error> {
    if !e.backend.has_pieces() {
        return Err(Error::NoPieces);
    }
    e.backend.piece(s, start, end, save)
}

/// A round's pieces of several streams in one backend call
/// (`Config::piece_runs`, `Backend::pieces`); else one at a time.
/// Upstream: `pieces.zig:30  pub fn pieces`.
pub fn pieces<'a>(e: &mut Engine<'a>, list: &[Piece<'a>]) -> Result<(), Error> {
    if e.cfg.piece_runs && e.backend.has_pieces_run() {
        return e.backend.pieces(list);
    }
    for p in list {
        piece(e, p.stream, p.start, p.end, p.save)?;
    }
    Ok(())
}

/// A round's finished prompts before their `finishStream` calls
/// (`Config::replay_runs`, `Backend::finals`).
/// Upstream: `pieces.zig:36  pub fn prepareFinals`.
pub fn prepare_finals<'a>(e: &mut Engine<'a>, streams: &[*mut Stream<'a>]) -> Result<(), Error> {
    if !e.cfg.replay_runs || streams.len() < 2 || !e.backend.has_finals() {
        return Ok(());
    }
    e.backend.finals(streams)
}

/// A cancelled stream's lane is released here: the host finishes it without the
/// core.
fn released(e: &mut Engine<'_>, s: *mut Stream<'_>, err: Error) -> Error {
    if err == Error::Cancelled {
        e.backend.release(s);
    }
    err
}

/// A begun stream's prompt is in: first token and drafts; a failure is the
/// host's to discard (Cancelled: released).
/// Upstream: `pieces.zig:44  pub fn finishStream`.
pub fn finish_stream<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) -> Result<(), Error> {
    e.reset_arena();
    // Safety: the stream's prompt state.
    let (prompt_len, drafts, force_empty, cuts, id) = unsafe {
        let x = &*s;
        (x.prompt_len, x.drafts, x.force.is_empty(), x.cuts_next(), x.id)
    };
    let can_join = e.cfg.join_tail
        && e.cfg.family_mtp
        && drafts
        && prompt_len > 0
        && force_empty
        && !cuts;
    if can_join && e.backend.has_join() {
        match e.backend.join(s) {
            Ok(true) => return joined(e, s),
            Ok(false) => return unsafe { e.open_after_prefill_with(s, OpenReach::Head, None) },
            Err(err) => return Err(released(e, s, err)),
        }
    }
    if !e.backend.has_pieces() {
        return Err(Error::NoPieces);
    }
    if let Err(err) = e.backend.finish(s) {
        return Err(released(e, s, err));
    }
    let _ = id;
    unsafe { e.open_after_prefill_with(s, OpenReach::Head, None) }
}

/// A rounded-finished prompt as `finish_stream`, joined ones' first drafts in
/// one call; returns how many joined.
/// Upstream: `pieces.zig:59  pub fn finishStreams`.
pub fn finish_streams<'a>(
    e: &mut Engine<'a>,
    streams: &[*mut Stream<'a>],
    errs: &mut [Option<Error>],
) -> Result<usize, Error> {
    e.reset_arena();
    let mut reqs: Vec<DraftRequest<'_, 'a>> = Vec::new();
    let mut joins: Vec<usize> = Vec::new();
    for (i, &s) in streams.iter().enumerate() {
        errs[i] = None;
        // Safety: the stream's prompt state.
        let (prompt_len, drafts, force_empty, cuts) = unsafe {
            let x = &*s;
            (x.prompt_len, x.drafts, x.force.is_empty(), x.cuts_next())
        };
        let can = e.cfg.join_tail
            && e.cfg.family_mtp
            && drafts
            && prompt_len > 0
            && force_empty
            && !cuts;
        if can && e.backend.has_join() {
            match e.backend.join(s) {
                Ok(true) => match join_request(e, s) {
                    Ok(req) => {
                        reqs.push(req);
                        joins.push(i);
                    }
                    Err(err) => errs[i] = Some(err),
                },
                Ok(false) => {
                    // joined false: fall through to finish + opened
                    if !e.backend.has_pieces() {
                        return Err(Error::NoPieces);
                    }
                    match e.backend.finish(s) {
                        Ok(()) => {
                            if let Err(err) =
                                unsafe { e.open_after_prefill_with(s, OpenReach::Head, None) }
                            {
                                errs[i] = Some(err);
                            }
                        }
                        Err(err) => errs[i] = Some(released(e, s, err)),
                    }
                }
                Err(err) => errs[i] = Some(released(e, s, err)),
            }
        } else {
            if !e.backend.has_pieces() {
                return Err(Error::NoPieces);
            }
            match e.backend.finish(s) {
                Ok(()) => {
                    if let Err(err) = unsafe { e.open_after_prefill_with(s, OpenReach::Head, None) }
                    {
                        errs[i] = Some(err);
                    }
                }
                Err(err) => errs[i] = Some(released(e, s, err)),
            }
        }
    }
    if reqs.is_empty() {
        return Ok(0);
    }
    if let Err(err) = e.backend.draft_in(&reqs) {
        for &i in &joins {
            errs[i] = Some(err.clone());
        }
        return Ok(0);
    }
    for req in &reqs {
        // Safety: the joined stream pointer.
        let s = req.stream;
        if let Err(err) = joined_drafted(e, req) {
            for (k, &i) in joins.iter().enumerate() {
                if std::ptr::eq(streams[i], s) && errs[i].is_none() && k < reqs.len() {
                    errs[i] = Some(err.clone());
                    break;
                }
            }
        }
    }
    Ok(reqs.len())
}

/// A joined prompt's state and its first draft request (the last token pending
/// at the prompt's last position).
fn join_request<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
) -> Result<DraftRequest<'static, 'a>, Error> {
    // Safety: the stream pointer.
    let (prompt_len, last, id) = unsafe {
        let x = &mut *s;
        x.context.truncate(x.prompt_len);
        let last = x.context[x.prompt_len - 1];
        x.cache_len = (x.prompt_len - 1) as u64;
        x.pending = Some(last);
        (x.prompt_len, last, x.id)
    };
    let _ = id;
    let d = e.first_depth(s, OpenReach::Head)?;
    // The request's follow slice is empty and static; rows None.
    Ok(DraftRequest {
        first: Some(crate::backend::Feed::Value(last)),
        rows: None,
        start: (prompt_len - 1) as u64,
        position: prompt_len as u64,
        ..DraftRequest::new(s, &[], (prompt_len - 1) as u64, prompt_len as u64, d)
    })
}

/// A joined prompt (`Backend.join`): its last token pending, drafts asked now,
/// verified in its first shared round.
/// Upstream: `pieces.zig:112  fn joined`.
fn joined<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) -> Result<(), Error> {
    // Safety: the stream pointer.
    let (prompt_len, last, id) = unsafe {
        let x = &mut *s;
        x.context.truncate(x.prompt_len);
        let last = x.context[x.prompt_len - 1];
        x.cache_len = (x.prompt_len - 1) as u64;
        x.pending = Some(last);
        (x.prompt_len, last, x.id)
    };
    let position = prompt_len as u64;
    let d = e.first_depth(s, OpenReach::Head)?;
    let base = DraftRequest {
        first: Some(crate::backend::Feed::Value(last)),
        rows: None,
        start: (prompt_len - 1) as u64,
        position,
        ..DraftRequest::new(s, &[], (prompt_len - 1) as u64, position, d)
    };
    let requests = root_copy::prepare(e, &[base])?;
    e.backend.draft_in(&requests[0..1])?;
    // Safety: the stream's held-draft state and routed depth.
    let held_depth = if e.backend.proposals() {
        unsafe { (*s).proposal_depth.unwrap_or(d) }
    } else {
        d
    };
    unsafe {
        let x = &mut *s;
        x.drop_held();
        x.next = Some(Held {
            count: held_depth,
            ..Held::default()
        });
    }
    trail::event(
        e,
        &[
            f("ev", Value::Str("draft")),
            f("stream", Value::Str(id)),
            f("depth", Value::Int(d as i64)),
            f("position", Value::Int(position as i64)),
            f("follow", Value::U32s(&[last])),
            f("rows", Value::Null),
        ],
    )?;
    trail::resolve(e)?;
    e.live.push(s);
    Ok(())
}

/// After its first draft: the joined stream holds it and takes part from the
/// next round.
fn joined_drafted<'a>(e: &mut Engine<'a>, r: &DraftRequest<'_, 'a>) -> Result<(), Error> {
    let s = r.stream;
    // Safety: the request's stream pointer.
    let held_depth = if e.backend.proposals() {
        // Safety: the request's stream pointer.
        unsafe { (*s).proposal_depth.unwrap_or(r.depth) }
    } else {
        r.depth
    };
    let (pending, id) = unsafe {
        let x = &mut *s;
        x.drop_held();
        x.next = Some(Held {
            count: held_depth,
            ..Held::default()
        });
        (x.pending, x.id)
    };
    let follow: [u32; 1] = [pending.unwrap_or(0)];
    trail::event(
        e,
        &[
            f("ev", Value::Str("draft")),
            f("stream", Value::Str(id)),
            f("depth", Value::Int(r.depth as i64)),
            f("position", Value::Int(r.position as i64)),
            f("follow", Value::U32s(&follow)),
            f("rows", Value::Null),
        ],
    )?;
    trail::resolve(e)?;
    e.live.push(s);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Cost, Model};
    use crate::fake::Fake;
    use crate::stream::Spec;
    use crate::FixedClock;
    use tensorfold_engine::Sampling;

    const P1: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
    const P2: [u32; 6] = [2, 7, 1, 8, 2, 8];
    const P3: [u32; 1] = [4];
    const P4: [u32; 5] = [1, 1, 2, 3, 5];
    const P5: [u32; 4] = [6, 6, 6, 1];

    struct Case {
        prompt: &'static [u32],
        max_new: u32,
        sampling: Option<Sampling>,
        drafts: bool,
        think_budget: u32,
    }

    fn cases() -> Vec<Case> {
        vec![
            Case {
                prompt: &P1,
                max_new: 37,
                sampling: None,
                drafts: true,
                think_budget: 0,
            },
            Case {
                prompt: &P2,
                max_new: 29,
                sampling: Some(Sampling {
                    seed: 5,
                    temperature: 0.8,
                    top_k: 7,
                    top_p: 0.95,
                    min_p: 0.0,
                }),
                drafts: true,
                think_budget: 0,
            },
            Case {
                prompt: &P3,
                max_new: 21,
                sampling: None,
                drafts: true,
                think_budget: 0,
            },
            Case {
                prompt: &P4,
                max_new: 25,
                sampling: None,
                drafts: false,
                think_budget: 0,
            },
            Case {
                prompt: &P5,
                max_new: 30,
                sampling: None,
                drafts: true,
                think_budget: 1,
            },
        ]
    }

    fn model(join: bool, join_drafts: bool) -> Config {
        let costs: Vec<Cost> = (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 5.0 + 0.8 * f64::from(w),
            })
            .collect();
        let mut cfg = Config::new(
            &Model {
                exact_width: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: &costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap();
        cfg.join_tail = join;
        cfg.join_drafts = join_drafts;
        cfg
    }

    /// A heap-pinned engine rig (test only) so a walk can inspect the fake's
    /// counters between phases without the engine's borrow of the target tying
    /// it to the streams' lifetime.
    struct TestRig {
        cfg: *mut Config,
        target: *mut Fake,
        clock: *mut FixedClock,
    }

    impl TestRig {
        fn new(cfg: Config, target: Fake) -> TestRig {
            TestRig {
                cfg: Box::into_raw(Box::new(cfg)),
                target: Box::into_raw(Box::new(target)),
                clock: Box::into_raw(Box::new(FixedClock::default())),
            }
        }
        fn engine(&mut self) -> Engine<'static> {
            // Safety: the boxes stay live until Drop; engines are dropped before
            // the rig (declaration order in each test) and never alias each
            // other.
            unsafe { Engine::init(&*self.cfg, &mut *self.target, &mut *self.clock) }
        }
        fn target(&mut self) -> &mut Fake {
            // Safety: as engine, called only while no engine reference is used.
            unsafe { &mut *self.target }
        }
    }

    impl Drop for TestRig {
        fn drop(&mut self) {
            // Safety: each pointer came from Box::into_raw above and is reclaimed
            // once.
            unsafe {
                drop(Box::from_raw(self.cfg));
                drop(Box::from_raw(self.target));
                drop(Box::from_raw(self.clock));
            }
        }
    }

    fn make_stream(c: &Case) -> Stream<'static> {
        Stream::init(Spec {
            eos: &[96],
            sampling: c.sampling,
            drafts: c.drafts,
            think_budget: c.think_budget,
            think_close: &[90, 91, 92],
            think_end: 91,
            ..Spec::new("s", c.prompt, c.max_new)
        })
    }

    /// Mirrors `engine_test.zig:470` walk `runPieces` ("a prompt's last token
    /// joins its first round's shared window: the same tokens, greedy and
    /// sampled").
    #[test]
    fn a_prompts_last_token_joins_its_first_shared_window() {
        let cases = cases();
        let run = |join: bool| -> (Vec<Vec<u32>>, usize) {
            let cfg = model(join, false);
            let mut target = Fake::new();
            target.join_backend();
            let mut clock = FixedClock::default();
            let mut engine = Engine::init(&cfg, &mut target, &mut clock);
            let mut streams: Vec<Box<Stream<'_>>> = cases.iter().map(|c| Box::new(make_stream(c))).collect();
            let mut opened = 0usize;
            let mut round = 0usize;
            while opened < streams.len() || engine.active_count() > 0 {
                if opened < streams.len() && round == 2 * opened {
                    let s = &mut *streams[opened];
                    let ptr: *mut Stream<'_> = s;
                    begin_stream(&mut engine, ptr).unwrap();
                    if s.prompt_len > 1 {
                        piece(&mut engine, ptr, 0, s.prompt_len as u64 - 1, false).unwrap();
                    }
                    finish_stream(&mut engine, ptr).unwrap();
                    opened += 1;
                }
                if engine.active_count() > 0 {
                    engine.step().unwrap();
                }
                round += 1;
            }
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            drop(engine);
            drop(streams);
            (out, target.joins)
        };
        let (off, j0) = run(false);
        let (on, j1) = run(true);
        assert_eq!(j0, 0);
        assert_eq!(j1, 3); // not the undrafted stream nor the budget cutting the first token
        assert_eq!(off, on);
        // and the whole prompts' tokens
        let cfg = model(false, false);
        let mut whole_target = Fake::new();
        let mut clock = FixedClock::default();
        let mut engine = Engine::init(&cfg, &mut whole_target, &mut clock);
        let mut whole_streams: Vec<Box<Stream<'_>>> =
            cases.iter().map(|c| Box::new(make_stream(c))).collect();
        for s in whole_streams.iter_mut() {
            let ptr: *mut Stream<'_> = &mut **s;
            unsafe { engine.add_stream(ptr) }.unwrap();
        }
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        let whole: Vec<Vec<u32>> = whole_streams.iter().map(|s| s.emitted().to_vec()).collect();
        assert_eq!(whole, on);
    }

    /// Mirrors `engine_test.zig:524` walk `runFinals` ("a round's finished prompts
    /// get their first drafts in one call (Python's _windows), the same tokens").
    #[test]
    fn finished_prompts_get_first_drafts_in_one_call() {
        let cases = cases();
        let run = |together: bool| -> (Vec<Vec<u32>>, usize, usize) {
            let cfg = model(true, together);
            let mut target = Fake::new();
            target.join_backend();
            target.drafts_calls = 0;
            target.drafts_most = 0;
            let mut rig = TestRig::new(cfg, target);
            let mut engine = rig.engine();
            let mut streams: Vec<Box<Stream<'static>>> = cases
                .iter()
                .map(|c| Box::new(make_stream(c)))
                .collect();
            let mut ptrs: Vec<*mut Stream<'static>> = Vec::new();
            for s in streams.iter_mut() {
                let ptr: *mut Stream<'static> = &mut **s;
                begin_stream(&mut engine, ptr).unwrap();
                if s.prompt_len > 1 {
                    piece(&mut engine, ptr, 0, s.prompt_len as u64 - 1, false).unwrap();
                }
                ptrs.push(ptr);
            }
            if together {
                let mut errs: Vec<Option<Error>> = vec![None; ptrs.len()];
                finish_streams(&mut engine, &ptrs, &mut errs).unwrap();
                if let Some(e) = errs.into_iter().find_map(|e| e) {
                    panic!("finish_streams error: {e:?}");
                }
            } else {
                for &ptr in &ptrs {
                    finish_stream(&mut engine, ptr).unwrap();
                }
            }
            let calls = rig.target().drafts_calls;
            let most = rig.target().drafts_most;
            while engine.active_count() > 0 {
                engine.step().unwrap();
            }
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            drop(engine);
            drop(streams);
            (out, calls, most)
        };
        let (together, c1, m1) = run(true);
        let (apart, c0, m0) = run(false);
        assert_eq!(apart, together);
        // three joined prompts in one call, the budget-cut one its own, the
        // undrafted none: 2 calls against 4
        assert_eq!(c1, 2);
        assert_eq!(m1, 3);
        assert_eq!(c0, 4);
        assert_eq!(m0, 1);
    }
}
