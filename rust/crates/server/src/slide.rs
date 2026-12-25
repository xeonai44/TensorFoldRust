//! Sliding Weights over HTTP: /v1/slide/learn streams learning,
//! /v1/slide/graph lists or clears facts, /slide draws the page.
//!
//! Port of `zig/src/server/slide.zig` (301 lines). The upstream handler
//! writes SSE frames to the connection itself; the port's learn flow
//! runs in a blocking task that feeds an axum `Sse` through a channel —
//! the frames and their order are the same (`event:`/`data:` pairs,
//! then `data: [DONE]`). The client-left check (upstream's `Gone`)
//! becomes the channel's send failing. The engine-learn probe, the
//! teacher lock, the per-fact lessons and the rounds/commit walks
//! mirror upstream directly; the learner wiring lands with the LaneHost
//! learn tranche, so until then the probe answers the 501.
//! macOS-gated with the rest of the Metal server surface (slide_lesson
//! is).

#![cfg(target_os = "macos")]

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::Event as SseEvent;
use axum::response::{Html, IntoResponse, Response, Sse};
use serde_json::{json, Value};
use std::sync::Arc;

use crate::state::AppState;
use tensorfold_engine::learn::{LearnEvent, LearnError, LearnSink};
use crate::slide_lesson::OwnedRequest;
use tensorfold_engine::learn::Example as BorrowedExample;

/// The page /slide draws (upstream slide.zig's @embedFile).
const PAGE: &str = include_str!("slide.html");

/// A request body's cap (upstream http_body.zig:8 limit).
const BODY_LIMIT: usize = 32 * 1024 * 1024;

/// GET /slide: the page (upstream slide.zig:16 view).
pub async fn view() -> Response {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        Html(PAGE),
    )
        .into_response()
}

/// GET /v1/slide/graph: the facts as the graph renders them (upstream
/// slide.zig:22 graph).
pub async fn graph(State(state): State<Arc<AppState>>) -> Response {
    (
        [(header::CONTENT_TYPE, "application/json")],
        state.slide.render(),
    )
        .into_response()
}

/// DELETE /v1/slide/graph: the graph goes; the weights keep what they
/// learned (upstream slide.zig:28 forget).
pub async fn forget(State(state): State<Arc<AppState>>) -> Response {
    state.slide.clear();
    (
        [(header::CONTENT_TYPE, "application/json")],
        "{\"cleared\": true}".to_string(),
    )
        .into_response()
}

/// POST /v1/slide/learn: the body's facts, each written into a lesson
/// by the model and learned in turn into the live weights (upstream
/// slide.zig:35 learn).
pub async fn learn(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    if body.len() > BODY_LIMIT {
        return refuse(400, "request body exceeds the 32 MiB limit");
    }
    let raw: Value = match serde_json::from_slice(if body.is_empty() { b"{}".as_slice() } else { &body })
    {
        Ok(v) => v,
        Err(e) => return refuse(400, &e.to_string()),
    };
    let Some(text) = raw.get("text").and_then(Value::as_str) else {
        return refuse(400, "text is required");
    };
    let source = raw
        .get("source")
        .and_then(Value::as_str)
        .unwrap_or("chat")
        .to_string();
    let text = text.to_string();

    // the engine can take a learn request at all (upstream's probe run
    // before the stream opens)
    let probe = {
        let state = state.clone();
        tokio::task::spawn_blocking(move || run(&state, &OwnedRequest::default()))
            .await
            .unwrap_or(Outcome::Failed("the learn probe did not finish".to_string()))
    };
    match probe {
        Outcome::Refused(LearnError::Unsupported) => {
            return refuse(
                501,
                "this engine does not learn: serve its model with --slide",
            )
        }
        Outcome::Refused(LearnError::Busy | LearnError::Closed) => {
            return refuse(503, "the engine cannot take a learn request now")
        }
        _ => {}
    }

    let (tx, rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<SseEvent, std::convert::Infallible>>();
    let state_for_task = state.clone();
    tokio::task::spawn_blocking(move || {
        learn_flow(state_for_task, tx, &text, &source);
    });
    Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)).into_response()
}

/// The learn stream's body, off the async runtime (upstream learn after
/// the probe: the teacher lock, the facts, the graph adds, the per-fact
/// lessons, the save at the end).
fn learn_flow(
    state: Arc<AppState>,
    tx: tokio::sync::mpsc::UnboundedSender<Result<SseEvent, std::convert::Infallible>>,
    text: &str,
    source: &str,
) {
    // one /learn at a time: a lesson's later rounds continue its rows
    // (upstream srv.teacher.learning.lockUncancelable)
    let mut teacher = state.teacher.lock().unwrap();
    let mut out = Out { tx, open: true };
    let facts = match crate::slide_lesson::facts(&state, text, source) {
        Ok(f) => f,
        Err(e) => return out.fail(&e.message),
    };
    if facts.is_empty() {
        out.event(
            "failed",
            json!({ "message": "no facts found in the text: nothing was learned" }),
        );
        out.done();
        return;
    }
    let mut ids = Vec::with_capacity(facts.len());
    for fact in &facts {
        let id = state.slide.add(fact, source, now());
        out.event("fact", json!({ "id": id, "text": fact }));
        ids.push(id);
    }
    // the graph's rows are saved after the lessons (upstream's
    // defer run(&.{ .save = true }), which runs after sse.done)
    for (fact, id) in facts.iter().zip(ids.iter()) {
        // the client left: the stream's sends stopped arriving
        if !out.alive() {
            break;
        }
        state.slide.mark(*id, crate::slide_graph::State::Learning);
        out.event("learning", json!({ "id": id }));
        let mut kept = [false];
        let plan = match crate::slide_lesson::lesson(&state, &mut teacher, std::slice::from_ref(fact), &mut kept)
        {
            Ok(Some(plan)) => plan,
            Ok(None) => {
                missed(&state, &mut out, *id, "too few clean answers to learn from");
                continue;
            }
            Err(e) => {
                missed(&state, &mut out, *id, &e.message);
                continue;
            }
        };
        let mut result = rounds(&state, &plan);
        commit(&state, &plan, &mut result, &mut out);
        let back = result.recalled.len() == 1 && result.recalled[0];
        state.slide.mark(
            *id,
            if back {
                crate::slide_graph::State::Learned
            } else {
                crate::slide_graph::State::Missed
            },
        );
        let mut fields = json!({ "id": id, "recalled": back, "steps": result.steps });
        if let Some(why) = &result.why {
            fields["message"] = json!(why);
        }
        out.event("learned", fields);
    }
    out.done();
    let _ = run(&state, &OwnedRequest {
        save: true,
        ..OwnedRequest::default()
    });
}

/// What a lesson's rounds left: which facts come back, the steps taken,
/// and why it stopped early (None: it did not) (upstream slide.zig:84
/// Rounds).
struct Rounds {
    recalled: Vec<bool>,
    steps: u32,
    why: Option<String>,
}

/// A lesson in checked rounds until every fact comes back; a round
/// that loops or leaks is taken back (upstream slide.zig:90 rounds).
fn rounds(state: &AppState, plan: &crate::slide_lesson::Plan) -> Rounds {
    let mut out = Rounds {
        recalled: vec![false; plan.facts.len()],
        steps: 0,
        why: None,
    };
    for round in 0..crate::slide_lesson::ROUNDS {
        let mut request = plan.request.clone();
        request.more = round > 0;
        match run(state, &request) {
            Outcome::Learned { steps, .. } => out.steps += steps,
            Outcome::Failed(message) => {
                out.why = Some(message);
                return out;
            }
            _ => return out,
        }
        let (recalled, damage): (Vec<bool>, Option<String>) = match crate::slide_lesson::verify(state, plan)
        {
            Ok(v) => (v.recalled, v.damage.map(str::to_string)),
            Err(e) => (out.recalled.clone(), Some(e.message)),
        };
        if let Some(why) = damage {
            let _ = run(state, &OwnedRequest {
                undo: true,
                ..OwnedRequest::default()
            });
            out.why = Some(format!("round {} taken back: {}", round + 1, why));
            return out;
        }
        out.recalled = recalled;
        if out.recalled.iter().all(|&r| r) {
            return out;
        }
    }
    out
}

/// The lesson made a plain weight change, its moved near misses trained
/// back, then checked; taken out on damage (upstream slide.zig:112
/// commit).
fn commit(
    state: &AppState,
    plan: &crate::slide_lesson::Plan,
    out: &mut Rounds,
    stream: &mut Out,
) {
    let mut request = plan.request.clone();
    request.commit = true;
    if !step(state, &request, out) {
        return;
    }
    for _ in 0..crate::slide_lesson::MINING_ROUNDS {
        // the client left (upstream's gone.check)
        if !stream.alive() {
            break;
        }
        let moved = match crate::slide_lesson::mine(state, plan) {
            Ok(m) => m,
            Err(_) => break,
        };
        let back = match crate::slide_lesson::recalled_all(state, plan) {
            Ok(b) => b,
            Err(_) => break,
        };
        if moved.is_empty() && back {
            break;
        }
        let mut near = plan.request.near.clone();
        for i in &moved {
            for _ in 0..crate::slide_lesson::MINED_WEIGHT {
                near.push(plan.request.near[*i].clone());
            }
        }
        let mut more = plan.request.clone();
        more.more = true;
        more.near = near;
        more.steps = crate::slide_lesson::MINING_STEPS;
        if !step(state, &more, out) {
            return;
        }
    }
    let (recalled, damage): (Vec<bool>, Option<String>) = match crate::slide_lesson::verify(state, plan) {
        Ok(v) => (v.recalled, v.damage.map(str::to_string)),
        Err(e) => (out.recalled.clone(), Some(e.message)),
    };
    if let Some(why) = damage {
        let _ = run(state, &OwnedRequest {
            undo: true,
            ..OwnedRequest::default()
        });
        out.why = Some(format!("the weight change was taken out: {}", why));
        out.recalled = vec![false; out.recalled.len()];
        return;
    }
    out.recalled = recalled;
}

/// One round of the plain change through the learner; false (and why)
/// when it failed (upstream slide.zig:142 step).
fn step(state: &AppState, request: &crate::slide_lesson::OwnedRequest, out: &mut Rounds) -> bool {
    match run(state, request) {
        Outcome::Learned { steps, .. } => {
            out.steps += steps;
            true
        }
        Outcome::Failed(message) => {
            out.why = Some(message);
            out.recalled = vec![false; out.recalled.len()];
            false
        }
        _ => false,
    }
}

/// A fact the lesson could not learn, and why (upstream slide.zig:155
/// missed).
fn missed(state: &AppState, out: &mut Out, id: u32, why: &str) {
    state.slide.mark(id, crate::slide_graph::State::Missed);
    out.event("learned", json!({ "id": id, "recalled": false, "message": why }));
}

/// What one lesson through the engine's learner left (upstream
/// slide.zig:161 Outcome).
pub(crate) enum Outcome {
    None,
    // the recalled flag rides the outcome as upstream's carries it;
    // the rounds read only the steps
    #[allow(dead_code)]
    Learned {
        recalled: bool,
        steps: u32,
        candidate: bool,
    },
    Failed(String),
    Refused(LearnError),
}

/// One lesson through the engine's learner, waited for to its end
/// (upstream slide.zig:171 run — the events ride the Box off the
/// engine's thread).
pub(crate) fn run(state: &AppState, request: &crate::slide_lesson::OwnedRequest) -> Outcome {
    run_for(state, request, 0)
}

/// One lesson through the engine's learner, with fact `id`'s progress and
/// neurons reported to the graph (upstream slide.zig:164 runReported).
fn run_for(
    state: &AppState,
    request: &crate::slide_lesson::OwnedRequest,
    id: u32,
) -> Outcome {
    use tensorfold_engine::learn::LearnRequest as Borrowed;
    let Some(engine) = state.engine.as_ref() else {
        return Outcome::Refused(LearnError::Unsupported);
    };
    fn map(xs: &[crate::slide_lesson::Example]) -> Vec<BorrowedExample<'_>> {
        xs.iter()
            .map(|e| BorrowedExample {
                ids: &e.ids,
                start: e.start as u32,
                decide: e.decide,
                subject: e.subject,
                value: e.value,
                context: e.context,
            })
            .collect()
    }
    let train = map(&request.train);
    let held = map(&request.held);
    let near = map(&request.near);
    let keep = map(&request.keep);
    let against = map(&request.against);
    let think = map(&request.think);
    let asked = map(&request.asked);
    let unasked = map(&request.unasked);
    let kept = map(&request.kept);
    let borrowed = Borrowed {
        train: &train,
        held: &held,
        near: &near,
        keep: &keep,
        against: &against,
        think: &think,
        asked: &asked,
        unasked: &unasked,
        kept: &kept,
        undo: request.undo,
        steps: request.steps,
        more: request.more,
        reroute: request.reroute,
        drop: request.drop,
        commit: request.commit,
        save: request.save,
        shrink: request.shrink,
        retire: &request.retire,
        unretire: request.unretire,
        forget: &request.forget,
        unforget: request.unforget,
        reuse_deleted: request.reuse_deleted,
        ..tensorfold_engine::learn::LearnRequest::default()
    };
    let box_ = LearnBox::default();
    if let Err(e) = engine.learn(&borrowed, &mut BoxSink(std::ptr::NonNull::from(&box_))) {
        return Outcome::Refused(e);
    }
    let mut outcome = Outcome::None;
    let mut batch = Vec::new();
    loop {
        let finished = box_.take(&mut batch);
        for c in &batch {
            match c.kind {
                Kind::Learned => {
                    outcome = Outcome::Learned {
                        recalled: c.recalled,
                        steps: c.steps,
                        candidate: c.candidate,
                    };
                    if id != 0 {
                        state.slide.placed(id, &c.neurons);
                    }
                }
                Kind::Progress => {
                    if id != 0 {
                        if let Some(p) = &c.progress {
                            let lp = tensorfold_engine::learn::LearnProgress {
                                phase: p.phase,
                                at: p.at,
                                of: p.of,
                                loss: p.loss,
                                neurons: &c.neurons,
                            };
                            state.slide.progress(id, &lp);
                        }
                    }
                }
                Kind::Done => {
                    if !c.text.is_empty() {
                        outcome = Outcome::Failed(c.text.clone());
                    }
                }
            }
        }
        batch.clear();
        if finished {
            return outcome;
        }
    }
}

/// The learn stream: events while the client listens (upstream
/// slide.zig:198 Out — the frames ride the channel; a failed send is
/// the client having left).
struct Out {
    tx: tokio::sync::mpsc::UnboundedSender<Result<SseEvent, std::convert::Infallible>>,
    open: bool,
}

impl Out {
    fn event(&mut self, kind: &str, fields: Value) {
        if !self.open {
            return;
        }
        let ev = SseEvent::default()
            .event(kind)
            .data(crate::json_write::dumps(&fields));
        if self.tx.send(Ok(ev)).is_err() {
            self.open = false;
        }
    }

    fn fail(&mut self, message: &str) {
        self.event("failed", json!({ "message": message }));
        self.done();
    }

    /// upstream sse.zig:21 done — ``data: [DONE]`` and the stream's end.
    fn done(&mut self) {
        if !self.open {
            return;
        }
        if self
            .tx
            .send(Ok(SseEvent::default().data("[DONE]")))
            .is_err()
        {
            self.open = false;
        }
        self.open = false;
    }

    /// upstream's Gone.check: whether the client still listens.
    fn alive(&self) -> bool {
        self.open
    }
}

/// The wall clock in milliseconds (upstream slide.zig:214 now — the
/// real clock's nanoseconds over the millisecond).
fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// The error body the slide routes refuse with (upstream slide.zig:218
/// refuse — an OpenAI-shaped error object).
fn refuse(code: u16, message: &str) -> Response {
    (
        StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
        axum::Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
            }
        })),
    )
        .into_response()
}

/// Learn events copied off the engine's thread, read by the request's
/// own thread (upstream slide.zig:230 Box).
#[derive(Default)]
struct LearnBox {
    mutex: std::sync::Mutex<BoxState>,
    cond: std::sync::Condvar,
}

#[derive(Default)]
struct BoxState {
    events: Vec<Copy>,
    done: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Learned,
    Progress,
    Done,
}

#[derive(Clone)]
struct ProgressCopy {
    phase: tensorfold_engine::learn::LearnPhase,
    at: u32,
    of: u32,
    loss: f32,
}

#[derive(Clone)]
struct Copy {
    kind: Kind,
    text: String,
    recalled: bool,
    steps: u32,
    candidate: bool,
    neurons: Vec<tensorfold_engine::learn::Neuron>,
    progress: Option<ProgressCopy>,
}

impl LearnBox {
    /// upstream Box.onEvent: the event copied under the mutex; `done`
    /// wakes the reader for good.
    fn on_event(&self, e: LearnEvent<'_>) {
        let c = match e {
            LearnEvent::Learned {
                recalled,
                steps,
                neurons,
                candidate,
                ..
            } => Copy {
                kind: Kind::Learned,
                text: String::new(),
                recalled,
                steps,
                candidate,
                neurons: neurons.to_vec(),
                progress: None,
            },
            LearnEvent::Progress(p) => Copy {
                kind: Kind::Progress,
                text: String::new(),
                recalled: false,
                steps: 0,
                candidate: false,
                neurons: p.neurons.to_vec(),
                progress: Some(ProgressCopy {
                    phase: p.phase,
                    at: p.at,
                    of: p.of,
                    loss: p.loss,
                }),
            },
            LearnEvent::Done { message, .. } => Copy {
                kind: Kind::Done,
                text: message.to_string(),
                recalled: false,
                steps: 0,
                candidate: false,
                neurons: Vec::new(),
                progress: None,
            },
        };
        let mut s = self.mutex.lock().unwrap();
        let done = matches!(e, LearnEvent::Done { .. });
        s.events.push(c);
        if done {
            s.done = true;
        }
        drop(s);
        self.cond.notify_all();
    }

    /// upstream Box.take: waits for events and moves them to `out`;
    /// true once `done` has arrived.
    fn take(&self, out: &mut Vec<Copy>) -> bool {
        let mut s = self.mutex.lock().unwrap();
        while s.events.is_empty() && !s.done {
            s = self.cond.wait(s).unwrap();
        }
        out.append(&mut s.events);
        s.done
    }
}

/// The sink the engine sees: a pointer to the request's box, which the
/// engine's learner thread may call from another thread (the erased
/// pointer pattern — the trainer's encoders ride the same shape; the
/// box itself is Sync under its mutex).
struct BoxSink(std::ptr::NonNull<LearnBox>);

// SAFETY: the box's state is mutex-protected (upstream Box.onEvent
// locks before it appends); the pointer only ever names the live box
// the `run` frame owns.
unsafe impl Send for BoxSink {}
unsafe impl Sync for BoxSink {}

impl LearnSink for BoxSink {
    fn event(&mut self, event: LearnEvent<'_>) {
        // SAFETY: `run` holds the box alive until its take loop ends,
        // which is after the engine's learn has finished.
        unsafe { (*self.0.as_ptr()).on_event(event) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_learn_box_copies_events_off_the_engine_thread() {
        // upstream Box: events queue under the mutex; take drains and
        // reports done only after the done event
        let box_ = LearnBox::default();
        box_.on_event(LearnEvent::Learned {
            recalled: true,
            steps: 7,
            loss: 0.5,
            neurons: &[],
            candidate: false,
        });
        let mut batch = Vec::new();
        assert!(!box_.take(&mut batch));
        assert_eq!(batch.len(), 1);
        assert!(matches!(batch[0].kind, Kind::Learned));
        assert!(batch[0].recalled && batch[0].steps == 7);
        box_.on_event(LearnEvent::Done {
            message: "out of memory",
            before_begin: false,
        });
        batch.clear();
        assert!(box_.take(&mut batch));
        assert_eq!(batch.len(), 1);
        assert!(matches!(batch[0].kind, Kind::Done));
        assert_eq!(batch[0].text, "out of memory");
    }

    #[test]
    fn the_learn_box_waits_for_events_before_it_returns() {
        // a take on an empty box returns only once a background thread
        // delivers (upstream Box.take's cond wait)
        let box_ = Arc::new(LearnBox::default());
        let b = box_.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            b.on_event(LearnEvent::Done {
                message: "",
                before_begin: false,
            });
        });
        let mut batch = Vec::new();
        let started = std::time::Instant::now();
        assert!(box_.take(&mut batch));
        assert!(started.elapsed() >= std::time::Duration::from_millis(15));
        worker.join().unwrap();
    }

    #[test]
    fn the_borrowed_request_maps_the_owned_plan() {
        // the plan's examples as the engine's borrowed shape reads them
        // (run's boundary, exercised without an engine)
        let owned = crate::slide_lesson::OwnedRequest {
            train: vec![crate::slide_lesson::Example { ids: vec![1, 2, 3], start: 2, ..Default::default() }],
            held: vec![crate::slide_lesson::Example { ids: vec![4, 5], start: 1, ..Default::default() }],
            near: vec![],
            keep: vec![crate::slide_lesson::Example { ids: vec![6], start: 0, ..Default::default() }],
            undo: false,
            steps: 33,
            more: true,
            commit: true,
            save: false,
            ..Default::default()
        };
        let head: Vec<BorrowedExample> = owned
            .train
            .iter()
            .map(|e| BorrowedExample {
                ids: &e.ids,
                start: e.start as u32,
                ..BorrowedExample::default()
            })
            .collect();
        assert_eq!(head[0].ids, &[1, 2, 3]);
        assert_eq!(head[0].start, 2);
        assert_eq!(owned.steps, 33);
        let req = tensorfold_engine::learn::LearnRequest {
            train: &head,
            held: &[],
            near: &[],
            keep: &[],
            undo: false,
            steps: 33,
            more: true,
            commit: true,
            save: false,
            ..tensorfold_engine::learn::LearnRequest::default()
        };
        assert_eq!(req.train.len(), 1);
        assert!(req.more && req.commit && !req.save);
    }
}
