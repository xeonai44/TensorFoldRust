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
use axum::response::{Html, IntoResponse, Response, Sse};
use serde_json::{json, Value};
use std::sync::Arc;

use crate::state::AppState;
use crate::{slide_graph, slide_lesson, slide_recheck};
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

/// GET /v1/slide/graph: the facts as the graph renders them, or an
/// explicit read-only audit with `?audit=1` (upstream slide.zig:22 graph).
pub async fn graph(
    State(state): State<Arc<AppState>>,
    uri: axum::http::Uri,
) -> Response {
    let path = uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or_else(|| uri.path());
    let opts = match crate::slide_audit::options(path) {
        Ok(o) => o,
        Err(_) => return refuse(400, "invalid audit options"),
    };
    if let Some(o) = opts {
        return crate::slide_audit::serve(&state, o);
    }
    let dir = folder(&state);
    (
        [(header::CONTENT_TYPE, "application/json")],
        state.slide.render_at(dir.as_deref()),
    )
        .into_response()
}

/// DELETE /v1/slide/graph: the graph goes; the weights keep what they
/// learned (upstream slide.zig:28 forget).
pub async fn forget(State(state): State<Arc<AppState>>) -> Response {
    // the bank's files go first: when they cannot, nothing is cleared and the reply says so
    if state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.folded_memory)
    {
        if let Some(why) = crate::slide_memory::clear_all(&state) {
            return refuse(500, &why);
        }
    }
    state.slide.clear();
    (
        [(header::CONTENT_TYPE, "application/json")],
        "{\"cleared\": true}".to_string(),
    )
        .into_response()
}

/// GET /v1/slide/inflight: live status of the background in-flight chat
/// learner (upstream `slide_memory.zig:455 inflightStatus`).
pub async fn inflight(State(state): State<Arc<AppState>>) -> Response {
    let body = crate::slide_memory::inflight_status(&state);
    (
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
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
    if state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.folded_memory)
    {
        let opts = crate::slide_memory::learn_opts(&raw);
        return sse_response(state, move |state, out| {
            crate::slide_memory::learn(&state, out, &text, &source, opts);
        });
    }
    let recall = match crate::slide_metrics_route::read(&state, &raw) {
        Ok(r) => r,
        Err(why) => return refuse(400, why),
    };
    let correcting = match crate::slide_correction::requested(&raw) {
        Ok(c) => c,
        Err(_) => return refuse(400, "correction must be true or false"),
    };
    let supplied = match crate::slide_supplied::read(&raw) {
        Ok(q) => q,
        Err(e) => return refuse(400, crate::slide_supplied::message(e)),
    };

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

    // the folder's originals are kept before its first lesson or delete
    // (upstream slide.zig:115 keepOriginals inside the learning lock)
    {
        let _learning = state.teacher.lock().unwrap();
        if let Err((code, why)) = keep_originals(&state) {
            return refuse(code, &why);
        }
    }
    let (tx, rx) =
        tokio::sync::mpsc::unbounded_channel::<crate::slide_stream::Frame>();
    let state_for_task = state.clone();
    tokio::task::spawn_blocking(move || {
        let mut out = Out::new(tx);
        if let Err(e) = out.start(5000) {
            out.fail(&format!("the lesson stream could not start ({e})"));
            return;
        }
        learn_flow(state_for_task, out, &text, &source, recall, supplied, correcting);
    });
    Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)).into_response()
}

/// POST /v1/slide/consolidate: sleep-time consolidation of Folded
/// Memory Weights (upstream `slide_memory.zig:245 consolidate`).
pub async fn consolidate(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    if body.len() > BODY_LIMIT {
        return refuse(400, "request body exceeds the 32 MiB limit");
    }
    let parsed: Value = match serde_json::from_slice(if body.is_empty() {
        b"{}".as_slice()
    } else {
        &body
    }) {
        Ok(v) => v,
        Err(e) => return refuse(400, &e.to_string()),
    };
    let state_for = state.clone();
    let result = tokio::task::spawn_blocking(move || {
        crate::slide_memory::consolidate(&state_for, &parsed)
    })
    .await
    .unwrap_or_else(|_| Err((500, "consolidation did not finish".to_string())));
    match result {
        Ok(body) => (
            [(header::CONTENT_TYPE, "application/json")],
            body,
        )
            .into_response(),
        Err((code, message)) => refuse(code, &message),
    }
}

/// The learn stream's body, off the async runtime (upstream learn after
/// the probe: the teacher lock, the facts, the graph adds, the per-fact
/// lessons, the save at the end).
fn learn_flow(
    state: Arc<AppState>,
    mut out: Out,
    text: &str,
    source: &str,
    recall: Vec<crate::slide_recall_input::Item>,
    supplied: Vec<String>,
    correcting: bool,
) {
    // one /learn at a time: a lesson's later rounds continue its rows
    // (upstream srv.teacher.learning.lockUncancelable)
    let mut teacher = state.teacher.lock().unwrap();
    let facts = match crate::slide_found::facts(&state, text, source) {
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
    let reserved = match crate::slide_reserved::Reserved::init(&state, &recall) {
        Ok(r) => r,
        Err(e) => return out.fail(&e.message),
    };
    let mut ids = Vec::with_capacity(facts.len());
    for fact in &facts {
        let id = state.slide.add(fact, source, now());
        out.event("fact", json!({ "id": id, "text": fact }));
        ids.push(id);
    }
    // facts learned before this server started asked once, so a fact a
    // lesson finds forgotten is one it made forget
    match slide_recheck::check(&state, 0, slide_recheck::Which::Unjudged, &[]) {
        Ok(before) => {
            for r in before {
                out.event(
                    "recheck",
                    json!({
                        "id": 0,
                        "fact": r.fact.id,
                        "text": r.fact.text,
                        "recalled": r.recalled,
                        "was": r.recalled,
                    }),
                );
            }
        }
        Err(e) => crate::log::line(&format!(
            "slide: the facts learned before could not be asked again: {}",
            e.message
        )),
    }
    for (fact, id) in facts.iter().zip(ids.iter()) {
        if !out.alive() {
            break;
        }
        crate::slide_fact::learn(
            &state,
            &mut teacher,
            &out,
            fact,
            *id,
            source,
            &facts,
            &supplied,
            &recall,
            reserved.clone(),
            correcting,
        );
    }
    finish_learning(&state, &mut out);
}

/// Save even after a disconnected client or lesson error, then close a
/// stream only after its save result (upstream `slide.zig:145
/// finishLearning`).
pub fn finish_learning(state: &AppState, out: &mut Out) {
    out.stage(0, "saving");
    if let Some(why) = save_all(state) {
        out.event("failed", json!({ "phase": "saving", "message": why }));
    } else {
        out.event("saved", json!({ "saved": true }));
    }
    out.done();
}

/// What a lesson's rounds left: which facts come back, the steps taken,
/// and why it stopped early (None: it did not) (upstream slide.zig:84
/// Rounds).
pub struct Rounds {
    pub recalled: Vec<bool>,
    pub steps: u32,
    pub why: Option<String>,
}

/// Rounds a lesson gets when no held-out answer ever came back (upstream
/// `slide.zig:187 give_up`).
const GIVE_UP: u32 = 5;

/// The facts learned before `id` asked again, each verdict on the stream;
/// those that came back before and not now (upstream `earlierLost`).
fn earlier_lost(
    state: &AppState,
    out: &Out,
    id: u32,
    before: &[slide_graph::Earlier],
) -> Result<Vec<slide_recheck::Result_>, String> {
    let began = now();
    let results = slide_recheck::check(state, id, slide_recheck::Which::All, before)
        .map_err(|e| e.message.clone())?;
    let mut back = 0u32;
    for r in &results {
        back += u32::from(r.recalled);
        out.event(
            "recheck",
            json!({
                "id": id,
                "fact": r.fact.id,
                "text": r.fact.text,
                "recalled": r.recalled,
                "was": r.was,
            }),
        );
    }
    let lost = slide_recheck::forgotten(&results);
    if results.is_empty() {
        return Ok(lost);
    }
    let took = (now() - began) as f64 / 1000.0;
    crate::log::line(&format!(
        "slide: fact {id}'s lesson: the {} facts learned before asked again in {took:.1} s: {back} come back, {} forgotten",
        results.len(),
        lost.len()
    ));
    out.event(
        "rechecked",
        json!({
            "id": id,
            "facts": results.len(),
            "recalled": back,
            "forgotten": lost.len(),
            "seconds": took,
        }),
    );
    Ok(lost)
}

/// The facts learned before asked again once a lesson is taken out
/// (upstream `afterTakeOut`).
fn after_take_out(
    state: &AppState,
    out: &Out,
    id: u32,
    before: &[slide_graph::Earlier],
    lost: &[slide_recheck::Result_],
) {
    let still = match earlier_lost(state, out, id, before) {
        Ok(s) => s,
        Err(e) => {
            crate::log::line(&format!(
                "slide: fact {id}: the facts learned before could not be asked again after its take-out: {e}"
            ));
            return;
        }
    };
    let mut back = 0u32;
    for l in lost {
        if !still.iter().any(|x| x.fact.id == l.fact.id) {
            back += 1;
        }
    }
    crate::log::line(&format!(
        "slide: fact {id} taken out: of the {} facts it made forget, {back} come back; {} facts that came back before it do not now",
        lost.len(),
        still.len()
    ));
    out.event(
        "restored",
        json!({
            "id": id,
            "forgotten": lost.len(),
            "back": back,
            "lost": still.len(),
        }),
    );
}

/// The open lesson taken out whole, and why (upstream `takeOut`).
fn take_out_lesson(state: &AppState, out: &mut Rounds, id: u32, why: String) {
    let _ = run(
        state,
        &OwnedRequest {
            drop: true,
            ..OwnedRequest::default()
        },
    );
    state.slide.placed(id, &[]);
    out.recalled.iter_mut().for_each(|r| *r = false);
    out.why = Some(why.clone());
    crate::log::line(&format!("slide: fact {id}: {why}"));
}

/// A lesson in checked rounds until its fact comes back, then the facts
/// before it asked again (upstream `slide.zig:90 rounds`).
pub(crate) fn rounds_flow(
    state: &AppState,
    _teacher: &mut slide_lesson::Teacher,
    plan: &slide_lesson::Plan,
    out_stream: &Out,
    id: u32,
) -> Rounds {
    let mut out = Rounds {
        recalled: vec![false; plan.facts.len()],
        steps: 0,
        why: None,
    };
    let mut routed: u32 = 0;
    let mut repaired: u32 = 0;
    let before = state.slide.earlier(id);
    let mut committed = false;
    let mut had_round = false;
    let mut asked_after = false;
    let mut unchecked = false;
    let mut streak: u32 = 0;
    let mut ever = false;
    for round in 0..(slide_lesson::ROUNDS + slide_lesson::REROUTES as u32 + slide_recheck::REPAIRS) {
        let began = now();
        let mut request = plan.full.clone();
        request.more = round > 0;
        state.slide.round(id, round + 1);
        out_stream.stage(id, "initializing");
        let held = match run_reported(state, &request, id, Some(out_stream)) {
            Outcome::Learned {
                recalled, steps, ..
            } => {
                had_round = true;
                out.steps += steps;
                recalled
            }
            Outcome::Failed(message) => {
                out.why = Some(message);
                finish(&mut out, state, id, &before, asked_after, committed, had_round);
                return out;
            }
            _ => {
                finish(&mut out, state, id, &before, asked_after, committed, had_round);
                return out;
            }
        };
        let learned = (now() - began) as f64 / 1000.0;
        unchecked = false;
        let checked = now();
        state.slide.phase(id, crate::slide_graph::Phase::Checking);
        out_stream.stage(id, "checking");
        let verdict = match crate::slide_verify::verify(
            state,
            plan,
            held || round + 1 >= slide_lesson::ROUNDS,
        ) {
            Ok(v) => v,
            Err(e) => crate::slide_verify::Verdict {
                recalled: out.recalled.clone(),
                took: None,
                damage: Some(match e.message.as_str() {
                    "it started repeating itself" => "it started repeating itself",
                    "a fact leaked into an answer about something else" => {
                        "a fact leaked into an answer about something else"
                    }
                    "an answer about something else changed" => {
                        "an answer about something else changed"
                    }
                    _ => "a check failed",
                }),
            },
        };
        let all_back = verdict.recalled.iter().all(|r| *r);
        state.slide.checked(id, verdict.damage.is_none() && all_back);
        crate::log::line(&format!(
            "slide: round {}: {} steps ({learned:.1} s learning, {:.1} s checking); the held-out answers {}, and {} when asked",
            round + 1,
            out.steps,
            (now() - checked) as f64 / 1000.0,
            if held { "come back" } else { "do not come back" },
            if all_back { "come back" } else { "do not come back" }
        ));
        if let Some(took) = &verdict.took {
            if routed as usize == slide_lesson::REROUTES {
                let _ = run(
                    state,
                    &OwnedRequest {
                        drop: true,
                        ..OwnedRequest::default()
                    },
                );
                state.slide.placed(id, &[]);
                out.why = Some(format!(
                    "taken out: sub-check took failed: it kept answering questions about something else, last \"{}\"",
                    took.question
                ));
                out.recalled.iter_mut().for_each(|r| *r = false);
                finish(&mut out, state, id, &before, asked_after, committed, had_round);
                return out;
            }
            routed += 1;
            let prompt = match crate::slide_ask::prompt_only(state, None, &took.question) {
                Ok(p) => p,
                Err(e) => {
                    out.why = Some(e.message);
                    finish(&mut out, state, id, &before, asked_after, committed, had_round);
                    return out;
                }
            };
            let kept_ex = match slide_lesson::example(
                state,
                None,
                &took.question,
                &took.before,
                &[],
            ) {
                Ok(k) => k,
                Err(e) => {
                    out.why = Some(e.message);
                    finish(&mut out, state, id, &before, asked_after, committed, had_round);
                    return out;
                }
            };
            if let Outcome::Failed(message) = run_reported(
                state,
                &OwnedRequest {
                    unasked: vec![prompt],
                    kept: vec![kept_ex],
                    reroute: true,
                    ..OwnedRequest::default()
                },
                id,
                Some(out_stream),
            ) {
                out.why = Some(message);
                finish(&mut out, state, id, &before, asked_after, committed, had_round);
                return out;
            }
            crate::log::line(&format!(
                "slide: \"{}\" is handed back to the lesson, its answer to stay as it was",
                took.question
            ));
            state
                .slide
                .note(id, &format!("handed back to the lesson: \"{}\"", took.question));
            continue;
        }
        if let Some(why) = verdict.damage {
            let _ = run(
                state,
                &OwnedRequest {
                    undo: true,
                    ..OwnedRequest::default()
                },
            );
            state.slide.placed(id, &[]);
            out.recalled.iter_mut().for_each(|r| *r = false);
            out.why = Some(format!(
                "round {} taken back: sub-check damage failed: {why}",
                round + 1
            ));
            finish(&mut out, state, id, &before, asked_after, committed, had_round);
            return out;
        }
        out.recalled = verdict.recalled;
        streak = if out.recalled.iter().all(|r| *r) {
            streak + 1
        } else {
            0
        };
        ever = ever || streak > 0;
        if !ever && round + 1 >= GIVE_UP {
            break;
        }
        if (held || streak >= 2)
            && out.recalled.iter().all(|r| *r)
            && round + 1 >= slide_lesson::MIN_ROUNDS
        {
            let lost = match earlier_lost(state, out_stream, id, &before) {
                Ok(l) => l,
                Err(e) => {
                    take_out_lesson(
                        state,
                        &mut out,
                        id,
                        format!(
                            "taken out: the facts learned before could not be asked again ({e})"
                        ),
                    );
                    finish(&mut out, state, id, &before, asked_after, committed, had_round);
                    return out;
                }
            };
            if lost.is_empty() {
                if let Err(e) = crate::slide_shrink::run(state, plan, out_stream, id) {
                    out.why = Some(e.message);
                    finish(&mut out, state, id, &before, asked_after, committed, had_round);
                    return out;
                }
                if let Some(why) = crate::slide_metrics::candidate(state, plan, id) {
                    take_out_lesson(state, &mut out, id, why);
                    finish(&mut out, state, id, &before, asked_after, committed, had_round);
                    return out;
                }
                committed = true;
                if state.config.slide_take_out_check {
                    take_out_lesson(
                        state,
                        &mut out,
                        id,
                        "taken out to check that a take-out puts the facts before it back (TF_SLIDE_TAKE_OUT_CHECK)".to_string(),
                    );
                    after_take_out(state, out_stream, id, &before, &[]);
                    asked_after = true;
                    finish(&mut out, state, id, &before, asked_after, committed, had_round);
                }
                return out;
            }
            let who = slide_recheck::names(&lost);
            if repaired < slide_recheck::REPAIRS {
                let (prompts, kept) = match slide_recheck::keeps(state, &lost) {
                    Ok(b) => b,
                    Err(e) => {
                        take_out_lesson(state, &mut out, id, e.message);
                        finish(&mut out, state, id, &before, asked_after, committed, had_round);
                        return out;
                    }
                };
                if !kept.is_empty() {
                    repaired += 1;
                    crate::log::line(&format!(
                        "slide: fact {id}'s lesson made the model forget {who}: fitted again with their held-out answers kept as they were (repair {repaired} of {})",
                        slide_recheck::REPAIRS
                    ));
                    out_stream.event(
                        "repair",
                        json!({
                            "id": id,
                            "message": format!("it made the model forget {who}: fitted again with their answers kept"),
                        }),
                    );
                    if let Outcome::Failed(message) = run_reported(
                        state,
                        &OwnedRequest {
                            unasked: prompts,
                            kept,
                            reroute: true,
                            ..OwnedRequest::default()
                        },
                        id,
                        Some(out_stream),
                    ) {
                        take_out_lesson(state, &mut out, id, message);
                        finish(&mut out, state, id, &before, asked_after, committed, had_round);
                        return out;
                    }
                    unchecked = true;
                    continue;
                }
            }
            take_out_lesson(
                state,
                &mut out,
                id,
                if repaired > 0 {
                    format!("taken out: it made the model forget {who}, still after {repaired} repairs")
                } else {
                    format!("taken out: it made the model forget {who}")
                },
            );
            after_take_out(state, out_stream, id, &before, &lost);
            asked_after = true;
            finish(&mut out, state, id, &before, asked_after, committed, had_round);
            return out;
        }
    }
    if unchecked {
        take_out_lesson(
            state,
            &mut out,
            id,
            "taken out: its last repair was never checked".to_string(),
        );
        after_take_out(state, out_stream, id, &before, &[]);
        asked_after = true;
        finish(&mut out, state, id, &before, asked_after, committed, had_round);
        return out;
    }
    if !out.recalled.iter().all(|r| *r) {
        let _ = run(
            state,
            &OwnedRequest {
                drop: true,
                ..OwnedRequest::default()
            },
        );
        state.slide.placed(id, &[]);
    }
    finish(&mut out, state, id, &before, asked_after, committed, had_round);
    out
}

fn finish(
    out: &mut Rounds,
    state: &AppState,
    id: u32,
    before: &[slide_graph::Earlier],
    asked_after: bool,
    committed: bool,
    had_round: bool,
) {
    if !committed && had_round {
        if let Some(why) = &out.why {
            let _ = run(
                state,
                &OwnedRequest {
                    drop: true,
                    ..OwnedRequest::default()
                },
            );
            state.slide.placed(id, &[]);
            crate::log::line(&format!("slide: fact {id}: {why}"));
        }
    }
    if !asked_after && !out.recalled.iter().all(|r| *r) {
        state.slide.restore_checks(before);
    }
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
    run_for(state, request, 0, None)
}

/// One lesson whose progress also reaches its open stream (upstream
/// `slide.zig:164 runReported`).
pub(crate) fn run_reported(
    state: &AppState,
    request: &crate::slide_lesson::OwnedRequest,
    id: u32,
    out: Option<&Out>,
) -> Outcome {
    run_for(state, request, id, out)
}

/// One lesson through the engine's learner, with fact `id`'s progress and
/// neurons reported to the graph (upstream slide.zig:164 runReported).
fn run_for(
    state: &AppState,
    request: &crate::slide_lesson::OwnedRequest,
    id: u32,
    out: Option<&Out>,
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
    let audit_probes: Vec<tensorfold_engine::pocket_audit::Probe<'_>> = request
        .audit
        .as_ref()
        .map(|a| {
            a.probes
                .iter()
                .map(|ids| tensorfold_engine::pocket_audit::Probe { ids })
                .collect()
        })
        .unwrap_or_default();
    let audit_request = request.audit.as_ref().map(|a| {
        tensorfold_engine::pocket_audit::Request {
            probe_only: a.probe_only,
            completed: a.completed.as_ref(),
            neurons: &a.neurons,
            probes: &audit_probes,
            peaks: &a.peaks,
        }
    });
    let borrowed = Borrowed {
        audit: audit_request.as_ref(),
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
                            if let Some(o) = out {
                                o.progress(id, &lp);
                            }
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
/// slide.zig:198 Out -> slide_stream.zig).
pub(crate) use crate::slide_stream::Out;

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
pub(crate) fn refuse(code: u16, message: &str) -> Response {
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

/// What the server says while a delete's put-back has not reached the
/// device (upstream `slide.zig:487 unplaced`).
pub const UNPLACED: &str = "a delete could not be put back on the device, so replies are refused until it is: send the delete again to retry it, or restart the server";

/// What a delete says when a layer it touched would move again at the
/// save (upstream `slide.zig:504 rounds_again`).
pub const ROUNDS_AGAIN: &str = "a layer the delete touched would round to other 4-bit values when saved, so the delete was put back and nothing was written";

/// An engine's failure message in words (upstream `slide.zig:490
/// engineWords`).
pub fn engine_words(message: &str) -> String {
    if message == "LayerRoundsAgain" {
        return ROUNDS_AGAIN.to_string();
    }
    if message == "PutBackNotOnDevice" {
        return UNPLACED.to_string();
    }
    message.to_string()
}

/// A lesson failure in words (upstream `slide.zig:496 lessonWords`).
pub fn lesson_words(message: &str) -> String {
    if message == "LayerRoundsAgain" {
        "a fitted layer would change its 4-bit values when saved, so this lesson could not be accepted".to_string()
    } else {
        message.to_string()
    }
}

/// The folder's path as the graph's live view records it.
pub(crate) fn folder(state: &AppState) -> Option<String> {
    state.config.model_dir.as_ref().map(|p| p.display().to_string())
}

/// The folder's original files kept before its first lesson or delete, else
/// refused with why (upstream `slide.zig:156 keepOriginals`). `Err` carries
/// the HTTP status and message; `Ok` means go on.
pub fn keep_originals(state: &AppState) -> Result<(), (u16, String)> {
    let Some(dir) = folder(state) else {
        return Ok(());
    };
    let graph = state
        .config
        .slide_graph
        .as_ref()
        .map(|p| p.display().to_string());
    let checked = state
        .snapshot_checked
        .load(std::sync::atomic::Ordering::Acquire);
    let opts = tensorfold_lanes::originals::Options {
        checked,
        ..tensorfold_lanes::originals::Options::default()
    };
    let mut why = String::new();
    let kept = match tensorfold_lanes::originals::keep(
        &dir,
        graph.as_deref(),
        &opts,
        &mut why,
    ) {
        Ok(k) => k,
        Err(e) => {
            if why.is_empty() {
                why = e.name().to_string();
            }
            crate::log::line(&format!("slide: {why}"));
            let status = if matches!(e, tensorfold_lanes::originals::Error::NoSpace) {
                507
            } else {
                500
            };
            return Err((status, why));
        }
    };
    state
        .snapshot_checked
        .store(true, std::sync::atomic::Ordering::Release);
    let gb = kept.bytes as f64 / 1e9;
    let at = tensorfold_lanes::originals::FOLDER_NAME;
    let earlier = "; it had learned before, so a rollback returns it to this point, not to the model as pulled";
    if kept.made {
        crate::log::line(&format!(
            "slide: {dir}'s original files kept in {at} before its first lesson or delete: {} files, {gb:.1} GB, {} cloned, in {:.1} s{}",
            kept.files,
            kept.cloned,
            kept.seconds,
            if kept.taught { earlier } else { "" }
        ));
    }
    if kept.checked {
        crate::log::line(&format!(
            "slide: {dir}'s snapshot in {at} matches its manifest: {} files, {gb:.1} GB hashed in {:.1} s",
            kept.files, kept.seconds
        ));
    }
    Ok(())
}

/// Every kept lesson into the model's shards, timed (upstream
/// `slide.zig:374 saveAll`). The upstream `originals.keep` snapshot and
/// `slide_model.written` scan are not ported (the port has no originals
/// module or model scan wiring); a failed save returns its message.
pub fn save_all(state: &AppState) -> Option<String> {
    let dir = folder(state);
    state.slide.saving(dir.as_deref());
    let began = now();
    let failed: Option<String> = match run(
        state,
        &OwnedRequest {
            save: true,
            ..OwnedRequest::default()
        },
    ) {
        Outcome::Failed(message) => Some(lesson_words(&message)),
        Outcome::Refused(_) => Some("the engine could not take the save".to_string()),
        _ => None,
    };
    if let Some(why) = &failed {
        crate::log::line(&format!(
            "slide: the learned neurons could not be saved into the model's files: {why}"
        ));
    }
    state.slide.save_ended(
        dir.as_deref(),
        (now() - began) as f64 / 1000.0,
        failed.as_deref(),
    );
    failed
}

/// Request an explicit read-only audit from the engine (upstream
/// `slide.run` with an `audit` request): `probe_only` asks whether the
/// learner supports audits; otherwise the peaks are written by the fake
/// or learner.
pub(crate) fn run_audit(
    state: &AppState,
    probe_only: bool,
    neurons: &[tensorfold_engine::learn::Neuron],
    probe_ids: &[Vec<u32>],
    peaks: &mut [tensorfold_engine::pocket_audit::Peak],
) -> (Outcome, bool) {
    use tensorfold_engine::learn::LearnRequest as Borrowed;
    use tensorfold_engine::pocket_audit::{Peaks, Probe, Request as AuditRequest};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    let Some(engine) = state.engine.as_ref() else {
        return (Outcome::Refused(LearnError::Unsupported), false);
    };
    let completed = Arc::new(AtomicBool::new(false));
    let probes: Vec<Probe<'_>> = probe_ids.iter().map(|ids| Probe { ids }).collect();
    let peaks_store = Peaks::new(peaks.to_vec());
    let request = AuditRequest {
        probe_only,
        completed: Some(&completed),
        neurons,
        probes: &probes,
        peaks: &peaks_store,
    };
    let borrowed = Borrowed {
        audit: Some(&request),
        ..Borrowed::default()
    };
    let box_ = LearnBox::default();
    if let Err(e) = engine.learn(&borrowed, &mut BoxSink(std::ptr::NonNull::from(&box_))) {
        return (Outcome::Refused(e), false);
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
                }
                Kind::Progress => {}
                Kind::Done => {
                    if !c.text.is_empty() {
                        outcome = Outcome::Failed(c.text.clone());
                    }
                }
            }
        }
        batch.clear();
        if finished {
            peaks_store.copy_to(peaks);
            return (
                outcome,
                completed.load(std::sync::atomic::Ordering::SeqCst),
            );
        }
    }
}

/// A blocking lesson body as an SSE response: the body runs off the async
/// runtime and feeds the stream through `Out` (upstream's raw connection
/// write). The body owns its `Out` and must finish it (`done`/`fail`).
pub(crate) fn sse_response<F>(state: Arc<AppState>, body: F) -> Response
where
    F: FnOnce(Arc<AppState>, &mut Out) + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<crate::slide_stream::Frame>();
    let mut out = Out::new(tx);
    if let Err(e) = out.start(5000) {
        out.fail(&format!("the lesson stream could not start ({e})"));
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
        return Sse::new(stream).into_response();
    }
    tokio::task::spawn_blocking(move || {
        body(state, &mut out);
    });
    let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
    Sse::new(stream).into_response()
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
    /// Port-added: an owned request's audit maps through `run_for` into the
    /// engine's learn call, writing back the caller's shared peaks and
    /// completion flag.
    #[test]
    fn owned_request_audit_maps_through_run_for() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use tensorfold_engine::pocket_audit::{OwnedAudit, Peak, Peaks, Probe, Request as AuditRequest};
        use tensorfold_engine::{Engine, EventSink, Id, Request as EngineRequest, Status};

        struct FakeAudit;
        impl Engine for FakeAudit {
            fn info(&self) -> tensorfold_engine::Info {
                tensorfold_engine::Info::default()
            }
            fn submit(
                &self,
                _id: Id,
                _request: Box<EngineRequest<'static>>,
                _sink: Box<dyn EventSink + Send>,
            ) -> Result<(), tensorfold_engine::SubmitError> {
                Err(tensorfold_engine::SubmitError::Busy)
            }
            fn cancel(&self, _id: Id) {}
            fn status(&self, _stream_tokens: &mut [u32]) -> Status {
                Status::default()
            }
            fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::Memory> {
                None
            }
            fn learn(
                &self,
                request: &tensorfold_engine::learn::LearnRequest,
                sink: &mut dyn tensorfold_engine::learn::LearnSink,
            ) -> Result<(), tensorfold_engine::learn::LearnError> {
                let r = request
                    .audit
                    .ok_or(tensorfold_engine::learn::LearnError::Unsupported)?;
                r.validate()
                    .map_err(|_| tensorfold_engine::learn::LearnError::Unsupported)?;
                r.peaks.set(
                    0,
                    Peak {
                        activation: 0.5,
                        row: 7,
                    },
                );
                if let Some(done) = r.completed {
                    done.store(true, Ordering::Release);
                }
                sink.event(tensorfold_engine::learn::LearnEvent::Done {
                    message: "",
                    before_begin: false,
                });
                Ok(())
            }
        }

        let completed = Arc::new(AtomicBool::new(false));
        let peaks = Peaks::zeros(1);
        let ids = [1u32, 2, 3];
        let probes = [Probe { ids: &ids }];
        let neuron = tensorfold_engine::learn::Neuron {
            layer: 1,
            neuron: 2,
            key: tensorfold_engine::learn::NeuronKey::Reply,
        };
        let borrowed = AuditRequest {
            completed: Some(&completed),
            neurons: &[neuron],
            probes: &probes,
            peaks: &peaks,
            ..AuditRequest::default()
        };
        let owned = crate::slide_lesson::OwnedRequest {
            audit: Some(OwnedAudit::from_borrowed(&borrowed)),
            ..crate::slide_lesson::OwnedRequest::default()
        };
        let mut state = AppState::new(crate::Config::new("m".into()));
        state.engine = Some(Arc::new(FakeAudit));
        let outcome = run(&state, &owned);
        assert!(matches!(outcome, Outcome::None));
        assert!(completed.load(Ordering::Acquire));
        assert_eq!(peaks.snapshot()[0].row, 7);
        assert_eq!(peaks.snapshot()[0].activation, 0.5);
    }

    /// Port-added: the folder's original files are cloned before its first
    /// lesson and the snapshot is checked rather than remade afterwards
    /// (upstream slide.zig:156 keepOriginals, originals.zig keep).
    #[test]
    fn keep_originals_snapshots_the_model_folder_once_then_checks_it() {
        let dir = std::env::temp_dir().join(format!(
            "tf-slide-originals-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{\"model_type\":\"x\"}").unwrap();
        let mut cfg = crate::Config::new("m".into());
        cfg.model_dir = Some(dir.clone());
        let state = AppState::new(cfg);
        keep_originals(&state).expect("snapshot");
        assert!(dir.join(".tensorfold-original").join("config.json").is_file());
        assert!(state
            .snapshot_checked
            .load(std::sync::atomic::Ordering::Acquire));
        // the second time checks the existing manifest instead of remaking
        keep_originals(&state).expect("checked");
        let _ = std::fs::remove_dir_all(&dir);
    }

}
