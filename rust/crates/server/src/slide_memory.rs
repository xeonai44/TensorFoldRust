//! HTTP and in-flight handlers for /v1/slide/{learn,consolidate,inflight,
//! fact/{id},facts,graph} under Folded Memory Weights.
//!
//! Port of `zig/src/server/slide_memory.zig` (532 lines). The engine's
//! `memoryOp` vtable is reached through [`MemoryOps`], attached by the
//! host (`AppState::with_memory`); the server's LaneHost wiring lives in
//! the CLI's nemotron serve path. The living memory text pipeline
//! (chunker, whitener constants, digest) is the workspace's
//! `tensorfold_living::memory`.
//!
//! `learnBackground` (the in-flight chat worker over
//! `slide_inflight::Worker`) and `inflightStatus` (`GET /v1/slide/inflight`)
//! are wired too; `clearAll`, `forgetOne`, `forgetMany`, `learn` and
//! `consolidate` are ported.

use crate::slide::Out;
use crate::slide_memory_cues::{generate_concept_cues, verify_contradiction_with_memory};
use crate::state::AppState;
use serde_json::{json, Value};
use tensorfold_core::memory_api::{
    Consolidate, FindConflicts, Init, MemoryOp, MemoryResult, PublishParent, TeachChunk,
};
use tensorfold_living::memory::chunker;
use tensorfold_living::memory::whitener::CALIBRATION_TEXTS;

/// The engine-thread Folded Memory operations the server calls (upstream
/// `engine.memoryOp`). The host attaches an implementation over its
/// controller.
pub trait MemoryOps: Send + Sync {
    fn memory_op(&self, op: &MemoryOp<'_>) -> MemoryResult;
}

/// Upstream `slide_memory.zig:29 LearnOpts`.
#[derive(Clone, Copy, Debug)]
pub struct LearnOpts {
    pub replace_id: Option<u32>,
    pub standing: bool,
    pub consolidate: bool,
    pub is_update: bool,
    pub auto_revise: bool,
}

impl Default for LearnOpts {
    fn default() -> Self {
        LearnOpts {
            replace_id: None,
            standing: false,
            consolidate: true,
            is_update: false,
            auto_revise: true,
        }
    }
}

/// Upstream `types.zig:7` / `:13` shared framing for the first compile.
const SHARED_SYS_PREFIX: &str = "<|im_start|>system\nFacts and reference documents previously shared by the user. Answer accurately from these entries when relevant (keeping separate entries distinct). If a detail is not mentioned in these entries, say you do not know.\n";
const SHARED_SYS_SUFFIX: &str = "<|im_end|>\n";

/// The folded-memory route failures (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    FactPinned,
    EmptyText,
    BadConfig,
    MemoryInitFailed,
    TokenizerFailed,
    TeachFailed,
    SaveFailed,
    Cancelled,
    EmptyDocument,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::FactPinned => "FactPinned",
            Error::EmptyText => "EmptyText",
            Error::BadConfig => "BadConfig",
            Error::MemoryInitFailed => "MemoryInitFailed",
            Error::TokenizerFailed => "TokenizerFailed",
            Error::TeachFailed => "TeachFailed",
            Error::SaveFailed => "SaveFailed",
            Error::Cancelled => "Cancelled",
            Error::EmptyDocument => "EmptyDocument",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn memory_op(state: &AppState, op: &MemoryOp<'_>) -> MemoryResult {
    match &state.memory {
        Some(m) => m.memory_op(op),
        None => MemoryResult {
            err: Some("folded memory is unavailable"),
            ..MemoryResult::default()
        },
    }
}

fn encode(state: &AppState, text: &str) -> Result<Vec<u32>, Error> {
    let Some(t) = state.text.as_ref() else {
        return Err(Error::TokenizerFailed);
    };
    Ok(t.tokenizer.encode(text))
}

/// Calibrate the memory bank and compile its shared prefix; returns the
/// next unused parent id (upstream `ensureInit`).
fn ensure_init(state: &AppState) -> Result<u32, Error> {
    let cal_ids: Vec<Vec<u32>> = CALIBRATION_TEXTS
        .iter()
        .map(|txt| encode(state, txt))
        .collect::<Result<_, _>>()?;
    let cal_refs: Vec<&[u32]> = cal_ids.iter().map(Vec::as_slice).collect();
    let prefix_ids = encode(state, SHARED_SYS_PREFIX)?;
    let suffix_ids = encode(state, SHARED_SYS_SUFFIX)?;
    let res = memory_op(
        state,
        &MemoryOp::Init(Init {
            cal_ids: &cal_refs,
            prefix_ids: &prefix_ids,
            suffix_ids: &suffix_ids,
        }),
    );
    if let Some(msg) = res.err {
        crate::log::line(&format!("slide(v5): init failed: {msg}"));
        return Err(Error::MemoryInitFailed);
    }
    Ok(res.affected.max(1))
}

/// What one folded lesson compiled (upstream `CoreResult`).
#[derive(Clone, Debug)]
pub struct CoreResult {
    pub id: u32,
    pub unit_count: usize,
    pub total_tokens: u32,
    pub total_units: u32,
    pub bytes: u64,
    pub seconds: f64,
    pub is_standing: bool,
}

fn now() -> i64 {
    crate::slide_graph::now_ms()
}

/// Shared memory compiler behind learn and the background learner
/// (upstream `learnCore`).
fn learn_core(
    state: &AppState,
    text: &str,
    source: &str,
    opts: LearnOpts,
    out: Option<&Out>,
) -> Result<CoreResult, Error> {
    if let Some(old_id) = opts.replace_id {
        if let Some(old) = state.slide.find(old_id) {
            if old.pinned {
                return Err(Error::FactPinned);
            }
        }
    }
    let trimmed = text.trim_matches([' ', '\t', '\r', '\n']);
    if trimmed.is_empty() {
        return Err(Error::EmptyText);
    }
    let began = now();
    let min_next = ensure_init(state)?;
    state.slide.ensure_next_at_least(min_next);
    let is_standing =
        opts.standing || source == "policy" || source == "standing";
    let id = state.slide.add(trimmed, source, began);
    if let Some(o) = out {
        o.event("fact", json!({ "id": id, "text": trimmed }));
        o.event("learning", json!({ "id": id }));
        o.stage(id, "initializing");
    }
    state.slide.mark(id, crate::slide_graph::State::Learning);
    state.slide.phase(id, crate::slide_graph::Phase::Reading);
    let mut total_tokens: u32 = 0;
    let mut unit_count = 0usize;
    let mut superseded_pid: u32 = 0;

    if is_standing {
        let entry_text = format!(
            "\n- Standing instruction (always follow on every reply, including general-knowledge questions): {trimmed}\n"
        );
        let body_ids = encode(state, &entry_text)?;
        let res = memory_op(
            state,
            &MemoryOp::TeachChunk(TeachChunk {
                parent_id: id,
                body_ids: &body_ids,
                gate_ids: &[],
                is_standing: true,
                staged: true,
                ..TeachChunk::default()
            }),
        );
        if res.err.is_some() {
            let _ = memory_op(state, &MemoryOp::ForgetParent(id));
            return Err(Error::TeachFailed);
        }
        total_tokens = res.tokens;
        unit_count = 1;
    } else {
        let tc = |s: &str| -> usize {
            encode(state, s).map(|v| v.len()).unwrap_or_else(|_| s.len().div_ceil(4))
        };
        let chunks = chunker::chunk_document(trimmed, 550, Some(&tc));
        if chunks.is_empty() {
            return Err(Error::EmptyDocument);
        }
        let want_digest = opts.consolidate && chunks.len() >= 2;
        let total_steps = (chunks.len() + usize::from(want_digest)) as u32;

        for (ci, chunk) in chunks.iter().enumerate() {
            if out.is_some_and(|o| o.check()) {
                let _ = memory_op(state, &MemoryOp::ForgetParent(id));
                return Err(Error::Cancelled);
            }
            let prog = tensorfold_engine::learn::LearnProgress {
                phase: tensorfold_engine::learn::LearnPhase::Fitting,
                at: (ci + 1) as u32,
                of: total_steps,
                loss: 0.0,
                neurons: &[],
            };
            state.slide.progress(id, &prog);
            if let Some(o) = out {
                o.progress(id, &prog);
            }
            let entry_text = chunker::format_entry_text(&chunk.full_text, chunk.is_small_fact);
            let body_ids = match encode(state, &entry_text) {
                Ok(v) => v,
                Err(e) => {
                    let _ = memory_op(state, &MemoryOp::ForgetParent(id));
                    return Err(e);
                }
            };
            let gate_ids = match encode(state, &chunk.unique_body) {
                Ok(v) => v,
                Err(e) => {
                    let _ = memory_op(state, &MemoryOp::ForgetParent(id));
                    return Err(e);
                }
            };
            let title_ids = if chunk.title_line.is_empty() {
                Vec::new()
            } else {
                encode(state, &chunk.title_line).unwrap_or_default()
            };
            let cue_ids = if chunk.is_small_fact {
                generate_concept_cues(state, &chunk.unique_body)
            } else {
                Vec::new()
            };
            if chunks.len() == 1
                && chunk.is_small_fact
                && opts.auto_revise
                && opts.replace_id.is_none()
            {
                let cres = memory_op(
                    state,
                    &MemoryOp::FindConflicts(FindConflicts { gate_ids: &gate_ids }),
                );
                if cres.err.is_none() && cres.conflict_count > 0 {
                    let candidate_old = cres.conflict_ids[0];
                    if candidate_old != 0 && candidate_old != id {
                        let pinned = state
                            .slide
                            .find(candidate_old)
                            .map(|f| f.pinned)
                            .unwrap_or(false);
                        if !pinned
                            && (opts.is_update
                                || verify_contradiction_with_memory(state, trimmed))
                        {
                            superseded_pid = candidate_old;
                        }
                    }
                }
            }
            let res = memory_op(
                state,
                &MemoryOp::TeachChunk(TeachChunk {
                    parent_id: id,
                    body_ids: &body_ids,
                    gate_ids: &gate_ids,
                    title_ids: &title_ids,
                    cue_ids: &cue_ids,
                    is_small_fact: chunk.is_small_fact,
                    staged: true,
                    ..TeachChunk::default()
                }),
            );
            if res.err.is_some() {
                let _ = memory_op(state, &MemoryOp::ForgetParent(id));
                return Err(Error::TeachFailed);
            }
            total_tokens = total_tokens.saturating_add(res.tokens);
            unit_count += 1;
        }
        if want_digest && !out.is_some_and(|o| o.check()) {
            let prog = tensorfold_engine::learn::LearnProgress {
                phase: tensorfold_engine::learn::LearnPhase::Fitting,
                at: total_steps,
                of: total_steps,
                loss: 0.0,
                neurons: &[],
            };
            state.slide.progress(id, &prog);
            if let Some(o) = out {
                o.progress(id, &prog);
            }
            let digest_txt = chunker::build_extractive_digest(&chunks, 540, Some(&tc));
            if digest_txt.len() > 24 {
                if crate::slide_memory_cues::traced() {
                    crate::log::line(&format!(
                        "slide(v5) trace: verbatim extractive index ({} bytes)",
                        digest_txt.len()
                    ));
                }
                let d_entry = format!(
                    "\n---\n[Cross-Section Verbatim Index]\n{digest_txt}---\n"
                );
                if let Ok(d_body_ids) = encode(state, &d_entry) {
                    let dres = memory_op(
                        state,
                        &MemoryOp::TeachChunk(TeachChunk {
                            parent_id: id,
                            body_ids: &d_body_ids,
                            gate_ids: &[],
                            is_digest: true,
                            staged: true,
                            ..TeachChunk::default()
                        }),
                    );
                    if dres.err.is_none() {
                        total_tokens = total_tokens.saturating_add(dres.tokens);
                        unit_count += 1;
                    }
                }
            }
        }
    }

    if let Some(o) = out {
        o.stage(id, "saving");
    }
    let replace_buf = opts.replace_id.map(|old| [old]);
    let replace_ids: &[u32] = match &replace_buf {
        Some(buf) => buf,
        None => &[],
    };
    let save_res = memory_op(
        state,
        &MemoryOp::PublishParent(PublishParent {
            parent_id: id,
            replace_ids,
            superseded_id: if superseded_pid > 0 {
                Some(superseded_pid)
            } else {
                None
            },
        }),
    );
    if save_res.err.is_some() {
        return Err(Error::SaveFailed);
    }
    if let Some(old_id) = opts.replace_id {
        state.slide.note(old_id, &format!("replaced by fact {id}"));
        state.slide.mark(old_id, crate::slide_graph::State::Replaced);
    }
    if superseded_pid > 0 {
        state.inflight.note_revision();
        state
            .slide
            .note(superseded_pid, &format!("superseded by fact {id}"));
        state.slide.mark(superseded_pid, crate::slide_graph::State::Replaced);
        crate::log::line(&format!(
            "slide(v6): fact {id} superseded stale fact {superseded_pid} (undoable on delete)"
        ));
    }
    let secs = (now() - began) as f64 / 1000.0;
    let marker = [tensorfold_engine::learn::Neuron {
        layer: 0,
        neuron: (id & 0xffff) as u16,
        key: tensorfold_engine::learn::NeuronKey::Reply,
    }];
    state.slide.placed(id, &marker);
    state.slide.note(
        id,
        &format!(
            "folded into {id} {}unit{} ({total_tokens} tokens, {:.1} MiB total) in {secs:.2} s",
            if is_standing { "standing policy " } else { "memory " },
            if unit_count == 1 { "" } else { "s" },
            save_res.bytes as f64 / (1024.0 * 1024.0)
        ),
    );
    state.slide.mark(id, crate::slide_graph::State::Learned);
    crate::log::line(&format!(
        "slide(v5): fact {id} folded ({unit_count} units{}, {total_tokens} tokens, {} total units, {:.1} MiB) in {secs:.2} s",
        if is_standing { " standing" } else { "" },
        save_res.units,
        save_res.bytes as f64 / (1024.0 * 1024.0)
    ));
    Ok(CoreResult {
        id,
        unit_count,
        total_tokens,
        total_units: save_res.units,
        bytes: save_res.bytes,
        seconds: secs,
        is_standing,
    })
}

/// Folded-memory learn body for POST /v1/slide/learn (upstream
/// `slide_memory.zig:190 learn`). Called on the blocking task holding its
/// `Out`.
pub fn learn(state: &AppState, out: &mut Out, text: &str, source: &str, opts: LearnOpts) {
    let mut teacher = state.teacher.lock().unwrap();
    let _ = &mut *teacher;
    let res = learn_core(state, text, source, opts, Some(out));
    drop(teacher);
    match res {
        Ok(r) => {
            out.event("learned", json!({ "id": r.id, "steps": r.unit_count }));
            out.event("saved", json!({ "saved": true }));
            out.done();
        }
        Err(e) => {
            out.event(
                "failed",
                json!({ "message": format!("folded memory learn failed ({})", e.name()) }),
            );
            out.done();
        }
    }
}

/// Non-blocking background learn entry point called by
/// `slide_inflight::Worker` during live chat (upstream
/// `slide_memory.zig:329 learnBackground`). Returns the new fact's id, or
/// `None` when the lesson was skipped.
pub fn learn_background(
    state: &AppState,
    text: &str,
    source: &str,
    opts: LearnOpts,
) -> Option<u32> {
    let teacher = state.teacher.lock().unwrap_or_else(|e| e.into_inner());
    let res = learn_core(state, text, source, opts, None);
    drop(teacher);
    match res {
        Ok(r) => Some(r.id),
        Err(e) => {
            crate::log::line(&format!(
                "slide(v5) in-flight learn skipped ({})",
                e.name()
            ));
            None
        }
    }
}

/// Live status of the background in-flight chat learner
/// (`GET /v1/slide/inflight`) (upstream `slide_memory.zig:455 inflightStatus`).
pub fn inflight_status(state: &AppState) -> serde_json::Value {
    state.inflight.status_json()
}

/// Sleep-time consolidation (upstream `slide_memory.zig:245 consolidate`).
/// Returns the response JSON body or a refusal `(code, message)`.
pub fn consolidate(state: &AppState, body: &Value) -> Result<String, (u16, String)> {
    let folded = state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.folded_memory);
    if !folded {
        return Err((
            501,
            "consolidation requires Folded Memory Weights (--slide)".to_string(),
        ));
    }
    let compact_small = body
        .get("compact_small_facts")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let prune_superseded = body
        .get("prune_superseded")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let compact_policies = body
        .get("compact_policies")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let teacher = state.teacher.try_lock().map_err(|_| {
        (
            503,
            "a learn or delete request is running: send yours when it ends".to_string(),
        )
    })?;
    let _teacher = teacher;
    let began = now();
    let mut compacted: u32 = 0;
    let mut consolidated_id: u32 = 0;

    if compact_small {
        let facts = crate::slide_graph_delete::snapshot(&state.slide);
        let mut small_ids: Vec<u32> = Vec::new();
        let mut merged_txt = String::new();
        for f in &facts {
            if f.state != crate::slide_graph::State::Learned || f.pinned {
                continue;
            }
            if f.source == "policy" || f.source == "standing" {
                continue;
            }
            if f.text.is_empty() || f.text.len() > 256 {
                continue;
            }
            small_ids.push(f.id);
            merged_txt.push_str("- ");
            merged_txt.push_str(&f.text);
            merged_txt.push('\n');
        }
        if small_ids.len() >= 2 {
            if let Ok(min_next) = ensure_init(state) {
                state.slide.ensure_next_at_least(min_next);
                let new_id = state.slide.add(&merged_txt, "consolidated", began);
                let entry = format!(
                    "\n---\n[Consolidated User Facts]\n{merged_txt}---\n"
                );
                if let (Ok(b_ids), Ok(g_ids)) =
                    (encode(state, &entry), encode(state, &merged_txt))
                {
                    let tres = memory_op(
                        state,
                        &MemoryOp::TeachChunk(TeachChunk {
                            parent_id: new_id,
                            body_ids: &b_ids,
                            gate_ids: &g_ids,
                            is_small_fact: true,
                            staged: true,
                            ..TeachChunk::default()
                        }),
                    );
                    if tres.err.is_none() {
                        let pres = memory_op(
                            state,
                            &MemoryOp::PublishParent(PublishParent {
                                parent_id: new_id,
                                replace_ids: &small_ids,
                                superseded_id: None,
                            }),
                        );
                        if pres.err.is_none() {
                            for old_id in &small_ids {
                                state
                                    .slide
                                    .mark(*old_id, crate::slide_graph::State::Replaced);
                            }
                            state.slide.mark(new_id, crate::slide_graph::State::Learned);
                            compacted = small_ids.len() as u32;
                            consolidated_id = new_id;
                        }
                    }
                }
            }
        }
    }
    let cons = memory_op(
        state,
        &MemoryOp::Consolidate(Consolidate {
            prune_superseded,
            compact_policies,
        }),
    );
    if let Some(msg) = cons.err {
        return Err((500, msg.to_string()));
    }
    crate::log::line(&format!(
        "slide(v6): consolidated ({} pruned, {} policies fused, {} deltas compacted, {} clusters, {} active units, {:.1} MiB) in {:.2} s",
        cons.pruned,
        cons.affected,
        cons.deltas,
        cons.clusters,
        cons.units,
        cons.bytes as f64 / (1024.0 * 1024.0),
        (now() - began) as f64 / 1000.0
    ));
    Ok(json!({
        "consolidated": true,
        "units": cons.units,
        "bytes": cons.bytes,
        "pruned_superseded": cons.pruned,
        "consolidated_policies": cons.affected,
        "clusters": cons.clusters,
        "compacted_deltas": cons.deltas,
        "compacted_facts": compacted,
        "consolidated_id": consolidated_id,
        "seconds": ((now() - began) as f64 / 1000.0 * 1000.0).round() / 1000.0,
    })
    .to_string())
}

/// Clear every taught memory unit and remove living-weights; the error
/// when its files stay (upstream `clearAll`).
pub fn clear_all(state: &AppState) -> Option<String> {
    let teacher = state.teacher.lock().unwrap();
    let res = memory_op(state, &MemoryOp::ClearAll);
    drop(teacher);
    res.err.map(str::to_string)
}

/// Exact atomic deletion of one fact by parent id (upstream
/// `forgetOne`). Emits the `fact`/`forgot` events on `out`; the caller
/// finishes the stream (`done`).
pub fn forget_one(state: &AppState, out: &mut Out, id: u32, reason: &str) {
    let teacher = match state.teacher.try_lock() {
        Ok(g) => g,
        Err(_) => {
            out.fail("a learn or delete request is running: send yours when it ends");
            return;
        }
    };
    let facts = crate::slide_graph_delete::snapshot(&state.slide);
    let found = facts.iter().find(|f| f.id == id).cloned();
    if let Some(f) = &found {
        out.event(
            "fact",
            json!({ "id": id, "text": f.text, "state": f.state.as_str() }),
        );
        if f.pinned {
            out.event(
                "forgot",
                json!({
                    "id": id,
                    "deleted": false,
                    "state": f.state.as_str(),
                    "message": "fact is pinned: unpin it before forgetting it",
                }),
            );
            return;
        }
    } else {
        out.event("fact", json!({ "id": id, "text": "", "state": "unknown" }));
    }
    let res = memory_op(state, &MemoryOp::ForgetParent(id));
    if let Some(msg) = res.err {
        out.event(
            "forgot",
            json!({
                "id": id,
                "deleted": false,
                "state": found.as_ref().map(|f| f.state.as_str()).unwrap_or("unknown"),
                "message": msg,
            }),
        );
        return;
    }
    if found.is_some() {
        let _ = crate::slide_graph_delete::remove(&state.slide, id, now(), reason);
    }
    let msg = format!(
        "deleted: removed {} folded memory unit{} cleanly (bit-exact revert)",
        res.affected,
        if res.affected == 1 { "" } else { "s" }
    );
    crate::log::line(&format!("slide(v5): fact {id} {msg}"));
    out.event(
        "forgot",
        json!({
            "id": id,
            "deleted": res.affected > 0,
            "state": "deleted",
            "neurons": res.affected,
            "message": msg,
        }),
    );
    drop(teacher);
}

/// Exact atomic deletion of multiple fact ids (upstream `forgetMany`).
pub fn forget_many(state: &AppState, out: &mut Out, ids: &[u32], reason: &str) {
    let teacher = match state.teacher.try_lock() {
        Ok(g) => g,
        Err(_) => {
            out.fail("a learn or delete request is running: send yours when it ends");
            return;
        }
    };
    let facts = crate::slide_graph_delete::snapshot(&state.slide);
    for id in ids {
        if let Some(f) = facts.iter().find(|f| f.id == *id && f.pinned) {
            out.event(
                "forgot",
                json!({
                    "id": id,
                    "deleted": false,
                    "state": f.state.as_str(),
                    "message": "fact is pinned: unpin it before forgetting it",
                }),
            );
            drop(teacher);
            return;
        }
    }
    let mut total_removed: u32 = 0;
    for id in ids {
        let res = memory_op(state, &MemoryOp::ForgetParent(*id));
        if let Some(msg) = res.err {
            out.event(
                "forgot",
                json!({
                    "id": id,
                    "deleted": false,
                    "state": "learned",
                    "message": msg,
                }),
            );
            continue;
        }
        total_removed += res.affected;
        let _ = crate::slide_graph_delete::remove(&state.slide, *id, now(), reason);
        out.event(
            "forgot",
            json!({
                "id": id,
                "selected": ids.len(),
                "deleted": true,
                "state": "deleted",
                "total_neurons": total_removed,
                "message": "deleted from folded memory weights",
            }),
        );
    }
    drop(teacher);
}

/// The body's folded-memory learn fields (`replace_id`, `standing`,
/// `consolidate`) (upstream `slide.zig`'s folded branch).
pub fn learn_opts(body: &Value) -> LearnOpts {
    LearnOpts {
        replace_id: body
            .get("replace_id")
            .and_then(Value::as_i64)
            .filter(|v| *v > 0 && *v <= i64::from(u32::MAX))
            .map(|v| v as u32),
        standing: body
            .get("standing")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        consolidate: body
            .get("consolidate")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        ..LearnOpts::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_memory_cues::{deterministic_synonym_cues, starts_with_ci};
    use std::sync::Mutex;

    struct Fake {
        ops: Mutex<Vec<&'static str>>,
        err: Option<&'static str>,
    }

    impl MemoryOps for Fake {
        fn memory_op(&self, op: &MemoryOp<'_>) -> MemoryResult {
            let name = match op {
                MemoryOp::Init(_) => "init",
                MemoryOp::TeachChunk(_) => "teach",
                MemoryOp::PublishParent(_) => "publish",
                MemoryOp::FindConflicts(_) => "conflicts",
                MemoryOp::SupersedeParent(_) => "supersede",
                MemoryOp::Consolidate(_) => "consolidate",
                MemoryOp::Save => "save",
                MemoryOp::ForgetParent(_) => "forget",
                MemoryOp::ClearAll => "clear",
                MemoryOp::Stats => "stats",
            };
            self.ops.lock().unwrap().push(name);
            MemoryResult {
                units: 2,
                affected: 4,
                pruned: 1,
                clusters: 1,
                bytes: 1024,
                err: if name == "forget" || name == "clear" { self.err } else { None },
                ..MemoryResult::default()
            }
        }
    }

    fn state(folded: bool) -> AppState {
        let mut s = AppState::new(crate::Config::new("m".into()));
        if folded {
            s.engine_info = Some(tensorfold_engine::Info {
                folded_memory: true,
                ..tensorfold_engine::Info::default()
            });
        }
        s
    }

    /// Port-added: folded learner fields default from the request body and
    /// the clear/forget paths route through the memory seam.
    #[test]
    fn folded_learn_opts_and_forget_route_through_memory_ops() {
        let o = learn_opts(&json!({}));
        assert_eq!(o.replace_id, None);
        assert!(!o.standing && o.consolidate);
        let o = learn_opts(&json!({"replace_id": 7, "standing": true, "consolidate": false}));
        assert_eq!(o.replace_id, Some(7));
        assert!(o.standing && !o.consolidate);
        let o = learn_opts(&json!({"replace_id": -1}));
        assert_eq!(o.replace_id, None);
        assert_eq!(
            learn_opts(&json!({"replace_id": 0})).replace_id,
            None
        );
    }

    /// Port-added: forgetting a learned fact calls ForgetParent and marks
    /// it deleted; clear_all returns the engine's error.
    #[test]
    fn forget_one_marks_deleted_and_clear_all_reports_error() {
        let s = state(true);
        let id = s.slide.add("I like blue.", "chat", 1);
        s.slide.mark(id, crate::slide_graph::State::Learned);
        s.slide.placed(
            id,
            &[tensorfold_engine::learn::Neuron {
                layer: 1,
                neuron: 0,
                key: tensorfold_engine::learn::NeuronKey::Reply,
            }],
        );
        let fake = std::sync::Arc::new(Fake {
            ops: Mutex::new(Vec::new()),
            err: None,
        });
        let s = s.with_memory(fake.clone());
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut out = Out::new(tx);
        forget_one(&s, &mut out, id, "test");
        assert_eq!(s.slide.find(id).unwrap().state, crate::slide_graph::State::Deleted);
        assert_eq!(*fake.ops.lock().unwrap(), vec!["forget"]);
        let s: AppState = {
            let mut s = state(false);
            s.memory = Some(std::sync::Arc::new(Fake {
                ops: Mutex::new(Vec::new()),
                err: Some("save failed"),
            }));
            s
        };
        assert_eq!(clear_all(&s).as_deref(), Some("save failed"));
        assert_eq!(consolidate(&s, &json!({})), Err((501, "consolidation requires Folded Memory Weights (--slide)".to_string())));
    }

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("the byte vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn folded_state(fake: std::sync::Arc<Fake>) -> AppState {
        let dir = std::env::temp_dir().join(format!(
            "tf-slide-mem-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = crate::Text::read(byte_tokenizer(), template, vec![301]);
        let mut s = AppState::new(crate::Config::new("m".into()));
        s.engine_info = Some(tensorfold_engine::Info {
            folded_memory: true,
            ..tensorfold_engine::Info::default()
        });
        s.text = Some(std::sync::Arc::new(text));
        s.with_memory(fake)
    }

    /// Port-added: folded memory's background learner compiles and publishes
    /// a fact and records no recall verdict (mirrors
    /// slide_memory_honest_test.zig:44).
    #[test]
    fn folded_memory_learn_background_records_no_recall_verdict() {
        let fake = std::sync::Arc::new(Fake {
            ops: Mutex::new(Vec::new()),
            err: None,
        });
        let s = folded_state(fake.clone());
        let id = learn_background(
            &s,
            "My dog is called Ginger.",
            "chat",
            LearnOpts::default(),
        )
        .expect("learned");
        let ops = fake.ops.lock().unwrap().clone();
        assert!(ops.contains(&"init"));
        assert!(ops.contains(&"teach"));
        assert!(ops.contains(&"publish"));
        let f = s.slide.find(id).unwrap();
        assert_eq!(f.state, crate::slide_graph::State::Learned);
        assert_eq!(f.checks, 0);
        assert_eq!(f.recalled, None);
        let status = inflight_status(&s);
        assert_eq!(status["enabled"], false);
        assert_eq!(status["pending"], 0);
        assert_eq!(status["learned"], 0);
    }

    /// Port-added: the in-flight worker queue learns a detected fact on its
    /// thread and reports its counters (upstream slide_inflight.zig:373).
    #[test]
    fn inflight_worker_enqueues_learns_and_reports_status() {
        let fake = std::sync::Arc::new(Fake {
            ops: Mutex::new(Vec::new()),
            err: None,
        });
        let state = std::sync::Arc::new(folded_state(fake));
        state.inflight.start(std::sync::Arc::downgrade(&state));
        state.inflight.maybe_enqueue_exchange(
            None,
            "My dog is called Ginger.",
            &json!({}),
        );
        let mut learned = false;
        for _ in 0..1000 {
            let st = state.inflight.status_json();
            if st["learned"].as_u64() == Some(1) && st["pending"].as_u64() == Some(0) {
                learned = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(learned, "{}", state.inflight.status_json());
        let st = state.inflight.status_json();
        assert_eq!(st["enabled"], true);
        assert!(st["last_id"].as_u64().unwrap() >= 1);
        state.inflight.shutdown();
    }

    /// Port-added: cue helpers reachable through the module stay pure.
    #[test]
    fn memory_cue_helpers_remain_available() {
        assert!(deterministic_synonym_cues("My dog is called Ginger.").is_some());
        assert!(starts_with_ci("Remember: x", "remember"));
    }
}
