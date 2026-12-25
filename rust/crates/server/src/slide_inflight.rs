//! In-flight learning from chat: explicit facts, documents, policies and
//! corrections; ephemeral turns skipped.
//!
//! Port of `zig/src/server/slide_inflight.zig` (578 lines): the detector
//! (`Detected`, `detect`, `detectExchange`), its test and the background
//! `Worker` queue wired into `AppState` and the Folded Memory chat route.

use crate::slide_memory_cues::{contains_ci, starts_with_ci};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;

/// Upstream `slide_inflight.zig:11 Detected`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Detected {
    pub text: String,
    pub source: &'static str,
    pub standing: bool,
    pub is_update: bool,
    pub needs_distill: bool,
}

impl Detected {
    fn new(text: &str, source: &'static str, standing: bool, is_update: bool) -> Detected {
        Detected {
            text: text.to_string(),
            source,
            standing,
            is_update,
            needs_distill: false,
        }
    }
}

/// Upstream `slide_inflight.zig:47 isEphemeral`.
fn is_ephemeral(t: &str) -> bool {
    if starts_with_ci(t, "in this alternate scenario") {
        return false;
    }
    const MARKERS: [&str; 12] = [
        "for this message",
        "just this once",
        "for this reply",
        "only for this",
        "just for now",
        "pretend ",
        "pretend that",
        "roleplay",
        "act as if",
        "for this joke",
        "in this example",
        "hypothetically",
    ];
    MARKERS.iter().any(|m| contains_ci(t, m))
}

/// Upstream `slide_inflight.zig:68 isUpdateSignal`.
fn is_update_signal(t: &str) -> bool {
    const CUES: [&str; 17] = [
        "actually,",
        "actually ",
        "correction:",
        "update:",
        "we switched",
        "we migrated",
        "we moved",
        "we changed",
        "changed to ",
        "moved to ",
        "switched to ",
        "migrated to ",
        "no longer ",
        "instead of ",
        "is now ",
        "are now ",
        "renamed to ",
    ];
    CUES.iter().any(|c| contains_ci(t, c))
}

/// Upstream `slide_inflight.zig:94 isQuestionOrCommand`.
fn is_question_or_command(t: &str) -> bool {
    if t.is_empty() {
        return true;
    }
    if t.ends_with('?') {
        return true;
    }
    const BLOCKED: [&str; 51] = [
        "what ", "who ", "when ", "where ", "why ", "how ", "which ", "do ", "does ", "did ",
        "is ", "are ", "was ", "were ", "can ", "could ", "would ", "should ", "will ",
        "explain ", "define ", "describe ", "list ", "write ", "translate ", "compute ",
        "calculate ", "summarize ", "tell me ", "give me ", "show me ", "compare ", "convert ",
        "name ", "solve ", "what's ", "who's ", "where's ", "when's ", "why's ", "how's ", "hi",
        "hello", "hey", "thanks", "thank you", "ok", "okay", "yes", "no", "",
    ];
    for b in BLOCKED {
        if b.is_empty() {
            continue;
        }
        if starts_with_ci(t, b) {
            let tb = t.as_bytes();
            if b.ends_with(' ')
                || t.len() == b.len()
                || matches!(tb.get(b.len()), Some(b'!' | b'.' | b','))
            {
                return true;
            }
        }
    }
    false
}

/// Upstream `slide_inflight.zig:124 isStandingDirective`.
fn is_standing_directive(t: &str) -> bool {
    if t.len() < 12 || t.len() > 260 || t.ends_with('?') {
        return false;
    }
    if is_ephemeral(t) {
        return false;
    }
    const PREFIXES: [&str; 15] = [
        "from now on, ",
        "from now on ",
        "always begin ",
        "always start ",
        "always reply ",
        "always respond ",
        "always answer ",
        "always end ",
        "always format ",
        "always use ",
        "never use ",
        "stop using ",
        "please stop using ",
        "please don't use ",
        "don't use ",
    ];
    PREFIXES.iter().any(|p| starts_with_ci(t, p))
}

/// Upstream `slide_inflight.zig:153 isImplicitMultiTurnCorrection`.
fn is_implicit_multi_turn_correction(t: &str) -> bool {
    if t.len() < 14 || t.len() > 360 || t.ends_with('?') {
        return false;
    }
    if is_ephemeral(t) {
        return false;
    }
    const OPENERS: [&str; 23] = [
        "no, ",
        "nope, ",
        "actually, ",
        "actually ",
        "wrong, ",
        "not quite, ",
        "that's outdated",
        "that is outdated",
        "that's wrong",
        "that is wrong",
        "correction:",
        "correction, ",
        "we switched ",
        "we migrated ",
        "we moved ",
        "we now use ",
        "we use ",
        "we no longer ",
        "stop ",
        "don't ",
        "please don't ",
        "",
        "",
    ];
    if OPENERS.iter().filter(|o| !o.is_empty()).any(|op| starts_with_ci(t, op)) {
        return true;
    }
    contains_ci(t, " instead of ")
        || contains_ci(t, " migrated from ")
        || contains_ci(t, " switched from ")
}

/// Backward-compatible single-turn detector wrapper (upstream
/// `slide_inflight.zig:172 detect`).
pub fn detect(raw_text: &str, force_learn: bool) -> Option<Detected> {
    detect_exchange(None, raw_text, force_learn)
}

/// Detects learnable user facts, documents, standing policies and
/// multi-turn corrections; skips questions (upstream
/// `slide_inflight.zig:177 detectExchange`).
pub fn detect_exchange(
    prev_assistant: Option<&str>,
    raw_text: &str,
    force_learn: bool,
) -> Option<Detected> {
    let t = raw_text.trim_matches([' ', '\t', '\r', '\n']);
    if t.len() < 8 || t.len() > 64_000 {
        return None;
    }
    if force_learn {
        let standing = is_standing_directive(t);
        let source: &'static str = if standing {
            "policy"
        } else if t.len() > 280 || t.contains('\n') {
            "document"
        } else {
            "chat"
        };
        return Some(Detected::new(t, source, standing, is_update_signal(t)));
    }
    if is_ephemeral(t) {
        return None;
    }
    const COLON_OPENERS: [&str; 13] = [
        "please remember",
        "remember",
        "memorize",
        "keep in mind",
        "keep this in mind",
        "for future reference",
        "note",
        "fyi",
        "learn this",
        "save this",
        "store this",
        "update",
        "correction",
    ];
    let first_nl = t.find('\n').unwrap_or(t.len());
    let header_end = first_nl.min(64);
    if let Some(colon) = t[..header_end].find(':') {
        let hdr = &t[..colon];
        for op in COLON_OPENERS {
            let hdr_ok = starts_with_ci(hdr, op)
                && (hdr.len() == op.len() || hdr.as_bytes().get(op.len()) == Some(&b' '));
            if hdr_ok {
                let payload = t[colon + 1..].trim_matches([' ', '\t', '\r', '\n']);
                if payload.len() >= 6
                    && !(payload.ends_with('?') && !payload.contains('\n'))
                {
                    let standing = is_standing_directive(payload);
                    let source: &'static str = if standing {
                        "policy"
                    } else if payload.len() > 280 || payload.contains("\n#") || payload.starts_with('#') {
                        "document"
                    } else {
                        "chat"
                    };
                    let is_upd = starts_with_ci(hdr, "update")
                        || starts_with_ci(hdr, "correction")
                        || is_update_signal(payload);
                    return Some(Detected::new(payload, source, standing, is_upd));
                }
            }
        }
    }
    const REMEMBER_PREFIXES: [&str; 9] = [
        "please remember that ",
        "remember that ",
        "don't forget that ",
        "do not forget that ",
        "keep in mind that ",
        "for future reference, ",
        "note that ",
        "fyi, ",
        "memorize that ",
    ];
    for p in REMEMBER_PREFIXES {
        if starts_with_ci(t, p) {
            let payload = t[p.len()..].trim_matches([' ', '\t', '\r', '\n']);
            if payload.len() < 6 {
                return None;
            }
            if payload.ends_with('?') && !payload.contains('\n') {
                return None;
            }
            let standing = is_standing_directive(payload);
            let source: &'static str = if standing {
                "policy"
            } else if payload.len() > 280 || payload.contains("\n#") || payload.starts_with('#') {
                "document"
            } else {
                "chat"
            };
            return Some(Detected::new(
                payload,
                source,
                standing,
                is_update_signal(payload),
            ));
        }
    }
    // 2. Implicit multi-turn conversational correction or feedback (ONLY
    // when replying to a prior assistant turn!)
    if prev_assistant.is_some() && is_implicit_multi_turn_correction(t) {
        let standing = is_standing_directive(t);
        let mut d = Detected::new(
            t,
            if standing { "policy" } else { "correction" },
            standing,
            true,
        );
        d.needs_distill = true;
        return Some(d);
    }
    if is_question_or_command(t) {
        return None;
    }
    // 3. Explicit standing behavioral policy directives
    if is_standing_directive(t) {
        let mut d = Detected::new(t, "policy", true, false);
        d.standing = true;
        return Some(d);
    }
    // 4. Self-disclosed declarative personal/project facts
    if t.len() <= 320 && !t.contains('?') {
        const SELF_STARTS: [&str; 12] = [
            "my ",
            "our ",
            "i live ",
            "i work ",
            "i prefer ",
            "i like ",
            "i use ",
            "actually, my ",
            "actually my ",
            "actually, our ",
            "actually our ",
            "in this alternate scenario, ",
        ];
        if SELF_STARTS.iter().any(|s| starts_with_ci(t, s)) {
            const VERBS: [&str; 25] = [
                " is ", " are ", " was ", " were ", " called ", " named ", " runs ", " uses ",
                " moved ", " lives ", " live ", " works ", " work ", " prefer ", " like ",
                " happen", " takes ", " has ", " have ", " keeps ", " switched", " migrated",
                " changed", " loves ", "",
            ];
            if VERBS
                .iter()
                .filter(|v| !v.is_empty())
                .any(|v| contains_ci(t, v))
            {
                return Some(Detected::new(t, "chat", false, is_update_signal(t)));
            }
        }
    }
    None
}

/// One queued user statement or correction (`slide_inflight.zig:294 Item`).
#[derive(Clone, Debug)]
struct Item {
    text: String,
    prev_assistant: Option<String>,
    source: String,
    standing: bool,
    is_update: bool,
    needs_distill: bool,
}

struct QueueState {
    queue: VecDeque<Item>,
    recent_hashes: [u64; 32],
    recent_at: usize,
}

struct Shared {
    state: Mutex<QueueState>,
    wake: Condvar,
    enabled: AtomicBool,
    stopping: AtomicBool,
    pending: AtomicU32,
    learned: AtomicU32,
    revisions: AtomicU32,
    implicit_corrections: AtomicU32,
    last_id: AtomicU32,
}

/// The background chat learner shared by `AppState` and its worker thread
/// (upstream `slide_inflight.zig:309 Worker`).
pub struct Worker {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Default for Worker {
    fn default() -> Worker {
        Worker {
            shared: Arc::new(Shared {
                state: Mutex::new(QueueState {
                    queue: VecDeque::new(),
                    recent_hashes: [0; 32],
                    recent_at: 0,
                }),
                wake: Condvar::new(),
                enabled: AtomicBool::new(false),
                stopping: AtomicBool::new(false),
                pending: AtomicU32::new(0),
                learned: AtomicU32::new(0),
                revisions: AtomicU32::new(0),
                implicit_corrections: AtomicU32::new(0),
                last_id: AtomicU32::new(0),
            }),
            thread: Mutex::new(None),
        }
    }
}

/// A deterministic 64-bit hash of the detected text and its flags (the
/// upstream Wyhash seed is `(standing << 1) | needs_distill`).
fn text_hash(seed: u64, text: &str) -> u64 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(text.as_bytes());
    let d = h.finalize();
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[..8]);
    let v = u64::from_le_bytes(b);
    if v == 0 { 1 } else { v }
}

fn byte_clip(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut n = max;
    while n > 0 && !s.is_char_boundary(n) {
        n -= 1;
    }
    &s[..n]
}

impl Worker {
    /// Whether the worker was enabled by `start`. Upstream: `enabled`.
    pub fn enabled(&self) -> bool {
        self.shared.enabled.load(Ordering::Acquire)
    }

    /// Starts the background thread once (upstream `slide_inflight.zig:332
    /// start`). The caller checks `folded_memory` and `TF_SLIDE_AUTO`.
    pub fn start(&self, state: Weak<crate::state::AppState>) {
        let mut thread = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        if thread.is_some() {
            return;
        }
        self.shared.enabled.store(true, Ordering::Release);
        self.shared.stopping.store(false, Ordering::Release);
        let shared = Arc::clone(&self.shared);
        match std::thread::Builder::new()
            .name("tf-slide-inflight".into())
            .spawn(move || run_worker(state, shared))
        {
            Ok(handle) => *thread = Some(handle),
            Err(e) => {
                crate::log::line(&format!(
                    "slide(v6): in-flight worker failed to start ({e})"
                ));
                self.shared.enabled.store(false, Ordering::Release);
            }
        }
    }

    /// Drains and stops the worker (upstream `Worker.shutdown`).
    pub fn shutdown(&self) {
        if !self.enabled() {
            return;
        }
        self.shared.stopping.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(h) = handle {
            let _ = h.join();
        }
        let mut q = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        q.queue.clear();
        drop(q);
        self.shared.pending.store(0, Ordering::Release);
        self.shared.enabled.store(false, Ordering::Release);
    }

    /// Inspects one user statement and enqueues it without blocking
    /// (upstream `Worker.maybeEnqueue`).
    pub fn maybe_enqueue(&self, user_text: &str, fields: &Value) {
        self.maybe_enqueue_exchange(None, user_text, fields);
    }

    /// Inspects a finished `(prev_assistant, user_text)` exchange and
    /// optional `living_learn`, then enqueues without blocking (upstream
    /// `Worker.maybeEnqueueExchange`).
    pub fn maybe_enqueue_exchange(
        &self,
        prev_assistant: Option<&str>,
        user_text: &str,
        fields: &Value,
    ) {
        if !self.enabled() || self.shared.stopping.load(Ordering::Acquire) {
            return;
        }
        let mut force = false;
        if let Some(v) = fields.get("living_learn") {
            if let Some(on) = v.as_bool() {
                if !on {
                    return;
                }
                force = true;
            }
        }
        let Some(det) = detect_exchange(prev_assistant, user_text, force) else {
            return;
        };
        let seed = (u64::from(det.standing) << 1) | u64::from(det.needs_distill);
        let hash = text_hash(seed, &det.text);
        let mut q = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.shared.stopping.load(Ordering::Acquire) {
            return;
        }
        if q.recent_hashes.iter().any(|h| *h == hash && hash != 0) {
            return;
        }
        if q.queue.len() >= 32 {
            return;
        }
        let prev_copy = if det.needs_distill {
            prev_assistant.map(|pa| byte_clip(pa, 360).to_string())
        } else {
            None
        };
        q.queue.push_back(Item {
            text: det.text,
            prev_assistant: prev_copy,
            source: det.source.to_string(),
            standing: det.standing,
            is_update: det.is_update,
            needs_distill: det.needs_distill,
        });
        let at = q.recent_at % q.recent_hashes.len();
        q.recent_hashes[at] = hash;
        q.recent_at += 1;
        drop(q);
        self.shared.pending.fetch_add(1, Ordering::AcqRel);
        self.shared.wake.notify_one();
    }

    /// Moves the consolidation revision counter (upstream `noteRevision`).
    pub fn note_revision(&self) {
        self.shared.revisions.fetch_add(1, Ordering::AcqRel);
    }

    /// The JSON body of `GET /v1/slide/inflight` (upstream
    /// `Worker.statusJson`).
    pub fn status_json(&self) -> Value {
        json!({
            "enabled": self.enabled(),
            "pending": self.shared.pending.load(Ordering::Acquire),
            "learned": self.shared.learned.load(Ordering::Acquire),
            "revisions": self.shared.revisions.load(Ordering::Acquire),
            "implicit_corrections": self.shared.implicit_corrections.load(Ordering::Acquire),
            "last_id": self.shared.last_id.load(Ordering::Acquire),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_worker(state: Weak<crate::state::AppState>, shared: Arc<Shared>) {
    loop {
        let item = {
            let mut q = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while q.queue.is_empty() && !shared.stopping.load(Ordering::Acquire) {
                q = shared.wake.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            if q.queue.is_empty() && shared.stopping.load(Ordering::Acquire) {
                return;
            }
            q.queue.pop_front()
        };
        let Some(item) = item else { return };
        let Some(state) = state.upgrade() else {
            shared.pending.fetch_sub(1, Ordering::AcqRel);
            return;
        };
        process_item(&state, &item, &shared);
        drop(state);
        shared.pending.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(target_os = "macos")]
fn distill_exchange(
    state: &crate::state::AppState,
    prev_asst: &str,
    user_turn: &str,
) -> Option<Detected> {
    let prompt = format!(
        "Extract ONE durable standalone fact, update, or standing preference from this user correction.\nReply with EXACTLY ONE line starting with:\n- UPDATE: <standalone factual sentence>\n- FACT: <standalone factual sentence>\n- POLICY: <standalone standing instruction>\n- NONE (if conversational chatter or temporary turn-only request)\n\nPrevious assistant: {prev_asst}\nUser reply: {user_turn}\nExtracted:"
    );
    let reply = crate::slide_ask::ask_in(state, &[], &prompt, 56, true).ok()?;
    let mut line = reply
        .content
        .trim_matches([' ', '\t', '\r', '\n']);
    if let Some(nl) = line.find('\n') {
        line = line[..nl].trim_matches([' ', '\t', '\r', '\n']);
    }
    if let Some(rest) = line.strip_prefix("- ") {
        line = rest.trim_matches([' ', '\t', '\r', '\n']);
    }
    if line.len() < 6 || starts_with_ci(line, "none") {
        return None;
    }
    if starts_with_ci(line, "policy:") {
        let payload = line[7..].trim_matches([' ', '\t', '\r', '\n']);
        if payload.len() < 6 {
            return None;
        }
        let mut d = Detected::new(payload, "policy", true, true);
        d.needs_distill = false;
        return Some(d);
    }
    if starts_with_ci(line, "update:") || starts_with_ci(line, "fact:") {
        let skip = if starts_with_ci(line, "update:") { 7 } else { 5 };
        let payload = line[skip..].trim_matches([' ', '\t', '\r', '\n']);
        if payload.len() < 6 {
            return None;
        }
        let mut d = Detected::new(payload, "correction", false, true);
        d.needs_distill = false;
        return Some(d);
    }
    if !is_question_or_command(line) && !is_ephemeral(line) {
        let mut d = Detected::new(
            line,
            "correction",
            is_standing_directive(line),
            true,
        );
        d.needs_distill = false;
        return Some(d);
    }
    None
}

fn process_item(
    state: &crate::state::AppState,
    item: &Item,
    shared: &Shared,
) {
    #[cfg(target_os = "macos")]
    {
        use crate::slide_memory::LearnOpts;
        let mut final_text = item.text.clone();
        let mut final_source = item.source.clone();
        let mut final_standing = item.standing;
        let mut final_update = item.is_update;
        let mut was_implicit = false;
        if item.needs_distill {
            let Some(pa) = item.prev_assistant.as_deref() else {
                return;
            };
            let Some(distilled) = distill_exchange(state, pa, &item.text) else {
                return;
            };
            final_text = distilled.text;
            final_source = distilled.source.to_string();
            final_standing = distilled.standing;
            final_update = distilled.is_update;
            was_implicit = true;
        }
        if let Some(fid) = crate::slide_memory::learn_background(
            state,
            &final_text,
            &final_source,
            LearnOpts {
                standing: final_standing,
                consolidate: true,
                is_update: final_update,
                ..LearnOpts::default()
            },
        ) {
            shared.last_id.store(fid, Ordering::Release);
            shared.learned.fetch_add(1, Ordering::AcqRel);
            if was_implicit {
                shared.implicit_corrections.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (state, item, shared);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_inflight.zig` "slide_inflight(v6): catches facts,
    /// notes, policies, multi-turn corrections while rejecting questions &
    /// ephemeral prompts".
    #[test]
    fn catches_facts_notes_policies_multi_turn_corrections_while_rejecting_questions_and_ephemeral_prompts() {
        assert!(detect("What is the capital of France?", false).is_none());
        assert!(detect("Why does a pendulum slow down without a drive?", false).is_none());
        assert!(detect("Explain how a loom separates warp threads.", false).is_none());
        assert!(detect("What is my dog's name?", false).is_none());
        assert!(detect("Hello!", false).is_none());
        assert!(detect(
            "For this message only, pretend my name is Captain Zorg.",
            false
        )
        .is_none());
        assert!(detect_exchange(
            Some("Sure!"),
            "Just this once, always reply like a pirate.",
            false
        )
        .is_none());

        let d1 = detect("Remember that my dog is called Ginger.", false).unwrap();
        assert_eq!(d1.text, "my dog is called Ginger.");
        assert!(!d1.standing);

        let d1b = detect(
            "Remember this note: the backup inverter password is SOLAR-992.",
            false,
        )
        .unwrap();
        assert_eq!(d1b.text, "the backup inverter password is SOLAR-992.");
        assert!(!d1b.standing);

        let d2 = detect("My sister Ana moved to Edinburgh in March 2025.", false).unwrap();
        assert_eq!(d2.text, "My sister Ana moved to Edinburgh in March 2025.");
        assert!(d2.is_update);

        let d3 = detect("From now on, always begin every reply with [TF-LIVE].", false).unwrap();
        assert!(d3.standing);
        assert_eq!(d3.source, "policy");

        let d5 = detect_exchange(
            Some("You should query the Postgres database."),
            "No, actually we migrated from Postgres to DuckDB last month.",
            false,
        )
        .unwrap();
        assert!(d5.needs_distill);
        assert!(d5.is_update);
        assert!(!d5.standing);

        assert!(detect_exchange(
            None,
            "No, actually we migrated from Postgres to DuckDB last month.",
            false
        )
        .is_none());
    }
}
