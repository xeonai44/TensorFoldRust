//! The Sliding Weights fact graph: what was taught, how far each lesson
//! is, where its neurons went; never the weights.
//!
//! Port of `zig/src/server/slide_graph.zig` (546 lines). The JSON walks
//! ride serde_json (the port's json.zig decision — ADR-003's crate
//! forms); the arena's slices become owned Strings/Vecs.

use crate::slide_answers::{self, Answer};
use crate::slide_talks::{self, Talks, Turn};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use tensorfold_engine::learn::{LearnProgress, Neuron, NeuronKey};

/// The graph's states (upstream slide_graph.zig:19 State).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Queued,
    Learning,
    Learned,
    Missed,
    /// a newer fact took its place
    Replaced,
    /// a delete began, the shards may hold it
    Deleting,
    Deleted,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Queued => "queued",
            State::Learning => "learning",
            State::Learned => "learned",
            State::Missed => "missed",
            State::Replaced => "replaced",
            State::Deleting => "deleting",
            State::Deleted => "deleted",
        }
    }

    pub fn parse(s: &str) -> State {
        match s {
            "learning" => State::Learning,
            "learned" => State::Learned,
            "missed" => State::Missed,
            "replaced" => State::Replaced,
            "deleting" => State::Deleting,
            "deleted" => State::Deleted,
            _ => State::Queued,
        }
    }
}

/// Where a learning fact stands: its lesson written by the model, then
/// the engine's stages in turn (upstream slide_graph.zig:23 Phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Writing,
    Reading,
    Fitting,
    Values,
    Checking,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Writing => "writing",
            Phase::Reading => "reading",
            Phase::Fitting => "fitting",
            Phase::Values => "values",
            Phase::Checking => "checking",
        }
    }
}

/// One taught fact (upstream slide_graph.zig:26 Fact).
#[derive(Clone, Debug, Default)]
pub struct Fact {
    pub id: u32,
    pub text: String,
    pub source: String,
    pub at: i64,
    pub state: State,
    /// completed external requests in which an owned neuron contributed
    pub uses: u64,
    pub pinned: bool,
    /// where its neurons sit in the pocket, once placed
    pub neurons: Vec<Neuron>,
    /// the wordings its checks ask
    pub questions: Vec<String>,
    /// what they expect: each held-out wording's answer, then those it
    /// never learned
    pub answers: Vec<Answer>,
    /// when it was deleted on request (ms; 0: it was not)
    pub deleted: i64,
    /// a question its lesson learned and the answer it wrote
    pub chain: Option<Turn>,
    /// why it stopped, or what its lesson last did
    pub message: String,
    /// its lesson's round now, or the rounds it took
    pub round: u32,
    /// asked checks done, this session
    pub checks: u32,
    /// and the last one's verdict
    pub recalled: Option<bool>,
    pub phase: Option<Phase>,
    /// when the phase began (ms)
    pub since: i64,
    pub step: u32,
    pub of: u32,
    pub recall: Vec<Answer>,
    pub evaluation: Option<Value>,
    pub loss: Option<f32>,
}

/// A learned fact as a later lesson checks it again: what it says, its
/// wordings, its last check's verdict (None: none) (upstream
/// slide_graph.zig:48 Earlier).
#[derive(Clone, Debug, Default)]
pub struct Earlier {
    pub id: u32,
    pub text: String,
    pub asked: Vec<Answer>,
    pub recalled: Option<bool>,
}

/// The last save of the pocket into the shards (upstream
/// slide_graph.zig:51 Save).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SaveState {
    #[default]
    None,
    Saving,
    Saved,
    Failed,
}

impl SaveState {
    pub fn as_str(self) -> &'static str {
        match self {
            SaveState::None => "none",
            SaveState::Saving => "saving",
            SaveState::Saved => "saved",
            SaveState::Failed => "failed",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Save {
    pub state: SaveState,
    pub at: i64,
    pub seconds: f64,
    pub bytes: u64,
    pub files: Vec<String>,
    pub message: String,
}

/// Words of five letters or more that say nothing about a fact, so they
/// never link two facts (upstream slide_graph.zig:60 common).
pub const COMMON: [&str; 19] = [
    "about", "after", "again", "being", "could", "every", "other", "should", "still", "their",
    "there", "these", "those", "under", "until", "where", "which", "while", "would",
];

/// loss steps kept for the learning fact, every round together
pub const TRACE_CAP: usize = 600;

/// Facts in teaching order, saved to `path` after every change (None:
/// memory only); ids are never reused (upstream slide_graph.zig:68
/// Graph).
pub struct Graph {
    pub(crate) path: Option<PathBuf>,
    /// the facts and their writes, one lock over both (upstream's
    /// Io.Mutex held across add/mark/clear/render)
    pub(crate) mutex: Mutex<Inner>,
    /// a test's failure of the next file write (read in tests only)
    pub fault: Mutex<Fault>,
    pub(crate) test_persist_calls: std::sync::atomic::AtomicUsize,
}

/// Upstream slide_graph.zig:83 Fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Fault {
    #[default]
    None,
    Write,
    Rename,
}

pub(crate) struct Inner {
    pub(crate) facts: Vec<Fact>,
    pub(crate) next: u32,
    pub(crate) trace: Vec<f32>,
    pub(crate) cuts: Vec<u32>,
    pub(crate) traced: u32,
    pub(crate) saved: Save,
    /// The served folder as last scanned (upstream `slide_graph.zig:86 model`).
    pub(crate) model: Option<crate::slide_model::Model>,
    pub(crate) talks: Talks,
    pub(crate) drift_base: Option<Value>,
    pub(crate) usage_invalid: bool,
    pub(crate) usage_missing: bool,
    pub(crate) usage_dirty: bool,
}

impl Graph {
    /// A graph that starts from `path`'s file when it reads, else empty
    /// (upstream slide_graph.zig:96 init — a failed load keeps the
    /// empty graph).
    pub fn init(path: Option<PathBuf>) -> Graph {
        let g = Graph {
            path,
            mutex: Mutex::new(Inner {
                facts: Vec::new(),
                next: 1,
                trace: Vec::new(),
                cuts: Vec::new(),
                traced: 0,
                saved: Save::default(),
                model: None,
                talks: Talks::default(),
                drift_base: None,
                usage_invalid: false,
                usage_missing: false,
                usage_dirty: false,
            }),
            fault: Mutex::new(Fault::None),
            test_persist_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        if let Err(e) = g.load() {
            // Upstream slide_usage.loadFailed: FileNotFound leaves counts valid.
            let missing = matches!(&e, Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound);
            if !missing {
                g.mutex.lock().unwrap().usage_invalid = true;
            }
        }
        g
    }

    /// Advances `next` so newly learned facts never collide with parent IDs
    /// already persisted on disk (upstream slide_graph.zig:124
    /// ensureNextAtLeast).
    pub fn ensure_next_at_least(&self, min_next: u32) {
        let mut inner = self.mutex.lock().unwrap();
        if inner.next < min_next {
            inner.next = min_next;
        }
    }

    /// A newly taught fact, queued; returns its id (upstream
    /// slide_graph.zig:131 add).
    pub fn add(&self, text: &str, source: &str, at: i64) -> u32 {
        let mut inner = self.mutex.lock().unwrap();
        let id = inner.next;
        inner.facts.push(Fact {
            id,
            text: text.to_string(),
            source: source.to_string(),
            at,
            state: State::Queued,
            ..Fact::default()
        });
        inner.next += 1;
        self.save_locked(&mut inner);
        id
    }

    /// A fact's state; leaving `learning` ends its phase, and a missed
    /// fact keeps no neurons (upstream slide_graph.zig:142 mark).
    pub fn mark(&self, id: u32, state: State) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            f.state = state;
            if state != State::Learning {
                f.phase = None;
            }
            if matches!(state, State::Missed | State::Replaced | State::Deleted) {
                f.neurons.clear();
            }
        }
        self.save_locked(&mut inner);
    }

    /// Learned chat facts but `id`, the latest first, at most `max`: what
    /// a new chat fact may replace (upstream slide_graph.zig:154
    /// learnedChat).
    pub fn learned_chat(&self, id: u32, max: usize) -> Vec<Fact> {
        let inner = self.mutex.lock().unwrap();
        let mut out = Vec::new();
        for f in inner.facts.iter().rev() {
            if out.len() >= max {
                break;
            }
            if f.id == id
                || f.pinned
                || f.state != State::Learned
                || f.source != "chat"
                || f.neurons.is_empty()
            {
                continue;
            }
            out.push(Fact {
                source: "chat".to_string(),
                neurons: f.neurons.clone(),
                questions: f.questions.clone(),
                ..f.clone()
            });
        }
        out
    }

    /// A learning fact's next phase; writing starts its lesson afresh
    /// (upstream slide_graph.zig:171 phase).
    pub fn phase(&self, id: u32, p: Phase) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            Self::enter(f, p);
            if p == Phase::Writing {
                let old = f.clone();
                *f = Fact {
                    id: old.id,
                    text: old.text,
                    source: old.source,
                    at: old.at,
                    state: old.state,
                    uses: old.uses,
                    pinned: old.pinned,
                    phase: Some(Phase::Writing),
                    since: old.since,
                    ..Fact::default()
                };
                inner.trace.clear();
                inner.cuts.clear();
                inner.traced = id;
            }
        }
    }

    fn enter(f: &mut Fact, p: Phase) {
        if f.phase != Some(p) {
            f.since = now_ms();
        }
        f.phase = Some(p);
        f.step = 0;
        f.of = 0;
    }

    /// The engine's word on a learning fact's lesson (upstream
    /// slide_graph.zig:192 progress).
    pub fn progress(&self, id: u32, p: &LearnProgress<'_>) {
        let mut inner = self.mutex.lock().unwrap();
        Self::progress_locked(&mut inner, id, p);
    }

    fn progress_locked(inner: &mut Inner, id: u32, p: &LearnProgress<'_>) {
        let phase = match p.phase {
            tensorfold_engine::learn::LearnPhase::Reading => Phase::Reading,
            tensorfold_engine::learn::LearnPhase::Fitting => Phase::Fitting,
            tensorfold_engine::learn::LearnPhase::Values => Phase::Values,
            tensorfold_engine::learn::LearnPhase::Checking => Phase::Checking,
        };
        let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) else {
            return;
        };
        Self::enter(f, phase);
        f.step = p.at;
        f.of = p.of;
        let mut taken: Option<Vec<Neuron>> = None;
        if !p.neurons.is_empty() && f.neurons != p.neurons {
            let ns = p.neurons.to_vec();
            f.neurons = ns.clone();
            taken = Some(ns);
        }
        if p.phase != tensorfold_engine::learn::LearnPhase::Values
            || p.at == 0
            || !p.loss.is_finite()
        {
            if let Some(ns) = taken {
                take_over(inner, id, &ns);
            }
            return;
        }
        f.loss = Some(p.loss);
        if let Some(ns) = taken {
            take_over(inner, id, &ns);
        }
        if inner.traced != id || inner.trace.len() >= TRACE_CAP {
            return;
        }
        let begun = inner.cuts.last().copied().unwrap_or(0) as usize;
        if inner.cuts.is_empty() || p.at as usize <= inner.trace.len() - begun {
            inner.cuts.push(inner.trace.len() as u32);
        }
        inner.trace.push(p.loss);
    }

    /// Where a fact's neurons sit now (none: taken out of the pocket)
    /// (upstream slide_graph.zig:222 placed).
    pub fn placed(&self, id: u32, neurons: &[Neuron]) {
        let mut inner = self.mutex.lock().unwrap();
        let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) else {
            return;
        };
        if f.neurons == neurons {
            return;
        }
        let taken = neurons.to_vec();
        f.neurons = taken.clone();
        take_over(&mut inner, id, &taken);
    }

    /// A learning fact's round, from one (upstream slide_graph.zig:234 round).
    pub fn round(&self, id: u32, n: u32) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            f.round = n;
        }
    }

    /// An asked check's verdict on a learning fact (upstream
    /// slide_graph.zig:242 checked).
    pub fn checked(&self, id: u32, recalled: bool) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            f.checks += 1;
            f.recalled = Some(recalled);
        }
    }

    /// Each fact's last verdict as `before` holds it (upstream
    /// slide_graph.zig:251 restoreChecks).
    pub fn restore_checks(&self, before: &[Earlier]) {
        let mut inner = self.mutex.lock().unwrap();
        for b in before {
            if let Some(f) = inner.facts.iter_mut().find(|f| f.id == b.id) {
                f.recalled = b.recalled;
            }
        }
    }

    /// What a fact's lesson last did, or why it stopped (upstream
    /// slide_graph.zig:259 note).
    pub fn note(&self, id: u32, message: &str) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            f.message = message.to_string();
        }
        self.save_locked(&mut inner);
    }

    /// The wordings a fact's checks ask (held-out first) and what they
    /// expect (upstream slide_graph.zig:267 asked).
    pub fn asked(&self, id: u32, xs: &[Answer]) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            let kept = slide_answers::dupe(xs);
            f.questions = kept.iter().map(|x| x.question.clone()).collect();
            f.answers = kept;
        }
        self.save_locked(&mut inner);
    }

    /// Every learned fact but `id`, in teaching order: what a lesson
    /// checks again once it is done (upstream slide_graph.zig:276 earlier).
    pub fn earlier(&self, id: u32) -> Vec<Earlier> {
        let inner = self.mutex.lock().unwrap();
        let mut out = Vec::new();
        for f in &inner.facts {
            if f.id == id || f.state != State::Learned || f.questions.is_empty() {
                continue;
            }
            out.push(Earlier {
                id: f.id,
                text: f.text.clone(),
                asked: records(f),
                recalled: f.recalled,
            });
        }
        out
    }

    /// The reply a learned fact's question `i` brought it back with,
    /// kept as its answer when its lesson left none (upstream
    /// slide_graph.zig:289 answered).
    pub fn answered(&self, id: u32, i: usize, reply: &str) {
        let mut inner = self.mutex.lock().unwrap();
        let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) else {
            return;
        };
        if f.answers.is_empty() {
            f.answers = records(f);
        }
        if i >= f.answers.len() || !f.answers[i].answer.is_empty() {
            return;
        }
        f.answers[i].answer = reply.to_string();
        self.save_locked(&mut inner);
    }

    /// Conversation `name` as kept; None when none is (upstream
    /// slide_graph.zig:302 talk).
    pub fn talk(&self, name: &str) -> Option<Vec<Turn>> {
        let inner = self.mutex.lock().unwrap();
        inner.talks.find(name)
    }

    /// Conversation `name` kept with the facts (upstream slide_graph.zig:310
    /// keepTalk).
    pub fn keep_talk(&self, name: &str, turns: &[Turn]) {
        let mut inner = self.mutex.lock().unwrap();
        inner.talks.keep(name, turns);
        self.save_locked(&mut inner);
    }

    /// The question and answer a learned fact's lesson leaves for later
    /// lessons' chains (upstream slide_graph.zig:319 chained).
    pub fn chained(&self, id: u32, turn: &Turn) {
        let mut inner = self.mutex.lock().unwrap();
        if let Some(f) = inner.facts.iter_mut().find(|f| f.id == id) {
            f.chain = Some(turn.clone());
        }
        self.save_locked(&mut inner);
    }

    /// The latest `max` learned facts' chain turns, the oldest first
    /// (upstream slide_graph.zig:328 chains).
    pub fn chains(&self, max: usize) -> Vec<Turn> {
        let inner = self.mutex.lock().unwrap();
        let mut out: Vec<Turn> = Vec::new();
        for f in inner.facts.iter().rev() {
            if out.len() >= max {
                break;
            }
            if f.state == State::Learned {
                if let Some(c) = &f.chain {
                    out.insert(0, c.clone());
                }
            }
        }
        out
    }

    /// A save of the pocket into `dir`'s shards begins; the shards as they
    /// are now are what it is measured against (upstream
    /// `slide_graph.zig:340 saving`).
    pub fn saving(&self, dir: Option<&str>) {
        if let Some(d) = dir {
            self.scanned(d);
        }
        let mut inner = self.mutex.lock().unwrap();
        inner.saved = Save {
            state: SaveState::Saving,
            at: now_ms(),
            ..Save::default()
        };
    }

    /// The save ended after `seconds` (`failed`: why it did not); the shards
    /// are scanned again and the ones it changed are kept (upstream
    /// `slide_graph.zig:348 saveEnded`).
    pub fn save_ended(&self, dir: Option<&str>, seconds: f64, failed: Option<&str>) {
        let mut s = Save {
            state: if failed.is_none() {
                SaveState::Saved
            } else {
                SaveState::Failed
            },
            seconds,
            message: failed.unwrap_or("").to_string(),
            ..Save::default()
        };
        {
            let inner = self.mutex.lock().unwrap();
            s.at = inner.saved.at;
        }
        if let Some(d) = dir {
            self.rescan(d, Some(s));
            return;
        }
        let mut inner = self.mutex.lock().unwrap();
        inner.saved = s;
    }

    /// The folder scanned once, when it has not been (upstream `scanned`).
    pub fn scanned(&self, dir: &str) {
        let have = self.mutex.lock().unwrap().model.is_some();
        if !have {
            self.rescan(dir, None);
        }
    }

    /// The folder scanned outside the lock, then swapped in; with a save's
    /// end, what it changed against the last scan (upstream `rescan`).
    fn rescan(&self, dir: &str, ended: Option<Save>) {
        let fresh = match crate::slide_model::scan(std::path::Path::new(dir)) {
            Ok(m) => m,
            Err(_) => return,
        };
        let mut inner = self.mutex.lock().unwrap();
        let mut s = ended.clone().unwrap_or_else(|| inner.saved.clone());
        if ended.is_some() {
            if let Some(old) = &inner.model {
                let w = crate::slide_model::written(&old.shards, &fresh.shards);
                s.files = w.files;
                s.bytes = w.bytes;
            }
        }
        inner.model = Some(fresh);
        inner.saved = s;
    }

    /// Forget every fact and remove the file; the weights keep what
    /// they learned (upstream slide_graph.zig:393 clear).
    pub fn clear(&self) {
        let mut inner = self.mutex.lock().unwrap();
        inner.facts.clear();
        inner.drift_base = None;
        inner.usage_invalid = false;
        inner.usage_dirty = false;
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }

    /// {"next", "facts": [...], ...}: each fact's links join facts sharing
    /// a key word (upstream slide_graph.zig:404 render).
    pub fn render(&self) -> String {
        self.render_at(None)
    }

    /// `render` with the served folder's model view scanned first
    /// (upstream `render(g, a, dir)`).
    pub fn render_at(&self, dir: Option<&str>) -> String {
        if let Some(d) = dir {
            self.scanned(d);
        }
        let inner = self.mutex.lock().unwrap();
        self.document(&inner, true)
    }

    /// One immutable view for an audit: graph JSON and copied facts under
    /// the same lock (upstream slide_graph.zig:412 auditView).
    pub fn audit_view(&self) -> (String, Vec<Fact>) {
        self.audit_view_at(None)
    }

    /// `audit_view` with the served folder's model view scanned first.
    pub fn audit_view_at(&self, dir: Option<&str>) -> (String, Vec<Fact>) {
        if let Some(d) = dir {
            self.scanned(d);
        }
        let inner = self.mutex.lock().unwrap();
        (self.document(&inner, true), inner.facts.clone())
    }

    /// A fact by id (upstream slide_graph.zig:426 find).
    pub fn find(&self, id: u32) -> Option<Fact> {
        let inner = self.mutex.lock().unwrap();
        inner.facts.iter().find(|f| f.id == id).cloned()
    }

    /// The graph as JSON; `live` adds what holds only while this server
    /// runs: phases and the loss trace (upstream slide_graph.zig:431
    /// document — the model view lands with slide_model).
    fn document(&self, inner: &Inner, live: bool) -> String {
        let facts: Vec<Value> = inner
            .facts
            .iter()
            .map(|f| {
                let links: Vec<Value> = inner
                    .facts
                    .iter()
                    .filter(|other| other.id != f.id && share_word(&f.text, &other.text))
                    .map(|other| json!(other.id))
                    .collect();
                let mut o = serde_json::Map::new();
                o.insert("id".into(), json!(f.id));
                o.insert("text".into(), json!(f.text));
                o.insert("source".into(), json!(f.source));
                o.insert("at".into(), json!(f.at));
                o.insert("state".into(), json!(f.state.as_str()));
                if f.uses > 0 || f.state == State::Deleted {
                    o.insert("uses".into(), json!(f.uses));
                }
                if f.pinned {
                    o.insert("pinned".into(), json!(true));
                }
                o.insert("links".into(), json!(links));
                if let Some(v) = &f.evaluation {
                    o.insert("evaluation".into(), v.clone());
                }
                if !f.recall.is_empty() {
                    o.insert("recall".into(), slide_answers::value(&f.recall));
                }
                if f.round > 0 {
                    o.insert("round".into(), json!(f.round));
                }
                if !f.message.is_empty() {
                    o.insert("message".into(), json!(f.message));
                }
                if !f.questions.is_empty() {
                    o.insert("questions".into(), json!(f.questions));
                }
                if let Some(c) = &f.chain {
                    o.insert("chain".into(), slide_talks::pair(c));
                }
                if !f.neurons.is_empty() {
                    o.insert("neurons".into(), neuron_list(&f.neurons));
                }
                if !f.answers.is_empty() {
                    o.insert("answers".into(), slide_answers::value(&f.answers));
                }
                if f.deleted > 0 {
                    o.insert("deleted".into(), json!(f.deleted));
                }
                if live {
                    live_fields(inner, &mut o, f);
                }
                Value::Object(o)
            })
            .collect();
        let mut root = serde_json::Map::new();
        if inner.usage_missing {
            root.insert("usage_complete".into(), json!(false));
        }
        root.insert("next".into(), json!(inner.next));
        root.insert("facts".into(), Value::Array(facts));
        if let Some(v) = &inner.drift_base {
            root.insert("drift_baseline".into(), v.clone());
        }
        if !inner.talks.list.is_empty() {
            root.insert("talks".into(), inner.talks.value());
        }
        if live {
            let saved = save_value(&inner.saved);
            if let Some(m) = &inner.model {
                let mut v = crate::slide_model::value(m);
                if inner.saved.state != SaveState::None {
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert("save".into(), saved.unwrap_or(Value::Null));
                    }
                }
                root.insert("model".into(), v);
            } else if let Some(save) = saved {
                root.insert("model".into(), json!({ "save": save }));
            }
        }
        Value::Object(root).to_string()
    }

    /// Write the file through a renamed temporary; a failed write keeps
    /// the old file (called under the lock) (upstream slide_graph.zig:499
    /// save).
    fn save_locked(&self, inner: &mut Inner) {
        let _ = self.persist_locked(inner);
    }

    pub(crate) fn persist_locked(&self, inner: &mut Inner) -> Result<(), Error> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let body = self.document(inner, false);
        self.test_persist_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(dir) = path.parent() {
            let _ = fs::create_dir_all(dir);
        }
        let fault = {
            let mut f = self.fault.lock().unwrap();
            let old = *f;
            *f = Fault::None;
            old
        };
        if fault == Fault::Write {
            return Err(Error::GraphWrite);
        }
        // taught facts are private: owner-only, through a unique temporary
        // that follows no link
        let staged = tensorfold_core::atomic_file::stage_private(path, &[body.as_bytes()])
            .map_err(|_| Error::GraphWrite)?;
        // a test's rename fault fails the real rename (to no name), so commit
        // removes the temporary as for any failure
        let destination = if fault == Fault::Rename {
            std::path::Path::new("")
        } else {
            path.as_path()
        };
        tensorfold_core::atomic_file::commit(staged, destination)
            .map_err(|_| Error::GraphRename)?;
        inner.usage_dirty = false;
        Ok(())
    }

    /// `save` with its failure returned, the old file then kept whole
    /// (upstream slide_graph.zig:521 persist).
    pub fn persist(&self) -> Result<(), Error> {
        let mut inner = self.mutex.lock().unwrap();
        self.persist_locked(&mut inner)
    }

    /// (upstream slide_graph.zig:538 load — a failed read keeps the
    /// empty graph)
    fn load(&self) -> Result<(), Error> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let bytes = fs::read(path)?;
        let root: Value = serde_json::from_slice(&bytes).map_err(|_| Error::BadGraph)?;
        let mut inner = self.mutex.lock().unwrap();
        if let Some(x) = root.get("usage_complete") {
            match x.as_bool() {
                Some(b) => inner.usage_missing = !b,
                None => return Err(Error::BadUsage),
            }
        }
        let Some(items) = root.get("facts").and_then(Value::as_array) else {
            return Err(Error::BadGraph);
        };
        let mut facts = Vec::new();
        for f in items {
            let state = f
                .get("state")
                .and_then(Value::as_str)
                .map(State::parse)
                .unwrap_or(State::Queued);
            let mut fact = Fact {
                id: int_u32(f.get("id"))?,
                text: f
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                source: f
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                at: int_i64(f.get("at"))?,
                state,
                ..Fact::default()
            };
            fact.evaluation = f.get("evaluation").cloned();
            if let Some(v) = f.get("recall") {
                fact.recall = slide_answers::read(v).map_err(map_answer_err)?;
            }
            if let Some(n) = f.get("uses") {
                let Some(u) = n.as_u64() else {
                    return Err(Error::BadUsage);
                };
                fact.uses = u;
            }
            if let Some(b) = f.get("pinned") {
                let Some(p) = b.as_bool() else {
                    return Err(Error::BadPin);
                };
                fact.pinned = p;
            }
            fact.message = f
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            fact.round = f
                .get("round")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            fact.deleted = f.get("deleted").and_then(Value::as_i64).unwrap_or(0);
            if let Some(xs) = f.get("answers") {
                fact.answers = slide_answers::read(xs).map_err(map_answer_err)?;
            }
            fact.questions = string_list(f.get("questions"));
            if let Some(c) = f.get("chain").and_then(Value::as_array) {
                if c.len() == 2 {
                    fact.chain = Some([
                        c[0].as_str().unwrap_or("").to_string(),
                        c[1].as_str().unwrap_or("").to_string(),
                    ]);
                }
            }
            if let Some(xs) = f.get("neurons").and_then(Value::as_array) {
                let mut out = Vec::new();
                for x in xs {
                    let Some(layer) = x
                        .get("layer")
                        .and_then(Value::as_u64)
                        .and_then(|v| u16::try_from(v).ok())
                    else {
                        continue;
                    };
                    let Some(neuron) = x
                        .get("neuron")
                        .and_then(Value::as_u64)
                        .and_then(|v| u16::try_from(v).ok())
                    else {
                        continue;
                    };
                    let Some(key) = x
                        .get("key")
                        .and_then(Value::as_str)
                        .and_then(NeuronKey::parse)
                    else {
                        continue;
                    };
                    out.push(Neuron { layer, neuron, key });
                }
                fact.neurons = out;
            }
            facts.push(fact);
        }
        inner.facts = facts;
        inner.drift_base = root.get("drift_baseline").cloned();
        inner.talks = Talks::read(root.get("talks"));
        inner.next = int_u32(root.get("next"))?;
        Ok(())
    }
}

fn map_answer_err(e: slide_answers::ReadError) -> Error {
    match e {
        slide_answers::ReadError::BadCorrectionReference => Error::BadCorrectionReference,
    }
}

/// A fact's answer records; a graph file from before them gives its
/// questions with no answer known (upstream slide_graph_values.zig:36
/// records).
pub fn records(f: &Fact) -> Vec<Answer> {
    if !f.answers.is_empty() {
        return f.answers.clone();
    }
    f.questions
        .iter()
        .map(|q| Answer {
            question: q.clone(),
            ..Answer::default()
        })
        .collect()
}

/// The save object the graph's live `model` view carries (upstream
/// `slide_graph_values.zig saveValue`).
fn save_value(s: &Save) -> Option<Value> {
    if s.state == SaveState::None {
        return None;
    }
    let mut save = serde_json::Map::new();
    save.insert("state".into(), json!(s.state.as_str()));
    save.insert("at".into(), json!(s.at));
    if s.state != SaveState::Saving {
        save.insert(
            "seconds".into(),
            json!((s.seconds * 10.0).round() / 10.0),
        );
        save.insert("bytes".into(), json!(s.bytes));
        save.insert("files".into(), json!(s.files));
        if !s.message.is_empty() {
            save.insert("message".into(), json!(s.message));
        }
    }
    Some(Value::Object(save))
}

fn live_fields(inner: &Inner, o: &mut serde_json::Map<String, Value>, f: &Fact) {
    if f.checks > 0 {
        o.insert("checks".into(), json!(f.checks));
    }
    if let Some(r) = f.recalled {
        o.insert("recalled".into(), json!(r));
    }
    if let Some(l) = f.loss {
        o.insert("loss".into(), round4(l));
    }
    let Some(p) = f.phase else {
        return;
    };
    o.insert("phase".into(), json!(p.as_str()));
    o.insert("since".into(), json!(f.since));
    o.insert("step".into(), json!(f.step));
    o.insert("of".into(), json!(f.of));
    if inner.traced != f.id || inner.trace.is_empty() {
        return;
    }
    let mut rounds = Vec::new();
    for (i, begin) in inner.cuts.iter().enumerate() {
        let begin = *begin as usize;
        let end = inner
            .cuts
            .get(i + 1)
            .map(|x| *x as usize)
            .unwrap_or(inner.trace.len());
        let xs: Vec<Value> = inner.trace[begin..end].iter().map(|x| round4(*x)).collect();
        rounds.push(Value::Array(xs));
    }
    o.insert("trace".into(), Value::Array(rounds));
}

/// A loss as JSON, to four places (never NaN or infinite, which JSON
/// cannot carry) (upstream slide_graph_values.zig:24 round4).
pub fn round4(x: f32) -> Value {
    let v: f64 = if x.is_finite() { f64::from(x) } else { 0.0 };
    json!((v * 1e4).round() / 1e4)
}

/// [{"layer", "neuron", "key"}] (upstream slide_graph_values.zig:58
/// neuronList).
pub fn neuron_list(ns: &[Neuron]) -> Value {
    Value::Array(
        ns.iter()
            .map(|n| json!({"layer": n.layer, "neuron": n.neuron, "key": n.key.name()}))
            .collect(),
    )
}

/// A JSON array of strings as read (none: empty) (upstream
/// slide_graph_values.zig:44 stringList).
pub fn string_list(v: Option<&Value>) -> Vec<String> {
    match v.and_then(Value::as_array) {
        Some(xs) => xs
            .iter()
            .map(|x| x.as_str().unwrap_or("").to_string())
            .collect(),
        None => Vec::new(),
    }
}

fn int_u32(v: Option<&Value>) -> Result<u32, Error> {
    v.and_then(Value::as_i64)
        .and_then(|x| u32::try_from(x).ok())
        .ok_or(Error::BadGraph)
}

fn int_i64(v: Option<&Value>) -> Result<i64, Error> {
    v.and_then(Value::as_i64).ok_or(Error::BadGraph)
}

/// Milliseconds on the wall clock (upstream slide_graph_values.zig:13 now).
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// The graph's failures (upstream's error names).
#[derive(Debug)]
pub enum Error {
    BadGraph,
    BadCorrectionReference,
    BadUsage,
    BadPin,
    NoSuchFact,
    DuplicateFact,
    BadSelection,
    GraphWrite,
    GraphRename,
    Io(std::io::Error),
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl Error {
    pub fn name(&self) -> &'static str {
        match self {
            Error::BadGraph => "BadGraph",
            Error::BadCorrectionReference => "BadCorrectionReference",
            Error::BadUsage => "BadUsage",
            Error::BadPin => "BadPin",
            Error::NoSuchFact => "NoSuchFact",
            Error::DuplicateFact => "DuplicateFact",
            Error::BadSelection => "BadSelection",
            Error::GraphWrite => "GraphWrite",
            Error::GraphRename => "GraphRename",
            Error::Io(_) => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadGraph => write!(f, "the fact graph's file is not the expected shape"),
            Error::Io(e) => write!(f, "{e}"),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for Error {}

/// A lesson placed on a neuron a fact left `deleting` lists owns it:
/// that listing drops it (upstream slide_graph_delete.zig:109 takeOver).
pub(crate) fn take_over(inner: &mut Inner, owner: u32, taken: &[Neuron]) {
    for o in inner.facts.iter_mut() {
        if o.id == owner || o.state != State::Deleting || !overlaps(&o.neurons, taken) {
            continue;
        }
        o.neurons.retain(|x| !overlaps(std::slice::from_ref(x), taken));
    }
}

fn overlaps(xs: &[Neuron], ys: &[Neuron]) -> bool {
    xs.iter()
        .any(|x| ys.iter().any(|y| x.layer == y.layer && x.neuron == y.neuron))
}

/// Whether two facts share a word of five or more letters that is not on
/// the common list, ignoring case (upstream slide_graph_values.zig:84
/// shareWord).
pub fn share_word(x: &str, y: &str) -> bool {
    for w in tokenize(x) {
        if w.len() < 5 || is_common(w) {
            continue;
        }
        for v in tokenize(y) {
            if w.eq_ignore_ascii_case(v) {
                return true;
            }
        }
    }
    false
}

fn tokenize(text: &str) -> impl Iterator<Item = &str> {
    const DELIMS: &[char] = &[
        ' ', '\t', '\n', '.', ',', ';', ':', '!', '?', '(', ')', '[', ']', '"', '\'',
    ];
    text.split(|c: char| DELIMS.contains(&c)).filter(|w| !w.is_empty())
}

/// (upstream slide_graph_values.zig:94 isCommon)
pub fn is_common(w: &str) -> bool {
    COMMON.iter().any(|c| w.eq_ignore_ascii_case(c))
}

#[cfg(test)]
mod tests {
    use super::{Graph, Phase, State};
    use serde_json::Value;

    /// Facts persist across a reopen, link by a shared key word, and
    /// clear without reusing ids (upstream slide_graph.zig:134 —
    /// mirrored).
    #[test]
    fn facts_persist_link_and_clear() {
        let dir = std::env::temp_dir().join(format!("tf_slide_graph_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("graph.json");
        let g = Graph::init(Some(path.clone()));
        let a = g.add("My company, Larkspur Robotics, sells the Heron X2.", "file:company.md", 100);
        let b = g.add("Larkspur Robotics made 4.7 million pounds in Q3.", "file:company.md", 101);
        let c = g.add("My favourite colour is teal.", "chat", 102);
        g.mark(a, State::Learned);
        g.mark(c, State::Missed);
        drop(g);

        let again = Graph::init(Some(path.clone()));
        {
            let inner = again.mutex.lock().unwrap();
            assert_eq!(inner.facts.len(), 3);
            assert_eq!(inner.facts[0].state, State::Learned);
            assert_eq!(inner.facts[2].state, State::Missed);
        }
        let doc: Value = serde_json::from_str(&again.render()).unwrap();
        let facts = doc.get("facts").unwrap().as_array().unwrap();
        assert_eq!(facts[0].get("links").unwrap().as_array().unwrap().len(), 1);
        assert_eq!(
            facts[0].get("links").unwrap().as_array().unwrap()[0],
            serde_json::json!(b)
        );
        assert_eq!(facts[2].get("links").unwrap().as_array().unwrap().len(), 0);
        again.clear();
        assert_eq!(again.add("My dog is called Pickle.", "chat", 103), c + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `slide_graph_test.zig` "a lesson's phases, loss trace and
    /// neurons show while it learns; a learned fact keeps its neurons on
    /// disk".
    #[test]
    fn a_lessons_phases_loss_trace_and_neurons_show_while_it_learns() {
        use crate::slide_answers::Answer;
        use tensorfold_engine::learn::{LearnPhase, LearnProgress, Neuron, NeuronKey};
        let dir = std::env::temp_dir().join(format!("tf_slide_graph_phase_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("graph.json");
        let id;
        let other;
        {
            let g = Graph::init(Some(path.clone()));
            id = g.add("My sister is called Ana.", "chat", 100);
            other = g.add("I like blue.", "chat", 101);
            g.mark(id, State::Learning);
            g.phase(id, Phase::Writing);
            g.asked(
                id,
                &[
                    Answer {
                        question: "What is my sister's name?".into(),
                        answer: "Your sister is called Ana.".into(),
                        short: "Ana".into(),
                        ..Answer::default()
                    },
                    Answer {
                        question: "Do you remember what my sister is called?".into(),
                        answer: "Yes, she is called Ana.".into(),
                        ..Answer::default()
                    },
                    Answer {
                        question: "Who is my sister?".into(),
                        probe: true,
                        ..Answer::default()
                    },
                ],
            );
            g.round(id, 1);
            g.progress(
                id,
                &LearnProgress {
                    phase: LearnPhase::Reading,
                    at: 3,
                    of: 40,
                    loss: 0.0,
                    neurons: &[],
                },
            );
            let ns = [
                Neuron { layer: 13, neuron: 0, key: NeuronKey::Subject },
                Neuron { layer: 15, neuron: 2, key: NeuronKey::Subject },
            ];
            for s in 1..4u32 {
                g.progress(
                    id,
                    &LearnProgress {
                        phase: LearnPhase::Values,
                        at: s,
                        of: 0,
                        loss: 2.0 / s as f32,
                        neurons: &ns,
                    },
                );
            }
            g.round(id, 2);
            for s in 1..3u32 {
                g.progress(
                    id,
                    &LearnProgress {
                        phase: LearnPhase::Values,
                        at: s,
                        of: 0,
                        loss: 0.25,
                        neurons: &ns,
                    },
                );
            }
            g.checked(id, true);
            let text = g.render();
            assert!(text.contains("\"phase\":\"values\""));
            assert!(text.contains("\"trace\":[[2.0,1.0,0.6667],[0.25,0.25]]"), "{text}");
            assert!(text.contains("{\"layer\":13,\"neuron\":0,\"key\":\"subject\"}"));
            assert!(text.contains("\"checks\":1,\"recalled\":true"));
            g.mark(id, State::Learned);
            g.placed(other, &ns);
            g.mark(other, State::Missed);
            let text = g.render();
            assert!(!text.contains("\"phase\""));
        }
        let again = Graph::init(Some(path));
        let f = again.find(id).unwrap();
        assert_eq!(f.neurons.len(), 2);
        assert_eq!(f.neurons[1].key, NeuronKey::Subject);
        assert_eq!(f.neurons[1].layer, 15);
        assert_eq!(f.questions.len(), 3);
        assert_eq!(f.answers[0].short, "Ana");
        assert!(f.answers[2].probe);
        let back = again.earlier(999);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].id, id);
        assert!(back[0].asked[2].probe && !back[0].asked[1].probe);
        assert_eq!(back[0].asked[1].answer, "Yes, she is called Ana.");
        again.answered(id, 2, "Your sister Ana.");
        assert_eq!(again.find(id).unwrap().answers[2].answer, "Your sister Ana.");
        assert!(again.earlier(id).is_empty());
        again.checked(id, true);
        let was = again.earlier(999);
        again.checked(id, false);
        assert_eq!(again.find(id).unwrap().recalled, Some(false));
        again.restore_checks(&was);
        assert_eq!(again.find(id).unwrap().recalled, Some(true));
        assert_eq!(again.find(id).unwrap().round, 2);
        assert!(again.find(other).unwrap().neurons.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the graph roundtrips answers, recall, neurons, chains
    /// and usage fields through the file.
    #[test]
    fn graph_fields_roundtrip_through_the_file() {
        use crate::slide_answers::Answer;
        use tensorfold_engine::learn::{Neuron, NeuronKey};
        let dir = std::env::temp_dir().join(format!("tf_slide_graph_fields_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("graph.json");
        {
            let g = Graph::init(Some(path.clone()));
            let id = g.add("My sister is called Ana.", "chat", 10);
            g.mark(id, State::Learned);
            g.placed(
                id,
                &[Neuron {
                    layer: 21,
                    neuron: 0,
                    key: NeuronKey::Reply,
                }],
            );
            g.asked(
                id,
                &[Answer {
                    question: "What is my sister called?".into(),
                    answer: "Your sister is called Ana.".into(),
                    short: "Ana".into(),
                    ..Answer::default()
                }],
            );
            g.checked(id, true);
            g.note(id, "learned");
        }
        let again = Graph::init(Some(path));
        let f = again.find(1).unwrap();
        assert_eq!(f.state, State::Learned);
        assert_eq!(f.neurons.len(), 1);
        assert_eq!(f.neurons[0].layer, 21);
        assert_eq!(f.answers[0].short, "Ana");
        assert_eq!(f.questions, vec!["What is my sister called?".to_string()]);
        assert_eq!(f.message, "learned");
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// Port-added: saving a lesson scans the model folder and records the
    /// shards a save changed in the graph's live `model` view (upstream
    /// slide_graph.zig:340 saving/saveEnded and slide_model.zig:written).
    #[test]
    fn saving_scans_the_model_folder_and_records_changed_shards() {
        let dir = std::env::temp_dir().join(format!(
            "tf-slide-graph-model-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"layers_block_type": ["mamba", "moe"], "tensorfold_learned_neurons": 4}"#,
        )
        .unwrap();
        let write_shard = |bytes: &[u8]| {
            let head = r#"{"backbone.layers.1.mixer.shared_experts.up_proj.scales": {"dtype": "BF16", "shape": [8, 1], "data_offsets": [0, 16]}}"#;
            let mut out = Vec::new();
            out.extend_from_slice(&(head.len() as u64).to_le_bytes());
            out.extend_from_slice(head.as_bytes());
            out.extend_from_slice(bytes);
            std::fs::write(dir.join("model.safetensors"), out).unwrap();
        };
        let zeros = vec![0u8; 16];
        write_shard(&zeros);
        let g = Graph::init(None);
        g.saving(Some(dir.to_str().unwrap()));
        let during: Value =
            serde_json::from_str(&g.render_at(Some(dir.to_str().unwrap()))).unwrap();
        assert_eq!(during["model"]["kinds"], "ME");
        assert_eq!(during["model"]["pocket"]["neurons"], 4);
        assert_eq!(during["model"]["save"]["state"], "saving");
        let mut changed = vec![0u8; 16];
        changed[1] = 0x3f;
        write_shard(&changed);
        g.save_ended(Some(dir.to_str().unwrap()), 0.5, None);
        let after: Value =
            serde_json::from_str(&g.render_at(Some(dir.to_str().unwrap()))).unwrap();
        assert_eq!(after["model"]["save"]["state"], "saved");
        assert_eq!(after["model"]["save"]["files"], serde_json::json!(["model.safetensors"]));
        assert_eq!(after["model"]["save"]["bytes"], 16);
        let _ = std::fs::remove_dir_all(&dir);
    }

}
