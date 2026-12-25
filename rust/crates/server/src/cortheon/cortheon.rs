//! Cortheon in the server (--cortheon): its reasoning program, web research
//! before building, server-run web tools.
//!
//! Port of `zig/src/server/cortheon/cortheon.zig` (267 lines): State, Turn,
//! begin/engages/utility/start/remember/progress and clientCalls.

use super::html;
use super::live;
use super::memory;
use super::program;
use super::tools;
#[cfg(test)]
use super::checks;
use crate::json;
use crate::seen::Seen;
use serde_json::Value;
use std::sync::Arc;

/// Web calls the model may make in one reply, past the research done for it
/// before it starts.
///
/// Upstream: `cortheon.zig:19  pub const calls_per_reply`.
pub const CALLS_PER_REPLY: u32 = 6;

/// Cortheon over a web backend: its state and the hidden-message memory.
///
/// Upstream: `cortheon.zig:21  pub const State`.
pub struct State {
    pub web: Arc<dyn tools::Web>,
    pub engine: String,
    pub live: Option<Arc<live::Live>>,
    pub memory: memory::Store,
}

impl State {
    /// Cortheon over another web (tests, or a host's custom transport).
    /// Upstream: `cortheon.zig:37  pub fn initWith`.
    pub fn new(web: Arc<dyn tools::Web>) -> State {
        State {
            web,
            engine: "test".into(),
            live: None,
            memory: memory::Store::default(),
        }
    }

    /// Cortheon over the live web; `brave_key` picks Brave Search over
    /// DuckDuckGo. Upstream: `cortheon.zig:25  pub fn init`.
    pub fn live(user_agent: &str, brave_key: Option<String>) -> State {
        let live = Arc::new(live::Live::new(user_agent, brave_key));
        let web: Arc<dyn tools::Web> = live.clone();
        let engine = live.engine().to_string();
        State {
            web,
            engine,
            live: Some(live),
            memory: memory::Store::default(),
        }
    }
}

/// One request's chat input as Cortheon reads and rewrites it.
#[derive(Clone, Debug)]
pub struct Input {
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub cache_salt: u64,
    /// The request's other fields (sampling, thinking switch), replayed on
    /// each round's body.
    pub fields: Value,
}

impl Input {
    pub fn new(messages: Vec<Value>) -> Input {
        Input {
            messages,
            tools: Vec::new(),
            cache_salt: 0,
            fields: serde_json::json!({}),
        }
    }
}

/// One request's Cortheon work: what it found, what the client never sees,
/// and what it reports.
///
/// Upstream: `cortheon.zig:49  pub const Turn`.
pub struct Turn {
    pub state: Arc<State>,
    pub id: String,
    pub task: program::Task,
    pub goal: String,
    pub research: bool,
    pub client_tools: bool,
    pub user_key: u64,
    pub salt: u64,
    pub today: String,
    pub(crate) hidden: Vec<Value>,
    pub(crate) sources: Vec<String>,
    pub(crate) checks: Vec<String>,
    pub(crate) prose: String,
    pub(crate) searches: u32,
    pub(crate) fetches: u32,
    pub(crate) rounds: u32,
    pub(crate) calls_left: u32,
    pub(crate) focus: String,
    pub(crate) seen: Seen,
}

impl Turn {
    /// Adds a message the client never sees to the conversation the model
    /// reads. Upstream: `cortheon.zig:79  pub fn hide`.
    pub fn hide(&mut self, input: &mut Input, m: Value) {
        self.hidden.push(m.clone());
        input.messages.push(m);
    }

    /// Keeps a round's prose: the client has it already, so the reply's
    /// content starts with it. Upstream: `cortheon.zig:88  pub fn addProse`.
    pub fn add_prose(&mut self, prose: &str) {
        let p = prose.trim_matches([' ', '\t', '\r', '\n']);
        if p.is_empty() {
            return;
        }
        if !self.prose.is_empty() {
            self.prose.push_str("\n\n");
        }
        self.prose.push_str(p);
    }

    /// The reply's content as the client has it: earlier rounds' prose,
    /// then the last round's. Upstream: `cortheon.zig:96  pub fn visible`.
    pub fn visible(&self, last: &str) -> String {
        if self.prose.is_empty() {
            return last.to_string();
        }
        if last.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
            return self.prose.clone();
        }
        format!("{}\n\n{}", self.prose, last)
    }

    /// Upstream: `cortheon.zig:104  pub fn noteSources`.
    pub fn note_sources(&mut self, ran: &tools::Ran) {
        match ran.kind {
            tools::Kind::Search => self.searches += 1,
            tools::Kind::Fetch => {
                if ran.ok {
                    self.fetches += 1;
                }
            }
        }
        if ran.kind == tools::Kind::Fetch && ran.ok {
            for s in &ran.sources {
                let text = String::from_utf8_lossy(s).into_owned();
                if !self.sources.iter().any(|seen| seen == &text) {
                    self.sources.push(text);
                }
            }
        }
    }

    /// The reply's `cortheon` object: the task, the research and checks
    /// done, and the pages read. Upstream: `cortheon.zig:117  pub fn summary`.
    pub fn summary(&self) -> Value {
        serde_json::json!({
            "task": self.task.deliverable.name(),
            "research_first": self.research,
            "rounds": self.rounds,
            "searches": self.searches,
            "pages_read": self.fetches,
            "sources": self.sources,
            "checks": self.checks,
        })
    }

    /// Keeps what the client never saw against the reply `message` it got,
    /// for the next turn's splice. Upstream: `cortheon.zig:135  pub fn remember`.
    pub fn remember(&self, input: &Input, message: &Value) {
        if self.hidden.is_empty() || input.messages.is_empty() {
            return;
        }
        let mut list = input.messages.clone();
        list.push(message.clone());
        let Some(text) = serde_json::to_string(&Value::Array(self.hidden.clone())).ok() else {
            return;
        };
        let key = memory::reply_key(&list, list.len() - 1) ^ self.salt;
        self.state.memory.put(key, text.as_bytes());
    }

    /// One progress line: logged, and handed to `sink` when there is one.
    /// Upstream: `cortheon.zig:147  pub fn progress`.
    pub fn progress(&self, sink: Option<&dyn Fn(&str)>, line: &str) {
        crate::log::line(&format!("cortheon {}: {line}", self.id));
        if let Some(s) = sink {
            s(line);
        }
    }
}

fn role_is(m: &Value, r: &str) -> bool {
    json::str_field(m, "role") == Some(r)
}

/// Whether Cortheon takes the request (``begin``'s choice, with nothing
/// started). Upstream: `cortheon.zig:169  pub fn engages`.
pub fn engages(state: Option<&State>, raw: &Value, input: &Input) -> bool {
    if state.is_none() {
        return false;
    }
    if input.messages.is_empty() {
        return false;
    }
    if let Some(v) = raw.get("cortheon") {
        if v.as_bool() == Some(false) {
            return false;
        }
    }
    let choice = raw.get("tool_choice");
    if crate::tool_specs::choice_disables(choice)
        || crate::tool_specs::choice_requires_call(choice)
    {
        return false;
    }
    for k in crate::grammar::FIELDS {
        if raw
            .get(k)
            .is_some_and(crate::pyrepr::truthy)
        {
            return false;
        }
    }
    if raw.get("logprobs").is_some_and(crate::pyrepr::truthy) {
        return false;
    }
    if raw.get("priority").and_then(Value::as_str) == Some("background") {
        return false;
    }
    if crate::messages::is_title_request(&input.messages, !input.tools.is_empty())
        || utility(input)
    {
        return false;
    }
    true
}

/// A tool-less ask to transform text the request carries, named by its
/// system prompt or a long user turn. Upstream: `cortheon.zig:187 fn utility`.
pub fn utility(input: &Input) -> bool {
    if !input.tools.is_empty() || input.messages.is_empty() {
        return false;
    }
    let msgs = &input.messages;
    let lead = memory::text(&msgs[0]);
    if role_is(&msgs[0], "system") && program::is_utility(&lead) {
        return true;
    }
    let last = &msgs[msgs.len() - 1];
    let words = memory::text(last);
    role_is(last, "user") && words.len() >= 200 && program::is_utility(&words)
}

/// Starts the request's Cortheon turn. Upstream: `cortheon.zig:199 fn start`.
pub fn start(state: Arc<State>, input: &mut Input, id: &str) -> Turn {
    let spliced = memory::splice(&state.memory, &input.messages, input.cache_salt);
    let mut first: Option<Vec<u8>> = None;
    let mut latest: Vec<u8> = Vec::new();
    for m in &spliced {
        if role_is(m, "user") {
            let own = program::own_words(&memory::text(m));
            if first.is_none() {
                first = Some(own.clone());
            }
            latest = own;
        }
    }
    let task = program::classify(first.as_deref().unwrap_or(&latest));
    let latest_task = program::classify(&latest);
    let fresh_turn = spliced
        .last()
        .is_some_and(|m| role_is(m, "user"));
    let goal_cut = &latest[..html::cut_at(&latest, 4000)];
    let goal = String::from_utf8_lossy(goal_cut).into_owned();
    let research = fresh_turn
        && latest_task.frontier
        && goal.trim_matches([' ', '\t', '\r', '\n']).len() >= 12;
    let user_key = memory::user_key(&spliced) ^ input.cache_salt;
    let today = today();
    let mut turn = Turn {
        state: state.clone(),
        id: id.to_string(),
        task,
        goal,
        research,
        client_tools: !input.tools.is_empty(),
        user_key,
        salt: input.cache_salt,
        today,
        hidden: Vec::new(),
        sources: Vec::new(),
        checks: Vec::new(),
        prose: String::new(),
        searches: 0,
        fetches: 0,
        rounds: 0,
        calls_left: CALLS_PER_REPLY,
        focus: String::new(),
        seen: Seen::default(),
    };
    for m in &spliced {
        if !role_is(m, "assistant") {
            let text = memory::text(m);
            turn.seen.add_from(&String::from_utf8_lossy(&text));
        }
    }
    let note = program::note(task, CALLS_PER_REPLY);
    let mut list = spliced.clone();
    if let Some(first_msg) = list.first() {
        if role_is(first_msg, "system") {
            let words = String::from_utf8_lossy(&memory::text(first_msg)).into_owned();
            if let Some(obj) = list[0].as_object_mut() {
                obj.insert(
                    "content".into(),
                    Value::String(format!("{words}\n\n{note}")),
                );
            }
        } else {
            list.insert(
                0,
                serde_json::json!({"role": "system", "content": note}),
            );
        }
    } else {
        list.push(serde_json::json!({"role": "system", "content": note}));
    }
    input.messages = list;
    input.tools.extend(tools::specs());
    crate::log::line(&format!(
        "cortheon {}: {}{}",
        id,
        task.deliverable.label(),
        if turn.research { ", researching first" } else { "" }
    ));
    turn
}

/// The request's turn, or None when Cortheon stays out. Upstream:
/// `cortheon.zig:156  pub fn begin`.
pub fn begin(
    state: Option<Arc<State>>,
    raw: &Value,
    id: &str,
    input: &mut Input,
) -> Option<Turn> {
    let state = state?;
    if !engages(Some(&state), raw, input) {
        return None;
    }
    Some(start(state, input, id))
}

/// Today's UTC date, as results say when they were retrieved. Upstream:
/// `cortheon.zig:240  fn today`.
pub fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let days = secs.div_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Days since the epoch to a civil (year, month, day) (Howard Hinnant's
/// algorithm, the same calendar `std.time.epoch` computes).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// The calls the client gets: every call but Cortheon's own. Upstream:
/// `cortheon.zig:255  pub fn clientCalls`.
pub fn client_calls(calls: Option<Vec<Value>>) -> Option<Vec<Value>> {
    let list = calls?;
    let out: Vec<Value> = list
        .into_iter()
        .filter(|c| !tools::is_server(tools::call_name(c)))
        .collect();
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_added_today_is_an_iso_utc_date() {
        let t = today();
        assert_eq!(t.len(), 10);
        assert_eq!(t.as_bytes()[4], b'-');
        assert_eq!(t.as_bytes()[7], b'-');
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_000), (2024, 10, 4));
    }

    #[test]
    fn port_added_client_calls_hide_server_tools() {
        let calls = vec![
            serde_json::json!({"function": {"name": "cortheon_search"}}),
            serde_json::json!({"function": {"name": "bash"}}),
        ];
        let kept = client_calls(Some(calls)).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(tools::call_name(&kept[0]), "bash");
        assert!(client_calls(Some(vec![serde_json::json!({"function": {"name": "cortheon_fetch"}})])).is_none());
        assert!(client_calls(None).is_none());
    }

    #[test]
    fn port_added_engages_skips_when_off_opt_out_structured_or_utility() {
        let web = Arc::new(NoWeb);
        let state = Arc::new(State::new(web));
        let input = Input::new(vec![serde_json::json!({"role": "user", "content": "Explain my parser"})]);
        assert!(engages(Some(&state), &serde_json::json!({}), &input));
        assert!(!engages(None, &serde_json::json!({}), &input));
        assert!(!engages(
            Some(&state),
            &serde_json::json!({"cortheon": false}),
            &input
        ));
        assert!(!engages(
            Some(&state),
            &serde_json::json!({"tool_choice": "none"}),
            &input
        ));
        assert!(!engages(
            Some(&state),
            &serde_json::json!({"response_format": {"type": "json_object"}}),
            &input
        ));
        assert!(!engages(
            Some(&state),
            &serde_json::json!({"priority": "background"}),
            &input
        ));
        let utility = Input::new(vec![serde_json::json!({"role": "system", "content": "You are a title generator"})]);
        assert!(!engages(Some(&state), &serde_json::json!({}), &utility));
    }

    struct NoWeb;
    impl tools::Web for NoWeb {
        fn search(&self, _query: &[u8], _limit: usize) -> Result<tools::Found, tools::WebError> {
            Ok(tools::Found::default())
        }
        fn fetch(&self, _url: &[u8], _max: usize, _focus: &[u8]) -> Result<tools::Page, tools::WebError> {
            Ok(tools::Page::default())
        }
    }

    #[test]
    fn port_added_start_appends_the_note_and_tool_specs_and_researches_frontier_tasks() {
        let state = Arc::new(State::new(Arc::new(NoWeb)));
        let mut input = Input::new(vec![serde_json::json!({
            "role": "user",
            "content": "What is the latest release of Zig?"
        })]);
        let turn = start(state, &mut input, "req-1");
        assert!(turn.research);
        assert_eq!(turn.calls_left, CALLS_PER_REPLY);
        assert_eq!(input.messages[0]["role"], "system");
        assert!(input.messages[0]["content"].as_str().unwrap().contains("Cortheon reasoning is on"));
        assert_eq!(input.tools.len(), 2);
        assert!(tools::is_server(tools::call_name(&input.tools[0])));
        assert!(utility(&Input::new(vec![serde_json::json!({
            "role": "system", "content": "You are a title generator"
        })])));
        let _ = checks::TESTS_NOTE;
    }
}
