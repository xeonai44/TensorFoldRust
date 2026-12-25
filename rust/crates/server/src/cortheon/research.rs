//! Research before building: the model names searches, the server runs them
//! and reads the best pages, as hidden rounds.
//!
//! Port of `zig/src/server/cortheon/research.zig` (381 lines): the planner
//! parsing, fallback queries, page picking, page budget, message builders and
//! the `run`/`plan` rounds over the server's chat generation seam.

use super::html;
use super::memory;
use super::tools;
use crate::ids;
use crate::json;
use crate::seen as seen_url;
use serde_json::{json, Value};

// Keep automatic pre-research bounded for small local context windows; later
// model-driven tools retain their budget.
const MAX_QUERIES: usize = 3;
const MAX_PAGES: usize = 3;
const SMALL_CONTEXT_WINDOW: usize = 8192;

/// Upstream: `research.zig:21  const PresearchBudget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresearchBudget {
    pub queries: usize,
    pub pages: usize,
}

const SMALL_CONTEXT_BUDGET: PresearchBudget = PresearchBudget {
    queries: 1,
    pages: 1,
};
const FULL_CONTEXT_BUDGET: PresearchBudget = PresearchBudget {
    queries: MAX_QUERIES,
    pages: MAX_PAGES,
};

const SMALL_CONTEXT_PLANNER: &str = "Write one concise web search query for this task, aimed at the most authoritative official source. Include the product and version when known. Reply with the query only.";
const FULL_CONTEXT_PLANNER: &str = "You write web search queries for a task that needs current information from the web. Reply with up to 3 short queries, one per line, and nothing else. Each query names the product, library or topic, with its version when the task gives one, and aims at official documentation, release notes, changelogs, papers or the project's repository.";

/// Unknown or small windows stay conservative; larger windows use the
/// original full pre-research budget.
///
/// Upstream: `research.zig:31  fn presearchBudget`.
fn presearch_budget(window: usize) -> PresearchBudget {
    if window == 0 || window <= SMALL_CONTEXT_WINDOW {
        SMALL_CONTEXT_BUDGET
    } else {
        FULL_CONTEXT_BUDGET
    }
}

fn planner_prompt(window: usize) -> &'static str {
    if presearch_budget(window).queries == 1 {
        SMALL_CONTEXT_PLANNER
    } else {
        FULL_CONTEXT_PLANNER
    }
}

/// Hosts whose pages carry little readable text (video, social feeds).
///
/// Upstream: `research.zig:39  const unreadable`.
const UNREADABLE: &[&str] = &[
    "youtube.com",
    "youtu.be",
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "linkedin.com",
    "pinterest.com",
];

/// A slice of at most `max` bytes that ends on a character boundary.
///
/// Upstream: `research.zig:101  pub fn clip`.
pub fn clip(text: &[u8], max: usize) -> &[u8] {
    &text[..html::cut_at(text, max)]
}

/// Up to three queries from the planner's reply: one a line, list marks and
/// quotes dropped, NONE ignored.
///
/// Upstream: `research.zig:105  pub fn parseQueries`.
pub fn parse_queries(text: &[u8]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    for raw in text.split(|&b| b == b'\n') {
        if out.len() >= MAX_QUERIES {
            break;
        }
        let line = trim(
            unmark(unmark(trim(raw, b" \t\r"))),
            b" \"'`",
        );
        if line.len() < 3 || line[0] == b'<' || line.eq_ignore_ascii_case(b"none") {
            continue;
        }
        let q = &line[..html::cut_at(line, 200)];
        if out.iter().any(|seen| seen.eq_ignore_ascii_case(q)) {
            continue;
        }
        out.push(q.to_vec());
    }
    out
}

/// A line without its list mark ("-", "*", "#", "1." or "1)"); a query that
/// starts with a number keeps it.
///
/// Upstream: `research.zig:122  fn unmark`.
fn unmark(line: &[u8]) -> &[u8] {
    if line.len() > 1 && matches!(line[0], b'-' | b'*' | b'#') {
        return trim_start(&line[1..], b" \t*#"); // a tab after a mark is not part of the query
    }
    let mut i = 0usize;
    while i < line.len() && line[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0
        && i + 1 < line.len()
        && (line[i] == b'.' || line[i] == b')')
        && (line[i + 1] == b' ' || line[i + 1] == b'\t')
    {
        return trim_start(&line[i + 1..], b" \t");
    }
    line
}

/// One query from the goal: its first sentence of prose, at most twelve
/// words.
///
/// Upstream: `research.zig:133  pub fn fallback`.
pub fn fallback(goal: &[u8]) -> Vec<Vec<u8>> {
    for raw in goal.split(|&b| b == b'\n') {
        let mut line = trim(raw, b" \t\r`#>-*");
        if line.len() < 3 {
            continue;
        }
        for (i, &ch) in line.iter().enumerate() {
            if matches!(ch, b'?' | b'.' | b'!')
                && (i + 1 == line.len()
                    || matches!(line[i + 1], b' ' | b'\t'))
            {
                line = &line[..i];
                break;
            }
        }
        let mut words: Vec<u8> = Vec::new();
        let mut n = 0usize;
        for w in line.split(|&b| b == b' ' || b == b'\t') {
            if w.is_empty() {
                continue;
            }
            // the space between words counts toward the cap
            let gap = usize::from(!words.is_empty());
            if n == 12 || words.len() + gap + w.len() > 120 {
                break;
            }
            if !words.is_empty() {
                words.push(b' ');
            }
            words.extend_from_slice(w);
            n += 1;
        }
        if words.is_empty() {
            continue; // a word that does not fit is not a query
        }
        return vec![words];
    }
    Vec::new()
}

fn same_page(left: &[u8], right: &[u8]) -> bool {
    if left == right {
        return true;
    }
    let x = seen_url::normal(&String::from_utf8_lossy(left));
    let y = seen_url::normal(&String::from_utf8_lossy(right));
    match (x, y) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

fn host_of(url: &[u8]) -> &[u8] {
    let start = url
        .windows(3)
        .position(|w| w == b"://")
        .map_or(0, |s| s + 3);
    let end = url[start..]
        .iter()
        .position(|&b| matches!(b, b'/' | b'?' | b'#' | b':'))
        .map_or(url.len(), |off| start + off);
    let host = &url[start..end];
    if host.len() >= 4 && &host[..4] == b"www." {
        &host[4..]
    } else {
        host
    }
}

/// The pages to read: each query's best results in turn, without repeats or
/// unreadable hosts.
///
/// Upstream: `research.zig:174  pub fn pick`.
pub fn pick(found: &[Vec<Vec<u8>>]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut rank = 0usize;
    while out.len() < MAX_PAGES && rank < 6 {
        for urls in found {
            if out.len() >= MAX_PAGES || rank >= urls.len() {
                continue;
            }
            let u = &urls[rank];
            let host = host_of(u);
            let host_str = String::from_utf8_lossy(host);
            let mut skip = false;
            for h in UNREADABLE {
                if host_str.eq_ignore_ascii_case(h)
                    || (host_str.len() > h.len()
                        && host_str[host_str.len() - h.len()..].eq_ignore_ascii_case(h)
                        && host_str.as_bytes()[host_str.len() - h.len() - 1] == b'.')
                {
                    skip = true;
                }
            }
            // host case, a trailing slash and a fragment are one page
            skip = skip || out.iter().any(|seen| same_page(seen, u));
            if !skip {
                out.push(u.clone());
            }
        }
        rank += 1;
    }
    out
}

/// The model's share of the room left in the window for one tool result, in
/// characters.
///
/// Upstream: `research.zig:220  fn pageBudget`.
pub fn page_budget(window: usize, max_tokens: usize, messages: &Value) -> usize {
    if window == 0 {
        return 6000;
    }
    let mut chars = 0usize;
    if let Some(arr) = messages.as_array() {
        for m in arr {
            chars += memory::text_len(m); // text parts count, as the turn's words do
        }
    }
    let used = chars / 3 + 1024 + max_tokens;
    if used >= window {
        return 600;
    }
    ((window - used) * 3 / 8).clamp(600, 6000)
}

fn message(role: &str, content: &str) -> Value {
    json!({"role": role, "content": content})
}

/// A call to one of Cortheon's tools, shaped as the model's own calls are.
///
/// Upstream: `research.zig:237  pub fn toolCall`.
pub fn tool_call(name: &str, key: &str, value: &[u8]) -> Value {
    let args = json!({key: String::from_utf8_lossy(value)});
    let f = json!({
        "name": name,
        "arguments": serde_json::to_string(&args).unwrap_or_default(),
    });
    json!({
        "id": ids::make("call_", 24),
        "type": "function",
        "function": f,
    })
}

/// Upstream: `research.zig:249  pub fn assistantCalls`.
pub fn assistant_calls(calls: &[Value]) -> Value {
    json!({
        "role": "assistant",
        "content": "",
        "tool_calls": calls,
    })
}

/// Upstream: `research.zig:257  pub fn toolMessage`.
pub fn tool_message(call: &Value, text: &[u8]) -> Value {
    json!({
        "role": "tool",
        "tool_call_id": json::str_field(call, "id").unwrap_or(""),
        "name": tools::call_name(call),
        "content": String::from_utf8_lossy(text),
    })
}

fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    let mut b = s.len();
    while b > a && set.contains(&s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

fn trim_start<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    &s[a..]
}

/// Searches, then page reads, for the turn's goal, added to `input` as tool
/// rounds the client never sees. Upstream: `research.zig:55  pub fn run`.
pub fn run(
    t: &mut super::cortheon::Turn,
    app: &crate::state::AppState,
    input: &mut super::cortheon::Input,
    sink: Option<&dyn Fn(&str)>,
    gone: &dyn Fn() -> bool,
) -> Result<(), super::r#loop::Failure> {
    use super::r#loop::Failure;
    let window = app
        .engine_info
        .as_ref()
        .map(|i| i.context_window as usize)
        .unwrap_or(0);
    let limits = presearch_budget(window);
    let planned = plan(t, app, gone)?;
    let queries: Vec<Vec<u8>> = planned
        .iter()
        .take(limits.queries)
        .cloned()
        .collect();
    let budget = page_budget(
        window,
        app.config.default_max_tokens.max(0) as usize,
        &Value::Array(input.messages.clone()),
    );
    let mut calls: Vec<Value> = Vec::new();
    let mut results: Vec<Value> = Vec::new();
    let mut found: Vec<Vec<Vec<u8>>> = Vec::new();
    for q in &queries {
        if gone() {
            return Err(Failure::Cancelled);
        }
        t.progress(
            sink,
            &format!("searching the web for \"{}\"", String::from_utf8_lossy(q)),
        );
        let call = tool_call(tools::SEARCH_NAME, "query", q);
        let web = t.state.clone();
        let today = t.today.clone();
        let ran = tools::run(
            web.web.as_ref(),
            &call,
            &today,
            budget,
            t.goal.as_bytes(),
            &mut t.seen,
        );
        t.note_sources(&ran);
        if !ran.ok || ran.sources.is_empty() {
            let clipped = String::from_utf8_lossy(clip(&ran.text, 160)).into_owned();
            t.progress(sink, &format!("no results: {clipped}"));
        }
        found.push(ran.sources.clone());
        calls.push(call.clone());
        results.push(tool_message(&call, &ran.text));
    }
    if calls.is_empty() {
        return Ok(());
    }
    let assistant = assistant_calls(&calls);
    t.hide(input, assistant);
    for m in results {
        t.hide(input, m);
    }
    let ranked = pick(&found);
    let picks: Vec<Vec<u8>> = ranked.into_iter().take(limits.pages).collect();
    if picks.is_empty() {
        return Ok(());
    }
    let joined: Vec<String> = queries
        .iter()
        .map(|q| String::from_utf8_lossy(q).into_owned())
        .collect();
    let focus = format!("{} {}", joined.join(" "), t.goal);
    calls.clear();
    let mut results: Vec<Value> = Vec::new();
    for url in &picks {
        if gone() {
            return Err(Failure::Cancelled);
        }
        t.progress(
            sink,
            &format!("reading {}", String::from_utf8_lossy(url)),
        );
        let call = tool_call(tools::FETCH_NAME, "url", url);
        let web = t.state.clone();
        let today = t.today.clone();
        let ran = tools::run(
            web.web.as_ref(),
            &call,
            &today,
            budget,
            focus.as_bytes(),
            &mut t.seen,
        );
        t.note_sources(&ran);
        if !ran.ok {
            let clipped = String::from_utf8_lossy(clip(&ran.text, 200)).into_owned();
            t.progress(sink, &clipped);
        }
        calls.push(call.clone());
        results.push(tool_message(&call, &ran.text));
    }
    let assistant = assistant_calls(&calls);
    t.hide(input, assistant);
    for m in results {
        t.hide(input, m);
    }
    Ok(())
}

/// The model's queries for the goal (one short greedy reply, thinking off),
/// or one made from the goal itself. Upstream: `research.zig:86  fn plan`.
fn plan(
    t: &super::cortheon::Turn,
    app: &crate::state::AppState,
    gone: &dyn Fn() -> bool,
) -> Result<Vec<Vec<u8>>, super::r#loop::Failure> {
    use super::r#loop::Failure;
    if gone() {
        return Err(Failure::Cancelled);
    }
    let window = app
        .engine_info
        .as_ref()
        .map(|i| i.context_window as usize)
        .unwrap_or(0);
    let body = json!({
        "messages": [
            message("system", planner_prompt(window)),
            message("user", &format!("Task:\n{}", t.goal)),
        ],
        "chat_template_kwargs": {"enable_thinking": false},
        "temperature": 0,
        "max_tokens": 160,
    });
    let reply = match crate::chat::prepare(app, &body) {
        Ok(prepared) => crate::chat::generate_prepared(app, prepared),
        Err(_) => return Ok(fallback(t.goal.as_bytes())),
    };
    if gone() {
        return Err(Failure::Cancelled);
    }
    if reply.failed.is_some() {
        return Ok(fallback(t.goal.as_bytes()));
    }
    let list = parse_queries(reply.content.as_bytes());
    if list.is_empty() {
        Ok(fallback(t.goal.as_bytes()))
    } else {
        Ok(list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(b: &[u8]) -> String {
        String::from_utf8_lossy(b).into_owned()
    }

    fn bv(items: &[&str]) -> Vec<Vec<u8>> {
        items.iter().map(|s| s.as_bytes().to_vec()).collect()
    }

    #[test]
    fn automatic_pre_research_budget_adapts_to_the_configured_context_window() {
        // upstream research.zig:276
        assert_eq!(presearch_budget(0).queries, 1);
        assert_eq!(presearch_budget(4096).queries, 1);
        assert_eq!(presearch_budget(SMALL_CONTEXT_WINDOW).pages, 1);
        assert_eq!(presearch_budget(SMALL_CONTEXT_WINDOW + 1).queries, MAX_QUERIES);
        assert_eq!(presearch_budget(32768).pages, MAX_PAGES);
        assert!(planner_prompt(4096).contains("one concise web search query"));
        assert!(planner_prompt(32768).contains("up to 3 short queries"));
    }

    #[test]
    fn planner_replies_become_clean_queries_a_goal_becomes_one_when_the_planner_gives_none() {
        // upstream research.zig:287
        let qs = parse_queries(
            b"1. Zig 0.17 std.http.Client docs\n- \"Zig 0.17 release notes\"\n\n2) zig std.Io async\n4. one too many\n",
        );
        assert_eq!(qs.len(), 3);
        assert_eq!(s(&qs[0]), "Zig 0.17 std.http.Client docs");
        assert_eq!(s(&qs[1]), "Zig 0.17 release notes");
        assert_eq!(s(&qs[2]), "zig std.Io async");
        assert_eq!(s(&parse_queries(b"1.\tZig 0.17 docs")[0]), "Zig 0.17 docs");
        assert_eq!(s(&parse_queries(b"#\tZig 0.17 docs")[0]), "Zig 0.17 docs");
        assert_eq!(parse_queries(b"NONE").len(), 0);
        assert_eq!(
            s(&parse_queries(b"2025 tax brackets for Canada")[0]),
            "2025 tax brackets for Canada"
        );
        let f = fallback(b"```\n\nImplement a client for the latest Stripe API, with retries and idempotency keys and good tests please thanks\n");
        assert_eq!(
            s(&f[0]),
            "Implement a client for the latest Stripe API, with retries and idempotency"
        );
        assert_eq!(
            s(&fallback(b"What are the main changes in the latest Zig release? Name the version.")[0]),
            "What are the main changes in the latest Zig release"
        );
        assert_eq!(
            s(&fallback(b"What are the main changes in the latest Zig release?\tName the version.")[0]),
            "What are the main changes in the latest Zig release"
        );
    }

    fn text_part(s: &str) -> Value {
        json!({"type": "text", "text": s})
    }

    #[test]
    fn text_beside_an_image_counts_in_the_page_budget() {
        // upstream research.zig:317
        let words = "x".repeat(6000);
        let mid = words.len() / 2;
        let messages = json!([{
            "role": "user",
            "content": [
                text_part(&words[..mid]),
                {"type": "image_url"},
                text_part(&words[mid..]),
            ],
        }]);
        assert_eq!(page_budget(5000, 2048, &messages), 600);
        let one = json!([{
            "role": "user",
            "content": [{"type": "image_url"}],
        }]);
        assert!(page_budget(5000, 2048, &one) > 600);
    }

    #[test]
    fn a_fallback_query_counts_the_space_before_the_next_word() {
        // upstream research.zig:345
        let mut line = "x".repeat(118);
        line.push_str(" ab");
        let q = fallback(line.as_bytes());
        assert_eq!(q.len(), 1);
        assert!(q[0].len() <= 120);
    }

    #[test]
    fn a_fallback_query_is_omitted_when_its_first_word_does_not_fit() {
        // upstream research.zig:357
        let words = "x".repeat(121);
        assert_eq!(fallback(words.as_bytes()).len(), 0);
    }

    #[test]
    fn a_progress_clip_keeps_a_character_on_the_cap_whole() {
        // upstream research.zig:366
        let mut buf = [b'x'; 202];
        buf[199] = 0xe2;
        buf[200] = 0x82;
        buf[201] = 0xac;
        let out = clip(&buf, 200);
        assert!(std::str::from_utf8(out).is_ok());
        assert_eq!(out.len(), 199);
    }

    #[test]
    fn a_planner_query_cut_at_the_cap_keeps_the_character_whole() {
        // upstream research.zig:377
        let mut words = "x".repeat(199);
        words.push_str("\u{20ac} tail");
        let qs = parse_queries(words.as_bytes());
        assert_eq!(qs.len(), 1);
        assert!(std::str::from_utf8(&qs[0]).is_ok());
        assert!(!s(&qs[0]).contains('\u{20ac}'));
        assert_eq!(qs[0].len(), 199);
    }

    #[test]
    fn pages_are_picked_by_rank_across_queries_without_repeats_or_video_hosts() {
        // upstream research.zig:392
        let q1 = bv(&[
            "https://www.youtube.com/watch?v=1",
            "https://a.org/1",
            "https://b.org/1",
        ]);
        let q2 = bv(&["https://a.org/1", "https://c.org/2"]);
        let got = pick(&[q1, q2]);
        assert_eq!(got.len(), 3);
        assert_eq!(s(&got[0]), "https://a.org/1");
        assert_eq!(s(&got[1]), "https://c.org/2");
        assert_eq!(s(&got[2]), "https://b.org/1");
    }

    #[test]
    fn a_page_is_read_once_when_only_its_host_case_slash_or_fragment_differs() {
        // upstream research.zig:406
        let q1 = bv(&[
            "https://a.org/1",
            "https://A.org/1/",
            "https://a.org/1#notes",
        ]);
        let q2 = bv(&["https://b.org/2"]);
        let got = pick(&[q1, q2]);
        assert_eq!(got.len(), 2);
        assert_eq!(s(&got[0]), "https://a.org/1");
        assert_eq!(s(&got[1]), "https://b.org/2");
    }
}
