//! DeepSeek-V4.1 chat encoding: OpenAI-shaped messages to prompt text, as the
//! release chat template + serving rules.
//!
//! Port of `zig/src/families/deepseek_v41/serve/template.zig` (540 lines).

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::serve_json::{dumps as json_dumps, float_repr as json_float_repr, truthy};

/// Upstream: `template.zig:7  pub const BOS`.
pub const BOS: &str = "<\u{ff5c}begin▁of▁sentence\u{ff5c}>";
/// Upstream: `template.zig:8  pub const EOS`.
pub const EOS: &str = "<\u{ff5c}end▁of▁sentence\u{ff5c}>";
/// Upstream: `template.zig:9  pub const THINK_OPEN`.
pub const THINK_OPEN: &str = "<think>";
/// Upstream: `template.zig:10  pub const THINK_END`.
pub const THINK_END: &str = "</think>";
/// Upstream: `template.zig:11  pub const SYSTEM`.
pub const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
/// Upstream: `template.zig:12  pub const USER`.
pub const USER: &str = "<\u{ff5c}User\u{ff5c}>";
/// Upstream: `template.zig:13  pub const ASSISTANT`.
pub const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
/// Upstream: `template.zig:14  pub const REMINDER`.
pub const REMINDER: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
/// Upstream: `template.zig:15  pub const DSML`.
pub const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
/// Upstream: `template.zig:16  pub const CALLS_OPEN`.
pub const CALLS_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
/// Upstream: `template.zig:17  pub const CALLS_CLOSE`.
pub const CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
/// Upstream: `template.zig:18  pub const IMAGE`.
pub const IMAGE: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
/// A zero-width space after `<`: the same text, ordinary BPE tokens, never the
/// image id.
///
/// Upstream: `template.zig:20  pub const IMAGE_ESCAPED`.
pub const IMAGE_ESCAPED: &str = "<\u{200b}\u{ff5c}deepseek_image\u{ff5c}>";

/// Named reasoning budgets observed at the chat endpoint; none turns thinking
/// off.
///
/// Upstream: `template.zig:23  pub const efforts`.
pub const EFFORTS: [(&str, Option<u8>); 7] = [
    ("none", None),
    ("minimal", Some(50)),
    ("low", Some(50)),
    ("medium", Some(75)),
    ("high", Some(75)),
    ("xhigh", Some(75)),
    ("max", Some(100)),
];
/// Upstream: `template.zig:24  pub const default_budget`.
pub const DEFAULT_BUDGET: u8 = 75;

/// Upstream: `template.zig:26  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Refused,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Refused")
    }
}

impl std::error::Error for Error {}

/// What an image part renders as (the server's placeholder notice); None:
/// image parts are refused.
///
/// Upstream: `template.zig:29  pub const ImageHook`.
pub struct ImageHook<'a> {
    pub text: &'a dyn Fn(&Value) -> String,
}

/// Upstream: `template.zig:34  pub const Options`.
#[derive(Clone, Copy)]
pub struct Options<'a> {
    /// The request's tools (OpenAI `tools`), already filtered by `tool_choice`;
    /// empty: none offered.
    pub tools: &'a [Value],
    /// `thinking_mode`: thinking (true) or chat.
    pub thinking: bool,
    /// The reasoning effort budget 1-100 (`budget_of`).
    pub budget: u8,
    pub drop_thinking: bool,
    /// `response_format`'s schema for the system block's `## Response Format`,
    /// or None.
    pub response_format: Option<&'a Value>,
    pub add_generation_prompt: bool,
    pub image: Option<&'a ImageHook<'a>>,
}

impl<'a> Default for Options<'a> {
    fn default() -> Self {
        Options {
            tools: &[],
            thinking: true,
            budget: DEFAULT_BUDGET,
            drop_thinking: true,
            response_format: None,
            add_generation_prompt: true,
            image: None,
        }
    }
}

/// A refusal's message (HTTP 400), set when `render` returns `Err(Refused)`.
///
/// Upstream: `template.zig:49  pub const Problem`.
#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub message: String,
}

/// A render budget: None if refused, Some(None) for none, else 1-100.
///
/// Upstream: `template.zig:52  pub fn effortOf`.
#[must_use]
pub fn effort_of(s: &str) -> Option<Option<u8>> {
    let trimmed = s.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'));
    if trimmed.is_empty() || trimmed.len() > 16 {
        return None;
    }
    let t = trimmed.to_ascii_lowercase();
    for (name, budget) in EFFORTS {
        if name == t {
            return Some(budget);
        }
    }
    if !t.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: i64 = t.parse().ok()?;
    if !(1..=100).contains(&n) {
        return None;
    }
    Some(Some(n as u8))
}

/// A budget from a JSON value: an effort name or an int 1-100; None for
/// thinking off or a value the app refuses.
///
/// Upstream: `template.zig:65  pub fn budgetOf`.
#[must_use]
pub fn budget_of(v: &Value) -> Option<u8> {
    match v {
        Value::String(s) => effort_of(s).flatten(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                effort_of(&i.to_string()).flatten()
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone, Debug, Default)]
struct Content {
    bytes: String,
    images: Vec<[usize; 2]>,
}

#[derive(Clone, Debug)]
struct Block {
    tool: bool,
    text: Content,
    rank: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
    LatestReminder,
}

/// A message after `normalize` and the tool-result merge.
#[derive(Clone, Debug)]
struct Msg {
    role: Role,
    content: Content,
    reasoning: Option<String>,
    calls: Vec<Value>,
    tool_id: String,
    blocks: Vec<Block>,
    order_set: bool,
    tools: bool,
    response_format: Option<Value>,
}

impl Msg {
    fn new(role: Role) -> Msg {
        Msg {
            role,
            content: Content::default(),
            reasoning: None,
            calls: Vec::new(),
            tool_id: String::new(),
            blocks: Vec::new(),
            order_set: false,
            tools: false,
            response_format: None,
        }
    }
}

struct R<'a> {
    problem: &'a mut Problem,
    out: String,
    spans: Vec<[usize; 2]>,
    track: bool,
}

impl R<'_> {
    fn refuse(&mut self, message: String) -> Error {
        self.problem.message = message;
        Error::Refused
    }

    fn put(&mut self, s: &str) {
        self.out.push_str(s);
    }

    fn request(&mut self, s: &str) {
        let start = self.out.len();
        self.put(s);
        if self.track && !s.is_empty() {
            self.spans.push([start, self.out.len()]);
        }
    }

    fn content(&mut self, value: &Content) {
        let mut at: usize = 0;
        for span in &value.images {
            self.request(&value.bytes[at..span[0]]);
            self.put(&value.bytes[span[0]..span[1]]);
            at = span[1];
        }
        self.request(&value.bytes[at..]);
    }

    fn dumps(&mut self, v: &Value) {
        let bytes = json_dumps(v, false, false);
        self.request(&bytes);
    }
}

/// JSON text of `v` without ASCII escaping.
///
/// Upstream: `template.zig:130  pub fn dumps`.
#[must_use]
pub fn dumps(v: &Value) -> String {
    json_dumps(v, false, false)
}

/// The text form of the scalars a text part may hold; None for containers.
fn scalar_text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i.to_string())
            } else if let Some(u) = n.as_u64() {
                Some(u.to_string())
            } else {
                n.as_f64().map(json_float_repr)
            }
        }
        Value::Bool(b) => Some(if *b { "True" } else { "False" }.to_owned()),
        _ => None,
    }
}

fn is_image_part(t: &str) -> bool {
    matches!(t, "image_url" | "image" | "input_image")
}

/// OpenAI `content`: a string, null, or a list of text parts joined by blank
/// lines; image parts through the hook.
///
/// Upstream: `template.zig:155  fn text`.
fn text(
    r: &mut R<'_>,
    content: Option<&Value>,
    where_: &str,
    index: usize,
    image: Option<&ImageHook<'_>>,
) -> Result<Content, Error> {
    let Some(v) = content else {
        return Ok(Content::default());
    };
    match v {
        Value::Null => Ok(Content::default()),
        Value::String(s) => Ok(Content {
            bytes: s.clone(),
            images: Vec::new(),
        }),
        Value::Array(parts) => {
            let mut out = String::new();
            let mut images: Vec<[usize; 2]> = Vec::new();
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    out.push_str("\n\n");
                }
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(obj) => {
                        let kind = obj.get("type").unwrap_or(&Value::Null);
                        let name = kind.as_str().unwrap_or("");
                        if matches!(name, "text" | "input_text" | "output_text") {
                            let t = obj.get("text").unwrap_or(&Value::Null);
                            if truthy(t) {
                                let Some(s) = scalar_text(t) else {
                                    return Err(r.refuse(format!(
                                        "messages[{index}].{where_}: a text part's text must be a string"
                                    )));
                                };
                                out.push_str(&s);
                            }
                        } else if is_image_part(name) {
                            let Some(hook) = image else {
                                return Err(r.refuse(format!(
                                    "messages[{index}].{where_}: images are not served by this DeepSeek-V4.1 build"
                                )));
                            };
                            let start = out.len();
                            let marker = (hook.text)(part);
                            out.push_str(&marker);
                            let mut at: usize = 0;
                            while let Some(rel) = marker[at..].find(IMAGE) {
                                let hit = at + rel;
                                images.push([start + hit, start + hit + IMAGE.len()]);
                                at = hit + IMAGE.len();
                            }
                        } else {
                            let shown = if name.is_empty() { "(none)" } else { name };
                            return Err(r.refuse(format!(
                                "messages[{index}].{where_}: unsupported content part of type {shown}"
                            )));
                        }
                    }
                    _ => {
                        return Err(r.refuse(format!(
                            "messages[{index}].{where_}: unsupported content part"
                        )));
                    }
                }
            }
            Ok(Content {
                bytes: out,
                images,
            })
        }
        _ => Ok(Content {
            bytes: json_dumps(v, false, false),
            images: Vec::new(),
        }),
    }
}

/// `namespace::name` from a namespace (string or {"name"}) and a name that may
/// carry its own.
///
/// Upstream: `template.zig:198  fn qualifiedName`.
fn qualified_name(fn_obj: &Value, namespace: Option<&Value>) -> Option<String> {
    let raw = fn_obj.get("name")?;
    let name = scalar_text(raw).unwrap_or_else(|| json_dumps(raw, false, false));
    let mut ns: Option<String> = None;
    if let Some(n) = namespace {
        match n {
            Value::Null => {}
            Value::Object(obj) => {
                if let Some(x) = obj.get("name") {
                    if !x.is_null() {
                        ns = Some(scalar_text(x).unwrap_or_else(|| json_dumps(x, false, false)));
                    }
                }
            }
            _ => ns = Some(scalar_text(n).unwrap_or_else(|| json_dumps(n, false, false))),
        }
    }
    let mut bare = name.clone();
    if let Some(sep) = name.find("::") {
        ns = Some(name[..sep].to_owned());
        bare = name[sep + 2..].to_owned();
    }
    if let Some(s) = ns {
        if !s.is_empty() {
            return Some(format!("{s}::{bare}"));
        }
    }
    Some(bare)
}

/// Tool schemas use exactly name, description and parameters; unrelated
/// function keys are not prompt text.
///
/// Upstream: `template.zig:219  fn toolFunction`.
fn tool_function(r: &mut R<'_>, tool: &Value) -> Result<Value, Error> {
    let Value::Object(tobj) = tool else {
        return Err(r.refuse("tools must be a list of objects".to_owned()));
    };
    let inner = tobj.get("function");
    let src = match inner {
        Some(i) if i.is_object() => i,
        _ => tool,
    };
    let outer_ns = tobj.get("namespace");
    let ns = if outer_ns.is_some_and(|n| !n.is_null()) {
        outer_ns
    } else {
        src.get("namespace")
    };
    let Some(name) = qualified_name(src, ns) else {
        return Err(r.refuse("a tool has no name".to_owned()));
    };
    let mut description = src
        .get("description")
        .cloned()
        .unwrap_or_else(|| Value::String(String::new()));
    if let Some(Value::Object(nobj)) = ns {
        if let Some(d) = nobj.get("description") {
            if truthy(d) {
                let prefix = scalar_text(d).unwrap_or_else(|| json_dumps(d, false, false));
                let own = if truthy(&description) {
                    scalar_text(&description)
                        .unwrap_or_else(|| json_dumps(&description, false, false))
                } else {
                    String::new()
                };
                description = Value::String(format!("{prefix}\n{own}"));
            }
        }
    }
    let mut out = Map::new();
    out.insert("name".to_owned(), Value::String(name));
    out.insert("description".to_owned(), description);
    let parameters = src
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    out.insert("parameters".to_owned(), parameters);
    Ok(Value::Object(out))
}

const TOOLS_HEAD: &str = concat!(
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. ",
    "You can invoke tools by writing a \"<\u{ff5c}DSML\u{ff5c} calls>\" block like the following:\n\n",
    "<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"$TOOL_NAME\">\n",
    "<\u{ff5c}DSML\u{ff5c} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE",
    "</\u{ff5c}DSML\u{ff5c} parameter>\n...\n</\u{ff5c}DSML\u{ff5c} invoke>\n",
    "<\u{ff5c}DSML\u{ff5c} invoke name=\"$TOOL_NAME2\">\n...\n</\u{ff5c}DSML\u{ff5c} invoke>\n",
    "</\u{ff5c}DSML\u{ff5c} calls>\n\n",
    "String parameters should be specified as is and set `string=\"true\"`. ",
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n",
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside ",
    "<think>...</think> BEFORE any tool calls or final response.\n\n",
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n",
);
const TOOLS_TAIL: &str =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

fn render_tools(r: &mut R<'_>, tools: &[Value]) -> Result<(), Error> {
    r.put(TOOLS_HEAD);
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            r.put("\n");
        }
        let f = tool_function(r, t)?;
        r.dumps(&f);
    }
    r.put(TOOLS_TAIL);
    Ok(())
}

/// Tool-call arguments: a dict as given; a JSON string (even double-encoded)
/// read; else `{"arguments": raw}`.
///
/// Upstream: `template.zig:258  fn argumentsOf`.
fn arguments_of(raw: Option<&Value>) -> Map<String, Value> {
    let mut v = raw.cloned().unwrap_or(Value::Null);
    for _ in 0..2 {
        let Value::String(ref s) = v else { break };
        let trimmed = s.trim_matches(|c| {
            matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{b}' | '\u{c}')
        });
        if trimmed.is_empty() {
            v = Value::Object(Map::new());
            break;
        }
        match serde_json::from_str::<Value>(s) {
            Ok(x) => v = x,
            Err(_) => break,
        }
    }
    if let Value::Object(map) = v {
        return map;
    }
    let mut o = Map::new();
    o.insert("arguments".to_owned(), raw.cloned().unwrap_or(Value::Null));
    o
}

fn render_calls(r: &mut R<'_>, calls: &[Value]) -> Result<(), Error> {
    r.put("\n\n");
    r.put(CALLS_OPEN);
    r.put("\n");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            r.put("\n");
        }
        if !c.is_object() {
            return Err(r.refuse("tool_calls entries must be objects".to_owned()));
        }
        let f = c.get("function");
        let fnv = match f {
            Some(x) if !x.is_null() => x,
            _ => c,
        };
        if !fnv.is_object() {
            return Err(r.refuse("a tool call's function must be an object".to_owned()));
        }
        let Some(name) = qualified_name(fnv, fnv.get("namespace")) else {
            return Err(r.refuse("a tool call has no name".to_owned()));
        };
        r.put("<\u{ff5c}DSML\u{ff5c} invoke name=\"");
        r.request(&name);
        r.put("\">\n");
        let args = arguments_of(fnv.get("arguments"));
        for (j, (k, v)) in args.iter().enumerate() {
            if j > 0 {
                r.put("\n");
            }
            r.put("<\u{ff5c}DSML\u{ff5c} parameter name=\"");
            r.request(k);
            r.put(if v.is_string() {
                "\" string=\"true\">"
            } else {
                "\" string=\"false\">"
            });
            if let Value::String(s) = v {
                r.request(s);
            } else {
                r.dumps(v);
            }
            r.put("</\u{ff5c}DSML\u{ff5c} parameter>");
        }
        r.put("\n</\u{ff5c}DSML\u{ff5c} invoke>");
    }
    r.put("\n");
    r.put(CALLS_CLOSE);
    Ok(())
}

fn call_id(c: &Value) -> &str {
    let Some(obj) = c.as_object() else { return "" };
    if let Some(id) = obj.get("id") {
        if truthy(id) {
            if let Some(s) = id.as_str() {
                return s;
            }
        }
    }
    if let Some(f) = obj.get("function") {
        if let Some(fobj) = f.as_object() {
            if let Some(id) = fobj.get("id") {
                if let Some(s) = id.as_str() {
                    return s;
                }
            }
        }
    }
    ""
}

/// Roles checked, contents as text, tool results merged into user turns.
///
/// Upstream: `template.zig:312  fn messagesOf`.
fn messages_of(r: &mut R<'_>, messages: &Value, o: Options<'_>) -> Result<Vec<Msg>, Error> {
    let Value::Array(items) = messages else {
        return Err(r.refuse("messages must be a non-empty list".to_owned()));
    };
    if items.is_empty() {
        return Err(r.refuse("messages must be a non-empty list".to_owned()));
    }
    let mut list: Vec<Msg> = Vec::new();
    for (i, m) in items.iter().enumerate() {
        let some_role = m.as_object().and_then(|obj| obj.get("role"));
        let Some(rv) = some_role else {
            return Err(r.refuse(format!("messages[{i}]: an object with a role")));
        };
        let name = rv.as_str().unwrap_or("");
        let role = match name {
            "developer" | "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            "latest_reminder" => Role::LatestReminder,
            _ => {
                let shown = if rv.is_string() {
                    rv.as_str().unwrap_or("").to_owned()
                } else {
                    json_dumps(rv, false, false)
                };
                return Err(r.refuse(format!("messages[{i}]: unknown role {shown}")));
            }
        };
        let mut msg = Msg::new(role);
        match role {
            Role::Assistant => {
                msg.content = text(r, m.get("content"), "content", i, o.image)?;
                let mut rc = m.get("reasoning_content").unwrap_or(&Value::Null);
                if rc.is_null() {
                    rc = m.get("reasoning").unwrap_or(&Value::Null);
                }
                if !rc.is_null() {
                    msg.reasoning = Some(text(r, Some(rc), "reasoning_content", i, None)?.bytes);
                }
                if let Some(tc) = m.get("tool_calls") {
                    if truthy(tc) {
                        let Some(arr) = tc.as_array() else {
                            return Err(r.refuse(format!(
                                "messages[{i}].tool_calls must be a list"
                            )));
                        };
                        msg.calls = arr.clone();
                    }
                }
            }
            Role::Tool => {
                msg.content = text(r, m.get("content"), "content", i, o.image)?;
                let id = m.get("tool_call_id").unwrap_or(&Value::Null);
                msg.tool_id = if let Some(s) = id.as_str() {
                    s.to_owned()
                } else if truthy(id) {
                    json_dumps(id, false, false)
                } else {
                    String::new()
                };
            }
            _ => {
                msg.content = text(r, m.get("content"), "content", i, o.image)?;
            }
        }
        list.push(msg);
    }
    let schema: Option<Value> = o.response_format.filter(|rf| truthy(rf)).cloned();
    if !o.tools.is_empty() || schema.is_some() {
        if list[0].role != Role::System {
            list.insert(0, Msg::new(Role::System));
        }
        list[0].tools = !o.tools.is_empty();
        list[0].response_format = schema;
    }
    // tool results into user turns, ranked by the calling turn's order
    let mut merged: Vec<Msg> = Vec::new();
    let mut order: HashMap<String, usize> = HashMap::new();
    let mut order_known = false;
    for m in list {
        if m.role == Role::Assistant && !m.calls.is_empty() {
            order.clear();
            for (k, c) in m.calls.iter().enumerate() {
                if !c.is_object() {
                    return Err(r.refuse("tool_calls entries must be objects".to_owned()));
                }
                let id = call_id(c);
                if !id.is_empty() {
                    order.insert(id.to_owned(), k);
                }
            }
            order_known = !order.is_empty();
        }
        if m.role == Role::Tool || m.role == Role::User {
            let block = Block {
                tool: m.role == Role::Tool,
                text: m.content.clone(),
                rank: if m.role == Role::Tool {
                    order.get(&m.tool_id).copied().unwrap_or(0)
                } else {
                    0
                },
            };
            if let Some(last) = merged.last_mut() {
                if last.role == Role::User {
                    last.blocks.push(block);
                    continue;
                }
            }
            let mut u = Msg::new(Role::User);
            u.order_set = order_known;
            u.blocks.push(block);
            merged.push(u);
        } else {
            merged.push(m);
        }
    }
    for m in &mut merged {
        if m.role != Role::User || !m.order_set {
            continue;
        }
        let mut tools: Vec<Block> = m.blocks.iter().filter(|b| b.tool).cloned().collect();
        if tools.len() < 2 {
            continue;
        }
        tools.sort_by_key(|b| b.rank); // stable sort
        let mut k: usize = 0;
        for b in &mut m.blocks {
            if b.tool {
                *b = tools[k].clone();
                k += 1;
            }
        }
    }
    Ok(merged)
}

/// The prompt text for `messages` (a JSON array of OpenAI messages);
/// `Err(Refused)` sets `problem`.
///
/// Upstream: `template.zig:393  pub fn render`.
///
/// # Errors
/// [`Error::Refused`] for a request the template refuses.
pub fn render(messages: &Value, o: Options<'_>, problem: &mut Problem) -> Result<String, Error> {
    Ok(render_inner(messages, o, problem, false)?.text)
}

/// The same prompt with request-derived byte ranges, including tool names,
/// arguments and serialized schemas.
///
/// Upstream: `template.zig:398  pub const Rendered`.
#[derive(Clone, Debug)]
pub struct Rendered {
    pub text: String,
    pub spans: Vec<[usize; 2]>,
}

/// Upstream: `template.zig:400  pub fn renderProvenance`.
///
/// # Errors
/// [`Error::Refused`] for a request the template refuses.
pub fn render_provenance(
    messages: &Value,
    o: Options<'_>,
    problem: &mut Problem,
) -> Result<Rendered, Error> {
    render_inner(messages, o, problem, true)
}

fn render_inner(
    messages: &Value,
    o: Options<'_>,
    problem: &mut Problem,
    track: bool,
) -> Result<Rendered, Error> {
    let mut r = R {
        problem,
        out: String::new(),
        spans: Vec::new(),
        track,
    };
    if o.budget < 1 || o.budget > 100 {
        return Err(r.refuse(
            "reasoning_effort must be 1-100 or low / medium / high / max".to_owned(),
        ));
    }
    let msgs = messages_of(&mut r, messages, o)?;
    let drop = o.drop_thinking && !(!msgs.is_empty() && msgs[0].tools);
    let thinking = o.thinking;
    r.put(BOS);
    for (idx, m) in msgs.iter().enumerate() {
        if idx == 0 && (thinking || m.role == Role::System) {
            r.put(SYSTEM);
        }
        if idx == 0 && thinking {
            r.put("Reasoning Effort: ");
            r.put(&o.budget.to_string());
            r.put(" (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }
        match m.role {
            Role::System => {
                if idx > 0 {
                    r.put(SYSTEM);
                }
                r.content(&m.content);
                if m.tools {
                    r.put("\n\n");
                    render_tools(&mut r, o.tools)?;
                }
                if let Some(rf) = &m.response_format {
                    r.put("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    r.dumps(rf);
                }
            }
            Role::User => {
                r.put(USER);
                for (k, b) in m.blocks.iter().enumerate() {
                    if k > 0 {
                        r.put("\n\n");
                    }
                    if b.tool {
                        r.put("<tool_result>");
                    }
                    r.content(&b.text);
                    if b.tool {
                        r.put("</tool_result>");
                    }
                }
            }
            Role::LatestReminder => {
                r.put(REMINDER);
                r.content(&m.content);
            }
            Role::Assistant => {
                r.put(ASSISTANT);
                if thinking && !drop {
                    if let Some(reasoning) = &m.reasoning {
                        r.put(THINK_OPEN);
                        r.request(reasoning);
                    }
                }
                r.put(THINK_END);
                r.content(&m.content);
                if !m.calls.is_empty() {
                    render_calls(&mut r, &m.calls)?;
                }
                r.put(EOS);
            }
            Role::Tool => unreachable!("merged into user turns"),
        }
    }
    if o.add_generation_prompt {
        r.put(&generation_prefix(thinking));
    }
    Ok(Rendered {
        text: r.out,
        spans: r.spans,
    })
}

/// A typed deepseek image marker as plain text (never the image id).
///
/// Upstream: `template.zig:466  pub fn escapeImage`.
#[must_use]
pub fn escape_image(s: &str) -> String {
    if !s.contains(IMAGE) {
        return s.to_owned();
    }
    s.replace(IMAGE, IMAGE_ESCAPED)
}

/// What follows a prompt's last user turn.
///
/// Upstream: `template.zig:472  pub fn generationPrefix`.
#[must_use]
pub fn generation_prefix(thinking: bool) -> String {
    if thinking {
        format!("{ASSISTANT}{THINK_OPEN}")
    } else {
        format!("{ASSISTANT}{THINK_END}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Value {
        serde_json::from_str(s).expect("json")
    }

    /// Mirrors `template.zig:476`: a thinking conversation with a tool call and
    /// an out-of-order result.
    #[test]
    fn thinking_conversation_tool_call_and_out_of_order_result() {
        let msgs = parse(
            r#"[{"role":"user","content":"hi"},
 {"role":"assistant","content":null,"reasoning":"plan","tool_calls":[
   {"id":"a","type":"function","function":{"name":"f","arguments":"{\"q\": 1}"}},
   {"id":"b","type":"function","function":{"name":"g","arguments":{"s":"x"}}}]},
 {"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"}]"#,
        );
        let tools = parse(r#"[{"type":"function","function":{"name":"f","parameters":{}}}]"#);
        let mut problem = Problem::default();
        let got = render(
            &msgs,
            Options {
                tools: tools.as_array().expect("array"),
                budget: 62,
                ..Options::default()
            },
            &mut problem,
        )
        .expect("render");
        assert!(got.starts_with(&format!(
            "{BOS}{SYSTEM}Reasoning Effort: 62 (range"
        )));
        let want_tail = format!(
            "plan{THINK_END}\n\n{CALLS_OPEN}\n<{DSML} invoke name=\"f\">\n<{DSML} parameter name=\"q\" string=\"false\">1</{DSML} parameter>\n</{DSML} invoke>\n<{DSML} invoke name=\"g\">\n<{DSML} parameter name=\"s\" string=\"true\">x</{DSML} parameter>\n</{DSML} invoke>\n{CALLS_CLOSE}{EOS}{USER}<tool_result>A</tool_result>\n\n<tool_result>B</tool_result>{ASSISTANT}{THINK_OPEN}"
        );
        assert!(got.ends_with(&want_tail), "tail mismatch: {got}");
        assert_eq!(budget_of(&Value::String("medium".to_owned())), Some(75));
        assert_eq!(budget_of(&Value::String("none".to_owned())), None);
        assert_eq!(budget_of(&Value::Number(serde_json::Number::from(101))), None);
    }

    /// Mirrors `template.zig:499`: native tool listings and history use the
    /// same qualified name.
    #[test]
    fn native_tools_and_history_use_qualified_name() {
        let mut tools = parse(
            r#"[{"type":"function","namespace":{"name":"space","description":"namespace"},"function":{"name":"f","parameters":{}}}]"#,
        );
        let mut messages = parse(
            r#"[{"role":"user","content":"H"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","namespace":"space","arguments":"{}"}}]}]"#,
        );
        let mut problem = Problem::default();
        for name in ["f", "space::f"] {
            tools[0]["function"]["name"] = Value::String(name.to_owned());
            messages[1]["tool_calls"][0]["function"]["name"] = Value::String(name.to_owned());
            let out = render(
                &messages,
                Options {
                    tools: tools.as_array().expect("array"),
                    ..Options::default()
                },
                &mut problem,
            )
            .expect("render");
            assert!(out.contains("\"name\": \"space::f\""), "{out}");
            assert!(out.contains("invoke name=\"space::f\""), "{out}");
            assert!(out.contains("\"description\": \"namespace\\n\""), "{out}");
        }
    }

    /// Mirrors `template.zig:520`: tools sharing a bare name remain distinct
    /// across namespaces.
    #[test]
    fn shared_bare_name_distinct_across_namespaces() {
        let tools = parse(
            r#"[{"type":"function","namespace":{"name":"files","description":"File operations."},"function":{"name":"run","description":"Read files.","parameters":{},"strict":true,"extra":"omit"}},{"type":"function","function":{"name":"jobs::run","namespace":{"name":"jobs","description":"Job operations."},"description":"Start jobs.","parameters":{},"strict":false,"extra":"omit"}}]"#,
        );
        let messages = parse(
            r#"[{"role":"user","content":"Run both."},{"role":"assistant","tool_calls":[{"id":"f","type":"function","function":{"name":"run","namespace":"files","arguments":"{}"}},{"id":"j","type":"function","function":{"name":"jobs::run","namespace":"ignored","arguments":"{}"}}]}]"#,
        );
        let mut problem = Problem::default();
        let out = render(
            &messages,
            Options {
                tools: tools.as_array().expect("array"),
                ..Options::default()
            },
            &mut problem,
        )
        .expect("render");
        for want in [
            "\"name\": \"files::run\", \"description\": \"File operations.\\nRead files.\", \"parameters\": {}",
            "\"name\": \"jobs::run\", \"description\": \"Job operations.\\nStart jobs.\", \"parameters\": {}",
            "invoke name=\"files::run\"",
            "invoke name=\"jobs::run\"",
        ] {
            assert!(out.contains(want), "missing {want}: {out}");
        }
        for unwanted in [
            "\"strict\"",
            "\"extra\"",
            "\"namespace\"",
            "\"name\": \"run\"",
            "invoke name=\"run\"",
            "ignored::",
        ] {
            assert!(!out.contains(unwanted), "unexpected {unwanted}: {out}");
        }
    }
}
