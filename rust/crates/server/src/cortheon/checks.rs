//! Cortheon's checks before a reply ends: changed files tested before "done",
//! researched answers naming sources.
//!
//! Port of `zig/src/server/cortheon/checks.zig` (118 lines).

use super::tools;
use crate::json;
use serde_json::Value;

/// Upstream: `checks.zig:6  pub const Check`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    pub name: &'static str,
    pub note: &'static str,
}

/// Upstream: `checks.zig:8  pub const tests_note`.
pub const TESTS_NOTE: &str = "Cortheon check: files were changed after the last test or build in this task. Run the relevant test, build or program with your tools now and report what it showed. If nothing can run it, say so plainly.";
/// Upstream: `checks.zig:9  pub const sources_note`.
pub const SOURCES_NOTE: &str = "Cortheon check: end with a short Sources list of the URLs your answer relies on. Do not repeat the answer.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Edit,
    Verify,
    Other,
}

const VERIFY_NAMES: &[&str] = &["test", "check", "lint", "build", "compile", "verify"];
const EDIT_NAMES: &[&str] = &[
    "edit", "write", "patch", "apply", "replace", "create", "insert", "save", "str_replace",
    "multiedit", "delete", "rename",
];
const RUN_NAMES: &[&str] = &[
    "bash", "shell", "exec", "terminal", "run", "command", "cmd", "powershell", "sh",
];
const VERIFY_COMMANDS: &[&str] = &[
    "test", "pytest", "jest", "vitest", "mocha", "cargo ", "go build", "go run", "go vet",
    "zig build", "zig run", "npm ", "pnpm ", "yarn ", "bun ", "make", "ctest", "tsc", "mvn ",
    "gradle", "swift ", "xcodebuild", "python", "node ", "deno ", "ruff", "eslint", "mypy",
    "rspec", "dotnet ", "./",
];
const EDIT_COMMANDS: &[&str] = &[
    "sed -i", " > ", ">>", "tee ", "git apply", "patch ", "mv ", "cp ", "rm ", "cat >", "touch ",
];

fn find_ignore_case(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).find(|&i| hay[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

fn holds(text: &str, words: &[&str]) -> bool {
    words
        .iter()
        .any(|w| find_ignore_case(text.as_bytes(), w.as_bytes()).is_some())
}

fn command_text(args: &Value) -> String {
    match args {
        Value::String(s) => s.clone(),
        Value::Object(o) => {
            // the command, wherever it sits among the fields
            if let Some(c) = o.get("command").and_then(Value::as_str) {
                return c.to_string();
            }
            for v in o.values() {
                if let Some(s) = v.as_str() {
                    if holds(s, VERIFY_COMMANDS) || holds(s, EDIT_COMMANDS) {
                        return s.to_string();
                    }
                }
            }
            if let Some(first) = o.values().next() {
                if let Some(s) = first.as_str() {
                    return s.to_string();
                }
            }
            String::new()
        }
        _ => String::new(),
    }
}

/// What a harness tool call did, read from its name and, for shell tools,
/// its command.
///
/// Upstream: `checks.zig:46  fn act`.
fn act(call: &Value) -> Act {
    let name = tools::call_name(call);
    if holds(name, VERIFY_NAMES) {
        return Act::Verify;
    }
    if holds(name, EDIT_NAMES) {
        return Act::Edit;
    }
    if !holds(name, RUN_NAMES) {
        return Act::Other;
    }
    let Some(f) = json::get(call, "function") else {
        return Act::Other;
    };
    let Some(args) = json::get(f, "arguments") else {
        return Act::Other;
    };
    let text = command_text(args);
    if holds(&text, EDIT_COMMANDS) {
        return Act::Edit;
    }
    if holds(&text, VERIFY_COMMANDS) {
        return Act::Verify;
    }
    Act::Other
}

/// Whether the work since the latest user message changed a file after its
/// last test, build or run.
///
/// Upstream: `checks.zig:63  pub fn untested`.
pub fn untested(messages: &[Value]) -> bool {
    let mut start = messages.len();
    while start > 0 {
        start -= 1;
        if json::str_field(&messages[start], "role") == Some("user") {
            break;
        }
    }
    let mut last_edit: Option<usize> = None;
    let mut last_verify: Option<usize> = None;
    let mut n = 0usize;
    for m in &messages[start..] {
        let Some(calls) = json::get(m, "tool_calls") else {
            continue;
        };
        let Some(arr) = calls.as_array() else {
            continue;
        };
        for c in arr {
            n += 1;
            match act(c) {
                Act::Edit => last_edit = Some(n),
                Act::Verify => last_verify = Some(n),
                Act::Other => {}
            }
        }
    }
    let Some(e) = last_edit else {
        return false;
    };
    match last_verify {
        Some(v) => e > v,
        None => true,
    }
}

/// Whether `text` names a web source.
///
/// Upstream: `checks.zig:91  pub fn cites`.
pub fn cites(text: &str) -> bool {
    find_ignore_case(text.as_bytes(), b"http://").is_some()
        || find_ignore_case(text.as_bytes(), b"https://").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Value {
        crate::json_parse::parse_text(text.as_bytes()).unwrap()
    }

    #[test]
    fn an_edit_after_the_last_test_is_untested_a_test_after_it_settles_it() {
        // upstream checks.zig:98
        let edited = parse(
            r#"[{"role": "user", "content": "fix it"},
 {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": "{\"command\": \"pytest -q\"}"}}]},
 {"role": "tool", "content": "1 failed"},
 {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "edit", "arguments": "{\"path\": \"a.py\"}"}}]},
 {"role": "tool", "content": "ok"}]"#,
        );
        assert!(untested(edited.as_array().unwrap()));
        let tested = parse(
            r#"[{"role": "user", "content": "fix it"},
 {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "write_file", "arguments": {"path": "a.py"}}}]},
 {"role": "tool", "content": "ok"},
 {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "zig build test"}}}]},
 {"role": "tool", "content": "pass"}]"#,
        );
        assert!(!untested(tested.as_array().unwrap()));
        let read_only = parse(
            r#"[{"role": "user", "content": "explain"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {}}}]}]"#,
        );
        assert!(!untested(read_only.as_array().unwrap()));
        let shell_edit = parse(
            r#"[{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "sed -i s/a/b/ f.c"}}}]}]"#,
        );
        assert!(untested(shell_edit.as_array().unwrap()));
        let later = parse(
            r#"[{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": {"cwd": "/tmp", "command": "sed -i s/a/b/ f.c"}}}]}]"#,
        );
        assert!(untested(later.as_array().unwrap()));
        assert!(cites("see https://ziglang.org") && !cites("no links"));
    }

    #[test]
    fn a_source_written_with_a_capital_scheme_still_counts() {
        // upstream checks.zig:126
        assert!(cites("see HTTPS://ziglang.org"));
        assert!(cites("see HTTP://ziglang.org"));
        assert!(!cites("see the word https in prose"));
    }
}
