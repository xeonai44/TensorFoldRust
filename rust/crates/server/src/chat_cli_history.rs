//! A chat's conversation and its commands: the system prompt, the kept turns,
//! and what a typed line asks for.
//!
//! Port of `zig/src/server/chat_cli_history.zig` (132 lines).

use serde_json::{Map, Value};

/// One exchange the next request carries: the user's message and the answer.
///
/// Upstream: `chat_cli_history.zig:7  pub const Turn`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub user: String,
    pub assistant: String,
}

/// Upstream: `chat_cli_history.zig:9  pub const History`.
#[derive(Clone, Debug, Default)]
pub struct History {
    pub system: Option<String>,
    pub turns: Vec<Turn>,
}

impl History {
    pub fn new() -> History {
        History::default()
    }

    /// Forgets every turn; the system prompt stays.
    ///
    /// Upstream: `chat_cli_history.zig:19  pub fn clear`.
    pub fn clear(&mut self) {
        self.turns.clear();
    }

    /// The system prompt the next request starts with; empty text removes it.
    ///
    /// Upstream: `chat_cli_history.zig:24  pub fn setSystem`.
    pub fn set_system(&mut self, text: &str) {
        self.system = if text.is_empty() {
            None
        } else {
            Some(text.to_string())
        };
    }

    /// Keeps a copy of a finished or stopped exchange.
    ///
    /// Upstream: `chat_cli_history.zig:29  pub fn keep`.
    pub fn keep(&mut self, user: &str, assistant: &str) {
        self.turns.push(Turn {
            user: user.to_string(),
            assistant: assistant.to_string(),
        });
    }

    /// The request's messages in ``a``: the system prompt, every kept turn in order, then ``user``.
    ///
    /// Upstream: `chat_cli_history.zig:34  pub fn messages`.
    pub fn messages(&self, user: &str) -> Vec<Value> {
        let mut out: Vec<Value> = Vec::new();
        if let Some(s) = &self.system {
            out.push(message("system", s));
        }
        for t in &self.turns {
            out.push(message("user", &t.user));
            out.push(message("assistant", &t.assistant));
        }
        out.push(message("user", user));
        out
    }
}

fn message(role: &str, content: &str) -> Value {
    let mut o = Map::new();
    o.insert("role".into(), Value::String(role.into()));
    o.insert("content".into(), Value::String(content.into()));
    Value::Object(o)
}

/// Upstream: `chat_cli_history.zig:50  pub const Command`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// Text to send, trimmed.
    Say(String),
    /// A blank line.
    Empty,
    Bye,
    Clear,
    Help,
    /// ``/system``'s text; empty removes the prompt.
    System(String),
    /// A ``/word`` that names no command.
    Unknown(String),
}

/// What a typed line asks for: a command when its first character is ``/``, else a message.
///
/// Upstream: `chat_cli_history.zig:65  pub fn command`.
pub fn command(line: &str) -> Command {
    let raw = line.trim_end_matches(['\r', '\n']);
    if !raw.starts_with('/') {
        let text = raw.trim_matches([' ', '\t']);
        return if text.is_empty() {
            Command::Empty
        } else {
            Command::Say(text.to_string())
        };
    }
    let end = raw
        
        .find([' ', '\t'])
        .unwrap_or(raw.len());
    let word = &raw[..end];
    let rest = raw[end..].trim_matches([' ', '\t']);
    match word {
        "/bye" => Command::Bye,
        "/clear" => Command::Clear,
        "/help" => Command::Help,
        "/system" => Command::System(rest.to_string()),
        _ => Command::Unknown(word.to_string()),
    }
}

/// ``/help``'s list.
///
/// Upstream: `chat_cli_history.zig:82  pub const help_text`.
pub const HELP_TEXT: &str = "/bye           end the chat (Ctrl-D does too)\n/clear         forget the conversation; the system prompt stays\n/system TEXT   set the system prompt; /system alone removes it\n/help          show this list\nCtrl-C stops a reply. A line that starts with a space is sent as it is, even when a / follows.\n";

#[cfg(test)]
mod tests {
    use super::*;

    fn roles(h: &History, user: &str) -> String {
        crate::json::stringify(
            &Value::Array(h.messages(user)),
            &crate::json_write::Options::default(),
        )
    }

    /// Upstream: `chat_cli_history.zig:91  test "chat CLI: a typed line is a
    /// command only when it starts with /"`.
    #[test]
    fn chat_cli_a_typed_line_is_a_command_only_when_it_starts_with_slash() {
        assert_eq!(command("  hello there \r\n"), Command::Say("hello there".into()));
        assert_eq!(command(" \t\n"), Command::Empty);
        assert_eq!(command("/bye\n"), Command::Bye);
        assert_eq!(command("/clear"), Command::Clear);
        assert_eq!(command("/help me"), Command::Help);
        assert_eq!(
            command("/system   Answer in French.  \n"),
            Command::System("Answer in French.".into())
        );
        assert_eq!(command("/system\n"), Command::System(String::new()));
        assert_eq!(command("/exit now"), Command::Unknown("/exit".into()));
        assert_eq!(command("/systemd"), Command::Unknown("/systemd".into()));
        assert_eq!(
            command(" /etc/hosts holds what?"),
            Command::Say("/etc/hosts holds what?".into())
        );
    }

    /// Upstream: `chat_cli_history.zig:105  test "chat CLI: /clear drops the
    /// turns but keeps the system prompt, and /system replaces or removes it"`.
    #[test]
    fn chat_cli_clear_drops_the_turns_but_keeps_the_system_prompt_and_system_replaces_or_removes_it() {
        let mut h = History::new();
        assert_eq!(
            roles(&h, "hi"),
            "[{\"role\": \"user\", \"content\": \"hi\"}]"
        );
        h.set_system("Be brief.");
        let mut said = String::from("one");
        h.keep(&said, "1");
        said = "x".into(); // the history holds its own copy
        assert_eq!(said, "x");
        h.keep("two", "2");
        assert_eq!(
            roles(&h, "three"),
            "[{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"one\"}, {\"role\": \"assistant\", \"content\": \"1\"}, {\"role\": \"user\", \"content\": \"two\"}, {\"role\": \"assistant\", \"content\": \"2\"}, {\"role\": \"user\", \"content\": \"three\"}]"
        );
        h.clear();
        assert_eq!(
            roles(&h, "again"),
            "[{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"again\"}]"
        );
        h.set_system("Answer in French.");
        h.keep("q", "r");
        assert_eq!(
            roles(&h, "s"),
            "[{\"role\": \"system\", \"content\": \"Answer in French.\"}, {\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"content\": \"r\"}, {\"role\": \"user\", \"content\": \"s\"}]"
        );
        h.set_system("");
        assert_eq!(
            roles(&h, "s"),
            "[{\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"content\": \"r\"}, {\"role\": \"user\", \"content\": \"s\"}]"
        );
    }
}
