//! Conversations a lesson's questions are asked after (slide_context.zig),
//! written once and kept in the fact graph.
//!
//! Port of `zig/src/server/slide_talks.zig` (99 lines).

use serde_json::{json, Value};

/// A user's line and the model's reply to it.
/// Upstream: `slide_talks.zig:7  pub const Turn = [2][]const u8`.
pub type Turn = [String; 2];

/// A kept conversation: its name and its turns.
/// Upstream: `slide_talks.zig:10  pub const Talk`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Talk {
    pub name: String,
    pub turns: Vec<Turn>,
}

/// The conversations kept, their text held by the graph's arena.
/// Upstream: `slide_talks.zig:13  pub const Talks`.
#[derive(Default, Clone, Debug)]
pub struct Talks {
    pub list: Vec<Talk>,
}

impl Talks {
    /// Conversation `name` copied; None when none is kept
    /// (upstream `slide_talks.zig:21 find`).
    pub fn find(&self, name: &str) -> Option<Vec<Turn>> {
        self.list
            .iter()
            .find(|x| x.name == name)
            .map(|x| x.turns.clone())
    }

    /// `turns` kept as conversation `name` (upstream `slide_talks.zig:31
    /// keep`; the arena becomes owned Strings and the graph's arena holds
    /// them under its lock).
    pub fn keep(&mut self, name: &str, turns: &[Turn]) {
        self.list.push(Talk {
            name: name.to_string(),
            turns: turns.to_vec(),
        });
    }

    /// As the graph file holds them:
    /// [{"name", "turns": [[line, reply], ...]}] (upstream
    /// `slide_talks.zig:38 value`).
    pub fn value(&self) -> Value {
        let out: Vec<Value> = self
            .list
            .iter()
            .map(|x| {
                let turns: Vec<Value> = x.turns.iter().map(pair).collect();
                json!({ "name": x.name, "turns": turns })
            })
            .collect();
        Value::Array(out)
    }

    /// The graph file's `talks` (upstream `slide_talks.zig:52 read`).
    pub fn read(v: Option<&Value>) -> Talks {
        let mut out = Talks::default();
        let Some(xs) = v.and_then(Value::as_array) else {
            return out;
        };
        for x in xs {
            let Some(name) = x.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(items) = x.get("turns").and_then(Value::as_array) else {
                continue;
            };
            let mut turns = Vec::new();
            for turn in items {
                if let Some(p) = turn.as_array() {
                    if p.len() == 2 {
                        turns.push([
                            p[0].as_str().unwrap_or("").to_string(),
                            p[1].as_str().unwrap_or("").to_string(),
                        ]);
                    }
                }
            }
            out.list.push(Talk {
                name: name.to_string(),
                turns,
            });
        }
        out
    }
}

/// A line and its reply as a JSON pair (upstream `slide_talks.zig:65 pair`).
pub fn pair(turn: &Turn) -> Value {
    json!([turn[0], turn[1]])
}

#[cfg(test)]
mod tests {
    use crate::slide_graph::Graph;

    /// Mirrors `slide_talks.zig` "conversations and a fact's chain turn
    /// persist across a reopen of the graph".
    #[test]
    fn conversations_and_a_facts_chain_turn_persist_across_a_reopen() {
        let dir = std::env::temp_dir().join(format!("tf_slide_talks_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("graph.json");
        {
            let g = Graph::init(Some(path.clone()));
            let id = g.add("My cat is called Pip.", "chat", 100);
            g.mark(id, crate::slide_graph::State::Learned);
            g.chained(
                id,
                &[
                    "What is my cat called?".to_string(),
                    "Your cat is called Pip.".to_string(),
                ],
            );
            g.keep_talk(
                "check",
                &[
                    [
                        "Hi there.".to_string(),
                        "Hello! How can I help?".to_string(),
                    ],
                    [
                        "Tell me a joke.".to_string(),
                        "Why did the chicken cross the road?".to_string(),
                    ],
                ],
            );
        }
        let again = Graph::init(Some(path));
        let talk = again.talk("check").unwrap();
        assert_eq!(talk.len(), 2);
        assert_eq!(talk[1][1], "Why did the chicken cross the road?");
        assert!(again.talk("task").is_none());
        let chain = again.chains(2);
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0][1], "Your cat is called Pip.");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
