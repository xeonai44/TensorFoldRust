//! The Sliding Weights fact graph: what the learner was taught and
//! whether the weights recall it; never the weights.
//!
//! Port of `zig/src/server/slide_graph.zig` (176 lines). The JSON walks
//! ride serde_json (the port's json.zig decision — ADR-003's crate
//! forms); the arena's slices become owned Strings.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

/// The graph's states (upstream slide_graph.zig:5 State).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Queued,
    Learning,
    Learned,
    Missed,
}

impl State {
    fn as_str(self) -> &'static str {
        match self {
            State::Queued => "queued",
            State::Learning => "learning",
            State::Learned => "learned",
            State::Missed => "missed",
        }
    }

    fn from_str(s: &str) -> State {
        match s {
            "learning" => State::Learning,
            "learned" => State::Learned,
            "missed" => State::Missed,
            _ => State::Queued,
        }
    }
}

/// One taught fact (upstream slide_graph.zig:7 Fact).
#[derive(Clone, Debug)]
pub struct Fact {
    pub id: u32,
    pub text: String,
    pub source: String,
    pub at: i64,
    pub state: State,
}

/// Words of five letters or more that say nothing about a fact, so they
/// never link two facts (upstream slide_graph.zig:10 common).
const COMMON: [&str; 19] = [
    "about", "after", "again", "being", "could", "every", "other", "should", "still", "their",
    "there", "these", "those", "under", "until", "where", "which", "while", "would",
];

/// Facts in teaching order, saved to `path` after every change (None:
/// memory only); ids are never reused (upstream slide_graph.zig:15
/// Graph).
pub struct Graph {
    path: Option<PathBuf>,
    /// the facts and their writes, one lock over both (upstream's
    /// Io.Mutex held across add/mark/clear/render)
    mutex: Mutex<Inner>,
}

struct Inner {
    facts: Vec<Fact>,
    next: u32,
}

impl Graph {
    /// A graph that starts from `path`'s file when it reads, else empty
    /// (upstream slide_graph.zig:20 init — a failed load keeps the
    /// empty graph).
    pub fn init(path: Option<PathBuf>) -> Graph {
        let mut g = Graph {
            path,
            mutex: Mutex::new(Inner {
                facts: Vec::new(),
                next: 1,
            }),
        };
        let _ = g.load();
        g
    }

    /// A newly taught fact, queued; returns its id (upstream
    /// slide_graph.zig:31 add — the port's allocation failures panic
    /// rather than the upstream's 0; the OOM aborts either way).
    pub fn add(&self, text: &str, source: &str, at: i64) -> u32 {
        let mut inner = self.mutex.lock().unwrap();
        let id = inner.next;
        inner.facts.push(Fact {
            id,
            text: text.to_string(),
            source: source.to_string(),
            at,
            state: State::Queued,
        });
        inner.next += 1;
        self.save(&inner);
        id
    }

    /// (upstream slide_graph.zig:43 mark)
    pub fn mark(&self, id: u32, state: State) {
        let mut inner = self.mutex.lock().unwrap();
        for f in &mut inner.facts {
            if f.id == id {
                f.state = state;
                break;
            }
        }
        self.save(&inner);
    }

    /// Forget every fact and remove the file; the weights keep what
    /// they learned (upstream slide_graph.zig:52 clear).
    pub fn clear(&self) {
        let mut inner = self.mutex.lock().unwrap();
        inner.facts.clear();
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }

    /// {"next": N, "facts": [{"id", "text", "source", "at", "state",
    /// "links"}]}; links join facts sharing a key word (upstream
    /// slide_graph.zig:58 render).
    pub fn render(&self) -> String {
        let inner = self.mutex.lock().unwrap();
        self.document(&inner)
    }

    /// (upstream slide_graph.zig:66 document)
    fn document(&self, inner: &Inner) -> String {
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
                json!({
                    "id": f.id,
                    "text": f.text,
                    "source": f.source,
                    "at": f.at,
                    "state": f.state.as_str(),
                    "links": links,
                })
            })
            .collect();
        json!({
            "next": inner.next,
            "facts": facts,
        })
        .to_string()
    }

    /// Write the file through a renamed temporary; a failed write keeps
    /// the old file (called under the lock) (upstream slide_graph.zig
    /// :85 save).
    fn save(&self, inner: &Inner) {
        let Some(path) = &self.path else {
            return;
        };
        let body = self.document(inner);
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        if let Some(dir) = path.parent() {
            let _ = fs::create_dir_all(dir);
        }
        if fs::write(&tmp, &body).is_err() {
            return;
        }
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }

    /// (upstream slide_graph.zig:102 load — a failed read keeps the
    /// empty graph)
    fn load(&mut self) -> Result<(), Error> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let bytes = fs::read(path)?;
        let root: Value = serde_json::from_slice(&bytes).map_err(|_| Error::BadGraph)?;
        let Some(items) = root.get("facts").and_then(Value::as_array) else {
            return Err(Error::BadGraph);
        };
        let mut facts = Vec::new();
        for f in items {
            let state = f
                .get("state")
                .and_then(Value::as_str)
                .map(State::from_str)
                .unwrap_or(State::Queued);
            facts.push(Fact {
                id: int(f.get("id"))? as u32,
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
                at: int(f.get("at"))?,
                state,
            });
        }
        let next = int(root.get("next"))?;
        let inner = self.mutex.get_mut().unwrap();
        inner.facts = facts;
        inner.next = next as u32;
        Ok(())
    }
}

/// The graph's failures (upstream's error.BadGraph and the file's own).
#[derive(Debug)]
pub enum Error {
    BadGraph,
    Io(std::io::Error),
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadGraph => write!(f, "the fact graph's file is not the expected shape"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

fn int(v: Option<&Value>) -> Result<i64, Error> {
    // upstream parses the JSON int's decimal text into T
    v.and_then(Value::as_i64)
        .ok_or(Error::BadGraph)
}

/// Whether two facts share a word of five or more letters that is not on
/// the common list, ignoring case (upstream slide_graph.zig:124
/// shareWord).
/// upstream's delimiter set (slide_graph.zig:126)
const DELIMS: &[char] = &[
    ' ', '\t', '\n', '.', ',', ';', ':', '!', '?', '(', ')', '[', ']', '"', '\'',
];

fn share_word(x: &str, y: &str) -> bool {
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
    text.split(|c: char| DELIMS.contains(&c)).filter(|w| !w.is_empty())
}

fn is_common(w: &str) -> bool {
    COMMON.iter().any(|c| w.eq_ignore_ascii_case(c))
}

#[cfg(test)]
mod tests {
    use super::{Graph, State};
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
}
