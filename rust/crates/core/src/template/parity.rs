//! Renders a `tools/template_parity.py` corpus and writes every result for
//! the byte comparison.
//!
//! Port of `zig/src/core/template/parity.zig` (57 lines). Zig's `main` is
//! split into [`run`] (the corpus logic, testable) and [`run_files`] (the
//! argument and file I/O), which the `template-parity` binary calls.

use super::engine::{self, Diag};
use serde::Serialize;
use serde_json::Value as Json;
use std::collections::HashMap;

/// One case's outcome, in upstream's field order.
///
/// Upstream: `parity.zig:6  const Result`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Outcome {
    pub ok: bool,
    pub text: String,
    #[serde(rename = "error")]
    pub error: String,
    pub raised: bool,
}

/// Runs the corpus: every outcome and the mismatch count.
///
/// Upstream: `parity.zig:8  pub fn main` (the part after argument parsing).
pub fn run(corpus: &Json) -> Result<(Vec<Outcome>, usize), engine::Error> {
    let corpus = corpus.as_object().expect("a corpus object");
    let sources = corpus["templates"].as_object().expect("templates");
    let tables = [
        corpus["conversations"].as_array().expect("conversations"),
        corpus["tools"].as_array().expect("tools"),
        corpus["contexts"].as_array().expect("contexts"),
    ];
    let mut compiled: HashMap<String, engine::Compiled> = HashMap::new();
    let mut compile_errors: HashMap<String, String> = HashMap::new();
    for (id, source) in sources {
        let source = source.as_str().expect("a template string");
        let mut diag = Diag::default();
        match engine::compile(source.as_bytes(), Some(&mut diag)) {
            Ok(t) => {
                compiled.insert(id.clone(), t);
            }
            Err(_) => {
                compile_errors.insert(id.clone(), diag.msg);
            }
        }
    }
    let cases = corpus["cases"].as_array().expect("cases");
    let mut results = Vec::with_capacity(cases.len());
    let mut mismatches: usize = 0;
    for case in cases {
        let c = case.as_object().expect("a case object");
        let id = c["t"].as_str().expect("the template id");
        let mut r = Outcome::default();
        if let Some(msg) = compile_errors.get(id) {
            r.error = msg.clone();
        } else {
            let t = compiled.get(id).expect("a compiled template");
            let messages = &tables[0][c["m"].as_u64().expect("the message index") as usize];
            let tools = match &c["tl"] {
                Json::Number(_) => {
                    tables[1][c["tl"].as_u64().expect("the tools index") as usize].clone()
                }
                _ => Json::Null,
            };
            let context = &tables[2][c["c"].as_u64().expect("the context index") as usize];
            let mut diag = Diag::default();
            match engine::render(
                t,
                messages,
                &tools,
                context,
                c["g"].as_bool().expect("the generation flag"),
                Some(&mut diag),
            ) {
                Ok(text) => {
                    r.ok = true;
                    r.text = String::from_utf8_lossy(&text).into_owned();
                }
                Err(_) => {
                    r.error = diag.msg;
                    r.raised = diag.raised;
                }
            }
        }
        let want_ok = c["ok"].as_bool().expect("ok");
        let same = if id.starts_with("unsupported-") {
            !r.ok
        } else if want_ok {
            r.ok && r.text.as_bytes() == c["text"].as_str().expect("text").as_bytes()
        } else {
            !r.ok
                && (!c["raised"].as_bool().expect("raised")
                    || (r.raised
                        && r.error.as_bytes() == c["error"].as_str().expect("error").as_bytes()))
        };
        if !same {
            mismatches += 1;
        }
        results.push(r);
    }
    Ok((results, mismatches))
}

/// Reads the corpus, runs it, writes the results and prints the mismatch
/// line.
///
/// Upstream: `parity.zig:8  pub fn main` (the I/O around [`run`]).
pub fn run_files(
    corpus_path: &str,
    results_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(corpus_path)?;
    let corpus: Json = serde_json::from_slice(&bytes)?;
    let (results, mismatches) = run(&corpus)?;
    let out = serde_json::to_vec(&results)?;
    std::fs::write(results_path, out)?;
    eprintln!("{} cases, {} mismatches", results.len(), mismatches);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream is a tool with no walk; this one pins a matching corpus, a
    /// text mismatch, an unsupported template and a raised error.
    #[test]
    fn the_corpus_is_compared() {
        let corpus = json!({
            "templates": {
                "ok": "{{ messages[0].content }}",
                "unsupported-x": "{{ 'x' | nope }}",
                "raise": "{{ raise_exception('boom') }}"
            },
            "conversations": [[{"role": "user", "content": "Hi"}]],
            "tools": [],
            "contexts": [{}],
            "cases": [
                {"t": "ok", "m": 0, "tl": null, "c": 0, "g": true, "ok": true, "text": "Hi"},
                {"t": "ok", "m": 0, "tl": null, "c": 0, "g": true, "ok": true, "text": "no"},
                {"t": "unsupported-x", "m": 0, "tl": null, "c": 0, "g": true, "ok": false, "text": ""},
                {"t": "raise", "m": 0, "tl": null, "c": 0, "g": true, "ok": false, "raised": true, "error": "boom"}
            ]
        });
        let (results, mismatches) = run(&corpus).unwrap();
        assert_eq!(results.len(), 4);
        assert!(results[0].ok);
        assert_eq!(results[0].text, "Hi");
        assert!(results[1].ok);
        assert_eq!(results[1].text, "Hi");
        assert!(!results[2].ok);
        assert!(results[2].error.contains("unsupported filter"));
        assert!(results[3].raised);
        assert_eq!(results[3].error, "boom");
        assert_eq!(mismatches, 1);
    }
}
