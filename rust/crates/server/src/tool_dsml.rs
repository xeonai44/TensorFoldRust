//! DeepSeek's DSML tool-call blocks, the unspaced spelling and V4.1's spaced
//! one, as calls.
//!
//! Port of `zig/src/server/tool_dsml.zig` (137 lines). The Zig allocator
//! parameters become owned strings and JSON values; the spellings are a
//! static table so a block keeps borrowing its spelling for its lifetime.

use crate::reply_text::{py_strip, CALLS};
use crate::tool_params;
use serde_json::{Map, Value};

/// A DSML block or parameter that is not well formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invalid;

/// One parsed DSML invoke: its stripped name and arguments object.
///
/// Upstream: `Call` (tool_dsml.zig:10).
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Value,
}

/// One spelling's tags: every one `<|...|>`, its separator, then its name.
///
/// Upstream: `Spelling` (tool_dsml.zig:13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spelling {
    pub open: &'static str,
    pub close: &'static str,
    pub invoke_open: &'static str,
    pub invoke_close: &'static str,
    pub param_open: &'static str,
    pub param_close: &'static str,
}

const UNSPACED_INVOKE_OPEN: &str = "<\u{ff5c}DSML\u{ff5c}invoke name=\"";
const UNSPACED_INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}invoke>";
const SPACED_INVOKE_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
const SPACED_INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
const UNSPACED_PARAM_OPEN: &str = "<\u{ff5c}DSML\u{ff5c}parameter name=\"";
const UNSPACED_PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}parameter>";
const SPACED_PARAM_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
const SPACED_PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";

/// Existing tool_calls and spaced calls, followed by the structural grammar's
/// function_calls envelope (unspaced invokes, spaced parameters).
///
/// Upstream: `spellings` (tool_dsml.zig:38) and `grammarSpelling` (:43).
pub static SPELLINGS_TABLE: [Spelling; 3] = [
    Spelling {
        open: CALLS[2].0,
        close: CALLS[2].1,
        invoke_open: UNSPACED_INVOKE_OPEN,
        invoke_close: UNSPACED_INVOKE_CLOSE,
        param_open: UNSPACED_PARAM_OPEN,
        param_close: UNSPACED_PARAM_CLOSE,
    },
    Spelling {
        open: CALLS[4].0,
        close: CALLS[4].1,
        invoke_open: SPACED_INVOKE_OPEN,
        invoke_close: SPACED_INVOKE_CLOSE,
        param_open: SPACED_PARAM_OPEN,
        param_close: SPACED_PARAM_CLOSE,
    },
    Spelling {
        open: CALLS[5].0,
        close: CALLS[5].1,
        invoke_open: UNSPACED_INVOKE_OPEN,
        invoke_close: UNSPACED_INVOKE_CLOSE,
        param_open: SPACED_PARAM_OPEN,
        param_close: SPACED_PARAM_CLOSE,
    },
];

/// The longest opener: a search resumed this far back finds one the last
/// search saw only part of.
///
/// Upstream: `open_max` (tool_dsml.zig:52).
pub fn open_max() -> usize {
    SPELLINGS_TABLE
        .iter()
        .map(|sp| sp.open.len())
        .max()
        .unwrap_or(0)
}

/// A block opener's position and its spelling.
///
/// Upstream: `Opener` (tool_dsml.zig:55).
#[derive(Clone, Copy, Debug)]
pub struct Opener {
    pub at: usize,
    pub spelling: &'static Spelling,
}

/// The first block opener of either spelling at or after `from`.
///
/// Upstream: `findOpen` (tool_dsml.zig:58).
pub fn find_open(text: &str, from: usize) -> Option<Opener> {
    if from > text.len() {
        return None;
    }
    let mut first: Option<Opener> = None;
    for sp in &SPELLINGS_TABLE {
        if let Some(rel) = text[from..].find(sp.open) {
            let at = from + rel;
            if first.is_none_or(|f| at < f.at) {
                first = Some(Opener {
                    at,
                    spelling: sp,
                });
            }
        }
    }
    first
}

/// Where the block `o` opens ends, past its own spelling's closer; None
/// while it is not closed.
///
/// Upstream: `blockEnd` (tool_dsml.zig:68).
pub fn block_end(text: &str, o: Opener) -> Option<usize> {
    let from = o.at + o.spelling.open.len();
    crate::reply_text::find_tag(text, from, o.spelling.close)
        .map(|at| at + o.spelling.close.len())
}

/// The spelling whose block opener `text` starts with.
///
/// Upstream: `openedBy` (tool_dsml.zig:73).
pub fn opened_by(text: &str) -> Option<&'static Spelling> {
    SPELLINGS_TABLE.iter().find(|sp| text.starts_with(sp.open))
}

/// A block's inside and its spelling.
///
/// Upstream: `Block`/`whole` (tool_dsml.zig:80).
#[derive(Clone, Copy, Debug)]
pub struct Block<'a> {
    pub inner: &'a str,
    pub spelling: &'static Spelling,
}

pub fn whole(payload: &str) -> Option<Block<'_>> {
    let sp = opened_by(payload)?;
    if payload.len() < sp.open.len() + sp.close.len() || !payload.ends_with(sp.close) {
        return None;
    }
    Some(Block {
        inner: &payload[sp.open.len()..payload.len() - sp.close.len()],
        spelling: sp,
    })
}

fn find(hay: &str, needle: &str, from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    hay[from..].find(needle).map(|at| at + from)
}

fn all_space(s: &str) -> bool {
    py_strip(s).is_empty()
}

/// Every invoke of a block's inside in spelling `sp`, or Err when anything in
/// it is not a well-formed invoke.
///
/// Upstream: `calls` (tool_dsml.zig:93).
pub fn calls(block: &str, sp: &Spelling) -> Result<Vec<Call>, Invalid> {
    let mut out: Vec<Call> = Vec::new();
    let mut at: usize = 0;
    let mut pos: usize = 0;
    while let Some(s) = find(block, sp.invoke_open, pos) {
        pos = s + 1;
        let name_start = s + sp.invoke_open.len();
        let Some(q) = block[name_start..].find('"').map(|n| n + name_start) else {
            continue;
        };
        if !block[q..].starts_with("\">") {
            continue;
        }
        let Some(e) = find(block, sp.invoke_close, q + 2) else {
            continue;
        };
        if !all_space(&block[at..s]) {
            return Err(Invalid);
        }
        at = e + sp.invoke_close.len();
        pos = at;
        let body = &block[q + 2..e];
        let mut arguments = Map::new();
        let mut p: usize = 0;
        let mut kept: usize = 0;
        let mut residue = String::new();
        while let Some(ps) = find(body, sp.param_open, p) {
            p = ps + 1;
            let ns = ps + sp.param_open.len();
            let Some(nq) = body[ns..].find('"').map(|n| n + ns) else {
                continue;
            };
            let flag = &body[nq..];
            let is_string = flag.starts_with("\" string=\"true\">");
            if !is_string && !flag.starts_with("\" string=\"false\">") {
                continue;
            }
            let v_start = nq
                + if is_string {
                    "\" string=\"true\">".len()
                } else {
                    "\" string=\"false\">".len()
                };
            let Some(pe) = find(body, sp.param_close, v_start) else {
                continue;
            };
            let value = &body[v_start..pe];
            residue.push_str(&body[kept..ps]);
            kept = pe + sp.param_close.len();
            p = kept;
            if is_string {
                arguments.insert(body[ns..nq].to_string(), Value::String(value.to_string()));
            } else {
                let Some(v) = parse_json_value(value) else {
                    return Err(Invalid);
                };
                if !tool_params::finite_json(value) || !tool_params::finite_decoded(&v) {
                    return Err(Invalid);
                }
                arguments.insert(body[ns..nq].to_string(), v);
            }
        }
        residue.push_str(&body[kept..]);
        if !all_space(&residue) {
            return Err(Invalid);
        }
        out.push(Call {
            name: py_strip(&block[name_start..q]).to_string(),
            arguments: Value::Object(arguments),
        });
    }
    if out.is_empty() || !all_space(&block[at..]) {
        return Err(Invalid);
    }
    Ok(out)
}

/// A typed parameter's JSON value as the server's parser reads it (Zig's
/// `json.parseText`: integer-width and overflowing-exponent edges included).
pub(crate) fn parse_json_value(text: &str) -> Option<Value> {
    crate::json_parse::parse_text(text.as_bytes()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the three spellings open and close their blocks.
    #[test]
    fn the_three_spellings_open_and_close_their_blocks() {
        assert_eq!(SPELLINGS_TABLE.len(), 3);
        assert_eq!(opened_by(CALLS[2].0).map(|s| s.open), Some(CALLS[2].0));
        assert_eq!(opened_by(CALLS[4].0).map(|s| s.close), Some(CALLS[4].1));
        assert_eq!(opened_by(CALLS[5].0).map(|s| s.open), Some(CALLS[5].0));
        let text = format!("hi {}x{} there", CALLS[2].0, CALLS[2].1);
        let o = find_open(&text, 0).unwrap();
        assert_eq!(block_end(&text, o), Some(text.len() - " there".len()));
        let payload = format!("{}{}", CALLS[2].0, CALLS[2].1);
        let block = whole(&payload).unwrap();
        assert_eq!(block.inner, "");
    }

    /// Port-added: parsed invokes require well-formed parameters and finite values.
    #[test]
    fn parsed_invokes_require_well_formed_parameters_and_offered_finite_values() {
        let sp = &SPELLINGS_TABLE[0];
        let block = format!(
            "\n{}lookup\">\n{}q\" string=\"true\">hi{}\n{}n\" string=\"false\">3{}\n{}\n",
            sp.invoke_open, sp.param_open, sp.param_close, sp.param_open, sp.param_close, sp.invoke_close
        );
        let list = calls(&block, sp).expect("one invoke");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "lookup");
        assert_eq!(list[0].arguments["q"], "hi");
        assert_eq!(list[0].arguments["n"], 3);
    }
}
