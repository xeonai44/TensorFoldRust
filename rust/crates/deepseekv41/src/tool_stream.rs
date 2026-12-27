//! DeepSeek-V4.1 replies streamed: reasoning, content and DSML tool calls as
//! deltas over the growing text.
//!
//! Port of `zig/src/families/deepseek_v41/serve/tool_stream.zig` (269 lines).

use std::collections::HashSet;

use crate::tool_scan::{
    block_tag, hold, invoke_at, invoke_end, param_close, param_head_at, partial,
    search_heads, Match, ParamHead, Probe, TAG_WINDOW, THINK_END,
};
use crate::tool_types::{fragment, param_value};
use crate::tools::{split, Call, IdSource, Tools};

/// A streamed delta: reasoning, content, a call opening, or more arguments.
///
/// Upstream: `tool_stream.zig:26  pub const Delta`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// A call opens: its index among the reply's calls, id and name
    /// (arguments "").
    Call {
        index: usize,
        id: String,
        name: String,
    },
    /// More of a call's arguments.
    Arguments { index: usize, text: String },
}

/// A search for a fixed-length tag at or after `from`, resumed where it
/// stopped as the text grows.
///
/// Upstream: `tool_stream.zig:35  const Finder`.
#[derive(Clone, Copy, Debug, Default)]
struct Finder {
    from: usize,
    scanned: usize,
    found: Option<Match>,
}

impl Finder {
    fn reset(&mut self, from: usize) {
        *self = Finder {
            from,
            scanned: from,
            found: None,
        };
    }

    fn block(&mut self, text: &[u8], close: bool) -> Option<Match> {
        if let Some(m) = self.found {
            return Some(m);
        }
        let start = self.from.max(self.scanned.saturating_sub(TAG_WINDOW));
        self.found = block_tag(text, start, text.len(), close);
        self.scanned = text.len();
        self.found
    }
}

#[derive(Clone, Debug)]
struct PendingParam {
    end: usize,
    name: String,
    string: bool,
}

/// The invoke being read: its searches for its end and the next invoke, and
/// its parameters so far.
///
/// Upstream: `tool_stream.zig:51  const Open`.
struct Open {
    end: Finder,
    nxt: Finder,
    end_m: Option<Match>,
    nxt_m: Option<usize>,
    param_pos: usize,
    call: Call,
    seen: HashSet<String>,
    pending: Option<PendingParam>,
    close_scan: usize,
}

/// A streamed reply over the growing text.
///
/// Upstream: `tool_stream.zig:67  pub const Stream`.
pub struct Stream {
    thinking: bool,
    tools: Tools,
    ids: IdSource,
    sent_reasoning: usize,
    sent_content: usize,
    in_calls: bool,
    /// The reply's usable calls, as sent.
    pub calls: Vec<Call>,
    sent_args: Vec<usize>,
    sent_close: Vec<bool>,
    think_end: Option<usize>,
    think_scan: usize,
    text_blk: Finder,
    rest_at: Option<usize>,
    rest_blk: Finder,
    close_blk: Finder,
    body_at: usize,
    done: Vec<Call>,
    settled: usize,
    settled_known: usize,
    resume_at: usize,
    open: Option<Open>,
    scratch: String,
}

impl Stream {
    /// Upstream: `tool_stream.zig:88  Stream.init`.
    #[must_use]
    pub fn new(thinking: bool, tools: Tools, ids: IdSource) -> Stream {
        Stream {
            thinking,
            tools,
            ids,
            sent_reasoning: 0,
            sent_content: 0,
            in_calls: false,
            calls: Vec::new(),
            sent_args: Vec::new(),
            sent_close: Vec::new(),
            think_end: None,
            think_scan: 0,
            text_blk: Finder::default(),
            rest_at: None,
            rest_blk: Finder::default(),
            close_blk: Finder::default(),
            body_at: 0,
            done: Vec::new(),
            settled: 0,
            settled_known: 0,
            resume_at: 0,
            open: None,
            scratch: String::new(),
        }
    }

    fn find_think_end(&mut self, text: &str) -> Option<usize> {
        if let Some(e) = self.think_end {
            return Some(e);
        }
        let from = self.think_scan.saturating_sub(THINK_END.len() - 1);
        let bytes = text.as_bytes();
        let start = from.min(bytes.len());
        self.think_end = bytes[start..]
            .windows(THINK_END.len())
            .position(|w| w == THINK_END.as_bytes())
            .map(|off| start + off);
        self.think_scan = text.len();
        self.think_end
    }

    /// The deltas `text` (the whole reply so far) adds; `finished` releases
    /// held text and closes an open call.
    ///
    /// Upstream: `tool_stream.zig:101  Stream.feed`.
    pub fn feed(&mut self, text: &str, finished: bool, out: &mut Vec<Delta>) {
        let offered = self.tools.offered();
        let mut end: Option<usize> = None;
        let mut blk_all: Option<Match> = None;
        if self.thinking {
            end = self.find_think_end(text);
            blk_all = self.text_blk.block(text.as_bytes(), false);
            if end.is_none() && (blk_all.is_none() || !offered) {
                let mut h = partial(text.as_bytes(), THINK_END.as_bytes());
                if offered {
                    h = h.max(hold(text.as_bytes()));
                }
                let upto = if finished {
                    text.len()
                } else {
                    text.len() - h
                };
                if upto > self.sent_reasoning {
                    out.push(Delta::Reasoning(text[self.sent_reasoning..upto].to_owned()));
                    self.sent_reasoning = upto;
                }
                return;
            }
        }
        let sp = split(text, self.thinking, end, blk_all);
        if sp.reasoning.len() > self.sent_reasoning {
            out.push(Delta::Reasoning(
                sp.reasoning[self.sent_reasoning..].to_owned(),
            ));
            self.sent_reasoning = sp.reasoning.len();
        }
        if self.rest_at != Some(sp.rest_at) {
            self.rest_at = Some(sp.rest_at);
            self.rest_blk.reset(sp.rest_at);
        }
        let rest = &text[sp.rest_at..];
        let blk = if offered {
            self.rest_blk.block(text.as_bytes(), false)
        } else {
            None
        };
        let mut limit: usize;
        if let Some(b) = blk {
            limit = b.start - sp.rest_at;
            if rest.as_bytes()[..limit].ends_with(b"\n\n") {
                limit -= 2;
            }
        } else if finished {
            limit = rest.len();
        } else {
            limit = rest.len()
                - if offered {
                    hold(rest.as_bytes())
                } else {
                    0
                };
        }
        if limit > self.sent_content && !self.in_calls {
            out.push(Delta::Content(
                rest[self.sent_content..limit].to_owned(),
            ));
            self.sent_content = limit;
        }
        let Some(b) = blk else { return };
        if !self.in_calls {
            self.in_calls = true;
            self.body_at = b.end;
            self.resume_at = b.end;
            self.close_blk.reset(b.end);
        }
        let close = self.close_blk.block(text.as_bytes(), true);
        let to = close.map_or(text.len(), |c| c.start);
        self.read_calls(text, to);
        // calls in order (finished, then open); finished ones already sent are
        // skipped: a token costs open calls only
        while self.settled < self.done.len() {
            let idx = self.settled;
            let Some(name) = self.tools.resolve(&self.done[idx].name) else {
                self.settled += 1;
                continue;
            };
            if self.settled_known == self.calls.len() || !self.sent_close[self.settled_known] {
                break;
            }
            self.done[idx].name = name;
            self.settled_known += 1;
            self.settled += 1;
        }
        let mut k: usize = self.settled_known;
        let total = self.done.len() + usize::from(self.open.is_some());
        for j in self.settled..total {
            let (c_id, c_name, c_args, c_closed) = if j < self.done.len() {
                let c = &self.done[j];
                (c.id.clone(), c.name.clone(), c.args.clone(), c.closed)
            } else {
                let c = &self.open.as_ref().expect("total counts the open call").call;
                (c.id.clone(), c.name.clone(), c.args.clone(), c.closed)
            };
            let Some(name) = self.tools.resolve(&c_name) else {
                continue;
            };
            if j < self.done.len() {
                self.done[j].name = name.clone();
            } else {
                self.open.as_mut().expect("open").call.name = name.clone();
            }
            if k == self.calls.len() {
                self.calls.push(Call {
                    id: c_id.clone(),
                    name: name.clone(),
                    args: Vec::new(),
                    closed: false,
                });
                self.sent_args.push(0);
                self.sent_close.push(false);
                out.push(Delta::Call {
                    index: k,
                    id: c_id,
                    name,
                });
            }
            self.calls[k].args = c_args.clone();
            let start = self.sent_args[k];
            self.scratch.clear();
            for (n, arg) in c_args.iter().enumerate().skip(start) {
                fragment(&mut self.scratch, n == 0, &arg.key, &arg.value);
            }
            self.sent_args[k] = c_args.len();
            if (c_closed || finished) && !self.sent_close[k] {
                if c_args.is_empty() {
                    self.scratch.push_str("{}");
                } else {
                    self.scratch.push('}');
                }
                self.sent_close[k] = true;
                self.calls[k].closed = true;
            }
            if !self.scratch.is_empty() {
                out.push(Delta::Arguments {
                    index: k,
                    text: std::mem::take(&mut self.scratch),
                });
            }
            k += 1;
        }
    }

    /// The calls body `text[body_at..to]`, resumed: invokes whose end is fixed
    /// are read once.
    fn read_calls(&mut self, text: &str, to: usize) {
        let bytes = text.as_bytes();
        loop {
            if self.open.is_none() {
                let from = self.resume_at.min(to);
                let found = search_heads(&bytes[..to], from, invoke_at);
                let Some(m) = found.hit else {
                    self.resume_at = self.resume_at.max(found.again);
                    return;
                };
                let name = std::str::from_utf8(m.name)
                    .expect("header name slice stays UTF-8")
                    .to_owned();
                let header_end = m.m.end;
                let id = self.ids.make(self.done.len());
                let mut end = Finder::default();
                let mut nxt = Finder::default();
                end.reset(header_end);
                nxt.reset(header_end);
                self.open = Some(Open {
                    end,
                    nxt,
                    end_m: None,
                    nxt_m: None,
                    param_pos: header_end,
                    call: Call {
                        id,
                        name,
                        args: Vec::new(),
                        closed: false,
                    },
                    seen: HashSet::new(),
                    pending: None,
                    close_scan: 0,
                });
            }
            {
                let o = self.open.as_mut().expect("open set above");
                if o.end_m.is_none() {
                    let start = o.end.from.max(o.end.scanned.saturating_sub(TAG_WINDOW));
                    o.end_m = invoke_end(bytes, start, to);
                    o.end.scanned = to;
                }
                if o.nxt_m.is_none() {
                    let from = o.nxt.from.max(o.nxt.scanned).min(to);
                    let found = search_heads(&bytes[..to], from, invoke_at);
                    o.nxt_m = found.hit.map(|h| h.m.start);
                    o.nxt.scanned = found.again;
                }
            }
            let (end, nxt) = {
                let o = self.open.as_ref().expect("open");
                (o.end_m, o.nxt_m)
            };
            let stop = match (end, nxt) {
                (Some(e), None) => e.start,
                (Some(e), Some(n)) => e.start.min(n),
                (None, Some(n)) => n,
                (None, None) => to,
            };
            self.read_params(text, stop);
            let closed = {
                let o = self.open.as_mut().expect("open");
                o.call.closed = end.is_some_and(|e| stop == e.start);
                o.call.closed
            };
            if closed || nxt.is_some() {
                self.resume_at = if closed {
                    end.map_or(stop, |e| e.end)
                } else {
                    stop
                };
                let call = self.open.take().expect("open").call;
                self.done.push(call);
                continue;
            }
            return;
        }
    }

    /// The open invoke's parameters up to `stop`; a parameter whose closing
    /// tag is still missing is resumed.
    fn read_params(&mut self, text: &str, stop: usize) {
        let t = &text[..stop];
        let tb = t.as_bytes();
        loop {
            let o = self.open.as_mut().expect("open");
            if o.pending.is_none() {
                let from = o.param_pos.min(t.len());
                let found = search_heads(tb, from, param_head_at as fn(&[u8], usize) -> Probe<ParamHead<'_>>);
                match found.hit {
                    Some(h) => {
                        o.pending = Some(PendingParam {
                            end: h.end,
                            name: std::str::from_utf8(h.name)
                                .expect("parameter name slice stays UTF-8")
                                .to_owned(),
                            string: h.string,
                        });
                        o.close_scan = h.end;
                    }
                    None => {
                        o.param_pos = o.param_pos.max(found.again);
                        return;
                    }
                }
            }
            let h = o.pending.as_ref().expect("pending set above");
            let from = h.end.max(o.close_scan.saturating_sub(TAG_WINDOW));
            let Some(c) = param_close(tb, from) else {
                o.close_scan = stop;
                return;
            };
            let h = o.pending.take().expect("pending");
            o.param_pos = c.end;
            if o.seen.contains(&h.name) {
                continue;
            }
            o.seen.insert(h.name.clone());
            let raw = &t[h.end..c.start];
            let prop = self.tools.prop(&o.call.name, &h.name);
            let value = param_value(raw, h.string, prop.as_ref());
            o.call.args.push(crate::tools::Arg {
                key: h.name,
                value,
            });
        }
    }

    /// Upstream: `tool_stream.zig:265  Stream.finish`.
    pub fn finish(&mut self, text: &str, out: &mut Vec<Delta>) {
        self.feed(text, true, out);
    }
}
