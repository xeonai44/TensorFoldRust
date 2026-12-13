//! Where each request message's own output starts in a render (template.zig
//! `renderMarked`), or nothing when unsure.
//!
//! Port of `zig/src/core/template/marks.zig` (91 lines). Upstream keys maps
//! by arena pointers; the port keys by address (only ever compared, never
//! dereferenced) and by the exact string bytes, which stay right when an
//! owned `Cow` is cloned.

use super::provenance::{Buffer, Str};
use super::value::Value;
use std::collections::HashMap;

/// A mark inside a capture: its offset and the message it belongs to.
///
/// Upstream: `marks.zig:6  const Mark`.
#[derive(Clone, Copy, Debug)]
struct Mark {
    at: usize,
    k: u32,
}

/// The identity of a string: upstream uses its pointer and length.
type Key = Vec<u8>;

/// The message starts recorded so far, by message order.
///
/// Upstream: `marks.zig:10  pub const Marks`.
#[derive(Debug)]
pub struct Marks {
    index: HashMap<usize, u32>,
    starts: Vec<Option<usize>>,
    root: usize,
    /// The message the current iteration set to a name or passed to a macro
    /// first.
    bound: Option<u32>,
    /// Where the current iteration writes; a bind made inside a capture is
    /// not its own.
    level: Option<usize>,
    /// Marks in captures being written.
    open: HashMap<usize, Vec<Mark>>,
    /// Marks of finished captures, by the exact string.
    held: HashMap<Key, Vec<Mark>>,
}

/// The state around an iteration.
///
/// Upstream: `marks.zig:20  pub const Saved`.
#[derive(Clone, Copy, Debug)]
pub struct Saved {
    bound: Option<u32>,
    level: Option<usize>,
}

/// A value's address, for identity only.
fn address<T>(value: &T) -> usize {
    value as *const T as usize
}

impl Marks {
    /// Indexes the render's message dicts and records where each starts.
    ///
    /// Upstream: `marks.zig:22  pub fn init`.
    pub fn init(items: &[Value<'_>], root: &Buffer) -> Marks {
        let mut index: HashMap<usize, u32> = HashMap::new();
        for item in items {
            if let Value::Dict(d) = item {
                let next = index.len() as u32;
                index.insert(address(d.as_ref()), next);
            }
        }
        let starts = vec![None; index.len()];
        Marks {
            index,
            starts,
            root: address(root),
            bound: None,
            level: None,
            open: HashMap::new(),
            held: HashMap::new(),
        }
    }

    /// Upstream: `marks.zig:30  fn of`.
    fn of(&self, item: &Value<'_>) -> Option<u32> {
        match item {
            Value::Dict(d) => self.index.get(&address(d.as_ref())).copied(),
            _ => None,
        }
    }

    /// Upstream: `marks.zig:34  pub fn bind`.
    pub fn bind(&mut self, out: &Buffer, x: &Value<'_>) {
        if self.bound.is_none() && Some(address(out)) == self.level {
            self.bound = self.of(x);
        }
    }

    /// An iteration starts writing to `out`.
    ///
    /// Upstream: `marks.zig:39  pub fn begin`.
    pub fn begin(&mut self, out: &Buffer) -> Saved {
        let saved = Saved {
            bound: self.bound,
            level: self.level,
        };
        self.bound = None;
        self.level = Some(address(out));
        saved
    }

    /// The iteration over `item` that began at byte `at` of `out` ended; one
    /// that wrote nothing marks nothing.
    ///
    /// Upstream: `marks.zig:47  pub fn end`.
    pub fn end(&mut self, saved: Saved, out: &Buffer, at: usize, item: &Value<'_>) {
        let k = if out.text.len() > at {
            self.of(item).or(self.bound)
        } else {
            None
        };
        self.bound = saved.bound;
        self.level = saved.level;
        if let Some(k) = k {
            self.mark(out, at, k);
        }
    }

    /// Upstream: `marks.zig:54  fn mark`.
    fn mark(&mut self, out: &Buffer, at: usize, k: u32) {
        if address(out) == self.root {
            let start = &mut self.starts[k as usize];
            if start.is_none() || at < start.unwrap() {
                *start = Some(at);
            }
            return;
        }
        self.open
            .entry(address(out))
            .or_default()
            .push(Mark { at, k });
    }

    /// A capture into `buf` finished as `s`: its marks travel with that exact
    /// string, and with nothing else.
    ///
    /// Upstream: `marks.zig:64  pub fn close`.
    pub fn close(&mut self, buf: &Buffer, s: &Str<'_>) {
        let Some(marks) = self.open.remove(&address(buf)) else {
            return;
        };
        self.held.insert(s.s.to_vec(), marks);
    }

    /// `s` was written to `out` at `base`; a string changed after its capture
    /// carries no marks (fail closed).
    ///
    /// Upstream: `marks.zig:71  pub fn carry`.
    pub fn carry(&mut self, out: &Buffer, s: &Str<'_>, base: usize) {
        if self.held.is_empty() {
            return;
        }
        let Some(marks) = self.held.get(s.s.as_ref()) else {
            return;
        };
        let marks = marks.clone();
        for x in marks {
            self.mark(out, base + x.at, x.k);
        }
    }

    /// `l` and `r` joined into `s` (`~` or `+`): both sides' marks travel
    /// with it.
    ///
    /// Upstream: `marks.zig:77  pub fn joined`.
    pub fn joined(&mut self, l: &Str<'_>, r: &Str<'_>, s: &Str<'_>) {
        if self.held.is_empty() {
            return;
        }
        let left = self.held.get(l.s.as_ref()).cloned().unwrap_or_default();
        let right = self.held.get(r.s.as_ref()).cloned().unwrap_or_default();
        if left.is_empty() && right.is_empty() {
            return;
        }
        let mut both = left;
        both.extend(right.into_iter().map(|x| Mark {
            at: l.s.len() + x.at,
            k: x.k,
        }));
        self.held.insert(s.s.to_vec(), both);
    }

    /// The recorded start of each message, by message order.
    pub fn starts(&self) -> &[Option<usize>] {
        &self.starts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::value::Dict;
    use std::borrow::Cow;
    use std::rc::Rc;

    fn plain(text: &[u8]) -> Str<'_> {
        Str {
            s: Cow::Borrowed(text),
            safe: false,
            spans: Vec::new(),
        }
    }

    /// Upstream has no walk; this pins a root iteration's start, a capture's
    /// carried marks and a join's offset marks.
    #[test]
    fn message_starts_follow_captures_and_joins() {
        let message = Value::Dict(Rc::new(Dict::default()));
        let mut root = Buffer::default();
        let mut m = Marks::init(std::slice::from_ref(&message), &root);

        let saved = m.begin(&root);
        m.bind(&root, &message);
        root.text.extend_from_slice(b"hello");
        m.end(saved, &root, 0, &message);
        assert_eq!(m.starts(), [Some(0)]);

        // A capture's marks travel with its exact text, not with a changed one.
        let mut buf = Buffer::default();
        let saved = m.begin(&buf);
        m.bind(&buf, &message);
        buf.text.extend_from_slice(b"inner");
        m.end(saved, &buf, 0, &message);
        let captured = Str {
            s: Cow::Borrowed(&buf.text),
            safe: false,
            spans: Vec::new(),
        };
        m.close(&buf, &captured);
        m.carry(&root, &plain(b"other"), 5);
        assert_eq!(m.starts(), [Some(0)]);
        m.carry(&root, &captured, 5);
        assert_eq!(m.starts()[0], Some(0), "the earlier start wins");

        // A join keeps both sides' marks at the joined offsets.
        let mut m = Marks::init(std::slice::from_ref(&message), &root);
        let mut buf = Buffer::default();
        let saved = m.begin(&buf);
        m.bind(&buf, &message);
        buf.text.extend_from_slice(b"l");
        m.end(saved, &buf, 0, &message);
        let l = Str {
            s: Cow::Borrowed(&buf.text),
            safe: false,
            spans: Vec::new(),
        };
        m.close(&buf, &l);
        let mut buf2 = Buffer::default();
        let saved = m.begin(&buf2);
        m.bind(&buf2, &message);
        buf2.text.extend_from_slice(b"rr");
        m.end(saved, &buf2, 0, &message);
        let r = Str {
            s: Cow::Borrowed(&buf2.text),
            safe: false,
            spans: Vec::new(),
        };
        m.close(&buf2, &r);
        let joined = plain(b"lrr");
        m.joined(&l, &r, &joined);
        root.text.extend_from_slice(b"lrr");
        m.carry(&root, &joined, 0);
        assert_eq!(m.starts(), [Some(0)]);
    }
}
