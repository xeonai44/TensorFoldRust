//! Backtracking matcher for Oniguruma (Ruby) patterns in tokenizer.json;
//! unsupported syntax is an error, never a guess.
//!
//! Port of `zig/src/core/tokenizer/regex.zig` (550 lines) and its tests
//! (`regex_test.zig`, 249 lines). The arena allocator is ordinary ownership:
//! compiled programs and classes own their `Vec`s, and a [`Matcher`] owns its
//! backtracking stack.

use super::unicode;

/// The matcher's refusals (regex.zig:5 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedRegex,
    RegexBudget,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedRegex => "UnsupportedRegex",
            Error::RegexBudget => "RegexBudget",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

/// A compiled pattern's most instructions, deepest groups and most quantifiers
/// on one element; past them it is refused.
const MAX_PROG: usize = 1 << 16;
const MAX_DEPTH: u32 = 64;
const MAX_STACKED: u32 = 8;
/// The instructions a search over a text may run: a fixed part and a part for
/// each byte, far past what a split needs.
///
/// Upstream: `regex.zig:13  pub const work_base`.
pub const WORK_BASE: u64 = 1 << 20;
/// Upstream: `regex.zig:14  pub const work_per_byte`.
pub const WORK_PER_BYTE: u64 = 1 << 11;

/// What a search over `bytes` of text may run; a pattern that needs more ends
/// the search with [`Error::RegexBudget`].
fn allowance(bytes: usize) -> u64 {
    WORK_BASE.saturating_add(WORK_PER_BYTE.saturating_mul(bytes as u64))
}

/// One bracket-class member.
///
/// Upstream: `regex.zig:20  const Item`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Range([u32; 2]),
    Cats(u32),
    NotCats(u32),
    Space(bool),
}

/// A bracket class: its members, negation and cached ASCII bitmap.
#[derive(Clone, Debug, Default)]
struct Class {
    items: Vec<Item>,
    negated: bool,
    ascii: [u64; 2],
}

impl Class {
    fn has(&self, cp: u32) -> bool {
        if cp < 128 {
            let cp_u = cp as usize;
            return (self.ascii[cp_u >> 6] >> (cp_u & 63)) & 1 != 0;
        }
        self.slow(cp)
    }

    fn slow(&self, cp: u32) -> bool {
        let cat = unicode::bit(unicode::category(cp));
        for &item in &self.items {
            let hit = match item {
                Item::Range(r) => cp >= r[0] && cp <= r[1],
                Item::Cats(m) => (m & cat) != 0,
                Item::NotCats(m) => (m & cat) == 0,
                Item::Space(positive) => unicode::is_space(cp) == positive,
            };
            if hit {
                return !self.negated;
            }
        }
        self.negated
    }
}

/// Zero-width positions in Ruby syntax: `\A` text start, `\z` text end, `$` a
/// line end, `\G` the search's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anchor {
    TextStart,
    TextEnd,
    LineEnd,
    SearchStart,
}

/// One instruction of the compiled program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Inst {
    Char(u32),
    Class(usize),
    Any,
    Split([u32; 2]),
    Jump(u32),
    /// lookahead; atomic: continue from the body's first match
    Look {
        negate: bool,
        next: u32,
        atomic: bool,
    },
    Anchor(Anchor),
    Done,
}

/// A parsed syntax node before compilation.
#[derive(Clone, Debug)]
enum Node {
    Empty,
    Char(u32),
    Class(usize),
    Any,
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
    Look {
        node: Box<Node>,
        negate: bool,
    },
    Atomic(Box<Node>),
    Anchor(Anchor),
}

impl Node {
    fn nullable(&self) -> bool {
        match self {
            Node::Empty | Node::Look { .. } | Node::Anchor(_) => true,
            Node::Char(_) | Node::Class(_) | Node::Any => false,
            Node::Concat(nodes) => nodes.iter().all(Node::nullable),
            Node::Alt(nodes) => nodes.iter().any(Node::nullable),
            Node::Repeat { node, min, .. } => *min == 0 || node.nullable(),
            Node::Atomic(inner) => inner.nullable(),
        }
    }
}

/// A compiled pattern.
///
/// Upstream: `regex.zig:82  pub const Regex`.
#[derive(Clone, Debug)]
pub struct Regex {
    prog: Vec<Inst>,
    classes: Vec<Class>,
}

impl Regex {
    /// Compiles `pattern`; unsupported syntax is refused.
    ///
    /// Upstream: `regex.zig:88  pub fn compile`.
    ///
    /// # Errors
    /// [`Error::UnsupportedRegex`] for syntax Oniguruma may support but this
    /// matcher refuses.
    pub fn compile(pattern: &str) -> Result<Regex, Error> {
        let mut p = Parser {
            src: pattern.as_bytes(),
            i: 0,
            classes: Vec::new(),
            depth: 0,
        };
        let root = p.alternation(false)?;
        if p.i != p.src.len() {
            return Err(Error::UnsupportedRegex);
        }
        let mut c = Compiler { prog: Vec::new() };
        c.emit(&root)?;
        c.add(Inst::Done)?;
        for class in &mut p.classes {
            for cp in 0..128usize {
                let hit = class.slow(cp as u32);
                if hit {
                    class.ascii[cp >> 6] |= 1u64 << (cp & 63);
                }
            }
        }
        Ok(Regex {
            prog: c.prog,
            classes: p.classes,
        })
    }

    /// Leftmost match starting at or after `from`, alternatives in priority
    /// order (Oniguruma search).
    ///
    /// Upstream: `regex.zig:103  pub fn find`.
    ///
    /// # Errors
    /// [`Error::RegexBudget`] when the search exhausts its allowance.
    pub fn find(
        &self,
        m: &mut Matcher,
        s: &[u8],
        from: usize,
    ) -> Result<Option<[usize; 2]>, Error> {
        m.left = allowance(s.len().saturating_sub(from));
        self.search(m, s, from)
    }

    fn search(
        &self,
        m: &mut Matcher,
        s: &[u8],
        from: usize,
    ) -> Result<Option<[usize; 2]>, Error> {
        m.from = from;
        let mut pos = from;
        while pos <= s.len() {
            if let Some(end) = m.run(self, s, 0, pos)? {
                return Ok(Some([pos, end]));
            }
            if pos == s.len() {
                break;
            }
            pos += unicode::decode_at(s, pos).len;
        }
        Ok(None)
    }

    /// All matches as the onig crate's find_iter yields them: an empty match
    /// right after the last one is skipped.
    ///
    /// Upstream: `regex.zig:114  pub fn findAll`.
    ///
    /// # Errors
    /// [`Error::RegexBudget`] when the search exhausts its allowance.
    pub fn find_all(
        &self,
        m: &mut Matcher,
        s: &[u8],
        out: &mut Vec<[usize; 2]>,
    ) -> Result<(), Error> {
        m.left = allowance(s.len());
        let mut at: usize = 0;
        let mut last: Option<usize> = None;
        while at <= s.len() {
            let Some(hit) = self.search(m, s, at)? else {
                break;
            };
            if hit[0] == hit[1] && last == Some(hit[1]) {
                at += if at < s.len() {
                    unicode::decode_at(s, at).len
                } else {
                    1
                };
                continue;
            }
            out.push(hit);
            at = hit[1];
            last = Some(hit[1]);
        }
        Ok(())
    }
}

/// Per-call backtracking state; a [`Regex`] is shared read-only across
/// threads.
///
/// Upstream: `regex.zig:130  pub const Matcher`.
#[derive(Clone, Debug, Default)]
pub struct Matcher {
    stack: Vec<Frame>,
    /// Instructions the search in progress may still run; `find` and
    /// `find_all` set it from the text's length.
    left: u64,
    /// Where the search in progress started, the position `\G` matches:
    /// onig's find_iter starts each at the last end.
    from: usize,
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    pc: u32,
    pos: usize,
}

impl Matcher {
    /// A matcher with no stack frames yet.
    pub fn new() -> Matcher {
        Matcher::default()
    }

    fn run(
        &mut self,
        re: &Regex,
        s: &[u8],
        pc: u32,
        pos: usize,
    ) -> Result<Option<usize>, Error> {
        let base = self.stack.len();
        let result = self.run_at(re, s, pc, pos, base);
        self.stack.truncate(base);
        result
    }

    fn run_at(
        &mut self,
        re: &Regex,
        s: &[u8],
        pc: u32,
        pos: usize,
        base: usize,
    ) -> Result<Option<usize>, Error> {
        self.stack.push(Frame { pc, pos });
        while self.stack.len() > base {
            let Frame { mut pc, mut pos } = self.stack.pop().expect("non-empty stack");
            loop {
                if self.left == 0 {
                    return Err(Error::RegexBudget);
                }
                self.left -= 1;
                match re.prog[pc as usize] {
                    Inst::Char(want) => {
                        if pos >= s.len() {
                            break;
                        }
                        let d = unicode::decode_at(s, pos);
                        if d.cp != want {
                            break;
                        }
                        pos += d.len;
                        pc += 1;
                    }
                    Inst::Class(index) => {
                        if pos >= s.len() {
                            break;
                        }
                        let d = unicode::decode_at(s, pos);
                        if !re.classes[index].has(d.cp) {
                            break;
                        }
                        pos += d.len;
                        pc += 1;
                    }
                    Inst::Any => {
                        if pos >= s.len() || s[pos] == b'\n' {
                            break;
                        }
                        pos += unicode::decode_at(s, pos).len;
                        pc += 1;
                    }
                    Inst::Split(to) => {
                        self.stack.push(Frame { pc: to[1], pos });
                        pc = to[0];
                    }
                    Inst::Jump(to) => pc = to,
                    Inst::Look {
                        negate,
                        next,
                        atomic,
                    } => {
                        let end = self.run(re, s, pc + 1, pos)?;
                        if (end.is_some()) == negate {
                            break;
                        }
                        if atomic {
                            pos = end.expect("a non-negated present look");
                        }
                        pc = next;
                    }
                    Inst::Anchor(at) => {
                        let hit = match at {
                            Anchor::TextStart => pos == 0,
                            Anchor::TextEnd => pos == s.len(),
                            Anchor::LineEnd => pos == s.len() || s[pos] == b'\n',
                            Anchor::SearchStart => pos == self.from,
                        };
                        if !hit {
                            break;
                        }
                        pc += 1;
                    }
                    Inst::Done => return Ok(Some(pos)),
                }
            }
        }
        Ok(None)
    }
}

struct Compiler {
    prog: Vec<Inst>,
}

impl Compiler {
    fn add(&mut self, inst: Inst) -> Result<u32, Error> {
        if self.prog.len() >= MAX_PROG {
            // counted repeats multiply: `(a{1000}){1000}`
            return Err(Error::UnsupportedRegex);
        }
        self.prog.push(inst);
        Ok((self.prog.len() - 1) as u32)
    }

    fn here(&self) -> u32 {
        self.prog.len() as u32
    }

    fn emit(&mut self, node: &Node) -> Result<(), Error> {
        match node {
            Node::Empty => {}
            Node::Char(cp) => {
                self.add(Inst::Char(*cp))?;
            }
            Node::Class(index) => {
                self.add(Inst::Class(*index))?;
            }
            Node::Any => {
                self.add(Inst::Any)?;
            }
            Node::Anchor(at) => {
                self.add(Inst::Anchor(*at))?;
            }
            Node::Concat(nodes) => {
                for n in nodes {
                    self.emit(n)?;
                }
            }
            Node::Alt(nodes) => {
                let mut exits: Vec<u32> = Vec::new();
                let n = nodes.len();
                for (i, node) in nodes.iter().enumerate() {
                    if i + 1 == n {
                        self.emit(node)?;
                    } else {
                        let split = self.add(Inst::Split([0, 0]))?;
                        self.emit(node)?;
                        exits.push(self.add(Inst::Jump(0))?);
                        let after = self.here();
                        self.prog[split as usize] = Inst::Split([split + 1, after]);
                    }
                }
                let end = self.here();
                for at in exits {
                    self.prog[at as usize] = Inst::Jump(end);
                }
            }
            Node::Repeat {
                node,
                min,
                max,
                greedy,
            } => {
                for _ in 0..*min {
                    self.emit(node)?;
                }
                if let Some(max) = *max {
                    let mut splits: Vec<u32> = Vec::new();
                    for _ in *min..max {
                        splits.push(self.add(Inst::Split([0, 0]))?);
                        self.emit(node)?;
                    }
                    let end = self.here();
                    for at in splits {
                        self.prog[at as usize] = Inst::Split(if *greedy {
                            [at + 1, end]
                        } else {
                            [end, at + 1]
                        });
                    }
                } else {
                    let lp = self.add(Inst::Split([0, 0]))?;
                    self.emit(node)?;
                    self.add(Inst::Jump(lp))?;
                    let end = self.here();
                    self.prog[lp as usize] = Inst::Split(if *greedy {
                        [lp + 1, end]
                    } else {
                        [end, lp + 1]
                    });
                }
            }
            Node::Look { node, negate } => {
                let at = self.add(Inst::Look {
                    negate: *negate,
                    next: 0,
                    atomic: false,
                })?;
                self.emit(node)?;
                self.add(Inst::Done)?;
                let next = self.here();
                self.prog[at as usize] = Inst::Look {
                    negate: *negate,
                    next,
                    atomic: false,
                };
            }
            Node::Atomic(inner) => {
                let at = self.add(Inst::Look {
                    negate: false,
                    next: 0,
                    atomic: false,
                })?;
                self.emit(inner)?;
                self.add(Inst::Done)?;
                let next = self.here();
                self.prog[at as usize] = Inst::Look {
                    negate: false,
                    next,
                    atomic: true,
                };
            }
        }
        Ok(())
    }
}

struct Parser<'a> {
    src: &'a [u8],
    i: usize,
    classes: Vec<Class>,
    /// Groups open around the element being read: the parser and the compiler
    /// recurse once a level.
    depth: u32,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.src.get(self.i).copied()
    }

    fn eat(&mut self, s: &str) -> bool {
        if self.src[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            true
        } else {
            false
        }
    }

    fn codepoint(&mut self) -> Result<u32, Error> {
        let step = unicode::scan(self.src, self.i);
        let cp = step.cp.ok_or(Error::UnsupportedRegex)?;
        self.i += step.len;
        Ok(cp)
    }

    fn alternation(&mut self, icase: bool) -> Result<Node, Error> {
        let mut options: Vec<Node> = Vec::new();
        options.push(self.sequence(icase)?);
        while self.eat("|") {
            options.push(self.sequence(icase)?);
        }
        if options.len() == 1 {
            Ok(options.pop().expect("one option"))
        } else {
            Ok(Node::Alt(options))
        }
    }

    fn sequence(&mut self, icase: bool) -> Result<Node, Error> {
        let mut nodes: Vec<Node> = Vec::new();
        let mut prev: Option<u32> = None;
        while let Some(c) = self.peek() {
            if c == b'|' || c == b')' {
                break;
            }
            let node = self.atom(icase)?;
            let node = if icase {
                match node {
                    Node::Char(cp) => {
                        // Oniguruma folds literal runs as strings ("ss" matches
                        // U+00DF); only single-character folds supported.
                        if let Some(p) = prev {
                            if p < 128 && cp < 128 && unicode::is_multi_fold_pair(p as u8, cp as u8) {
                                return Err(Error::UnsupportedRegex);
                            }
                        }
                        prev = Some(cp);
                        self.folded(cp)?
                    }
                    other => {
                        prev = None;
                        other
                    }
                }
            } else {
                prev = None;
                node
            };
            nodes.push(self.quantified(node)?);
        }
        match nodes.len() {
            0 => Ok(Node::Empty),
            1 => Ok(nodes.pop().expect("one node")),
            _ => Ok(Node::Concat(nodes)),
        }
    }

    fn folded(&mut self, cp: u32) -> Result<Node, Error> {
        if cp >= 128 {
            return Err(Error::UnsupportedRegex);
        }
        let mut buf = [0u32; 4];
        let variants = unicode::ascii_case_variants(cp as u8, &mut buf);
        if variants.len() == 1 {
            return Ok(Node::Char(cp));
        }
        let mut items: Vec<Item> = Vec::new();
        for &v in variants {
            items.push(Item::Range([v, v]));
        }
        Ok(self.class(items, false))
    }

    fn class(&mut self, items: Vec<Item>, negated: bool) -> Node {
        self.classes.push(Class {
            items,
            negated,
            ascii: [0, 0],
        });
        Node::Class(self.classes.len() - 1)
    }

    fn quantified(&mut self, node: Node) -> Result<Node, Error> {
        let mut result = node;
        let mut stacked: u32 = 0;
        while let Some(c) = self.peek() {
            let mut min: u32 = 0;
            let mut max: Option<u32> = None;
            match c {
                b'*' => self.i += 1,
                b'+' => {
                    self.i += 1;
                    min = 1;
                }
                b'?' => {
                    self.i += 1;
                    max = Some(1);
                }
                b'{' => {
                    let close = match self.src[self.i..].iter().position(|&b| b == b'}') {
                        Some(off) => self.i + off,
                        None => return Ok(result),
                    };
                    let body = &self.src[self.i + 1..close];
                    let comma = body.iter().position(|&b| b == b',');
                    let (lo, hi) = match comma {
                        Some(k) => (&body[..k], Some(&body[k + 1..])),
                        None => (body, None),
                    };
                    min = if lo.is_empty() {
                        0
                    } else {
                        std::str::from_utf8(lo)
                            .ok()
                            .and_then(|s| s.parse::<u32>().ok())
                            .ok_or(Error::UnsupportedRegex)?
                    };
                    max = match comma {
                        Some(k) => {
                            if k + 1 == body.len() {
                                None
                            } else {
                                Some(
                                    std::str::from_utf8(hi.expect("a comma has a tail"))
                                        .ok()
                                        .and_then(|s| s.parse::<u32>().ok())
                                        .ok_or(Error::UnsupportedRegex)?,
                                )
                            }
                        }
                        None => Some(min),
                    };
                    if (max.is_some_and(|m| m < min))
                        || max.unwrap_or(min) > 1000
                        || (lo.is_empty() && comma.is_none())
                    {
                        return Err(Error::UnsupportedRegex);
                    }
                    self.i = close + 1;
                }
                _ => return Ok(result),
            }
            let mut greedy = true;
            let mut possessive = false; // `?+`, `*+`, `++`: Ruby syntax reads `{n,m}+` as two quantifiers
            if self.eat("?") {
                greedy = false;
            } else if c != b'{' && self.eat("+") {
                possessive = true;
            }
            if max.is_none() && result.nullable() {
                return Err(Error::UnsupportedRegex);
            }
            if stacked >= MAX_STACKED {
                return Err(Error::UnsupportedRegex);
            }
            result = Node::Repeat {
                node: Box::new(result),
                min,
                max,
                greedy,
            };
            if possessive {
                result = Node::Atomic(Box::new(result));
            }
            stacked += 1;
        }
        Ok(result)
    }

    fn atom(&mut self, icase: bool) -> Result<Node, Error> {
        let c = self.peek().ok_or(Error::UnsupportedRegex)?;
        match c {
            b'(' => {
                self.i += 1;
                if self.depth >= MAX_DEPTH {
                    return Err(Error::UnsupportedRegex);
                }
                self.depth += 1;
                let out = self.paren_atom(icase);
                self.depth -= 1;
                out
            }
            b'[' => self.bracket(icase),
            b'.' => {
                self.i += 1;
                Ok(Node::Any)
            }
            b'\\' => {
                self.i += 1;
                if self.eat("A") {
                    return Ok(Node::Anchor(Anchor::TextStart));
                }
                if self.eat("z") {
                    return Ok(Node::Anchor(Anchor::TextEnd));
                }
                if self.eat("G") {
                    return Ok(Node::Anchor(Anchor::SearchStart));
                }
                let e = self.escape()?;
                if icase && !matches!(e, Escape::Char(_)) {
                    return Err(Error::UnsupportedRegex);
                }
                match e {
                    Escape::Char(cp) => Ok(Node::Char(cp)),
                    Escape::Item(item) => Ok(self.class(vec![item], false)),
                }
            }
            b'$' => {
                self.i += 1;
                Ok(Node::Anchor(Anchor::LineEnd))
            }
            b'^' | b')' | b'|' | b'*' | b'+' | b'?' | b'{' => Err(Error::UnsupportedRegex),
            _ => Ok(Node::Char(self.codepoint()?)),
        }
    }

    fn paren_atom(&mut self, icase: bool) -> Result<Node, Error> {
        let mut inner_icase = icase;
        let mut look: Option<bool> = None;
        let mut atomic = false;
        if self.eat("?:") {
        } else if self.eat("?i:") {
            inner_icase = true;
        } else if self.eat("?-i:") {
            inner_icase = false;
        } else if self.eat("?=") {
            look = Some(false);
        } else if self.eat("?!") {
            look = Some(true);
        } else if self.eat("?>") {
            atomic = true;
        } else if self.peek() == Some(b'?') {
            return Err(Error::UnsupportedRegex);
        }
        let inner = self.alternation(inner_icase)?;
        if !self.eat(")") {
            return Err(Error::UnsupportedRegex);
        }
        if look.is_some() || atomic {
            let node = Box::new(inner);
            return if atomic {
                Ok(Node::Atomic(node))
            } else {
                Ok(Node::Look {
                    node,
                    negate: look.expect("a look flag"),
                })
            };
        }
        Ok(inner)
    }

    fn escape(&mut self) -> Result<Escape, Error> {
        let c = self.peek().ok_or(Error::UnsupportedRegex)?;
        self.i += 1;
        Ok(match c {
            b't' => Escape::Char(b'\t' as u32),
            b'n' => Escape::Char(b'\n' as u32),
            b'r' => Escape::Char(b'\r' as u32),
            b'f' => Escape::Char(0x0C),
            b'v' => Escape::Char(0x0B),
            b'a' => Escape::Char(0x07),
            b'e' => Escape::Char(0x1B),
            b's' => Escape::Item(Item::Space(true)),
            b'S' => Escape::Item(Item::Space(false)),
            b'd' => Escape::Item(Item::Cats(unicode::bit(unicode::Category::Nd))),
            b'D' => Escape::Item(Item::NotCats(unicode::bit(unicode::Category::Nd))),
            b'p' | b'P' => {
                if !self.eat("{") {
                    return Err(Error::UnsupportedRegex);
                }
                let close = self.src[self.i..]
                    .iter()
                    .position(|&b| b == b'}')
                    .map(|off| self.i + off)
                    .ok_or(Error::UnsupportedRegex)?;
                let mut name = &self.src[self.i..close];
                self.i = close + 1;
                let mut negate = c == b'P';
                if name.first() == Some(&b'^') {
                    negate = !negate;
                    name = &name[1..];
                }
                let name = std::str::from_utf8(name).map_err(|_| Error::UnsupportedRegex)?;
                let m = unicode::property_mask(name).ok_or(Error::UnsupportedRegex)?;
                Escape::Item(if negate {
                    Item::NotCats(m)
                } else {
                    Item::Cats(m)
                })
            }
            b'x' => {
                let braced = self.eat("{");
                let end = if braced {
                    self.src[self.i..]
                        .iter()
                        .position(|&b| b == b'}')
                        .map(|off| self.i + off)
                        .ok_or(Error::UnsupportedRegex)?
                } else {
                    (self.i + 2).min(self.src.len())
                };
                let hex = std::str::from_utf8(&self.src[self.i..end])
                    .map_err(|_| Error::UnsupportedRegex)?;
                let cp = u32::from_str_radix(hex, 16).map_err(|_| Error::UnsupportedRegex)?;
                self.i = end + usize::from(braced);
                Escape::Char(cp)
            }
            b'u' => {
                if self.i + 4 > self.src.len() {
                    return Err(Error::UnsupportedRegex);
                }
                let hex = std::str::from_utf8(&self.src[self.i..self.i + 4])
                    .map_err(|_| Error::UnsupportedRegex)?;
                let cp = u32::from_str_radix(hex, 16).map_err(|_| Error::UnsupportedRegex)?;
                self.i += 4;
                Escape::Char(cp)
            }
            _ => {
                if c < 128 && !c.is_ascii_alphanumeric() {
                    Escape::Char(u32::from(c))
                } else {
                    return Err(Error::UnsupportedRegex);
                }
            }
        })
    }

    fn bracket(&mut self, icase: bool) -> Result<Node, Error> {
        self.i += 1;
        let mut negated = false;
        if self.eat("^") {
            negated = true;
        }
        if icase && negated {
            return Err(Error::UnsupportedRegex);
        }
        let mut items: Vec<Item> = Vec::new();
        let mut first = true;
        loop {
            let b = self.peek().ok_or(Error::UnsupportedRegex)?;
            if b == b']' && !first {
                break;
            }
            if b == b'[' || b == b']' || self.src[self.i..].starts_with(b"&&") {
                return Err(Error::UnsupportedRegex);
            }
            let lo = self.member()?;
            let lo_cp = match lo {
                Escape::Item(item) => {
                    items.push(item);
                    first = false;
                    continue;
                }
                Escape::Char(cp) => cp,
            };
            if self.peek() == Some(b'-')
                && self.i + 1 < self.src.len()
                && self.src[self.i + 1] != b']'
            {
                self.i += 1;
                let hi = self.member()?;
                let hi_cp = match hi {
                    Escape::Char(cp) if cp >= lo_cp => cp,
                    _ => return Err(Error::UnsupportedRegex),
                };
                items.push(Item::Range([lo_cp, hi_cp]));
            } else {
                items.push(Item::Range([lo_cp, lo_cp]));
            }
            first = false;
        }
        self.i += 1;
        let items = if icase {
            self.folded_items(&items)?
        } else {
            items
        };
        Ok(self.class(items, negated))
    }

    /// An ASCII class under `(?i)`: each member with its case variants, as
    /// `folded` takes a literal.
    fn folded_items(&mut self, items: &[Item]) -> Result<Vec<Item>, Error> {
        let mut out: Vec<Item> = Vec::new();
        for &item in items {
            let Item::Range(r) = item else {
                return Err(Error::UnsupportedRegex);
            };
            if r[1] >= 128 {
                return Err(Error::UnsupportedRegex);
            }
            let mut cp = r[0];
            while cp <= r[1] {
                let mut buf = [0u32; 4];
                for &v in unicode::ascii_case_variants(cp as u8, &mut buf) {
                    out.push(Item::Range([v, v]));
                }
                cp += 1;
            }
        }
        Ok(out)
    }

    fn member(&mut self) -> Result<Escape, Error> {
        if self.eat("\\") {
            return self.escape();
        }
        Ok(Escape::Char(self.codepoint()?))
    }
}

enum Escape {
    Char(u32),
    Item(Item),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn split_all<'a>(re: &Regex, s: &'a str) -> Vec<&'a str> {
        let mut m = Matcher::new();
        let mut spans: Vec<[usize; 2]> = Vec::new();
        re.find_all(&mut m, s.as_bytes(), &mut spans).unwrap();
        spans.iter().map(|&[a, b]| &s[a..b]).collect()
    }

    fn expect_pieces(want: &[&str], got: &[&str]) {
        assert_eq!(want.len(), got.len(), "{got:?}");
        for (w, g) in want.iter().zip(got) {
            assert_eq!(w, g);
        }
    }

    /// Upstream: `regex_test.zig:20  test "qwen pre-tokenizer pattern splits
    /// like Oniguruma"`.
    #[test]
    fn qwen_pretokenizer_pattern_splits_like_oniguruma() {
        let pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        let re = Regex::compile(pattern).unwrap();
        let got = split_all(&re, "It'S x'\u{17F} 12 caf\u{E9}  \n\n  hi!!\r\n  ");
        let want = [
            "It",
            "'S",
            " x",
            "'\u{17F}",
            " ",
            "1",
            "2",
            " caf\u{E9}",
            "  \n\n",
            " ",
            " hi",
            "!!\r\n",
            "  ",
        ];
        expect_pieces(&want, &got);
    }

    /// Upstream: `regex_test.zig:31  test "LFM2's pre-tokenizer pattern folds
    /// its (?i:) class as the tokenizers library splits"`.
    #[test]
    fn lfm2_pretokenizer_pattern_folds_its_case_class_as_the_tokenizers_library_splits() {
        let re = Regex::compile("'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s").unwrap();
        let got = split_all(
            &re,
            "It'S x'\u{17F} we'LL they'Ve 1234 caf\u{E9}  \n\n  hi!!\r\n  ",
        );
        let want = [
            "It",
            "'S",
            " x",
            "'\u{17F}",
            " we",
            "'LL",
            " they",
            "'Ve",
            " ",
            "123",
            "4",
            " caf\u{E9}",
            "  \n\n",
            " ",
            " hi",
            "!!\r\n",
            "  ",
        ];
        expect_pieces(&want, &got);
        for bad in ["(?i:[^a])", "(?i:[\\p{L}])", "(?i:[\u{E9}])"] {
            assert_eq!(
                Regex::compile(bad).unwrap_err(),
                Error::UnsupportedRegex,
                "{bad}"
            );
        }
    }

    /// Upstream: `regex_test.zig:44  test "Ling's pre-tokenizer pattern:
    /// possessive quantifiers never give back, as the tokenizers library
    /// matches"`.
    #[test]
    fn ling_pretokenizer_pattern_possessive_quantifiers_never_give_back_as_the_tokenizers_library_matches() {
        let ling = "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";
        let re = Regex::compile(ling).unwrap();
        let got = split_all(
            &re,
            "It'S x'\u{17F} we'LL they'Ve 1234 caf\u{E9}  \n\n  hi!!\r\n  ",
        );
        let want = [
            "It",
            "'S",
            " x",
            "'\u{17F}",
            " we",
            "'LL",
            " they",
            "'Ve",
            " ",
            "1",
            "2",
            "3",
            "4",
            " caf\u{E9}",
            "  \n\n",
            " ",
            " hi",
            "!!\r\n",
            "  ",
        ];
        expect_pieces(&want, &got);
        // where giving back would match more: what the tokenizers library's
        // Oniguruma finds
        let cases: [(&str, &str, &[&str]); 9] = [
            ("a*+a", "aaa", &[]),
            ("[0-9]?+5", "15 5", &["15"]),
            ("b?+\\p{L}+", "bb b1", &["bb"]),
            ("(?:ab)++ab", "abab ab", &[]),
            ("(?:a++)+a", "aaa", &[]),
            // the atomic step keeps its body's first match, and only the
            // quantified element is atomic
            ("(?:a|ab)?+b", "ab", &["ab"]),
            ("a?a?+a", "aa", &["aa"]),
            // Ruby syntax reads `{n,m}+` as two quantifiers, so this one gives
            // back
            ("a{1,2}+a", "aaaa", &["aaaa"]),
            // a plain lookahead still matches empty: only the atomic step keeps
            // its match
            ("a(?=b)", "ab ab", &["a", "a"]),
        ];
        for (pattern, text, found) in cases {
            let re = Regex::compile(pattern).unwrap();
            let got = split_all(&re, text);
            expect_pieces(found, &got);
        }
        // an unbounded repeat of what can match empty is refused, possessive
        // inside or out, as `(a*)*` is
        assert_eq!(
            Regex::compile("(?:a*+)*").unwrap_err(),
            Error::UnsupportedRegex
        );
        assert_eq!(
            Regex::compile("(?:a?)++").unwrap_err(),
            Error::UnsupportedRegex
        );
    }

    /// Upstream: `regex_test.zig:86  test "counted repetition, ranges and
    /// refusals"`.
    #[test]
    fn counted_repetition_ranges_and_refusals() {
        let digits = Regex::compile("\\p{N}{1,3}").unwrap();
        let got = split_all(&digits, "a12345b6");
        assert_eq!(got.len(), 3);
        assert_eq!(got[1], "45");
        let kana = Regex::compile(
            "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}]+|[!\"#\\-./\\[\\\\\\]^_`{|}~][A-Za-z]+",
        )
        .unwrap();
        let k = split_all(&kana, "x\u{3042}\u{4e00}y-abc");
        assert_eq!(k[0], "\u{3042}\u{4e00}");
        assert_eq!(k[1], "-abc");
        for bad in [
            "\\w+",
            "(?i:ss)",
            "a(?<=b)",
            "\\bx",
            "(?i)a",
            "[a[b]]",
            "(a*)*",
            "\\p{Latin}",
        ] {
            assert_eq!(
                Regex::compile(bad).unwrap_err(),
                Error::UnsupportedRegex,
                "{bad}"
            );
        }
    }

    /// Upstream: `regex_test.zig:104  test "security: a pattern that backtracks
    /// without end stops at its text's allowance"`.
    #[test]
    fn security_a_pattern_that_backtracks_without_end_stops_at_its_texts_allowance() {
        // every way to cut a run of 64 into groups is tried before `b` is found
        // missing: 2^63 ways
        let re = Regex::compile("(?:a+)+b").unwrap();
        let run = [b'a'; 64];
        let mut m = Matcher::new();
        let mut out: Vec<[usize; 2]> = Vec::new();
        assert_eq!(
            re.find_all(&mut m, &run, &mut out),
            Err(Error::RegexBudget)
        );
        assert_eq!(re.find(&mut m, &run, 0), Err(Error::RegexBudget));
        // a text the same pattern can decide is split as before, and the next
        // search starts with its own allowance
        let got = split_all(&re, "aaab aab");
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], "aaab");
        assert_eq!(got[1], "aab");
    }

    /// Upstream: `regex_test.zig:123  test "security: a pattern nested, repeated
    /// or quantified past the compiler's limits is refused, not compiled"`.
    #[test]
    fn security_a_pattern_nested_repeated_or_quantified_past_the_compilers_limits_is_refused_not_compiled() {
        // groups: 64 deep compiles, one more does not, and 100,000 do not run
        // the parser off its stack
        for depth in [64usize, 65, 100_000] {
            let mut pattern = String::with_capacity(2 * depth + 1);
            for _ in 0..depth {
                pattern.push('(');
            }
            pattern.push('a');
            for _ in 0..depth {
                pattern.push(')');
            }
            if depth <= 64 {
                assert!(Regex::compile(&pattern).is_ok());
            } else {
                assert_eq!(
                    Regex::compile(&pattern).unwrap_err(),
                    Error::UnsupportedRegex
                );
            }
        }
        // counted repeats multiply the program: 10,000 instructions fit, a
        // billion do not
        assert!(Regex::compile("(?:a{100}){100}").is_ok());
        assert_eq!(
            Regex::compile("(?:(?:a{1000}){1000}){1000}").unwrap_err(),
            Error::UnsupportedRegex
        );
        // quantifiers on one element: eight compile, a ninth does not
        assert!(Regex::compile("a{1}{1}{1}{1}{1}{1}{1}{1}").is_ok());
        assert_eq!(
            Regex::compile("a{1}{1}{1}{1}{1}{1}{1}{1}{1}").unwrap_err(),
            Error::UnsupportedRegex
        );
    }

    /// Upstream: `regex_test.zig:145  test "the split patterns checkpoints ship
    /// use a small part of their allowance on long runs"`.
    #[test]
    fn the_split_patterns_checkpoints_ship_use_a_small_part_of_their_allowance_on_long_runs() {
        let patterns = [
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+",
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
        ];
        let units = [
            " ", "a", "7", "!", "\n", " \n", "a b ", "\u{4e2d}", "'s't", "    x", "a\u{301}", "! ",
        ];
        for pattern in patterns {
            let re = Regex::compile(pattern).unwrap();
            for unit in units {
                let len = 8192 - 8192 % unit.len();
                let text = unit.repeat(len / unit.len());
                let mut m = Matcher::new();
                let mut out: Vec<[usize; 2]> = Vec::new();
                re.find_all(&mut m, text.as_bytes(), &mut out).unwrap();
                let allowed = WORK_BASE + WORK_PER_BYTE * text.len() as u64;
                assert!((allowed - m.left) * 16 < allowed, "{pattern} on {unit:?}");
            }
        }
    }

    // ---- the upstream fixture-driven pre-tokenizer walks ----
    // Upstream uses `steps.PreTokenizer`; the port keeps the tokenizer crate
    // for production and restates only the fixture's Split/Digits pieces.

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Behavior {
        Removed,
        Isolated,
        MergedWithPrevious,
        MergedWithNext,
        Contiguous,
    }

    #[derive(Clone)]
    enum Step {
        Split {
            re: Regex,
            behavior: Behavior,
            invert: bool,
        },
        Digits {
            individual: bool,
        },
    }

    #[derive(Clone, Copy, Debug)]
    struct SplitSpan {
        start: usize,
        end: usize,
        matched: bool,
    }

    fn pattern_spans(re: &Regex, text: &str) -> Vec<SplitSpan> {
        if text.is_empty() {
            return vec![SplitSpan {
                start: 0,
                end: 0,
                matched: false,
            }];
        }
        let mut m = Matcher::new();
        let mut hits: Vec<[usize; 2]> = Vec::new();
        re.find_all(&mut m, text.as_bytes(), &mut hits).unwrap();
        let mut spans = Vec::new();
        let mut prev = 0usize;
        for hit in hits {
            if prev != hit[0] {
                spans.push(SplitSpan {
                    start: prev,
                    end: hit[0],
                    matched: false,
                });
            }
            spans.push(SplitSpan {
                start: hit[0],
                end: hit[1],
                matched: true,
            });
            prev = hit[1];
        }
        if prev != text.len() {
            spans.push(SplitSpan {
                start: prev,
                end: text.len(),
                matched: false,
            });
        }
        spans
    }

    fn parse_step(v: &Value) -> Vec<Step> {
        match v["type"].as_str().expect("a pre-tokenizer type") {
            "Sequence" => {
                let mut out = Vec::new();
                for item in v["pretokenizers"].as_array().expect("a sequence") {
                    out.extend(parse_step(item));
                }
                out
            }
            "Digits" => vec![Step::Digits {
                individual: v["individual_digits"].as_bool().unwrap_or(false),
            }],
            "Split" => {
                let pattern = v["pattern"]["Regex"].as_str().expect("a Regex pattern");
                let behavior = match v["behavior"].as_str().expect("a behavior") {
                    "Removed" => Behavior::Removed,
                    "Isolated" => Behavior::Isolated,
                    "MergedWithPrevious" => Behavior::MergedWithPrevious,
                    "MergedWithNext" => Behavior::MergedWithNext,
                    "Contiguous" => Behavior::Contiguous,
                    other => panic!("unknown Split behavior {other}"),
                };
                vec![Step::Split {
                    re: Regex::compile(pattern).expect("the fixture's regex compiles"),
                    behavior,
                    invert: v["invert"].as_bool().unwrap_or(false),
                }]
            }
            other => panic!("unsupported pre-tokenizer {other}"),
        }
    }

    fn apply_split(
        re: &Regex,
        behavior: &Behavior,
        invert: bool,
        piece: &str,
    ) -> Vec<String> {
        let mut spans = pattern_spans(re, piece);
        if invert {
            for s in &mut spans {
                s.matched = !s.matched;
            }
        }
        let mut merged: Vec<SplitSpan> = Vec::new();
        match behavior {
            Behavior::Isolated => {
                for s in spans {
                    merged.push(SplitSpan {
                        start: s.start,
                        end: s.end,
                        matched: false,
                    });
                }
            }
            Behavior::Removed => merged = spans,
            Behavior::Contiguous | Behavior::MergedWithPrevious => {
                let mut previous = false;
                for s in spans {
                    let join = if *behavior == Behavior::Contiguous {
                        s.matched == previous
                    } else {
                        s.matched && !previous
                    };
                    if join && !merged.is_empty() {
                        let last = merged.last_mut().expect("a span");
                        last.end = s.end;
                    } else {
                        merged.push(SplitSpan {
                            start: s.start,
                            end: s.end,
                            matched: false,
                        });
                    }
                    previous = s.matched;
                }
            }
            Behavior::MergedWithNext => {
                let mut previous = false;
                let mut rev: Vec<SplitSpan> = Vec::new();
                for s in spans.into_iter().rev() {
                    if s.matched && !previous && !rev.is_empty() {
                        let last = rev.last_mut().expect("a span");
                        last.start = s.start;
                    } else {
                        rev.push(SplitSpan {
                            start: s.start,
                            end: s.end,
                            matched: false,
                        });
                    }
                    previous = s.matched;
                }
                rev.reverse();
                merged = rev;
            }
        }
        let mut out = Vec::new();
        for s in merged {
            if !s.matched && s.end > s.start {
                out.push(piece[s.start..s.end].to_string());
            }
        }
        out
    }

    fn pretokenize_steps(steps: &[Step], text: &str) -> Vec<String> {
        let mut pieces = vec![text.to_string()];
        for step in steps {
            let mut next = Vec::new();
            for piece in &pieces {
                match step {
                    Step::Split {
                        re,
                        behavior,
                        invert,
                    } => {
                        next.extend(apply_split(re, behavior, *invert, piece));
                    }
                    Step::Digits { individual } => {
                        let re = Regex::compile("\\p{N}").unwrap();
                        let behavior = if *individual {
                            Behavior::Isolated
                        } else {
                            Behavior::Contiguous
                        };
                        next.extend(apply_split(&re, &behavior, false, piece));
                    }
                }
            }
            pieces = next;
        }
        pieces
    }

    fn anchors_doc() -> Value {
        serde_json::from_str(include_str!("fixtures/onig_anchors.json"))
            .expect("the anchors fixture parses")
    }

    /// Upstream: `regex_test.zig:203  test "text and line ends, the search start
    /// and atomic groups split as the tokenizers library's Oniguruma does"`.
    #[test]
    fn text_and_line_ends_the_search_start_and_atomic_groups_split_as_the_tokenizers_librarys_oniguruma_does() {
        let doc = anchors_doc();
        assert_eq!(doc["tokenizers_version"], "0.23.3");
        let anchored = doc["anchored"].as_array().unwrap();
        assert!(!anchored.is_empty());
        assert!(!doc["texts"].as_array().unwrap().is_empty());
        assert!(!doc["runs"].as_array().unwrap().is_empty());
        for c in anchored {
            let pattern = c["pattern"].as_str().unwrap();
            let text = c["text"].as_str().unwrap();
            let want: Vec<&str> = c["pieces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            let step = Step::Split {
                re: Regex::compile(pattern).unwrap(),
                behavior: Behavior::Isolated,
                invert: false,
            };
            let got = pretokenize_steps(&[step], text);
            let got_refs: Vec<&str> = got.iter().map(String::as_str).collect();
            expect_pieces(&want, &got_refs);
        }
        // a class still refuses the letters, and the anchors no checkpoint uses
        // stay refused
        for bad in [
            "[\\A]", "[\\G]", "[\\z]", "^a", "a\\Z", "(?>a", "(?<n>a)",
        ] {
            assert_eq!(
                Regex::compile(bad).unwrap_err(),
                Error::UnsupportedRegex,
                "{bad}"
            );
        }
    }

    /// Upstream: `regex_test.zig:218  test "ERNIE 5.5's pre-tokenizer cuts digit
    /// runs into 510s and then threes from the right, as the tokenizers library
    /// does"`.
    #[test]
    fn ernie_55s_pretokenizer_cuts_digit_runs_into_510s_and_then_threes_from_the_right() {
        let doc = anchors_doc();
        let steps = parse_step(&doc["ernie_pre_tokenizer"]);
        for c in doc["texts"].as_array().unwrap() {
            let text = c["text"].as_str().unwrap();
            let want: Vec<&str> = c["pieces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            let got = pretokenize_steps(&steps, text);
            let got_refs: Vec<&str> = got.iter().map(String::as_str).collect();
            expect_pieces(&want, &got_refs);
        }
        for r in doc["runs"].as_array().unwrap() {
            let digits = r["digits"].as_u64().unwrap() as usize;
            let digits = "7".repeat(digits);
            let got = pretokenize_steps(&steps, &digits);
            assert_eq!(r["pieces"].as_u64().unwrap() as usize, got.len());
            assert_eq!(r["first"].as_u64().unwrap() as usize, got[0].len());
            for g in &got[1..] {
                assert_eq!(g.len(), 3);
            }
        }
    }

    /// Upstream: `regex_test.zig:234  test "ERNIE 5.5's 510-digit pattern, whose
    /// work grows with the square of a run, splits a long run within its
    /// allowance"`.
    #[test]
    fn ernie_55s_510_digit_pattern_splits_a_long_run_within_its_allowance() {
        let re = Regex::compile("\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}")
            .unwrap();
        for n in [8192usize, 65536] {
            let text = "7".repeat(n);
            let mut m = Matcher::new();
            let mut out: Vec<[usize; 2]> = Vec::new();
            re.find_all(&mut m, text.as_bytes(), &mut out).unwrap();
            assert_eq!(n.div_ceil(510), out.len());
            let allowed = WORK_BASE + WORK_PER_BYTE * text.len() as u64;
            assert!((allowed - m.left) * 4 < allowed);
        }
    }
}
