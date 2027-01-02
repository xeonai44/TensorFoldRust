//! Linear-time Markdown inline code-span and fenced code-block scanner so
//! quoted call markup stays prose.
//!
//! Port of `zig/src/server/reply_code.zig` (315 lines).

/// What a scanned position is: ordinary text, inside a code region to skip
/// through, or waiting for more text.
///
/// Upstream: `reply_code.zig:4  pub const Status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Outside,
    Skip(usize),
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineEnd {
    Yes,
    No,
    Wait,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OpenKind {
    #[default]
    None,
    FenceLine,
    FenceBody,
    InlineSpan,
}

/// The code-span and fence scanner; feed it monotone positions.
///
/// Upstream: `reply_code.zig:12  pub const Scanner`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scanner {
    pos: usize,
    skip_end: usize,
    open_kind: OpenKind,
    open_at: usize,
    open_ch: u8,
    open_len: usize,
    open_scan: usize,
    once: u128,
    twice: u128,
    long_runs: usize,
    dead_until: usize,
    dead_runs: u128,
    dead_long: bool,
}

impl Scanner {
    /// Where a code region scanned to so far ends, so a resumed search can
    /// start there. Upstream: `reply_code.zig:12` `Scanner.skip_end`.
    pub(crate) fn skip_end(&self) -> usize {
        self.skip_end
    }

    /// Advances past an already consumed envelope so markup inside tool
    /// arguments is not scanned as Markdown.
    ///
    /// Upstream: `reply_code.zig:28  pub fn jumpTo`.
    pub fn jump_to(&mut self, pos: usize) {
        if self.pos < pos || self.open_kind != OpenKind::None {
            *self = Scanner {
                pos,
                skip_end: pos,
                ..Scanner::default()
            };
        }
    }

    /// Classifies `at` in `text` against preceding Markdown code spans and
    /// fences; monotone `at` stays O(N).
    ///
    /// Upstream: `reply_code.zig:33  pub fn check`.
    pub fn check(&mut self, text: &[u8], at: usize, finished: bool) -> Status {
        if at >= text.len() {
            return Status::Outside;
        }
        if at < self.skip_end {
            *self = Scanner::default();
        }
        if self.open_kind == OpenKind::None && at < self.pos {
            return Status::Outside;
        }
        if self.open_kind != OpenKind::None && at < self.open_at {
            return Status::Outside;
        }
        if self.open_kind != OpenKind::None {
            if let Some(st) = self.resume_open(text, at, finished) {
                return st;
            }
        }
        while self.pos <= at {
            let i = match index_of_any(&text[..at + 1], self.pos, b"`~") {
                Some(i) => i,
                None => {
                    self.pos = at + 1;
                    return Status::Outside;
                }
            };
            self.pos = i;
            let ch = text[i];
            let e = run_end(text, i, ch);
            let n = e - i;
            if ch == b'~' {
                if !at_fence_start(text, i) {
                    self.pos = e;
                    continue;
                }
                if e == text.len() && !finished && n < 3 {
                    return Status::Pending;
                }
                if n < 3 {
                    self.pos = e;
                    continue;
                }
                self.open_kind = OpenKind::FenceLine;
            } else {
                if e == text.len() && !finished {
                    return Status::Pending;
                }
                if e == text.len() {
                    self.pos = e;
                    continue;
                }
                if n >= 3 && at_fence_start(text, i) {
                    self.open_kind = OpenKind::FenceLine;
                } else {
                    if i < self.dead_until && self.is_dead(n) {
                        self.pos = e;
                        continue;
                    }
                    self.open_kind = OpenKind::InlineSpan;
                    self.once = 0;
                    self.twice = 0;
                    self.long_runs = 0;
                }
            }
            self.open_at = i;
            self.open_ch = ch;
            self.open_len = n;
            self.open_scan = e;
            if let Some(st) = self.resume_open(text, at, finished) {
                return st;
            }
        }
        Status::Outside
    }

    fn resume_open(&mut self, text: &[u8], at: usize, finished: bool) -> Option<Status> {
        if self.open_kind == OpenKind::FenceLine {
            let needles: &[u8] = if self.open_ch == b'`' { b"\n`" } else { b"\n" };
            if let Some(hit) = index_of_any(text, self.open_scan, needles) {
                if text[hit] == b'`' {
                    self.open_kind = OpenKind::InlineSpan;
                    self.open_scan = hit;
                    self.once = 0;
                    self.twice = 0;
                    self.long_runs = 0;
                } else {
                    self.open_kind = OpenKind::FenceBody;
                    self.open_scan = hit + 1;
                }
            } else {
                if finished {
                    self.open_kind = OpenKind::None;
                    self.pos = self.open_at + self.open_len;
                    return None;
                }
                self.open_scan = text.len();
                return Some(Status::Pending);
            }
        }
        if self.open_kind == OpenKind::FenceBody {
            return self.resume_fence_body(text, at, finished);
        }
        self.resume_inline(text, at, finished)
    }

    fn resume_fence_body(&mut self, text: &[u8], at: usize, finished: bool) -> Option<Status> {
        let mut line = self.open_scan;
        loop {
            self.open_scan = line;
            if line == text.len() {
                if !finished {
                    return Some(Status::Skip(text.len()));
                }
                self.open_kind = OpenKind::None;
                self.pos = text.len();
                self.skip_end = text.len();
                return Some(Status::Skip(text.len()));
            }
            let mut q = line;
            let mut sp: usize = 0;
            while sp < 4 && q < text.len() && text[q] == b' ' {
                q += 1;
                sp += 1;
            }
            if sp <= 3 && q < text.len() && text[q] == self.open_ch {
                let r = run_end(text, q, self.open_ch);
                if r - q >= self.open_len {
                    let mut k = r;
                    while k < text.len()
                        && (text[k] == b' ' || text[k] == b'\t' || text[k] == b'\r')
                    {
                        k += 1;
                    }
                    if k < text.len() && text[k] == b'\n' {
                        let end = k + 1;
                        self.open_kind = OpenKind::None;
                        self.pos = end;
                        self.skip_end = end;
                        return if at < end {
                            Some(Status::Skip(end))
                        } else {
                            None
                        };
                    }
                    if k == text.len() {
                        if !finished {
                            return Some(Status::Skip(text.len()));
                        }
                        self.open_kind = OpenKind::None;
                        self.pos = text.len();
                        self.skip_end = text.len();
                        return Some(Status::Skip(text.len()));
                    }
                }
            }
            if let Some(nl) = index_of(text, line, b'\n') {
                line = nl + 1;
                continue;
            }
            if !finished {
                return Some(Status::Skip(text.len()));
            }
            self.open_kind = OpenKind::None;
            self.pos = text.len();
            self.skip_end = text.len();
            return Some(Status::Skip(text.len()));
        }
    }

    fn resume_inline(&mut self, text: &[u8], at: usize, finished: bool) -> Option<Status> {
        let mut p = self.open_scan;
        while let Some(hit) = index_of_any(text, p, b"\n`") {
            if text[hit] == b'\n' {
                match nl_ends_paragraph(text, hit, finished) {
                    LineEnd::Yes => {
                        self.mark_dead(hit);
                        self.open_kind = OpenKind::None;
                        self.pos = self.open_at + self.open_len;
                        return None;
                    }
                    LineEnd::Wait => {
                        self.open_scan = hit;
                        return Some(Status::Pending);
                    }
                    LineEnd::No => {
                        p = hit + 1;
                        continue;
                    }
                }
            }
            let je = run_end(text, hit, b'`');
            if !finished && je == text.len() {
                self.open_scan = hit;
                return Some(Status::Pending);
            }
            let m = je - hit;
            if m == self.open_len {
                self.open_kind = OpenKind::None;
                self.pos = je;
                self.skip_end = je;
                return if at < je {
                    Some(Status::Skip(je))
                } else {
                    None
                };
            }
            self.record_run(m);
            p = je;
        }
        if finished {
            self.mark_dead(text.len());
            self.open_kind = OpenKind::None;
            self.pos = self.open_at + self.open_len;
            return None;
        }
        self.open_scan = text.len();
        Some(Status::Pending)
    }

    fn record_run(&mut self, n: usize) {
        if n < 128 {
            let bit = 1u128 << n;
            if (self.once & bit) != 0 {
                self.twice |= bit;
            }
            self.once |= bit;
        } else {
            self.long_runs = self.long_runs.saturating_add(1);
        }
    }

    fn mark_dead(&mut self, until: usize) {
        self.dead_until = until;
        self.dead_runs = !self.twice;
        self.dead_long = self.long_runs < 2;
    }

    fn is_dead(&self, n: usize) -> bool {
        if n < 128 {
            return (self.dead_runs & (1u128 << n)) != 0;
        }
        self.dead_long
    }
}

fn index_of(text: &[u8], from: usize, needle: u8) -> Option<usize> {
    text.get(from..)?
        .iter()
        .position(|&b| b == needle)
        .map(|off| from + off)
}

fn index_of_any(text: &[u8], from: usize, needles: &[u8]) -> Option<usize> {
    text.get(from..)?
        .iter()
        .position(|b| needles.contains(b))
        .map(|off| from + off)
}

fn run_end(text: &[u8], from: usize, ch: u8) -> usize {
    let mut i = from + 1;
    while i < text.len() && text[i] == ch {
        i += 1;
    }
    i
}

fn at_fence_start(text: &[u8], i: usize) -> bool {
    let mut s: usize = 0;
    while s < 4 && i > s && text[i - 1 - s] == b' ' {
        s += 1;
    }
    s <= 3 && (i == s || text[i - 1 - s] == b'\n')
}

fn nl_ends_paragraph(text: &[u8], nl: usize, finished: bool) -> LineEnd {
    let mut q = nl + 1;
    while q < text.len() && (text[q] == b' ' || text[q] == b'\t' || text[q] == b'\r') {
        q += 1;
    }
    if q == text.len() {
        return if finished { LineEnd::No } else { LineEnd::Wait };
    }
    if text[q] == b'\n' {
        return LineEnd::Yes;
    }
    let mut s = nl + 1;
    let mut sp: usize = 0;
    while sp < 4 && s < text.len() && text[s] == b' ' {
        s += 1;
        sp += 1;
    }
    if sp <= 3 && s < text.len() && (text[s] == b'`' || text[s] == b'~') {
        let ch = text[s];
        let e = run_end(text, s, ch);
        if !finished && e == text.len() && e - s < 3 {
            return LineEnd::Wait;
        }
        if e - s >= 3 {
            let mut u = e;
            while u < text.len() {
                if ch == b'`' && text[u] == b'`' {
                    return LineEnd::No;
                }
                if text[u] == b'\n' {
                    return LineEnd::Yes;
                }
                u += 1;
            }
            return if finished { LineEnd::No } else { LineEnd::Wait };
        }
    }
    LineEnd::No
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A splitmix64 stand-in for `std.Random.DefaultPrng`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    /// Mirrors reply_code.zig:270: the scanner agrees between one-pass
    /// finished and incremental streaming queries.
    #[test]
    fn the_scanner_agrees_between_one_pass_finished_and_incremental_streaming_queries() {
        let mut rng = Rng(0x5eed_c0de);
        let parts: [&[u8]; 10] = [
            b"`", b"``", b"```", b"~~~", b"<", b"x", b" ", b"\n", b"\n\n", b"a<b",
        ];
        for _ in 0..10_000 {
            let mut buf = [0u8; 96];
            let mut len: usize = 0;
            let count = (rng.next() % 18) as usize;
            for _ in 0..count {
                let p = parts[(rng.next() % parts.len() as u64) as usize];
                if len + p.len() > buf.len() {
                    break;
                }
                buf[len..][..p.len()].copy_from_slice(p);
                len += p.len();
            }
            let text = &buf[..len];
            let mut whole_sc = Scanner::default();
            let mut stream_sc = Scanner::default();
            for i in 0..text.len() {
                let ch = text[i];
                if ch == b'`' || ch == b'~' {
                    continue;
                }
                let mut resolved = false;
                let mut n = i + 1;
                while n <= text.len() {
                    let st = stream_sc.check(text, i, false);
                    if st != Status::Pending {
                        let whole = whole_sc.check(text, i, true);
                        match st {
                            Status::Outside => assert_eq!(whole, Status::Outside),
                            Status::Skip(s) => match whole {
                                Status::Skip(w) => assert!(s <= w, "{s} vs {w}"),
                                other => panic!("unexpected whole result: {other:?}"),
                            },
                            Status::Pending => unreachable!(),
                        }
                        resolved = true;
                        break;
                    }
                    n += 1;
                }
                if !resolved {
                    let st = stream_sc.check(text, i, true);
                    let whole = whole_sc.check(text, i, true);
                    assert_eq!(whole, st, "text {:?} at {i}", std::str::from_utf8(text));
                }
            }
        }
    }
}
