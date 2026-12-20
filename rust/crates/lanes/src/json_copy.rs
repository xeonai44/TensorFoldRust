//! Lazy JSON-escaped prompt shadow index for SuffixLookup, recovering copies
//! split by JSON escaping.
//!
//! Port of `zig/src/core/lanes/json_copy.zig` (189 lines).

use std::collections::HashMap;

use crate::proposer::{MAX_NGRAM, TextCodec};

/// The most prompt tokens the shadow index reads (json_copy.zig:6).
const MAX_PROMPT_TOKENS: usize = 16384;

type Key = [u32; MAX_NGRAM];

/// A shadow match: the copied length and the index its copy starts at
/// (json_copy.zig:8 Match).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    pub len: i64,
    pub end: usize,
}

/// The escaped prompt's n-gram index, built on the first JSON cue
/// (json_copy.zig:13 JsonCopy).
#[derive(Default)]
pub struct JsonCopy {
    pub tokens: Vec<u32>,
    index: HashMap<Key, Vec<u32>>,
    recent: Vec<i64>,
    silent_for: i64,
    pub built: bool,
    cue_scanned: usize,
    prev_backslash: bool,
}

impl JsonCopy {
    /// An empty shadow index (json_copy.zig:25 init).
    #[must_use]
    pub fn new() -> JsonCopy {
        JsonCopy::default()
    }

    /// One round's outcome: a window of zero-acceptance rounds silences the
    /// shadow for `silence_rounds` asks (json_copy.zig:38).
    pub fn observe(&mut self, proposed: i64, accepted: i64, window: usize, silence_rounds: i64) {
        if proposed <= 0 {
            return;
        }
        self.recent.push(accepted);
        if self.recent.len() > window {
            let drop = self.recent.len() - window;
            self.recent.copy_within(drop.., 0);
            self.recent.truncate(window);
        }
        if self.recent.len() >= window && self.recent.iter().max() == Some(&0) {
            self.silent_for = silence_rounds;
            self.recent.clear();
        }
    }

    /// Whether newly generated tokens past `prompt_len` hold a literal JSON
    /// escape (`\n` or `\"`), scanned incrementally
    /// (json_copy.zig:51 checkCue).
    pub fn check_cue(
        &mut self,
        codec: TextCodec,
        history: &[u32],
        tail: &[u32],
        prompt_len: usize,
    ) -> bool {
        if prompt_len == 0 || history.len() + tail.len() <= prompt_len {
            return false;
        }
        let start = prompt_len.max(self.cue_scanned);
        if let Some(piece) = codec.piece {
            if start < history.len() {
                self.cue_scanned = history.len();
                for id in &history[start..] {
                    let Some(bytes) = piece(codec.ctx, *id) else {
                        self.prev_backslash = false;
                        continue;
                    };
                    if scan_escapes(bytes, &mut self.prev_backslash) {
                        return true;
                    }
                }
            }
            if !tail.is_empty() {
                let tail_start = prompt_len.saturating_sub(history.len());
                let mut carried = self.prev_backslash;
                for id in &tail[tail_start..] {
                    let Some(bytes) = piece(codec.ctx, *id) else {
                        carried = false;
                        continue;
                    };
                    if scan_escapes(bytes, &mut carried) {
                        return true;
                    }
                }
            }
            return false;
        }
        if start < history.len() {
            self.cue_scanned = history.len();
            let Ok(decoded) = (codec.decode)(codec.ctx, &history[start..]) else {
                return false;
            };
            if scan_escapes(&decoded, &mut self.prev_backslash) {
                return true;
            }
        }
        if !tail.is_empty() {
            let tail_start = prompt_len.saturating_sub(history.len());
            let Ok(decoded) = (codec.decode)(codec.ctx, &tail[tail_start..]) else {
                return false;
            };
            let mut carried = self.prev_backslash;
            if scan_escapes(&decoded, &mut carried) {
                return true;
            }
        }
        false
    }

    /// The escaped prompt indexed by n-gram, its ids the shadow's own
    /// (json_copy.zig:94 build).
    pub fn build(&mut self, codec: TextCodec, prompt_src: &[u32], ngram: usize) {
        self.built = true;
        if prompt_src.len() < ngram + 1 {
            return;
        }
        let slice = if prompt_src.len() > MAX_PROMPT_TOKENS {
            &prompt_src[prompt_src.len() - MAX_PROMPT_TOKENS..]
        } else {
            prompt_src
        };
        let Ok(decoded) = (codec.decode)(codec.ctx, slice) else {
            return;
        };
        let escaped = json_escape(&decoded);
        if escaped.len() == decoded.len() {
            return;
        }
        let Ok(ids) = (codec.encode)(codec.ctx, &escaped) else {
            return;
        };
        if ids.len() < ngram + 1 {
            return;
        }
        self.tokens = ids;
        for pos in ngram - 1..self.tokens.len() {
            let mut k = [u32::MAX; MAX_NGRAM];
            k[..ngram].copy_from_slice(&self.tokens[pos + 1 - ngram..=pos]);
            self.index.entry(k).or_default().push(pos as u32);
        }
    }

    /// The longest earlier copy of the context's last n-gram
    /// (json_copy.zig:122 match).
    pub fn find(
        &mut self,
        history: &[u32],
        tail: &[u32],
        ngram: usize,
        min_match: i64,
        max_extension: i64,
    ) -> Match {
        if self.silent_for > 0 {
            self.silent_for -= 1;
            return Match::default();
        }
        if self.tokens.len() < ngram + 1 {
            return Match::default();
        }
        let total = history.len() + tail.len();
        if total < ngram {
            return Match::default();
        }
        let mut k = [u32::MAX; MAX_NGRAM];
        for (idx, at) in k[..ngram].iter_mut().enumerate() {
            *at = joined(history, tail, total - ngram + idx);
        }
        let Some(positions) = self.index.get(&k) else {
            return Match::default();
        };
        let mut best_end: usize = 0;
        let mut best_len: i64 = 0;
        for pos in positions.iter().rev() {
            let end: usize = *pos as usize + 1;
            if end >= self.tokens.len() {
                continue;
            }
            let mut length: i64 = 0;
            while length < max_extension
                && (length as usize) < end
                && (length as usize) < total
                && self.tokens[end - 1 - length as usize]
                    == joined(history, tail, total - 1 - length as usize)
            {
                length += 1;
            }
            if length > best_len {
                best_len = length;
                best_end = end;
                if length >= max_extension {
                    break;
                }
            }
        }
        if best_len < min_match {
            return Match::default();
        }
        Match {
            len: best_len,
            end: best_end,
        }
    }
}

/// The token at `i` of two windows back to back (json_copy.zig:156).
fn joined(history: &[u32], tail: &[u32], i: usize) -> u32 {
    if i < history.len() {
        history[i]
    } else {
        tail[i - history.len()]
    }
}

/// Whether the bytes hold an escaped newline or quote, a backslash carrying
/// across calls (json_copy.zig:161).
fn scan_escapes(bytes: &[u8], prev_bs: &mut bool) -> bool {
    for c in bytes {
        if *prev_bs {
            if *c == b'n' || *c == b'"' {
                return true;
            }
            *prev_bs = *c == b'\\';
            continue;
        }
        *prev_bs = *c == b'\\';
    }
    false
}

/// JSON string escaping for quotes, backslashes, newlines, carriage returns
/// and tabs (json_copy.zig:174).
#[must_use]
pub fn json_escape(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + input.len() / 8);
    for c in input {
        match c {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => out.push(*c),
        }
    }
    out
}
