//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind
//! a small proposer interface.
//!
//! Port of `zig/src/core/lanes/proposer.zig`.

use crate::Error;
use crate::json_copy::JsonCopy;
use std::collections::HashMap;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and
/// how it fared. Upstream: `proposer.zig:6  pub const Proposer` (a vtable).
///
/// The port adds `state_fields` where upstream compares the vtable pointer to
/// recognise its own SuffixLookup in the trail (trail.zig:75) — the same
/// information, as a method.
pub trait Proposer {
    /// Tokens valid until the next `propose`.
    fn propose(&mut self, context: &[u32], max_draft: i64) -> Result<&[u32], Error>;
    /// Match history followed by a drafted tail (proposer.zig:227). The
    /// default ignores the tail.
    fn propose_after(
        &mut self,
        context: &[u32],
        _tail: &[u32],
        max_draft: i64,
    ) -> Result<&[u32], Error> {
        self.propose(context, max_draft)
    }
    fn last_match(&self) -> i64;
    /// The history index the last match's continuation starts at, when the
    /// proposer reports one (proposer.zig:98).
    fn last_end(&self) -> Option<usize> {
        None
    }
    /// A priced proposer's drafts are as it gives them, no width or match gate
    /// (proposer.zig:161).
    fn priced(&self) -> bool {
        false
    }
    fn observe(&mut self, proposed: i64, accepted: i64);
    /// The trail's proposer state, when this proposer reports one.
    fn state_fields<'s>(&'s self) -> Option<Vec<(String, crate::events::Value<'s>)>> {
        None
    }
}

/// A codec's own failure.
pub type CodecError = Box<dyn std::error::Error + Send + Sync>;

/// One token's bytes from a codec.
pub type Piece = fn(*mut core::ffi::c_void, u32) -> Option<&'static [u8]>;

/// Optional text-level codec for shadow suffix copies, valid while the
/// proposer lives. Upstream: `proposer.zig:7  pub const TextCodec`.
#[derive(Clone, Copy)]
pub struct TextCodec {
    pub ctx: *mut core::ffi::c_void,
    pub decode: fn(*mut core::ffi::c_void, &[u32]) -> Result<Vec<u8>, CodecError>,
    pub encode: fn(*mut core::ffi::c_void, &[u8]) -> Result<Vec<u32>, CodecError>,
    /// One token's bytes, when the codec can give them (the static table a
    /// test hands out).
    pub piece: Option<Piece>,
}

/// Upstream: `proposer.zig:30  pub const max_ngram = 8`.
pub const MAX_NGRAM: usize = 8;

type Key = [u32; MAX_NGRAM];

/// Upstream: `proposer.zig:63  pub const Params`.
#[derive(Clone, Copy)]
pub struct Params {
    pub ngram: usize,
    pub min_match: i64,
    pub max_extension: i64,
    pub silence_rounds: i64,
    pub window: usize,
    pub confident_match: i64,
    /// The text-level codec for shadow suffix copies (proposer.zig:71).
    pub codec: Option<TextCodec>,
    /// The prompt's token count: the shadow index reads only it
    /// (proposer.zig:72).
    pub prompt_len: usize,
}

impl Default for Params {
    /// Upstream's field defaults (proposer.zig:64-74).
    fn default() -> Self {
        Params {
            ngram: 3,
            min_match: 6,
            max_extension: 64,
            silence_rounds: 16,
            window: 4,
            confident_match: 24,
            codec: None,
            prompt_len: 0,
        }
    }
}

/// Where a proposal came from (proposer.zig:99).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    #[default]
    None,
    Raw,
    Json,
}

/// Continuations backed by enough matching context; silent for a while after a run
/// of rejected proposals.
///
/// Upstream: `proposer.zig:81  pub const SuffixLookup`.
pub struct SuffixLookup {
    params: Params,
    index: HashMap<Key, Vec<u32>>,
    indexed: usize,
    last_key: Key,
    recent: Vec<i64>,
    silent_for: i64,
    out: Vec<u32>,
    proposals: i64,
    proposed_tokens: i64,
    judged_tokens: i64,
    accepted_tokens: i64,
    silenced_rounds: i64,
    last_match: i64,
    last_confident: bool,
    /// The history index the last match's continuation starts at
    /// (proposer.zig:98).
    pub last_end: usize,
    /// Where the last proposal came from (proposer.zig:99).
    pub last_source: Source,
    /// The JSON shadow index (proposer.zig:100).
    pub json: JsonCopy,
}

/// One raw suffix match (proposer.zig:189 RawMatch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RawMatch {
    len: i64,
    end: usize,
    count: usize,
}

impl SuffixLookup {
    /// Upstream: `init` (proposer.zig:102) — the params rules refuse, the window
    /// floors at one.
    pub fn new(params: Params) -> Result<SuffixLookup, Error> {
        if params.ngram < 1 || params.ngram > MAX_NGRAM {
            return Err(Error::BadNgram);
        }
        if params.min_match < params.ngram as i64 {
            return Err(Error::MinMatchBelowNgram);
        }
        let params = Params {
            window: params.window.max(1),
            ..params
        };
        Ok(SuffixLookup {
            params,
            index: HashMap::new(),
            indexed: 0,
            last_key: [u32::MAX; MAX_NGRAM],
            recent: Vec::new(),
            silent_for: 0,
            out: Vec::new(),
            proposals: 0,
            proposed_tokens: 0,
            judged_tokens: 0,
            accepted_tokens: 0,
            silenced_rounds: 0,
            last_match: 0,
            last_confident: false,
            last_end: 0,
            last_source: Source::None,
            json: JsonCopy::new(),
        })
    }

    fn key_at(&self, context: &[u32], end: usize) -> Key {
        let mut key = [u32::MAX; MAX_NGRAM];
        let n = self.params.ngram;
        key[..n].copy_from_slice(&context[end - n..end]);
        key
    }

    fn extend(&mut self, context: &[u32]) {
        let n = self.params.ngram;
        let mut position = self.indexed.max(n - 1);
        while position < context.len() {
            let key = self.key_at(context, position + 1);
            self.index.entry(key).or_default().push(position as u32);
            position += 1;
        }
        self.indexed = context.len();
    }

    /// The raw match over history, candidates from history only
    /// (proposer.zig:195 matchRaw).
    fn match_raw(
        &mut self,
        history: &[u32],
        tail: &[u32],
        max_draft: i64,
    ) -> Result<RawMatch, Error> {
        let n = self.params.ngram;
        if history.len() < n + 1 {
            return Ok(RawMatch::default());
        }
        if self.silent_for > 0 {
            self.silent_for -= 1;
            self.silenced_rounds += 1;
            return Ok(RawMatch::default());
        }
        self.extend(history);
        self.last_key = self.key_at(history, self.indexed);
        let len = history
            .len()
            .checked_add(tail.len())
            .ok_or(Error::ContextTooLong)?;
        let mut key = [u32::MAX; MAX_NGRAM];
        for (idx, k) in key[..n].iter_mut().enumerate() {
            *k = joined(history, tail, len - n + idx);
        }
        let Some(positions) = self.index.get(&key) else {
            return Ok(RawMatch::default());
        };
        let mut best_end: usize = 0;
        let mut best_len: i64 = 0;
        for &at in positions.iter().rev() {
            let end: usize = at as usize + 1;
            if end >= history.len() {
                continue;
            }
            let mut length: i64 = 0;
            while length < self.params.max_extension
                && (length as usize) < end
                && history[end - 1 - length as usize]
                    == joined(history, tail, len - 1 - length as usize)
            {
                length += 1;
            }
            if length > best_len {
                best_len = length;
                best_end = end;
                if length >= self.params.max_extension {
                    break;
                }
            }
        }
        let count = if best_len >= self.params.min_match {
            (history.len() - best_end).min(max_draft.max(0) as usize)
        } else {
            0
        };
        Ok(RawMatch {
            len: best_len,
            end: best_end,
            count,
        })
    }

    /// The raw proposal appended to `out`, the last-match fields set the way
    /// upstream's emitRaw does (proposer.zig:277).
    fn emit_raw(&mut self, history: &[u32], raw: RawMatch) -> &[u32] {
        self.last_match = raw.len;
        self.last_end = raw.end;
        if raw.count == 0 {
            return &self.out;
        }
        self.last_source = Source::Raw;
        self.last_confident = raw.len >= self.params.confident_match;
        self.out.extend_from_slice(&history[raw.end..][..raw.count]);
        self.proposals += 1;
        self.proposed_tokens += raw.count as i64;
        &self.out
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the
    /// next call), or empty.
    ///
    /// Upstream: `proposer.zig:161  pub fn propose`.
    pub fn propose(&mut self, context: &[u32], max_draft: i64) -> Result<&[u32], Error> {
        self.propose_after(context, &[], max_draft)
    }

    /// Match history followed by a drafted tail; only history supplies
    /// candidates and copied tokens (proposer.zig:227).
    pub fn propose_after(
        &mut self,
        history: &[u32],
        tail: &[u32],
        max_draft: i64,
    ) -> Result<&[u32], Error> {
        let n = self.params.ngram;
        self.out.clear();
        self.last_match = 0;
        self.last_confident = false;
        self.last_end = 0;
        self.last_source = Source::None;
        let changed = self.indexed > history.len()
            || (self.indexed != 0 && self.key_at(history, self.indexed) != self.last_key);
        if changed {
            self.index.clear();
            self.indexed = 0;
            self.json = JsonCopy::new();
        }
        if max_draft <= 0 {
            return Ok(&self.out);
        }
        let raw = self.match_raw(history, tail, max_draft)?;
        let want_len: usize = max_draft as usize;
        if raw.count >= want_len && raw.len >= self.params.confident_match {
            return Ok(self.emit_raw(history, raw));
        }
        if let Some(codec) = self.params.codec {
            let prompt_end = self.params.prompt_len.min(history.len());
            if !self.json.built && self.json.check_cue(codec, history, tail, prompt_end) {
                self.json.build(codec, &history[..prompt_end], n);
            }
            if self.json.built {
                let jm = self.json.find(
                    history,
                    tail,
                    n,
                    self.params.min_match,
                    self.params.max_extension,
                );
                if jm.len >= self.params.min_match && (raw.count == 0 || jm.len > raw.len) {
                    let count = (self.json.tokens.len() - jm.end).min(want_len);
                    if count > 0 {
                        self.out.extend_from_slice(&self.json.tokens[jm.end..][..count]);
                        self.last_source = Source::Json;
                        self.last_match = jm.len;
                        self.last_confident = jm.len >= self.params.confident_match;
                        self.last_end = jm.end.min(prompt_end);
                        self.proposals += 1;
                        self.proposed_tokens += count as i64;
                        return Ok(&self.out);
                    }
                }
            }
        }
        Ok(self.emit_raw(history, raw))
    }

    /// The asks left in the raw path's silence (proposer.zig:94).
    #[must_use]
    pub fn silent_for(&self) -> i64 {
        self.silent_for
    }

    /// Upstream: `proposer.zig:325  pub fn observe`.
    pub fn observe(&mut self, proposed: i64, accepted: i64) {
        self.judged_tokens += proposed;
        self.accepted_tokens += accepted;
        if proposed <= 0 {
            return;
        }
        if self.last_source == Source::Json {
            self.json
                .observe(proposed, accepted, self.params.window, self.params.silence_rounds);
            return;
        }
        // Upstream keeps a plain list, trimming the front by copying forward
        // (proposer.zig:337): the same order, the same window.
        self.recent.push(accepted);
        if self.recent.len() > self.params.window {
            let drop = self.recent.len() - self.params.window;
            self.recent.copy_within(drop.., 0);
            self.recent.truncate(self.params.window);
        }
        if self.recent.len() >= self.params.window && self.recent.iter().max() == Some(&0) {
            self.silent_for = self.params.silence_rounds;
            self.recent.clear();
        }
    }
}

/// The token at `i` of two windows back to back (proposer.zig:303).
fn joined(history: &[u32], tail: &[u32], i: usize) -> u32 {
    if i < history.len() {
        history[i]
    } else {
        tail[i - history.len()]
    }
}

impl Proposer for SuffixLookup {
    fn propose(&mut self, context: &[u32], max_draft: i64) -> Result<&[u32], Error> {
        SuffixLookup::propose(self, context, max_draft)
    }

    fn propose_after(
        &mut self,
        context: &[u32],
        tail: &[u32],
        max_draft: i64,
    ) -> Result<&[u32], Error> {
        SuffixLookup::propose_after(self, context, tail, max_draft)
    }

    fn last_match(&self) -> i64 {
        self.last_match
    }

    fn last_end(&self) -> Option<usize> {
        Some(self.last_end)
    }

    fn observe(&mut self, proposed: i64, accepted: i64) {
        SuffixLookup::observe(self, proposed, accepted)
    }

    fn state_fields<'s>(&'s self) -> Option<Vec<(String, crate::events::Value<'s>)>> {
        // The trail's SuffixLookup listing (trail.zig:77).
        Some(vec![
            ("silent_for".into(), crate::events::Value::Int(self.silent_for)),
            ("recent".into(), crate::events::Value::I64s(&self.recent)),
            ("proposals".into(), crate::events::Value::Int(self.proposals)),
            ("proposed_tokens".into(), crate::events::Value::Int(self.proposed_tokens)),
            ("judged_tokens".into(), crate::events::Value::Int(self.judged_tokens)),
            ("accepted_tokens".into(), crate::events::Value::Int(self.accepted_tokens)),
            ("silenced_rounds".into(), crate::events::Value::Int(self.silenced_rounds)),
            ("last_match".into(), crate::events::Value::Int(self.last_match)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors proposer.zig:197: suffix lookup copies the continuation after a
    /// repeated n-gram.
    #[test]
    fn suffix_lookup_copies_the_continuation() {
        let mut s = SuffixLookup::new(Params {
            ngram: 2,
            min_match: 2,
            ..Params::default()
        })
        .unwrap();
        let ctx = [1, 2, 3, 4, 5, 9, 1, 2, 3];
        let got = s.propose(&ctx, 3).unwrap().to_vec();
        assert_eq!(got, [4, 5, 9]);
        assert_eq!(s.last_match, 3);
    }
}
