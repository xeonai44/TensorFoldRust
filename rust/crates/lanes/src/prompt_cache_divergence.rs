//! Diagnose a re-rendered reply without changing exact-prefix lookup or
//! restore.
//!
//! Port of `zig/src/core/prompt_cache_divergence.zig` (29 lines). The store's
//! image query is an argument here, as in the image match.

use crate::cache_modes::{self, Span};
use crate::prompt_cache::{Entry, Snapshots, Store};
use crate::stream::Image;

/// Where a saved reply diverges from the request: the token, kept and asked.
///
/// Upstream: `prompt_cache_divergence.zig:6  pub const Difference`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Difference {
    pub at: usize,
    pub kept: u32,
    pub request: u32,
}

/// The first entry past `from` whose path shares a prefix then parts, when its
/// frame and images match the query.
///
/// Upstream: `prompt_cache_divergence.zig:8  pub fn find`.
pub fn find<F: Snapshots>(
    s: &Store<F>,
    prompt: &[u32],
    spans: &[Span],
    from: Option<&Entry>,
    images: &[Image<'_>],
    frame: u32,
) -> Option<Difference> {
    let resumed = from?;
    for id in &s.by_position {
        let e = s.entry(*id);
        if e.at <= resumed.at {
            break;
        }
        if e.expired
            || e.shared
            || e.born == 0
            || e.born as usize > resumed.tokens.len()
            || !crate::cache_images::matches(e, images, frame)
        {
            continue;
        }
        let Some(at) = e.tokens.iter().zip(prompt).position(|(a, b)| a != b) else {
            continue;
        };
        if at < e.born as usize
            || at >= e.tokens.len()
            || at >= prompt.len()
            || !cache_modes::equal(&e.decode_spans, spans, at as u32)
        {
            continue;
        }
        return Some(Difference { at, kept: e.tokens[at], request: prompt[at] });
    }
    None
}

/// One line on the engine's log (a test hears it through the note sink).
///
/// Upstream: `prompt_cache_divergence.zig:22  pub fn report`.
pub fn report<F: Snapshots>(
    s: &Store<F>,
    prompt: &[u32],
    spans: &[Span],
    from: Option<&Entry>,
    images: &[Image<'_>],
    frame: u32,
) {
    let Some(d) = find(s, prompt, spans, from, images, frame) else { return };
    let line = format!(
        "prompt cache: saved reply diverges at {}: kept token {}, request token {}; resuming at {}",
        d.at,
        d.kept,
        d.request,
        from.unwrap().at
    );
    if cfg!(test) {
        tensorfold_core::prompt_cache_note::hear(format_args!("{line}"));
    } else {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Rules, Store as CacheStore};
    use crate::prompt_cache_fake::Fake;

    /// A re-rendered reply inside a resumed turn is named at its first changed
    /// token.
    #[test]
    fn a_rerendered_reply_diverges_at_its_first_changed_token() {
        let mut fake = Fake::default();
        let mut s = CacheStore::new(
            fake.clone(),
            Rules { lookahead: 0, min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        let base: Vec<u32> = (1..=12).collect();
        for history in [4u32, 8] {
            let p = s.begin(&base, history, &[], &[], std::ptr::null_mut(), &[]);
            fake.pass(&mut s, &base, &p);
        }
        let resumed_id = s.entries.iter().find(|e| e.at == 4).unwrap().id;
        let later = s.entries.iter().position(|e| e.at == 8).unwrap();
        s.entries[later].born = 4; // a re-rendered reply of the same turn
        let mut prompt = base.clone();
        prompt[7] = 99;
        let from = s.entry(resumed_id);
        let d = find(&s, &prompt, &[], Some(from), &[], 0).unwrap();
        assert_eq!(d, Difference { at: 7, kept: 8, request: 99 });
        // without a resumed state nothing is diagnosed
        assert_eq!(find(&s, &prompt, &[], None, &[], 0), None);
        // the report stays quiet with no sink
        report(&s, &prompt, &[], Some(from), &[], 0);
    }
}
