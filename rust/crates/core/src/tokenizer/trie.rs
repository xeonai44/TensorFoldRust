//! Byte trie over added-token contents for leftmost-longest matching, like
//! tokenizers' Aho-Corasick split.
//!
//! Port of `zig/src/core/tokenizer/trie.zig` (70 lines).

use std::collections::HashMap;

/// The work a match counts (upstream trie.zig:5 MaskWork).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaskWork {
    pub spans: usize,
    pub matcher: usize,
    pub masked: usize,
}

/// The byte trie (upstream trie.zig:7 Trie).
pub struct Trie {
    first: [u32; 256],
    first_byte: Option<u8>,
    first_count: u16,
    edges: HashMap<u64, u32>,
    ends: Vec<Option<u32>>,
}

/// One match: the byte span and the token it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub end: usize,
    pub token: u32,
}

impl Default for Trie {
    fn default() -> Trie {
        Trie {
            first: [0; 256],
            first_byte: None,
            first_count: 0,
            edges: HashMap::new(),
            ends: Vec::new(),
        }
    }
}

impl Trie {
    /// Add one token's bytes (an empty one is ignored) (upstream
    /// trie.zig:16 insert).
    pub fn insert(&mut self, s: &[u8], token: u32) {
        if s.is_empty() {
            return;
        }
        if self.ends.is_empty() {
            self.ends.push(None);
        }
        let mut node: u32 = 0;
        for (i, b) in s.iter().enumerate() {
            let slot: &mut u32 = if i == 0 {
                &mut self.first[*b as usize]
            } else {
                let key = ((node as u64) << 8) | *b as u64;
                self.edges.entry(key).or_insert(0)
            };
            if *slot == 0 {
                self.ends.push(None);
                *slot = (self.ends.len() - 1) as u32;
                if i == 0 {
                    self.first_count += 1;
                    self.first_byte = Some(*b);
                }
            }
            node = *slot;
        }
        if self.ends[node as usize].is_none() {
            self.ends[node as usize] = Some(token);
        }
    }

    /// The leftmost-longest match from `from` (upstream trie.zig:35 next).
    pub fn next(&self, s: &[u8], from: usize) -> Option<Match> {
        self.next_counted(s, from, None)
    }

    /// The longest match starting exactly at `i`.
    fn match_at(&self, s: &[u8], i: usize, mut work: Option<&mut MaskWork>) -> Option<Match> {
        let mut node = self.first[s[i] as usize];
        if node == 0 {
            return None;
        }
        let mut best: Option<Match> = None;
        let mut j = i + 1;
        loop {
            if let Some(token) = self.ends[node as usize] {
                best = Some(Match {
                    start: i,
                    end: j,
                    token,
                });
            }
            if j == s.len() {
                break;
            }
            if let Some(w) = work.as_deref_mut() {
                w.matcher += 1;
            }
            match self.edges.get(&((node as u64) << 8 | s[j] as u64)) {
                Some(next) => node = *next,
                None => break,
            }
            j += 1;
        }
        best
    }

    /// The leftmost-longest match from `from`, counting the words it probes
    /// when a work record rides (upstream trie.zig:54 nextCounted).
    pub fn next_counted(
        &self,
        s: &[u8],
        from: usize,
        mut work: Option<&mut MaskWork>,
    ) -> Option<Match> {
        if self.ends.is_empty() {
            return None;
        }
        if work.is_none() && self.first_count == 1 {
            let fb = self.first_byte.expect("one first byte");
            let mut at = from;
            while let Some(rel) = s[at..].iter().position(|b| *b == fb) {
                let i = at + rel;
                if let Some(b) = self.match_at(s, i, None) {
                    return Some(b);
                }
                at = i + 1;
            }
            return None;
        }
        for i in from..s.len() {
            if let Some(w) = work.as_deref_mut() {
                w.matcher += 1;
            }
            if let Some(b) = self.match_at(s, i, work.as_deref_mut()) {
                return Some(b);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trie_matches_leftmost_longest_across_several_first_bytes() {
        let mut t = Trie::default();
        t.insert(b"ab", 1);
        t.insert(b"abc", 2);
        t.insert(b"b", 3);
        // the leftmost match wins, the longest at it
        assert_eq!(t.next(b"xabc", 0), Some(Match { start: 1, end: 4, token: 2 }));
        assert_eq!(t.next(b"xabc", 2), Some(Match { start: 2, end: 3, token: 3 })); // b, not abc: the match starts at 2
        assert_eq!(t.next(b"xaab", 0), Some(Match { start: 2, end: 4, token: 1 })); // the second a starts ab
        assert_eq!(t.next(b"xab", 2), Some(Match { start: 2, end: 3, token: 3 }));
        assert_eq!(t.next(b"zzz", 0), None);
        assert_eq!(Trie::default().next(b"abc", 0), None);
        // an empty token inserts nothing
        let mut empty = Trie::default();
        empty.insert(b"", 9);
        assert_eq!(empty.next(b"abc", 0), None);
    }

    #[test]
    fn the_one_first_byte_fast_path_matches_the_full_scan() {
        let mut t = Trie::default();
        t.insert(b"he", 1);
        t.insert(b"hello", 2);
        assert_eq!(t.first_count, 1);
        let text = b"say hello there";
        let mut expected = None;
        for i in 0..text.len() {
            if let Some(m) = t.match_at(text, i, None) {
                expected = Some(m);
                break;
            }
        }
        assert_eq!(t.next(text, 0), expected);
        assert_eq!(expected, Some(Match { start: 4, end: 9, token: 2 }));
        // the counted walk records the probes
        let mut work = MaskWork::default();
        let got = t.next_counted(text, 0, Some(&mut work));
        assert_eq!(got, expected);
        assert!(work.matcher > 0);
    }
}
