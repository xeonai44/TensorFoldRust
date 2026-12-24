//! Synthetic kept states for the startup timing: chat conversations of 2K to
//! 64K tokens and a 27B-like image.
//!
//! Port of `zig/src/core/rows_startup_corpus.zig` (174 lines, its inline walk
//! ported in the test module below). The Zig allocator argument and
//! `std.ArrayList` are the port's owned `Vec`s; `std.Random.DefaultPrng` is
//! `tensorfold_core::contract::zig_random::Random`, so the generated
//! conversations match upstream seed for seed. No files are written here:
//! the corpus is pure in-memory builders over the prompt cache and rows store
//! types, as upstream's `rows_startup_timing` tool consumes them.

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::rows_image::{Part, Range};

use crate::cache_modes::Span;
use crate::prompt_cache::{Saved, Snapshots as CacheSnapshots, StoreError};
use crate::rows_store::{Error as RowsError, RowsImage};

const VOCAB: u32 = 151_000;
const IM_START: u32 = 151_644;
const IM_END: u32 = 151_645;
const NL: u32 = 198;
/// system, user, assistant. Upstream: `rows_startup_corpus.zig:12  roles`.
const ROLES: [u32; 3] = [8948, 872, 77091];

/// The 27B's 16 MiB of keys and values a block, as 128 row parts of 512 bytes
/// (`zig/src/native/qwen27_disk.zig`).
///
/// Upstream: `rows_startup_corpus.zig:15  pub const kv_parts`.
pub const KV_PARTS: usize = 128;
/// Upstream: `rows_startup_corpus.zig:16  pub const kv_row`.
pub const KV_ROW: u64 = 512;
/// The drafter's taps ring: its 2,048-row window (`dflash/config.zig`) of five
/// 5,120-wide bf16 taps.
///
/// Upstream: `rows_startup_corpus.zig:18  pub const ring_window`.
pub const RING_WINDOW: u32 = 2048;
/// Upstream: `rows_startup_corpus.zig:19  pub const ring_row`.
pub const RING_ROW: u64 = 51_200;

/// A family the store can open with: its image only (startup copies nothing in
/// or out). Upstream is `family_word` with the `image` vtable and
/// `snapshots()`; here one unit family implements both traits.
pub struct Family;

/// Upstream: `rows_startup_corpus.zig:27  pub fn snapshots`.
pub fn snapshots() -> Family {
    Family
}

impl CacheSnapshots for Family {
    fn bytes(&self, at: u32) -> u64 {
        72 + u64::from(at) * KV_PARTS as u64 * KV_ROW
            + u64::from(at.min(RING_WINDOW)) * RING_ROW
    }

    fn save(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _at: u32,
    ) -> Result<Saved, StoreError> {
        Err(StoreError::Unsupported)
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        Err(StoreError::Unsupported)
    }

    fn drop_saved(&mut self, _saved: Saved) {}

    fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
        // Startup opens names and lays out parts only: no state is ever saved
        // by this family, so there is no opaque pointer to hand back.
        std::ptr::null_mut()
    }

    fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
        Some(self)
    }
}

impl RowsImage for Family {
    /// Upstream: `rows_startup_corpus.zig:31  fn parts`.
    fn parts(&mut self, at: u32) -> Result<Vec<Part>, RowsError> {
        let mut out = Vec::with_capacity(2 + KV_PARTS + 1);
        out.push(Part {
            bytes: 8,
            ..Part::default()
        });
        out.push(Part {
            bytes: 64,
            ..Part::default()
        });
        for _ in 0..KV_PARTS {
            out.push(Part {
                bytes: u64::from(at) * KV_ROW,
                row: KV_ROW as u32,
                ..Part::default()
            });
        }
        out.push(Part {
            bytes: u64::from(at.min(RING_WINDOW)) * RING_ROW,
            row: RING_ROW as u32,
            window: RING_WINDOW,
            ..Part::default()
        });
        Ok(out)
    }

    fn gather(
        &mut self,
        _saved: &Saved,
        _ranges: &[Range],
        _out: &mut [u8],
    ) -> Result<(), RowsError> {
        Err(RowsError::Unsupported)
    }

    fn blank(&mut self, _at: u32) -> Result<Saved, RowsError> {
        Err(RowsError::Unsupported)
    }

    fn scatter(
        &mut self,
        _saved: &Saved,
        _ranges: &[Range],
        _input: &[u8],
    ) -> Result<(), RowsError> {
        Err(RowsError::Unsupported)
    }
}

/// A kept position of the conversation in `Turns.tokens`, and how many of its
/// decoded spans lie below it.
///
/// Upstream: `rows_startup_corpus.zig:59  pub const Mark` (`next` is a `u2`
/// there; the port keeps the 0..=2 role value in a `u8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub at: u32,
    pub spans: u32,
    pub next: u8,
}

/// Conversations one after another: 8 shared system prompts, pasted documents,
/// forks of the previous conversation.
///
/// Upstream: `rows_startup_corpus.zig:62  pub const Turns`.
pub struct Turns {
    prng: Random,
    pub shared: [Vec<u32>; 8],
    pub tokens: Vec<u32>,
    pub spans: Vec<Span>,
    /// The last conversation's new kept positions (a fork's are past its prefix).
    pub marks: Vec<Mark>,
    /// All of its kept positions, the prefix's too (the next fork's choices).
    pub every: Vec<Mark>,
}

impl Turns {
    /// Upstream: `rows_startup_corpus.zig:71  pub fn init`.
    pub fn new(seed: u64) -> Turns {
        let mut t = Turns {
            prng: Random::new(seed),
            shared: std::array::from_fn(|_| Vec::new()),
            tokens: Vec::new(),
            spans: Vec::new(),
            marks: Vec::new(),
            every: Vec::new(),
        };
        for i in 0..t.shared.len() {
            let n = t.between(1024, 6143) as usize;
            let mut s = vec![0u32; n];
            Self::words(&mut t.prng, &mut s);
            t.shared[i] = s;
        }
        t
    }

    /// Upstream: `rows_startup_corpus.zig:91  fn between`
    /// (`intRangeAtMost(u32, lo, hi)`).
    fn between(&mut self, lo: u32, hi: u32) -> u32 {
        debug_assert!(lo <= hi);
        let span = hi - lo;
        let v = if span == u32::MAX {
            self.prng.u32()
        } else {
            self.prng.uint_less_than_u32(span + 1)
        };
        lo.wrapping_add(v)
    }

    /// Upstream: `rows_startup_corpus.zig:95  fn words`.
    fn words(prng: &mut Random, out: &mut [u32]) {
        for w in out {
            *w = prng.uint_less_than_u32(VOCAB);
        }
    }

    /// Log-uniform from `lo` to `hi`.
    ///
    /// Upstream: `rows_startup_corpus.zig:101  fn logUniform`.
    fn log_uniform(&mut self, lo: f64, hi: f64) -> u32 {
        let r = self.prng.float();
        (lo * (hi / lo).powf(r)) as u32
    }

    /// One turn: its header, `n` words and its end; an assistant's words and
    /// end are rows the server decoded.
    ///
    /// Upstream: `rows_startup_corpus.zig:106  fn turn`.
    fn turn(&mut self, role: u8, n: u32) {
        self.tokens
            .extend_from_slice(&[IM_START, ROLES[usize::from(role)], NL]);
        let from = self.tokens.len() as u32;
        let from_index = self.tokens.len();
        self.tokens.resize(from_index + n as usize, 0);
        Self::words(&mut self.prng, &mut self.tokens[from_index..]);
        self.tokens.push(IM_END);
        if role == 2 {
            self.spans.push([from, from + n + 1]);
        }
        self.tokens.push(NL);
    }

    /// The next conversation: one in 10 continues a kept state of the previous
    /// one (a regenerate or an edit).
    ///
    /// Upstream: `rows_startup_corpus.zig:117  pub fn next`.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) {
        let mut goal = self.log_uniform(2048.0, 65536.0);
        self.marks.clear();
        let mut role: u8 = 1;
        let mut opened = false;
        if !self.every.is_empty() && self.prng.uint_less_than_u32(10) == 0 {
            let len = self.every.len();
            let idx = self.prng.uint_less_than_usize(len);
            let m = self.every[idx];
            self.tokens.truncate(m.at as usize);
            self.spans.truncate(m.spans as usize);
            let mut kept: usize = 0;
            while kept < self.every.len() && self.every[kept].at <= m.at {
                kept += 1;
            }
            self.every.truncate(kept);
            role = m.next;
            opened = true;
            goal = goal.max(m.at.saturating_add(1)); // a fork adds a turn at least
        } else {
            self.tokens.clear();
            self.spans.clear();
            self.every.clear();
            let own = self.prng.uint_less_than_u32(4) == 0;
            let k = self.prng.uint_less_than_usize(self.shared.len());
            self.tokens.extend_from_slice(&[IM_START, ROLES[0], NL]);
            if own {
                let from = self.tokens.len();
                let n = self.between(1024, 6143) as usize;
                self.tokens.resize(from + n, 0);
                Self::words(&mut self.prng, &mut self.tokens[from..]);
            } else {
                self.tokens.extend_from_slice(&self.shared[k]);
            }
            self.tokens.extend_from_slice(&[IM_END, NL]);
        }
        while self.tokens.len() < goal as usize {
            let doc =
                !opened && role == 1 && self.prng.uint_less_than_u32(4) == 0;
            let remaining = goal
                .saturating_sub(self.tokens.len() as u32)
                .max(256);
            let n = if doc {
                self.between(4096, 32767).min(remaining)
            } else {
                self.between(256, 4095)
            };
            self.turn(role, n);
            opened = true;
            role = if role == 1 { 2 } else { 1 };
            let at = self.tokens.len() as u32;
            if at < 2048 {
                continue;
            }
            let m = Mark {
                at,
                spans: self.spans.len() as u32,
                next: role,
            };
            self.marks.push(m);
            self.every.push(m);
        }
    }
}

/// A port-added check of the 27B-like image layout beside the ported walk:
/// two own parts, 128 key/value row parts and the taps ring, with bytes
/// matching the sum of the parts.
#[cfg(test)]
fn check_image(family: &mut Family, at: u32) {
    let parts = family.parts(at).unwrap();
    assert_eq!(parts.len(), 2 + KV_PARTS + 1);
    assert_eq!(u64::from(at) * KV_PARTS as u64 * KV_ROW + 72, {
        let mut n: u64 = 0;
        for p in &parts[..2 + KV_PARTS] {
            n += p.bytes;
        }
        n
    });
    assert_eq!(parts.last().unwrap().window, RING_WINDOW);
    assert_eq!(family.bytes(at), {
        let mut n: u64 = 0;
        for p in &parts {
            n += p.bytes;
        }
        n
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache_modes;

    /// Upstream: `rows_startup_corpus.zig:161  test "conversations keep
    /// canonical spans and strictly growing marks past 2,048 tokens"`.
    #[test]
    fn conversations_keep_canonical_spans_and_strictly_growing_marks_past_2048_tokens() {
        let mut t = Turns::new(3);
        for _ in 0..40 {
            t.next();
            let mut last: u32 = 0;
            for m in &t.marks {
                assert!(m.at >= 2048 && m.at > last && m.at <= t.tokens.len() as u32);
                cache_modes::validate(&t.spans[..m.spans as usize]).unwrap();
                if m.spans > 0 {
                    assert!(t.spans[m.spans as usize - 1][1] < m.at);
                }
                last = m.at;
            }
        }
    }

    /// The image helpers are pure and agree with the family's byte estimate.
    #[test]
    fn the_corpus_image_lays_out_the_27b_rows_and_taps_ring() {
        let mut family = snapshots();
        for at in [0u32, 1, 2048, 5000] {
            check_image(&mut family, at);
        }
    }
}
