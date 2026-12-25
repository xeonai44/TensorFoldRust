//! Paged hybrid fake backend for preemption tests: KV pages, recurrent state,
//! SHA-256 swap, and grammar helper.
//!
//! Port of `zig/src/core/lanes/preempt_fake.zig` (320 lines, test helper only).

use crate::backend::{
    Alternative, Backend, Begun, DraftRequest, Features, Feed, PoolStats, SwapHandle, Verified,
    Window,
};
use crate::config::{Config, Cost, Model};
use crate::engine::Engine;
use crate::backend::FixedClock;
use crate::grammar::{Constraint, Error as GrammarError, Rules};
use crate::sampling::key_bits;
use crate::stream::Stream;
use crate::Error;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub const VOCAB: u32 = 64;
pub const PAGE_SIZE: u32 = 4;
const INIT_REC: u64 = 0x243f_6a88_85a3_08d3;

pub fn pages_for(n: usize) -> u32 {
    if n == 0 {
        0
    } else {
        (n as u64).div_ceil(u64::from(PAGE_SIZE)) as u32
    }
}

pub fn step_rec(st: u64, pos: usize, tok: u32) -> u64 {
    let mut h = st ^ 0x9e37_79b9_7f4a_7c15u64;
    h = h.wrapping_add((pos as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    h ^= u64::from(tok).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 29;
    h = h.wrapping_mul(0x5851_f42d_4c95_7f2d);
    h ^ (h >> 32)
}

pub fn fresh_rec(tokens: &[u32]) -> u64 {
    let mut r = INIT_REC;
    for (i, &tok) in tokens.iter().enumerate() {
        r = step_rec(r, i, tok);
    }
    r
}

fn mix(mut v: u64) -> u64 {
    v ^= v >> 30;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 27;
    v = v.wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 31)
}

fn next_tok(
    rec: u64,
    s: &Stream<'_>,
    pos: u64,
    seen_a: &[u32],
    seen_b: &[u32],
    mask: &[u32],
) -> Result<u32, Error> {
    let mut h = mix(rec ^ pos);
    if let Some(smp) = s.sampling {
        h ^= key_bits(smp.seed, pos, 0);
    }
    let mut pick: u32 = (h % u64::from(VOCAB)) as u32;
    if s.penalties.active() && (seen_a.contains(&pick) || seen_b.contains(&pick)) {
        pick = (pick + 7) % VOCAB;
    }
    if mask.is_empty() {
        return Ok(pick);
    }
    for off in 0..VOCAB {
        let c = (pick + off) % VOCAB;
        if (c / 32) < mask.len() as u32 && (mask[(c / 32) as usize] & (1u32 << (c % 32))) != 0 {
            return Ok(c);
        }
    }
    Err(Error::Backend("EmptyMask".into()))
}

/// Deterministic grammar matcher whose allowed token residue advances with
/// every committed token.
pub struct ModGrammar {
    pub salt: usize,
    pub step: usize,
}

impl ModGrammar {
    pub fn constraint(self: &mut ModGrammar) -> Constraint {
        Constraint::init(Box::new(ModMatcher { g: self as *mut ModGrammar }), 2, None)
    }
}

struct ModMatcher {
    g: *mut ModGrammar,
}

impl ModMatcher {
    fn g(&mut self) -> &mut ModGrammar {
        // Safety: the ModGrammar outlives its constraint in every test.
        unsafe { &mut *self.g }
    }
}

impl Rules for ModMatcher {
    fn accept(&mut self, tok: u32) -> Result<bool, GrammarError> {
        let g = self.g();
        if (i64::from(tok) + g.salt as i64 + g.step as i64) % 3 != 0 {
            return Ok(false);
        }
        g.step += 1;
        Ok(true)
    }
    fn rollback(&mut self, n: usize) -> Result<(), GrammarError> {
        self.g().step -= n;
        Ok(())
    }
    fn terminated(&self) -> bool {
        false
    }
    fn fill(&mut self, words: &mut [u32]) -> Result<(), GrammarError> {
        let g = self.g();
        for (wi, w) in words.iter_mut().enumerate() {
            let mut bits = 0u32;
            for b in 0..32u32 {
                if (wi * 32 + b as usize + g.salt + g.step) % 3 == 0 {
                    bits |= 1u32 << b;
                }
            }
            *w = bits;
        }
        Ok(())
    }
    fn drafts(&mut self, _out: &mut [u32]) -> Result<usize, GrammarError> {
        Ok(0)
    }
}

struct SwapBuf {
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Lane {
    history: Vec<u32>,
    rec: u64,
    held: Vec<u32>,
    base: usize,
    rows: Vec<u32>,
    row_recs: Vec<u64>,
    pages: u32,
}

/// Paged hybrid backend with KV + recurrent state, SHA-256 swap export/restore,
/// and leak counters.
#[derive(Default)]
pub struct PagedFake {
    pub total_pages: u32,
    pub used_pages: u32,
    lanes: HashMap<usize, Lane>,
    drawn: Vec<u32>,
    pub final_rec: HashMap<usize, u64>,
    pub live_swaps: usize,
    pub corrupt_next_swap: bool,
    pub restore_order: Vec<String>,
    pub fail_evict_once: bool,
    pub fail_restore_once: bool,
    pub drawn_counts: usize,
}

impl PagedFake {
    pub fn pool_stats_value(&self) -> PoolStats {
        PoolStats {
            free_pages: self.total_pages - self.used_pages,
            total_pages: self.total_pages,
        }
    }

    fn lane(&self, s: *mut Stream<'_>) -> Option<&Lane> {
        self.lanes.get(&(s as usize))
    }

    fn lane_mut(&mut self, s: *mut Stream<'_>) -> Option<&mut Lane> {
        self.lanes.get_mut(&(s as usize))
    }

    pub fn final_rec_of(&self, s: &Stream<'_>) -> Option<u64> {
        self.final_rec.get(&(s as *const Stream<'_> as usize)).copied()
    }
}

impl Backend for PagedFake {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        // Safety: the stream pointer.
        let prompt: Vec<u32> = unsafe { (*s).prompt().to_vec() };
        let need = pages_for(prompt.len());
        if self.used_pages + need > self.total_pages {
            return Err(Error::LaneMemory);
        }
        let rec = fresh_rec(&prompt);
        self.lanes.insert(
            s as usize,
            Lane {
                history: prompt,
                rec,
                pages: need,
                ..Lane::default()
            },
        );
        self.used_pages += need;
        Ok(())
    }

    fn first(&mut self, s: *mut Stream<'_>, pos: u64) -> Result<u64, Error> {
        self.first_masked(s, pos, &[])
    }

    fn first_masked(&mut self, s: *mut Stream<'_>, pos: u64, mask: &[u32]) -> Result<u64, Error> {
        let rec = self.lane(s).ok_or(Error::PositionMismatch)?.rec;
        // Safety: the stream pointer.
        let tok = next_tok(rec, unsafe { &*s }, pos, &[], &[], mask)?;
        self.drawn.push(tok);
        self.drawn_counts += 1;
        Ok(self.drawn.len() as u64 - 1)
    }

    fn queue(&mut self, _s: *mut Stream<'_>, _feed: Feed, _position: u64) -> Result<u64, Error> {
        Err(Error::Backend("Unsupported".into()))
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.drawn
            .get(handle as usize)
            .copied()
            .ok_or(Error::PositionMismatch)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            // Safety: the window's stream pointer.
            let (prompt_len, sampling, penalties, emitted) = unsafe {
                let s = &*w.stream;
                (
                    s.prompt_len,
                    s.sampling,
                    s.penalties,
                    s.emitted().to_vec(),
                )
            };
            let _ = penalties;
            let l = self.lane_mut(w.stream).ok_or(Error::PositionMismatch)?;
            l.base = l.history.len();
            l.rows.clear();
            l.row_recs.clear();
            l.rows.push(w.pending);
            l.rows.extend_from_slice(&l.held[..w.held as usize]);
            l.rows.extend_from_slice(w.tokens);
            o.drafts.copy_from_slice(&l.rows[1..]);
            let words = if !w.masks.is_empty() {
                w.masks.len() / l.rows.len()
            } else {
                0
            };
            let prev_emitted = l.history[prompt_len..l.base].to_vec();
            let mut cur = l.rec;
            let rows = l.rows.clone();
            for (r, &tok) in rows.iter().enumerate() {
                cur = step_rec(cur, l.base + r, tok);
                l.row_recs.push(cur);
                let mask_slice: &[u32] = if words > 0 {
                    &w.masks[r * words..(r + 1) * words]
                } else {
                    &[]
                };
                let sampled = {
                    // Safety: the stream pointer, immutable read only.
                    let s = unsafe { &*w.stream };
                    let _ = sampling;
                    next_tok(
                        cur,
                        s,
                        w.positions[r],
                        &prev_emitted,
                        &rows[..=r],
                        mask_slice,
                    )?
                };
                o.sampled[r] = sampled;
            }
            l.history.extend_from_slice(&rows);
            l.rec = cur;
            let _ = emitted;
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        for (w, path) in windows.iter().zip(paths.iter()) {
            let mut freed = 0u32;
            {
                let Some(l) = self.lane_mut(w.stream) else {
                    continue;
                };
                l.history.truncate(l.base);
                for &r in *path {
                    l.history.push(l.rows[r as usize]);
                }
                if let Some(&last) = path.last() {
                    l.rec = l.row_recs[last as usize];
                }
                let need = pages_for(l.history.len());
                if l.pages > need {
                    freed = l.pages - need;
                    l.pages = need;
                }
            }
            self.used_pages -= freed;
        }
        Ok(())
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        for r in requests {
            // Safety: the stream pointer.
            let (sampling, emitted) = unsafe {
                let s = &*r.stream;
                (s.sampling, s.emitted().to_vec())
            };
            let _ = sampling;
            let depth = r.depth;
            let position = r.position;
            let first_pending = match r.first {
                Some(Feed::Handle(h)) => self.drawn[h as usize],
                Some(Feed::Value(v)) => v,
                None => r.follow[r.follow.len() - 1],
            };
            let (mut cur, mut len) = {
                let l = self.lane(r.stream).ok_or(Error::PositionMismatch)?;
                match r.rows {
                    Some(path) => {
                        let last = *path.last().ok_or(Error::PositionMismatch)?;
                        (
                            l.row_recs[last as usize],
                            l.base + path.len(),
                        )
                    }
                    None => (l.rec, l.history.len()),
                }
            };
            cur = step_rec(cur, len, first_pending);
            len += 1;
            let l = self.lane_mut(r.stream).ok_or(Error::PositionMismatch)?;
            l.held.clear();
            for j in 0..depth {
                // Safety: the stream pointer; immutable read only.
                let mut tok = {
                    let s = unsafe { &*r.stream };
                    next_tok(cur, s, position + u64::from(j), &emitted, &l.held, &[])?
                };
                if (position + u64::from(j)) % 4 == 0 {
                    tok = (tok + 1) % VOCAB;
                }
                l.held.push(tok);
                cur = step_rec(cur, len, tok);
                len += 1;
            }
        }
        Ok(())
    }

    fn has_held(&self) -> bool {
        true
    }

    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        let Some(l) = self.lane(s) else {
            return Err(Error::PositionMismatch);
        };
        for slice in out.iter_mut() {
            let n = slice.len().min(l.held.len());
            slice[..n].copy_from_slice(&l.held[..n]);
        }
        Ok(true)
    }

    fn has_unspeculate(&self) -> bool {
        true
    }

    fn unspeculate(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        if let Some(l) = self.lane_mut(s) {
            l.held.clear();
        }
        Ok(())
    }

    fn has_grow(&self) -> bool {
        true
    }

    fn grow(&mut self, w: Window<'_>) -> bool {
        let Some(l) = self.lane(w.stream) else {
            return false;
        };
        let need = pages_for(l.history.len() + w.rows());
        if need <= l.pages {
            return true;
        }
        if self.used_pages + (need - l.pages) > self.total_pages {
            return false;
        }
        self.used_pages += need - l.pages;
        if let Some(l) = self.lane_mut(w.stream) {
            l.pages = need;
        }
        true
    }

    fn has_preemption(&self) -> bool {
        true
    }

    fn pool_stats(&mut self) -> PoolStats {
        self.pool_stats_value()
    }

    fn stream_pages(&mut self, s: *mut Stream<'_>) -> u32 {
        self.lane(s).map_or(0, |l| l.pages)
    }

    fn evict_lane(&mut self, s: *mut Stream<'_>) -> Result<SwapHandle, Error> {
        if self.fail_evict_once {
            self.fail_evict_once = false;
            return Err(Error::Backend("OutOfMemory".into()));
        }
        // Safety: the stream pointer.
        let count = unsafe { (*s).cache_len } as usize;
        let l = self.lane(s).ok_or_else(|| Error::Backend("MissingLane".into()))?;
        let mut raw = Vec::with_capacity(8 + count * 4);
        raw.extend_from_slice(&l.rec.to_ne_bytes());
        for &tok in &l.history[..count] {
            raw.extend_from_slice(&tok.to_ne_bytes());
        }
        let mut hasher = Sha256::new();
        hasher.update(&raw);
        let digest: [u8; 32] = hasher.finalize().into();
        if self.corrupt_next_swap {
            self.corrupt_next_swap = false;
            raw[0] ^= 0x01;
        }
        let buf = Box::into_raw(Box::new(SwapBuf { bytes: raw })) as usize;
        let pages = pages_for(count);
        let removed = self.lanes.remove(&(s as usize)).expect("a lane");
        self.used_pages -= removed.pages;
        self.live_swaps += 1;
        Ok(SwapHandle {
            ptr: buf,
            digest,
            pages,
        })
    }

    fn restore_lane(&mut self, s: *mut Stream<'_>, swap: SwapHandle) -> Result<(), Error> {
        if self.fail_restore_once {
            self.fail_restore_once = false;
            return Err(Error::Backend("OutOfMemory".into()));
        }
        // Safety: `ptr` is the SwapBuf this backend's evict_lane made and has
        // not yet consumed or dropped.
        let buf = unsafe { &*(swap.ptr as *const SwapBuf) };
        let mut hasher = Sha256::new();
        hasher.update(&buf.bytes);
        let actual: [u8; 32] = hasher.finalize().into();
        if actual != swap.digest {
            return Err(Error::SwapDigestMismatch);
        }
        if self.used_pages + swap.pages > self.total_pages {
            return Err(Error::LaneMemory);
        }
        let bytes = &buf.bytes;
        if bytes.len() < 8 || (bytes.len() - 8) % 4 != 0 {
            return Err(Error::SwapDigestMismatch);
        }
        let rec = u64::from_ne_bytes(bytes[..8].try_into().expect("eight bytes"));
        let history: Vec<u32> = bytes[8..]
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().expect("four bytes")))
            .collect();
        self.lanes.insert(
            s as usize,
            Lane {
                history,
                rec,
                pages: swap.pages,
                ..Lane::default()
            },
        );
        self.used_pages += swap.pages;
        // Safety: the stream pointer.
        let id = unsafe { (*s).id.to_string() };
        self.restore_order.push(id);
        self.drop_swap(swap);
        Ok(())
    }

    fn drop_swap(&mut self, swap: SwapHandle) {
        // Safety: `ptr` is a live Box<SwapBuf> made by evict_lane and not yet
        // consumed or dropped.
        let buf = unsafe { Box::from_raw(swap.ptr as *mut SwapBuf) };
        drop(buf);
        self.live_swaps -= 1;
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        if let Some(l) = self.lanes.remove(&(s as usize)) {
            self.final_rec.insert(s as usize, l.rec);
            self.used_pages -= l.pages;
        }
    }

    fn has_first_row(&self) -> bool {
        false
    }
    fn has_first_masked(&self) -> bool {
        true
    }
    fn penalties(&self) -> bool {
        true
    }
    fn chunk_invariant(&self) -> bool {
        true
    }
    fn has_prepare_features(&self) -> bool {
        false
    }
    fn has_features(&self) -> bool {
        false
    }
    fn has_pieces(&self) -> bool {
        false
    }
    fn has_tree(&self) -> bool {
        false
    }
    fn has_alternatives(&self) -> bool {
        false
    }
    fn alternatives(&mut self, _s: *mut Stream<'_>, _out: &mut [Alternative]) -> Result<usize, Error> {
        Ok(0)
    }
    fn features(
        &mut self,
        _s: *mut Stream<'_>,
        _taps: &[u32],
        _start: u64,
        _count: u32,
    ) -> Result<Features, Error> {
        Err(Error::NoFeatures)
    }
    fn begin(&mut self, _s: *mut Stream<'_>) -> Result<Begun, Error> {
        Err(Error::NoPieces)
    }
}

pub fn make_cfg(drafts: u32, batch_streams: u32, max_draft: u32) -> Config {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.5 * f64::from(w),
        })
        .collect();
    let mut cfg = Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: drafts > 0,
            speculate: drafts > 0,
            drafts,
            window_costs: &costs,
            mtp_step_ms: 0.2,
            plain_guard: false,
            hidden_rows: true,
            batch_rows: 64,
            max_streams: batch_streams,
            draft_streams: true,
            copy_drafts: false,
            ..Model::default()
        },
        16,
        drafts.min(max_draft),
    )
    .unwrap();
    cfg.timed = false;
    cfg.pipelined = false;
    cfg
}

/// Self-contained test rig pairing Config, PagedFake, FixedClock, and Engine.
/// Each part lives in its own Box so the engine's references stay valid when the
/// rig moves.
pub struct Rig {
    /// Dropped first (field order): the engine borrows the three boxes below.
    pub e: Engine<'static>,
    _cfg: Box<Config>,
    pub target: Box<PagedFake>,
    _clock: Box<FixedClock>,
}

impl Rig {
    pub fn create(drafts: u32, batch: u32, pages: u32) -> Box<Rig> {
        let cfg = Box::into_raw(Box::new(make_cfg(drafts, batch, drafts)));
        let target = Box::into_raw(Box::new(PagedFake {
            total_pages: pages,
            ..PagedFake::default()
        }));
        let clock = Box::into_raw(Box::new(FixedClock::default()));
        // Safety: the boxes' allocations stay put when their owning `Box` is
        // reconstructed after init; the rig drops `e` before freeing them.
        let e = unsafe { Engine::init(&*cfg, &mut *target, &mut *clock) };
        Box::new(Rig {
            e,
            // Safety: the pointers came from Box::into_raw just above.
            _cfg: unsafe { Box::from_raw(cfg) },
            target: unsafe { Box::from_raw(target) },
            _clock: unsafe { Box::from_raw(clock) },
        })
    }
}
