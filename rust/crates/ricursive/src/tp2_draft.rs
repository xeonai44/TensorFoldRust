//! Host pieces of Ripple's DFlash2 drafter: stream contexts, the selector chain
//! walk and the context-absorb planner.
//!
//! Port of the host half of `zig/src/families/ricursive/tp2_draft.zig`
//! (`work_bytes`, `hold_streams`, `max_block`, `Ctx`, `Ctx.fresh`, `Draft.tkWords`,
//! `Draft.chain`, the `Draft.absorb` span clamp and the `prior` acceptance).
//! CUDA buffers, weight loading, kernels, graph timing and the drafter
//! contract's device passes need a driver and are not part of this slice.

/// cuBLASLt's workspace for the drafter's matmuls.
pub const WORK_BYTES: usize = 32 << 20;
/// Streams one hold runs together (a round's others go in further holds), and
/// the widest block.
pub const HOLD_STREAMS: usize = 4;
pub const MAX_BLOCK: usize = 16;
/// Candidates a row keeps at most (the selector's top-k), and the logits a
/// top-k slice block takes.
pub const MOST_TOPK: usize = 64;
pub const TOPK_SLICE: usize = 2048;
pub const SLICES_MOST: usize = 64;

/// Acceptance by depth until a stream has its own (a prior: the round loop
/// replaces it with what it measures).
///
/// Upstream: `tp2_draft.zig:503  const prior`.
pub const PRIOR: [f64; 15] = [
    0.8, 0.7, 0.62, 0.56, 0.5, 0.46, 0.42, 0.39, 0.36, 0.34, 0.32, 0.3, 0.28, 0.27, 0.26,
];

/// Rank slices a rank's top-k covers for `vocab`.
///
/// Upstream: `tp2_draft_load.zig:285  pub fn slices`.
#[must_use]
pub fn slices(vocab: usize) -> usize {
    vocab.div_ceil(TOPK_SLICE)
}

/// A stream's context: its layers' key and value rings over positions
/// `[begin, end)`, and the chain it holds. `ring` is the device address of its
/// ring buffer (0 when a context is kept on the host only).
///
/// Upstream: `tp2_draft.zig:19  pub const Ctx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ctx {
    pub ring: usize,
    pub id: i32,
    pub begin: u64,
    pub end: u64,
    pub held: [u32; MAX_BLOCK],
    pub held_n: usize,
}

impl Ctx {
    /// A context with an id and ring and an empty chain.
    #[must_use]
    pub fn new(ring: usize, id: i32) -> Ctx {
        Ctx {
            ring,
            id,
            begin: 0,
            end: 0,
            held: [0; MAX_BLOCK],
            held_n: 0,
        }
    }

    /// The context emptied for a new stream; it keeps its ring and the id rank
    /// 1 knows it by.
    ///
    /// Upstream: `tp2_draft.zig:28  fn fresh`.
    #[must_use]
    pub fn fresh(self) -> Ctx {
        Ctx {
            ring: self.ring,
            id: self.id,
            begin: 0,
            end: 0,
            held: [0; MAX_BLOCK],
            held_n: 0,
        }
    }
}

/// A rank's top-k words for `rows` rows: values then ids over its vocabulary
/// share's slices.
///
/// Upstream: `tp2_draft.zig:115  fn tkWords`.
#[must_use]
pub fn tk_words(rows: usize, vocab: usize, world: usize, topk: usize) -> usize {
    let _ = world;
    2 * rows * slices(vocab) * topk
}

fn bf(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainError {
    ShortBuffer,
    OutOfRange,
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ChainError {}

/// Rows `row0..` of the last hold (`rows` in all): each row's best candidate
/// after the one before (the selector).
///
/// Port of `tp2_draft.zig:320  fn chain`; the device buffers are slices here.
///
/// # Errors
/// [`ChainError`] when an input slice is too short or an index is past it.
#[allow(clippy::too_many_arguments)]
pub fn chain(
    rows: usize,
    row0: usize,
    pending: u32,
    out: &mut [u32],
    tkh: &[u32],
    hp: &[f32],
    predecessor: &[u16],
    successor: &[u16],
    world: usize,
    topk: usize,
    vocab: usize,
    selector_rank: usize,
) -> Result<(), ChainError> {
    let sr = slices(vocab) * topk;
    let tw = tk_words(rows, vocab, world, topk);
    if tkh.len() < world * tw || hp.len() < rows * selector_rank {
        return Err(ChainError::ShortBuffer);
    }
    let per = world * sr;
    if per > 2 * SLICES_MOST * MOST_TOPK {
        return Err(ChainError::OutOfRange);
    }
    let mut pred = pending as usize;
    for (r, o) in out.iter_mut().enumerate() {
        let mut vals = vec![0.0f32; per];
        let mut toks = vec![0i32; per];
        for q in 0..world {
            let base = q * tw + (row0 + r) * sr;
            for j in 0..sr {
                vals[q * sr + j] = f32::from_bits(tkh[base + j]);
                let t = tkh[base + tw / 2 + j] as i32;
                toks[q * sr + j] = if t < 0 {
                    -1
                } else {
                    t + (q * vocab) as i32
                };
            }
        }
        let hp_row = &hp[(row0 + r) * selector_rank..][..selector_rank];
        let mut order: Vec<u16> = (0..per as u16).collect();
        order.sort_by(|&a, &b| {
            let a = a as usize;
            let b = b as usize;
            if toks[a] < 0 || toks[b] < 0 {
                if toks[b] < 0 && toks[a] >= 0 {
                    std::cmp::Ordering::Less
                } else if toks[a] < 0 && toks[b] >= 0 {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            } else if vals[a] > vals[b] {
                std::cmp::Ordering::Less
            } else if vals[a] < vals[b] {
                std::cmp::Ordering::Greater
            } else {
                toks[a].cmp(&toks[b])
            }
        });
        let mut best_score = f32::NEG_INFINITY;
        let mut best = pending;
        for &e in &order[..topk.min(per)] {
            let e = e as usize;
            if toks[e] < 0 {
                break;
            }
            let cand = toks[e] as usize;
            if pred >= vocab || cand >= vocab {
                return Err(ChainError::OutOfRange);
            }
            let mut edge: f32 = 0.0;
            for (k, &h) in hp_row.iter().enumerate().take(selector_rank) {
                let p = predecessor
                    .get(pred * selector_rank + k)
                    .ok_or(ChainError::OutOfRange)?;
                let s = successor
                    .get(cand * selector_rank + k)
                    .ok_or(ChainError::OutOfRange)?;
                edge += bf(*p) * h * bf(*s);
            }
            let score = vals[e] + edge;
            if score > best_score {
                best_score = score;
                best = cand as u32;
            }
        }
        *o = best;
        pred = best as usize;
    }
    Ok(())
}

/// One chunk of the absorb plan: `start` and `rows`, with the context's new
/// `begin` the plan header would carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbsorbChunk {
    pub start: u64,
    pub rows: u64,
    pub begin: u64,
}

/// Rank 0's absorb span: target rows `[start, start + n)` of tap slot `slot`
/// into the context (rows past the widest window dropped). Returns the plan's
/// chunks and updates the context's `begin`/`end`.
///
/// Port of `tp2_draft.zig:195  fn absorb`.
///
/// # Errors
/// [`ChainError::OutOfRange`] when `ring_rows < block` or `max_rows == 0`.
pub fn plan_absorb(
    ring_rows: usize,
    block: usize,
    max_rows: u64,
    x: &mut Ctx,
    start_: u64,
    n_: u64,
) -> Result<Vec<AbsorbChunk>, ChainError> {
    if ring_rows < block || max_rows == 0 {
        return Err(ChainError::OutOfRange);
    }
    let most = (ring_rows - block) as u64;
    let mut start = start_;
    let mut n = n_;
    let mut out = Vec::new();
    if n == 0 {
        return Ok(out);
    }
    if start < x.end {
        x.end = start;
    }
    if start > x.end || x.begin > start {
        x.begin = start; // a gap (a resumed prompt): the context starts here
    }
    if n > most {
        start += n - most;
        n = most;
        x.begin = start;
    }
    while n > 0 {
        let rows = n.min(max_rows);
        if start + rows > x.begin + most {
            x.begin = start + rows - most;
        }
        out.push(AbsorbChunk {
            start,
            rows,
            begin: x.begin,
        });
        x.end = start + rows;
        start += rows;
        n -= rows;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2_draft.zig:505  test "the drafter's paths compile on the host"`.
    /// Adaptation: the device `Draft` is a gap here; the host surface (constants,
    /// prior, slices and context helpers) compiles and carries the published
    /// geometry.
    #[test]
    fn the_drafters_host_surface_compiles() {
        assert_eq!(WORK_BYTES, 32 << 20);
        assert_eq!(HOLD_STREAMS, 4);
        assert_eq!(MAX_BLOCK, 16);
        assert_eq!(PRIOR.len(), 15);
        assert_eq!(slices(100_352), 49);
        assert_eq!(tk_words(2, 100_352, 2, 32), 2 * 2 * 49 * 32);
        let x = Ctx::new(0x1000, 1);
        assert_eq!(x.ring, 0x1000);
        assert_eq!(x.id, 1);
    }

    /// Upstream: `tp2_draft.zig:514  test "two reopened drafter contexts keep their own ids, so rank 1 keeps their rings apart"`.
    #[test]
    fn two_reopened_drafter_contexts_keep_their_own_ids_so_rank_1_keeps_their_rings_apart() {
        let made = |ring: usize, id: i32, begin: u64, end: u64, held_n: usize| {
            let mut c = Ctx::new(ring, id);
            c.begin = begin;
            c.end = end;
            c.held_n = held_n;
            c
        };
        let a = made(0, 1, 3, 9, 2).fresh();
        let b = made(0, 2, 0, 5, 0).fresh();
        assert_eq!(a.id, 1);
        assert_eq!(b.id, 2);
        assert_eq!(a.end, 0);
        assert_eq!(a.begin, 0);
        assert_eq!(a.held_n, 0);
        assert_eq!(b.ring, 0);
    }

    /// Port-added: the absorb planner clamps past the widest window and splits
    /// at `max_rows`, and the selector walk scores valid candidates first.
    #[test]
    fn port_added_absorb_plan_and_selector_walk() {
        let mut x = Ctx::new(0, 1);
        // ring_rows 32, block 16 -> most 16; 20 rows from 100 keeps the last 16
        let plan = plan_absorb(32, 16, 8, &mut x, 100, 20).unwrap();
        assert_eq!(
            plan,
            vec![
                AbsorbChunk {
                    start: 104,
                    rows: 8,
                    begin: 104
                },
                AbsorbChunk {
                    start: 112,
                    rows: 8,
                    begin: 104
                }
            ]
        );
        assert_eq!(x.begin, 104);
        assert_eq!(x.end, 120);

        // world 1, vocab 4 (1 slice), topk 2, selector rank 1; predecessor/successor identity.
        let vocab = 4usize;
        let topk = 2usize;
        let rows = 1usize;
        let tw = tk_words(rows, vocab, 1, topk);
        let mut tkh = vec![0u32; tw];
        tkh[0] = 3.0f32.to_bits();
        tkh[1] = 2.0f32.to_bits();
        tkh[tw / 2] = 1u32;
        tkh[tw / 2 + 1] = 2u32;
        let hp = [1.0f32];
        let ids: Vec<u16> = (0..vocab)
            .map(|i| {
                if i == 1 {
                    (0.5f32.to_bits() >> 16) as u16
                } else {
                    0
                }
            })
            .collect();
        let mut succ = vec![0u16; vocab];
        // bf16 1.0 as a row of successor weights: 0x3f80
        let one_bf = (1.0f32.to_bits() >> 16) as u16;
        succ[1] = one_bf;
        let mut out = [0u32; 1];
        chain(
            1, 0, 0, &mut out, &tkh, &hp, &ids, &succ, 1, topk, vocab, 1,
        )
        .unwrap();
        // candidate 1: 3.0 + 0.5*1.0 = 3.5 beats candidate 2: 2.0 + 0
        assert_eq!(out[0], 1);
    }
}
