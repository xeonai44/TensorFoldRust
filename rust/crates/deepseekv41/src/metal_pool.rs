//! TF_DSV41_POOL_TOKENS on Metal: the seats share one pool of positions, each
//! request a contiguous run of blocks.
//!
//! Port of the host-testable parts of `zig/src/families/deepseek_v41/metal/pool.zig`
//! (204 lines), `pool_bufs.zig`'s block geometry (`bytesPerBlock`, `rowsPerBlock`,
//! `spans`, `Bufs.move`, `Bufs.zero`) and `pool_test.zig` / `pool_moves_test.zig`.
//!
//! Gaps: `pool_bufs.Bufs.init`, `shared`, `applyMoves`, `applyZero` and `each`
//! drive `mtl.Buffer` device memory and are not ported; the host byte moves and
//! zeros ([`move_bytes`], [`zero_bytes`]) are kept for the simulation tests.
//! The allocator-failure walk in `pool_test.zig` (`FailingAllocator`) has no
//! Rust equivalent; the test keeps the empty-pool refusals.

use crate::config::Config;

/// Upstream: `pool.zig:7  pub const name`.
pub const NAME: &str = "TF_DSV41_POOL_TOKENS";

/// Positions a block holds (`pool.zig:10  pub const block`).
pub const BLOCK: u32 = 256;

/// Positions a run gives up so its last compressed row stays inside it
/// (`pool.zig:13  pub const slack`).
pub const SLACK: u32 = 2;

/// Bytes of one index key per compressed row (`kv.zig:13  pub const index_key_bytes`).
pub const INDEX_KEY_BYTES: u64 = 68;

/// A seat's blocks `[start, start + blocks)` (`pool.zig:16  pub const Run`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub start: u32,
    pub blocks: u32,
}

impl Run {
    #[must_use]
    pub fn end(self) -> u32 {
        self.start + self.blocks
    }
}

/// A live run moved down to `to` (`pool.zig:23  pub const Move`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub seat: u32,
    pub from: u32,
    pub to: u32,
    pub blocks: u32,
}

/// A placement: the run, the moves to apply before it is used, and its blocks
/// to zero (`pool.zig:26  pub const Plan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub run: Run,
    pub moves: Vec<Move>,
    pub zero: Vec<Run>,
}

/// The pool's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyPool,
    SeatHeld,
    PastPool,
    LaneMemory,
    BadPoolTokens,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::EmptyPool => "EmptyPool",
            Error::SeatHeld => "SeatHeld",
            Error::PastPool => "PastPool",
            Error::LaneMemory => "LaneMemory",
            Error::BadPoolTokens => "BadPoolTokens",
        })
    }
}

impl std::error::Error for Error {}

/// The positions a run of `blocks` blocks holds (`pool.zig:33  pub fn tokensOf`).
#[must_use]
pub fn tokens_of(blocks: u32) -> u64 {
    if blocks == 0 {
        0
    } else {
        u64::from(blocks) * u64::from(BLOCK) - u64::from(SLACK)
    }
}

/// The blocks a run of `tokens` positions takes (`pool.zig:38  pub fn blocksFor`).
#[must_use]
pub fn blocks_for(tokens: u64) -> u64 {
    (tokens + u64::from(SLACK) + u64::from(BLOCK) - 1) / u64::from(BLOCK)
}

/// Upstream: `pool.zig:42  pub const Pool`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pool {
    pub blocks: u32,
    /// each seat's run (None: the seat holds no positions)
    pub runs: Vec<Option<Run>>,
    /// a block that may hold bytes other than zeros
    pub dirty: Vec<bool>,
    moves: Vec<Move>,
    zero: Vec<Run>,
    order: Vec<u32>,
}

impl Pool {
    /// `seats` seats over `blocks` blocks, every block zeroed
    /// (`pool.zig:58  pub fn init`).
    ///
    /// # Errors
    /// [`Error::EmptyPool`] for zero seats or zero blocks.
    pub fn init(seats: u32, blocks: u32) -> Result<Pool, Error> {
        if seats == 0 || blocks == 0 {
            return Err(Error::EmptyPool);
        }
        let n = seats as usize;
        Ok(Pool {
            blocks,
            runs: vec![None; n],
            dirty: vec![false; blocks as usize],
            moves: vec![
                Move {
                    seat: 0,
                    from: 0,
                    to: 0,
                    blocks: 0,
                };
                n
            ],
            zero: vec![Run { start: 0, blocks: 0 }; (blocks / 2 + 1) as usize],
            order: vec![0; n],
        })
    }

    /// The most positions one run holds: the whole pool's (`pool.zig:78  pub fn capacity`).
    #[must_use]
    pub fn capacity(&self) -> u64 {
        tokens_of(self.blocks)
    }

    /// Blocks no seat holds (`pool.zig:83  pub fn free`).
    #[must_use]
    pub fn free(&self) -> u32 {
        let used: u32 = self.runs.iter().flatten().map(|x| x.blocks).sum();
        self.blocks - used
    }

    /// Positions the seats' runs hold now (`pool.zig:91  pub fn held`).
    #[must_use]
    pub fn held(&self) -> u64 {
        self.runs.iter().flatten().map(|x| tokens_of(x.blocks)).sum()
    }

    /// Seat `seat`'s run of `tokens` positions: first fit, else the live runs
    /// slide down (`pool.zig:100  pub fn take`).
    ///
    /// # Errors
    /// [`Error::SeatHeld`], [`Error::PastPool`] or [`Error::LaneMemory`].
    pub fn take(&mut self, seat: u32, tokens: u64) -> Result<Plan, Error> {
        let idx = seat as usize;
        if idx >= self.runs.len() || self.runs[idx].is_some() {
            return Err(Error::SeatHeld);
        }
        if tokens == 0 || tokens > self.capacity() {
            return Err(Error::PastPool);
        }
        let n = u32::try_from(blocks_for(tokens)).map_err(|_| Error::PastPool)?;
        let (at, moves) = if let Some(at) = self.first_fit(n) {
            (at, Vec::new())
        } else {
            if self.free() < n {
                return Err(Error::LaneMemory);
            }
            let moves = self.compact();
            (self.blocks - self.free(), moves)
        };
        let r = Run { start: at, blocks: n };
        self.runs[idx] = Some(r);
        let zero = self.claim(r);
        Ok(Plan { run: r, moves, zero })
    }

    /// Seat `seat`'s run goes back; the blocks its first `written` positions
    /// reach are marked dirty (`pool.zig:118  pub fn give`).
    pub fn give(&mut self, seat: u32, written: u64) {
        let idx = seat as usize;
        if idx >= self.runs.len() {
            return;
        }
        let Some(r) = self.runs[idx] else {
            return;
        };
        self.runs[idx] = None;
        if written == 0 {
            return;
        }
        let reach = (written + u64::from(SLACK)) / u64::from(BLOCK);
        let reach = u32::try_from(reach.saturating_add(1))
            .unwrap_or(u32::MAX)
            .min(r.blocks);
        for b in &mut self.dirty[r.start as usize..(r.start + reach) as usize] {
            *b = true;
        }
    }

    /// The lowest start of `n` free blocks (`pool.zig:131  fn firstFit`).
    fn first_fit(&self, n: u32) -> Option<u32> {
        let mut at: u32 = 0;
        while at.checked_add(n).is_some_and(|e| e <= self.blocks) {
            let mut next: Option<u32> = None;
            for x in self.runs.iter().flatten() {
                if x.start < at + n && at < x.end() {
                    next = Some(next.map_or(x.end(), |cur| cur.max(x.end())));
                }
            }
            match next {
                Some(v) => at = v,
                None => return Some(at),
            }
        }
        None
    }

    /// Every live run slid down in start order; vacated blocks go dirty
    /// (`pool.zig:145  fn compact`).
    fn compact(&mut self) -> Vec<Move> {
        let mut live = 0usize;
        let runs = self.runs.clone();
        for (s, r) in runs.iter().enumerate() {
            if let Some(r) = r {
                let mut i = live;
                while i > 0 && runs[self.order[i - 1] as usize].unwrap().start > r.start {
                    self.order[i] = self.order[i - 1];
                    i -= 1;
                }
                self.order[i] = s as u32;
                live += 1;
            }
        }
        let mut moved = 0usize;
        let mut cursor: u32 = 0;
        for oi in 0..live {
            let s = self.order[oi];
            let r = self.runs[s as usize].unwrap();
            if r.start != cursor {
                self.moves[moved] = Move {
                    seat: s,
                    from: r.start,
                    to: cursor,
                    blocks: r.blocks,
                };
                moved += 1;
                let lo = (cursor + r.blocks).max(r.start);
                for b in &mut self.dirty[lo as usize..r.end() as usize] {
                    *b = true;
                }
                self.runs[s as usize] = Some(Run {
                    start: cursor,
                    blocks: r.blocks,
                });
            }
            cursor += r.blocks;
        }
        self.moves[..moved].to_vec()
    }

    /// The dirty blocks of a new run, coalesced, now counted clean
    /// (`pool.zig:172  fn claim`).
    fn claim(&mut self, r: Run) -> Vec<Run> {
        let mut out = Vec::new();
        let mut b = r.start;
        while b < r.end() {
            if !self.dirty[b as usize] {
                b += 1;
                continue;
            }
            let lo = b;
            while b < r.end() && self.dirty[b as usize] {
                self.dirty[b as usize] = false;
                b += 1;
            }
            out.push(Run {
                start: lo,
                blocks: b - lo,
            });
        }
        out
    }
}

/// The setting as a load takes it (`pool.zig:186  pub const Setting`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setting {
    pub tokens: u64,
    pub blocks: u32,
    pub window: u32,
}

/// The setting checked against `--parallel` seats of `context` positions,
/// writing the refusal into `problem` (`pool.zig:196  pub fn setting`).
///
/// # Errors
/// [`Error::BadPoolTokens`] when the pool is under one block or over all seats.
pub fn setting(
    tokens: Option<u64>,
    seats: u32,
    context: u32,
    problem: &mut String,
) -> Result<Option<Setting>, Error> {
    let Some(t) = tokens else {
        return Ok(None);
    };
    let all = u64::from(seats) * u64::from(context);
    let words: Option<String> = if t < u64::from(BLOCK) {
        Some(format!(
            "{NAME}={t} is less than one block of {BLOCK} positions; give at least {BLOCK}, or unset it for a context window a seat"
        ))
    } else if t > all {
        Some(format!(
            "{NAME}={t} is more than --parallel {seats} x --context {context} = {all} positions; every seat would hold its own window: lower it or unset it"
        ))
    } else {
        None
    };
    if let Some(w) = words {
        *problem = w;
        return Err(Error::BadPoolTokens);
    }
    Ok(Some(Setting {
        tokens: t,
        blocks: u32::try_from(blocks_for(t)).map_err(|_| Error::BadPoolTokens)?,
        window: u32::try_from(t.min(u64::from(context))).map_err(|_| Error::BadPoolTokens)?,
    }))
}

/// The startup line's seat words (`pool.zig:216  pub fn seatWords`).
#[must_use]
pub fn seat_words(slots: u32, limit: u32, s: Option<Setting>, block_bytes: u64) -> String {
    let Some(x) = s else {
        return format!("{slots} slots of {limit} positions");
    };
    let mib = (u64::from(x.blocks) * block_bytes) >> 20;
    format!(
        "{slots} slots sharing a pool of {} positions ({NAME}={}; a request up to {limit}; {} bytes a position, {mib} MiB)",
        tokens_of(x.blocks),
        x.tokens,
        block_bytes / u64::from(BLOCK)
    )
}

/// The refusal when the pool and the slots' own state pass the device's
/// working set (`pool.zig:222  pub fn tooLarge`).
#[must_use]
pub fn too_large(tokens: u64, need: u64, used: u64, limit: u64) -> Option<String> {
    if used + need <= limit {
        return None;
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Some(format!(
        "{NAME}={tokens} needs {:.2} GiB for the pool and the slots beside {:.2} GiB already allocated, past this GPU's {:.2} GiB working set; lower {NAME}",
        gib(need),
        gib(used),
        gib(limit)
    ))
}

/// Compressed rows a block holds at a KV source (`pool_bufs.zig:17  fn rowsPerBlock`).
#[must_use]
pub fn rows_per_block(c: &Config, layer: u32) -> u64 {
    u64::from(BLOCK) / u64::from(c.compress_ratio(layer))
}

/// Bytes a block of positions takes across every KV source's latents and
/// index keys (`pool_bufs.zig:10  pub fn bytesPerBlock`).
#[must_use]
pub fn bytes_per_block(c: &Config) -> u64 {
    let mut n: u64 = 0;
    for l in 0..c.layers {
        if c.is_kv_source(l) {
            n += rows_per_block(c, l) * (u64::from(c.head_dim) * 2 + INDEX_KEY_BYTES);
        }
    }
    n
}

/// The byte spans of `blocks` blocks from block `first` at one KV source:
/// latents, then index keys (`pool_bufs.zig:22  fn spans`).
///
/// # Panics
/// When the block range overflows `usize`.
#[must_use]
pub fn spans(c: &Config, layer: u32, first: u32, blocks: u32) -> [[usize; 2]; 2] {
    let rpb = rows_per_block(c, layer) as usize;
    let r0 = first as usize * rpb;
    let n = blocks as usize * rpb;
    let d = c.head_dim as usize * 2;
    let ik = INDEX_KEY_BYTES as usize;
    [[r0 * d, n * d], [r0 * ik, n * ik]]
}

/// One buffer's span copied to a lower one, overlapping or not
/// (`pool_bufs.zig:96  pub fn move`).
///
/// # Panics
/// When either span leaves `bytes`.
pub fn move_bytes(bytes: &mut [u8], from: [usize; 2], to: [usize; 2]) {
    let (f0, flen) = (from[0], from[1]);
    let (t0, tlen) = (to[0], to[1]);
    assert_eq!(flen, tlen, "a move copies equal spans");
    bytes.copy_within(f0..f0 + flen, t0);
}

/// `bytes[at[0]..at[0]+at[1]]` zeroed (`pool_bufs.zig:100  pub fn zero`).
///
/// # Panics
/// When the span leaves `bytes`.
pub fn zero_bytes(bytes: &mut [u8], at: [usize; 2]) {
    bytes[at[0]..at[0] + at[1]].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(blocks: u32) -> u64 {
        tokens_of(blocks)
    }

    /// Deterministic replica of the random walk's draws (xorshift64*); the
    /// upstream `std.Random.DefaultPrng` stream is not reproduced, only the
    /// distribution and the invariants under test.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, bound: u64) -> u64 {
            if bound == 0 {
                0
            } else {
                self.next() % bound
            }
        }
    }

    #[test]
    fn pool_a_run_of_n_blocks_holds_n_blocks_less_the_slack_and_blocks_for_is_its_inverse() {
        assert_eq!(0, tokens_of(0));
        assert_eq!(u64::from(BLOCK - SLACK), tokens_of(1));
        for n in [1u64, u64::from(BLOCK - 2), u64::from(BLOCK - 1), u64::from(BLOCK), 4096, 262_144, 1_048_576] {
            let b = u32::try_from(blocks_for(n)).expect("fits");
            assert!(tokens_of(b) >= n);
            assert!(b == 1 || tokens_of(b - 1) < n);
        }
        assert!(tokens_of(u32::try_from(blocks_for(1_048_576)).expect("fits")) >= 1_048_576);
    }

    #[test]
    fn pool_four_seats_share_the_pool_a_fifth_run_waits_until_one_goes_back_and_reuses_its_blocks() {
        let mut p = Pool::init(5, 16).expect("pool");
        for s in 0..4u32 {
            let plan = p.take(s, tokens(4)).expect("take");
            assert_eq!(4 * s, plan.run.start);
            assert!(plan.moves.is_empty());
            assert!(plan.zero.is_empty());
        }
        assert_eq!(0, p.free());
        assert_eq!(Err(Error::LaneMemory), p.take(4, 1));
        p.give(1, tokens(4));
        let plan = p.take(4, tokens(4)).expect("take");
        assert_eq!(4, plan.run.start);
        assert_eq!(1, plan.zero.len());
        assert_eq!(Run { start: 4, blocks: 4 }, plan.zero[0]);
    }

    #[test]
    fn pool_a_request_larger_than_the_pool_is_refused_one_as_large_as_it_fits_alone() {
        let mut p = Pool::init(2, 8).expect("pool");
        assert_eq!(Err(Error::PastPool), p.take(0, tokens(8) + 1));
        assert_eq!(Err(Error::PastPool), p.take(0, 0));
        p.take(0, tokens(8)).expect("fits alone");
        assert_eq!(Err(Error::LaneMemory), p.take(1, 1));
        assert_eq!(Err(Error::SeatHeld), p.take(0, 1));
        assert_eq!(Err(Error::SeatHeld), p.take(2, 1));
        p.give(0, 0);
        p.take(1, tokens(8)).expect("now seat 1");
    }

    #[test]
    fn pool_a_long_request_ends_short_ones_take_its_blocks_the_long_ones_turn_comes_when_they_end() {
        let mut p = Pool::init(4, 16).expect("pool");
        p.take(0, tokens(14)).expect("long");
        p.take(1, tokens(2)).expect("short");
        assert_eq!(Err(Error::LaneMemory), p.take(2, tokens(3)));
        p.give(0, tokens(14));
        for s in [2u32, 3] {
            p.take(s, tokens(3)).expect("short after long");
        }
        assert_eq!(Err(Error::LaneMemory), p.take(0, tokens(14)));
        for s in [1u32, 2, 3] {
            p.give(s, 5);
        }
        let plan = p.take(0, tokens(16)).expect("whole pool");
        assert_eq!(0, plan.run.start);
    }

    #[test]
    fn pool_when_the_free_blocks_are_split_live_runs_slide_down_in_start_order_and_the_run_lands_on_top() {
        let mut p = Pool::init(4, 12).expect("pool");
        for s in 0..4u32 {
            p.take(s, tokens(3)).expect("take");
        }
        p.give(0, tokens(3));
        p.give(2, tokens(3));
        let plan = p.take(0, tokens(4)).expect("take");
        assert_eq!(2, plan.moves.len());
        assert_eq!(Move { seat: 1, from: 3, to: 0, blocks: 3 }, plan.moves[0]);
        assert_eq!(Move { seat: 3, from: 9, to: 3, blocks: 3 }, plan.moves[1]);
        assert_eq!(Run { start: 6, blocks: 4 }, plan.run);
        assert_eq!(Some(Run { start: 0, blocks: 3 }), p.runs[1]);
        assert_eq!(Some(Run { start: 3, blocks: 3 }), p.runs[3]);
        assert_eq!(1, plan.zero.len());
        assert_eq!(Run { start: 6, blocks: 4 }, plan.zero[0]);
        for (i, m) in plan.moves.iter().enumerate() {
            for later in &plan.moves[i + 1..] {
                assert!(m.to + m.blocks <= later.from);
            }
        }
        assert_eq!(2, p.free());
    }

    #[test]
    fn pool_only_blocks_a_request_wrote_are_zeroed_for_the_next_and_a_block_is_zeroed_once() {
        let mut p = Pool::init(2, 8).expect("pool");
        p.take(0, tokens(8)).expect("take");
        p.give(0, u64::from(BLOCK) + 10);
        let plan = p.take(1, tokens(3)).expect("take");
        assert_eq!(1, plan.zero.len());
        assert_eq!(Run { start: 0, blocks: 2 }, plan.zero[0]);
        p.give(1, 0);
        let plan = p.take(0, tokens(8)).expect("take");
        assert!(plan.zero.is_empty());
        p.give(0, 1);
        assert!(p.dirty[0] && !p.dirty[1]);
        p.give(0, 0);
    }

    #[test]
    fn pool_a_last_position_on_a_blocks_edge_marks_the_block_holding_its_compressed_row() {
        let mut p = Pool::init(1, 4).expect("pool");
        p.take(0, tokens(4)).expect("take");
        p.give(0, u64::from(BLOCK - SLACK));
        assert!(p.dirty[0] && p.dirty[1] && !p.dirty[2]);
    }

    #[test]
    fn pool_an_interleaved_pattern_of_takes_and_gives_never_loses_a_block_and_never_overlaps_two_runs() {
        let mut p = Pool::init(4, 64).expect("pool");
        let mut rng = Rng(7);
        for _ in 0..2000 {
            let s = (rng.below(4)) as u32;
            if let Some(r) = p.runs[s as usize] {
                p.give(s, rng.below(tokens(r.blocks) + 1));
            } else {
                let want = 1 + rng.below(tokens(40));
                let before = p.free();
                match p.take(s, want) {
                    Ok(plan) => {
                        assert!(tokens_of(plan.run.blocks) >= want);
                        assert_eq!(before - plan.run.blocks, p.free());
                        for z in &plan.zero {
                            assert!(z.start >= plan.run.start && z.end() <= plan.run.end());
                        }
                    }
                    Err(e) => {
                        assert_eq!(Error::LaneMemory, e);
                        assert!(u64::from(before) < blocks_for(want));
                    }
                }
            }
            for (i, a) in p.runs.iter().enumerate() {
                if let Some(x) = a {
                    for y in p.runs[i + 1..].iter().flatten() {
                        assert!(x.end() <= y.start || y.end() <= x.start);
                    }
                }
            }
        }
    }

    #[test]
    fn pool_the_setting_is_refused_by_name_in_words_unset_keeps_a_window_a_seat_a_small_pool_cuts_the_window() {
        let mut why = String::new();
        assert_eq!(Ok(None), setting(None, 4, 1_048_576, &mut why));
        assert_eq!(Err(Error::BadPoolTokens), setting(Some(0), 4, 1_048_576, &mut why));
        assert!(why.contains(NAME) && why.contains("less than one block"));
        assert_eq!(Err(Error::BadPoolTokens), setting(Some(255), 4, 1_048_576, &mut why));
        assert_eq!(
            Err(Error::BadPoolTokens),
            setting(Some(4 * 262_144 + 1), 4, 262_144, &mut why)
        );
        assert!(why.contains("--parallel 4 x --context 262144"));
        let s = setting(Some(1_048_576), 4, 1_048_576, &mut why).expect("ok").expect("set");
        assert_eq!(1_048_576, s.window);
        assert!(tokens_of(s.blocks) >= 1_048_576);
        let small = setting(Some(500_000), 4, 1_048_576, &mut why).expect("ok").expect("set");
        assert_eq!(500_000, small.window);
        let exact = setting(Some(4 * 262_144), 4, 262_144, &mut why).expect("ok").expect("set");
        assert_eq!(262_144, exact.window);
    }

    #[test]
    fn pool_init_refuses_an_empty_pool() {
        assert_eq!(Err(Error::EmptyPool), Pool::init(0, 4));
        assert_eq!(Err(Error::EmptyPool), Pool::init(2, 0));
        // Port gap: the FailingAllocator walk (fail_index 3 -> OutOfMemory) has
        // no Rust equivalent because allocations are infallible here.
    }

    #[test]
    fn pool_unset_the_startup_words_are_the_old_lines_set_they_name_the_pool_the_window_and_the_bytes() {
        let before = format!("{} slots of {} positions", 4, 1_048_576);
        assert_eq!(before, seat_words(4, 1_048_576, None, 2730 * u64::from(BLOCK)));
        let mut why = String::new();
        let s = setting(Some(1_048_576), 4, 1_048_576, &mut why).expect("ok").expect("set");
        let words = seat_words(4, 1_048_576, Some(s), 2730 * u64::from(BLOCK));
        assert_eq!(
            "4 slots sharing a pool of 1048830 positions (TF_DSV41_POOL_TOKENS=1048576; a request up to 1048576; 2730 bytes a position, 2730 MiB)",
            words
        );
    }

    #[test]
    fn pool_a_pool_past_the_working_set_is_refused_by_name_one_that_fits_is_not() {
        assert_eq!(None, too_large(1_048_576, 3 << 30, 100 << 30, 400 << 30));
        let why = too_large(1_048_576, 3 << 30, 399 << 30, 400 << 30).expect("refused");
        assert!(why.starts_with("TF_DSV41_POOL_TOKENS=1048576 needs 3.00 GiB"));
    }

    #[test]
    fn a_blocks_rows_start_256_byte_aligned_in_every_pooled_buffer_at_the_releases_shapes() {
        let c = Config::default();
        for l in 0..c.layers {
            if c.is_kv_source(l) {
                for s in spans(&c, l, 1, 1) {
                    assert_eq!(0, s[0] % 256);
                }
            }
        }
        assert_eq!(2730 * u64::from(BLOCK), bytes_per_block(&c));
    }

    // ---- pool_moves_test.zig ----

    const BPB: usize = 3;

    struct Sim {
        p: Pool,
        bytes: Vec<u8>,
        written: [u32; 8],
    }

    impl Sim {
        fn init(seats: u32, blocks: u32) -> Sim {
            Sim {
                p: Pool::init(seats, blocks).expect("pool"),
                bytes: vec![0; blocks as usize * BPB],
                written: [0; 8],
            }
        }

        fn span(first: u32, blocks: u32) -> [usize; 2] {
            [first as usize * BPB, blocks as usize * BPB]
        }

        fn tag(seat: u32) -> u8 {
            u8::try_from(seat + 1).expect("tag")
        }

        fn take(&mut self, seat: u32, tokens: u64, w: u32) -> Result<Plan, Error> {
            let plan = self.p.take(seat, tokens)?;
            for m in &plan.moves {
                assert!(m.to < m.from);
                move_bytes(&mut self.bytes, Self::span(m.from, m.blocks), Self::span(m.to, m.blocks));
            }
            for z in &plan.zero {
                zero_bytes(&mut self.bytes, Self::span(z.start, z.blocks));
            }
            let r = plan.run;
            let lo = r.start as usize * BPB;
            let hi = (r.start + r.blocks) as usize * BPB;
            for b in &self.bytes[lo..hi] {
                assert_eq!(0, *b);
            }
            let n = w.min(r.blocks);
            self.bytes[lo..lo + n as usize * BPB].fill(Self::tag(seat));
            self.written[seat as usize] = n;
            Ok(plan)
        }

        fn give(&mut self, seat: u32) {
            let n = self.written[seat as usize];
            self.p.give(
                seat,
                if n == 0 {
                    0
                } else {
                    u64::from(n) * u64::from(BLOCK) - u64::from(SLACK)
                },
            );
            self.written[seat as usize] = 0;
        }

        fn check(&self) {
            for (seat, r) in self.p.runs.iter().enumerate() {
                if let Some(x) = r {
                    for b in 0..x.blocks {
                        let want = if b < self.written[seat] {
                            Self::tag(seat as u32)
                        } else {
                            0
                        };
                        let at = (x.start + b) as usize * BPB;
                        for v in &self.bytes[at..at + BPB] {
                            assert_eq!(want, *v);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pool_moves_a_run_that_overlaps_its_own_destination_slides_down_intact() {
        let mut s = Sim::init(3, 12);
        let _ = s.take(0, tokens(2), 2).expect("take");
        let _ = s.take(1, tokens(6), 5).expect("take");
        let _ = s.take(2, tokens(2), 1).expect("take");
        s.give(0);
        let plan = s.take(0, tokens(3), 3).expect("take");
        assert_eq!(2, plan.moves.len());
        assert_eq!(Move { seat: 1, from: 2, to: 0, blocks: 6 }, plan.moves[0]);
        assert_eq!(Run { start: 8, blocks: 3 }, plan.run);
        s.check();
    }

    #[test]
    fn pool_moves_a_moved_seats_writes_are_counted_from_its_new_place_when_it_goes_back() {
        let mut s = Sim::init(3, 10);
        let _ = s.take(0, tokens(4), 4).expect("take");
        let _ = s.take(1, tokens(4), 2).expect("take");
        s.give(0);
        let _ = s.take(2, tokens(5), 0).expect("take");
        assert_eq!(0, s.p.runs[1].expect("seat 1").start);
        s.give(2);
        s.give(1);
        assert!(s.p.dirty[0] && s.p.dirty[1] && s.p.dirty[2]);
        let _ = s.take(0, tokens(10), 0).expect("take");
    }

    #[test]
    fn pool_moves_a_refused_take_changes_no_run_and_no_dirty_block() {
        let mut s = Sim::init(3, 8);
        let _ = s.take(0, tokens(3), 3).expect("take");
        let _ = s.take(1, tokens(3), 1).expect("take");
        s.give(0);
        let runs = s.p.runs.clone();
        let dirty = s.p.dirty.clone();
        assert_eq!(Err(Error::LaneMemory), s.p.take(2, tokens(6)));
        assert_eq!(Err(Error::PastPool), s.p.take(2, tokens(8) + 1));
        assert_eq!(runs, s.p.runs);
        assert_eq!(dirty, s.p.dirty);
        s.check();
    }

    #[test]
    fn pool_moves_random_takes_and_gives_keep_every_live_seats_bytes_and_give_every_new_run_zeros() {
        let mut s = Sim::init(6, 48);
        let mut rng = Rng(11);
        let mut moves: usize = 0;
        for _ in 0..4000 {
            let seat = rng.below(6) as u32;
            if s.p.runs[seat as usize].is_some() {
                s.give(seat);
            } else {
                let want = 1 + rng.below(tokens(20));
                match s.take(seat, want, rng.below(21) as u32) {
                    Ok(plan) => moves += plan.moves.len(),
                    Err(e) => assert_eq!(Error::LaneMemory, e),
                }
            }
            s.check();
        }
        assert!(moves > 0);
    }
}
