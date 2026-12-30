//! The drafter's key rings and a launch's records: row positions, ring rows,
//! selected keys and attention rows.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/dspark_plan.zig`
//! (173 lines): `poolRows`/`ringRow`/`blockRow` (`:13`–`:25`), `Context` and
//! `Run` (`:27`–`:52`), the pure i32 record layout of `Plan` (`:58`–`:65`) and
//! `writeBlockTo` (`:110`–`:139`). Both inline walks (`:142`, `:160`) are
//! mirrored, plus one port-added array-planning walk.
//!
//! Device blocker: `Plan`'s `buf: mtl.Buffer`, `init(device)`, `deinit`,
//! `at`, `ints32`, `refs`, `ingestRefs`, `writeIngest` and `writeBlock` all
//! read or write a Metal buffer and stay out of this host module (no
//! `Ref`/Metal type is ported). `writeBlockTo` already takes the plan's ints
//! from the caller, so its array planning is host-portable; the line-128
//! `DsparkAsk` and line-135 `Meta` records are written as their four/eight
//! i32 fields in place of Zig's native-endian `@ptrCast` `@memcpy` (same
//! bit pattern on a little-endian host).

use crate::config::Config;

/// Rows a decode launch carries at most (`pipelines.zig:25  max_rows`).
pub const MAX_ROWS: usize = 16;

/// Selected keys per attention row (`csa2_attn.zig:8  max_selected`).
pub const MAX_SELECTED: usize = 512;

/// Record offsets in one plan's shared i32 buffer (`Plan` constants,
/// `dspark_plan.zig:58`–`:65`).
pub const POS: usize = 0;
pub const BDEST: usize = MAX_ROWS;
pub const IPOS: usize = 2 * MAX_ROWS;
pub const IDEST: usize = 3 * MAX_ROWS;
pub const META: usize = 4 * MAX_ROWS;
pub const SEL: usize = META + 8 * MAX_ROWS;
pub const ASKS: usize = SEL + MAX_ROWS * MAX_SELECTED;
pub const INTS: usize = ASKS + 4 * MAX_ROWS;

/// The module's array-planning refusals (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRows,
    ContextWidth,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadRows => "BadRows",
            Error::ContextWidth => "ContextWidth",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Rows a slot keeps a stage: its context ring (main keys by position mod
/// window), then the block's own.
///
/// Upstream: `dspark_plan.zig:13  pub fn poolRows`.
#[must_use]
pub fn pool_rows(c: &Config) -> u32 {
    c.window + c.dspark_block
}

/// The pool row of position `p` of slot `slot`'s ring.
///
/// Upstream: `dspark_plan.zig:18  pub fn ringRow`.
#[must_use]
pub fn ring_row(c: &Config, slot: u32, p: u64) -> u32 {
    slot * pool_rows(c) + (p % u64::from(c.window)) as u32
}

/// The pool row of the block's key `i` of slot `slot`.
///
/// Upstream: `dspark_plan.zig:23  pub fn blockRow`.
#[must_use]
pub fn block_row(c: &Config, slot: u32, i: u32) -> u32 {
    slot * pool_rows(c) + c.window + i
}

/// The context positions of a draft block: the first and how many.
///
/// Upstream: `dspark_plan.zig:28  pub const Context`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub first: u64,
    pub count: u32,
}

/// A slot's context: the ingested positions [first, end) of one run (a gap or
/// a rewind before `first` cut it).
///
/// Upstream: `dspark_plan.zig:31  pub const Run`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub first: u64,
    pub end: u64,
}

impl Run {
    /// Rows landing at [start, start + n): a rewind or a gap restarts the run
    /// there; the run then ends after them.
    ///
    /// Upstream: `dspark_plan.zig:36  Run.land`.
    pub fn land(&mut self, start: u64, n: u64) {
        if start > self.end || start < self.first {
            self.first = start;
        }
        self.end = start + n;
    }

    /// A block asked at `p` inside the run: its rows from `p` on were a cut
    /// window's (put back), so it ends at `p`.
    ///
    /// Upstream: `dspark_plan.zig:42  Run.cut`.
    pub fn cut(&mut self, p: u64) {
        if p >= self.first && p < self.end {
            self.end = p;
        }
    }

    /// The context positions of a draft block starting at `p`: at most
    /// `window`, none clobbered by a later row.
    ///
    /// Upstream: `dspark_plan.zig:47  Run.context`.
    #[must_use]
    pub fn context(self, window: u32, p: u64) -> Context {
        let w = u64::from(window);
        let lo = self
            .first
            .max(self.end.saturating_sub(w))
            .max(p.saturating_sub(w));
        let hi = p.min(self.end);
        Context {
            first: lo,
            count: if hi > lo { (hi - lo) as u32 } else { 0 },
        }
    }
}

/// One row's launch record (`csa2_attn.zig:21  pub const Meta`), host mirror
/// of the eight i32 fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Meta {
    pub pos: i32,
    pub wofs: i32,
    pub wbase: i32,
    pub cofs: i32,
    pub ncomp: i32,
    pub rope: i32,
    pub pad: [i32; 2],
}

/// One DSpark ask's bidirectional block-attention record
/// (`csa2_attn.zig:26  pub const DsparkAsk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DsparkAsk {
    pub base: u32,
    pub first_mod: u32,
    pub ctx_count: u32,
    pub start_pos: u32,
}

/// `writeBlock` into `m`, a plan's ints held elsewhere (the plans a launch
/// behind a verify picks from): one slot's selected-key list, ask record,
/// row positions, pool rows and attention rows, with every row of the block
/// sharing the first row's selected-key list.
///
/// Upstream: `dspark_plan.zig:110  Plan.writeBlockTo`.
///
/// # Errors
/// [`Error::BadRows`] for zero rows, more rows than `dspark_block`, a row
/// range past `MAX_ROWS` or a short `m`; [`Error::ContextWidth`] when the
/// context plus the block's non-first keys exceed `MAX_SELECTED`.
///
/// # Panics
/// When a value does not fit its i32/u32 record field, as upstream's checked
/// `@intCast`; `j * n` uses `usize` arithmetic so an overflowing row index
/// refuses with [`Error::BadRows`] instead of trapping.
pub fn write_block_to(
    m: &mut [i32],
    c: &Config,
    j: u32,
    slot: u32,
    start: u64,
    ctx: Run,
    n: u32,
) -> Result<(), Error> {
    if n == 0 || n > c.dspark_block {
        return Err(Error::BadRows);
    }
    let row0 = (j as usize).checked_mul(n as usize).ok_or(Error::BadRows)?;
    if row0 + n as usize > MAX_ROWS || m.len() < INTS {
        return Err(Error::BadRows);
    }
    let cx = ctx.context(c.window, start);
    let list_start = SEL + row0 * MAX_SELECTED;
    {
        let list = &mut m[list_start..list_start + MAX_SELECTED];
        list.fill(-1);
        // the selected keys: the context ring rows by position, then the
        // block's keys but the first (the window's)
        for (t, entry) in list.iter_mut().enumerate().take(cx.count as usize) {
            *entry = ((cx.first + t as u64) % u64::from(c.window)) as i32;
        }
    }
    if cx.count + n - 1 > MAX_SELECTED as u32 {
        return Err(Error::ContextWidth);
    }
    {
        let list = &mut m[list_start..list_start + MAX_SELECTED];
        for i in 1..n as usize {
            list[cx.count as usize + i - 1] = (c.window + i as u32) as i32;
        }
    }
    let base = i32::try_from(slot * pool_rows(c)).expect("pool row base fits i32");
    let drec = DsparkAsk {
        base: slot * pool_rows(c),
        first_mod: u32::try_from(cx.first % u64::from(c.window)).expect("first_mod fits u32"),
        ctx_count: cx.count,
        start_pos: u32::try_from(start).expect("start_pos fits u32"),
    };
    let ask = &mut m[ASKS + 4 * j as usize..][..4];
    ask[0] = drec.base as i32;
    ask[1] = drec.first_mod as i32;
    ask[2] = drec.ctx_count as i32;
    ask[3] = drec.start_pos as i32;
    for i in 0..n as usize {
        let r = row0 + i;
        m[POS + r] = i32::try_from(start + i as u64).expect("position fits i32");
        m[BDEST + r] = i32::try_from(block_row(c, slot, i as u32)).expect("block row fits i32");
        // the window holds one key at artificial position 0 (the block's
        // first); the RoPE row is the row's own
        let rec = Meta {
            pos: 0,
            wofs: base + c.window as i32,
            wbase: 0,
            cofs: base,
            ncomp: i32::try_from(cx.count + n - 1).expect("ncomp fits i32"),
            rope: i32::try_from(start + i as u64).expect("rope fits i32"),
            pad: [0, 0],
        };
        let row = &mut m[META + 8 * r..][..8];
        row[0] = rec.pos;
        row[1] = rec.wofs;
        row[2] = rec.wbase;
        row[3] = rec.cofs;
        row[4] = rec.ncomp;
        row[5] = rec.rope;
        row[6] = rec.pad[0];
        row[7] = rec.pad[1];
        // every row of the block reads the same selected keys from its own
        // list
        if i > 0 {
            m.copy_within(
                list_start..list_start + MAX_SELECTED,
                SEL + r * MAX_SELECTED,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dspark_plan.zig:142  test "a run: contiguous rows extend it, a
    /// gap or a rewind before it restarts it"`.
    #[test]
    fn a_run_contiguous_rows_extend_it_a_gap_or_a_rewind_before_it_restarts_it() {
        let mut r = Run::default();
        r.land(0, 40);
        assert_eq!(0, r.first);
        r.land(40, 5);
        assert_eq!(45, r.end);
        r.land(60, 3); // a gap
        assert_eq!(60, r.first);
        r.land(61, 2); // a rewind inside the run keeps its start
        assert_eq!(60, r.first);
        assert_eq!(63, r.end);
        r.cut(62); // a block asked inside the run: it ends there
        assert_eq!(62, r.end);
        r.cut(70); // past its end, or before its start: no change
        r.cut(10);
        assert_eq!(62, r.end);
    }

    /// Mirrors `dspark_plan.zig:160  test "a context holds at most a window,
    /// none of it clobbered or past the ingested rows"`.
    #[test]
    fn a_context_holds_at_most_a_window_none_of_it_clobbered_or_past_the_ingested_rows() {
        let mut r = Run::default();
        r.land(0, 300);
        let c = r.context(128, 300);
        assert_eq!(172, c.first);
        assert_eq!(128, c.count);
        assert_eq!(0, r.context(128, 0).count);
        // a block asked after a rewind of two positions sees what is before
        // it, from a ring only 300 deep
        let back = r.context(128, 298);
        assert_eq!(172, back.first);
        assert_eq!(126, back.count);
        r.land(0, 10);
        assert_eq!(10, r.context(128, 12).count);
    }

    /// Port-added: `write_block_to` lays out ring/block rows, ask and meta
    /// records, copies the selected-key list to later rows and refuses bad
    /// row counts and over-wide contexts.
    #[test]
    fn port_added_write_block_to_plans_rows_keys_ask_and_meta() {
        let c = Config::default();
        // default window 128, dspark_block 5
        assert_eq!(133, pool_rows(&c));
        assert_eq!(266 + 5, ring_row(&c, 2, 133));
        assert_eq!(266 + 128 + 4, block_row(&c, 2, 4));

        let mut m = vec![0i32; INTS];
        let mut run = Run::default();
        run.land(0, 8);
        write_block_to(&mut m, &c, 1, 2, 8, run, 5).expect("block");
        // j = 1, n = 5 -> rows [5, 10)
        assert_eq!(8, m[POS + 5]);
        assert_eq!(12, m[POS + 9]);
        assert_eq!(266 + 128, m[BDEST + 5]);
        assert_eq!(266 + 128 + 4, m[BDEST + 9]);
        // ask record at asks + 4 * j
        assert_eq!(266, m[ASKS + 4]);
        assert_eq!(0, m[ASKS + 5]);
        assert_eq!(8, m[ASKS + 6]);
        assert_eq!(8, m[ASKS + 7]);
        // meta at row 5: pos 0, wofs base+window, wbase 0, cofs base,
        // ncomp count+n-1 = 12, rope 8, pad 0,0
        assert_eq!(
            &[0, 394, 0, 266, 12, 8, 0, 0],
            &m[META + 8 * 5..META + 8 * 5 + 8]
        );
        assert_eq!(12, m[META + 8 * 9 + 4]);
        assert_eq!(12, m[META + 8 * 9 + 5]);
        // each row r in [5, 10) has 512 selected keys: ring rows 0..7 then
        // block keys 129..132, rest -1
        for r in 5..10 {
            let list = &m[SEL + r * MAX_SELECTED..][..MAX_SELECTED];
            assert_eq!(&[0, 1, 2, 3, 4, 5, 6, 7, 129, 130, 131, 132], &list[..12]);
            assert!(list[12..].iter().all(|&x| x == -1));
        }

        // refusals: n 0 / past dspark_block / row range past MAX_ROWS /
        // short buffer
        assert_eq!(
            Err(Error::BadRows),
            write_block_to(&mut m, &c, 0, 0, 0, run, 0)
        );
        assert_eq!(
            Err(Error::BadRows),
            write_block_to(&mut m, &c, 0, 0, 0, run, 6)
        );
        assert_eq!(
            Err(Error::BadRows),
            write_block_to(&mut m, &c, 4, 0, 0, run, 5)
        );
        let mut short = vec![0i32; INTS - 1];
        assert_eq!(
            Err(Error::BadRows),
            write_block_to(&mut short, &c, 0, 0, 0, run, 5)
        );
        // a context that fills the list plus four block keys is too wide
        let mut wide = c;
        wide.window = 512;
        let mut m = vec![0i32; INTS];
        let mut r = Run::default();
        r.land(0, 512);
        assert_eq!(
            Err(Error::ContextWidth),
            write_block_to(&mut m, &wide, 0, 0, 512, r, 5)
        );
    }
}
