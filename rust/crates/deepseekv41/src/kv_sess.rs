//! Session rules over several live slots: pool admission (`admit`), the RAM
//! tier's `Measure`, `dsRows` / `stashRows`.
//!
//! Port of `zig/src/families/deepseek_v41/kv/sess.zig` (102 lines) and its
//! test (`sess.zig:92`). Admission runs on core's ported `session_store::Store`
//! (`planSpill`, `pool.needPages`, `pool.available`).

use tensorfold_core::session_pool::Pool;
use tensorfold_core::session_store::{Hit, Store};

/// Positions past prompt + max_tokens a request may write (verify / draft
/// windows).
///
/// Upstream: `sess.zig:7  pub const slack`.
pub const SLACK: u64 = 64;

/// Upstream: `sess.zig:9  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RequestTooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RequestTooLarge")
    }
}

impl std::error::Error for Error {}

/// A request's admission: `need` pages for its slot, `want` of them new;
/// `wait`: no fit even with every RAM entry gone.
///
/// Upstream: `sess.zig:12  pub const Plan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub need: u32,
    pub want: u32,
    pub wait: bool,
}

/// Pool admission of `prompt` + `max_new` on a `capacity` slot: pages, and the
/// leader-ordered `spills` to evict first.
///
/// Upstream: `sess.zig:15  pub fn admit`.
///
/// # Errors
/// [`Error::RequestTooLarge`] when the request needs more pages than the pool
/// has.
#[allow(clippy::too_many_arguments)]
pub fn admit(
    store: &Store<'_>,
    hit: Option<&Hit>,
    prompt: u64,
    max_new: u64,
    capacity: u64,
    held: &[u32],
    extra: u32,
    spills: &mut Vec<u32>,
) -> Result<Plan, Error> {
    spills.clear();
    let pool = &store.pool;
    let need = pool.book.need_pages(prompt, max_new, capacity, SLACK);
    if need > pool.book.npages {
        return Err(Error::RequestTooLarge);
    }
    // a RAM hit's full pages are shared, not new
    let shared: u32 = match hit {
        Some(h) if h.ram => u32::try_from(h.pos / u64::from(pool.book.page)).unwrap_or(u32::MAX),
        _ => 0,
    };
    let want = need - need.min(shared) + extra;
    if pool.book.available() >= want {
        return Ok(Plan { need, want, wait: false });
    }
    if !store.plan_spill(want, held, spills) {
        spills.clear();
        return Ok(Plan { need, want, wait: true });
    }
    Ok(Plan { need, want, wait: false })
}

/// The snapshot point (last 16-grid point before `n`) if past `cached` and
/// >= 64 tokens; same rule as ced.savePoint.
///
/// Upstream: `sess.zig:32  pub fn savePoint`.
#[must_use]
pub fn save_point(n: u64, cached: u64) -> Option<u64> {
    let s: u64 = if n > 0 { (n - 1) / 16 * 16 } else { 0 };
    if s > cached && s >= 64 { Some(s) } else { None }
}

/// An SWA / DSpark ring row as the snapshot holds it (Records raw: 576 values +
/// 8 scales).
///
/// Upstream: `sess.zig:38  pub const row_bytes`.
pub const ROW_BYTES: u64 = 584;
/// Engram's lookback ids (int64).
///
/// Upstream: `sess.zig:40  pub const lookback`.
pub const LOOKBACK: u64 = 3;
/// the stash rows a slot keeps (`REPLAY - 1`).
///
/// Upstream: `sess.zig:42  pub const keep`.
pub const KEEP: u64 = 127;

/// What a slot's snapshot holds, as sizes (the RAM tier's measure of an
/// entry).
///
/// Upstream: `sess.zig:45  pub const Measure`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Measure {
    /// SWA rings in the snapshot: replay mode the layers below the decoder,
    /// full mode every one
    pub rings: u64,
    /// the SWA window (`cfg.sliding_window`: the rings' rows and the drafter's)
    pub window: u64,
    /// ratio-2 kv sources (their float32 `[2 x head_dim]` carries)
    pub carries: u64,
    pub head_dim: u64,
    pub hidden: u64,
    pub hc: u64,
    /// the drafter's blocks (0: no drafter, nothing of DSpark in the snapshot)
    pub ds_blocks: u64,
    /// CED replay: the stash's rows ride along
    pub replay: bool,
}

impl Measure {
    /// A replay stash row: ced_x `[hc x D]`, ced_out `[D]` bf16, ced_pre /
    /// ced_post `[4]`, ced_comb `[16]` f32, its id.
    ///
    /// Upstream: `sess.zig:61  fn stashRow`.
    #[must_use]
    pub fn stash_row(&self) -> u64 {
        2 * self.hc * self.hidden + 2 * self.hidden + 4 * (4 + 4 + 16) + 8
    }

    /// the entry's bytes at `pos`, with `stash_rows` (`stashRows`) and
    /// `ds_rows` (`dsRows`).
    ///
    /// Upstream: `sess.zig:66  pub fn bytes`.
    #[must_use]
    pub fn bytes(&self, pos: u64, stash_rows: u64, ds_rows: u64) -> u64 {
        let mut n: u64 = 0;
        // swa_values / swa_scales: [rings, rows, 576 | 8] uint8 (none below
        // one row)
        n += self.rings * pos.min(self.window) * ROW_BYTES;
        // the stash (replay: ced_lo int64, then its rows)
        if self.replay {
            n += 8 + stash_rows * self.stash_row();
        }
        // carry: [carries, 2 x head_dim] float32
        if self.carries > 0 {
            n += self.carries * 2 * self.head_dim * 4;
        }
        // lookback [3] and rings (the layer ids) int64
        n += 8 * LOOKBACK + 8 * self.rings;
        // dspark_values / dspark_scales: [blocks, rows, 576 | 8] uint8
        if self.ds_blocks > 0 {
            n += self.ds_blocks * ds_rows * ROW_BYTES;
        }
        n
    }
}

/// The drafter snapshot's rows: `[max(0, pos - window, valid), pos)`; `valid`
/// 0 after a reset, `pos - n` after a restore.
///
/// Upstream: `sess.zig:83  pub fn dsRows`.
#[must_use]
pub fn ds_rows(pos: u64, valid: u64, window: u64) -> u64 {
    pos.saturating_sub((pos.saturating_sub(window)).max(valid))
}

/// The CED stash's rows at `pos` for a stash started at `from`: the last
/// `KEEP` of them.
///
/// Upstream: `sess.zig:88  pub fn stashRows`.
#[must_use]
pub fn stash_rows(pos: u64, from: u64) -> u64 {
    pos.saturating_sub(from.max(pos.saturating_sub(KEEP)))
}

/// Convenience: a core pool's `available()` pages (the book's count).
#[must_use]
pub fn available(pool: &Pool<'_>) -> u32 {
    pool.book.available()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `sess.zig:92`: the measure is the reference's Bounded.nbytes
    /// (golden.py: 96 and >= 128 positions).
    #[test]
    fn measure_matches_bounded_nbytes() {
        let m = Measure {
            rings: 20,
            window: 128,
            carries: 3,
            head_dim: 512,
            hidden: 5120,
            hc: 4,
            ds_blocks: 3,
            replay: true,
        };
        assert_eq!(m.bytes(96, stash_rows(96, 0), ds_rows(96, 0, 128)), 6_227_136);
        assert_eq!(m.bytes(1488, stash_rows(1488, 0), ds_rows(1488, 0, 128)), 8_247_384);
        // a restored slot: the drafter's context from the restored rows on, the
        // stash from its restored first row
        assert_eq!(ds_rows(1696, 1488 - 128, 128), 128);
        assert_eq!(ds_rows(1488, 1488, 128), 0);
        assert_eq!(ds_rows(1528, 1488, 128), 40);
        assert_eq!(stash_rows(1696, 1488 - 127), 127);
        assert_eq!(stash_rows(10, 0), 10);
    }

    /// Port-added: `savePoint`'s 16-grid rule and the constants mirror
    /// `sess.zig:7`..`sess.zig:42`.
    #[test]
    fn save_point_grid_and_constants() {
        assert_eq!(SLACK, 64);
        assert_eq!(ROW_BYTES, 584);
        assert_eq!(LOOKBACK, 3);
        assert_eq!(KEEP, 127);
        assert_eq!(save_point(100, 0), Some(96));
        assert_eq!(save_point(64, 0), None); // (64 - 1) / 16 * 16 = 48 < 64
        assert_eq!(save_point(65, 0), Some(64));
        assert_eq!(save_point(9000, 8000), Some(8992)); // (9000 - 1) / 16 * 16
        assert_eq!(save_point(9000, 8960), Some(8992));
        assert_eq!(save_point(9000, 8992), None); // nothing past cached
        assert_eq!(save_point(0, 0), None);
    }
}
