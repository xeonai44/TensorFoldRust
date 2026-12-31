//! Ripple's forward on CUDA: cache sizing, scratch placement and round row
//! staging.
//!
//! Port of the host arithmetic of `zig/src/families/ricursive/cuda_model.zig`
//! (`pagesOf`, `Cache`, `Span`, `slotBytes`, `Arena.bytes`, `Bufs`,
//! `bufSizes`, `place`, `Host`, `fill`, `openBytes`). Device buffers, kernels,
//! attention launches and graph capture need a driver and are not part of this
//! slice.

use crate::config::Config;

/// A prompt forward's rows at most (a chunk).
pub const PROMPT_ROWS: usize = 2048;
/// A sliding layer's ring: the window's keys before a chunk and the chunk's own
/// (window - 1 + 2,048, to 128s).
pub const RING_ROWS: usize = 3072;
/// Positions a global layer's page holds.
pub const PAGE_TOKENS: usize = 512;
/// Rows the head writes at once for a chunk's every-row logits.
pub const HEAD_ROWS: usize = 128;
/// A one-row round's rows: the round maximum of the CLI and the one-stream
/// backend (one-row chain decode).
pub const DECODE_ROWS: usize = 1;
/// Device offsets start on 256 bytes (the row kernels read 16-byte chunks).
pub const BUFFER_ALIGN: usize = 256;

/// The pages a slot's global layer holds: the context in whole pages.
///
/// Upstream: `cuda_model.zig:112  pub fn pagesOf`.
#[must_use]
pub fn pages_of(context: usize) -> usize {
    context.div_ceil(PAGE_TOKENS)
}

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// One slot's caches: a sliding layer's K and V rings, a global layer's K and V
/// pages for `context`.
///
/// Upstream: `cuda_model.zig:122  pub fn slotBytes`.
#[must_use]
pub fn slot_bytes(c: &Config, context: usize) -> usize {
    let kvw = c.kv_width();
    let g = c.globals();
    (c.layers - g) * 2 * RING_ROWS * kvw * 2 + g * 2 * pages_of(context) * PAGE_TOKENS * kvw * 2
}

/// Every slot's caches in one buffer, a layer at a time, then the page table.
///
/// Upstream: `cuda_model.zig:132  Arena.bytes`.
#[must_use]
pub fn arena_bytes(c: &Config, context: usize, slots: usize) -> usize {
    slots * slot_bytes(c, context) + align_up(slots * pages_of(context) * 4, BUFFER_ALIGN)
}

/// One stream's rows in a round: `tokens` consecutive positions from p0 in its
/// slot.
///
/// Upstream: `cuda_model.zig:37  pub const Chain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chain {
    pub slot: usize,
    pub p0: usize,
    pub tokens: usize,
}

/// A round's rows on the host: positions and slots (int32 for the kernels,
/// usize for the plan), the call table.
///
/// Upstream: `cuda_model.zig:174  const Host` (the row buffers).
pub struct Host<'a> {
    pub pos: &'a mut [i32],
    pub slot: &'a mut [i32],
    pub at: &'a mut [usize],
    pub ctab: &'a mut [i32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardError {
    ForwardRows,
    NoSuchSlot,
    PastContext,
    SlotTwice,
    UnsupportedRicursiveCudaShape,
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ForwardError {}

/// Checks a round's chains against `ids` and fills the host rows: chain j's rows
/// in order, each slot at most once.
///
/// Upstream: `cuda_model.zig:179  fn fill`.
///
/// # Errors
/// [`ForwardError`] naming the refusal.
pub fn fill(
    h: &mut Host<'_>,
    table: &[i32],
    per_slot: usize,
    slots: usize,
    context: usize,
    chains: &[Chain],
    n: usize,
) -> Result<(), ForwardError> {
    if n == 0 || n > h.pos.len() {
        return Err(ForwardError::ForwardRows);
    }
    let mut r = 0usize;
    for (j, ch) in chains.iter().enumerate() {
        if ch.slot >= slots {
            return Err(ForwardError::NoSuchSlot);
        }
        if ch.tokens == 0 || ch.tokens > n - r {
            return Err(ForwardError::ForwardRows);
        }
        if ch.p0 > context || ch.tokens > context - ch.p0 {
            return Err(ForwardError::PastContext);
        }
        for o in &chains[..j] {
            if o.slot == ch.slot {
                return Err(ForwardError::SlotTwice);
            }
        }
        for (row, p) in (r..r + ch.tokens).zip(ch.p0..) {
            h.pos[row] = p as i32;
            h.slot[row] = ch.slot as i32;
            h.at[row] = p;
            h.ctab[row * per_slot..(row + 1) * per_slot]
                .copy_from_slice(&table[ch.slot * per_slot..(ch.slot + 1) * per_slot]);
        }
        r += ch.tokens;
    }
    if r != n {
        return Err(ForwardError::ForwardRows);
    }
    Ok(())
}

/// The shape and bounds `Model.init` (`cuda_model.zig:154`–`:157`) refuses
/// before allocating any device buffer.
///
/// Upstream: `cuda_model.zig:152  pub fn init` (the host checks).
///
/// # Errors
/// [`ForwardError::UnsupportedRicursiveCudaShape`], [`ForwardError::PastContext`]
/// or [`ForwardError::ForwardRows`] as upstream names them.
pub fn init_check(
    c: &Config,
    context: usize,
    slots: usize,
    round_rows: usize,
) -> Result<(), ForwardError> {
    if c.window == 0 || c.window - 1 + PROMPT_ROWS > RING_ROWS {
        return Err(ForwardError::UnsupportedRicursiveCudaShape);
    }
    if context == 0 || context > crate::config::MAX_CONTEXT {
        return Err(ForwardError::PastContext);
    }
    if round_rows == 0
        || round_rows > PROMPT_ROWS
        || round_rows > context
        || slots == 0
        || slots * pages_of(context) > i32::MAX as usize
    {
        return Err(ForwardError::ForwardRows);
    }
    Ok(())
}

/// The bounds of `Model.prompt` (`cuda_model.zig:300`–`:304`): a nonempty
/// prompt chunk of at most `prompt_rows` rows in a live slot within `context`.
///
/// # Errors
/// [`ForwardError`] naming the refusal.
pub fn prompt_check(
    slot: usize,
    p0: usize,
    n: usize,
    slots: usize,
    context: usize,
) -> Result<(), ForwardError> {
    if n == 0 || n > PROMPT_ROWS {
        return Err(ForwardError::ForwardRows);
    }
    if slot >= slots {
        return Err(ForwardError::NoSuchSlot);
    }
    if p0 > context || n > context - p0 {
        return Err(ForwardError::PastContext);
    }
    Ok(())
}

/// The bounds of `Model.headRows` (`cuda_model.zig:383`–`:384`): 1 to
/// `head_rows` head rows.
///
/// # Errors
/// [`ForwardError::ForwardRows`] when `rows` is empty or past `head_rows`.
pub fn head_rows_check(rows: usize) -> Result<(), ForwardError> {
    if rows == 0 || rows > HEAD_ROWS {
        return Err(ForwardError::ForwardRows);
    }
    Ok(())
}

/// The bounds of `Model.rowLogits` (`cuda_model.zig:390`–`:391`): 1 to
/// `round_rows` rows.
///
/// # Errors
/// [`ForwardError::ForwardRows`] when `rows` is empty or past `round_rows`.
pub fn row_logits_check(rows: usize, round_rows: usize) -> Result<(), ForwardError> {
    if rows == 0 || rows > round_rows {
        return Err(ForwardError::ForwardRows);
    }
    Ok(())
}

/// The bounds of `Model.reset` (`cuda_model.zig:197`–`:198`): a live slot.
///
/// # Errors
/// [`ForwardError::NoSuchSlot`] when `slot >= slots`.
pub fn reset_check(slot: usize, slots: usize) -> Result<(), ForwardError> {
    if slot >= slots {
        return Err(ForwardError::NoSuchSlot);
    }
    Ok(())
}

/// The forward's scratch for `prompt_rows` rows (a round's at most), each at its
/// own 256-byte boundary.
///
/// Upstream: `cuda_model.zig:44  const Bufs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bufs {
    pub resid: u64,
    pub v0: u64,
    pub x: u64,
    pub vx: u64,
    pub y: u64,
    pub qkg: u64,
    pub v: u64,
    pub q: u64,
    pub att: u64,
    pub g: u64,
    pub gu: u64,
    pub act: u64,
    pub up: u64,
    pub ids: u64,
    pub pos: u64,
    pub slot: u64,
    pub inv: u64,
    pub wscr: u64,
    pub part: u64,
    pub logits: u64,
    pub rows: u64,
    pub ctab: u64,
}

/// One buffer's byte size (the `bufSizes` fields in place order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufSizes {
    pub resid: usize,
    pub v0: usize,
    pub x: usize,
    pub vx: usize,
    pub y: usize,
    pub qkg: usize,
    pub v: usize,
    pub q: usize,
    pub att: usize,
    pub g: usize,
    pub gu: usize,
    pub act: usize,
    pub up: usize,
    pub ids: usize,
    pub pos: usize,
    pub slot: usize,
    pub inv: usize,
    pub wscr: usize,
    pub part: usize,
    pub logits: usize,
    pub rows: usize,
    pub ctab: usize,
}

/// The scratch for rounds of at most `round` rows over slots of `per_slot`
/// pages.
///
/// Upstream: `cuda_model.zig:66  fn bufSizes`.
#[must_use]
pub fn buf_sizes(c: &Config, part: usize, round: usize, per_slot: usize) -> BufSizes {
    let r = PROMPT_ROWS;
    let h = c.hidden;
    let q = c.query_width();
    let f = c.intermediate;
    let qkg = 2 * q + c.kv_width();
    BufSizes {
        resid: r * h * 2,
        v0: r * h * 2,
        x: r * h * 2,
        vx: r * h * 2,
        y: r * h * 2,
        qkg: r * qkg * 2,
        v: r * c.kv_width() * 2,
        q: r * q * 2,
        att: r * q * 2,
        g: r * q * 2,
        gu: r * 2 * f * 2,
        act: r * f * 2,
        up: r * f * 2,
        ids: r * 4,
        pos: round * 4,
        slot: round * 4,
        inv: crate::config::HEAD_DIM / 2 * 4,
        wscr: 16, // window attention's d=128 scratch
        part,
        logits: c.vocab * 2,
        rows: HEAD_ROWS.max(round) * c.vocab * 2,
        ctab: round * per_slot * 4,
    }
}

/// Each buffer's offset from `base` in field order; returns the bytes they span.
///
/// Upstream: `cuda_model.zig:95  fn place`.
#[must_use]
pub fn place(sizes: &BufSizes, base: u64) -> (Bufs, usize) {
    let mut at = 0usize;
    let mut out = Bufs::default();
    macro_rules! put {
        ($($name:ident),* $(,)?) => {
            $(
                out.$name = base + at as u64;
                at = align_up(at + sizes.$name, BUFFER_ALIGN);
            )*
        };
    }
    put!(
        resid, v0, x, vx, y, qkg, v, q, att, g, gu, act, up, ids, pos, slot, inv, wscr, part,
        logits, rows, ctab
    );
    (out, at)
}

/// The device bytes init allocates beside the weights: scratch, `slots` slots'
/// caches, global decode for `round`.
///
/// Upstream: `cuda_model.zig:243  pub fn openBytes` (with the lane part bytes).
#[must_use]
pub fn open_bytes(
    c: &Config,
    part_bytes: usize,
    context: usize,
    slots: usize,
    round_rows: usize,
) -> usize {
    let sizes = buf_sizes(c, part_bytes, round_rows, pages_of(context));
    let (_, scratch) = place(&sizes, 0);
    scratch
        + arena_bytes(c, context, slots)
        + crate::cuda_attn::global_decode_bytes(round_rows, context)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release() -> Config {
        let mut c = crate::config::parse(crate::config::FIXTURE).unwrap();
        c.fp4_mlp = true;
        c
    }

    /// Upstream: `cuda_model.zig:539  test "ricursive cuda caches: 64 rings of 3,072 rows, 16 layers' pages for the context; slots side by side"`.
    #[test]
    fn ricursive_cuda_caches_64_rings_of_3072_rows_16_layers_pages_for_the_context_slots_side_by_side() {
        let c = release();
        assert_eq!(c.globals(), 16);
        let ring = 64 * 2 * 3072 * 1024 * 2;
        assert_eq!(
            arena_bytes(&c, 32768, 1),
            ring + 16 * 2 * 64 * 512 * 1024 * 2 + 256
        );
        assert_eq!(
            arena_bytes(&c, 4096 + 1, 1),
            ring + 16 * 2 * 9 * 512 * 1024 * 2 + 256
        );
        assert_eq!(
            arena_bytes(&c, 32768, 4),
            4 * slot_bytes(&c, 32768) + 4 * 64 * 4
        );
        assert!(c.window - 1 + PROMPT_ROWS <= RING_ROWS);
    }

    /// Upstream: `cuda_model.zig:549  test "ricursive cuda scratch: every buffer on 256 bytes, about 1 GiB for 2,048 rows"`.
    #[test]
    fn ricursive_cuda_scratch_every_buffer_on_256_bytes_about_1_gib_for_2048_rows() {
        let c = release();
        let sizes = buf_sizes(&c, 1 << 20, 1, 64);
        let (b, total) = place(&sizes, 4096);
        for off in [
            b.resid, b.v0, b.x, b.vx, b.y, b.qkg, b.v, b.q, b.att, b.g, b.gu, b.act, b.up,
            b.ids, b.pos, b.slot, b.inv, b.wscr, b.part, b.logits, b.rows, b.ctab,
        ] {
            assert_eq!(off % BUFFER_ALIGN as u64, 0);
        }
        assert_eq!(b.resid, 4096);
        assert!(b.rows > b.logits && b.logits > b.part);
        assert!(total > 1_000_000_000 && total < 1_200_000_000);
        let wide_sizes = buf_sizes(&c, 0, 256, 64);
        assert_eq!(wide_sizes.rows, 256 * c.vocab * 2);
        assert_eq!(wide_sizes.ctab, 256 * 64 * 4);
    }

    /// Upstream: `cuda_model.zig:564  test "ricursive cuda round rows: chains in order, each row its slot's table row; a slot twice or a short round refused"`.
    #[test]
    fn ricursive_cuda_round_rows_chains_in_order_each_row_its_slots_table_row_a_slot_twice_or_a_short_round_refused()
    {
        const PER: usize = 3;
        let table: Vec<i32> = (0..4 * PER as i32).collect();
        let mut pos = [0i32; 8];
        let mut slot = [0i32; 8];
        let mut at = [0usize; 8];
        let mut ctab = [0i32; 8 * PER];
        let mut h = Host {
            pos: &mut pos,
            slot: &mut slot,
            at: &mut at,
            ctab: &mut ctab,
        };
        fill(
            &mut h,
            &table,
            PER,
            4,
            1536,
            &[
                Chain {
                    slot: 2,
                    p0: 510,
                    tokens: 3,
                },
                Chain {
                    slot: 0,
                    p0: 7,
                    tokens: 1,
                },
            ],
            4,
        )
        .unwrap();
        assert_eq!(&pos[..4], &[510, 511, 512, 7]);
        assert_eq!(&slot[..4], &[2, 2, 2, 0]);
        assert_eq!(&at[..4], &[510, 511, 512, 7]);
        assert_eq!(
            &ctab[..4 * PER],
            &[6, 7, 8, 6, 7, 8, 6, 7, 8, 0, 1, 2]
        );
        let bad = |chains: &[Chain], n| {
            let mut pos = [0i32; 8];
            let mut slot = [0i32; 8];
            let mut at = [0usize; 8];
            let mut ctab = [0i32; 8 * PER];
            let mut h = Host {
                pos: &mut pos,
                slot: &mut slot,
                at: &mut at,
                ctab: &mut ctab,
            };
            fill(&mut h, &table, PER, 4, 1536, chains, n)
        };
        assert_eq!(
            bad(
                &[
                    Chain { slot: 1, p0: 0, tokens: 1 },
                    Chain { slot: 1, p0: 1, tokens: 1 },
                ],
                2
            ),
            Err(ForwardError::SlotTwice)
        );
        assert_eq!(
            bad(&[Chain { slot: 1, p0: 0, tokens: 2 }], 3),
            Err(ForwardError::ForwardRows)
        );
        assert_eq!(
            bad(&[Chain { slot: 1, p0: 0, tokens: 9 }], 9),
            Err(ForwardError::ForwardRows)
        );
        assert_eq!(
            bad(&[Chain { slot: 4, p0: 0, tokens: 1 }], 1),
            Err(ForwardError::NoSuchSlot)
        );
        assert_eq!(
            bad(&[Chain { slot: 3, p0: 1535, tokens: 2 }], 2),
            Err(ForwardError::PastContext)
        );
    }

    /// Port-added host subset of `cuda_model.zig:585  test "ricursive cuda forward type-checks against the kernels' wrappers"`:
    /// the type-check walk itself is compile-only (`refAllDecls`), so this
    /// mirrors the forward's host bounds `Model.init`/`prompt`/`headRows`/`rowLogits`/`reset`
    /// check before any device call.
    #[test]
    fn port_added_forward_host_bounds_match_the_device_preconditions() {
        let c = release();
        assert_eq!(init_check(&c, 32768, 1, 128), Ok(()));
        let mut bad = c.clone();
        bad.window = 0;
        assert_eq!(
            init_check(&bad, 32768, 1, 128),
            Err(ForwardError::UnsupportedRicursiveCudaShape)
        );
        let mut bad = c.clone();
        bad.window = RING_ROWS - PROMPT_ROWS + 2;
        assert_eq!(
            init_check(&bad, 32768, 1, 128),
            Err(ForwardError::UnsupportedRicursiveCudaShape)
        );
        assert_eq!(init_check(&c, 0, 1, 128), Err(ForwardError::PastContext));
        assert_eq!(
            init_check(&c, crate::config::MAX_CONTEXT + 1, 1, 128),
            Err(ForwardError::PastContext)
        );
        for (slots, rows) in [(1usize, 0usize), (1, PROMPT_ROWS + 1), (1, 32769), (0, 128)] {
            assert_eq!(
                init_check(&c, 32768, slots, rows),
                Err(ForwardError::ForwardRows),
                "slots {slots} rows {rows}"
            );
        }
        assert_eq!(prompt_check(0, 0, 1, 1, 32768), Ok(()));
        assert_eq!(
            prompt_check(0, 0, 0, 1, 32768),
            Err(ForwardError::ForwardRows)
        );
        assert_eq!(
            prompt_check(0, 0, PROMPT_ROWS + 1, 1, 32768),
            Err(ForwardError::ForwardRows)
        );
        assert_eq!(
            prompt_check(1, 0, 1, 1, 32768),
            Err(ForwardError::NoSuchSlot)
        );
        assert_eq!(
            prompt_check(0, 32768, 1, 1, 32768),
            Err(ForwardError::PastContext)
        );
        assert_eq!(head_rows_check(1), Ok(()));
        assert_eq!(head_rows_check(0), Err(ForwardError::ForwardRows));
        assert_eq!(
            head_rows_check(HEAD_ROWS + 1),
            Err(ForwardError::ForwardRows)
        );
        assert_eq!(row_logits_check(128, 128), Ok(()));
        assert_eq!(row_logits_check(0, 128), Err(ForwardError::ForwardRows));
        assert_eq!(row_logits_check(129, 128), Err(ForwardError::ForwardRows));
        assert_eq!(reset_check(0, 1), Ok(()));
        assert_eq!(reset_check(1, 1), Err(ForwardError::NoSuchSlot));
    }
}
