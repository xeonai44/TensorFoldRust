//! Prefill segment host metadata, validation and call-plan arithmetic.
//!
//! Host subset of `zig/src/families/deepseek_v41/block_prefill.zig` (409
//! lines): the reference constants (`:22`-`:37`), [`size`] (`:39`), [`cdiv`]
//! (`:43`), [`Form`]/[`Out`] (`:48`, `:51`), [`Seg::pieces`] (`:74`),
//! [`piece_at`] (`:82`), the staging ring rule [`set_ring`]/[`stage_rows`]
//! (`:276`-`:388`), [`Span`] (`:384`), [`rows_cap`]/[`emit_gate`] from
//! `block_prefill_emit.zig:18`/`:218`, the multi-segment span validation of
//! `emitMulti` (`block_prefill_emit.zig:20`-`:41`), the TBO gate of `emitTbo`
//! (`block_prefill_emit.zig:163`-`:166`), the namespace transforms
//! [`own_role`]/[`tbo_role`] and [`own_scratch`] (`block_prefill_emit.zig:101`
//! -`:120`), and [`pair_split`] (`forward_prefill.zig:324`).
//!
//! The emitter itself (`Seg::run`, `matmul`, `fused`, `send_piece`, `recv`,
//! `stash_args`, `enter`/`leave`, `emitPrefill`/`emitMulti`/`emitReplay`/
//! `emitTbo` call emission) depends on `dsv41_kernels`, `block_prefill_{mhc,
//! attn,select,moe,emit}`, `block.zig`'s `Emitter` and `config`'s full parser;
//! all of those are unported device/call-emitter surfaces and stay documented
//! gaps (`pfovl_test`, `pftbo_test`, `pf4k_test`, `index_scratch_test`,
//! `prefill_heads_test` emitter walks).
//!
//! Labelled adaptations: upstream's `comptime tag` becomes `&str`; ring
//! staging returns `Result` for the upstream `catch unreachable` / `Unsupported`
//! paths; `pair_split` lives here instead of `forward_prefill.zig`'s module
//! because `forward_prefill` is a concurrent unmerged branch scope.

use crate::block::Options;
use crate::block_calls::{Dt, Role};
use crate::config::Config;

/// TF_DSV41_PREFILL_WS_MIB: a workspace W_q's bytes at most (`block_prefill.zig:22`).
pub const WS_LIMIT: i64 = 64 << 20;
/// exl3.prefill.HAD_SCALE (the literal; `block_prefill.zig:23`).
pub const HAD_SCALE: f64 = 0.08838834764831845;
/// TF_DSV41_MHC_PF_ROWS / TF_DSV41_MHC_ROWS (`block_prefill.zig:24`).
pub const PF_ROWS: i64 = 256;
/// TF_DSV41_MHC_BM (`block_prefill.zig:25`).
pub const MHC_BM: i64 = 64;
/// TF_DSV41_MHC_SPLIT_ROWS (`block_prefill.zig:26`).
pub const SPLIT_ROWS: i64 = 32;
/// TF_DSV41_INDEX_STREAM_MIN (`forward_types.zig` stream_min; `block_prefill.zig:27`).
pub const STREAM_MIN: i64 = 4096;
/// TF_DSV41_PREFILL_ATTN_BMQ (`block_prefill.zig:28`).
pub const BMQ: i64 = 32;
/// csa2.attn.KT (`block_prefill.zig:29`).
pub const KT: i64 = 32;
/// router_gemv.CHUNK (`block_prefill.zig:30`).
pub const ROUTER_CHUNK: i64 = 2048;
/// x3gm: members a pass below 3,072 rows (`block_prefill.zig:31`).
pub const GM_BM: i64 = 64;
/// x3gm.MAX_WIDTHS (`block_prefill.zig:32`).
pub const GM_WIDTHS: u32 = 7;
/// TF_DSV41_INDEX_BUDGET_MIB's default (`block_prefill.zig:33`).
pub const INDEX_BUDGET: i64 = 256 << 20;
/// dtopk.MAX_ROWS (`block_prefill.zig:34`).
pub const DTOPK_ROWS: i64 = 64;
/// TF_DSV41_PF_OVERLAP: min rows a piece (`block_prefill.zig:35`).
pub const OVERLAP_MIN: i64 = 256;
/// TF_DSV41_PF_TBO: micro-batches of at least this many rows
/// (`block_prefill_emit.zig:98  tbo_min`).
pub const TBO_MIN: i64 = 512;

/// Overflow/refusal for the host planning gates (upstream `Unsupported`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unsupported,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unsupported")
    }
}

impl std::error::Error for Error {}

/// A datatype's byte size (`block_prefill.zig:39  size`).
#[must_use]
pub fn size(dt: Dt) -> i64 {
    match dt {
        Dt::Bf16 | Dt::F16 | Dt::I16 => 2,
        Dt::F32 | Dt::I32 => 4,
        Dt::F64 | Dt::I64 => 8,
        Dt::I8 | Dt::U8 | Dt::Bool => 1,
    }
}

/// Ceiling of `a / b` for positive `b` (`block_prefill.zig:43  cdiv`).
#[must_use]
pub fn cdiv(a: i64, b: i64) -> i64 {
    (a + b - 1).div_euclid(b)
}

/// How a matrix's words are kept (`block_prefill.zig:48  Form`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// dense3's lanes
    Lanes,
    /// upstream's strips
    Strips,
    /// the checkpoint's tiles (the shared expert)
    Stored,
}

/// Where a matmul's `[m, N]` result goes (`block_prefill.zig:51  Out`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Out<'a> {
    pub role: Role<'a>,
    pub dt: Dt,
    pub stride: i64,
    pub offset: i64,
}

/// A prefill program's part (`block_prefill.zig:396  Part`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Whole,
    Encoder,
    Decoder,
}

/// One segment of a multi-segment run (`block_prefill.zig:384  Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub slot: u32,
    pub start: i64,
    pub n: i64,
    pub row0: i64,
    pub cnt0: i64,
}

/// Row pieces of this segment's exchanges (`block_prefill.zig:74  Seg.pieces`).
#[must_use]
pub fn pieces(o: &Options, n: i64, short: bool) -> i64 {
    let k = o.pf_overlap;
    if k < 2 || short || !o.branches || o.pf_tbo || o.world != 2 || n < k * OVERLAP_MIN {
        return 1;
    }
    k
}

/// Piece `p` of `k` over `n` rows: `[r0, r1)` on the 16-row grid, the last to
/// `n` (`block_prefill.zig:82  Seg.pieceAt`).
#[must_use]
pub fn piece_at(n: i64, k: i64, p: i64) -> [i64; 2] {
    fn cut(nn: i64, kk: i64, q: i64) -> i64 {
        if q >= kk {
            nn
        } else {
            ((nn * q).div_euclid(kk) / 16) * 16
        }
    }
    [cut(n, k, p), cut(n, k, p + 1)]
}

/// forward.staging's ring rows for a prefill segment the slot's ring cannot
/// hold: `ceilPowerOfTwo(prefill_rows + W - 1)` (`block_prefill.zig:388`).
///
/// # Errors
/// [`Error::Unsupported`] when the row count is not positive or overflows.
pub fn stage_rows(o: &Options, cfg: &Config) -> Result<i64, Error> {
    let want = o
        .prefill_rows
        .checked_add(i64::from(cfg.window) - 1)
        .ok_or(Error::Unsupported)?;
    if want <= 0 {
        return Err(Error::Unsupported);
    }
    let r = u64::try_from(want)
        .map_err(|_| Error::Unsupported)?
        .next_power_of_two();
    i64::try_from(r).map_err(|_| Error::Unsupported)
}

/// forward.staging for `n` rows: the slot's ring (`2 x window` rows), or the
/// staging ring past it (`block_prefill.zig:276  Seg.setRing`).
///
/// # Errors
/// [`Error::Unsupported`] when the staging ring overflows.
pub fn set_ring(o: &Options, cfg: &Config, n: i64) -> Result<(bool, i64), Error> {
    let w = i64::from(cfg.window);
    let staged = n + w - 1 > 2 * w;
    let ring = if staged {
        stage_rows(o, cfg)?
    } else {
        2 * w
    };
    Ok((staged, ring))
}

/// The most rows a prefill program takes: one router CHUNK, 4,096 under
/// TF_DSV41_PF_4K (`block_prefill_emit.zig:18  rowsCap`).
#[must_use]
pub fn rows_cap(o: &Options) -> i64 {
    if o.pf4k {
        2 * ROUTER_CHUNK
    } else {
        ROUTER_CHUNK
    }
}

/// The segment gate of `emitMarked` (`block_prefill_emit.zig:218`-`:225`):
/// `1 <= n <= prefill_rows`, `n <= rowsCap`, and the ring holds `n + W - 1`.
///
/// # Errors
/// [`Error::Unsupported`] on any refusal.
pub fn emit_gate(o: &Options, cfg: &Config, n: i64) -> Result<(bool, i64), Error> {
    if n < 1 || n > o.prefill_rows || n > rows_cap(o) {
        return Err(Error::Unsupported);
    }
    let (staged, ring) = set_ring(o, cfg, n)?;
    let want = n
        .checked_add(i64::from(cfg.window) - 1)
        .ok_or(Error::Unsupported)?;
    if ring < want {
        return Err(Error::Unsupported);
    }
    Ok((staged, ring))
}

/// Align `x` forward to `a` (positive `a`).
fn align_forward(x: i64, a: i64) -> i64 {
    if x % a == 0 {
        x
    } else {
        x + (a - x % a)
    }
}

/// `emitMulti`'s span validation and row/count layout
/// (`block_prefill_emit.zig:20`-`:41`): a prompt piece needs more than 16 rows,
/// a decoder replay more than `split_rows`; rows pad to multiples of 4 and the
/// total must fit `prefill_rows` and `rowsCap`.
///
/// # Errors
/// [`Error::Unsupported`] on any refusal.
pub fn plan_spans(o: &Options, spans_in: &[Span], part: Part) -> Result<(Vec<Span>, i64), Error> {
    if spans_in.is_empty() || o.image_rows != 0 {
        return Err(Error::Unsupported);
    }
    if matches!(o.pool, Some(pl) if pl.split) {
        return Err(Error::Unsupported);
    }
    let floor = if part == Part::Decoder {
        SPLIT_ROWS
    } else {
        16
    };
    let mut spans = spans_in.to_vec();
    let mut total: i64 = 0;
    let mut cnt: i64 = 0;
    for sp in &mut spans {
        if sp.n <= floor {
            return Err(Error::Unsupported);
        }
        sp.row0 = total;
        sp.cnt0 = cnt;
        total += sp.n;
        cnt = align_forward(cnt + sp.n, 4);
    }
    if total > o.prefill_rows || total > rows_cap(o) {
        return Err(Error::Unsupported);
    }
    Ok((spans, total))
}

/// `emitTbo`'s refusal gate (`block_prefill_emit.zig:163`-`:166`): TBO and the
/// side stream on, both micro-batches at least `tbo_min`, no image rows, an
/// even start and `na`, and no split KV pool.
///
/// # Errors
/// [`Error::Unsupported`] on any refusal.
pub fn emit_tbo_gate(o: &Options, na: i64, nb: i64, start: i64) -> Result<(), Error> {
    if !o.pf_tbo || !o.branches || na < TBO_MIN || nb < TBO_MIN || o.image_rows != 0 {
        return Err(Error::Unsupported);
    }
    if start % 2 != 0 || na % 2 != 0 {
        return Err(Error::Unsupported);
    }
    if matches!(o.pool, Some(pl) if pl.split) {
        return Err(Error::Unsupported);
    }
    Ok(())
}

/// Persistent roles used as scratch (`block_prefill_emit.zig:101  own_scratch`).
pub const OWN_SCRATCH: [&str; 6] = [
    "s.ex.", "s.pf.xh", "s.pf.w", "s.router.", "s.stage.", "s.attn.",
];

/// A role in namespace `tag`: "w.x" -> "w.<tag>x", "L.x" -> "L.<tag>x",
/// scratch "s.x" -> "s.<tag>x"; state keeps its
/// (`block_prefill_emit.zig:106  ownRole`).
#[must_use]
pub fn own_role(r: &str, tag: &str) -> String {
    if let Some(rest) = r.strip_prefix("s.") {
        // a role already in a namespace ("s.b~ex.z") is scratch by its bare name
        let mut bare = rest;
        while let Some(i) = bare.find('~') {
            if bare[..i].contains('.') {
                break;
            }
            bare = &bare[i + 1..];
        }
        for p in OWN_SCRATCH {
            if bare.starts_with(&p[2..]) {
                return format!("s.{tag}{rest}");
            }
        }
        return r.to_owned();
    }
    match r.find('.') {
        None => format!("{tag}{r}"),
        Some(dot) => format!("{}{tag}{}", &r[..dot + 1], &r[dot + 1..]),
    }
}

/// Micro-batch B's name of a role (TF_DSV41_PF_TBO; `block_prefill_emit.zig:123  tboRole`).
#[must_use]
pub fn tbo_role(r: &str) -> String {
    own_role(r, "b~")
}

/// The roles a namespace leaves as they are (`block_prefill_emit.zig:126  Keep`).
pub type Keep = std::collections::HashSet<String>;

/// TF_DSV41_PF_TBO's split of the `left` rows ahead into two segments; null
/// when off, full mode, or under `tbo_min` (`forward_prefill.zig:324  pairSplit`).
#[must_use]
pub fn pair_split(seg: usize, left: usize) -> Option<[usize; 2]> {
    let min = TBO_MIN as usize;
    if left >= 2 * seg {
        return Some([seg, seg]);
    }
    if left < 2 * min {
        return None;
    }
    let na = seg.min((left / 2) / 16 * 16);
    if left - na > seg || na < min {
        return None;
    }
    Some([na, left - na])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knob_types::GmMode;

    /// Port-added: the constants and helpers (`size`, `cdiv`) the emitter
    /// walks rely on (`block_prefill.zig:22`-`:46`).
    #[test]
    fn constants_and_size_cdiv_pin_the_prefill_metadata() {
        assert_eq!(WS_LIMIT, 64 << 20);
        assert_eq!(HAD_SCALE.to_bits(), 0x3fb6a09e667f3bcd);
        assert_eq!((PF_ROWS, MHC_BM, SPLIT_ROWS, STREAM_MIN), (256, 64, 32, 4096));
        assert_eq!((BMQ, KT, ROUTER_CHUNK, GM_BM, GM_WIDTHS), (32, 32, 2048, 64, 7));
        assert_eq!((INDEX_BUDGET, DTOPK_ROWS, OVERLAP_MIN, TBO_MIN), (256 << 20, 64, 256, 512));
        assert_eq!(size(Dt::Bf16), 2);
        assert_eq!(size(Dt::F16), 2);
        assert_eq!(size(Dt::I16), 2);
        assert_eq!(size(Dt::F32), 4);
        assert_eq!(size(Dt::I32), 4);
        assert_eq!(size(Dt::F64), 8);
        assert_eq!(size(Dt::I64), 8);
        assert_eq!(size(Dt::I8), 1);
        assert_eq!(size(Dt::U8), 1);
        assert_eq!(size(Dt::Bool), 1);
        assert_eq!(cdiv(17, 16), 2);
        assert_eq!(cdiv(16, 16), 1);
        assert_eq!(cdiv(2049, 128), 17);
    }

    /// Mirrors the pure split assertions of
    /// `pftbo_test.zig:23 test "TF_DSV41_PF_TBO and _GM_SMS: ... the pair
    /// split"` for `pair_split` (`forward_prefill.zig:324`).
    #[test]
    fn pair_split_mirrors_the_tbo_walk() {
        assert_eq!(pair_split(2048, 9000), Some([2048, 2048]));
        assert_eq!(pair_split(2048, 3008), Some([1504, 1504]));
        assert_eq!(pair_split(2048, 3009), Some([1504, 1505]));
        assert_eq!(pair_split(2048, 1024), Some([512, 512]));
        assert_eq!(pair_split(2048, 1023), None);
        assert_eq!(pair_split(4096, 8192), Some([4096, 4096]));
        assert_eq!(pair_split(4096, 6016), Some([3008, 3008]));
        // under 2 x 512 rows is refused; a rest whose grid half clears
        // tbo_min splits unevenly (left / 2 floored to the 16-row grid)
        assert_eq!(pair_split(2048, 1023), None);
        assert_eq!(pair_split(2048, 2047), Some([1008, 1039]));
    }

    /// Port-added: the overlap piece rule and 16-row tiling
    /// (`block_prefill.zig:74`-`:92`, the arithmetic of `pfovl_test.zig:176`
    /// and `:262` without the emitter).
    #[test]
    fn overlap_pieces_and_piece_at_tile_rows_on_the_16_row_grid() {
        let base = Options {
            branches: true,
            pf_overlap: 4,
            ..Options::default()
        };
        assert_eq!(pieces(&base, 2048, false), 4);
        assert_eq!(pieces(&base, 1023, false), 1);
        assert_eq!(pieces(&base, 1024, false), 4);
        assert_eq!(pieces(&base, 2048, true), 1);
        assert_eq!(pieces(&Options { branches: false, ..base }, 2048, false), 1);
        assert_eq!(pieces(&Options { pf_tbo: true, ..base }, 2048, false), 1);
        assert_eq!(pieces(&Options { world: 4, ..base }, 2048, false), 1);
        assert_eq!(pieces(&Options { pf_overlap: 1, ..base }, 2048, false), 1);
        for (n, k) in [(2048i64, 2i64), (2048, 4), (2048, 8), (1024, 4), (4096, 4)] {
            let mut next = 0;
            for p in 0..k {
                let [r0, r1] = piece_at(n, k, p);
                assert_eq!(r0, next);
                assert_eq!(r0 % 16, 0);
                assert_eq!(r1 % 16, 0);
                assert!(r1 > r0);
                next = r1;
            }
            assert_eq!(next, n);
        }
        // p >= k is the end n (the last piece runs to n)
        assert_eq!(piece_at(2048, 4, 4), [2048, 2048]);
    }

    /// Port-added: `own_role`/`tbo_role` namespace transforms
    /// (`block_prefill_emit.zig:106`-`:124`), the exact expectations of
    /// `pf4k_test.zig:332` (`L.k4~xrows`, `s.k4~xrows`) and `pftbo_test.zig:145`
    /// (`b~` names).
    #[test]
    fn own_role_namespaces_scratch_and_slot_state() {
        assert_eq!(own_role("w.x", "k4~"), "w.k4~x");
        assert_eq!(own_role("L.xrows", "k4~"), "L.k4~xrows");
        assert_eq!(own_role("L.part", "k4~"), "L.k4~part");
        assert_eq!(own_role("s.ex.z", "k4~"), "s.k4~ex.z");
        assert_eq!(own_role("s.pf.w", "k4~"), "s.k4~pf.w");
        assert_eq!(own_role("s.stage.v", "k4~"), "s.k4~stage.v");
        assert_eq!(own_role("s.router.x", "k4~"), "s.k4~router.x");
        // scratch already in a namespace is scratch by its bare name
        assert_eq!(own_role("s.b~ex.z", "k4~"), "s.k4~b~ex.z");
        // slot state (not scratch) keeps its name, inside and outside s.
        assert_eq!(own_role("s.pool", "k4~"), "s.pool");
        assert_eq!(own_role("s.L0.carry", "k4~"), "s.L0.carry");
        assert_eq!(own_role("w.pos64", "k4~"), "w.k4~pos64");
        assert_eq!(own_role("x", "k4~"), "k4~x");
        assert_eq!(tbo_role("L.x"), "L.b~x");
        assert_eq!(tbo_role("L.part"), "L.b~part");
        assert_eq!(tbo_role("w.pos"), "w.b~pos");
        assert_eq!(tbo_role("s.ex.picks"), "s.b~ex.picks");
        assert_eq!(tbo_role("s.L0.carry"), "s.L0.carry");
        // noted in pftbo_test.zig:149: every B role carries "b~"
        assert_eq!(own_role("L.pf.q32", "b~"), "L.b~pf.q32");
    }

    /// Port-added: the staging ring rule and segment gate (`block_prefill.zig`
    /// `:276`/`:388`, `block_prefill_emit.zig:18`/`:218`) over the Config
    /// defaults used by `pf4k_test.zig:121`/`:133`.
    #[test]
    fn ring_staging_and_segment_gate_follow_the_4k_rows() {
        let cfg = Config::default();
        let w = i64::from(cfg.window);
        let two = Options::default();
        assert_eq!(rows_cap(&two), 2048);
        // prefill_rows 2048 + W - 1 rounds up to a power of two
        let want = ((2048 + w - 1) as u64).next_power_of_two() as i64;
        assert_eq!(stage_rows(&two, &cfg).unwrap(), want);
        // a segment that fits 2 x W stays on the slot's ring
        assert_eq!(set_ring(&two, &cfg, 12), Ok((false, 2 * w)));
        assert!(set_ring(&two, &cfg, 2048).unwrap().0);
        assert_eq!(emit_gate(&two, &cfg, 2048).unwrap(), (true, want));
        assert_eq!(emit_gate(&two, &cfg, 17).unwrap(), (false, 2 * w));
        assert_eq!(emit_gate(&two, &cfg, 0), Err(Error::Unsupported));
        assert_eq!(emit_gate(&two, &cfg, 2049), Err(Error::Unsupported));
        // PF_4K on: rows up to 4096, staging ring ceilPow2(4096 + W - 1)
        let four = Options {
            pf4k: true,
            prefill_rows: 4096,
            ..Options::default()
        };
        assert_eq!(rows_cap(&four), 4096);
        let want4 = ((4096 + w - 1) as u64).next_power_of_two() as i64;
        assert_eq!(stage_rows(&four, &cfg).unwrap(), want4);
        assert_eq!(emit_gate(&four, &cfg, 4096).unwrap(), (true, want4));
        assert_eq!(emit_gate(&four, &cfg, 4112), Err(Error::Unsupported));
        assert!(emit_gate(&four, &cfg, 2056).unwrap().0);
    }

    /// Port-added: `plan_spans` (`block_prefill_emit.zig:20`-`:41`) mirrors the
    /// layout assertions of `prefill_heads_test.zig:70` (two segments 33 + 17
    /// of one multi-segment run: row0 0/33, count padding to 4 keeps 33 + 17 =
    /// 50, none padded because 33 + 17 = 50 not past multiples of 4? 33 -> 36,
    /// then cnt0 36 for the second) and the TBO gate (`pf4k_test.zig:121`).
    #[test]
    fn plan_spans_lays_out_row0_and_cnt0_and_gates_the_tbo_micro_batches() {
        let o = Options::default();
        let sp = [
            Span { slot: 0, start: 0, n: 33, row0: 0, cnt0: 0 },
            Span { slot: 1, start: 128, n: 17, row0: 0, cnt0: 0 },
        ];
        let (out, total) = plan_spans(&o, &sp, Part::Whole).unwrap();
        assert_eq!(total, 50);
        assert_eq!(out[0].row0, 0);
        assert_eq!(out[0].cnt0, 0);
        assert_eq!(out[1].row0, 33);
        assert_eq!(out[1].cnt0, 36);
        // 17 rows is a valid prompt piece but not a decoder piece
        assert_eq!(
            plan_spans(&o, &sp, Part::Decoder),
            Err(Error::Unsupported)
        );
        // empty spans and image rows are refused; a split pool is refused
        assert_eq!(plan_spans(&o, &[], Part::Whole), Err(Error::Unsupported));
        assert_eq!(
            plan_spans(&Options { image_rows: 1, ..o }, &sp, Part::Whole),
            Err(Error::Unsupported)
        );
        let split_pool = crate::block::Pool {
            split: true,
            ..crate::block::Pool::default()
        };
        assert_eq!(
            plan_spans(&Options { pool: Some(split_pool), ..o }, &sp, Part::Whole),
            Err(Error::Unsupported)
        );
        // total past prefill_rows / rowsCap is refused
        let big = [Span { slot: 0, start: 0, n: 2049, row0: 0, cnt0: 0 }];
        assert_eq!(plan_spans(&o, &big, Part::Whole), Err(Error::Unsupported));
        let four = Options {
            pf4k: true,
            prefill_rows: 4096,
            ..Options::default()
        };
        assert!(plan_spans(&four, &big, Part::Whole).is_ok());

        // emitTbo's refusal gate: under 512 rows, no side stream, TBO off,
        // an odd boundary, image rows, a split pool; valid pair accepted.
        let tbo = Options {
            branches: true,
            pf_tbo: true,
            ..Options::default()
        };
        assert_eq!(emit_tbo_gate(&tbo, 1024, 1024, 0), Ok(()));
        assert_eq!(emit_tbo_gate(&tbo, 496, 2048, 0), Err(Error::Unsupported));
        assert_eq!(emit_tbo_gate(&tbo, 2048, 2048, 1), Err(Error::Unsupported));
        assert_eq!(
            emit_tbo_gate(&Options { branches: false, ..tbo }, 2048, 2048, 0),
            Err(Error::Unsupported)
        );
        assert_eq!(
            emit_tbo_gate(&Options { pf_tbo: false, ..tbo }, 2048, 2048, 0),
            Err(Error::Unsupported)
        );
        assert_eq!(
            emit_tbo_gate(&tbo, 1024, 1024, 1),
            Err(Error::Unsupported)
        );
        assert_eq!(
            emit_tbo_gate(&Options { pool: Some(split_pool), ..tbo }, 1024, 1024, 0),
            Err(Error::Unsupported)
        );
        // a 4K pair (8,192 rows) uses gm_v2 one and both micro-batches 4096
        let gm = Options { gm_v2: GmMode::One, ..tbo };
        assert_eq!(emit_tbo_gate(&gm, 4096, 4096, 0), Ok(()));
    }
}
