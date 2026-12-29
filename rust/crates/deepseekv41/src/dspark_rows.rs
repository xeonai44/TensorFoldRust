//! Host side of DSpark passes over several slots: grouping, pass statics,
//! plan-link messages, candidate order.
//!
//! Port of `zig/src/families/deepseek_v41/dspark_rows.zig` (210 lines).
//! Upstream imports `dspark_emit` only for the re-exported
//! `Layout`/`Statics`; here those come directly from [`crate::dspark_layout`],
//! since `dspark_emit` (the emitter) is not ported.
//!
//! Labelled adaptations:
//! - Environment reads use `tensorfold_core::environment_read` (the same
//!   registered rows/defaults) and map its refusal to
//!   [`Error::InvalidEnvironment`].
//! - Malformed follower messages in [`propose_of`] refuse with `BadPlan`
//!   instead of Zig's safety-check trap on an out-of-range `@intCast`; valid
//!   messages behave identically.

use tensorfold_core::environment_read;

use crate::dspark_layout::{Layout, Statics};

/// Plan-link op 40 (every rank, leader order): `[op, slot, start, src, skip,
/// n]`: ingest n taps rows; src -1: restart.
///
/// Upstream: `dspark_rows.zig:6  pub const op_ingest`.
pub const OP_INGEST: i64 = 40;
/// 41: `[op, k, (slot, anchor, start) x k]`: one pass over k slots (their
/// rows in this order).
///
/// Upstream: `dspark_rows.zig:8  pub const op_propose`.
pub const OP_PROPOSE: i64 = 41;
/// 42: `[op, slot]`: the slot's draft context restarts (a new request).
///
/// Upstream: `dspark_rows.zig:10  pub const op_reset`.
pub const OP_RESET: i64 = 42;

/// The module's refusals or an environment-read refusal.
///
/// Upstream: `dspark_rows.zig:12  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPlan,
    Group,
    Rows,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadPlan => "BadPlan",
            Error::Group => "Group",
            Error::Rows => "Rows",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

fn env_error(_: tensorfold_core::environment::Error) -> Error {
    Error::InvalidEnvironment
}

/// `TF_DSV41_SLOT_DRAFTS=1`: DSpark drafts with several live slots (default
/// off: drafts refused with `TF_DSV41_SLOTS > 1`).
///
/// Upstream: `dspark_rows.zig:15  pub fn enabled`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed switch.
pub fn enabled() -> Result<bool, Error> {
    environment_read::read::<bool>("TF_DSV41_SLOT_DRAFTS", false).map_err(env_error)
}

/// The most slots a pass: rows below 16, or within `TF_DSV41_ROWS_CAP` past
/// 16; `TF_DSV41_SLOT_DRAFT_GROUP` lowers it.
///
/// Upstream: `dspark_rows.zig:20  pub fn groupFromEnv`.
///
/// # Errors
/// [`Error::Group`] when the explicit group exceeds the cap, or
/// [`Error::InvalidEnvironment`] for a malformed setting.
pub fn group_from_env(block: u32) -> Result<u32, Error> {
    let cap = environment_read::read::<u32>("TF_DSV41_ROWS_CAP", 16).map_err(env_error)?;
    // past 16 rows: every live slot (TF_DSV41_SLOTS) within the cap, in one
    // pass
    let live = environment_read::read::<u32>("TF_DSV41_SLOTS", 1).map_err(env_error)?;
    let most = if cap > 16 {
        live.min(cap / block).max(1)
    } else {
        max_group(block)
    };
    let g = environment_read::read::<Option<u32>>("TF_DSV41_SLOT_DRAFT_GROUP", None)
        .map_err(env_error)?;
    match g {
        Some(g) if g > most => Err(Error::Group),
        Some(g) => Ok(g),
        None => Ok(most),
    }
}

/// Upstream: `dspark_rows.zig:31  pub fn maxGroup`.
#[must_use]
pub fn max_group(block: u32) -> u32 {
    (15 / block).max(1)
}

/// Splits `n` asks (sorted by slot) into balanced consecutive groups of at
/// most `most`: `[a, b)` each; the count.
///
/// Upstream: `dspark_rows.zig:35  pub fn groups`.
///
/// # Panics
/// When `most == 0` or `out` is shorter than the group count, as upstream's
/// division/slice bounds.
pub fn groups(n: usize, most: usize, out: &mut [[usize; 2]]) -> usize {
    if n == 0 {
        return 0;
    }
    let k = n.div_ceil(most);
    let base = n / k;
    let extra = n % k;
    let mut a: usize = 0;
    for (i, g) in out[..k].iter_mut().enumerate() {
        let len = base + usize::from(i < extra);
        *g = [a, a + len];
        a += len;
    }
    k
}

/// One slot of a pass: its ring slot, the pending token at `start`, and the
/// first position whose ring rows are its own.
///
/// Upstream: `dspark_rows.zig:48  pub const Member`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Member {
    pub slot: u32,
    pub anchor: u32,
    pub start: u64,
    pub valid: u64,
}

fn to_i32(v: u64) -> i32 {
    i32::try_from(v).expect("value fits i32")
}

fn to_i32_signed(v: i64) -> i32 {
    i32::try_from(v).expect("value fits i32")
}

fn to_i64(v: u64) -> i64 {
    i64::try_from(v).expect("value fits i64")
}

/// The pass's statics into the host mirrors in row mode; writes only the
/// arrays the launches read, the rest zero.
///
/// Upstream: `dspark_rows.zig:54  pub fn stage`.
///
/// # Panics
/// When a layout offset or member value does not fit the mirror slices or
/// `i32`/`i64`, as upstream's checked casts/indexing.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream dspark_rows.stage's parameter list"
)]
pub fn stage(
    lay: Layout,
    n: u32,
    window: u32,
    ring: u32,
    noise: u32,
    ms: &[Member],
    h64: &mut [i64],
    h32: &mut [i32],
) {
    h64[..lay.len64 as usize].fill(0);
    h32[..lay.len32 as usize].fill(0);
    let w = window as usize;
    let n = n as usize;
    for (s, m) in ms.iter().enumerate() {
        let a = s * n;
        let ids = &mut h64[lay.ids as usize..][a..][..n];
        ids.fill(i64::from(noise));
        ids[0] = i64::from(m.anchor);
        for (i, p) in h64[lay.positions as usize..][a..][..n]
            .iter_mut()
            .enumerate()
        {
            *p = to_i64(m.start + i as u64);
        }
        h64[lay.read as usize..][a..][..n].fill(i64::from(m.slot));
        h64[lay.write as usize..][a..][..n].fill(i64::from(m.slot));
        let c0 = m.start.saturating_sub(u64::from(window)).max(m.valid);
        let count = if m.start > c0 {
            (m.start - c0) as usize
        } else {
            0
        };
        // one row's list, then copied to the slot's other rows (each row sees
        // the same context)
        let first = &mut h32[lay.tokens as usize..][a * w..][..w];
        first.fill(-1);
        for (j, t) in first[..count].iter_mut().enumerate() {
            let pos = u64::from(m.slot) * u64::from(ring) + (c0 + j as u64) % u64::from(ring);
            *t = to_i32(pos);
        }
        let base = lay.tokens as usize + a * w;
        for i in 1..n {
            h32.copy_within(base..base + w, base + i * w);
        }
        h32[lay.counts as usize..][a..][..n].fill(to_i32(count as u64));
        h32[lay.lo as usize..][a..][..n].fill(to_i32(m.start));
        h32[lay.hi as usize..][a..][..n].fill(to_i32(m.start + n as u64 - 1));
    }
}

/// The one-slot pass's statics: ids, positions, the context list as ring
/// rows, counts, lo, hi, start, anchor.
///
/// Upstream: `dspark_rows.zig:80  pub fn stageOne`.
///
/// # Panics
/// When a value does not fit the mirror slices or `i32`, as upstream's
/// checked casts.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream dspark_rows.stageOne's parameter list"
)]
pub fn stage_one(
    st: Statics,
    ring: u64,
    noise: u32,
    valid: u64,
    anchor: u32,
    start: u64,
    h64: &mut [i64],
    h32: &mut [i32],
) {
    let n = st.n as usize;
    let w = st.window as usize;
    h64.fill(0);
    h32.fill(0);
    for i in 0..n {
        h64[(st.ids() + i as i64) as usize] = if i == 0 {
            i64::from(anchor)
        } else {
            i64::from(noise)
        };
        h64[(st.positions() + i as i64) as usize] = to_i64(start + i as u64);
    }
    let first = start.saturating_sub(w as u64).max(valid);
    let count = if start > first {
        (start - first) as usize
    } else {
        0
    };
    h32[st.start() as usize] = to_i32(start);
    let tok = &mut h32[st.tokens() as usize..][..n * w];
    tok.fill(-1);
    for i in 0..n {
        for j in 0..count {
            tok[i * w + j] = to_i32((first + j as u64) % ring);
        }
    }
    h32[st.counts() as usize..][..n].fill(to_i32(count as u64));
    h32[st.lo() as usize..][..n].fill(to_i32(start));
    h32[st.hi() as usize..][..n].fill(to_i32(start + n as u64 - 1));
    h32[st.anchor() as usize] = to_i32(u64::from(anchor));
}

/// `glue.cu ds_stage`'s arithmetic on the host (tests `stageOne`):
/// position-dependent statics from a device pick.
///
/// Upstream: `dspark_rows.zig:104  pub fn stageMirror`.
///
/// # Panics
/// When a value does not fit the mirror slices or `i32`.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream dspark_rows.stageMirror's parameter list"
)]
pub fn stage_mirror(
    st: Statics,
    ring: u64,
    noise: u32,
    valid: u64,
    pick: &[i64],
    nw: usize,
    h64: &mut [i64],
    h32: &mut [i32],
) {
    let n = st.n as usize;
    let w = st.window;
    let a = pick[nw + 1];
    let p = pick[nw + 2];
    let lo_w = if p > w { p - w } else { 0 };
    let first = lo_w.max(to_i64(valid));
    let count = if p > first { p - first } else { 0 };
    for i in 0..n {
        let ii = i as i64;
        h64[ii as usize] = if i == 0 { a } else { i64::from(noise) };
        h64[(st.positions() + ii) as usize] = p + ii;
        h32[(st.counts() + ii) as usize] = to_i32_signed(count);
        h32[(st.lo() + ii) as usize] = to_i32_signed(p);
        h32[(st.hi() + ii) as usize] = to_i32_signed(p + n as i64 - 1);
    }
    for e in 0..n * w as usize {
        let j = (e % w as usize) as i64;
        h32[(st.tokens() + e as i64) as usize] = if j < count {
            to_i32_signed((first + j).rem_euclid(to_i64(ring)))
        } else {
            -1
        };
    }
    h32[0] = to_i32_signed(p);
    h32[st.anchor() as usize] = to_i32_signed(a);
}

/// `glue.cu ds_accept_rows` on the host (its mirror): each slot's
/// `(accepted, bonus, next position)` of a row window.
///
/// Upstream: `dspark_rows.zig:129  pub fn acceptMirror`.
///
/// # Panics
/// When a segment's row start/count indexes past `picks`/`ids`, as
/// upstream's unchecked slice indexing.
pub fn accept_mirror(picks: &[i64], ids: &[i64], segs: &[[i64; 3]], acc: &mut [[i64; 3]]) {
    for (sg, o) in segs.iter().zip(acc.iter_mut()) {
        let a = sg[0] as usize;
        let n = sg[1] as usize;
        let mut c: usize = 0;
        while c + 1 < n && ids[a + c + 1] == picks[a + c] {
            c += 1;
        }
        *o = [c as i64, picks[a + c], sg[2] + c as i64 + 1];
    }
}

/// `glue.cu ds_stage_rows` on the host (its mirror): a pass's members'
/// position-dependent statics from `acc`.
///
/// Upstream: `dspark_rows.zig:140  pub fn stageRowsMirror`.
///
/// # Panics
/// When a member index or layout offset does not fit the mirrors or `i32`.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream dspark_rows.stageRowsMirror's parameter list"
)]
pub fn stage_rows_mirror(
    lay: Layout,
    n: u32,
    window: u32,
    ring: u32,
    noise: u32,
    acc: &[[i64; 3]],
    mem: &[[i64; 3]],
    h64: &mut [i64],
    h32: &mut [i32],
) {
    let w = i64::from(window);
    for (mi, m) in mem.iter().enumerate() {
        let a_acc = acc[m[0] as usize][1];
        let p = acc[m[0] as usize][2];
        let lo_w = if p > w { p - w } else { 0 };
        let first = lo_w.max(m[2]);
        let count = if p > first { p - first } else { 0 };
        let a = mi as i64 * i64::from(n);
        for i in 0..n as usize {
            let ii = i as i64;
            h64[(lay.ids + a + ii) as usize] = if i == 0 { a_acc } else { i64::from(noise) };
            h64[(lay.positions + a + ii) as usize] = p + ii;
            h32[(lay.counts + a + ii) as usize] = to_i32_signed(count);
            h32[(lay.lo + a + ii) as usize] = to_i32_signed(p);
            h32[(lay.hi + a + ii) as usize] = to_i32_signed(p + i64::from(n) - 1);
        }
        for e in 0..n as usize * window as usize {
            let j = (e % window as usize) as i64;
            let token = if j < count {
                to_i32_signed(m[1] * i64::from(ring) + (first + j).rem_euclid(i64::from(ring)))
            } else {
                -1
            };
            h32[(lay.tokens + a * w + e as i64) as usize] = token;
        }
    }
}

/// The leader's op_propose message for `ms` into `buf` (2 + 3 x 16 words).
///
/// Upstream: `dspark_rows.zig:165  pub fn proposeMsg`.
///
/// # Errors
/// [`Error::BadPlan`] for an empty member list or a too-small buffer.
pub fn propose_msg<'a>(ms: &[Member], buf: &'a mut [i64]) -> Result<&'a [i64], Error> {
    if ms.is_empty() || 2 + 3 * ms.len() > buf.len() {
        return Err(Error::BadPlan);
    }
    buf[0] = OP_PROPOSE;
    buf[1] = ms.len() as i64;
    for (i, m) in ms.iter().enumerate() {
        buf[2 + 3 * i] = i64::from(m.slot);
        buf[3 + 3 * i] = i64::from(m.anchor);
        buf[4 + 3 * i] = to_i64(m.start);
    }
    Ok(&buf[..2 + 3 * ms.len()])
}

/// A follower's members from op_propose (`valid` its own per-slot context
/// starts).
///
/// Upstream: `dspark_rows.zig:178  pub fn proposeOf`.
///
/// # Errors
/// [`Error::BadPlan`] for a wrong op/length/count, an out-of-range slot or
/// a negative/overflowing field.
pub fn propose_of<'a>(
    msg: &[i64],
    valid: &[u64],
    out: &'a mut [Member],
) -> Result<&'a mut [Member], Error> {
    if msg.len() < 2 || msg[0] != OP_PROPOSE {
        return Err(Error::BadPlan);
    }
    let k = usize::try_from(msg[1]).map_err(|_| Error::BadPlan)?;
    if k == 0 || k > out.len() || msg.len() != 2 + 3 * k {
        return Err(Error::BadPlan);
    }
    for (i, m) in out[..k].iter_mut().enumerate() {
        let slot = u32::try_from(msg[2 + 3 * i]).map_err(|_| Error::BadPlan)?;
        if slot as usize >= valid.len() {
            return Err(Error::BadPlan);
        }
        let anchor = u32::try_from(msg[3 + 3 * i]).map_err(|_| Error::BadPlan)?;
        let start = u64::try_from(msg[4 + 3 * i]).map_err(|_| Error::BadPlan)?;
        *m = Member {
            slot,
            anchor,
            start,
            valid: valid[slot as usize],
        };
    }
    Ok(&mut out[..k])
}

/// Where an ingest's taps rows are: `src` (0 `"w.taps"`, 1 the stash, -1 not
/// on the device) and the row within it.
///
/// Upstream: `dspark_rows.zig:194  pub const TapsAt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapsAt {
    pub src: i64,
    pub skip: i64,
}

/// A slot's taps rows `row0 .. row0 + n` in `"w.taps"` or the stash; rows
/// not on the device restart the context.
///
/// Upstream: `dspark_rows.zig:197  pub fn locate`.
///
/// # Errors
/// [`Error::Rows`] for an address outside the bases or misaligned to
/// `stride`.
///
/// # Panics
/// When `stride == 0`, as upstream's remainder.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream dspark_rows.locate's parameter list"
)]
pub fn locate(
    address: u64,
    rows: u32,
    stride: u64,
    row0: u32,
    n: u32,
    ingest_rows: u32,
    taps_base: u64,
    stash: [u64; 2],
) -> Result<TapsAt, Error> {
    if u64::from(row0) + u64::from(n) > u64::from(rows) || n > ingest_rows {
        return Ok(TapsAt { src: -1, skip: 0 });
    }
    let in_stash =
        address >= stash[0] && address.checked_sub(stash[0]).is_some_and(|d| d < stash[1]);
    let base = if in_stash { stash[0] } else { taps_base };
    if address < base || (address - base) % stride != 0 {
        return Err(Error::Rows);
    }
    let skip = (address - base) / stride + u64::from(row0);
    let skip = i64::try_from(skip).map_err(|_| Error::Rows)?;
    Ok(TapsAt {
        src: i64::from(in_stash),
        skip,
    })
}

/// The ranks' gathered candidates `[W][R][2k]` (values, then ids as fp32
/// bits) into rows of `[W k]`: `cand` ids, `cval`.
///
/// Upstream: `dspark_rows.zig:203  pub fn ungather`.
///
/// # Panics
/// When the slices are shorter than the described layout, as upstream's
/// slice indexing.
pub fn ungather(all: &[f32], world: usize, r: usize, k: usize, cand: &mut [i32], cval: &mut [f32]) {
    let c = world * k;
    for w in 0..world {
        for i in 0..r {
            let src = &all[(w * r + i) * 2 * k..][..2 * k];
            cval[i * c + w * k..][..k].copy_from_slice(&src[..k]);
            for (v, o) in src[k..].iter().zip(cand[i * c + w * k..][..k].iter_mut()) {
                *o = v.to_bits() as i32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::draft_dspark::{Context, Shape};
    use crate::dspark_layout::ring_rows;

    /// Port-added: environment defaults/group bounds without mutating the
    /// process environment (the registered readers are read as unset).
    #[test]
    fn port_added_env_defaults_and_max_group() {
        if std::env::var_os("TF_DSV41_SLOT_DRAFTS").is_none() {
            assert!(!enabled().unwrap());
        }
        assert_eq!(max_group(5), 3);
        assert_eq!(max_group(16), 1);
        assert_eq!(max_group(1), 15);
        if std::env::var_os("TF_DSV41_ROWS_CAP").is_none()
            && std::env::var_os("TF_DSV41_SLOTS").is_none()
            && std::env::var_os("TF_DSV41_SLOT_DRAFT_GROUP").is_none()
        {
            assert_eq!(group_from_env(5).unwrap(), 3);
            assert_eq!(group_from_env(1).unwrap(), 15);
        }
    }

    /// Mirrors the layout half of `slot_drafts_test.zig:35  test "one slot:
    /// Layout.of(1) is the one-slot statics..."`. The emitter comparisons
    /// (`emitPass`/`emitPassSlots`, `emitIngest`/`emitIngestAt`) are blocked:
    /// `dspark_emit` and the block emitter are not ported.
    #[test]
    fn one_slot_layout_of_1_is_the_one_slot_statics() {
        let cfg = Config::default();
        let n = i64::from(cfg.dspark_block);
        let one = Statics {
            n,
            window: i64::from(cfg.window),
            lay: None,
        };
        let l = Layout::of(1, n, i64::from(cfg.window));
        let lay = Statics {
            n,
            window: i64::from(cfg.window),
            lay: Some(l),
        };
        assert_eq!(one.ids(), lay.ids());
        assert_eq!(one.positions(), lay.positions());
        assert_eq!(one.read_rows(), lay.read_rows());
        assert_eq!(one.write_rows(), lay.write_rows());
        assert_eq!(one.len64(), lay.len64());
        assert_eq!(one.tokens(), lay.tokens());
        assert_eq!(one.counts(), lay.counts());
        assert_eq!(one.lo(), lay.lo());
        assert_eq!(one.hi(), lay.hi());
        assert_eq!(one.len32(), lay.len32());
        assert_eq!(one.ipar(), lay.ipar());
        assert_eq!(one.start(), lay.start());
        assert_eq!(one.anchor(), lay.anchor());
        assert_eq!(one.fpar(), lay.fpar());
    }

    /// Mirrors `slot_drafts_test.zig:123  test "stage: Python's row-mode
    /// DraftInputs (ids, positions, ring slots, the context in the stacked
    /// ring)"`.
    #[test]
    fn stage_is_pythons_row_mode_draft_inputs() {
        let n: u32 = 5;
        let w: u32 = 128;
        let ring: u32 = 256;
        let lay = Layout::of(2, i64::from(n), i64::from(w));
        let mut h64 = [0i64; 256];
        let mut h32 = [0i32; 4096];
        let ms = [
            Member {
                slot: 3,
                anchor: 77,
                start: 300,
                valid: 0,
            },
            Member {
                slot: 1,
                anchor: 9,
                start: 40,
                valid: 35,
            },
        ];
        stage(lay, n, w, ring, 2, &ms, &mut h64, &mut h32);
        let i64s = |h: &[i64], o: i64, i: usize| h[o as usize + i];
        let i32s = |h: &[i32], o: i64, i: usize| h[o as usize + i];
        assert_eq!(77, i64s(&h64, lay.ids, 0));
        assert_eq!(2, i64s(&h64, lay.ids, 1));
        assert_eq!(9, i64s(&h64, lay.ids, 5));
        assert_eq!(304, i64s(&h64, lay.positions, 4));
        assert_eq!(40, i64s(&h64, lay.positions, 5));
        assert_eq!(3, i64s(&h64, lay.read, 4));
        assert_eq!(1, i64s(&h64, lay.write, 9));
        // slot 3 at 300: positions 172 .. 299 (the window), rows 3 x 256 +
        // p % 256, every row of the slot alike
        assert_eq!(w as i32, i32s(&h32, lay.counts, 0));
        assert_eq!(3 * 256 + 172, i32s(&h32, lay.tokens, 0));
        assert_eq!(
            3 * 256 + (299 % 256),
            i32s(&h32, lay.tokens, 4 * w as usize + w as usize - 1)
        );
        // slot 1 at 40 with valid 35: positions 35 .. 39 only
        assert_eq!(5, i32s(&h32, lay.counts, 5));
        assert_eq!(256 + 35, i32s(&h32, lay.tokens, 5 * w as usize));
        assert_eq!(-1, i32s(&h32, lay.tokens, 5 * w as usize + 5));
        assert_eq!(40, i32s(&h32, lay.lo, 9));
        assert_eq!(44, i32s(&h32, lay.hi, 9));
        // no array overlaps the next one
        assert!(
            lay.positions >= lay.ids + 10
                && lay.read >= lay.positions + 10
                && lay.write >= lay.read + 10
        );
        assert!(
            lay.counts >= lay.tokens + 10 * i64::from(w)
                && lay.lo >= lay.counts + 10
                && lay.hi >= lay.lo + 10
        );
    }

    /// Mirrors `slot_drafts_test.zig:162  test "groups, messages, taps
    /// placement, the gather's order"`.
    #[test]
    fn groups_messages_taps_placement_the_gathers_order() {
        let mut gs = [[0usize; 2]; 16];
        assert_eq!(2, groups(4, 3, &mut gs));
        assert_eq!(gs[0], [0, 2]);
        assert_eq!(gs[1], [2, 4]);
        assert_eq!(1, groups(3, 3, &mut gs));
        assert_eq!(2, groups(5, 3, &mut gs));
        assert_eq!(gs[1], [3, 5]);
        assert_eq!(4, groups(4, 1, &mut gs));
        assert_eq!(3, max_group(5));
        assert_eq!(1, max_group(16));
        assert_eq!(0, groups(0, 3, &mut gs));

        let ms = [
            Member {
                slot: 0,
                anchor: 5,
                start: 10,
                valid: 0,
            },
            Member {
                slot: 2,
                anchor: 6,
                start: 70,
                valid: 0,
            },
        ];
        let mut buf = [0i64; 50];
        let msg = propose_msg(&ms, &mut buf).unwrap().to_vec();
        let valid = [4u64, 0, 61, 0];
        let mut out = [Member::default(); 3];
        let got = propose_of(&msg, &valid, &mut out).unwrap();
        assert_eq!(2, got.len());
        assert_eq!(4, got[0].valid);
        assert_eq!(61, got[1].valid);
        assert_eq!(6, got[1].anchor);
        assert_eq!(
            Err(Error::BadPlan),
            propose_of(&msg, &valid, &mut out[..1]).map(|_| ())
        );

        let taps: u64 = 0x10000;
        let stride: u64 = 2 * 3 * 4096;
        let stash = [0x900000u64, 16 * 4 * stride];
        // in "w.taps": the slot's rows from row 4 of the window, rows 1 .. 3
        // of them
        assert_eq!(
            TapsAt { src: 0, skip: 5 },
            locate(taps + 4 * stride, 6, stride, 1, 3, 6, taps, stash).unwrap()
        );
        // stashed: slot 2's block of the stash
        assert_eq!(
            TapsAt { src: 1, skip: 32 },
            locate(stash[0] + 32 * stride, 4, stride, 0, 4, 6, taps, stash).unwrap()
        );
        // past the taps (a resumed prompt) or past the planned rows: not on
        // the device
        assert_eq!(
            -1,
            locate(taps, 6, stride, 0, 7, 16, taps, stash).unwrap().src
        );
        assert_eq!(
            -1,
            locate(taps, 128, stride, 0, 100, 16, taps, stash)
                .unwrap()
                .src
        );
        assert_eq!(
            Err(Error::Rows),
            locate(taps + 3, 6, stride, 0, 1, 6, taps, stash).map(|_| ())
        );

        // [W][R][2k] -> rows of [W k]
        let all = [
            1.0f32,
            2.0,
            f32::from_bits(10),
            f32::from_bits(11),
            3.0,
            4.0,
            f32::from_bits(12),
            f32::from_bits(13),
            5.0,
            6.0,
            f32::from_bits(20),
            f32::from_bits(21),
            7.0,
            8.0,
            f32::from_bits(22),
            f32::from_bits(23),
        ];
        let mut cand = [0i32; 8];
        let mut cval = [0f32; 8];
        ungather(&all, 2, 2, 2, &mut cand, &mut cval);
        assert_eq!(cand, [10, 11, 20, 21, 12, 13, 22, 23]);
        assert_eq!(cval, [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);
        // saved message words keep the op and count encoding
        assert_eq!(msg[0], OP_PROPOSE);
        assert_eq!(msg[1], 2);
        assert_eq!((OP_INGEST, OP_RESET), (40, 42));
        // short message buffer refuses
        assert_eq!(
            propose_msg(&ms, &mut buf[..5]).map(|_| ()),
            Err(Error::BadPlan)
        );
    }

    /// Mirrors `slot_drafts_test.zig:207  test "the speculative pass's device
    /// start: ds_stage's arithmetic over the placeholder staging == the
    /// host's statics"`.
    #[test]
    fn the_speculative_passs_device_start_ds_stage_arithmetic_matches_host_statics() {
        let cfg = Config::default();
        let st = Statics {
            n: i64::from(cfg.dspark_block),
            window: i64::from(cfg.window),
            lay: None,
        };
        let ring = ring_rows(&cfg) as u64;
        let shape = Shape {
            block: cfg.dspark_block,
            window: cfg.window,
            noise: cfg.dspark_noise_token,
            ..Shape::default()
        };
        let mut want64 = [0i64; 64];
        let mut want32 = [0i32; 1024];
        let mut got64 = [0i64; 64];
        let mut got32 = [0i32; 1024];
        let l64 = st.len64() as usize;
        let l32 = st.len32() as usize;
        for p in [1u64, 2, 5, 127, 128, 129, 200, 255, 256, 257, 4000, 1 << 20] {
            for valid in [0u64, 1, 64, 150, 3999] {
                if valid > p {
                    continue;
                }
                for nw in [1u32, 3, 6] {
                    let window_start = p - p.min(u64::from(nw));
                    let mut pick = [0i64; 16];
                    pick[nw as usize] = 2; // accepted (unused by the statics)
                    pick[nw as usize + 1] = 77_123; // bonus
                    pick[nw as usize + 2] = p as i64;
                    stage_one(
                        st,
                        ring,
                        cfg.dspark_noise_token,
                        valid,
                        77_123,
                        p,
                        &mut want64[..l64],
                        &mut want32[..l32],
                    );
                    stage_one(
                        st,
                        ring,
                        cfg.dspark_noise_token,
                        valid,
                        0,
                        window_start,
                        &mut got64[..l64],
                        &mut got32[..l32],
                    );
                    stage_mirror(
                        st,
                        ring,
                        cfg.dspark_noise_token,
                        valid,
                        &pick,
                        nw as usize,
                        &mut got64[..l64],
                        &mut got32[..l32],
                    );
                    assert_eq!(want64[..l64], got64[..l64]);
                    assert_eq!(want32[..l32], got32[..l32]);
                    // stageOne's context == Context.of's (the old
                    // fillStatics' rule)
                    let c = Context::of(shape, p, valid);
                    assert_eq!(c.count as i32, want32[st.counts() as usize]);
                    if c.count > 0 {
                        assert_eq!((c.first % ring) as i32, want32[st.tokens() as usize]);
                    }
                }
            }
        }
    }

    /// Mirrors `slot_drafts_test.zig:243  test "the slot passes' device
    /// start: ds_accept_rows / ds_stage_rows over the placeholder staging ==
    /// the host's statics"`.
    #[test]
    fn the_slot_passess_device_start_accept_and_stage_rows_match_host_statics() {
        let cfg = Config::default();
        let n = cfg.dspark_block;
        let w = cfg.window;
        let ring = ring_rows(&cfg) as u32;
        let noise = cfg.dspark_noise_token;
        // a 4-slot row window: slot 2 (rows 0-5), slot 0 (6-8), slot 3
        // (9-14), slot 1 (15)
        let segs = [[0i64, 6, 300], [6, 3, 129], [9, 6, 5000], [15, 1, 40]];
        let seg_slot = [2u32, 0, 3, 1];
        let mut ids = [0i64; 16];
        let mut picks = [0i64; 16];
        for i in 0..16 {
            ids[i] = 1000 + i as i64;
            picks[i] = 5000 + i as i64;
        }
        // accepted 3 for slot 2 (picks 0..2 equal the next rows' ids), 0 for
        // slot 0, 5 (all) for slot 3, 0 for slot 1
        picks[..3].copy_from_slice(&ids[1..4]);
        picks[9..14].copy_from_slice(&ids[10..15]);
        let mut acc = [[0i64; 3]; 4];
        accept_mirror(&picks, &ids, &segs, &mut acc);
        assert_eq!([3, picks[3], 304], acc[0]);
        assert_eq!([0, picks[6], 130], acc[1]);
        assert_eq!([5, picks[14], 5006], acc[2]);
        assert_eq!([0, picks[15], 41], acc[3]);
        let valids = [0u64, 100, 4990, 0];
        // groups of 1-4 members in sorted-slot order, as afterPick forms them
        for g in [[0usize, 4], [0, 2], [2, 4], [1, 2]] {
            let gk = g[1] - g[0];
            let lay = Layout::of(gk as i64, i64::from(n), i64::from(w));
            let mut want64 = [0i64; 256];
            let mut want32 = [0i32; 8192];
            let mut got64 = [0i64; 256];
            let mut got32 = [0i32; 8192];
            let mut ms_want = [Member::default(); 4];
            let mut ms_ph = [Member::default(); 4];
            let mut mem = [[0i64; 3]; 4];
            for j in g[0]..g[1] {
                let i = j - g[0];
                let sl = seg_slot[j];
                ms_want[i] = Member {
                    slot: sl,
                    anchor: acc[j][1] as u32,
                    start: acc[j][2] as u64,
                    valid: valids[j],
                };
                ms_ph[i] = Member {
                    slot: sl,
                    anchor: 0,
                    start: segs[j][2] as u64,
                    valid: valids[j],
                };
                mem[i] = [j as i64, i64::from(sl), valids[j] as i64];
            }
            let l64 = lay.len64 as usize;
            let l32 = lay.len32 as usize;
            stage(
                lay,
                n,
                w,
                ring,
                noise,
                &ms_want[..gk],
                &mut want64[..l64],
                &mut want32[..l32],
            );
            stage(
                lay,
                n,
                w,
                ring,
                noise,
                &ms_ph[..gk],
                &mut got64[..l64],
                &mut got32[..l32],
            );
            stage_rows_mirror(
                lay,
                n,
                w,
                ring,
                noise,
                &acc,
                &mem[..gk],
                &mut got64[..l64],
                &mut got32[..l32],
            );
            assert_eq!(want64[..l64], got64[..l64]);
            assert_eq!(want32[..l32], got32[..l32]);
        }
    }
}
