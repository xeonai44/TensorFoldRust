//! The DSpark drafter's kernels (inkling2/dspark.cu): tap mix, norms, q/k
//! prep, block attention, the Markov head.
//!
//! Port of `zig/src/families/inkling2/dspark_ops.zig` (490 lines). The host
//! ABI records, shape refusals, chunk arithmetic and batched stream/row
//! checks are ported; the CUDA `Kernels` table and every launch stay
//! documented GPU/runtime gaps.

/// Keys a block attention chunk covers (absolute positions, so a row's bits
/// never depend on the call) (upstream `dspark_ops.zig:6  pub const chunk`).
pub const CHUNK: usize = 1024;
/// Query rows x query heads of one key head a block attention call holds at
/// most (upstream `dspark_ops.zig:8  pub const max_q`).
pub const MAX_Q: usize = 48;
/// The Markov rank the head's kernels hold
/// (upstream `dspark_ops.zig:10  pub const rank`).
pub const RANK: usize = 256;
/// The attention head width dspark.cu's kD fixes
/// (upstream `dspark_ops.zig:12  pub const head_dim`).
pub const HEAD_DIM: usize = 128;
/// Rows a block drafts at most (upstream `dspark_ops.zig:14  pub const max_rows`).
pub const MAX_ROWS: usize = 8;

/// Why a DSpark launch was refused on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2DraftShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2DraftShape => "Inkling2DraftShape",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A draft head these kernels would run wrong is refused: any other Markov
/// rank or head_dim, or a longer block
/// (upstream `dspark_ops.zig:17  pub fn checkHead`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_head(markov_rank: usize, dim: usize, block: usize) -> Result<()> {
    if markov_rank != RANK || dim != HEAD_DIM || block == 0 || block > MAX_ROWS {
        return Err(Error::Inkling2DraftShape);
    }
    Ok(())
}

/// dspark.cu's QkArgs, field for field
/// (upstream `dspark_ops.zig:22  pub const QkArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QkArgs {
    pub x: u64,
    pub qw: u64,
    pub kw: u64,
    pub q: u64,
    pub kc: u64,
    pub vc: u64,
    pub ld: i64,
    pub hq: i32,
    pub hk: i32,
    pub ring: i32,
    pub pos0: i32,
    pub eps: f32,
    pub theta: f32,
}

/// dspark.cu's AttnArgs, field for field
/// (upstream `dspark_ops.zig:39  pub const AttnArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttnArgs {
    pub q: u64,
    pub kc: u64,
    pub vc: u64,
    pub po: u64,
    pub pml: u64,
    pub t: i32,
    pub hq: i32,
    pub hk: i32,
    pub ring: i32,
    pub lo: i32,
    pub hi: i32,
    pub c0: i32,
    pub scale: f32,
}

/// dspark_many.cuh's DspStream, field for field: a stream's caches by layer,
/// f_rnn, anchor, keys, race (upstream `dspark_ops.zig:277  pub const Stream`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stream {
    pub kc: [u64; 8],
    pub vc: [u64; 8],
    pub frnn: u64,
    pub seed: u64,
    pub p: i32,
    pub race: i32,
    pub inv_t: f32,
    pub lo: [i32; 8],
    pub pad: i32,
}

impl Default for Stream {
    fn default() -> Self {
        Stream {
            kc: [0; 8],
            vc: [0; 8],
            frnn: 0,
            seed: 0,
            p: 0,
            race: 0,
            inv_t: 0.0,
            lo: [0; 8],
            pad: 0,
        }
    }
}

/// A stream table on the device and the host copy the launchers check
/// (upstream `dspark_ops.zig:290  pub const Table`).
pub struct Table<'a> {
    pub dev: u64,
    pub host: &'a [Stream],
}

/// The rows of a batched q/k launch: (stream, position) pairs
/// (upstream `dspark_ops.zig:293  pub const Rows`).
pub struct Rows<'a> {
    pub dev: u64,
    pub host: &'a [[i32; 2]],
}

/// The q/k launch's refusals: a negative head count, no key head, no ring,
/// or rows narrower than their heads (upstream `dspark_ops.zig:149  pub fn checkQk`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_qk(q: &QkArgs) -> Result<()> {
    if q.hq < 0 || q.hk <= 0 || q.ring <= 0 {
        return Err(Error::Inkling2DraftShape);
    }
    let need = (i64::from(q.hq) + 2 * i64::from(q.hk))
        .checked_mul(HEAD_DIM as i64)
        .ok_or(Error::Inkling2DraftShape)?;
    if q.ld < need {
        return Err(Error::Inkling2DraftShape);
    }
    Ok(())
}

/// Chunks a block's keys [lo, hi] span
/// (upstream `dspark_ops.zig:161  pub fn chunks`).
#[must_use]
pub fn chunks(lo: usize, hi: usize) -> usize {
    hi / CHUNK - lo / CHUNK + 1
}

/// Block attention's host check and chunk count
/// (upstream `dspark_ops.zig:166  pub fn attend`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_attend(at: &AttnArgs) -> Result<usize> {
    if at.lo < 0 || at.hi < 0 || at.t <= 0 || at.hk <= 0 || at.hq < 0 {
        return Err(Error::Inkling2DraftShape);
    }
    if at.hq % at.hk != 0 {
        return Err(Error::Inkling2DraftShape);
    }
    let lo = at.lo as usize;
    let hi = at.hi as usize;
    if lo > hi
        || at.t as usize * (at.hq / at.hk) as usize > MAX_Q
        || at.ring <= 0
        || hi - lo >= at.ring as usize
    {
        return Err(Error::Inkling2DraftShape);
    }
    Ok(chunks(lo, hi))
}

/// `silu`'s host check: inter must be a multiple of 64 columns
/// (upstream `dspark_ops.zig:188`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_silu(inter: usize) -> Result<()> {
    if inter % 64 != 0 {
        return Err(Error::Inkling2DraftShape);
    }
    Ok(())
}

/// `ctx`'s host check (upstream `dspark_ops.zig:202`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_ctx(rows: usize, r: usize) -> Result<()> {
    if rows > MAX_ROWS || r != RANK {
        return Err(Error::Inkling2DraftShape);
    }
    Ok(())
}

/// `rnn`'s host check (upstream `dspark_ops.zig:211`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_rnn(r: usize) -> Result<()> {
    if r != RANK {
        return Err(Error::Inkling2DraftShape);
    }
    Ok(())
}

/// `ctxMany`'s host check (upstream `dspark_ops.zig:349`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_ctx_many(rows: usize, r: usize) -> Result<()> {
    check_ctx(rows, r)
}

/// `rnnMany`'s host check (upstream `dspark_ops.zig:360`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_rnn_many(r: usize) -> Result<()> {
    check_rnn(r)
}

/// A batched q/k launch keeps the one-stream refusals, and each row names a
/// stream with caches at `layer`
/// (upstream `dspark_ops.zig:296  pub fn checkQkMany`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_qk_many(q: &QkArgs, tab: &[Stream], at: &[[i32; 2]], layer: usize) -> Result<()> {
    check_qk(q)?;
    if layer >= 8 || at.is_empty() {
        return Err(Error::Inkling2DraftShape);
    }
    for r in at {
        if r[0] < 0 || r[0] as usize >= tab.len() || r[1] < 0 {
            return Err(Error::Inkling2DraftShape);
        }
        let st = &tab[r[0] as usize];
        if st.kc[layer] == 0 || st.vc[layer] == 0 {
            return Err(Error::Inkling2DraftShape);
        }
    }
    Ok(())
}

/// Each stream's window [lo, p + T - 1] fits the ring and `maxc` chunks; the
/// partials hold `cap` chunks in all
/// (upstream `dspark_ops.zig:307  pub fn checkAttendMany`).
///
/// # Errors
/// [`Error::Inkling2DraftShape`].
pub fn check_attend_many(
    at: &AttnArgs,
    tab: &[Stream],
    layer: usize,
    maxc: usize,
    cap: usize,
) -> Result<()> {
    if at.t <= 0 || at.hk <= 0 || at.hq <= 0 || at.hq % at.hk != 0 {
        return Err(Error::Inkling2DraftShape);
    }
    if at.t as usize * (at.hq / at.hk) as usize > MAX_Q || at.ring <= 0 {
        return Err(Error::Inkling2DraftShape);
    }
    if layer >= 8 || tab.is_empty() || maxc == 0 || tab.len() * maxc > cap {
        return Err(Error::Inkling2DraftShape);
    }
    for st in tab {
        let lo = st.lo[layer];
        let hi = i64::from(st.p) + i64::from(at.t) - 1;
        if st.p < 0 || lo < 0 || i64::from(lo) > hi || hi - i64::from(lo) >= i64::from(at.ring)
        {
            return Err(Error::Inkling2DraftShape);
        }
        if chunks(lo as usize, hi as usize) > maxc || st.kc[layer] == 0 || st.vc[layer] == 0 {
            return Err(Error::Inkling2DraftShape);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dspark_ops.zig:401  test "dspark ops: argument structs keep dspark.cu's layouts; chunks by absolute position"`.
    #[test]
    fn dspark_ops_argument_structs_keep_dspark_cus_layouts_and_chunks_by_absolute_position() {
        assert_eq!(
            6 * 8 + 8 + 4 * 4 + 2 * 4,
            std::mem::size_of::<QkArgs>()
        );
        assert_eq!(5 * 8 + 8 * 4, std::mem::size_of::<AttnArgs>());
        assert_eq!(1, chunks(0, 1023));
        assert_eq!(2, chunks(1000, 1030));
    }

    /// Mirrors `dspark_ops.zig:408  test "dspark ops: a head, a block or a ring the kernels would run wrong is refused before a launch"`.
    #[test]
    fn dspark_ops_a_head_a_block_or_a_ring_the_kernels_would_run_wrong_is_refused_before_a_launch() {
        check_head(256, 128, 8).unwrap();
        assert_eq!(Err(Error::Inkling2DraftShape), check_head(8, 128, 8)); // tiny-random's rank
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_head(512, 128, 8)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_head(256, 64, 8)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_head(256, 128, 9)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_silu(4600) // not a multiple of 64 columns
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_rnn(512)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_ctx(8, 128)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_ctx(9, 256)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_ctx_many(9, 256)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_rnn_many(512)
        );
        let q = QkArgs {
            x: 0,
            qw: 0,
            kw: 0,
            q: 0,
            kc: 0,
            vc: 0,
            ld: 32 * 64,
            hq: 24,
            hk: 4,
            ring: 4096,
            pos0: 0,
            eps: 1e-6,
            theta: 1e6,
        };
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk(&q) // 64-wide heads
        );
        let at = AttnArgs {
            q: 0,
            kc: 0,
            vc: 0,
            po: 0,
            pml: 0,
            t: 8,
            hq: 24,
            hk: 4,
            ring: 4096,
            lo: 0,
            hi: 4096,
            c0: 0,
            scale: 1.0,
        };
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend(&at) // 4,097 keys in a 4,096-row ring
        );
    }

    /// Mirrors `dspark_ops.zig:429  test "dspark ops: a batched q/k launch keeps the one-stream refusals and checks its rows"`.
    #[test]
    fn dspark_ops_a_batched_qk_launch_keeps_the_one_stream_refusals_and_checks_its_rows() {
        let mut tab = [Stream::default(), Stream::default()];
        for (i, st) in tab.iter_mut().enumerate() {
            st.kc[2] = 0x1000 * (i as u64 + 1);
            st.vc[2] = 0x1000 * (i as u64 + 1) + 0x800;
        }
        let at = [[0i32, 70], [1, 4100], [1, 4101]];
        let q = QkArgs {
            x: 0,
            qw: 0,
            kw: 0,
            q: 0,
            kc: 0,
            vc: 0,
            ld: 32 * 128,
            hq: 24,
            hk: 4,
            ring: 4096,
            pos0: 0,
            eps: 1e-6,
            theta: 1e6,
        };
        check_qk_many(&q, &tab, &at, 2).unwrap();
        let mut bad = q;
        bad.ld = 32 * 64;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&bad, &tab, &at, 2) // rows narrower than their heads
        );
        bad = q;
        bad.ring = 0;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&bad, &tab, &at, 2)
        );
        bad = q;
        bad.hk = 0;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&bad, &tab, &at, 2)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&q, &tab, &at, 8) // the table holds 8 layers
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&q, &tab, &at, 1) // no caches at layer 1
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&q, &tab, &[], 2)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&q, &tab, &[[2, 70]], 2) // past the table
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&q, &tab, &[[-1, 70]], 2)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_qk_many(&q, &tab, &[[0, -1]], 2)
        );
    }

    /// Mirrors `dspark_ops.zig:460  test "dspark ops: a batched attention checks each window, the layer and the partials' room"`.
    #[test]
    fn dspark_ops_a_batched_attention_checks_each_window_the_layer_and_the_partials_room() {
        let mut tab = [
            Stream {
                p: 0,
                ..Stream::default()
            },
            Stream {
                p: 70_000,
                ..Stream::default()
            },
            Stream {
                p: 3000,
                ..Stream::default()
            },
        ];
        for (st, lo) in tab.iter_mut().zip([0i32, 70_000 - 4088, 2500]) {
            st.kc[3] = 0x1000;
            st.vc[3] = 0x2000;
            st.lo[3] = lo;
        }
        let at = AttnArgs {
            q: 0,
            kc: 0,
            vc: 0,
            po: 0,
            pml: 0,
            t: 8,
            hq: 24,
            hk: 4,
            ring: 4096,
            lo: 0,
            hi: 0,
            c0: 0,
            scale: 1.0,
        };
        check_attend_many(&at, &tab, 3, 5, 15).unwrap();
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &tab, 3, 5, 14) // partials for 14 chunks, 15 needed
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &tab, 3, 4, 15) // stream 1 spans 5 chunks
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &tab, 8, 5, 15)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &tab, 2, 5, 15) // no caches at layer 2
        );
        let mut bad = at;
        bad.ring = 4095;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&bad, &tab, 3, 5, 15) // stream 1's 4,096 keys alias
        );
        bad = at;
        bad.t = 9;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&bad, &tab, 3, 5, 15) // 54 query rows a key head
        );
        let mut late = tab;
        late[2].lo[3] = 3008;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &late, 3, 5, 15) // lo past hi
        );
        late = tab;
        late[0].p = -1;
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &late, 3, 5, 15)
        );
        assert_eq!(
            Err(Error::Inkling2DraftShape),
            check_attend_many(&at, &[], 3, 5, 15)
        );
    }
}
