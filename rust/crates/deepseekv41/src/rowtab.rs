//! Row mode's per-row metadata: a mixed-slot window padded to a bucket, its
//! per-row values as one int64 device table.
//!
//! Port of `zig/src/families/deepseek_v41/rowtab.zig` (206 lines).

/// The row buckets (rowtab.zig:5).
pub const BUCKETS: [u32; 14] = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64];

/// Rows a slot's window holds at most (rowtab.zig:7).
pub const SEG_MAX: u32 = 16;

/// The table's columns (rowtab.zig:8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Col {
    Ids,
    Pos,
    Rslot,
    Wslot,
    Prev,
    Src,
}

impl Col {
    fn index(self) -> usize {
        match self {
            Col::Ids => 0,
            Col::Pos => 1,
            Col::Rslot => 2,
            Col::Wslot => 3,
            Col::Prev => 4,
            Col::Src => 5,
        }
    }
}

/// The column count (rowtab.zig:9).
pub const NCOL: usize = 6;

/// One slot's window of a mix: its slot, first position and rows
/// (rowtab.zig:16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub slot: u32,
    pub start: u64,
    pub rows: u32,
}

/// The metadata refusals (rowtab.zig:39).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoWindow,
    SlotTwice,
    SegmentRows,
    TooManyRows,
    PastLimit,
    SlotRange,
    IdCount,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoWindow => "NoWindow",
            Error::SlotTwice => "SlotTwice",
            Error::SegmentRows => "SegmentRows",
            Error::TooManyRows => "TooManyRows",
            Error::PastLimit => "PastLimit",
            Error::SlotRange => "SlotRange",
            Error::IdCount => "IdCount",
        })
    }
}

impl std::error::Error for Error {}

/// The smallest bucket of `cap` or fewer rows holding `n`, or none
/// (rowtab.zig:19 bucketRows).
pub fn bucket_rows(n: u32, cap: u32) -> Option<u32> {
    BUCKETS
        .iter()
        .copied()
        .find(|b| *b >= n && *b <= cap)
}

/// Each window's rows `[a, b)` in the padded run (rowtab.zig:25 bounds).
pub fn bounds(mix: &[Seg], out: &mut [[u32; 2]]) {
    let mut a: u32 = 0;
    for (m, o) in mix.iter().zip(out.iter_mut()) {
        *o = [a, a + m.rows];
        a += m.rows;
    }
}

/// The mix's rows.
pub fn total_rows(mix: &[Seg]) -> u32 {
    mix.iter().map(|m| m.rows).sum()
}

/// Checks a mix: windows of 1..=16 rows, no slot twice, within the limit and
/// the slots (rowtab.zig:42 check).
///
/// # Errors
/// The named refusal.
pub fn check(mix: &[Seg], slots: u32, limit: u64) -> Result<(), Error> {
    if mix.is_empty() {
        return Err(Error::NoWindow);
    }
    let mut seen: u64 = 0;
    for m in mix {
        if m.slot >= slots || m.slot >= 64 {
            return Err(Error::SlotRange);
        }
        let bit = 1u64 << m.slot;
        if seen & bit != 0 {
            return Err(Error::SlotTwice);
        }
        seen |= bit;
        if m.rows < 1 || m.rows > SEG_MAX {
            return Err(Error::SegmentRows);
        }
        if m.start
            .checked_add(u64::from(m.rows))
            .is_none_or(|end| end > limit)
        {
            return Err(Error::PastLimit);
        }
    }
    Ok(())
}

/// The last position any row of the mix holds (rowtab.zig:56 lastPos).
pub fn last_pos(mix: &[Seg]) -> u64 {
    mix.iter()
        .map(|m| m.start + u64::from(m.rows) - 1)
        .max()
        .unwrap_or(0)
}

/// The table `[NCOL, rmax]` of `mix` padded to `R` rows, then rslot as int32
/// `[rmax]` (rowtab.zig:63 plan).
///
/// # Errors
/// [`Error::IdCount`] for a wrong id count, [`Error::TooManyRows`] past the
/// padded rows, or [`Error::SlotRange`] for a slot past the mix's slots.
#[allow(clippy::too_many_arguments)]
pub fn plan(
    mix: &[Seg],
    ids: &[u32],
    r: u32,
    rmax: u32,
    slots: u32,
    out: &mut [i64],
    rslot32: &mut [i32],
) -> Result<(), Error> {
    let n = total_rows(mix) as usize;
    if ids.len() != n {
        return Err(Error::IdCount);
    }
    if n < 1 || n > r as usize || r > rmax {
        return Err(Error::TooManyRows);
    }
    assert!(out.len() >= NCOL * rmax as usize && rslot32.len() >= rmax as usize);
    let at = |c: Col, row: usize| c.index() * rmax as usize + row;
    for (i, t) in ids.iter().enumerate() {
        out[at(Col::Ids, i)] = i64::from(*t);
    }
    let mut a: usize = 0;
    for m in mix {
        if m.slot >= slots {
            return Err(Error::SlotRange);
        }
        let s = i64::from(m.slot);
        for k in 0..m.rows as usize {
            let row = a + k;
            out[at(Col::Pos, row)] = (m.start + k as u64) as i64;
            out[at(Col::Rslot, row)] = s;
            out[at(Col::Wslot, row)] = s;
            // the slot's carry for the window's first row, else the row before
            out[at(Col::Prev, row)] = if k == 0 {
                s
            } else {
                i64::from(slots) + row as i64 - 1
            };
            out[at(Col::Src, row)] = row as i64;
        }
        a += m.rows as usize;
    }
    // padding: the last real row, writing nothing
    let last = n - 1;
    for row in n..r as usize {
        for c in [Col::Ids, Col::Pos, Col::Rslot, Col::Prev, Col::Src] {
            out[at(c, row)] = out[at(c, last)];
        }
        out[at(Col::Wslot, row)] = -1;
    }
    for (dst, src) in rslot32[..r as usize]
        .iter_mut()
        .zip(&out[Col::Rslot.index() * rmax as usize..][..r as usize])
    {
        *dst = *src as i32;
    }
    Ok(())
}

/// The device table's bytes: the int64 columns then the int32 rslot copy
/// (rowtab.zig:107 tableBytes).
pub fn table_bytes(rmax: u32) -> usize {
    8 * NCOL * rmax as usize + 4 * rmax as usize
}

/// A column's byte offset in the table (rowtab.zig:112 colOffset).
pub fn col_offset(c: Col, rmax: u32) -> usize {
    8 * c.index() * rmax as usize
}

/// The int32 rslot copy's byte offset (rowtab.zig:117 rslot32Offset).
pub fn rslot32_offset(rmax: u32) -> usize {
    8 * NCOL * rmax as usize
}

/// Split a mix into forwards of at most `cap` rows, segments whole and in
/// order; `out` gets `[first, end)` and the count is returned
/// (rowtab.zig:122 pack).
///
/// # Errors
/// [`Error::SegmentRows`] for one segment past the cap,
/// [`Error::TooManyRows`] for more forwards than `out` holds.
pub fn pack(mix: &[Seg], cap: u32, out: &mut [[usize; 2]]) -> Result<usize, Error> {
    let mut k: usize = 0;
    let mut i: usize = 0;
    while i < mix.len() {
        let mut rows: u32 = 0;
        let mut j = i;
        while j < mix.len() && rows + mix[j].rows <= cap {
            rows += mix[j].rows;
            j += 1;
        }
        if j == i {
            return Err(Error::SegmentRows);
        }
        if k == out.len() {
            return Err(Error::TooManyRows);
        }
        out[k] = [i, j];
        k += 1;
        i = j;
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (rowtab.zig:142): buckets and the largest a cap
    /// allows.
    #[test]
    fn the_buckets_round_up_within_the_cap() {
        assert_eq!(bucket_rows(1, 64), Some(1));
        assert_eq!(bucket_rows(8, 64), Some(8));
        assert_eq!(bucket_rows(9, 64), Some(12));
        assert_eq!(bucket_rows(13, 64), Some(16));
        assert_eq!(bucket_rows(49, 64), Some(64));
        assert_eq!(bucket_rows(65, 64), None);
        assert_eq!(bucket_rows(17, 16), None);
    }

    /// Upstream's second walk (rowtab.zig:152): the plan matches Python's
    /// `plan_rows`, padding mirrors the last real row and writes nothing.
    #[test]
    fn the_plan_matches_the_python_reference() {
        let mix = [
            Seg {
                slot: 2,
                start: 10,
                rows: 3,
            },
            Seg {
                slot: 0,
                start: 40,
                rows: 2,
            },
        ];
        let ids = [7u32, 8, 9, 100, 101];
        let rmax = 16u32;
        let mut t = [0i64; NCOL * 16];
        let mut r32 = [0i32; 16];
        plan(&mix, &ids, 8, rmax, 4, &mut t, &mut r32).unwrap();
        let c = |x: &[i64], k: Col| -> Vec<i64> { x[k.index() * rmax as usize..][..8].to_vec() };
        assert_eq!(c(&t, Col::Ids), [7, 8, 9, 100, 101, 101, 101, 101]);
        assert_eq!(c(&t, Col::Pos), [10, 11, 12, 40, 41, 41, 41, 41]);
        assert_eq!(c(&t, Col::Rslot), [2, 2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(c(&t, Col::Wslot), [2, 2, 2, 0, 0, -1, -1, -1]);
        assert_eq!(c(&t, Col::Prev), [2, 4, 5, 0, 7, 7, 7, 7]);
        assert_eq!(c(&t, Col::Src), [0, 1, 2, 3, 4, 4, 4, 4]);
        assert_eq!(&r32[..8], &[2, 2, 2, 0, 0, 0, 0, 0]);
        let mut b = [[0u32; 2]; 2];
        bounds(&mix, &mut b);
        assert_eq!(b[0], [0, 3]);
        assert_eq!(b[1], [3, 5]);
        assert_eq!(last_pos(&mix), 41);
        assert_eq!(
            plan(&mix, &ids, 4, rmax, 4, &mut t, &mut r32),
            Err(Error::TooManyRows)
        );
        assert_eq!(
            plan(&mix, &ids[..4], 8, rmax, 4, &mut t, &mut r32),
            Err(Error::IdCount)
        );
    }

    /// Upstream's third walk (rowtab.zig:182): the checks.
    #[test]
    fn the_mix_checks_refuse_by_name() {
        check(
            &[
                Seg {
                    slot: 0,
                    start: 0,
                    rows: 1,
                },
                Seg {
                    slot: 3,
                    start: 5,
                    rows: 16,
                },
            ],
            4,
            4096,
        )
        .unwrap();
        let one = |slot, start, rows| Seg { slot, start, rows };
        assert_eq!(
            check(&[one(1, 0, 1), one(1, 5, 1)], 4, 4096),
            Err(Error::SlotTwice)
        );
        assert_eq!(check(&[one(0, 0, 17)], 4, 4096), Err(Error::SegmentRows));
        assert_eq!(check(&[one(0, 4095, 2)], 4, 4096), Err(Error::PastLimit));
        assert_eq!(check(&[one(4, 0, 1)], 4, 4096), Err(Error::SlotRange));
        assert_eq!(check(&[], 4, 4096), Err(Error::NoWindow));
    }

    /// Upstream's fourth walk (rowtab.zig:191): forward packing under the row
    /// cap keeps each segment whole.
    #[test]
    fn the_pack_splits_forwards_under_the_cap() {
        let mix = [
            Seg {
                slot: 0,
                start: 0,
                rows: 9,
            },
            Seg {
                slot: 1,
                start: 0,
                rows: 7,
            },
            Seg {
                slot: 2,
                start: 0,
                rows: 4,
            },
            Seg {
                slot: 3,
                start: 0,
                rows: 16,
            },
        ];
        let mut out = [[0usize; 2]; 4];
        assert_eq!(pack(&mix, 16, &mut out), Ok(3));
        assert_eq!(out[0], [0, 2]);
        assert_eq!(out[1], [2, 3]);
        assert_eq!(out[2], [3, 4]);
        assert_eq!(pack(&mix, 64, &mut out), Ok(1));
        assert_eq!(pack(&mix, 8, &mut out), Err(Error::SegmentRows));
    }

    /// Upstream's fifth walk (rowtab.zig:202): the device table's layout.
    #[test]
    fn the_table_layout_is_the_columns_then_rslot() {
        assert_eq!(table_bytes(64), 8 * 6 * 64 + 4 * 64);
        assert_eq!(col_offset(Col::Pos, 64), 512);
        assert_eq!(rslot32_offset(64), 3072);
    }
}
