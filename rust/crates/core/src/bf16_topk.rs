//! Exact bounded BF16 top-k contracts, CPU oracle and result decoding.
//!
//! Port of `zig/src/core/bf16_topk.zig` (76 lines) — the ABI records, the
//! shape checks, the host oracle, and the result decode whose guards pin
//! the GPU kernel's output bytes.

/// Rows per dispatch.
pub const MAX_ROWS: usize = 16;
/// Entries per row.
pub const MAX_K: usize = 16;
/// An unused entry's token.
pub const INVALID_TOKEN: u32 = u32::MAX;

/// Why a top-k shape, buffer or result refused (upstream bf16_topk.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadTopKShape,
    BadTopKResult,
    NonfiniteTopK,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadTopKShape => "the top-k's shape is unsupported",
            Error::BadTopKResult => "the top-k's result bytes are malformed",
            Error::NonfiniteTopK => "the row's logits are nonfinite",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The dispatch's record (upstream bf16_topk.zig:6  Params; the C layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Params {
    pub rows: u32,
    pub vocab: u32,
    pub k: u32,
    pub stride: u32,
}

/// One entry (upstream bf16_topk.zig:7  Entry; the C layout).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Entry {
    pub token: u32,
    pub score: f32,
}

impl Default for Entry {
    fn default() -> Self {
        Entry { token: INVALID_TOKEN, score: 0.0 }
    }
}

/// One row's packed result (upstream bf16_topk.zig:8  Row; the C layout
/// the kernel writes).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Row {
    pub nonfinite: u32,
    pub count: u32,
    pub entries: [Entry; MAX_K],
}

impl Default for Row {
    fn default() -> Self {
        Row { nonfinite: 0, count: 0, entries: [Entry::default(); MAX_K] }
    }
}

/// The shape's bounds (upstream bf16_topk.zig:9  check).
pub fn check(p: Params) -> Result<(), Error> {
    if p.rows == 0
        || p.rows as usize > MAX_ROWS
        || p.k == 0
        || p.k as usize > MAX_K
        || p.k > p.vocab
        || p.stride < p.vocab
    {
        return Err(Error::BadTopKShape);
    }
    Ok(())
}

/// Score first, then the lower token (upstream bf16_topk.zig:13  before).
fn before(a: &Entry, b: &Entry) -> bool {
    a.score > b.score || (a.score == b.score && a.token < b.token)
}

/// The CPU oracle (upstream bf16_topk.zig:17  oracle): insertion-sorted
/// entries, the nonfinite masks aggregated, no entries on a nonfinite row.
pub fn oracle(words: &[u16], k: u32) -> Result<Row, Error> {
    if k == 0 || k as usize > MAX_K || k as usize > words.len() {
        return Err(Error::BadTopKShape);
    }
    let mut out = Row::default();
    for (id, &raw) in words.iter().enumerate() {
        let score = f32::from_bits((raw as u32) << 16);
        if !score.is_finite() {
            out.nonfinite |= if score.is_nan() {
                1
            } else if score > 0.0 {
                2
            } else {
                4
            };
            continue;
        }
        let item = Entry { token: id as u32, score };
        if out.count == k && !before(&item, &out.entries[k as usize - 1]) {
            continue;
        }
        let mut at = (out.count as usize).min(k as usize - 1);
        while at > 0 && before(&item, &out.entries[at - 1]) {
            out.entries[at] = out.entries[at - 1];
            at -= 1;
        }
        out.entries[at] = item;
        out.count = (out.count + 1).min(k);
    }
    if out.nonfinite != 0 {
        return Ok(Row { nonfinite: out.nonfinite, count: 0, entries: Row::default().entries });
    }
    Ok(out)
}

/// The result decode whose guards pin the kernel's bytes (upstream
/// bf16_topk.zig:37  decode).
pub fn decode(row: &Row, p: Params) -> Result<&[Entry], Error> {
    check(p)?;
    if row.nonfinite > 7
        || row.count != if row.nonfinite == 0 { p.k } else { 0 }
    {
        return Err(Error::BadTopKResult);
    }
    for (i, entry) in row.entries[..row.count as usize].iter().enumerate() {
        let bits = entry.score.to_bits();
        if entry.token >= p.vocab
            || !entry.score.is_finite()
            || bits & 0xffff != 0
        {
            return Err(Error::BadTopKResult);
        }
        if i > 0 && !before(&row.entries[i - 1], entry) {
            return Err(Error::BadTopKResult);
        }
        if row.entries[..i].iter().any(|previous| entry.token == previous.token) {
            return Err(Error::BadTopKResult);
        }
    }
    if row.entries[row.count as usize..]
        .iter()
        .any(|entry| entry.token != INVALID_TOKEN || entry.score.to_bits() != 0)
    {
        return Err(Error::BadTopKResult);
    }
    if row.nonfinite != 0 {
        return Err(Error::NonfiniteTopK);
    }
    Ok(&row.entries[..row.count as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Top-k orders score and token ties while preserving signed-zero score
    /// bits (upstream bf16_topk.zig's first test).
    #[test]
    fn top_k_orders_score_and_token_ties() {
        let p = Params { rows: 1, vocab: 6, k: 6, stride: 6 };
        let r = oracle(&[0x8000, 0, 0x3f80, 0x3f80, 0xbf80, 0x0001], 6).unwrap();
        let entries = decode(&r, p).unwrap();
        for (entry, id) in entries.iter().zip([2u32, 3, 5, 0, 1, 4]) {
            assert_eq!(id, entry.token);
        }
        assert_eq!(0x80000000, entries[3].score.to_bits());
    }

    /// Nonfinite row rejects every entry and aggregates masks (upstream
    /// bf16_topk.zig's second test).
    #[test]
    fn nonfinite_row_rejects_every_entry_and_aggregates_masks() {
        let r = oracle(&[0x7fc1, 0x7f80, 0xff80, 0x3f80], 2).unwrap();
        assert_eq!(7, r.nonfinite);
        assert_eq!(0, r.count);
        assert_eq!(
            Err(Error::NonfiniteTopK),
            decode(&r, Params { rows: 1, vocab: 4, k: 2, stride: 4 })
        );
    }

    /// Shape and result guards reject malformed top-k (upstream
    /// bf16_topk.zig's third test).
    #[test]
    fn shape_and_result_guards_reject_malformed_top_k() {
        assert_eq!(
            Err(Error::BadTopKShape),
            check(Params { rows: 17, vocab: 32, k: 1, stride: 32 })
        );
        assert_eq!(
            Err(Error::BadTopKShape),
            check(Params { rows: 1, vocab: 1, k: 2, stride: 1 })
        );
        assert_eq!(
            Err(Error::BadTopKShape),
            check(Params { rows: 1, vocab: 32, k: 0, stride: 32 })
        );
        let p = Params { rows: 1, vocab: 4, k: 2, stride: 4 };
        let good = oracle(&[0x3f80, 0, 0xbf80, 0xbf80], 2).unwrap();
        let mut rows = [good; 8];
        rows[0].count = 17;
        rows[1].nonfinite = 8;
        rows[2].entries[0].token = 4;
        rows[3].entries[1].token = rows[3].entries[0].token;
        rows[4].entries[0].score = 0.1;
        rows[5].entries[2].token = 0;
        rows[6].entries[1].score = 2.0;
        rows[7].entries[2].score = -0.0;
        for row in &rows {
            assert_eq!(Err(Error::BadTopKResult), decode(row, p));
        }
    }
}
