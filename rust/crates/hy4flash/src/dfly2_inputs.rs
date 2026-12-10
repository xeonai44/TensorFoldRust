//! The DFly2 draft inputs: the target row rejection keeps and the indices a
//! draft query reuses.
//!
//! Port of `families/hy4_flash/dfly2_inputs.zig` (58 lines).

/// The prepared frame: the target row, the anchor and the query rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub source_row: usize,
    pub anchor: u32,
    pub query_rows: u32,
}

/// Why a draft block is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftBlock,
    BadRejectionCount,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftBlock => "BadDraftBlock",
            Error::BadRejectionCount => "BadRejectionCount",
        })
    }
}

impl std::error::Error for Error {}

/// The target row survives rejection; the first draft query uses the target's
/// bonus token (dfly2_inputs.zig:10).
///
/// # Errors
/// A block whose tokens and positions differ or are under two, or a rejection
/// past the positions.
pub fn prepare(
    positions: &[u32],
    rejected: usize,
    bonus: Option<u32>,
    context: u32,
    mask_token: u32,
    block_tokens: &mut [u32],
    block_positions: &mut [u32],
) -> Result<Option<Frame>, Error> {
    if block_tokens.len() != block_positions.len() || block_tokens.len() < 2 {
        return Err(Error::BadDraftBlock);
    }
    let Some(token) = bonus else {
        return Ok(None);
    };
    if rejected >= positions.len() {
        return Err(Error::BadRejectionCount);
    }
    let source_row = positions.len() - rejected - 1;
    let anchor = positions[source_row]
        .checked_add(1)
        .ok_or(Error::BadDraftBlock)?;
    let rows = u32::try_from(block_tokens.len()).map_err(|_| Error::BadDraftBlock)?;
    if anchor > context || rows > context - anchor {
        return Ok(None);
    }
    block_tokens.fill(mask_token);
    block_tokens[0] = token;
    for (i, position) in block_positions.iter_mut().enumerate() {
        *position = anchor + i as u32;
    }
    Ok(Some(Frame {
        source_row,
        anchor,
        query_rows: rows,
    }))
}

pub const DEFAULT_LOCAL_WINDOW: usize = 128;

/// Use target sparse indices, then an optional local prefix and each query's
/// causal draft prefix (dfly2_inputs.zig:33).
///
/// # Errors
/// An index space past its bounds.
pub fn reuse_indices(
    frame: Frame,
    target: &[i32],
    local_window: u32,
    query: u32,
    out: &mut [i32],
) -> Result<(), Error> {
    let total = target
        .len()
        .checked_add(local_window as usize)
        .ok_or(Error::BadDraftBlock)?;
    let size = total
        .checked_add(frame.query_rows as usize)
        .ok_or(Error::BadDraftBlock)?;
    if query >= frame.query_rows
        || out.len() < size
        || u64::from(frame.anchor) + u64::from(query) > i32::MAX as u64
    {
        return Err(Error::BadDraftBlock);
    }
    let window_start = i64::from(frame.anchor) - i64::from(local_window);
    out.fill(-1);
    for (entry, position) in out[..target.len()].iter_mut().zip(target) {
        if *position >= 0 && i64::from(*position) < window_start {
            *entry = *position;
        }
    }
    for (i, entry) in out[target.len()..total].iter_mut().enumerate() {
        *entry = (window_start + i as i64).max(-1) as i32;
    }
    for (i, entry) in out[total..total + query as usize + 1]
        .iter_mut()
        .enumerate()
    {
        *entry = (i64::from(frame.anchor) + i as i64) as i32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: rejected target rows do not advance the anchor
    /// (dfly2_inputs.zig:43).
    #[test]
    fn rejected_target_rows_do_not_advance_the_anchor() {
        let mut tokens = [0u32; 6];
        let mut positions = [0u32; 6];
        let frame = prepare(
            &[10, 11, 12, 13],
            1,
            Some(42),
            20,
            120009,
            &mut tokens,
            &mut positions,
        )
        .unwrap()
        .unwrap();
        assert_eq!(frame.source_row, 2);
        assert_eq!(tokens, [42, 120009, 120009, 120009, 120009, 120009]);
        assert_eq!(positions, [13, 14, 15, 16, 17, 18]);
        // a context too small for the block is no frame
        assert_eq!(
            prepare(
                &[10, 11, 12, 13],
                1,
                Some(42),
                18,
                120009,
                &mut tokens,
                &mut positions
            ),
            Ok(None)
        );
        // no bonus token is no frame, and a bad block refuses
        assert_eq!(
            prepare(&[1], 0, None, 20, 0, &mut tokens, &mut positions),
            Ok(None)
        );
        assert_eq!(
            prepare(
                &[1],
                0,
                Some(1),
                20,
                0,
                &mut tokens[..3],
                &mut positions[..2]
            ),
            Err(Error::BadDraftBlock)
        );
    }

    /// Upstream's walk: the draft row uses neither duplicate local keys nor
    /// future query keys (dfly2_inputs.zig:52).
    #[test]
    fn the_draft_row_uses_no_duplicate_or_future_keys() {
        let frame = Frame {
            source_row: 2,
            anchor: 13,
            query_rows: 6,
        };
        let mut out = [0i32; 16];
        reuse_indices(frame, &[0, 8, 10, 12, 13, -1], 3, 2, &mut out).unwrap();
        assert_eq!(
            out,
            [0, 8, -1, -1, -1, -1, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1]
        );
        // a query past the frame or a short output refuses
        assert_eq!(
            reuse_indices(frame, &[0], 3, 6, &mut out),
            Err(Error::BadDraftBlock)
        );
        assert_eq!(
            reuse_indices(frame, &[0], 3, 0, &mut out[..3]),
            Err(Error::BadDraftBlock)
        );
    }
}
