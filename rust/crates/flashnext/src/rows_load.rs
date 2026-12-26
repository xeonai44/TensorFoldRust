//! Rows mode without tensor units (0.6.6's pre-M5 decode): every dense lane
//! also as MLX-layout members for rows_w.
//!
//! Port of `zig/src/families/flashnext/rows_load.zig:1-343`'s host planning:
//! the rows-mode switch, the pack table's member geometry and byte offsets,
//! raw tensor width checks, draft row gathering and the inline registration
//! test. Device prompts, pipelines, warm-up checks and Metal launches
//! (`rows_load.zig:22-343` `launch`, `hc`, `hcOn`, `warm`, `attach`) stay with
//! the Metal runner.

/// Whether decode reads its dense projections on the row kernels: no tensor
/// units and FZ_M3_LANES unset (rows_load.zig:17 on).
#[must_use]
pub fn on(tensor_units: bool, m3_lanes: Option<&str>) -> bool {
    !tensor_units && m3_lanes.is_none()
}

/// One MLX-layout member's host geometry (rows_w.zig's Product).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: u16,
    pub col: usize,
    pub w_off: usize,
    pub s_off: usize,
    pub b_off: usize,
}

/// Why a rows-mode packing refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsError {
    RowsMembers,
    RowsRawShape,
    DraftIdPastVocab,
}

impl std::fmt::Display for RowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RowsError::RowsMembers => "RowsMembers",
            RowsError::RowsRawShape => "RowsRawShape",
            RowsError::DraftIdPastVocab => "DraftIdPastVocab",
        })
    }
}

impl std::error::Error for RowsError {}

/// A pack_mlx `.parts` table laid out as members, with each member's byte
/// offsets into the pack's weight, scale and bias buffers
/// (rows_load.zig:153 fromPack).
///
/// # Errors
/// [`RowsError::RowsMembers`] for a zero bits/group entry, a table not a
/// whole number of triples, or mismatched k / running column.
pub fn members_from_table(
    table: &[u64],
    k: usize,
    w_start: usize,
    s_start: usize,
    b_start: usize,
) -> Result<Vec<Member>, RowsError> {
    if table.len() % 3 != 0 {
        return Err(RowsError::RowsMembers);
    }
    let mut members = Vec::with_capacity(table.len() / 3);
    let mut at = [w_start, s_start, b_start];
    let mut col = 0usize;
    for triple in table.chunks_exact(3) {
        let n = triple[0] as usize;
        let bits = u8::try_from(triple[1]).map_err(|_| RowsError::RowsMembers)?;
        let group = u16::try_from(triple[2]).map_err(|_| RowsError::RowsMembers)?;
        if bits == 0 || group == 0 || group as usize > k || k % group as usize != 0 {
            return Err(RowsError::RowsMembers);
        }
        members.push(Member {
            n,
            k,
            bits,
            group,
            col,
            w_off: at[0],
            s_off: at[1],
            b_off: at[2],
        });
        at[0] += n * k * bits as usize / 8;
        at[1] += n * (k / group as usize) * 2;
        at[2] += n * (k / group as usize) * 2;
        col += n;
    }
    Ok(members)
}

/// The members' shared k and contiguous columns (rows_load.zig:136 dense's
/// check).
///
/// # Errors
/// [`RowsError::RowsMembers`] when a member's k or first column disagrees.
pub fn check_members(members: &[Member], k: usize) -> Result<usize, RowsError> {
    let mut n = 0usize;
    for mb in members {
        if mb.k != k || mb.col != n {
            return Err(RowsError::RowsMembers);
        }
        n += mb.n;
    }
    Ok(n)
}

/// An n by k matrix's width read straight off its tensors' sizes
/// (rows_load.zig:188 raw).
///
/// # Errors
/// [`RowsError::RowsRawShape`] for sizes that do not divide into a width.
pub fn raw_width(wl: usize, sl: usize, n: usize, k: usize) -> Result<(u8, u16), RowsError> {
    if n == 0 || k == 0 {
        return Err(RowsError::RowsRawShape);
    }
    if (wl * 8) % (n * k) != 0 || sl % (2 * n) != 0 {
        return Err(RowsError::RowsRawShape);
    }
    let group = k / (sl / (2 * n));
    if group == 0 || k % group != 0 {
        return Err(RowsError::RowsRawShape);
    }
    let bits = u8::try_from(wl * 8 / (n * k)).map_err(|_| RowsError::RowsRawShape)?;
    let group = u16::try_from(group).map_err(|_| RowsError::RowsRawShape)?;
    Ok((bits, group))
}

/// The one-6/32 matrix width `fromPack` derives from a weight's byte length
/// (rows_load.zig:157).
///
/// # Errors
/// [`RowsError::RowsRawShape`] when the length does not divide by `k * 6`.
pub fn one_member_width(len: usize, k: usize) -> Result<usize, RowsError> {
    if k == 0 || (len * 8) % (k * 6) != 0 {
        return Err(RowsError::RowsRawShape);
    }
    Ok(len * 8 / (k * 6))
}

/// Gather `n` rows (a byte width along each source) at `ids` into one flat
/// buffer, refusing an id at or past `head_n` (rows_load.zig:212 draft).
///
/// # Errors
/// [`RowsError::DraftIdPastVocab`] for an id past the head's rows,
/// [`RowsError::RowsRawShape`] for a short source.
pub fn gather_draft_rows(
    source: &[u8],
    head_n: usize,
    row_bytes: usize,
    ids: &[u32],
) -> Result<Vec<u8>, RowsError> {
    if row_bytes == 0 || source.len() < head_n * row_bytes {
        return Err(RowsError::RowsRawShape);
    }
    let mut out = Vec::with_capacity(ids.len() * row_bytes);
    for &v in ids {
        let v = v as usize;
        if v >= head_n {
            return Err(RowsError::DraftIdPastVocab);
        }
        out.extend_from_slice(&source[v * row_bytes..v * row_bytes + row_bytes]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors rows_load.zig:341 (port-added host geometry walk): the row
    /// kernels module links and the planning seams pin without a Metal device.
    #[test]
    fn the_rows_w_module_is_linked() {
        let _ = crate::rows_w::vpt(4);
        assert!(!on(true, None));
        assert!(on(false, None));
        assert!(!on(false, Some("1")));
        // a 6/32 pack table: two members, contiguous columns
        let members = members_from_table(&[8, 6, 32, 4, 6, 32], 64, 0, 1000, 2000).unwrap();
        assert_eq!(2, members.len());
        assert_eq!(8, members[1].col);
        assert_eq!(8 * 64 * 6 / 8, members[1].w_off);
        assert_eq!(1000 + 8 * 2 * 2, members[1].s_off);
        assert_eq!(2000 + 8 * 2 * 2, members[1].b_off);
        assert_eq!(12, check_members(&members, 64).unwrap());
        assert_eq!(Err(RowsError::RowsMembers), check_members(&members, 32));
        // raw width off tensor lengths: 4-bit group 32
        let wl = 4 * 4 * 32 / 8;
        let sl = 4 * 32 / 32 * 2;
        assert_eq!(Ok((4, 32)), raw_width(wl, sl, 4, 32));
        assert_eq!(
            Err(RowsError::RowsRawShape),
            raw_width(1, sl, 4, 32)
        );
        // draft gather refuses an id past the head
        let source: Vec<u8> = (0..12u8).collect();
        let got = gather_draft_rows(&source, 3, 4, &[2, 0]).unwrap();
        assert_eq!(&[8, 9, 10, 11, 0, 1, 2, 3], got.as_slice());
        assert_eq!(
            Err(RowsError::DraftIdPastVocab),
            gather_draft_rows(&source, 3, 4, &[3])
        );
    }
}
