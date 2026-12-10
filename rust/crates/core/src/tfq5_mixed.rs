//! TFQ5 per-128-row-block mixed rate (`FLAG_PER_ROWBLK_RATE`) validation.
//!
//! Port of `zig/src/core/tfq5_mixed.zig` (485 lines), the validation half:
//! the row-block metadata table and the shard-level table accounting. The
//! dequantize and matvec references follow.

use crate::tfq_ranges::{self, Range};
use crate::tfq5_format::{self, Error, Tfp5Header, Tfp5Shard, Tfp5TensorMeta};

/// The MoE activation mode (tfq5_mixed.zig:15 MoeActMode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeActMode {
    SwigluClamp,
    SwigluPlain,
    SwigluSoftcap,
}

impl MoeActMode {
    /// The kernel's integer for the mode (upstream's `@backingInt`).
    pub fn backing(self) -> u32 {
        match self {
            MoeActMode::SwigluClamp => 0,
            MoeActMode::SwigluPlain => 1,
            MoeActMode::SwigluSoftcap => 2,
        }
    }
}

/// The three expert projections (tfq5_mixed.zig:13 MoeProj).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeProj {
    Gate,
    Up,
    Down,
}

impl MoeProj {
    /// The kernel's integer for the projection (upstream's `@backingInt`).
    pub fn backing(self) -> u32 {
        match self {
            MoeProj::Gate => 0,
            MoeProj::Up => 1,
            MoeProj::Down => 2,
        }
    }
}

/// One expert projection's offsets inside a MoE shard
/// (tfq5_mixed.zig:21 ExpertMeta).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertMeta {
    pub gate_word_off: u64,
    pub up_word_off: u64,
    pub down_word_off: u64,
    pub gate_sc_off: u32,
    pub up_sc_off: u32,
    pub down_sc_off: u32,
    pub gate_su_off: u32,
    pub gate_sv_off: u32,
    pub up_su_off: u32,
    pub up_sv_off: u32,
    pub down_su_off: u32,
    pub down_sv_off: u32,
    pub gate_rate_x2: u32,
    pub up_rate_x2: u32,
    pub down_rate_x2: u32,
    pub flags: u32,
    pub pad0: u32,
}

impl ExpertMeta {
    /// The record's 80 wire bytes, every word native-endian in the struct's
    /// order (the kernel's ABI; the port's safe shape of upstream's
    /// `sliceAsBytes`).
    pub fn as_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        let mut at = 0;
        for v in [self.gate_word_off, self.up_word_off, self.down_word_off] {
            out[at..at + 8].copy_from_slice(&v.to_ne_bytes());
            at += 8;
        }
        for v in [
            self.gate_sc_off,
            self.up_sc_off,
            self.down_sc_off,
            self.gate_su_off,
            self.gate_sv_off,
            self.up_su_off,
            self.up_sv_off,
            self.down_su_off,
            self.down_sv_off,
            self.gate_rate_x2,
            self.up_rate_x2,
            self.down_rate_x2,
            self.flags,
            self.pad0,
        ] {
            out[at..at + 4].copy_from_slice(&v.to_ne_bytes());
            at += 4;
        }
        out
    }
}

/// A parsed MoE tensor name (tfq5_mixed.zig:253 ParsedExpertTensor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedExpertTensor {
    pub expert: u32,
    pub proj: MoeProj,
}

/// Parse `e{E}.gate|up|down`, `experts.{E}.{gate|up|down}_proj` or
/// `w1|w3|w2` (tfq5_mixed.zig:256 parseMoeTensorName).
pub fn parse_moe_tensor_name(raw: &[u8]) -> Option<ParsedExpertTensor> {
    let mut name = raw;
    if let Some(stripped) = name.strip_suffix(b".weight") {
        name = stripped;
    }
    let dot = name.iter().rposition(|b| *b == b'.')?;
    let leaf = &name[dot + 1..];
    let proj = match leaf {
        b"gate" | b"gate_proj" | b"w1" => MoeProj::Gate,
        b"up" | b"up_proj" | b"w3" => MoeProj::Up,
        b"down" | b"down_proj" | b"w2" => MoeProj::Down,
        _ => return None,
    };
    let head = &name[..dot];
    let prev_dot = head.iter().rposition(|b| *b == b'.');
    let seg = if let Some(p) = prev_dot {
        &head[p + 1..]
    } else {
        head
    };
    let digits = if seg.len() > 1 && (seg[0] == b'e' || seg[0] == b'E') {
        &seg[1..]
    } else {
        seg
    };
    if digits.is_empty() {
        return None;
    }
    let text = std::str::from_utf8(digits).ok()?;
    let expert: u32 = text.parse().ok()?;
    Some(ParsedExpertTensor { expert, proj })
}

/// Validate a `moe_L{ll}.tffp5` shard and pack per-expert `(gate, up, down)`
/// metadata for `[first, first + count)` (tfq5_mixed.zig:280 buildMoeMetas).
///
/// # Errors
/// Bad geometry, a mixed-rate tensor, an unparsable or duplicate name, a
/// shape disagreement, or an expert missing a projection.
pub fn build_moe_metas(
    shard: &Tfp5Shard<'_>,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    first: u32,
    count: u32,
) -> Result<Vec<ExpertMeta>, Error> {
    if num_experts == 0 || count == 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let stop = first.checked_add(count).ok_or(Error::InvalidTfq5Geometry)?;
    if stop > num_experts {
        return Err(Error::InvalidTfq5Geometry);
    }
    if hidden == 0 || inter == 0 || hidden % 128 != 0 || inter % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    if shard.metas().len() != num_experts as usize * 3 {
        return Err(Error::InvalidTfq5Shard);
    }
    let mut out = vec![ExpertMeta::default(); count as usize];
    let mut seen = vec![0u8; num_experts as usize];
    for m in shard.metas() {
        if m.is_mixed() {
            return Err(Error::InvalidTfq5Rate);
        }
        let parsed = parse_moe_tensor_name(m.name_slice()).ok_or(Error::InvalidTfq5Shard)?;
        if parsed.expert >= num_experts {
            return Err(Error::InvalidTfq5Shard);
        }
        let bit: u8 = 1 << parsed.proj.backing();
        if seen[parsed.expert as usize] & bit != 0 {
            return Err(Error::InvalidTfq5Shard);
        }
        seen[parsed.expert as usize] |= bit;

        let want_r = if parsed.proj == MoeProj::Down {
            hidden
        } else {
            inter
        };
        let want_c = if parsed.proj == MoeProj::Down {
            inter
        } else {
            hidden
        };
        if m.r != want_r || m.c != want_c {
            return Err(Error::InvalidTfq5Geometry);
        }
        if parsed.expert < first || parsed.expert >= stop {
            continue;
        }
        let dst = &mut out[(parsed.expert - first) as usize];
        match parsed.proj {
            MoeProj::Gate => {
                dst.gate_word_off = m.word_off;
                dst.gate_sc_off = m.sc_off;
                dst.gate_su_off = m.su_off;
                dst.gate_sv_off = m.sv_off;
                dst.gate_rate_x2 = m.rate_x2;
                if m.has_su() {
                    dst.flags |= 1 << 0;
                }
                if m.has_sv() {
                    dst.flags |= 1 << 1;
                }
            }
            MoeProj::Up => {
                dst.up_word_off = m.word_off;
                dst.up_sc_off = m.sc_off;
                dst.up_su_off = m.su_off;
                dst.up_sv_off = m.sv_off;
                dst.up_rate_x2 = m.rate_x2;
                if m.has_su() {
                    dst.flags |= 1 << 2;
                }
                if m.has_sv() {
                    dst.flags |= 1 << 3;
                }
            }
            MoeProj::Down => {
                dst.down_word_off = m.word_off;
                dst.down_sc_off = m.sc_off;
                dst.down_su_off = m.su_off;
                dst.down_sv_off = m.sv_off;
                dst.down_rate_x2 = m.rate_x2;
                if m.has_su() {
                    dst.flags |= 1 << 4;
                }
                if m.has_sv() {
                    dst.flags |= 1 << 5;
                }
            }
        }
    }
    if seen.iter().any(|mask| *mask != 0b111) {
        return Err(Error::InvalidTfq5Shard);
    }
    Ok(out)
}

/// A validated `FLAG_PER_ROWBLK_RATE` table (tfq5_mixed.zig:8 RowblkMeta).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowblkMeta {
    pub rates: Vec<u8>,
    pub word_offs: Vec<u64>,
}

/// `x` rounded up to eight bytes (tfq5_mixed.zig:46 alignUp8).
pub fn align_up8(x: u64) -> u64 {
    (x + 7) & !7
}

/// The exact byte size of one mixed-rate table for `nbr = r / 128` row blocks
/// (tfq5_mixed.zig:51 rowblkMetaBytes).
pub fn rowblk_meta_bytes(nbr: u32) -> u64 {
    align_up8(u64::from(nbr)) + (u64::from(nbr) + 1) * 8
}

/// Validate and view a mixed-rate table at `block_meta_off` (tfq5_mixed.zig
/// :56 validateRowblkMeta).
///
/// # Errors
/// A bad geometry, a table outside `bytes`, nonzero padding, an invalid rate,
/// or offsets that disagree with the running word count.
pub fn validate_rowblk_meta(
    bytes: &[u8],
    block_meta_off: u64,
    r: u32,
    c: u32,
    word_count: u64,
) -> Result<RowblkMeta, Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    if block_meta_off < 64 || block_meta_off % 8 != 0 {
        return Err(Error::InvalidTfq5Shard);
    }
    let nbr = r / 128;
    let nbc = u64::from(c / 128);
    let total_bytes = rowblk_meta_bytes(nbr);
    let end = block_meta_off
        .checked_add(total_bytes)
        .ok_or(Error::Tfq5Overflow)?;
    if end > bytes.len() as u64 {
        return Err(Error::InvalidTfq5Shard);
    }
    let base = usize::try_from(block_meta_off).map_err(|_| Error::InvalidTfq5Shard)?;
    let rates = bytes[base..base + nbr as usize].to_vec();
    let pad_end = base + align_up8(u64::from(nbr)) as usize;
    if bytes[base + nbr as usize..pad_end].iter().any(|b| *b != 0) {
        return Err(Error::InvalidTfq5Shard);
    }
    let offs = &bytes[pad_end..][..(nbr as usize + 1) * 8];
    let word_offs: Vec<u64> = offs
        .chunks_exact(8)
        .map(|p| u64::from_le_bytes(p.try_into().expect("eight bytes")))
        .collect();
    if word_offs[0] != 0 {
        return Err(Error::InvalidTfq5Shard);
    }
    let mut cur: u64 = 0;
    for br in 0..nbr as usize {
        let rate = u32::from(rates[br]);
        if !tfq5_format::valid_rate_x2(rate) {
            return Err(Error::InvalidTfq5Rate);
        }
        let row_words = nbc
            .checked_mul(256 * u64::from(rate))
            .ok_or(Error::Tfq5Overflow)?;
        let next = cur.checked_add(row_words).ok_or(Error::Tfq5Overflow)?;
        if word_offs[br + 1] != next {
            return Err(Error::InvalidTfq5Shard);
        }
        cur = next;
    }
    if cur != word_count {
        return Err(Error::InvalidTfq5Shard);
    }
    Ok(RowblkMeta { rates, word_offs })
}

/// Build a canonical mixed-rate table for `rowblk_rates` and `c` columns
/// (tfq5_mixed.zig:88 packRowblkMeta).
///
/// # Errors
/// Empty rates, bad columns, an invalid rate or an unrepresentable count.
pub fn pack_rowblk_meta(rowblk_rates: &[u8], c: u32) -> Result<Vec<u8>, Error> {
    if rowblk_rates.is_empty() || c == 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let nbr = u32::try_from(rowblk_rates.len()).map_err(|_| Error::Tfq5Overflow)?;
    let nbc = u64::from(c / 128);
    let total = usize::try_from(rowblk_meta_bytes(nbr)).map_err(|_| Error::Tfq5Overflow)?;
    let mut buf = vec![0u8; total];
    buf[..rowblk_rates.len()].copy_from_slice(rowblk_rates);
    let offs_off = align_up8(u64::from(nbr)) as usize;
    let mut cur: u64 = 0;
    for (br, rate) in rowblk_rates.iter().enumerate() {
        let rate = u32::from(*rate);
        if !tfq5_format::valid_rate_x2(rate) {
            return Err(Error::InvalidTfq5Rate);
        }
        cur = cur
            .checked_add(
                nbc.checked_mul(256 * u64::from(rate))
                    .ok_or(Error::Tfq5Overflow)?,
            )
            .ok_or(Error::Tfq5Overflow)?;
        buf[offs_off + (br + 1) * 8..][..8].copy_from_slice(&cur.to_le_bytes());
    }
    Ok(buf)
}

/// The byte end of the used su/sv vectors across a shard's metas
/// (tfq5_mixed.zig:457 susvUsedEnd).
///
/// # Errors
/// An offset plus a vector length past `u64`.
pub fn susv_used_end(off_su_sv: u64, metas: &[Tfp5TensorMeta]) -> Result<u64, Error> {
    let mut used_halfs: u64 = 0;
    for m in metas {
        if m.has_su() {
            used_halfs = used_halfs.max(
                u64::from(m.su_off)
                    .checked_add(u64::from(m.c))
                    .ok_or(Error::Tfq5Overflow)?,
            );
        }
        if m.has_sv() {
            used_halfs = used_halfs.max(
                u64::from(m.sv_off)
                    .checked_add(u64::from(m.r))
                    .ok_or(Error::Tfq5Overflow)?,
            );
        }
    }
    off_su_sv
        .checked_add(used_halfs.checked_mul(2).ok_or(Error::Tfq5Overflow)?)
        .ok_or(Error::Tfq5Overflow)
}

fn table_range(metas: &[Tfp5TensorMeta], i: usize) -> [Range; 1] {
    let m = &metas[i];
    [Range {
        section: 0,
        off: m.block_meta_off,
        len: if m.is_mixed() {
            rowblk_meta_bytes(m.r / 128)
        } else {
            0
        },
    }]
}

/// Refuse two mixed-rate tensors whose row-block tables share bytes, unless
/// one is an exact copy (tfq5_mixed.zig:472 checkBlockMetaTablesDisjoint).
///
/// # Errors
/// [`Error::Tfq5SharedTable`] on a partial overlap.
pub fn check_block_meta_tables_disjoint(metas: &[Tfp5TensorMeta]) -> Result<(), Error> {
    if tfq_ranges::first_shared(metas.len(), |i| table_range(metas, i)).is_some() {
        return Err(Error::Tfq5SharedTable);
    }
    Ok(())
}

/// Reject a `block_meta_off` overlapping the header, metadata, scales, used
/// su/sv, or weights (tfq5_mixed.zig:477 checkBlockMetaNonOverlap).
///
/// # Errors
/// [`Error::InvalidTfq5Shard`] on any overlap or an overflow.
pub fn check_block_meta_non_overlap(
    h: Tfp5Header,
    m: &Tfp5TensorMeta,
    meta_end: u64,
    sc_end: u64,
    susv_end: u64,
    w_end: u64,
) -> Result<(), Error> {
    let bm_end = m
        .block_meta_off
        .checked_add(rowblk_meta_bytes(m.r / 128))
        .ok_or(Error::Tfq5Overflow)?;
    let overlaps = m.block_meta_off < 64
        || (m.block_meta_off < meta_end && bm_end > h.off_meta)
        || (m.block_meta_off < sc_end && bm_end > h.off_scales)
        || (m.block_meta_off < susv_end && bm_end > h.off_su_sv)
        || (m.block_meta_off < w_end && bm_end > h.off_weights);
    if overlaps {
        return Err(Error::InvalidTfq5Shard);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compact, HuggingFace and w-names parse; an attention tensor does not
    /// (tfq5_format_test.zig:352).
    #[test]
    fn tensor_names_parse_in_every_spelling() {
        let g = parse_moe_tensor_name(b"e7.gate").unwrap();
        assert_eq!((g.expert, g.proj), (7, MoeProj::Gate));
        let u = parse_moe_tensor_name(b"layers.4.mlp.experts.12.up_proj.weight").unwrap();
        assert_eq!((u.expert, u.proj), (12, MoeProj::Up));
        let d = parse_moe_tensor_name(b"experts.0.w2").unwrap();
        assert_eq!((d.expert, d.proj), (0, MoeProj::Down));
        assert_eq!(parse_moe_tensor_name(b"layers.0.self_attn.q_proj"), None);
        assert_eq!(parse_moe_tensor_name(b"e.gate"), None);
        assert_eq!(parse_moe_tensor_name(b"e1.gate_proj.weight.w"), None);
    }

    /// The three projections pack into one expert record with every su/sv
    /// flag, and the geometry gates refuse by name (tfq5's MoE metadata
    /// walk, the builder half).
    #[test]
    fn the_moe_metas_pack_the_three_projections() {
        let bytes = crate::tfq5_fixtures::moe_shard();
        let shard = crate::tfq5_format::validate_tfp5_shard(&bytes).unwrap();
        let metas = build_moe_metas(&shard, 1, 128, 128, 0, 1).unwrap();
        assert_eq!(metas.len(), 1);
        let m = metas[0];
        assert_eq!(m.flags, 0b11_1111);
        assert_eq!(
            (m.gate_word_off, m.up_word_off, m.down_word_off),
            (0, 1536, 3072)
        );
        assert_eq!((m.gate_sc_off, m.up_sc_off, m.down_sc_off), (0, 1, 2));
        assert_eq!((m.gate_rate_x2, m.up_rate_x2, m.down_rate_x2), (6, 6, 6));
        assert_eq!(std::mem::size_of::<ExpertMeta>(), 80);
        // the byte serializer follows the struct's own field offsets
        assert_eq!(std::mem::offset_of!(ExpertMeta, gate_sc_off), 24);
        assert_eq!(std::mem::offset_of!(ExpertMeta, down_word_off), 16);
        assert_eq!(std::mem::offset_of!(ExpertMeta, pad0), 76);
        let raw = m.as_bytes();
        assert_eq!(&raw[24..28], &m.gate_sc_off.to_ne_bytes());
        assert_eq!(&raw[16..24], &m.down_word_off.to_ne_bytes());
        assert_eq!(&raw[76..80], &m.pad0.to_ne_bytes());

        // the shard holds one expert's records, not two's
        assert_eq!(
            build_moe_metas(&shard, 2, 128, 128, 0, 1),
            Err(Error::InvalidTfq5Shard)
        );
        // a slice past the expert count and a bad width refuse
        assert_eq!(
            build_moe_metas(&shard, 1, 128, 128, 1, 1),
            Err(Error::InvalidTfq5Geometry)
        );
        assert_eq!(
            build_moe_metas(&shard, 1, 64, 128, 0, 1),
            Err(Error::InvalidTfq5Geometry)
        );
        // a duplicated projection is refused by the seen mask
        let mut dup = crate::tfq5_fixtures::moe_shard();
        dup[64 + 128 + 3..64 + 128 + 5].copy_from_slice(b"ga");
        let shard = crate::tfq5_format::validate_tfp5_shard(&dup).unwrap();
        assert_eq!(
            build_moe_metas(&shard, 1, 128, 128, 0, 1),
            Err(Error::InvalidTfq5Shard)
        );
    }
}
