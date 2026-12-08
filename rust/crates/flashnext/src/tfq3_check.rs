//! FlashNext TFQ3 shard and table validation before admission or budgeting.
//!
//! Port of `zig/src/families/flashnext/tfq3_check.zig:19-131` on
//! `tensorfold_core::tfq3_format`.

use tensorfold_core::tfq3_format::{
    checked_mat_words, overlaps, shared_expert, uint4_misaligned, valid_bits, ExpertMeta,
    LayerHeader, Span, EXPERT_META_BYTES, FORMAT_VERSION, LAYER_HEADER_BYTES, MAGIC_LAYER,
    MAGIC_TABLES, TABLES_BYTES,
};

pub const NUM_EXPERTS: u32 = 512;
pub const HIDDEN_SIZE: u32 = 2560;
pub const MOE_INTER: u32 = 640;

pub use tensorfold_core::tfq3_format::{
    EXPERT_META_BYTES as EXPERT_META_SIZE, FORMAT_VERSION as VERSION,
    LAYER_HEADER_BYTES as HEADER_BYTES, MAGIC_LAYER as LAYER_MAGIC, MAGIC_TABLES as V3_TABLE_MAGIC,
    TABLES_BYTES as TABLE_BYTES,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub meta: Span,
    pub scales: Span,
    pub weights: Span,
    pub words: usize,
    pub halfs: usize,
    pub has_5b: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQuantization,
    Tfq3Truncated,
    Tfq3Overflow,
    Tfq3Overlap,
    Tfq3Misaligned,
    Tfq3Geometry,
    Tfq3Bits,
    Tfq3Layer,
    Tfq3Table,
    Tfq3SharedRange,
    InvalidTfq3RowSigns,
    AmbiguousTfq3RowSigns,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<tensorfold_core::tfq3_row_signs::Error> for Error {
    fn from(e: tensorfold_core::tfq3_row_signs::Error) -> Self {
        match e {
            tensorfold_core::tfq3_row_signs::Error::InvalidTfq3RowSigns => {
                Self::InvalidTfq3RowSigns
            }
            tensorfold_core::tfq3_row_signs::Error::AmbiguousTfq3RowSigns => {
                Self::AmbiguousTfq3RowSigns
            }
        }
    }
}

fn cast(value: u64) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::Tfq3Overflow)
}
fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Tfq3Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::Tfq3Overflow)
}

fn span(file_len: usize, off: u64, len: usize) -> Result<Span, Error> {
    let off = cast(off)?;
    if add(off, len)? > file_len {
        return Err(Error::Tfq3Truncated);
    }
    Ok(Span { off, len })
}

/// A shard's first 144 bytes against file length and optional layer index.
pub fn header(head: &[u8], file_len: usize, want_layer: Option<u32>) -> Result<Layout, Error> {
    let h = LayerHeader::read(head).ok_or(Error::Tfq3Truncated)?;
    if h.magic != MAGIC_LAYER || h.version != FORMAT_VERSION {
        return Err(Error::UnsupportedQuantization);
    }
    if let Some(want) = want_layer {
        if h.layer_idx != want {
            return Err(Error::Tfq3Layer);
        }
    }
    if h.num_experts != NUM_EXPERTS || h.num_tensors != 3 * NUM_EXPERTS {
        return Err(Error::Tfq3Geometry);
    }
    if h.hidden_size != HIDDEN_SIZE || h.moe_inter != MOE_INTER {
        return Err(Error::Tfq3Geometry);
    }
    let words = cast(h.stream_words)?;
    let halfs = cast(h.scale_halfs)?;
    let out = Layout {
        meta: span(
            file_len,
            h.off_meta,
            mul(NUM_EXPERTS as usize, EXPERT_META_BYTES)?,
        )?,
        scales: span(file_len, h.off_scales, mul(halfs, 2)?)?,
        weights: span(file_len, h.off_weights, mul(words, 4)?)?,
        words,
        halfs,
        has_5b: false,
    };
    if overlaps(LAYER_HEADER_BYTES, &[out.meta, out.scales, out.weights]) {
        return Err(Error::Tfq3Overlap);
    }
    Ok(out)
}

pub fn mat_words(r: usize, c: usize, bits: usize) -> Result<usize, Error> {
    checked_mat_words(r, c, bits).ok_or(Error::Tfq3Overflow)
}

pub fn mat_scales(r: usize, c: usize) -> usize {
    (r / 128) * (c / 128)
}

/// Every expert's width and three projections, in projection order.
pub fn experts(meta: &[u8], layout: &mut Layout) -> Result<(), Error> {
    if meta.len() < layout.meta.len {
        return Err(Error::Tfq3Truncated);
    }
    for e in 0..NUM_EXPERTS as usize {
        let record =
            ExpertMeta::read(&meta[e * EXPERT_META_BYTES..]).ok_or(Error::Tfq3Truncated)?;
        if !valid_bits(record.b_bits) {
            return Err(Error::Tfq3Bits);
        }
        layout.has_5b |= record.b_bits == 5;
        let io = [
            [MOE_INTER as usize, HIDDEN_SIZE as usize],
            [MOE_INTER as usize, HIDDEN_SIZE as usize],
            [HIDDEN_SIZE as usize, MOE_INTER as usize],
        ];
        let word_offsets = [
            record.gate_word_off,
            record.up_word_off,
            record.down_word_off,
        ];
        let scale_offsets = [record.gate_sc_off, record.up_sc_off, record.down_sc_off];
        for ((rc, word_off), scale_off) in io.into_iter().zip(word_offsets).zip(scale_offsets) {
            if uint4_misaligned(record.b_bits, word_off) {
                return Err(Error::Tfq3Misaligned);
            }
            if add(
                cast(word_off)?,
                mat_words(rc[0], rc[1], record.b_bits as usize)?,
            )? > layout.words
            {
                return Err(Error::Tfq3Truncated);
            }
            if add(scale_off as usize, mat_scales(rc[0], rc[1]))? > layout.halfs {
                return Err(Error::Tfq3Truncated);
            }
        }
    }
    if shared_expert(
        meta,
        NUM_EXPERTS as usize,
        HIDDEN_SIZE as usize,
        MOE_INTER as usize,
    )
    .is_some()
    {
        return Err(Error::Tfq3SharedRange);
    }
    Ok(())
}

/// A whole shard held in memory: header, sections, and every expert matrix.
pub fn layer(bytes: &[u8], want_layer: Option<u32>) -> Result<Layout, Error> {
    let mut layout = header(bytes, bytes.len(), want_layer)?;
    experts(
        &bytes[layout.meta.off..layout.meta.off + layout.meta.len],
        &mut layout,
    )?;
    Ok(layout)
}

fn finite_half(bits: u16) -> bool {
    bits & 0x7c00 != 0x7c00
}

/// The complete PWV3 table: marker/version, row signs, six finite f32 values,
/// and every LUT/c64 half finite.
pub fn tables(head: &[u8], file_len: usize) -> Result<(), Error> {
    if head.len() < 8 || file_len < TABLES_BYTES {
        return Err(Error::Tfq3Table);
    }
    let magic = u32::from_le_bytes(head[0..4].try_into().map_err(|_| Error::Tfq3Table)?);
    let version = u32::from_le_bytes(head[4..8].try_into().map_err(|_| Error::Tfq3Table)?);
    if magic != MAGIC_TABLES || version != FORMAT_VERSION {
        return Err(Error::UnsupportedQuantization);
    }
    if head.len() < TABLES_BYTES {
        return Err(Error::Tfq3Table);
    }
    let _ = tensorfold_core::tfq3_row_signs::from_tables(head)?;
    for k in 0..6 {
        let at = 8 + 4 * k;
        let value = f32::from_bits(u32::from_le_bytes(
            head[at..at + 4].try_into().map_err(|_| Error::Tfq3Table)?,
        ));
        if !value.is_finite() {
            return Err(Error::Tfq3Table);
        }
    }
    for chunk in head[64..TABLES_BYTES].chunks_exact(2) {
        if !finite_half(u16::from_le_bytes([chunk[0], chunk[1]])) {
            return Err(Error::Tfq3Table);
        }
    }
    Ok(())
}
