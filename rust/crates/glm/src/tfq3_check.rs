//! TFQ3's file records and the checks every file passes before a pointer is
//! formed or a byte is read through it.
//!
//! Port of `zig/src/families/glm/tfq3_check.zig` (304 lines).

use tensorfold_core::tfq3_format::{
    self as format, checked_mat_words, overlaps, shared_expert, ExpertMeta,
    LayerHeader, NonMoeHeader, Span, EXPERT_META_BYTES, FORMAT_VERSION, LAYER_HEADER_BYTES,
    MAGIC_LAYER, MAGIC_NONMOE, MAGIC_TABLES, SECTION_ALIGN, TABLES_BYTES,
};
use tensorfold_core::tfq3_row_signs;

pub use tensorfold_core::tfq3_format::{
    MAGIC_LAYER as magic_layer, MAGIC_NONMOE as magic_nonmoe,
    MAGIC_TABLES as magic_v3_tables, SECTION_ALIGN as section_align,
    TABLES_BYTES as tables_bytes,
};

/// The routed kernels' fixed shape (moe_decode.metal: 4096-wide rotated rows,
/// 2048 outputs a projection).
///
/// Upstream: `tfq3_check.zig:15  pub const expert_hidden`.
pub const EXPERT_HIDDEN: u32 = 4096;
/// Upstream: `tfq3_check.zig:16  pub const expert_inter`.
pub const EXPERT_INTER: u32 = 2048;

/// One dense tensor's 128-byte record.
///
/// Upstream: `tfq3_check.zig:22  pub const NonMoeTensorMeta`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct NonMoeTensorMeta {
    pub name: [u8; 80],
    pub r: u32,
    pub c: u32,
    pub b_bits: u32,
    pub sc_off: u32,
    pub word_off: u64,
    pub word_count: u64,
    pub snr_db: f32,
    pub pad: [u32; 3],
}

impl NonMoeTensorMeta {
    /// The record's bytes.
    pub const SIZE: usize = 128;

    /// The record at `bytes`' start (at least [`Self::SIZE`] bytes).
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(..Self::SIZE)?;
        let mut name = [0u8; 80];
        name.copy_from_slice(&b[..80]);
        Some(NonMoeTensorMeta {
            name,
            r: u32::from_le_bytes(b[80..84].try_into().ok()?),
            c: u32::from_le_bytes(b[84..88].try_into().ok()?),
            b_bits: u32::from_le_bytes(b[88..92].try_into().ok()?),
            sc_off: u32::from_le_bytes(b[92..96].try_into().ok()?),
            word_off: u64::from_le_bytes(b[96..104].try_into().ok()?),
            word_count: u64::from_le_bytes(b[104..112].try_into().ok()?),
            snr_db: f32::from_bits(u32::from_le_bytes(b[112..116].try_into().ok()?)),
            pad: [
                u32::from_le_bytes(b[116..120].try_into().ok()?),
                u32::from_le_bytes(b[120..124].try_into().ok()?),
                u32::from_le_bytes(b[124..128].try_into().ok()?),
            ],
        })
    }

    /// The name up to its first NUL.
    ///
    /// Upstream: `tfq3_check.zig:33  pub fn nameSlice`.
    pub fn name_slice(&self) -> &[u8] {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        &self.name[..len]
    }
}

const _: () = assert!(std::mem::size_of::<NonMoeTensorMeta>() == NonMoeTensorMeta::SIZE);

/// Each refusal names the boundary it guards.
///
/// Upstream: `tfq3_check.zig:44  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQuantization,
    Tfq3Truncated,
    Tfq3Overflow,
    Tfq3Misaligned,
    Tfq3Overlap,
    Tfq3Geometry,
    Tfq3Bits,
    Tfq3Layer,
    Tfq3Table,
    Tfq3RecordShape,
    Tfq3RecordSlice,
    Tfq3TensorParallel,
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

impl From<tfq3_row_signs::Error> for Error {
    fn from(e: tfq3_row_signs::Error) -> Self {
        match e {
            tfq3_row_signs::Error::InvalidTfq3RowSigns => Error::InvalidTfq3RowSigns,
            tfq3_row_signs::Error::AmbiguousTfq3RowSigns => Error::AmbiguousTfq3RowSigns,
        }
    }
}

fn cast(v: u64) -> Result<usize, Error> {
    usize::try_from(v).map_err(|_| Error::Tfq3Overflow)
}

fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::Tfq3Overflow)
}

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Tfq3Overflow)
}

/// The bytes a mapping of `file_len` holds once rounded to whole sections
/// (what no-copy views may cover).
///
/// Upstream: `tfq3_check.zig:75  pub fn mappedLen`.
///
/// # Errors
/// [`Error::Tfq3Overflow`] past usize.
pub fn mapped_len(file_len: usize) -> Result<usize, Error> {
    let rounded = add(file_len, SECTION_ALIGN - 1)?;
    Ok(rounded / SECTION_ALIGN * SECTION_ALIGN)
}

/// A span `off..off + len` inside the file; `gpu`: a no-copy view, 16 KiB
/// aligned, its rounded length in the mapping.
///
/// Upstream: `tfq3_check.zig:81  pub fn span`.
///
/// # Errors
/// [`Error::Tfq3Truncated`] past the file, [`Error::Tfq3Misaligned`] for an
/// unaligned GPU view, [`Error::Tfq3Overflow`].
pub fn span(file_len: usize, off: u64, len: usize, gpu: bool) -> Result<Span, Error> {
    let o = cast(off)?;
    let end = add(o, len)?;
    if end > file_len {
        return Err(Error::Tfq3Truncated);
    }
    if gpu {
        if o % SECTION_ALIGN != 0 {
            return Err(Error::Tfq3Misaligned);
        }
        let view = add(o, mapped_len(len.max(16))?)?;
        if view > mapped_len(file_len)? {
            return Err(Error::Tfq3Truncated);
        }
    }
    Ok(Span { off: o, len })
}

/// Refuses spans that share a byte; `head` is the fixed header's length, which
/// no section may cover.
///
/// Upstream: `tfq3_check.zig:94  pub fn disjoint`.
///
/// # Errors
/// [`Error::Tfq3Overlap`].
pub fn disjoint(head: usize, spans: &[Span]) -> Result<(), Error> {
    if overlaps(head, spans) {
        return Err(Error::Tfq3Overlap);
    }
    Ok(())
}

fn finite_half(bits: u16) -> bool {
    bits & 0x7c00 != 0x7c00
}

/// The shared table file: magic, version, the kernels' whole table present, its
/// floats and halves finite.
///
/// Upstream: `tfq3_check.zig:109  pub fn tables`.
///
/// # Errors
/// [`Error::Tfq3Truncated`] under 8 bytes, [`Error::UnsupportedQuantization`]
/// for another magic or version, [`Error::Tfq3Table`] for a short table or a
/// non-finite float or half, the row signs' own.
pub fn tables(bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() < 8 {
        return Err(Error::Tfq3Truncated);
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes"));
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    if magic != MAGIC_TABLES || version != FORMAT_VERSION {
        return Err(Error::UnsupportedQuantization);
    }
    if bytes.len() < TABLES_BYTES {
        return Err(Error::Tfq3Table);
    }
    let _ = tfq3_row_signs::from_tables(bytes)?;
    for i in 0..6 {
        let at = 8 + 4 * i;
        let value = f32::from_bits(u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes")));
        if !value.is_finite() {
            return Err(Error::Tfq3Table);
        }
    }
    // lut3, lut4, lut5 and the three c64 tables, all halves
    let mut at: usize = 64;
    while at < TABLES_BYTES {
        if !finite_half(u16::from_le_bytes(bytes[at..at + 2].try_into().expect("2 bytes"))) {
            return Err(Error::Tfq3Table);
        }
        at += 2;
    }
    Ok(())
}

/// nonmoe.tffpw's checked layout: where its records, scales and weights are.
///
/// Upstream: `tfq3_check.zig:120  pub const NonMoeLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonMoeLayout {
    pub metas: Span,
    pub count: usize,
    pub scales: Span,
    pub weights: Span,
}

/// Words of an R x C TFQ3 matrix at `bits`, and its half scales (one a 128 x
/// 128 block).
///
/// Upstream: `tfq3_check.zig:123  pub fn matWords`.
///
/// # Errors
/// [`Error::Tfq3Overflow`].
pub fn mat_words(r: usize, c: usize, bits: usize) -> Result<usize, Error> {
    checked_mat_words(r, c, bits).ok_or(Error::Tfq3Overflow)
}

/// Upstream: `tfq3_check.zig:127  pub fn matScales`.
///
/// # Errors
/// [`Error::Tfq3Overflow`].
pub fn mat_scales(r: usize, c: usize) -> Result<usize, Error> {
    mul(r / 128, c / 128)
}

/// One dense tensor's record and extents. Generic inspection also admits
/// 3-bit; the GLM loader stays 4/5-bit.
///
/// Upstream: `tfq3_check.zig:132  pub fn tensorPolicy`.
///
/// # Errors
/// [`Error::Tfq3Bits`], [`Error::Tfq3Geometry`], [`Error::Tfq3Misaligned`] or
/// [`Error::Tfq3Truncated`].
pub fn tensor_policy(
    m: &NonMoeTensorMeta,
    words: usize,
    halfs: usize,
    allow_3bit: bool,
) -> Result<(), Error> {
    let min_bits: u32 = if allow_3bit { 3 } else { 4 };
    if m.b_bits < min_bits || m.b_bits > 5 {
        return Err(Error::Tfq3Bits);
    }
    if m.r == 0 || m.c == 0 || m.r % 128 != 0 || m.c % 128 != 0 {
        return Err(Error::Tfq3Geometry);
    }
    if m.name_slice().is_empty() {
        return Err(Error::Tfq3Geometry);
    }
    if cast(m.word_count)? != mat_words(m.r as usize, m.c as usize, m.b_bits as usize)? {
        return Err(Error::Tfq3Geometry);
    }
    // 4-bit words are read four at a time as uint4 (dense_decode, prefill);
    // 5-bit ones a word at a time
    if m.b_bits == 4 && m.word_off % 4 != 0 {
        return Err(Error::Tfq3Misaligned);
    }
    if add(cast(m.word_off)?, cast(m.word_count)?)? > words {
        return Err(Error::Tfq3Truncated);
    }
    if add(m.sc_off as usize, mat_scales(m.r as usize, m.c as usize)?)? > halfs {
        return Err(Error::Tfq3Truncated);
    }
    Ok(())
}

/// The GLM loader's dense record policy, deliberately unchanged: only 4 and
/// 5-bit matrices.
///
/// Upstream: `tfq3_check.zig:145  pub fn tensor`.
///
/// # Errors
/// As [`tensor_policy`].
pub fn tensor(m: &NonMoeTensorMeta, words: usize, halfs: usize) -> Result<(), Error> {
    tensor_policy(m, words, halfs, false)
}

/// The dense shard header and sections, without requiring the shard body to be
/// resident in memory.
///
/// Upstream: `tfq3_check.zig:150  pub fn nonMoeHeader`.
///
/// # Errors
/// [`Error::Tfq3Truncated`], [`Error::UnsupportedQuantization`],
/// [`Error::Tfq3Geometry`], [`Error::Tfq3Misaligned`], [`Error::Tfq3Overflow`]
/// or [`Error::Tfq3Overlap`].
pub fn non_moe_header(
    head: &[u8],
    file_len: usize,
    words_out: &mut usize,
    halfs_out: &mut usize,
) -> Result<NonMoeLayout, Error> {
    let h = NonMoeHeader::read(head).ok_or(Error::Tfq3Truncated)?;
    if h.magic != MAGIC_NONMOE || h.version != FORMAT_VERSION {
        return Err(Error::UnsupportedQuantization);
    }
    if h.num_tensors == 0 {
        return Err(Error::Tfq3Geometry);
    }
    let metas = span(
        file_len,
        h.off_meta,
        mul(h.num_tensors as usize, NonMoeTensorMeta::SIZE)?,
        false,
    )?;
    if metas.off % std::mem::align_of::<NonMoeTensorMeta>() != 0 {
        return Err(Error::Tfq3Misaligned);
    }
    let halfs = cast(h.total_scale_halfs)?;
    let words = cast(h.total_weight_words)?;
    *words_out = words;
    *halfs_out = halfs;
    let out = NonMoeLayout {
        metas,
        count: h.num_tensors as usize,
        scales: span(file_len, h.off_scales, mul(halfs, 2)?, true)?,
        weights: span(file_len, h.off_weights, mul(words, 4)?, true)?,
    };
    disjoint(
        std::mem::size_of::<NonMoeHeader>(),
        &[out.metas, out.scales, out.weights],
    )?;
    Ok(out)
}

/// Every dense metadata record, selected by either the generic inspector's or
/// the GLM loader's bit policy.
///
/// Upstream: `tfq3_check.zig:171  pub fn nonMoeRecords`.
///
/// # Errors
/// [`Error::Tfq3Truncated`], a record's policy refusal, or
/// [`Error::Tfq3SharedRange`].
pub fn non_moe_records(
    meta: &[u8],
    l: NonMoeLayout,
    words: usize,
    halfs: usize,
    allow_3bit: bool,
) -> Result<(), Error> {
    if meta.len() < l.metas.len {
        return Err(Error::Tfq3Truncated);
    }
    for i in 0..l.count {
        let m = NonMoeTensorMeta::read(&meta[i * NonMoeTensorMeta::SIZE..])
            .ok_or(Error::Tfq3Truncated)?;
        tensor_policy(&m, words, halfs, allow_3bit)?;
    }
    if format::first_shared(l.count, &meta, |m: &&[u8], i| Some(record_ranges(m, i))).is_some() {
        return Err(Error::Tfq3SharedRange);
    }
    Ok(())
}

/// A bounded dense record's words (section 0) and scales (section 1).
///
/// Upstream: `tfq3_check.zig:178  fn recordRanges`.
fn record_ranges(meta: &[u8], i: usize) -> [format::Range; 2] {
    let m = NonMoeTensorMeta::read(&meta[i * NonMoeTensorMeta::SIZE..])
        .expect("a record the caller bounded");
    [
        format::Range { section: 0, off: m.word_off, len: m.word_count },
        format::Range {
            section: 1,
            off: u64::from(m.sc_off),
            len: u64::from((m.r / 128) * (m.c / 128)),
        },
    ]
}

/// nonmoe.tffpw: its header, records, and both GPU sections, before any of
/// them is read through a pointer.
///
/// Upstream: `tfq3_check.zig:184  pub fn nonMoe`.
///
/// # Errors
/// As [`non_moe_declared`].
pub fn non_moe(bytes: &[u8]) -> Result<NonMoeLayout, Error> {
    non_moe_declared(bytes, tfq3_row_signs::Encoding::Unmarked)
}

/// Upstream: `tfq3_check.zig:188  pub fn nonMoeDeclared`.
///
/// # Errors
/// As [`non_moe_header`], the row-sign policy's refusal, or a record's.
pub fn non_moe_declared(
    bytes: &[u8],
    encoding: tfq3_row_signs::Encoding,
) -> Result<NonMoeLayout, Error> {
    let mut words: usize = 0;
    let mut halfs: usize = 0;
    let out = non_moe_header(bytes, bytes.len(), &mut words, &mut halfs)?;
    for i in 0..out.count {
        let m = NonMoeTensorMeta::read(&bytes[out.metas.off + i * NonMoeTensorMeta::SIZE..])
            .ok_or(Error::Tfq3Truncated)?;
        tfq3_row_signs::check_glm_non_moe(
            encoding,
            &String::from_utf8_lossy(m.name_slice()),
            m.r as usize,
            m.c as usize,
            m.b_bits,
        )?;
    }
    non_moe_records(
        &bytes[out.metas.off..][..out.metas.len],
        out,
        words,
        halfs,
        false,
    )?;
    Ok(out)
}

/// What the checkpoint expects of layer `layer`'s file.
///
/// Upstream: `tfq3_check.zig:201  pub const LayerWant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerWant {
    pub layer: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
}

/// layer_NN.tffpw's checked layout and section extents.
///
/// Upstream: `tfq3_check.zig:204  pub const LayerLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerLayout {
    pub meta: Span,
    pub scales: Span,
    pub weights: Span,
    pub words: usize,
    pub halfs: usize,
    pub has_5b: bool,
}

/// The routed header and sections, checked against a filename-selected layer
/// without loading the shard body.
///
/// Upstream: `tfq3_check.zig:207  pub fn layerHeader`.
///
/// # Errors
/// [`Error::Tfq3Truncated`], [`Error::UnsupportedQuantization`],
/// [`Error::Tfq3Layer`], [`Error::Tfq3Geometry`], [`Error::Tfq3Misaligned`],
/// [`Error::Tfq3Overflow`] or [`Error::Tfq3Overlap`].
pub fn layer_header(
    head: &[u8],
    file_len: usize,
    want: LayerWant,
) -> Result<LayerLayout, Error> {
    let h = LayerHeader::read(head).ok_or(Error::Tfq3Truncated)?;
    if h.magic != MAGIC_LAYER || h.version != FORMAT_VERSION {
        return Err(Error::UnsupportedQuantization);
    }
    if h.layer_idx as usize != want.layer
        || h.num_experts as usize != want.experts
        || h.hidden_size as usize != want.hidden
        || h.moe_inter as usize != want.inter
    {
        return Err(Error::Tfq3Layer);
    }
    if h.num_experts == 0 || h.num_tensors as usize != mul(h.num_experts as usize, 3)? {
        return Err(Error::Tfq3Geometry);
    }
    if h.hidden_size != EXPERT_HIDDEN || h.moe_inter != EXPERT_INTER {
        return Err(Error::Tfq3Geometry);
    }
    let words = cast(h.stream_words)?;
    let halfs = cast(h.scale_halfs)?;
    let out = LayerLayout {
        meta: span(file_len, h.off_meta, mul(h.num_experts as usize, EXPERT_META_BYTES)?, false)?,
        scales: span(file_len, h.off_scales, mul(halfs, 2)?, true)?,
        weights: span(file_len, h.off_weights, mul(words, 4)?, true)?,
        words,
        halfs,
        has_5b: false,
    };
    if out.meta.off % std::mem::align_of::<ExpertMeta>() != 0 {
        return Err(Error::Tfq3Misaligned);
    }
    disjoint(LAYER_HEADER_BYTES, &[out.meta, out.scales, out.weights])?;
    Ok(out)
}

/// Every routed expert record in a streamed metadata section.
///
/// Upstream: `tfq3_check.zig:229  pub fn layerExperts`.
///
/// # Errors
/// [`Error::Tfq3Truncated`], [`Error::Tfq3Bits`], [`Error::Tfq3Misaligned`] or
/// [`Error::Tfq3SharedRange`].
pub fn layer_experts(
    meta: &[u8],
    l: &mut LayerLayout,
    experts: usize,
    hidden: usize,
    inter: usize,
) -> Result<(), Error> {
    if meta.len() < l.meta.len {
        return Err(Error::Tfq3Truncated);
    }
    for e in 0..experts {
        let m = ExpertMeta::read(&meta[e * EXPERT_META_BYTES..]).ok_or(Error::Tfq3Truncated)?;
        if !(3..=5).contains(&m.b_bits) {
            return Err(Error::Tfq3Bits);
        }
        l.has_5b = l.has_5b || m.b_bits == 5;
        let io = [[inter, hidden], [inter, hidden], [hidden, inter]];
        let w_offs = [m.gate_word_off, m.up_word_off, m.down_word_off];
        let s_offs = [m.gate_sc_off, m.up_sc_off, m.down_sc_off];
        for ((rc, wo), so) in io.into_iter().zip(w_offs).zip(s_offs) {
            if m.b_bits == 4 && wo % 4 != 0 {
                return Err(Error::Tfq3Misaligned);
            }
            if add(cast(wo)?, mat_words(rc[0], rc[1], m.b_bits as usize)?)? > l.words {
                return Err(Error::Tfq3Truncated);
            }
            if add(so as usize, mat_scales(rc[0], rc[1])?)? > l.halfs {
                return Err(Error::Tfq3Truncated);
            }
        }
    }
    if shared_expert(meta, experts, hidden, inter).is_some() {
        return Err(Error::Tfq3SharedRange);
    }
    Ok(())
}

/// layer_NN.tffpw: index, experts and widths against `want`; every expert's
/// three projections inside both sections.
///
/// Upstream: `tfq3_check.zig:248  pub fn layer`.
///
/// # Errors
/// As [`layer_header`] and [`layer_experts`].
pub fn layer(bytes: &[u8], want: LayerWant) -> Result<LayerLayout, Error> {
    let mut out = layer_header(bytes, bytes.len(), want)?;
    layer_experts(
        &bytes[out.meta.off..][..out.meta.len],
        &mut out,
        want.experts,
        want.hidden,
        want.inter,
    )?;
    Ok(out)
}

/// Whether a named record serves the model's [all, k] tensor read whole from
/// row lo, x rows: else a named refusal.
///
/// Upstream: `tfq3_check.zig:255  pub fn recordFits`.
///
/// # Errors
/// [`Error::Tfq3RecordSlice`] or [`Error::Tfq3RecordShape`].
pub fn record_fits(r: u32, c: u32, lo: usize, x: usize, all: usize, k: usize) -> Result<(), Error> {
    if lo != 0 || x != all {
        return Err(Error::Tfq3RecordSlice);
    }
    if r as usize != all || c as usize != k {
        return Err(Error::Tfq3RecordShape);
    }
    Ok(())
}

/// Whether a named record serves a 128-aligned Col-TP row slice `[lo, lo + x)`
/// of an `[all, k]` tensor.
///
/// Upstream: `tfq3_check.zig:261  pub fn recordSliceFits`.
///
/// # Errors
/// [`Error::Tfq3RecordShape`] or [`Error::Tfq3RecordSlice`].
pub fn record_slice_fits(
    r: u32,
    c: u32,
    lo: usize,
    x: usize,
    all: usize,
    k: usize,
) -> Result<(), Error> {
    if r as usize != all || c as usize != k || k % 128 != 0 {
        return Err(Error::Tfq3RecordShape);
    }
    if lo > all || x == 0 || lo + x > all || lo % 128 != 0 || x % 128 != 0 {
        return Err(Error::Tfq3RecordSlice);
    }
    Ok(())
}

/// A projection's widths as the fusion sees them.
///
/// Upstream: `tfq3_check.zig:267  pub const Proj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proj {
    pub runs: usize,
    pub bits: u8,
    pub group: u16,
    pub n: usize,
    pub k: usize,
}

/// The one shared-expert fusion decision (moe.zig makes it, the dispatcher
/// obeys): routed width, shapes, stages.
///
/// Upstream: `tfq3_check.zig:270  pub fn sharedFusion`.
#[must_use]
pub fn shared_fusion(
    gu: Proj,
    down: Proj,
    has_5b: bool,
    hidden: usize,
    inter: usize,
    stages: bool,
    combine: bool,
) -> bool {
    if !stages || !combine {
        return false;
    }
    if gu.runs != 1 || down.runs != 1 || gu.group != 512 || down.group != 512 {
        return false;
    }
    let bits: u8 = if has_5b { 5 } else { 4 };
    if gu.bits != bits || down.bits != bits {
        return false;
    }
    if hidden != EXPERT_HIDDEN as usize || inter != EXPERT_INTER as usize {
        return false;
    }
    gu.n == 2 * inter && gu.k == hidden && down.n == hidden && down.k == inter
}

/// A run's addresses: buffer identity and byte offsets of its words, scales
/// and table, and its rows.
///
/// Upstream: `tfq3_check.zig:280  pub const RunAt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunAt {
    pub w_buf: usize,
    pub w_off: usize,
    pub s_buf: usize,
    pub s_off: usize,
    pub t_buf: usize,
    pub t_off: usize,
    pub row: usize,
    pub n: usize,
    pub bits: u8,
    pub group: u16,
}

/// Whether [gate; up] can go through the fused 2n-row launch: up's words,
/// scales and table right where it reads them.
///
/// Upstream: `tfq3_check.zig:283  pub fn gluContiguous`.
#[must_use]
pub fn glu_contiguous(gate: RunAt, up: RunAt, n: usize, k: usize) -> bool {
    if gate.group != 512 || up.group != 512 || gate.bits != up.bits {
        return false;
    }
    if gate.n != n
        || up.n != n
        || gate.row != 0
        || up.row != n
        || n % 128 != 0
        || k % 128 != 0
    {
        return false;
    }
    if gate.w_buf != up.w_buf
        || gate.s_buf != up.s_buf
        || gate.t_buf != up.t_buf
        || gate.t_off != up.t_off
    {
        return false;
    }
    let Ok(words) = mat_words(n, k, gate.bits as usize) else {
        return false;
    };
    let w_bytes = words * 4;
    let Ok(scales) = mat_scales(n, k) else {
        return false;
    };
    let s_bytes = scales * 2;
    up.w_off == gate.w_off + w_bytes && up.s_off == gate.s_off + s_bytes
}

/// The q8 KDA kernels a TFQ3 checkpoint's 8-bit/64 gates may take; `None`
/// keeps main's selection exactly.
///
/// Upstream: `tfq3_check.zig:293  pub const KdaQ8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KdaQ8 {
    None,
    Parts,
    Window,
}

/// Only a layer whose stacked input holds TFQ3 runs, with 8-bit/64 gates and
/// the q8 pipelines built, leaves main's.
///
/// Upstream: `tfq3_check.zig:296  pub fn kdaQ8`.
#[must_use]
pub fn kda_q8(tfq3_layer: bool, q8_gates: bool, built: bool, split: bool, tp: u32, rows: u32) -> KdaQ8 {
    if !tfq3_layer || !q8_gates || !built || tp != 1 {
        return KdaQ8::None;
    }
    if split {
        return KdaQ8::Parts;
    }
    if rows > 1 { KdaQ8::Window } else { KdaQ8::None }
}
