//! Clean-room exl3_ngram_trellis sidecar reader: 62-byte rows, aligned
//! O_DIRECT extents, bit-exact decode.
//!
//! Port of `zig/src/families/hy4_flash/engram_trellis.zig` (553 lines) and
//! its host fixture `engram_trellis_test.zig` (591 lines). The planning,
//! decode, header validation and exact-metadata reads are pure; the OS half
//! (`openat`/`statx`, `fcntl(F_SETFL, O_DIRECT)`, the platform `pread` and
//! `Table.close`/`Metadata.close`) is not ported. A safe [`Pread`] trait
//! stands in for positioned reads.
//!
//! The decode's two core helpers are local pure copies so this crate keeps
//! its dependency list unchanged: `mul1_codebook_value_bits` matches
//! `tensorfold-core::exl3_format::codebook_value(Codebook::Mul1, state)`
//! (`zig/src/core/exl3_format.zig:36`) bit for bit, and `bf16_bits` matches
//! `tensorfold-core::quant::convert::bf16` (`zig/src/core/bf16_round.zig:19`).

use serde_json::{Map, Value};

use crate::engram::{COLUMNS, Layer, ORDER, TokenMap};

/// Logical block size an O_DIRECT read must align its offset, length and
/// buffer to.
pub const ALIGNMENT: usize = 4096;
/// One head's width: 96 codebook values, five bits each in 480 stream bits.
pub const WIDTH: usize = 96;
/// One row as stored: an f16 scale word, then 30 words carrying the stream.
pub const WORDS_PER_ROW: usize = 31;
/// One row's bytes: 62, never a page multiple, so a row can straddle a 4 KiB
/// boundary.
pub const ROW_BYTES: usize = WORDS_PER_ROW * 2;
/// A header larger than this is refused before allocating memory for it.
pub const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;

const STREAM_WORDS: usize = WORDS_PER_ROW - 1;
const SYMBOL_BITS: usize = 5;
const FORMAT: &str = "exl3_ngram_trellis";
const VERSION: &str = "1";
const TARGET: &str = "fp8_e4m3_row_round_trip";
const EINTR: isize = 4;

/// A positioned read with a caller context; fixtures inject a recording one.
/// A byte count, 0 on EOF, or a negative errno (`-EINVAL`) on refusal.
pub trait Pread {
    fn pread(&self, fd: i32, buf: &mut [u8], off: i64) -> isize;
}

/// The reader's failures: the BF16 row reader's set, plus a foreign target and
/// a disagreeing header (upstream `engram_trellis.zig:31  pub const Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTable,      // geometry, safetensors header or row width is not the BF16 table
    MissingTensor, // the named tensor is not in the safetensors header
    OpenFailed,    // O_DIRECT open refused (never a buffered retry)
    StatFailed,
    ReadFailed,        // pread failed, including O_DIRECT EINVAL (never a buffered retry)
    ShortRow,          // a selected row extends past end of file (truncated data)
    BadOutput,         // caller's output has the wrong length
    RowCountMismatch,  // the table's rows are not the count the config implies for this layer
    UnsupportedTarget, // the sidecar's target is not the fp8 round trip this decoder reproduces
    MetadataMismatch,  // the header or a small tensor disagrees with the released layer
    DirectFailed,      // F_SETFL refused O_DIRECT after the metadata had already been validated
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTable => "BadTable",
            Error::MissingTensor => "MissingTensor",
            Error::OpenFailed => "OpenFailed",
            Error::StatFailed => "StatFailed",
            Error::ReadFailed => "ReadFailed",
            Error::ShortRow => "ShortRow",
            Error::BadOutput => "BadOutput",
            Error::RowCountMismatch => "RowCountMismatch",
            Error::UnsupportedTarget => "UnsupportedTarget",
            Error::MetadataMismatch => "MetadataMismatch",
            Error::DirectFailed => "DirectFailed",
        })
    }
}

impl std::error::Error for Error {}

/// A file whose header and small tensors are read at their exact offsets and
/// lengths, never as a block (upstream `engram_trellis.zig:40  pub const Reader`).
#[derive(Clone, Copy)]
pub struct Reader<'a> {
    pub fd: i32,
    pub size: u64,
    pub read: &'a dyn Pread,
}

/// File geometry a plan builds against; `data_start` (row 0) may be unaligned,
/// extents are not (upstream `engram_trellis.zig:47  pub const Geometry`).
#[derive(Clone, Copy)]
pub struct Geometry<'a> {
    pub fd: i32,
    pub size: u64,
    pub data_start: u64,
    pub count: u64,
    pub read: &'a dyn Pread,
}

impl Geometry<'_> {
    /// Validate `row` and return its (possibly unaligned) file offset
    /// (upstream `engram_trellis.zig:56  pub fn rowOffset`).
    ///
    /// # Errors
    /// [`Error::BadTable`] for a row past the count or an offset that does
    /// not fit, [`Error::ShortRow`] for a row ending past the file.
    pub fn row_offset(&self, row: u32) -> Result<u64, Error> {
        if u64::from(row) >= self.count {
            return Err(Error::BadTable);
        }
        let scaled = u64::from(row)
            .checked_mul(ROW_BYTES as u64)
            .ok_or(Error::BadTable)?;
        let begin = self.data_start.checked_add(scaled).ok_or(Error::BadTable)?;
        let end = begin.checked_add(ROW_BYTES as u64).ok_or(Error::BadTable)?;
        if end > self.size {
            return Err(Error::ShortRow);
        }
        Ok(begin)
    }
}

/// One merged extent: aligned file `[off, off+len)` into the arena at aligned
/// `at` (upstream `engram_trellis.zig:71  pub const Extent`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent {
    pub off: u64,
    pub len: usize,
    pub at: usize,
    pub first: usize,
    pub count: usize,
}

/// A reusable read plan for one batch of windows: build once, execute as
/// often as needed (upstream `engram_trellis.zig:81  pub const Plan`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Selected table row for each output, in token/head order.
    pub rows: Vec<u32>,
    /// Arena byte offset of each output's 62 bytes, in token/head order.
    pub at: Vec<usize>,
    /// Aligned, sorted, merged reads to issue.
    pub ext: Vec<Extent>,
    /// Padded length of the 4 KiB-aligned arena.
    pub arena_len: usize,
}

#[derive(Clone, Copy)]
struct Pick {
    off: u64,
    out: usize,
}

fn align_backward(off: u64) -> u64 {
    off & !(ALIGNMENT as u64 - 1)
}

fn align_forward(end: u64) -> Result<u64, Error> {
    let rem = end % ALIGNMENT as u64;
    if rem == 0 {
        Ok(end)
    } else {
        end.checked_add(ALIGNMENT as u64 - rem)
            .ok_or(Error::BadTable)
    }
}

/// Hash windows into rows, then build sorted, merged, aligned extents;
/// deterministic (upstream `engram_trellis.zig:103  pub fn buildPlan`).
///
/// # Errors
/// [`Error::BadTable`] for an output count that does not fit or an offset
/// overflow, and [`Error::ShortRow`] from [`Geometry::row_offset`].
pub fn build_plan(
    g: Geometry<'_>,
    map: &TokenMap<'_>,
    hash: &Layer,
    windows: &[[u32; ORDER]],
) -> Result<Plan, Error> {
    let outputs = windows.len().checked_mul(COLUMNS).ok_or(Error::BadTable)?;
    let mut rows = vec![0u32; outputs];
    let mut at = vec![0usize; outputs];
    let mut picks = Vec::with_capacity(outputs);

    for (token, window) in windows.iter().enumerate() {
        for (head, row) in hash.hash(map, *window).into_iter().enumerate() {
            let out = token * COLUMNS + head;
            rows[out] = row;
            picks.push(Pick {
                off: g.row_offset(row)?,
                out,
            });
        }
    }
    picks.sort_by_key(|p| (p.off, p.out));

    let mut ext: Vec<Extent> = Vec::new();
    let mut arena: usize = 0;
    for p in picks {
        let lo = align_backward(p.off);
        let hi = align_forward(p.off.checked_add(ROW_BYTES as u64).ok_or(Error::BadTable)?)?;
        if let Some(last) = ext.last_mut() {
            let last_end = last.off + last.len as u64;
            if lo <= last_end {
                let end = last_end.max(hi);
                arena = arena
                    .checked_add((end - last_end) as usize)
                    .ok_or(Error::BadTable)?;
                last.len = usize::try_from(end - last.off).map_err(|_| Error::BadTable)?;
                last.count += 1;
                at[p.out] = last.at + (p.off - last.off) as usize;
                continue;
            }
        }
        let len = usize::try_from(hi - lo).map_err(|_| Error::BadTable)?;
        // `lo` and `hi` are aligned, so `arena` stays 4 KiB-aligned.
        ext.push(Extent {
            off: lo,
            len,
            at: arena,
            first: p.out,
            count: 1,
        });
        at[p.out] = arena + (p.off - lo) as usize;
        arena = arena.checked_add(len).ok_or(Error::BadTable)?;
    }
    Ok(Plan {
        rows,
        at,
        ext,
        arena_len: arena,
    })
}

/// A safe 4 KiB-aligned byte arena, since safe Rust cannot take an aligned
/// allocation's pointer without `unsafe`.
struct AlignedArena {
    storage: Vec<u8>,
    base: usize,
}

impl AlignedArena {
    fn new(len: usize) -> Self {
        let storage = vec![0u8; len + ALIGNMENT];
        let addr = storage.as_ptr() as usize;
        let base = (ALIGNMENT - addr % ALIGNMENT) % ALIGNMENT;
        AlignedArena { storage, base }
    }

    fn slice(&self, at: usize, len: usize) -> &[u8] {
        &self.storage[self.base + at..self.base + at + len]
    }

    fn slice_mut(&mut self, at: usize, len: usize) -> &mut [u8] {
        &mut self.storage[self.base + at..self.base + at + len]
    }
}

/// One aligned O_DIRECT read: a negative errno is fatal (no fallback), EOF
/// short reads are accepted (upstream `engram_trellis.zig:168  fn readExtent`).
fn read_extent(g: Geometry<'_>, buf: &mut [u8], off: u64, len: usize) -> Result<(), Error> {
    let want = len.min(usize::try_from(g.size.saturating_sub(off)).unwrap_or(usize::MAX));
    let mut done: usize = 0;
    while done < want {
        let at = align_backward(done as u64) as usize;
        let ask = len - at; // len is a multiple of alignment
        let rc = g
            .read
            .pread(g.fd, &mut buf[at..at + ask], (off + at as u64) as i64);
        if rc < 0 {
            if -rc == EINTR {
                continue;
            }
            return Err(Error::ReadFailed);
        }
        if rc == 0 {
            return Err(Error::ShortRow);
        }
        let next = at + rc as usize;
        if next <= done {
            return Err(Error::ShortRow);
        }
        done = next;
    }
    Ok(())
}

/// One row's 31 little-endian words: the f16 scale first, then the 30 stream
/// words (upstream `engram_trellis.zig:187  fn rowWords`).
fn row_words(raw: &[u8; ROW_BYTES]) -> [u16; WORDS_PER_ROW] {
    let mut words = [0u16; WORDS_PER_ROW];
    for (word, chunk) in words.iter_mut().zip(raw.chunks_exact(2)) {
        *word = u16::from_le_bytes([chunk[0], chunk[1]]);
    }
    words
}

/// The row's 96 five-bit symbols: five little-endian bits at a time from a
/// wrapping 32-bit window (upstream `engram_trellis.zig:196  fn rowSymbols`).
fn row_symbols(stream: &[u16; STREAM_WORDS]) -> [u16; WIDTH] {
    let mut sym = [0u16; WIDTH];
    for (i, s) in sym.iter_mut().enumerate() {
        let bit = i * SYMBOL_BITS;
        let at = bit / 16;
        let next = (at + 1) % STREAM_WORDS;
        let window = u32::from(stream[at]) | (u32::from(stream[next]) << 16);
        let shift = (bit % 16) as u32;
        *s = ((window >> shift) & 0x1F) as u16;
    }
    sym
}

/// The 16-bit state: the symbol and the three before it, newest at bit 0,
/// wrapping the row (upstream `engram_trellis.zig:208  fn rowState`).
fn row_state(sym: &[u16; WIDTH], i: usize) -> u16 {
    let back = [0usize, WIDTH - 1, WIDTH - 2, WIDTH - 3];
    let mut state: u32 = 0;
    for (shift, offset) in back.into_iter().enumerate() {
        state |= u32::from(sym[(i + offset) % WIDTH]) << (shift * SYMBOL_BITS);
    }
    state as u16
}

// --- Local pure copies of the two core helpers the decode uses. -------------

const MUL1_MUL: u32 = 0x83DC_D12D;
const MUL1_SCALE_BITS: u16 = 0x1EEE;
const MUL1_BIAS_BITS: u16 = 0xC931;

/// The f64 value of an fp16 bit pattern, exact (a copy of
/// `tensorfold_core::exl3_format::f64_of_f16_bits`).
fn f64_of_f16_bits(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as f64 / 1024.0;
    if exp == 0 {
        // subnormal (or zero)
        sign * frac * (2.0_f64).powi(-14)
    } else if exp == 31 && frac != 0.0 {
        f64::NAN
    } else if exp == 31 {
        f64::INFINITY.copysign(sign)
    } else {
        sign * (frac + 1.0) * (2.0_f64).powi(exp - 15)
    }
}

/// The IEEE half conversion: f64 rounded once to the nearest fp16 value
/// (ties to even), as bits (a copy of
/// `tensorfold_core::exl3_format::f64_of_f16_rounded`).
fn f64_of_f16_rounded(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let sign = if v.is_sign_negative() { 0x8000u32 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 {
        // overflow: the boundary rounds to the infinity
        return (sign | 0x7C00) as u16;
    }
    if a < 6.1035156e-5 {
        // subnormal f16: the lattice's spacing is 2^-24
        let scaled = (a * (1.0 / 5.960464477539063e-8)).round();
        return (sign | (scaled as u32).min(0x03FF)) as u16;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    // the f64 mantissa's top 23 bits: the fp16 rounding's 13 dropped
    // bits sit far below
    let frac: u32 = ((bits >> 29) & 0x007F_FFFF) as u32;
    let mut h_exp = ((exp + 15) as u32) << 10;
    let mut h_frac: u32 = frac >> 13;
    let rem: u32 = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && h_frac & 1 == 1) {
        h_frac += 1;
        if h_frac > 0x3FF {
            h_frac = 0;
            h_exp += 1 << 10;
        }
    }
    (sign | h_exp | h_frac) as u16
}

/// The mul1 codebook's fp16 bits for one 16-bit state, exactly
/// `tensorfold_core::exl3_format::codebook_value(Codebook::Mul1, state)` and
/// `zig/src/core/exl3_format.zig:36 codebookValue(.mul1, state)`.
fn mul1_codebook_value_bits(state: u16) -> u16 {
    let x = (u64::from(state).wrapping_mul(u64::from(MUL1_MUL))) as u32;
    let h = (1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)) as f64;
    // float64 multiply-add, then one rounding to fp16 (the exactness the
    // format relies on)
    f64_of_f16_rounded(h * f64_of_f16_bits(MUL1_SCALE_BITS) + f64_of_f16_bits(MUL1_BIAS_BITS))
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    f64_of_f16_bits(bits) as f32
}

/// fp32 -> bf16 bits, ties to even, NaN stays a NaN (a copy of
/// `tensorfold_core::bf16_round::bits`, re-exported as
/// `quant::convert::bf16`).
fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// Decode one trellis row: scale and codebook value, then the head's bias,
/// rounded once to BF16 (upstream `engram_trellis.zig:219  pub fn decodeRow`).
/// `head_bias` and the output carry f16 / BF16 bit-pattern words.
pub fn decode_row(
    raw_row_bytes: &[u8; ROW_BYTES],
    head_bias: &[u16; WIDTH],
    out: &mut [u16; WIDTH],
) {
    let words = row_words(raw_row_bytes);
    let scale = f16_bits_to_f32(words[0]);
    let stream: [u16; STREAM_WORDS] = words[1..].try_into().expect("thirty stream words");
    let sym = row_symbols(&stream);
    for (i, value) in out.iter_mut().enumerate() {
        let decoded = f16_bits_to_f32(mul1_codebook_value_bits(row_state(&sym, i)));
        let scaled = decoded * scale + f16_bits_to_f32(head_bias[i]);
        *value = bf16_bits(scaled);
    }
}

fn read_rows(
    g: Geometry<'_>,
    plan: &Plan,
    head_bias: &[[u16; WIDTH]; COLUMNS],
    output: &mut [u16],
    arena: &mut AlignedArena,
) -> Result<(), Error> {
    for e in &plan.ext {
        let buf = arena.slice_mut(e.at, e.len);
        read_extent(g, buf, e.off, e.len)?;
    }
    for (i, &src) in plan.at.iter().enumerate() {
        let raw: &[u8; ROW_BYTES] = arena
            .slice(src, ROW_BYTES)
            .try_into()
            .expect("one 62-byte row");
        let dst: &mut [u16; WIDTH] = (&mut output[i * WIDTH..(i + 1) * WIDTH])
            .try_into()
            .expect("one head's width");
        decode_row(raw, &head_bias[i % COLUMNS], dst);
    }
    Ok(())
}

/// Execute `plan` into BF16 words `[token][head][width]`, each row decoded
/// with its head's bias, as an owned output (upstream
/// `engram_trellis.zig:237  pub fn execute`).
///
/// # Errors
/// [`Error::BadTable`] for an output count that does not fit, and
/// [`Error::ReadFailed`] / [`Error::ShortRow`] from the reads.
pub fn execute(
    g: Geometry<'_>,
    plan: &Plan,
    head_bias: &[[u16; WIDTH]; COLUMNS],
) -> Result<Vec<u16>, Error> {
    let len = plan.rows.len().checked_mul(WIDTH).ok_or(Error::BadTable)?;
    let mut output = vec![0u16; len];
    execute_into(g, plan, head_bias, &mut output)?;
    Ok(output)
}

/// Execute `plan` into a caller-supplied BF16 slice, refusing a wrong length
/// with [`Error::BadOutput`].
///
/// # Errors
/// [`Error::BadOutput`] when `output.len() != plan.rows.len() * width`, plus
/// the read errors of [`execute`].
pub fn execute_into(
    g: Geometry<'_>,
    plan: &Plan,
    head_bias: &[[u16; WIDTH]; COLUMNS],
    output: &mut [u16],
) -> Result<(), Error> {
    let want = plan.rows.len().checked_mul(WIDTH).ok_or(Error::BadOutput)?;
    if output.len() != want {
        return Err(Error::BadOutput);
    }
    if plan.rows.is_empty() {
        return Ok(());
    }
    let mut arena = AlignedArena::new(plan.arena_len);
    read_rows(g, plan, head_bias, output, &mut arena)
}

/// Batch read: hash the windows, plan once, then gather and decode their
/// 62-byte rows (upstream `engram_trellis.zig:253  pub fn gatherRows`).
///
/// # Errors
/// The planning and read errors of [`build_plan`] and [`execute`].
pub fn gather_rows(
    g: Geometry<'_>,
    map: &TokenMap<'_>,
    hash: &Layer,
    head_bias: &[[u16; WIDTH]; COLUMNS],
    windows: &[[u32; ORDER]],
) -> Result<Vec<u16>, Error> {
    let plan = build_plan(g, map, hash, windows)?;
    execute(g, &plan, head_bias)
}

/// Production wrapper: geometry plus the released vocabulary map, layer hash
/// and per-head bias (upstream `engram_trellis.zig:262  pub const Table`).
/// The OS descriptor (`openDirect`, `close`) is not owned here.
#[derive(Clone, Copy)]
pub struct Table<'a, 'b> {
    pub geometry: Geometry<'a>,
    pub map: TokenMap<'b>,
    pub hash: Layer,
    pub head_bias: [[u16; WIDTH]; COLUMNS],
}

impl Table<'_, '_> {
    /// Hash, gather and decode `windows` into token/head order.
    ///
    /// # Errors
    /// The planning and read errors of [`gather_rows`].
    pub fn gather(&self, windows: &[[u32; ORDER]]) -> Result<Vec<u16>, Error> {
        gather_rows(
            self.geometry,
            &self.map,
            &self.hash,
            &self.head_bias,
            windows,
        )
    }

    pub fn elements_per_token(&self) -> usize {
        COLUMNS * WIDTH
    }

    /// No descriptor is owned by the pure port.
    pub fn close(self) {}
}

/// A sidecar whose metadata is validated but whose rows are unread
/// (upstream `engram_trellis.zig:284  pub const Metadata`). The platform
/// descriptor and `openReader`/`close` are not owned by the pure port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metadata<'a> {
    pub fd: i32,
    pub size: u64,
    pub data_start: u64,
    pub count: u64,
    pub head_bias: [[u16; WIDTH]; COLUMNS],
    pub map: TokenMap<'a>,
    pub hash: Layer,
}

/// One tensor's place in a header: its payload offset (relative to the
/// header's end) and byte count (upstream `engram_trellis.zig:326`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tensor {
    pub lo: u64,
    pub bytes: u64,
}

/// The five tensors a v1 sidecar holds, in the order the released files lay
/// them out (upstream `engram_trellis.zig:329  pub const Layout`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub head_bias: Tensor,
    pub head_offsets: Tensor,
    pub head_vocab_sizes: Tensor,
    pub layer_multipliers: Tensor,
    pub trellis: Tensor,
}

/// Validate a sidecar header's metadata and five tensor descriptors against
/// the released layer (upstream `engram_trellis.zig:337  pub fn checkHeader`).
///
/// # Errors
/// [`Error::MetadataMismatch`] / [`Error::UnsupportedTarget`] from the
/// metadata, [`Error::MissingTensor`] for a missing named tensor,
/// [`Error::RowCountMismatch`] for a trellis shape with the wrong first
/// dimension, and [`Error::BadTable`] for any other malformed or overlapping
/// descriptor.
pub fn check_header(
    root: &Value,
    prefix: &str,
    layer_number: u32,
    expected_rows: usize,
) -> Result<Layout, Error> {
    let header = root.as_object().ok_or(Error::BadTable)?;
    let meta = header.get("__metadata__").ok_or(Error::MetadataMismatch)?;
    check_metadata(meta, layer_number, expected_rows)?;
    // `__metadata__` and exactly the five tensors: any other entry is a
    // header this reader does not own.
    if header.len() != 6 {
        return Err(Error::BadTable);
    }
    let layout = Layout {
        head_bias: named_tensor(
            header,
            prefix,
            ".head_bias",
            "F16",
            &[COLUMNS, WIDTH],
            false,
        )?,
        head_offsets: named_tensor(header, prefix, ".head_offsets", "I64", &[COLUMNS], false)?,
        head_vocab_sizes: named_tensor(
            header,
            prefix,
            ".head_vocab_sizes",
            "I64",
            &[COLUMNS],
            false,
        )?,
        layer_multipliers: named_tensor(
            header,
            prefix,
            ".layer_multipliers",
            "I64",
            &[ORDER],
            false,
        )?,
        trellis: named_tensor(
            header,
            prefix,
            ".trellis",
            "I16",
            &[expected_rows, WORDS_PER_ROW],
            true,
        )?,
    };
    // The five payloads must be disjoint: each one owns exactly the bytes its
    // descriptor claims.
    let tensors = [
        layout.head_bias,
        layout.head_offsets,
        layout.head_vocab_sizes,
        layout.layer_multipliers,
        layout.trellis,
    ];
    for (i, a) in tensors.iter().enumerate() {
        let a_end = a.lo.checked_add(a.bytes).ok_or(Error::BadTable)?;
        for b in &tensors[i + 1..] {
            let b_end = b.lo.checked_add(b.bytes).ok_or(Error::BadTable)?;
            if a_end > b.lo && b_end > a.lo {
                return Err(Error::BadTable);
            }
        }
    }
    if layout.trellis.bytes % ROW_BYTES as u64 != 0 {
        return Err(Error::BadTable);
    }
    if layout.trellis.bytes / ROW_BYTES as u64 != expected_rows as u64 {
        return Err(Error::RowCountMismatch);
    }
    Ok(layout)
}

/// The sidecar's declared format; a target this decoder would not reproduce
/// is refused loudly (upstream `engram_trellis.zig:373  pub fn checkMetadata`).
///
/// # Errors
/// [`Error::MetadataMismatch`] for any disagreeing field or unparsable
/// count, and [`Error::UnsupportedTarget`] for a foreign target.
pub fn check_metadata(meta: &Value, layer_number: u32, expected_rows: usize) -> Result<(), Error> {
    let m = meta.as_object().ok_or(Error::MetadataMismatch)?;
    if !declares(m, "format", FORMAT) {
        return Err(Error::MetadataMismatch);
    }
    if !declares(m, "version", VERSION) {
        return Err(Error::MetadataMismatch);
    }
    if !declares(m, "K", "5") {
        return Err(Error::MetadataMismatch);
    }
    if !declares(m, "codebook", "mul1") {
        return Err(Error::MetadataMismatch);
    }
    if !declares(m, "row_dim", "96") {
        return Err(Error::MetadataMismatch);
    }
    let declared_target = m.get("target").ok_or(Error::UnsupportedTarget)?;
    if declared_target.as_str() != Some(TARGET) {
        return Err(Error::UnsupportedTarget);
    }
    let rows = m.get("rows").ok_or(Error::MetadataMismatch)?;
    let rows = rows.as_str().ok_or(Error::MetadataMismatch)?;
    if rows.parse::<usize>().map_err(|_| Error::MetadataMismatch)? != expected_rows {
        return Err(Error::MetadataMismatch);
    }
    let declared_layer = m.get("layer_id").ok_or(Error::MetadataMismatch)?;
    let declared_layer = declared_layer.as_str().ok_or(Error::MetadataMismatch)?;
    if declared_layer
        .parse::<u32>()
        .map_err(|_| Error::MetadataMismatch)?
        != layer_number
    {
        return Err(Error::MetadataMismatch);
    }
    Ok(())
}

/// The three small row tensors must name exactly the released layer's
/// offsets, primes and multipliers (upstream `engram_trellis.zig:398
/// pub fn checkSmall`).
///
/// # Errors
/// [`Error::BadTable`] for a wrong byte length, or
/// [`Error::MetadataMismatch`] for a value that differs from `hash`.
pub fn check_small(
    offsets: &[u8],
    vocab_sizes: &[u8],
    multipliers: &[u8],
    hash: &Layer,
) -> Result<(), Error> {
    if offsets.len() != COLUMNS * 8
        || vocab_sizes.len() != COLUMNS * 8
        || multipliers.len() != ORDER * 8
    {
        return Err(Error::BadTable);
    }
    for (i, &want) in hash.offsets.iter().enumerate() {
        if read_le(offsets, i) != u64::from(want) {
            return Err(Error::MetadataMismatch);
        }
    }
    for (i, &want) in hash.primes.iter().enumerate() {
        if read_le(vocab_sizes, i) != u64::from(want) {
            return Err(Error::MetadataMismatch);
        }
    }
    for (i, &want) in hash.multipliers.iter().enumerate() {
        if read_le(multipliers, i) != want {
            return Err(Error::MetadataMismatch);
        }
    }
    Ok(())
}

fn read_le(bytes: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(bytes[8 * i..][..8].try_into().expect("eight bytes"))
}

fn declares(m: &Map<String, Value>, key: &str, want: &str) -> bool {
    m.get(key).and_then(Value::as_str) == Some(want)
}

fn named_tensor(
    header: &Map<String, Value>,
    prefix: &str,
    suffix: &str,
    dtype: &str,
    shape: &[usize],
    rows: bool,
) -> Result<Tensor, Error> {
    // Upstream formats `{prefix}{suffix}` into a 256-byte buffer
    // (engram_trellis.zig:418); a longer name is refused before lookup.
    if prefix.len() + suffix.len() > 256 {
        return Err(Error::BadTable);
    }
    let full = format!("{prefix}{suffix}");
    parse_tensor(header, &full, dtype, shape, rows)
}

/// One tensor's descriptor: dtype, shape and bytes agree; `rows` makes dim 0's
/// disagreement the row count (upstream `engram_trellis.zig:424
/// fn parseTensor`).
fn parse_tensor(
    header: &Map<String, Value>,
    name: &str,
    dtype: &str,
    shape: &[usize],
    rows: bool,
) -> Result<Tensor, Error> {
    let entry = header.get(name).ok_or(Error::MissingTensor)?;
    let entry = entry.as_object().ok_or(Error::BadTable)?;
    let dt = entry.get("dtype").ok_or(Error::BadTable)?;
    if dt.as_str() != Some(dtype) {
        return Err(Error::BadTable);
    }
    let offsets = entry.get("data_offsets").ok_or(Error::BadTable)?;
    let offsets = offsets.as_array().ok_or(Error::BadTable)?;
    if offsets.len() != 2 {
        return Err(Error::BadTable);
    }
    let begin = offsets[0].as_i64().ok_or(Error::BadTable)?;
    let last = offsets[1].as_i64().ok_or(Error::BadTable)?;
    if begin < 0 || last < 0 {
        return Err(Error::BadTable);
    }
    let lo = begin as u64;
    let hi = last as u64;
    if hi <= lo {
        return Err(Error::BadTable);
    }
    let dims = entry.get("shape").ok_or(Error::BadTable)?;
    let dims = dims.as_array().ok_or(Error::BadTable)?;
    if dims.len() != shape.len() {
        return Err(Error::BadTable);
    }
    let mut count: u64 = 1;
    for (at, (dim, &want)) in dims.iter().zip(shape).enumerate() {
        let n = dim.as_i64().ok_or(Error::BadTable)?;
        if n < 0 {
            return Err(Error::BadTable);
        }
        let dim_value = n as u64;
        if dim_value != want as u64 {
            return Err(if rows && at == 0 {
                Error::RowCountMismatch
            } else {
                Error::BadTable
            });
        }
        count = count.checked_mul(dim_value).ok_or(Error::BadTable)?;
    }
    let items = count
        .checked_mul(dtype_bytes(dtype).ok_or(Error::BadTable)?)
        .ok_or(Error::BadTable)?;
    if items != hi - lo {
        return Err(Error::BadTable);
    }
    Ok(Tensor { lo, bytes: hi - lo })
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "F16" => Some(2),
        "I64" => Some(8),
        "I16" => Some(2),
        _ => None,
    }
}

/// An Engram layer's sidecar path beside its checkpoint:
/// `engram.layers.{layer_index}.safetensors` (upstream `engram_trellis.zig:464
/// pub fn sidecarPath`).
pub fn sidecar_path(dir: &str, layer_index: usize) -> String {
    format!("{dir}/engram.layers.{layer_index}.safetensors")
}

/// One exact-position, exact-length read of `buf` from `off`; a metadata read
/// never widens to a block (upstream `engram_trellis.zig:483  fn readExact`).
fn read_exact(r: Reader<'_>, buf: &mut [u8], off: u64) -> Result<(), Error> {
    if off > r.size || buf.len() as u64 > r.size - off {
        return Err(Error::ShortRow);
    }
    let mut done: usize = 0;
    while done < buf.len() {
        let rc = r
            .read
            .pread(r.fd, &mut buf[done..], (off + done as u64) as i64);
        if rc < 0 {
            if -rc != EINTR {
                return Err(Error::ReadFailed);
            }
            continue;
        }
        if rc == 0 {
            return Err(Error::ShortRow);
        }
        let next = done + rc as usize;
        if next <= done {
            return Err(Error::ShortRow);
        }
        done = next;
    }
    Ok(())
}

/// One small tensor's exact payload at `base + t.lo`, bounded by the file size
/// (upstream `engram_trellis.zig:500  fn readTensor`).
fn read_tensor(r: Reader<'_>, base: u64, t: Tensor) -> Result<Vec<u8>, Error> {
    let len = usize::try_from(t.bytes).map_err(|_| Error::BadTable)?;
    let begin = base.checked_add(t.lo).ok_or(Error::BadTable)?;
    let mut out = vec![0u8; len];
    read_exact(r, &mut out, begin)?;
    Ok(out)
}

/// Read the header and the four exact small tensors: metadata first, so a
/// foreign target never reaches a payload (upstream `engram_trellis.zig:512
/// pub fn readMetadata`).
///
/// # Errors
/// [`Error::BadTable`] for a non-fitting row count, malformed header length
/// or JSON, [`Error::MetadataMismatch`] / [`Error::UnsupportedTarget`] /
/// [`Error::MissingTensor`] / [`Error::RowCountMismatch`] from
/// [`check_header`], [`Error::MetadataMismatch`] from [`check_small`],
/// [`Error::ShortRow`] for a short read or payload past EOF, and
/// [`Error::ReadFailed`] from the reader.
pub fn read_metadata<'a>(
    r: Reader<'_>,
    prefix: &str,
    layer_number: u32,
    expected_rows: usize,
    map: TokenMap<'a>,
    hash: Layer,
) -> Result<Metadata<'a>, Error> {
    if expected_rows == 0 || expected_rows > u32::MAX as usize {
        return Err(Error::BadTable);
    }
    if r.size < 8 || r.size > 0x7fff_ffff_ffff_ffff {
        return Err(Error::BadTable);
    }
    let mut len_buf = [0u8; 8];
    read_exact(r, &mut len_buf, 0)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > r.size - 8 {
        return Err(Error::BadTable);
    }
    let header_end = 8u64.checked_add(header_len).ok_or(Error::BadTable)?;
    let header_buf_len = usize::try_from(header_len).map_err(|_| Error::BadTable)?;
    let mut header_buf = vec![0u8; header_buf_len];
    read_exact(r, &mut header_buf, 8)?;
    let parsed: Value = serde_json::from_slice(&header_buf).map_err(|_| Error::BadTable)?;
    let layout = check_header(&parsed, prefix, layer_number, expected_rows)?;
    let bias_raw = read_tensor(r, header_end, layout.head_bias)?;
    let offsets_raw = read_tensor(r, header_end, layout.head_offsets)?;
    let vocab_raw = read_tensor(r, header_end, layout.head_vocab_sizes)?;
    let multipliers_raw = read_tensor(r, header_end, layout.layer_multipliers)?;
    check_small(&offsets_raw, &vocab_raw, &multipliers_raw, &hash)?;
    let data_start = header_end
        .checked_add(layout.trellis.lo)
        .ok_or(Error::BadTable)?;
    let payload_end = data_start
        .checked_add(layout.trellis.bytes)
        .ok_or(Error::BadTable)?;
    if payload_end > r.size {
        return Err(Error::ShortRow);
    }
    let mut head_bias = [[0u16; WIDTH]; COLUMNS];
    for (h, head) in head_bias.iter_mut().enumerate() {
        for (i, bias) in head.iter_mut().enumerate() {
            let at = 2 * (h * WIDTH + i);
            *bias = u16::from_le_bytes([bias_raw[at], bias_raw[at + 1]]);
        }
    }
    Ok(Metadata {
        fd: r.fd,
        size: r.size,
        data_start,
        count: expected_rows as u64,
        head_bias,
        map,
        hash,
    })
}

/// Encode one trellis row as the format lays it out (test fixture helper:
/// upstream `engram_trellis_test.zig:57  fn encodeRow`).
#[cfg(test)]
fn encode_row(scale: u16, sym: &[u16; WIDTH]) -> [u8; ROW_BYTES] {
    let mut stream = [0u16; STREAM_WORDS];
    for (i, &s) in sym.iter().enumerate() {
        for j in 0..5 {
            let at = i * 5 + j;
            let one = (s >> j) & 1;
            stream[at / 16] |= one << (at % 16);
        }
    }
    let mut out = [0u8; ROW_BYTES];
    out[0..2].copy_from_slice(&scale.to_le_bytes());
    for (k, &word) in stream.iter().enumerate() {
        out[2 * (k + 1)..2 * (k + 1) + 2].copy_from_slice(&word.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    const LOOKUP: [u8; 16] = [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0];
    const PREFIX: &str = "model.layers.1.engram_layer.multi_head_embedding.embedding";

    fn fixture_map() -> TokenMap<'static> {
        TokenMap {
            bytes: &LOOKUP,
            pad: 0,
        }
    }

    fn fixture_hash() -> Layer {
        Layer {
            multipliers: [3, 5, 7],
            primes: [17; COLUMNS],
            offsets: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        }
    }

    /// The oracle's fp16 decode, written out independently of the port's
    /// bit-extraction rounding (upstream `engram_trellis_test.zig:13`).
    fn reference_f16_value(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0f64 } else { 1.0f64 };
        let exp = ((bits >> 10) & 0x1F) as i32;
        let frac = (bits & 0x03FF) as f64 / 1024.0;
        let value = if exp == 0 {
            frac * 2f64.powi(-14)
        } else if exp == 31 {
            if frac != 0.0 { f64::NAN } else { f64::INFINITY }
        } else {
            (1.0 + frac) * 2f64.powi(exp - 15)
        };
        (value * sign) as f32
    }

    /// f64 -> fp16 bits by rounding the mantissa with `round_ties_even`,
    /// independent of the port's bit-extraction rounding. The decode's
    /// values (and the fixture's biases and scales) are finite normals or
    /// zero.
    fn reference_f16_bits(v: f64) -> u16 {
        let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
        if v == 0.0 {
            return sign;
        }
        let a = v.abs();
        let bits = a.to_bits();
        let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
        let mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
        let mut h_exp = exp + 15;
        assert!(
            (1..=30).contains(&h_exp),
            "non-normal fp16 oracle input {v}"
        );
        let mut frac = (mant * 1024.0).round_ties_even() as i32;
        if frac >= 2048 {
            frac = 1024;
            h_exp += 1;
        }
        sign | ((h_exp as u16) << 10) | ((frac - 1024) as u16)
    }

    /// The mul1 codebook's fp16 value for one state, composed in f64
    /// (upstream `engram_trellis_test.zig:14`).
    fn reference_value(state: u16) -> f32 {
        let x = (u64::from(state).wrapping_mul(0x83DC_D12D)) as u32;
        let h =
            (1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)) as f64;
        let scale = f64::from(reference_f16_value(0x1EEE));
        let bias = f64::from(reference_f16_value(0xC931));
        reference_f16_value(reference_f16_bits(h * scale + bias))
    }

    /// fp32 -> bf16 in bits (upstream `engram_trellis_test.zig:25`).
    fn reference_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        if x.is_nan() {
            return ((bits >> 16) | 0x40) as u16;
        }
        ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16
    }

    /// One position's BF16 word from an explicitly assembled state
    /// (upstream `engram_trellis_test.zig:49`).
    fn reference_at(sym: &[u16; WIDTH], scale: u16, head_bias: &[u16; WIDTH], i: usize) -> u16 {
        let s0 = sym[i];
        let s1 = sym[(i + 95) % WIDTH];
        let s2 = sym[(i + 94) % WIDTH];
        let s3 = sym[(i + 93) % WIDTH];
        let state =
            (u32::from(s0) | (u32::from(s1) << 5) | (u32::from(s2) << 10) | (u32::from(s3) << 15))
                as u16;
        let scaled =
            reference_value(state) * reference_f16_value(scale) + reference_f16_value(head_bias[i]);
        reference_bf16(scaled)
    }

    /// The whole row decode as a bit-by-bit walk (upstream
    /// `engram_trellis_test.zig:33`).
    fn reference_row(raw: &[u8; ROW_BYTES], head_bias: &[u16; WIDTH], out: &mut [u16; WIDTH]) {
        let mut stream = [0u8; WIDTH * 5];
        for (k, bit) in stream.iter_mut().enumerate() {
            let at = 2 * (1 + k / 16);
            let word = u16::from_le_bytes([raw[at], raw[at + 1]]);
            *bit = ((word >> (k % 16)) & 1) as u8;
        }
        let mut sym = [0u16; WIDTH];
        for (i, s) in sym.iter_mut().enumerate() {
            let mut value = 0u16;
            for j in 0..5 {
                value |= u16::from(stream[i * 5 + j]) << j;
            }
            *s = value;
        }
        let scale = u16::from_le_bytes([raw[0], raw[1]]);
        for (i, value) in out.iter_mut().enumerate() {
            *value = reference_at(&sym, scale, head_bias, i);
        }
    }

    fn fixture_bias() -> [[u16; WIDTH]; COLUMNS] {
        let mut bias = [[0u16; WIDTH]; COLUMNS];
        for (h, head) in bias.iter_mut().enumerate() {
            for (k, value) in head.iter_mut().enumerate() {
                let v = ((h * WIDTH + k) as f32) * 0.03125 - 6.5;
                *value = reference_f16_bits(f64::from(v));
            }
        }
        bias
    }

    /// Upstream: `engram_trellis_test.zig:89` "the sidecar path names each
    /// Engram layer's file beside the checkpoint".
    #[test]
    fn the_sidecar_path_names_each_engram_layers_file_beside_the_checkpoint() {
        for index in [1usize, 11, 21, 31] {
            assert_eq!(
                sidecar_path("/models/hy4", index),
                format!("/models/hy4/engram.layers.{index}.safetensors")
            );
        }
    }

    /// Upstream: `engram_trellis_test.zig:100` "decodeRow matches a
    /// bit-by-bit FP64 reference across scales, biases and the ring wrap".
    #[test]
    fn decode_row_matches_a_bit_by_bit_fp64_reference_across_scales_biases_and_the_ring_wrap() {
        let bias = fixture_bias();
        // 0.0, 1.0, -0.5, 0.125, -3.0, 0.0625 as fp16 bits.
        let scales = [0x0000u16, 0x3C00, 0xBC00, 0x3000, 0xC200, 0x2C00];
        for (s, &scale) in scales.iter().enumerate() {
            let mut sym = [0u16; WIDTH];
            for (i, value) in sym.iter_mut().enumerate() {
                *value = ((i * 7 + s * 11) % 32) as u16;
            }
            let raw = encode_row(scale, &sym);
            let mut want = [0u16; WIDTH];
            reference_row(&raw, &bias[3], &mut want);
            let mut got = [0u16; WIDTH];
            decode_row(&raw, &bias[3], &mut got);
            assert_eq!(got, want, "scale case {s}");
        }
        let mut prng = 0x5eedu64;
        for round in 0..8usize {
            let mut sym = [0u16; WIDTH];
            for value in &mut sym {
                prng = prng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *value = ((prng >> 33) % 32) as u16;
            }
            let scale = reference_f16_bits((round + 1) as f64 * 0.25);
            let raw = encode_row(scale, &sym);
            let head = round % COLUMNS;
            let mut want = [0u16; WIDTH];
            reference_row(&raw, &bias[head], &mut want);
            let mut got = [0u16; WIDTH];
            decode_row(&raw, &bias[head], &mut got);
            assert_eq!(got, want, "round {round}");
            // The six positions whose four-symbol state wraps the row:
            // 0, 1, 2 and 93, 94, 95.
            for i in [0usize, 1, 2, 93, 94, 95] {
                assert_eq!(reference_at(&sym, scale, &bias[head], i), got[i]);
            }
        }
    }

    /// Port-added: the local mul1 helper is bit-identical to the core
    /// codebook for every 16-bit state (exl3_format.zig:36; compare
    /// `tensorfold_core::exl3_format::codebook_value(Codebook::Mul1, _)`).
    #[test]
    fn mul1_codebook_value_matches_the_fp64_oracle_on_every_state() {
        for state in 0..=u16::MAX {
            let bits = mul1_codebook_value_bits(state);
            let want = reference_f16_bits({
                let x = (u64::from(state).wrapping_mul(0x83DC_D12D)) as u32;
                let h =
                    (1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255))
                        as f64;
                h * f64::from(reference_f16_value(0x1EEE)) + f64::from(reference_f16_value(0xC931))
            });
            assert_eq!(bits, want, "state {state}");
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Call {
        off: u64,
        len: usize,
    }

    /// In-memory file accepting only aligned positioned reads, recording them
    /// and returning offset-derived bytes.
    struct Mock {
        bytes: Vec<u8>,
        calls: RefCell<Vec<Call>>,
        misaligned: Cell<bool>,
        refuse: bool,
    }

    impl Mock {
        fn new(bytes: Vec<u8>) -> Self {
            Mock {
                bytes,
                calls: RefCell::new(Vec::new()),
                misaligned: Cell::new(false),
                refuse: false,
            }
        }

        fn refusing(bytes: Vec<u8>) -> Self {
            Mock {
                refuse: true,
                ..Mock::new(bytes)
            }
        }

        fn n(&self) -> usize {
            self.calls.borrow().len()
        }

        fn calls(&self) -> Vec<Call> {
            self.calls.borrow().clone()
        }
    }

    impl Pread for Mock {
        fn pread(&self, _: i32, buf: &mut [u8], off: i64) -> isize {
            let at = off as u64;
            if at % ALIGNMENT as u64 != 0
                || buf.len() % ALIGNMENT != 0
                || (buf.as_ptr() as usize) % ALIGNMENT != 0
            {
                self.misaligned.set(true);
            }
            {
                let mut calls = self.calls.borrow_mut();
                if calls.len() < 64 {
                    calls.push(Call {
                        off: at,
                        len: buf.len(),
                    });
                }
            }
            if self.refuse {
                return -22; // -EINVAL
            }
            if at >= self.bytes.len() as u64 {
                return 0;
            }
            let want = buf.len().min(self.bytes.len() - at as usize);
            buf[..want].copy_from_slice(&self.bytes[at as usize..][..want]);
            want as isize
        }
    }

    fn geometry<'a>(bytes: &[u8], data_start: u64, count: u64, mock: &'a Mock) -> Geometry<'a> {
        Geometry {
            fd: 0,
            size: bytes.len() as u64,
            data_start,
            count,
            read: mock,
        }
    }

    /// Each row's symbols and scale come from its index, so a wrong row or
    /// head shows up in the output.
    fn synth(size: usize, data_start: u64, count: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; size];
        for r in 0..count {
            let mut sym = [0u16; WIDTH];
            for (i, value) in sym.iter_mut().enumerate() {
                *value = ((r * 13 + i as u64 * 5) % 32) as u16;
            }
            let raw = encode_row(reference_f16_bits((r + 1) as f64 * 0.0625), &sym);
            let at = (data_start + r * ROW_BYTES as u64) as usize;
            if at + ROW_BYTES > size {
                break;
            }
            bytes[at..at + ROW_BYTES].copy_from_slice(&raw);
        }
        bytes
    }

    fn check_output(
        bytes: &[u8],
        payload: u64,
        map: &TokenMap<'_>,
        hash: &Layer,
        bias: &[[u16; WIDTH]; COLUMNS],
        windows: &[[u32; ORDER]],
        out: &[u16],
    ) {
        for (token, window) in windows.iter().enumerate() {
            for (head, row) in hash.hash(map, *window).into_iter().enumerate() {
                let at = (payload + u64::from(row) * ROW_BYTES as u64) as usize;
                let raw: &[u8; ROW_BYTES] = bytes[at..at + ROW_BYTES].try_into().unwrap();
                let mut want = [0u16; WIDTH];
                reference_row(raw, &bias[head], &mut want);
                assert_eq!(&want[..], &out[(token * COLUMNS + head) * WIDTH..][..WIDTH]);
            }
        }
    }

    /// Upstream: `engram_trellis_test.zig:186` "a 62-byte row straddling a
    /// 4 KiB boundary is read in aligned extents and decoded per head".
    #[test]
    fn a_62_byte_row_straddling_a_4_kib_boundary_is_read_in_aligned_extents_and_decoded_per_head() {
        let data_start = ALIGNMENT as u64 - 30; // row 0 spans [4066, 4128), inside no page
        let count = 32u64;
        let bytes = synth(3 * ALIGNMENT, data_start, count);
        let mock = Mock::new(bytes.clone());
        let bias = fixture_bias();
        let windows = [[0, 0, 0], [2, 1, 3], [3, 2, 1]];
        let map = fixture_map();
        let hash = fixture_hash();
        let out = gather_rows(
            geometry(&bytes, data_start, count, &mock),
            &map,
            &hash,
            &bias,
            &windows,
        )
        .unwrap();
        assert!(!mock.misaligned.get());
        let crossed = mock.calls().iter().any(|call| call.len > ALIGNMENT);
        assert!(crossed); // evidence the boundary was spanned, not skipped
        check_output(&bytes, data_start, &map, &hash, &bias, &windows, &out);
    }

    /// Upstream: `engram_trellis_test.zig:207` "one plan executes twice with
    /// byte-identical aligned reads".
    #[test]
    fn one_plan_executes_twice_with_byte_identical_aligned_reads() {
        let data_start = ALIGNMENT as u64 - 64;
        let count = 32u64;
        let bytes = synth(4 * ALIGNMENT, data_start, count);
        let bias = fixture_bias();
        let windows = [[1, 2, 3], [3, 1, 2]];
        let map = fixture_map();
        let hash = fixture_hash();
        let first = Mock::new(bytes.clone());
        let second = Mock::new(bytes.clone());
        let plan = build_plan(
            geometry(&bytes, data_start, count, &first),
            &map,
            &hash,
            &windows,
        )
        .unwrap();
        for e in &plan.ext {
            assert_eq!(e.off % ALIGNMENT as u64, 0);
            assert_eq!(e.len % ALIGNMENT, 0);
            assert_eq!(e.at % ALIGNMENT, 0);
        }
        let one = execute(geometry(&bytes, data_start, count, &first), &plan, &bias).unwrap();
        let two = execute(geometry(&bytes, data_start, count, &second), &plan, &bias).unwrap();
        assert_eq!(one, two);
        assert_eq!(first.calls(), second.calls());
        assert!(!first.misaligned.get() && !second.misaligned.get());
        let mut short = vec![0u16; windows.len() * COLUMNS * WIDTH];
        assert_eq!(
            execute_into(
                geometry(&bytes, data_start, count, &first),
                &plan,
                &bias,
                &mut short[1..],
            )
            .err(),
            Some(Error::BadOutput)
        );
    }

    /// Upstream: `engram_trellis_test.zig:236` "a truncated row past EOF is
    /// refused before any read".
    #[test]
    fn a_truncated_row_past_eof_is_refused_before_any_read() {
        let bytes = synth(40, 8, 1); // row 0 needs [8, 70) and the file ends at 40
        let mock = Mock::new(bytes.clone());
        let bias = fixture_bias();
        let windows = [[0, 0, 0]];
        let map = fixture_map();
        let hash = fixture_hash();
        // Every head selects row 0, so the refusal is the payload's length
        // and not the row count.
        let row_zero = Layer {
            multipliers: hash.multipliers,
            primes: hash.primes,
            offsets: [0; COLUMNS],
        };
        assert_eq!(
            gather_rows(
                geometry(&bytes, 8, 1, &mock),
                &map,
                &row_zero,
                &bias,
                &windows,
            )
            .err(),
            Some(Error::ShortRow)
        );
        assert_eq!(mock.n(), 0); // refused in planning, not after I/O
        let edge = Geometry {
            fd: 0,
            size: u64::MAX,
            data_start: u64::MAX - 10,
            count: 1,
            read: &mock,
        };
        // the row's end cannot be represented
        assert_eq!(edge.row_offset(0).err(), Some(Error::BadTable));
    }

    /// Upstream: `engram_trellis_test.zig:254` "an O_DIRECT read refusal is a
    /// hard error, never a buffered retry".
    #[test]
    fn an_o_direct_read_refusal_is_a_hard_error_never_a_buffered_retry() {
        let bytes = synth(2 * ALIGNMENT, 0, 32);
        let mock = Mock::refusing(bytes.clone());
        let bias = fixture_bias();
        let windows = [[0, 0, 0]];
        let map = fixture_map();
        let hash = fixture_hash();
        assert_eq!(
            gather_rows(geometry(&bytes, 0, 32, &mock), &map, &hash, &bias, &windows,).err(),
            Some(Error::ReadFailed)
        );
        assert!(mock.n() >= 1); // the read was attempted; no fallback path exists
    }

    #[derive(Clone, Copy)]
    struct Meta<'a> {
        format_name: &'a str,
        version_text: &'a str,
        k: &'a str,
        codebook: &'a str,
        row_dim: &'a str,
        target_name: &'a str,
        rows: &'a str,
        layer: &'a str,
    }

    impl<'a> Default for Meta<'a> {
        fn default() -> Self {
            Meta {
                format_name: "exl3_ngram_trellis",
                version_text: "1",
                k: "5",
                codebook: "mul1",
                row_dim: "96",
                target_name: "fp8_e4m3_row_round_trip",
                rows: "64",
                layer: "2",
            }
        }
    }

    fn meta_json(m: &Meta<'_>) -> String {
        format!(
            "{{\"format\":\"{}\",\"version\":\"{}\",\"K\":\"{}\",\"codebook\":\"{}\",\"row_dim\":\"{}\",\"target\":\"{}\",\"rows\":\"{}\",\"layer_id\":\"{}\"}}",
            m.format_name,
            m.version_text,
            m.k,
            m.codebook,
            m.row_dim,
            m.target_name,
            m.rows,
            m.layer
        )
    }

    /// Upstream: `engram_trellis_test.zig:289` "the header refuses a foreign
    /// format, target, K, codebook, row count or layer id".
    #[test]
    fn the_header_refuses_a_foreign_format_target_k_codebook_row_count_or_layer_id() {
        let json = meta_json(&Meta::default());
        let parsed: Value = serde_json::from_str(&json).unwrap();
        check_metadata(&parsed, 2, 64).unwrap();
        let cases = [
            (
                Meta {
                    format_name: "bf16_rows",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
            (
                Meta {
                    version_text: "2",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
            (
                Meta {
                    k: "4",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
            (
                Meta {
                    codebook: "mcg",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
            (
                Meta {
                    row_dim: "192",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
            (
                Meta {
                    target_name: "stored",
                    ..Default::default()
                },
                Error::UnsupportedTarget,
            ),
            (
                Meta {
                    rows: "63",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
            (
                Meta {
                    layer: "3",
                    ..Default::default()
                },
                Error::MetadataMismatch,
            ),
        ];
        for (m, want) in cases {
            let variant = meta_json(&m);
            let value: Value = serde_json::from_str(&variant).unwrap();
            assert_eq!(check_metadata(&value, 2, 64).err(), Some(want), "{variant}");
        }
        let empty: Value = serde_json::from_str("{}").unwrap();
        assert_eq!(
            check_metadata(&empty, 2, 64).err(),
            Some(Error::MetadataMismatch)
        );
    }

    #[derive(Clone, Copy)]
    struct Tensors<'a> {
        head_bias: &'a str,
        head_offsets: &'a str,
        head_vocab_sizes: &'a str,
        layer_multipliers: &'a str,
        trellis: &'a str,
    }

    impl<'a> Default for Tensors<'a> {
        fn default() -> Self {
            Tensors {
                head_bias: "{\"dtype\":\"F16\",\"shape\":[16,96],\"data_offsets\":[0,3072]}",
                head_offsets: "{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[3072,3200]}",
                head_vocab_sizes: "{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[3200,3328]}",
                layer_multipliers: "{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[3328,3352]}",
                trellis: "{\"dtype\":\"I16\",\"shape\":[64,31],\"data_offsets\":[3352,7320]}",
            }
        }
    }

    fn header_json(meta: &str, t: &Tensors<'_>, name_prefix: &str) -> String {
        format!(
            "{{\"__metadata__\":{meta},\"{p}.head_bias\":{hb},\"{p}.head_offsets\":{ho},\"{p}.head_vocab_sizes\":{hv},\"{p}.layer_multipliers\":{lm},\"{p}.trellis\":{tr}}}",
            p = name_prefix,
            hb = t.head_bias,
            ho = t.head_offsets,
            hv = t.head_vocab_sizes,
            lm = t.layer_multipliers,
            tr = t.trellis
        )
    }

    /// Upstream: `engram_trellis_test.zig:328` "the header refuses a tensor
    /// with a foreign dtype, shape, byte count or name".
    #[test]
    fn the_header_refuses_a_tensor_with_a_foreign_dtype_shape_byte_count_or_name() {
        let meta = meta_json(&Meta::default());
        let valid = header_json(&meta, &Tensors::default(), PREFIX);
        let parsed: Value = serde_json::from_str(&valid).unwrap();
        let layout = check_header(&parsed, PREFIX, 2, 64).unwrap();
        assert_eq!(layout.head_bias.bytes, 3072);
        assert_eq!(layout.trellis.lo, 3352);
        assert_eq!(layout.trellis.bytes, 3968);
        let cases = [
            (
                Tensors {
                    head_bias: "{\"dtype\":\"F32\",\"shape\":[16,96],\"data_offsets\":[0,6144]}",
                    ..Default::default()
                },
                Error::BadTable,
            ),
            (
                Tensors {
                    head_offsets: "{\"dtype\":\"I32\",\"shape\":[16],\"data_offsets\":[3072,3136]}",
                    ..Default::default()
                },
                Error::BadTable,
            ),
            (
                Tensors {
                    head_vocab_sizes: "{\"dtype\":\"I64\",\"shape\":[15],\"data_offsets\":[3200,3320]}",
                    ..Default::default()
                },
                Error::BadTable,
            ),
            (
                Tensors {
                    layer_multipliers: "{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[3328,3351]}",
                    ..Default::default()
                },
                Error::BadTable,
            ),
            (
                Tensors {
                    trellis: "{\"dtype\":\"I16\",\"shape\":[63,31],\"data_offsets\":[3352,7258]}",
                    ..Default::default()
                },
                Error::RowCountMismatch,
            ),
            (
                Tensors {
                    trellis: "{\"dtype\":\"I16\",\"shape\":[64,31],\"data_offsets\":[3352,7321]}",
                    ..Default::default()
                },
                Error::BadTable,
            ),
        ];
        for (t, want) in cases {
            let json = header_json(&meta, &t, PREFIX);
            let variant: Value = serde_json::from_str(&json).unwrap();
            assert_eq!(
                check_header(&variant, PREFIX, 2, 64).err(),
                Some(want),
                "{json}"
            );
        }
        // The same five tensors under another layer's prefix are missing,
        // not merely wrong.
        let renamed = header_json(
            &meta,
            &Tensors::default(),
            "model.layers.11.engram_layer.multi_head_embedding.embedding",
        );
        let other: Value = serde_json::from_str(&renamed).unwrap();
        assert_eq!(
            check_header(&other, PREFIX, 2, 64).err(),
            Some(Error::MissingTensor)
        );
    }

    /// Upstream: `engram_trellis_test.zig:363` "the header refuses an extra
    /// entry and overlapping tensor ranges".
    #[test]
    fn the_header_refuses_an_extra_entry_and_overlapping_tensor_ranges() {
        let meta = meta_json(&Meta::default());
        let valid = header_json(&meta, &Tensors::default(), PREFIX);
        // `__metadata__` plus exactly five tensors: a sixth entry is a header
        // this reader does not own.
        let extra = format!(
            "{{\"pad\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}},{}",
            &valid[1..]
        );
        let padded: Value = serde_json::from_str(&extra).unwrap();
        assert_eq!(
            check_header(&padded, PREFIX, 2, 64).err(),
            Some(Error::BadTable)
        );
        // head_offsets [3000, 3128) runs into head_bias [0, 3072): two
        // payloads would share bytes.
        let overlap = header_json(
            &meta,
            &Tensors {
                head_offsets: "{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[3000,3128]}",
                ..Default::default()
            },
            PREFIX,
        );
        let doubled: Value = serde_json::from_str(&overlap).unwrap();
        assert_eq!(
            check_header(&doubled, PREFIX, 2, 64).err(),
            Some(Error::BadTable)
        );
    }

    fn pack_i64(out: &mut [u8], values: impl Iterator<Item = u64>) {
        for (i, value) in values.enumerate() {
            out[8 * i..8 * i + 8].copy_from_slice(&value.to_le_bytes());
        }
    }

    /// Upstream: `engram_trellis_test.zig:387` "the small tensors must name
    /// the released layer's offsets, primes and multipliers".
    #[test]
    fn the_small_tensors_must_name_the_released_layers_offsets_primes_and_multipliers() {
        let hash = fixture_hash();
        let mut offsets = [0u8; COLUMNS * 8];
        let mut vocab = [0u8; COLUMNS * 8];
        let mut multipliers = [0u8; ORDER * 8];
        pack_i64(&mut offsets, hash.offsets.iter().map(|&v| u64::from(v)));
        pack_i64(&mut vocab, hash.primes.iter().map(|&v| u64::from(v)));
        pack_i64(&mut multipliers, hash.multipliers.iter().copied());
        check_small(&offsets, &vocab, &multipliers, &hash).unwrap();
        offsets[8] ^= 1;
        assert_eq!(
            check_small(&offsets, &vocab, &multipliers, &hash).err(),
            Some(Error::MetadataMismatch)
        );
        offsets[8] ^= 1;
        vocab[8 * 5 + 3] ^= 1;
        assert_eq!(
            check_small(&offsets, &vocab, &multipliers, &hash).err(),
            Some(Error::MetadataMismatch)
        );
        vocab[8 * 5 + 3] ^= 1;
        multipliers[8] ^= 1;
        assert_eq!(
            check_small(&offsets, &vocab, &multipliers, &hash).err(),
            Some(Error::MetadataMismatch)
        );
        multipliers[8] ^= 1;
        assert_eq!(
            check_small(&offsets[0..16], &vocab, &multipliers, &hash).err(),
            Some(Error::BadTable)
        );
    }

    /// A synthetic sidecar's bytes and the file offset its trellis payload
    /// starts at (upstream `engram_trellis_test.zig:537`).
    struct Image {
        bytes: Vec<u8>,
        payload: u64,
    }

    /// A synthetic sidecar image; `trellis_first` lists the row payload
    /// before the four small tensors.
    fn sidecar_image(
        bias: &[[u16; WIDTH]; COLUMNS],
        hash: &Layer,
        rows: usize,
        target_name: &str,
        trellis_first: bool,
    ) -> Image {
        let count = rows.to_string();
        let meta = meta_json(&Meta {
            rows: &count,
            target_name,
            ..Default::default()
        });
        let rows_bytes = rows * ROW_BYTES;
        let small_lo: usize = if trellis_first { rows_bytes } else { 0 };
        let trellis_lo: usize = if trellis_first { 0 } else { 3352 };
        let bias_entry = format!(
            "{{\"dtype\":\"F16\",\"shape\":[16,96],\"data_offsets\":[{small_lo},{}]}}",
            small_lo + 3072
        );
        let offsets_entry = format!(
            "{{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[{},{}]}}",
            small_lo + 3072,
            small_lo + 3200
        );
        let vocab_entry = format!(
            "{{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[{},{}]}}",
            small_lo + 3200,
            small_lo + 3328
        );
        let mult_entry = format!(
            "{{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[{},{}]}}",
            small_lo + 3328,
            small_lo + 3352
        );
        let entry = format!(
            "{{\"dtype\":\"I16\",\"shape\":[{rows},31],\"data_offsets\":[{trellis_lo},{}]}}",
            trellis_lo + rows_bytes
        );
        let tensors = Tensors {
            head_bias: &bias_entry,
            head_offsets: &offsets_entry,
            head_vocab_sizes: &vocab_entry,
            layer_multipliers: &mult_entry,
            trellis: &entry,
        };
        let json = header_json(&meta, &tensors, PREFIX);
        let header_end = 8 + json.len();
        let mut bytes = vec![0u8; header_end + 3352 + rows_bytes];
        bytes[0..8].copy_from_slice(&(json.len() as u64).to_le_bytes());
        bytes[8..header_end].copy_from_slice(json.as_bytes());
        let mut at = header_end + small_lo;
        for head in bias {
            for &value in head {
                bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
                at += 2;
            }
        }
        let base = header_end + small_lo;
        pack_i64(
            &mut bytes[base + 3072..base + 3200],
            hash.offsets.iter().map(|&v| u64::from(v)),
        );
        pack_i64(
            &mut bytes[base + 3200..base + 3328],
            hash.primes.iter().map(|&v| u64::from(v)),
        );
        pack_i64(
            &mut bytes[base + 3328..base + 3352],
            hash.multipliers.iter().copied(),
        );
        for r in 0..rows {
            let mut sym = [0u16; WIDTH];
            for (i, value) in sym.iter_mut().enumerate() {
                *value = ((r * 11 + i * 3) % 32) as u16;
            }
            let raw = encode_row(reference_f16_bits((r + 1) as f64 * 0.0625), &sym);
            let at = header_end + trellis_lo + r * ROW_BYTES;
            bytes[at..at + ROW_BYTES].copy_from_slice(&raw);
        }
        Image {
            bytes,
            payload: (header_end + trellis_lo) as u64,
        }
    }

    /// Upstream: `engram_trellis_test.zig:408` "openDirect reads a real
    /// sidecar image through O_DIRECT".
    ///
    /// Skipped precisely: the upstream test writes a temporary file and calls
    /// `openat(..., O_DIRECT)`/`fcntl(F_SETFL, O_DIRECT)` on Linux. The pure
    /// metadata validation half is covered by
    /// `metadata_validation_never_requests_a_trellis_row_for_either_target`
    /// and the pure `Table` wrapper/gather by the port-added test below.
    #[test]
    fn a_table_gathers_decoded_rows_from_an_injected_geometry() {
        let rows = 32usize;
        let bias = fixture_bias();
        let hash = fixture_hash();
        let image = sidecar_image(&bias, &hash, rows, "fp8_e4m3_row_round_trip", false);
        let mock = Mock::new(image.bytes.clone());
        let map = fixture_map();
        let table = Table {
            geometry: geometry(&image.bytes, image.payload, rows as u64, &mock),
            map,
            hash,
            head_bias: bias,
        };
        assert_eq!(table.elements_per_token(), COLUMNS * WIDTH);
        assert_eq!(table.head_bias, bias);
        let windows = [[0, 0, 0], [2, 1, 3]];
        let out = table.gather(&windows).unwrap();
        check_output(
            &image.bytes,
            image.payload,
            &map,
            &hash,
            &bias,
            &windows,
            &out,
        );
    }

    /// Upstream: `engram_trellis_test.zig:454` "the CUDA loader refuses a
    /// validated trellis sidecar before any row payload".
    ///
    /// Skipped: it drives `cuda_model_load.refuseTrellisSidecar` over a
    /// temporary Linux file, and the CUDA loader is outside this port's
    /// host-testable modules; `read_metadata`'s foreign-target refusal before
    /// any payload is pinned by the next test.
    #[test]
    fn metadata_validation_never_requests_a_trellis_row_for_either_target() {
        let rows = 32usize;
        let bias = fixture_bias();
        let hash = fixture_hash();
        for trellis_first in [false, true] {
            for (target, want) in [
                ("fp8_e4m3_row_round_trip", None),
                ("stored", Some(Error::UnsupportedTarget)),
            ] {
                let image = sidecar_image(&bias, &hash, rows, target, trellis_first);
                assert_ne!(image.payload % ALIGNMENT as u64, 0);
                let rows_end = image.payload + (rows * ROW_BYTES) as u64;
                let rec = Recorder {
                    bytes: &image.bytes,
                    calls: RefCell::new(Vec::new()),
                };
                let r = Reader {
                    fd: -1,
                    size: image.bytes.len() as u64,
                    read: &rec,
                };
                if let Some(code) = want {
                    assert_eq!(
                        read_metadata(r, PREFIX, 2, rows, fixture_map(), hash).err(),
                        Some(code)
                    );
                } else {
                    let meta = read_metadata(r, PREFIX, 2, rows, fixture_map(), hash).unwrap();
                    assert_eq!(meta.data_start, image.payload);
                    assert_eq!(meta.count, rows as u64);
                    assert_eq!(meta.head_bias, bias);
                }
                let calls = rec.calls.borrow();
                assert!(!calls.is_empty());
                // A foreign target reads only the length and header; the
                // recognized one adds the four exact small tensors.
                assert_eq!(
                    calls.len(),
                    if want.is_none() { 6 } else { 2 },
                    "target {target} trellis_first {trellis_first}"
                );
                for call in calls.iter() {
                    let end = call.off + call.len as u64;
                    assert!(end <= image.payload || call.off >= rows_end);
                }
            }
        }
    }

    /// A callback that records every requested range and serves the fixture
    /// bytes at that exact position (upstream `engram_trellis_test.zig:482`).
    struct Recorder<'a> {
        bytes: &'a [u8],
        calls: RefCell<Vec<Call>>,
    }

    impl Pread for Recorder<'_> {
        fn pread(&self, _: i32, buf: &mut [u8], off: i64) -> isize {
            let at = off as u64;
            {
                let mut calls = self.calls.borrow_mut();
                if calls.len() < 64 {
                    calls.push(Call {
                        off: at,
                        len: buf.len(),
                    });
                }
            }
            if at >= self.bytes.len() as u64 {
                return 0;
            }
            let want = buf.len().min(self.bytes.len() - at as usize);
            buf[..want].copy_from_slice(&self.bytes[at as usize..][..want]);
            want as isize
        }
    }
}
