//! Local BF16 Engram reader: 192-byte safetensors rows, aligned O_DIRECT
//! extents, no fallback or decode.
//!
//! Port of `zig/src/families/hy4_flash/bf16_rows.zig` (333 lines) and its
//! host fixture `bf16_rows_test.zig` (314 lines). The planning and execution
//! are pure; the OS half (`openDirect`'s `openat`/`statx`/O_DIRECT `pread`,
//! `Prefetch`'s concurrent I/O and `Table.close`) is not ported. A safe
//! [`Pread`] trait stands in for the positioned read, and the safetensors
//! header validation is [`validate_image`], a pure function over the image
//! bytes.

use crate::engram::{COLUMNS, Layer, ORDER, TokenMap};

/// Logical block size an O_DIRECT read must align its offset, length and
/// buffer to.
pub const ALIGNMENT: usize = 4096;
/// One embedding row: 96 BF16 values, as safetensors lays them out.
pub const ROW_BYTES: usize = 192;
pub const WIDTH: usize = ROW_BYTES / 2;
/// A header larger than this is refused before allocating memory for it.
pub const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;

const EINTR: isize = 4;

/// A positioned read with a caller context; fixtures inject a recording one.
/// A byte count, 0 on EOF, or a negative errno (`-EINVAL`) on refusal.
pub trait Pread {
    fn pread(&self, fd: i32, buf: &mut [u8], off: i64) -> isize;
}

/// The reader's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTable,      // geometry, safetensors header or row width is not the BF16 table
    MissingTensor, // the named tensor is not in the safetensors header
    OpenFailed,    // O_DIRECT open refused (never a buffered retry)
    StatFailed,
    ReadFailed,       // pread failed, including O_DIRECT EINVAL (never a buffered retry)
    ShortRow,         // a selected row extends past end of file (truncated data)
    BadOutput,        // caller's output has the wrong length
    RowCountMismatch, // the table's rows are not the count the config implies for this layer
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
        })
    }
}

impl std::error::Error for Error {}

/// File geometry a plan builds against; `data_start` (row 0) may be unaligned,
/// extents are not (upstream `bf16_rows.zig:30  pub const Geometry`).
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
    /// (upstream `bf16_rows.zig:39  pub fn rowOffset`).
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
/// `at` (upstream `bf16_rows.zig:50  pub const Extent`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent {
    pub off: u64,
    pub len: usize,
    pub at: usize,
    pub first: usize,
    pub count: usize,
}

/// A reusable read plan for one batch of windows: build once, execute as
/// often as needed (upstream `bf16_rows.zig:60  pub const Plan`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Selected table row for each output, in token/head order.
    pub rows: Vec<u32>,
    /// Arena byte offset of each output's 192 bytes, in token/head order.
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
/// deterministic (upstream `bf16_rows.zig:82  pub fn buildPlan`).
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
/// short reads are accepted (upstream `bf16_rows.zig:143  fn readExtent`).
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

fn read_rows(
    g: Geometry<'_>,
    plan: &Plan,
    output: &mut [u16],
    arena: &mut AlignedArena,
) -> Result<(), Error> {
    for e in &plan.ext {
        let buf = arena.slice_mut(e.at, e.len);
        read_extent(g, buf, e.off, e.len)?;
    }
    // Little-endian rows: each pair of bytes is one BF16 bit pattern.
    for (i, &src) in plan.at.iter().enumerate() {
        let raw = arena.slice(src, ROW_BYTES);
        let dst = &mut output[i * WIDTH..(i + 1) * WIDTH];
        for (k, value) in dst.iter_mut().enumerate() {
            *value = u16::from_le_bytes([raw[2 * k], raw[2 * k + 1]]);
        }
    }
    Ok(())
}

/// Execute `plan` into raw BF16 words `[token][head][width]`, in that order,
/// as an owned output (upstream `bf16_rows.zig:166  pub fn execute`).
///
/// # Errors
/// [`Error::BadTable`] for an output count that does not fit, and
/// [`Error::ReadFailed`] / [`Error::ShortRow`] from the reads.
pub fn execute(g: Geometry<'_>, plan: &Plan) -> Result<Vec<u16>, Error> {
    let len = plan.rows.len().checked_mul(WIDTH).ok_or(Error::BadTable)?;
    let mut output = vec![0u16; len];
    execute_into(g, plan, &mut output)?;
    Ok(output)
}

/// Execute `plan` into a caller-supplied BF16 slice, refusing a wrong length
/// with [`Error::BadOutput`].
///
/// # Errors
/// [`Error::BadOutput`] when `output.len() != plan.rows.len() * width`, plus
/// the read errors of [`execute`].
pub fn execute_into(g: Geometry<'_>, plan: &Plan, output: &mut [u16]) -> Result<(), Error> {
    let want = plan.rows.len().checked_mul(WIDTH).ok_or(Error::BadOutput)?;
    if output.len() != want {
        return Err(Error::BadOutput);
    }
    if plan.rows.is_empty() {
        return Ok(());
    }
    let mut arena = AlignedArena::new(plan.arena_len);
    read_rows(g, plan, output, &mut arena)
}

/// Batch read: hash the windows, plan once, then gather their 192-byte rows
/// (upstream `bf16_rows.zig:232  pub fn gatherRows`).
///
/// # Errors
/// The planning and read errors of [`build_plan`] and [`execute`].
pub fn gather_rows(
    g: Geometry<'_>,
    map: &TokenMap<'_>,
    hash: &Layer,
    windows: &[[u32; ORDER]],
) -> Result<Vec<u16>, Error> {
    let plan = build_plan(g, map, hash, windows)?;
    execute(g, &plan)
}

pub fn token_elements() -> usize {
    COLUMNS * WIDTH
}

/// Production wrapper: geometry plus the released vocabulary map and layer
/// hash (upstream `bf16_rows.zig:243  pub const Table`). The OS descriptor
/// (`openDirect`, `close`) is not owned here; a [`Geometry`] with an injected
/// [`Pread`] supplies the rows.
#[derive(Clone, Copy)]
pub struct Table<'a, 'b> {
    pub geometry: Geometry<'a>,
    pub map: TokenMap<'b>,
    pub hash: Layer,
}

impl Table<'_, '_> {
    /// Hash and gather `windows` into token/head order.
    ///
    /// # Errors
    /// The planning and read errors of [`gather_rows`].
    pub fn gather(&self, windows: &[[u32; ORDER]]) -> Result<Vec<u16>, Error> {
        gather_rows(self.geometry, &self.map, &self.hash, windows)
    }

    pub fn elements_per_token(&self) -> usize {
        token_elements()
    }

    /// No descriptor is owned by the pure port (upstream closes `geometry.fd`).
    pub fn close(self) {}
}

/// A safetensors table validated from the whole image, the pure half of
/// upstream `openDirect` (`bf16_rows.zig:265`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedTable {
    pub data_start: u64,
    pub count: u64,
}

/// Validate a one-tensor BF16 safetensors image's header and payload bounds
/// exactly as `openDirect` does after its aligned reads; `expected_rows` is
/// the count the config implies for this layer.
///
/// # Errors
/// [`Error::BadTable`] for a malformed header, negative offsets, wrong shape
/// or dtype, header overflow or a truncated payload; [`Error::MissingTensor`]
/// for a missing named tensor; [`Error::RowCountMismatch`] for a table whose
/// row count is not `expected_rows`.
pub fn validate_image(
    bytes: &[u8],
    tensor: &str,
    expected_rows: usize,
) -> Result<ValidatedTable, Error> {
    let size = bytes.len() as u64;
    if size < 8 {
        return Err(Error::BadTable);
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().expect("eight bytes"));
    if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > size - 8 {
        return Err(Error::BadTable);
    }
    let header_end = 8u64.checked_add(header_len).ok_or(Error::BadTable)?;
    let json_len = usize::try_from(header_len).map_err(|_| Error::BadTable)?;
    let json = bytes.get(8..8 + json_len).ok_or(Error::BadTable)?;

    let parsed: serde_json::Value = serde_json::from_slice(json).map_err(|_| Error::BadTable)?;
    let root = parsed.as_object().ok_or(Error::BadTable)?;
    let entry = root.get(tensor).ok_or(Error::MissingTensor)?;
    let entry = entry.as_object().ok_or(Error::BadTable)?;
    let dtype = entry.get("dtype").ok_or(Error::BadTable)?;
    if dtype.as_str() != Some("BF16") {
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
        return Err(Error::BadTable); // no negative offsets
    }
    let lo = begin as u64;
    let hi = last as u64;
    if hi < lo {
        return Err(Error::BadTable);
    }
    let span = hi - lo;
    if span == 0 || span % ROW_BYTES as u64 != 0 {
        return Err(Error::BadTable);
    }
    let count = span / ROW_BYTES as u64;

    // Shape and byte range must describe [count, width] BF16 and fit the
    // reported size.
    let shape = entry.get("shape").ok_or(Error::BadTable)?;
    let shape = shape.as_array().ok_or(Error::BadTable)?;
    if shape.len() != 2 {
        return Err(Error::BadTable);
    }
    let mut dims = [0i64; 2];
    for (dim, value) in dims.iter_mut().zip(shape) {
        let n = value.as_i64().ok_or(Error::BadTable)?;
        if n < 0 {
            return Err(Error::BadTable);
        }
        *dim = n;
    }
    if count > i64::MAX as u64 {
        return Err(Error::BadTable);
    }
    if dims[0] != count as i64 || dims[1] != WIDTH as i64 {
        return Err(Error::BadTable);
    }
    let expected = count.checked_mul(ROW_BYTES as u64).ok_or(Error::BadTable)?;
    if expected != span {
        return Err(Error::BadTable);
    }

    let data_start = header_end.checked_add(lo).ok_or(Error::BadTable)?;
    let payload_end = data_start.checked_add(span).ok_or(Error::BadTable)?;
    if payload_end > size || count > u32::MAX as u64 {
        return Err(Error::BadTable);
    }
    if count != expected_rows as u64 {
        return Err(Error::RowCountMismatch);
    }
    Ok(ValidatedTable { data_start, count })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    const LOOKUP: [u8; 16] = [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0];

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

    /// Upstream: `bf16_rows.zig:309` "a plan's extents are aligned and cover
    /// every selected 192-byte row".
    #[test]
    fn a_plans_extents_are_aligned_and_cover_every_selected_192_byte_row() {
        struct NoRead;
        impl Pread for NoRead {
            fn pread(&self, _: i32, _: &mut [u8], _: i64) -> isize {
                unreachable!("planning never reads")
            }
        }
        static NO_READ: NoRead = NoRead;
        let g = Geometry {
            fd: -1,
            size: 1 << 20,
            data_start: 4096 - 100,
            count: 1000,
            read: &NO_READ,
        };
        let map = fixture_map();
        let hash = fixture_hash();
        let plan = build_plan(g, &map, &hash, &[[1, 2, 3], [3, 2, 1]]).unwrap();
        assert_eq!(plan.rows.len(), 2 * COLUMNS);
        for e in &plan.ext {
            assert_eq!(e.off % ALIGNMENT as u64, 0);
            assert_eq!(e.len % ALIGNMENT, 0);
            assert_eq!(e.at % ALIGNMENT, 0);
            assert!(e.len > 0);
        }
        for (&row, &src) in plan.rows.iter().zip(&plan.at) {
            let mut found = false;
            for e in &plan.ext {
                let off = g.data_start + u64::from(row) * ROW_BYTES as u64;
                if off >= e.off
                    && off + ROW_BYTES as u64 <= e.off + e.len as u64
                    && src == e.at + (off - e.off) as usize
                {
                    found = true;
                }
            }
            assert!(found);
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

        fn call(&self, i: usize) -> Call {
            self.calls.borrow()[i]
        }

        fn calls(&self) -> Vec<Call> {
            self.calls.borrow().clone()
        }
    }

    impl Pread for Mock {
        fn pread(&self, _: i32, buf: &mut [u8], off: i64) -> isize {
            let o = off as u64;
            if o % ALIGNMENT as u64 != 0
                || buf.len() % ALIGNMENT != 0
                || (buf.as_ptr() as usize) % ALIGNMENT != 0
            {
                self.misaligned.set(true);
            }
            {
                let mut calls = self.calls.borrow_mut();
                if calls.len() < 64 {
                    calls.push(Call {
                        off: o,
                        len: buf.len(),
                    });
                }
            }
            if self.refuse {
                return -22; // -EINVAL
            }
            if o >= self.bytes.len() as u64 {
                return 0;
            }
            let want = buf.len().min(self.bytes.len() - o as usize);
            buf[..want].copy_from_slice(&self.bytes[o as usize..][..want]);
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

    /// Each row stores its index in its first two bytes and a per-row pattern
    /// after.
    fn synth(size: usize, data_start: u64, count: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; size];
        for r in 0..count {
            let off = (data_start + r * ROW_BYTES as u64) as usize;
            if off + ROW_BYTES > size {
                break;
            }
            for k in 0..ROW_BYTES {
                bytes[off + k] = (r.wrapping_mul(31).wrapping_add(k as u64) % 251) as u8;
            }
            bytes[off..off + 2].copy_from_slice(&(r as u16).to_le_bytes());
        }
        bytes
    }

    fn check_output(
        bytes: &[u8],
        data_start: u64,
        map: &TokenMap<'_>,
        hash: &Layer,
        windows: &[[u32; ORDER]],
        out: &[u16],
    ) {
        for (t, window) in windows.iter().enumerate() {
            for (head, row) in hash.hash(map, *window).into_iter().enumerate() {
                let at = (data_start + u64::from(row) * ROW_BYTES as u64) as usize;
                for k in 0..WIDTH {
                    let want = u16::from_le_bytes([bytes[at + 2 * k], bytes[at + 2 * k + 1]]);
                    assert_eq!(
                        want,
                        out[(t * COLUMNS + head) * WIDTH + k],
                        "token {t} head {head} value {k}"
                    );
                }
            }
        }
    }

    /// Upstream: `bf16_rows_test.zig:76` "a row that crosses a 4 KiB boundary
    /// is read in aligned extents and lands in token/head order".
    #[test]
    fn a_row_that_crosses_a_4_kib_boundary_is_read_in_aligned_extents_and_lands_in_token_head_order()
     {
        let data_start = ALIGNMENT as u64 - 100; // row 0 spans [3996, 4188)
        let count = 32u64;
        let bytes = synth(3 * ALIGNMENT, data_start, count);
        let mock = Mock::new(bytes.clone());
        let g = geometry(&bytes, data_start, count, &mock);
        let windows = [[0, 0, 0], [2, 1, 3], [3, 2, 1]];
        let map = fixture_map();
        let hash = fixture_hash();
        let out = gather_rows(g, &map, &hash, &windows).unwrap();
        assert!(!mock.misaligned.get());
        assert!(mock.n() > 0);
        let crossed = (0..mock.n()).any(|i| mock.call(i).len > ALIGNMENT);
        assert!(crossed); // evidence the boundary was spanned, not skipped
        check_output(&bytes, data_start, &map, &hash, &windows, &out);
    }

    /// Upstream: `bf16_rows_test.zig:98` "a tail row ending exactly at EOF is
    /// read from a short final block without a fallback".
    #[test]
    fn a_tail_row_ending_exactly_at_eof_is_read_from_a_short_final_block_without_a_fallback() {
        let data_start = 8u64; // unaligned, as a safetensors payload usually is
        let count = 5u64;
        let size = (data_start + count * ROW_BYTES as u64) as usize; // 968, inside one block
        let bytes = synth(size, data_start, count);
        let mock = Mock::new(bytes.clone());
        let g = geometry(&bytes, data_start, count, &mock);
        let windows = [[0, 0, 0]]; // selects rows 0..15, all present (0..4 used)
        let map = fixture_map();
        let mut hash = fixture_hash();
        hash.offsets = [0; COLUMNS]; // limit the fixture hash's rows to the five the file holds
        let out = gather_rows(g, &map, &hash, &windows).unwrap();
        assert!(!mock.misaligned.get());
        assert_eq!(mock.n(), 1);
        assert_eq!(mock.call(0).off, 0);
        assert_eq!(mock.call(0).len, ALIGNMENT);
        check_output(&bytes, data_start, &map, &hash, &windows, &out);
    }

    /// Upstream: `bf16_rows_test.zig:122` "a truncated row past EOF is refused
    /// before any read".
    #[test]
    fn a_truncated_row_past_eof_is_refused_before_any_read() {
        let data_start = 8u64;
        let count = 5u64;
        let size = (data_start + count * ROW_BYTES as u64 - 50) as usize; // last row cut short
        let bytes = synth(size, data_start, count);
        let mock = Mock::new(bytes.clone());
        let g = geometry(&bytes, data_start, count, &mock);
        let windows = [[0, 0, 0]];
        let map = fixture_map();
        let hash = fixture_hash();
        assert_eq!(
            gather_rows(g, &map, &hash, &windows).err(),
            Some(Error::ShortRow)
        );
        assert_eq!(mock.n(), 0); // refused in planning, not after I/O
    }

    /// Upstream: `bf16_rows_test.zig:138` "one plan executes byte-identical
    /// reads twice, and rebuilds byte-identically".
    #[test]
    fn one_plan_executes_byte_identical_reads_twice_and_rebuilds_byte_identically() {
        let data_start = ALIGNMENT as u64 - 64;
        let count = 32u64;
        let bytes = synth(4 * ALIGNMENT, data_start, count);
        let windows = [[1, 2, 3], [3, 1, 2]];
        let map = fixture_map();
        let hash = fixture_hash();

        let plan_mock = Mock::new(bytes.clone());
        let rebuild_mock = Mock::new(bytes.clone());
        let plan = build_plan(
            geometry(&bytes, data_start, count, &plan_mock),
            &map,
            &hash,
            &windows,
        )
        .unwrap();
        let rebuilt = build_plan(
            geometry(&bytes, data_start, count, &rebuild_mock),
            &map,
            &hash,
            &windows,
        )
        .unwrap();
        assert_eq!(plan.rows, rebuilt.rows);
        assert_eq!(plan.at, rebuilt.at);
        assert_eq!(plan.arena_len, rebuilt.arena_len);
        assert_eq!(plan.ext.len(), rebuilt.ext.len());
        for (x, y) in plan.ext.iter().zip(&rebuilt.ext) {
            assert_eq!(x.off, y.off);
            assert_eq!(x.len, y.len);
            assert_eq!(x.at, y.at);
        }

        let m1 = Mock::new(bytes.clone());
        let m2 = Mock::new(bytes.clone());
        let o1 = execute(geometry(&bytes, data_start, count, &m1), &plan).unwrap();
        let o2 = execute(geometry(&bytes, data_start, count, &m2), &plan).unwrap();
        assert_eq!(o1, o2);
        assert_eq!(m1.n(), m2.n());
        assert_eq!(m1.calls(), m2.calls());
        assert!(!m1.misaligned.get() && !m2.misaligned.get());
    }

    /// Upstream: `bf16_rows_test.zig:178` "an O_DIRECT read refusal is a hard
    /// error, never a buffered retry".
    #[test]
    fn an_o_direct_read_refusal_is_a_hard_error_never_a_buffered_retry() {
        let bytes = synth(2 * ALIGNMENT, 0, 32);
        let mock = Mock::refusing(bytes.clone());
        let g = geometry(&bytes, 0, 32, &mock);
        let windows = [[0, 0, 0]];
        let map = fixture_map();
        let hash = fixture_hash();
        assert_eq!(
            gather_rows(g, &map, &hash, &windows).err(),
            Some(Error::ReadFailed)
        );
        assert!(mock.n() >= 1); // the read was attempted; no fallback path exists
    }

    /// Build a one-tensor BF16 safetensors image; `pad` pushes the header past
    /// one block.
    fn safetensors_image(count: u64, pad: usize) -> (Vec<u8>, usize) {
        let data_len = (count * ROW_BYTES as u64) as usize;
        let mut header = format!(
            "{{\"emb\":{{\"dtype\":\"BF16\",\"shape\":[{count},96],\"data_offsets\":[0,{data_len}]}}"
        );
        if pad > 0 {
            header.push_str(
                ",\"pad\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,0],\"note\":\"",
            );
            header.push_str(&"x".repeat(pad));
            header.push_str("\"}");
        }
        header.push('}');
        let header_end = 8 + header.len();
        let mut file = vec![0u8; header_end + data_len];
        file[0..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        file[8..header_end].copy_from_slice(header.as_bytes());
        for r in 0..count {
            let off = header_end + r as usize * ROW_BYTES;
            for k in 0..ROW_BYTES {
                file[off + k] = (r.wrapping_mul(31).wrapping_add(k as u64) % 251) as u8;
            }
            file[off..off + 2].copy_from_slice(&(r as u16).to_le_bytes());
        }
        (file, header_end)
    }

    fn raw_image(json: &str, data_len: usize) -> Vec<u8> {
        let header_end = 8 + json.len();
        let mut file = vec![0u8; header_end + data_len];
        file[0..8].copy_from_slice(&(json.len() as u64).to_le_bytes());
        file[8..header_end].copy_from_slice(json.as_bytes());
        file
    }

    /// Upstream: `bf16_rows_test.zig:217` "openDirect reads a real safetensors
    /// table through O_DIRECT (small and multi-block header)".
    ///
    /// Skipped precisely: the upstream test writes a temporary file and calls
    /// `openat(..., O_DIRECT)` plus `statx`, which are OS-bound; the pure
    /// header/payload validation it performs is covered by the two
    /// `validate_image` tests below, including the small and 6000-padded
    /// headers.
    #[test]
    fn safetensors_validation_accepts_small_and_multi_block_headers() {
        for pad in [0usize, 6000] {
            let (bytes, header_end) = safetensors_image(32, pad);
            let table = validate_image(&bytes, "emb", 32).unwrap();
            assert_eq!(table.data_start, header_end as u64);
            assert_eq!(table.count, 32);
        }
    }

    /// Upstream: `bf16_rows_test.zig:272` "openDirect refuses negative
    /// offsets, wrong shape, header overflow and truncated payload".
    #[test]
    fn open_direct_refuses_negative_offsets_wrong_shape_header_overflow_and_truncated_payload() {
        let cases = [
            "{\"emb\":{\"dtype\":\"BF16\",\"shape\":[1,96],\"data_offsets\":[-1,191]}}",
            "{\"emb\":{\"dtype\":\"BF16\",\"shape\":[1,96],\"data_offsets\":[0,-192]}}",
            "{\"emb\":{\"dtype\":\"BF16\",\"shape\":[1,95],\"data_offsets\":[0,192]}}",
            "{\"emb\":{\"dtype\":\"BF16\",\"shape\":[1,96],\"data_offsets\":[0,384]}}",
            "{\"emb\":{\"dtype\":\"BF16\",\"shape\":[2,96],\"data_offsets\":[0,384]}}",
        ];
        for (i, json) in cases.iter().enumerate() {
            let bytes = raw_image(json, if i == 4 { 192 } else { 384 });
            assert_eq!(
                validate_image(&bytes, "emb", 1).err(),
                Some(Error::BadTable),
                "case {i}"
            );
        }
        // A header length larger than the file (and one past the configured bound).
        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&(1u64 << 20).to_le_bytes());
        assert_eq!(
            validate_image(&prefix, "emb", 1).err(),
            Some(Error::BadTable)
        );
    }

    /// Upstream: `bf16_rows_test.zig:292` "openDirect refuses a table whose
    /// row count is not the config's for that layer". Released tables hold
    /// 164,994,380 / 164,999,008 / 165,004,086 / 165,008,942 rows, so a wrong
    /// shard stays in range.
    #[test]
    fn open_direct_refuses_a_table_whose_row_count_is_not_the_configs_for_that_layer() {
        let (image, _) = safetensors_image(32, 0);
        assert_eq!(validate_image(&image, "emb", 32).map(|t| t.count), Ok(32));
        for wrong in [31usize, 33] {
            assert_eq!(
                validate_image(&image, "emb", wrong).err(),
                Some(Error::RowCountMismatch)
            );
        }
    }

    /// Port-added: the remaining `openDirect` validation refusals
    /// (bf16_rows.zig:274-299): a missing tensor name and a non-BF16 dtype.
    #[test]
    fn open_direct_refuses_a_missing_tensor_and_a_foreign_dtype() {
        let (image, _) = safetensors_image(32, 0);
        assert_eq!(
            validate_image(&image, "other", 32).err(),
            Some(Error::MissingTensor)
        );
        let json = "{\"emb\":{\"dtype\":\"F16\",\"shape\":[1,96],\"data_offsets\":[0,192]}}";
        let bytes = raw_image(json, 192);
        assert_eq!(
            validate_image(&bytes, "emb", 1).err(),
            Some(Error::BadTable)
        );
    }

    /// Port-added: `execute_into` refuses a caller output of the wrong length
    /// with `BadOutput` (upstream `bf16_rows.zig:167`).
    #[test]
    fn execute_into_refuses_a_wrong_length_output() {
        let data_start = 8u64;
        let count = 32u64;
        let bytes = synth(4 * ALIGNMENT, data_start, count);
        let mock = Mock::new(bytes.clone());
        let g = geometry(&bytes, data_start, count, &mock);
        let map = fixture_map();
        let hash = fixture_hash();
        let windows = [[1, 2, 3]];
        let plan = build_plan(g, &map, &hash, &windows).unwrap();
        let mut out = vec![0u16; COLUMNS * WIDTH];
        assert_eq!(
            execute_into(g, &plan, &mut out[1..]).err(),
            Some(Error::BadOutput)
        );
        assert_eq!(mock.n(), 0);
        execute_into(g, &plan, &mut out).unwrap();
        assert!(mock.n() > 0);
    }
}
