//! GLM-OCR HIP text/ops validation before every shared forward or kernel launch.
//!
//! Ports the pure host bounds of:
//! - `hip_text.zig:26  Cache` admission/copy-prefix checks, `truncate`,
//!   `hip_text.zig:125  Graph.layout`/`memoryBytes`, `Graph.validate` segments,
//!   `Graph.logitsRows` row bounds and `inverseFrequencies`;
//! - `hip_ops.zig` `region`/`disjoint`/`pointwise` and every operator's argument
//!   refusal before `hip.launch.launch`.
//!
//! The HIP stream buffers, copies and kernel launches stay excluded.

use crate::config as c;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    GlmOcrCacheDoesNotFit,
    GlmOcrTextDoesNotFit,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Invalid => "Invalid",
            Error::GlmOcrCacheDoesNotFit => "GlmOcrCacheDoesNotFit",
            Error::GlmOcrTextDoesNotFit => "GlmOcrTextDoesNotFit",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

// ===== hip_text.zig: Cache =====

/// A HIP stream's identity (upstream `hip.Stream`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    pub runtime: u64,
    pub handle: u64,
}

/// Host view of a HIP KV cache (`hip_text.zig:10  Cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub stream: Stream,
    pub buffer_runtime: u64,
    pub ptr: Option<u64>,
    pub buffer_len: usize,
    pub capacity: usize,
    pub len: usize,
}

impl Cache {
    /// Bytes of one cache of `capacity` positions.
    /// Upstream: `hip_text.zig:15`.
    #[must_use]
    pub fn bytes(capacity: usize) -> usize {
        capacity * c::LAYERS * c::KV * 2 * 2
    }

    /// Upstream: `hip_text.zig:15  Cache.init` before `DeviceBuffer.alloc`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a zero/over-context capacity,
    /// [`Error::GlmOcrCacheDoesNotFit`] when the cache exceeds `budget`.
    pub fn init(stream: Stream, capacity: usize, budget: usize) -> Result<Cache, Error> {
        if capacity == 0 || capacity > c::CONTEXT {
            return Err(Error::Invalid);
        }
        let bytes = Cache::bytes(capacity);
        if bytes > budget {
            return Err(Error::GlmOcrCacheDoesNotFit);
        }
        Ok(Cache {
            stream,
            buffer_runtime: stream.runtime,
            ptr: Some(1),
            buffer_len: bytes,
            capacity,
            len: 0,
        })
    }

    /// Upstream: `hip_text.zig:29  Cache.truncate`.
    ///
    /// # Errors
    /// [`Error::Invalid`] when `len` grows past the committed length.
    pub fn truncate(&mut self, len: usize) -> Result<(), Error> {
        if len > self.len {
            return Err(Error::Invalid);
        }
        self.len = len;
        Ok(())
    }

    /// Upstream: `hip_text.zig:63  Cache.admitted`.
    #[must_use]
    pub fn admitted(&self, stream: Stream) -> bool {
        if self.capacity == 0
            || self.capacity > c::CONTEXT
            || self.len > self.capacity
            || self.ptr.is_none()
            || self.buffer_len != self.capacity * c::LAYERS * c::KV * 4
            || self.buffer_runtime != stream.runtime
            || self.stream.runtime != stream.runtime
            || self.stream.handle != stream.handle
        {
            return false;
        }
        self.ptr
            .and_then(|p| p.checked_add(self.buffer_len as u64))
            .is_some()
    }

    /// The span checks of `Cache.copyPrefix` (`hip_text.zig:35`) and its resulting
    /// committed length; the device copy itself is excluded.
    ///
    /// # Errors
    /// [`Error::Invalid`] for an unadmitted cache, a span past either length or
    /// capacity, a stream mismatch, or a distinct cache sharing the buffer.
    pub fn copy_prefix(&mut self, source: &Cache, len: usize) -> Result<(), Error> {
        if !self.admitted(self.stream)
            || !source.admitted(self.stream)
            || len > source.len
            || len > self.capacity
            || self.stream != source.stream
        {
            return Err(Error::Invalid);
        }
        if self.ptr == source.ptr {
            return Err(Error::Invalid);
        }
        self.len = if len == 0 { 0 } else { len };
        Ok(())
    }

    /// The aliasing `cache.copyPrefix(&cache, len)` branch of upstream
    /// (`hip_text.zig:41`), which a safe Rust method cannot borrow; it only
    /// re-lengths the admitted cache.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the cache is unadmitted or `len` exceeds its
    /// capacity.
    pub fn copy_prefix_self(&mut self, len: usize) -> Result<(), Error> {
        if !self.admitted(self.stream) || len > self.capacity {
            return Err(Error::Invalid);
        }
        self.len = len;
        Ok(())
    }
}

// ===== hip_text.zig: Graph layout and segments =====

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphLayout {
    pub offsets: [usize; 9],
    pub lse: usize,
    pub positions: usize,
    pub inverse: usize,
    pub counter: usize,
    pub logits: usize,
    pub logit_rows: usize,
    pub bytes: usize,
}

/// Upstream: `hip_text.zig:136  fn layout`.
///
/// # Errors
/// [`Error::Invalid`] for a zero or over-context row bound.
pub fn graph_layout(max_rows: usize) -> Result<GraphLayout, Error> {
    if max_rows == 0 || max_rows > c::CONTEXT {
        return Err(Error::Invalid);
    }
    let widths = [
        c::HIDDEN as usize,
        c::HIDDEN as usize,
        c::QUERY,
        c::KV,
        c::KV,
        c::QUERY,
        c::HIDDEN as usize,
        c::FFN * 2,
        c::FFN,
    ];
    let mut offsets = [0usize; 9];
    let mut bytes: usize = 0;
    for (width, offset) in widths.iter().zip(offsets.iter_mut()) {
        *offset = bytes;
        bytes += max_rows * width * 2;
    }
    let lse = bytes;
    bytes += max_rows * c::HEADS * 4;
    let positions = bytes;
    bytes += max_rows * 3 * 4;
    bytes = bytes.next_multiple_of(256);
    let inverse = bytes;
    let counter = bytes + 256;
    let logits = bytes + 512;
    let logit_rows = max_rows.min(32);
    bytes += 512 + logit_rows * c::VOCAB * 2;
    Ok(GraphLayout {
        offsets,
        lse,
        positions,
        inverse,
        counter,
        logits,
        logit_rows,
        bytes,
    })
}

/// Upstream: `hip_text.zig:157  pub fn memoryBytes`.
///
/// # Errors
/// As [`graph_layout`].
pub fn graph_memory_bytes(max_rows: usize) -> Result<usize, Error> {
    graph_layout(max_rows).map(|l| l.bytes)
}

/// Upstream: `hip_text.zig:161  Graph.init`'s budget and row bound before device calls.
///
/// # Errors
/// [`Error::Invalid`] for bad rows, [`Error::GlmOcrTextDoesNotFit`] over budget.
pub fn graph_init(max_rows: usize, budget: usize) -> Result<GraphLayout, Error> {
    let layout = graph_layout(max_rows)?;
    if layout.bytes > budget {
        return Err(Error::GlmOcrTextDoesNotFit);
    }
    Ok(layout)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prompt,
    Decode,
}

/// One shared-forward row segment (`hip_text.zig:245  Segment`).
#[derive(Clone, Copy, Debug)]
pub struct Segment<'a> {
    pub cache: &'a Cache,
    pub embeddings: u64,
    pub positions: u64,
    pub rows: usize,
    pub phase: Phase,
    pub prefix_rows: usize,
}

/// Upstream: `hip_text.zig:367  Graph.validate`, all checks before any copy.
///
/// # Errors
/// [`Error::Invalid`] when a segment's cache, row span, address alignment,
/// overflow, phase or prefix disagrees with the graph.
pub fn validate_segments(
    max_rows: usize,
    stream: Stream,
    segments: &[Segment<'_>],
) -> Result<usize, Error> {
    if segments.is_empty() || segments.len() > 32 {
        return Err(Error::Invalid);
    }
    let mut rows: usize = 0;
    for (i, segment) in segments.iter().enumerate() {
        let cache = segment.cache;
        if rows > max_rows
            || segment.rows == 0
            || segment.rows > max_rows - rows
            || !cache.admitted(stream)
            || segment.prefix_rows >= segment.rows
            || (segment.prefix_rows != 0
                && (segment.phase != Phase::Prompt || segment.prefix_rows != cache.len))
            || segment.rows - segment.prefix_rows > cache.capacity - cache.len
            || segment.embeddings == 0
            || segment.embeddings % 2 != 0
            || segment.positions == 0
            || segment.positions % 4 != 0
        {
            return Err(Error::Invalid);
        }
        if segment
            .embeddings
            .checked_add((segment.rows * (c::HIDDEN as usize) * 2) as u64)
            .is_none()
            || segment
                .positions
                .checked_add((segment.rows * 3 * 4) as u64)
                .is_none()
        {
            return Err(Error::Invalid);
        }
        for previous in &segments[..i] {
            if std::ptr::eq(previous.cache, cache) || previous.cache.ptr == cache.ptr {
                return Err(Error::Invalid);
            }
        }
        rows += segment.rows;
    }
    Ok(rows)
}

/// Upstream: `hip_text.zig:409  Graph.logitsRows`'s row bound.
///
/// # Errors
/// [`Error::Invalid`] when `rows` is zero or past `logit_rows`.
pub fn logits_rows(rows: usize, logit_rows: usize) -> Result<(), Error> {
    if rows == 0 || rows > logit_rows {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// RoPE inverse frequencies (`hip_text.zig:122  pub fn inverseFrequencies`).
#[must_use]
pub fn inverse_frequencies() -> [f32; 64] {
    let mut inverse = [0f32; 64];
    for (i, v) in inverse.iter_mut().enumerate() {
        let power = 10_000f64.powf(i as f64 / 64.0) as f32;
        *v = 1.0 / power;
    }
    inverse
}

// ===== hip_ops.zig: launch argument bounds =====

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    start: u64,
    end: u64,
}

fn product(x: usize, y: usize) -> Result<usize, Error> {
    x.checked_mul(y).ok_or(Error::Invalid)
}

fn region(p: u64, count: usize, size: usize) -> Result<Region, Error> {
    if p == 0 || p % size as u64 != 0 || count == 0 {
        return Err(Error::Invalid);
    }
    let bytes = product(count, size)? as u64;
    Ok(Region {
        start: p,
        end: p.checked_add(bytes).ok_or(Error::Invalid)?,
    })
}

fn disjoint(x: Region, y: Region) -> Result<(), Error> {
    if x.start < y.end && y.start < x.end {
        return Err(Error::Invalid);
    }
    Ok(())
}

fn pointwise(out: u64, inputs: &[u64], count: usize) -> Result<(), Error> {
    let dst = region(out, count, 2)?;
    for &input in inputs {
        let src = region(input, count, 2)?;
        if input != out {
            disjoint(src, dst)?;
        }
    }
    Ok(())
}

/// Upstream: `hip_ops.zig:37  Ops.loadOn`'s device-index refusal.
///
/// # Errors
/// [`Error::Invalid`] for a negative device.
pub fn ops_load_on(device: i32) -> Result<(), Error> {
    if device < 0 {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Upstream: `hip_ops.zig:72  Ops.biasGo` before launch.
///
/// # Errors
/// [`Error::Invalid`] for a zero/over-wide shape, unaligned or zero pointers,
/// overflow, or overlapping bias rows.
pub fn add_bias_check(x: u64, bias: u64, rows: usize, width: usize) -> Result<(), Error> {
    if rows == 0
        || width == 0
        || width > 59392
        || x == 0
        || bias == 0
        || x % 2 != 0
        || bias % 2 != 0
    {
        return Err(Error::Invalid);
    }
    let count = rows.checked_mul(width).ok_or(Error::Invalid)? as u64;
    let bytes = count.checked_mul(2).ok_or(Error::Invalid)?;
    let end = x.checked_add(bytes).ok_or(Error::Invalid)?;
    let bias_end = bias.checked_add(2 * width as u64).ok_or(Error::Invalid)?;
    if x < bias_end && bias < end {
        return Err(Error::Invalid);
    }
    let blocks = count.div_ceil(256);
    if blocks > u64::from(u32::MAX) / 256 {
        return Err(Error::Invalid);
    }
    Ok(())
}

fn flat(count: usize) -> Result<(), Error> {
    if count == 0 || count > u32::MAX as usize - 255 {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Upstream: `hip_ops.zig:93  Ops.castBf16`.
///
/// # Errors
/// [`Error::Invalid`] on unaligned/overlapping/overflowing spans.
pub fn cast_bf16_check(src: u64, dst: u64, count: usize) -> Result<(), Error> {
    disjoint(region(src, count, 4)?, region(dst, count, 2)?)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:98  Ops.add`.
///
/// # Errors
/// [`Error::Invalid`] for a bad count or aliased output.
pub fn add_check(x: u64, y: u64, out: u64, count: usize) -> Result<(), Error> {
    pointwise(out, &[x, y], count)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:104  Ops.siluMul`.
///
/// # Errors
/// [`Error::Invalid`] for a bad count or aliased output.
pub fn silu_mul_check(gate: u64, up: u64, out: u64, count: usize) -> Result<(), Error> {
    pointwise(out, &[gate, up], count)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:110  Ops.gelu`.
///
/// # Errors
/// [`Error::Invalid`] for a zero/unaligned pointer or bad count.
pub fn gelu_check(x: u64, count: usize) -> Result<(), Error> {
    region(x, count, 2)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:121  Ops.siluMulPacked`.
///
/// # Errors
/// [`Error::Invalid`] for an overflow, bad count or overlapping input/output.
pub fn silu_mul_packed_check(input: u64, out: u64, rows: usize) -> Result<(), Error> {
    let count = product(rows, 4608)?;
    disjoint(
        region(input, product(count, 2)?, 2)?,
        region(out, count, 2)?,
    )?;
    flat(count)
}

/// Upstream: `hip_ops.zig:130  Ops.merge`.
///
/// # Errors
/// [`Error::Invalid`] for a row count not a multiple of four, wrong width or overlap.
pub fn merge_check(x: u64, out: u64, rows: usize, width: usize) -> Result<(), Error> {
    if rows % 4 != 0 || width != 1024 {
        return Err(Error::Invalid);
    }
    let count = product(rows, width)?;
    disjoint(region(x, count, 2)?, region(out, count, 2)?)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:139  Ops.channelsLastFilter`.
///
/// # Errors
/// [`Error::Invalid`] for a bad channel count, overflow or overlap.
pub fn channels_last_filter_check(x: u64, out: u64, channels: usize) -> Result<(), Error> {
    if channels == 0 || channels > 1536 {
        return Err(Error::Invalid);
    }
    let count = channels
        .checked_mul(1024)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::Invalid)?;
    disjoint(region(x, count, 2)?, region(out, count, 2)?)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:147  Ops.splitQkv`.
///
/// # Errors
/// [`Error::Invalid`] for a wrong width, overflow or source/destination overlap.
pub fn split_qkv_check(
    x: u64,
    q: u64,
    k: u64,
    v: u64,
    rows: usize,
    width: usize,
) -> Result<(), Error> {
    if width != 1024 {
        return Err(Error::Invalid);
    }
    let count = product(rows, width)?;
    let source = region(x, product(count, 3)?, 2)?;
    let destinations = [
        region(q, count, 2)?,
        region(k, count, 2)?,
        region(v, count, 2)?,
    ];
    for (i, dst) in destinations.iter().enumerate() {
        disjoint(source, *dst)?;
        for previous in &destinations[..i] {
            disjoint(*previous, *dst)?;
        }
    }
    flat(count)
}

/// Upstream: `hip_ops.zig:161  Ops.normalize`.
///
/// # Errors
/// [`Error::Invalid`] for bad rows/width/bias, overflow or aliased outputs.
pub fn norm_check(
    x: u64,
    weight: u64,
    bias: Option<u64>,
    out: u64,
    rows: usize,
    width: usize,
) -> Result<(), Error> {
    if rows == 0
        || rows > u32::MAX as usize / 256
        || !matches!(width, 64 | 1024 | 1536)
        || (bias.is_some() && width != 1536)
    {
        return Err(Error::Invalid);
    }
    let count = product(rows, width)?;
    pointwise(out, &[x], count)?;
    let output = region(out, count, 2)?;
    disjoint(output, region(weight, width, 2)?)?;
    if let Some(b) = bias {
        disjoint(output, region(b, width, 2)?)?;
    }
    Ok(())
}

/// Upstream: `hip_ops.zig:176  Ops.visionRope`.
///
/// # Errors
/// [`Error::Invalid`] for a bad grid/rows, overflow or overlap.
pub fn vision_rope_check(x: u64, inverse: u64, rows: usize, gw: usize) -> Result<(), Error> {
    if gw == 0 || gw > u32::MAX as usize || gw % 2 != 0 || rows % product(gw, 2)? != 0 {
        return Err(Error::Invalid);
    }
    let count = product(rows, 16 * 32)?;
    disjoint(region(x, product(count, 2)?, 2)?, region(inverse, 16, 4)?)?;
    flat(count)
}

/// Upstream: `hip_ops.zig:183  Ops.textRope`.
///
/// # Errors
/// [`Error::Invalid`] for unsupported heads, overflow or aliased inputs.
pub fn text_rope_check(
    x: u64,
    inverse: u64,
    pos: u64,
    rows: usize,
    heads: usize,
) -> Result<(), Error> {
    if heads != 8 && heads != 16 {
        return Err(Error::Invalid);
    }
    let count = product(rows, heads * 64)?;
    let input = region(x, product(count, 2)?, 2)?;
    disjoint(input, region(inverse, 64, 4)?)?;
    disjoint(input, region(pos, product(rows, 3)?, 4)?)?;
    flat(count)
}
