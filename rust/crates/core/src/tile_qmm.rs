//! Prompt matmuls before the M5 (kernels/metal/core/tile_qmm.metal): 32x32
//! tiles, dense or over rows sorted by expert.
//!
//! Port of `zig/src/core/tile_qmm.zig` (388 lines) — the pipeline set over
//! the byte-identical kernels, the source generation rule, and the dispatch
//! calls. macOS-gated (the Metal host).

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

/// The code widths the tiles unpack (groups of 64; upstream
/// `tile_qmm.zig:7  bit_widths`).
pub const BIT_WIDTHS: [u8; 3] = [4, 6, 8];
/// Rows and columns a tile (upstream `tile_qmm.zig:9  tile`).
pub const TILE: usize = 32;

/// The tiles' source for a GPU generation: M1 and M2 (13, 14) store MMA
/// fragments whole, later GPUs by element (upstream `tile_qmm.zig:14  source`).
pub fn source(generation: u32) -> &'static str {
    if generation == 13 || generation == 14 {
        WHOLE_FRAGMENTS
    } else {
        CORE_TILE_QMM
    }
}

const CORE_TILE_QMM: &str = concat!(
    include_str!("../../../kernels/metal/core/tile_qmm.metal"),
    include_str!("../../../kernels/metal/core/tile_qmv.metal"),
    include_str!("../../../kernels/metal/core/tile_qmv_rows.metal"),
);
const WHOLE_FRAGMENTS: &str = concat!(
    "#define TF_TQ_WHOLE_FRAGMENTS 1\n",
    include_str!("../../../kernels/metal/core/tile_qmm.metal"),
    include_str!("../../../kernels/metal/core/tile_qmv.metal"),
    include_str!("../../../kernels/metal/core/tile_qmv_rows.metal"),
);

/// Why a tile call refused (upstream tile_qmm.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedTileShape,
    UnsupportedTileBits,
    NoRows,
    Compile(String),
    TileCheckFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedTileShape => write!(f, "the tile qmm's shape is unsupported"),
            Error::UnsupportedTileBits => write!(f, "the tile qmm's code width is unsupported"),
            Error::NoRows => write!(f, "the dispatch has no rows"),
            Error::Compile(m) => write!(f, "compile: {m}"),
            Error::TileCheckFailed => write!(f, "the tile qmm check failed"),
        }
    }
}

impl std::error::Error for Error {}

/// The tiles' arguments (upstream `tile_qmm.zig:11  Args`; the C layout).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Args {
    pub k: i32,
    pub n: i32,
    pub r: i32,
    pub one: f32,
}

impl Default for Args {
    fn default() -> Args {
        Args { k: 0, n: 0, r: 0, one: 1.0 }
    }
}

/// The pipeline set (upstream `tile_qmm.zig:19  Pipelines`).
pub struct Pipelines {
    pub dense: [Pipeline; 3],
    pub grouped: [Pipeline; 3],
    pub grouped_glu: [Pipeline; 3],
    pub twin: [Pipeline; 3],
    pub twin_few: [Pipeline; 3],
    pub twin_indexed: [Pipeline; 3],
    pub twin_glu: [Pipeline; 3],
    pub rows: [Pipeline; 3],
    pub twin_grouped: [Pipeline; 3],
    pub twin_grouped_glu: [Pipeline; 3],
    pub group: Pipeline,
    pub work: Pipeline,
    pub xsum: Pipeline,
}

fn three(mut names: impl Iterator<Item = String>, lib: &Library, device: &Device) -> Result<[Pipeline; 3], Error> {
    let mut out = Vec::with_capacity(3);
    for _ in 0..3 {
        let name = names.next().ok_or_else(|| Error::Compile("pipeline count".into()))?;
        out.push(lib.pipeline(device, &name, false).map_err(Error::Compile)?);
    }
    out.try_into().map_err(|_| Error::Compile("pipeline count".into()))
}

fn q_names(prefix: &str) -> impl Iterator<Item = String> {
    BIT_WIDTHS.into_iter().map(move |bits| format!("{prefix}_q{bits}"))
}

impl Pipelines {
    /// Upstream: `tile_qmm.zig:34  load`.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let lib = Library::from_source(device, source(device.generation()), CompileOptions::mlx())
            .map_err(Error::Compile)?;
        let pipe = |name: &str| lib.pipeline(device, name, false).map_err(Error::Compile);
        Ok(Pipelines {
            dense: three(q_names("tf_tile_qmm"), &lib, device)?,
            grouped: three(q_names("tf_tile_qmm_grouped"), &lib, device)?,
            grouped_glu: three(q_names("tf_tile_qmm_grouped_glu"), &lib, device)?,
            twin: three(q_names("tf_tile_qmv"), &lib, device)?,
            twin_few: three(q_names("tf_tile_qmv_few"), &lib, device)?,
            twin_indexed: three(q_names("tf_tile_qmv_indexed"), &lib, device)?,
            twin_glu: three(q_names("tf_tile_qmv_glu"), &lib, device)?,
            rows: three(q_names("tf_tile_qmv_rows"), &lib, device)?,
            twin_grouped: three(q_names("tf_tile_qmv_grouped"), &lib, device)?,
            twin_grouped_glu: three(q_names("tf_tile_qmv_grouped_glu"), &lib, device)?,
            group: pipe("tf_tile_qmv_group")?,
            work: pipe("tf_tile_qmm_work")?,
            xsum: pipe("tf_tile_xsum")?,
        })
    }
}

/// A checkpoint's [n, k] matrix (or experts' first): codes [n][k*bits/8],
/// scales and biases [n][k/64] (upstream `tile_qmm.zig:77  Matrix`).
#[derive(Clone)]
pub struct Matrix {
    pub w: Buffer,
    pub w_off: usize,
    pub scales: Buffer,
    pub s_off: usize,
    pub biases: Buffer,
    pub b_off: usize,
    pub n: usize,
    pub k: usize,
    pub bits: u8,
}

impl Matrix {
    /// The defaults upstream's record carries (offsets 0).
    pub fn new(
        w: Buffer,
        scales: Buffer,
        biases: Buffer,
        n: usize,
        k: usize,
        bits: u8,
    ) -> Matrix {
        Matrix { w, w_off: 0, scales, s_off: 0, biases, b_off: 0, n, k, bits }
    }
}

fn width(m: &Matrix) -> Result<usize, Error> {
    if m.k > 64 * 192 {
        return Err(Error::UnsupportedTileShape);
    }
    if m.n == 0
        || m.n % TILE != 0
        || m.k == 0
        || m.k % 64 != 0
        || m.n > i32::MAX as usize
        || m.k > i32::MAX as usize
    {
        return Err(Error::UnsupportedTileShape);
    }
    BIT_WIDTHS
        .iter()
        .position(|&b| b == m.bits)
        .ok_or(Error::UnsupportedTileBits)
}

#[allow(clippy::too_many_arguments)]
fn bind(
    e: &Encoder<'_>,
    m: &Matrix,
    args: Args,
    x: &Buffer,
    x_off: usize,
    y: &Buffer,
    y_off: usize,
) {
    e.set_buffer(x, x_off, 0);
    e.set_buffer(&m.w, m.w_off, 1);
    e.set_buffer(&m.scales, m.s_off, 2);
    e.set_buffer(&m.biases, m.b_off, 3);
    e.set_value(&args, 4);
    e.set_buffer(y, y_off, 5);
}

/// y [rows, n] = x [rows, k] W^T; each row's sums are the same at any number
/// of rows; `sums` from encode_sums on x (upstream `tile_qmm.zig:106
/// encode`).
#[allow(clippy::too_many_arguments)]
pub fn encode(
    e: &Encoder<'_>,
    p: &Pipelines,
    m: &Matrix,
    x: &Buffer,
    x_off: usize,
    sums: &Buffer,
    sums_off: usize,
    y: &Buffer,
    y_off: usize,
    rows: usize,
) -> Result<(), Error> {
    let i = width(m)?;
    if rows == 0 || rows > i32::MAX as usize {
        return Err(Error::NoRows);
    }
    e.set_pipeline(&p.dense[i]);
    bind(
        e,
        m,
        Args { k: m.k as i32, n: m.n as i32, r: rows as i32, one: 1.0 },
        x,
        x_off,
        y,
        y_off,
    );
    e.set_buffer(sums, sums_off, 6);
    e.dispatch_groups(
        ((m.n / TILE) as u64, rows.div_ceil(TILE) as u64, 1),
        (128, 1, 1),
    );
    Ok(())
}

/// Threadgroup bytes a twin threadgroup asks for: three a core keep the M4
/// Pro's memory pipes fullest (measured).
const TWIN_TG_BYTES: usize = 10240;
/// Rows the twin takes in one call at most (decode and verify windows;
/// upstream `tile_qmm.zig:129  twin_rows`).
pub const TWIN_ROWS: usize = 32;
/// Picks a by-expert twin call takes at most (the kernels' TQ_SLOTS;
/// upstream `tile_qmm.zig:131  window_slots`).
pub const WINDOW_SLOTS: usize = 4 * TWIN_ROWS;
/// Rows from which a dense twin call takes the MMA window kernel over the
/// scalar twin (upstream `tile_qmm.zig:133  window_rows`).
pub const WINDOW_ROWS: usize = 8;
/// Outputs from which a matrix takes that window kernel: narrower ones keep
/// the scalar passes' threadgroups (upstream `tile_qmm.zig:135  window_n`).
pub const WINDOW_N: usize = 4096;
/// Window rows from which the by-expert twin (each picked expert read once)
/// beats a threadgroup row a slot (upstream `tile_qmm.zig:137  group_rows`).
pub const GROUP_ROWS: usize = 16;
/// Columns a scalar twin threadgroup (2 simdgroups of 4) and a window
/// threadgroup (2 simdgroups of 8, one MMA block).
const TWIN_COLUMNS: usize = 8;
const WINDOW_COLUMNS: usize = 16;
/// Rows a scalar twin threadgroup takes over one code load (the kernels'
/// TQ_RT).
const TWIN_RT: usize = 4;

/// Staged partials a scalar twin threadgroup of `rt` rows asks for; dense
/// rows stream best at twin_tg_bytes (3 a core; upstream `tile_qmm.zig:144
/// twinTgBytes`).
fn twin_tg_bytes(rt: usize, grouped: bool) -> usize {
    let staged = 2 * rt * (TWIN_COLUMNS / 2 + 1) * 32 * 4;
    if grouped {
        staged
    } else {
        TWIN_TG_BYTES.max(staged)
    }
}

/// Each of `rows` rows' group sums (f32 [rows, k / 64] into `sums`), which
/// the tiles on those rows read (upstream `tile_qmm.zig:150  encodeSums`).
#[allow(clippy::too_many_arguments)]
pub fn encode_sums(
    e: &Encoder<'_>,
    p: &Pipelines,
    k: usize,
    x: &Buffer,
    x_off: usize,
    sums: &Buffer,
    rows: usize,
) {
    e.set_pipeline(&p.xsum);
    e.set_buffer(x, x_off, 0);
    e.set_value(&Args { k: k as i32, n: 0, r: rows as i32, one: 1.0 }, 1);
    e.set_buffer(sums, 0, 2);
    let width = k / 64;
    e.dispatch(
        (width as u64, rows as u64, 1),
        (width.min(256) as u64, 1, 1),
    );
}

/// The tiles' bits for 1-32 rows (decode and windows), each row's group sums
/// taken on the way (upstream `tile_qmm.zig:167  encodeTwin`).
#[allow(clippy::too_many_arguments)]
pub fn encode_twin(
    e: &Encoder<'_>,
    p: &Pipelines,
    m: &Matrix,
    x: &Buffer,
    x_off: usize,
    y: &Buffer,
    y_off: usize,
    rows: usize,
) -> Result<(), Error> {
    let i = width(m)?;
    if rows == 0 || rows > TWIN_ROWS {
        return Err(Error::NoRows);
    }
    let window = rows >= WINDOW_ROWS && m.n >= WINDOW_N;
    let pipeline = if window {
        &p.rows[i]
    } else if rows > 1 {
        &p.twin_few[i]
    } else {
        &p.twin[i]
    };
    e.set_pipeline(pipeline);
    bind(
        e,
        m,
        Args { k: m.k as i32, n: m.n as i32, r: rows as i32, one: 1.0 },
        x,
        x_off,
        y,
        y_off,
    );
    if window {
        e.dispatch_groups(((m.n / WINDOW_COLUMNS) as u64, 1, 1), (64, 1, 1));
        return Ok(());
    }
    let rt = TWIN_RT.min(rows);
    e.set_threadgroup_memory(twin_tg_bytes(rt, false), 0);
    e.dispatch_groups(
        ((m.n / TWIN_COLUMNS) as u64, rows.div_ceil(rt) as u64, 1),
        (64, 1, 1),
    );
    Ok(())
}

/// Words `groups` holds for `slots` picks: the count, (expert, base, count)
/// an expert, each expert's slots (upstream `tile_qmm.zig:189  groupWords`).
pub fn group_words(slots: usize) -> usize {
    1 + 4 * slots
}

/// A window's picks (expert ids [slots]) by expert into `groups` for
/// encode_twin_indexed and encode_twin_glu on them (upstream
/// `tile_qmm.zig:194  encodeTwinGroup`).
pub fn encode_twin_group(
    e: &Encoder<'_>,
    p: &Pipelines,
    ids: &Buffer,
    slots: usize,
    groups: &Buffer,
) -> Result<(), Error> {
    if slots == 0 || slots > WINDOW_SLOTS {
        return Err(Error::NoRows);
    }
    e.set_pipeline(&p.group);
    e.set_buffer(ids, 0, 0);
    e.set_value(&(slots as i32), 1);
    e.set_buffer(groups, 0, 2);
    e.dispatch_groups((1, 1, 1), (WINDOW_SLOTS as u64, 1, 1));
    Ok(())
}

/// The twin by slot (slot y: expert ids[y], x row y / repeat), or with
/// `groups` by expert, one read a picked expert (upstream `tile_qmm.zig:210
/// encodeTwinIndexed`).
#[allow(clippy::too_many_arguments)]
pub fn encode_twin_indexed(
    e: &Encoder<'_>,
    p: &Pipelines,
    m: &Matrix,
    x: &Buffer,
    y: &Buffer,
    ids: &Buffer,
    groups: Option<&Buffer>,
    slots: usize,
    repeat: usize,
) -> Result<(), Error> {
    let i = width(m)?;
    if slots == 0 || repeat == 0 || slots > WINDOW_SLOTS {
        return Err(Error::NoRows);
    }
    let pipeline = if groups.is_some() {
        &p.twin_grouped[i]
    } else {
        &p.twin_indexed[i]
    };
    e.set_pipeline(pipeline);
    bind(
        e,
        m,
        Args { k: m.k as i32, n: m.n as i32, r: repeat as i32, one: 1.0 },
        x,
        0,
        y,
        0,
    );
    dispatch_slots(e, m, ids, groups, slots);
    Ok(())
}

/// encode_twin_indexed on gate and up (one shape) into swiglu(gate, up),
/// mlx-lm's compiled swiglu on bf16 rows (upstream `tile_qmm.zig:229
/// encodeTwinGlu`).
#[allow(clippy::too_many_arguments)]
pub fn encode_twin_glu(
    e: &Encoder<'_>,
    p: &Pipelines,
    gate: &Matrix,
    up: &Matrix,
    x: &Buffer,
    y: &Buffer,
    ids: &Buffer,
    groups: Option<&Buffer>,
    slots: usize,
    repeat: usize,
) -> Result<(), Error> {
    let i = width(gate)?;
    if slots == 0 || repeat == 0 || slots > WINDOW_SLOTS {
        return Err(Error::NoRows);
    }
    if up.n != gate.n || up.k != gate.k || up.bits != gate.bits {
        return Err(Error::NoRows);
    }
    let pipeline = if groups.is_some() {
        &p.twin_grouped_glu[i]
    } else {
        &p.twin_glu[i]
    };
    e.set_pipeline(pipeline);
    bind(
        e,
        gate,
        Args { k: gate.k as i32, n: gate.n as i32, r: repeat as i32, one: 1.0 },
        x,
        0,
        y,
        0,
    );
    e.set_buffer(&up.w, up.w_off, 7);
    e.set_buffer(&up.scales, up.s_off, 8);
    e.set_buffer(&up.biases, up.b_off, 9);
    dispatch_slots(e, gate, ids, groups, slots);
    Ok(())
}

/// A threadgroup row a slot, or by expert a threadgroup row an item of
/// `groups` (at most `slots`, the rest exit; upstream `tile_qmm.zig:253
/// dispatchSlots`).
fn dispatch_slots(
    e: &Encoder<'_>,
    m: &Matrix,
    ids: &Buffer,
    groups: Option<&Buffer>,
    slots: usize,
) {
    e.set_buffer(groups.unwrap_or(ids), 0, 6);
    e.set_value(&(slots as i32), 10);
    let grouped = groups.is_some();
    e.set_threadgroup_memory(twin_tg_bytes(if grouped { TWIN_RT } else { 1 }, grouped), 0);
    e.dispatch_groups(
        ((m.n / TWIN_COLUMNS) as u64, slots as u64, 1),
        (64, 1, 1),
    );
}

fn u16_words(buf: &Buffer, count: usize) -> Vec<u16> {
    buf.bytes()
        .chunks_exact(2)
        .take(count)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// Whether the twin's rows equal the tiles' for `m` on this GPU at each
/// window kernel (random rows; upstream `tile_qmm.zig:261  twinExact`).
pub fn twin_exact(p: &Pipelines, device: &Device, m: &Matrix) -> Result<bool, Error> {
    use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
    let widths = [TWIN_ROWS, 16, WINDOW_ROWS, 7, 5, 2, 1];
    let rows: usize = widths.iter().sum();
    let mut x = device.buffer_with_len(rows * m.k * 2);
    // the port's fixed stream: splitmix64 over u32 truncations of scaled
    // floats in (-1, 1), upstream's shape
    let mut state = 0x7173_0001u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let f = ((z >> 40) as f64) * (1.0 / (1u64 << 24) as f64) * 2.0 - 1.0;
        ((f as f32).to_bits() >> 16) as u16
    };
    for v in x.bytes_mut().chunks_exact_mut(2) {
        let t = next().to_le_bytes();
        v.copy_from_slice(&t);
    }
    let tiled = device.buffer_with_len(rows * m.n * 2);
    let twin = device.buffer_with_len(rows * m.n * 2);
    let sums = device.buffer_with_len(rows * (m.k / 64) * 4);
    let queue = device.new_queue();
    let cb = CommandBuffer::from_queue(&queue);
    let pass = OwnedPass::compute(cb.clone());
    let e = pass.encoder();
    encode_sums(&e, p, m.k, &x, 0, &sums, rows);
    encode(&e, p, m, &x, 0, &sums, 0, &tiled, 0, rows)?;
    let mut at: usize = 0;
    for w in widths {
        encode_twin(&e, p, m, &x, at * m.k * 2, &twin, at * m.n * 2, w)?;
        at += w;
    }
    pass.end();
    cb.commit();
    cb.wait();
    if cb.failure().is_some() {
        return Err(Error::TileCheckFailed);
    }
    Ok(u16_words(&tiled, rows * m.n) == u16_words(&twin, rows * m.n))
}

/// Work items at most on `rows` sorted rows over `experts`: whole tiles,
/// plus one partial tile an expert (upstream `tile_qmm.zig:299  items`).
pub fn items(rows: usize, experts: usize) -> usize {
    rows / TILE + experts.min(rows) + 1
}

/// The work list (u32 [items + 1]) from `starts` [experts + 1], before the
/// grouped calls on those rows (upstream `tile_qmm.zig:304  encodeWork`).
pub fn encode_work(
    e: &Encoder<'_>,
    p: &Pipelines,
    starts: &Buffer,
    experts: usize,
    work: &Buffer,
) {
    e.set_pipeline(&p.work);
    e.set_buffer(starts, 0, 0);
    e.set_value(&(experts as u32), 1);
    e.set_buffer(work, 0, 2);
    e.dispatch_groups((1, 1, 1), (1, 1, 1));
}

/// y = x W[e]^T on `rows` rows sorted by expert (expert e's from
/// starts[e]); sorted row j reads x and sums row map[j] (upstream
/// `tile_qmm.zig:319  encodeGrouped`).
#[allow(clippy::too_many_arguments)]
pub fn encode_grouped(
    e: &Encoder<'_>,
    p: &Pipelines,
    m: &Matrix,
    experts: usize,
    x: &Buffer,
    sums: &Buffer,
    map: &Buffer,
    y: &Buffer,
    rows: usize,
    starts: &Buffer,
    work: &Buffer,
) -> Result<(), Error> {
    let i = width(m)?;
    if rows == 0 || rows > i32::MAX as usize {
        return Err(Error::NoRows);
    }
    e.set_pipeline(&p.grouped[i]);
    bind(
        e,
        m,
        Args { k: m.k as i32, n: m.n as i32, r: rows as i32, one: 1.0 },
        x,
        0,
        y,
        0,
    );
    e.set_buffer(starts, 0, 6);
    e.set_buffer(work, 0, 7);
    e.set_buffer(sums, 0, 8);
    e.set_buffer(map, 0, 12);
    e.dispatch_groups(
        ((m.n / TILE) as u64, items(rows, experts) as u64, 1),
        (128, 1, 1),
    );
    Ok(())
}

/// encode_grouped on gate and up (the same shape) into swiglu(gate, up): a
/// tile's halves are 16 columns of each (upstream `tile_qmm.zig:344
/// encodeGroupedGlu`).
#[allow(clippy::too_many_arguments)]
pub fn encode_grouped_glu(
    e: &Encoder<'_>,
    p: &Pipelines,
    gate: &Matrix,
    up: &Matrix,
    experts: usize,
    x: &Buffer,
    sums: &Buffer,
    map: &Buffer,
    y: &Buffer,
    rows: usize,
    starts: &Buffer,
    work: &Buffer,
) -> Result<(), Error> {
    let i = width(gate)?;
    if rows == 0
        || rows > i32::MAX as usize
        || up.n != gate.n
        || up.k != gate.k
        || up.bits != gate.bits
    {
        return Err(Error::NoRows);
    }
    e.set_pipeline(&p.grouped_glu[i]);
    bind(
        e,
        gate,
        Args { k: gate.k as i32, n: gate.n as i32, r: rows as i32, one: 1.0 },
        x,
        0,
        y,
        0,
    );
    e.set_buffer(starts, 0, 6);
    e.set_buffer(work, 0, 7);
    e.set_buffer(sums, 0, 8);
    e.set_buffer(&up.w, up.w_off, 9);
    e.set_buffer(&up.scales, up.s_off, 10);
    e.set_buffer(&up.biases, up.b_off, 11);
    e.set_buffer(map, 0, 12);
    e.dispatch_groups(
        ((gate.n / (TILE / 2)) as u64, items(rows, experts) as u64, 1),
        (128, 1, 1),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tile_qmm.zig:373  test "work items bound every expert's
    /// tiles"`.
    #[test]
    #[allow(clippy::identity_op)] // upstream's arithmetic, verbatim
    fn work_items_bound_every_experts_tiles() {
        assert_eq!(2048 / 32 + 64 + 1, items(2048, 64));
        assert_eq!(0 + 4 + 1, items(4, 64));
    }

    /// Upstream: `tile_qmm.zig:378  test "M1 and M2 take whole-fragment
    /// tiles, later GPUs and unknown ones the shipped source"`.
    #[test]
    fn m1_and_m2_take_whole_fragment_tiles_later_gpus_and_unknown_ones_the_shipped_source() {
        assert_eq!(WHOLE_FRAGMENTS, source(13));
        assert_eq!(WHOLE_FRAGMENTS, source(14));
        for g in [0u32, 15, 16, 17] {
            assert_eq!(CORE_TILE_QMM, source(g));
        }
        assert!(CORE_TILE_QMM.contains("#if TF_TQ_WHOLE_FRAGMENTS"));
    }

    /// Upstream: `tile_qmm.zig:385  test "window_slots is the kernels'
    /// TQ_SLOTS"`.
    #[test]
    fn window_slots_is_the_kernels_tq_slots() {
        let line = format!("constant constexpr int TQ_SLOTS = {WINDOW_SLOTS};");
        assert!(CORE_TILE_QMM.contains(&line));
    }

    /// The port's own live gate: the pipeline set compiles over the
    /// byte-identical kernels and the twin check runs on this GPU.
    #[test]
    fn the_pipelines_compile_and_the_twin_check_runs() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the tile qmm test skips");
            return;
        };
        let device = gpu.device();
        let p = Pipelines::load(device).unwrap();
        assert_eq!(3, p.dense.len());
        let mut w = device.buffer_with_len(64 * (128 * 4 / 8));
        for (i, b) in w.bytes_mut().iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut scales = device.buffer_with_len(64 * 2 * 2);
        for b in scales.bytes_mut().chunks_exact_mut(2) {
            b.copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let biases = device.buffer_with_len(64 * 2 * 2);
        let m = Matrix::new(w, scales, biases, 64, 128, 4);
        // chip-dependent answer, but the launch must run without error
        // chip-dependent answer (true on this M4), but the launch must run without error
        let _ = twin_exact(&p, device, &m).unwrap();
    }
}
