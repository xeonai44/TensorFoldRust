//! Inkling 2's attention on the Intel GPU (attention.cl): the launch plan's
//! geometry, over a device (see Attention).
//!
//! Port of `zig/src/families/inkling2/xpu_attention.zig` (288 lines). The
//! device is a trait: the production backend implements [`Device`] over the
//! XPU runtime, and the tests' recording mock implements it without one.
//! Opaque pointers are kept as address values (`usize`), never dereferenced.

use crate::config;

pub const HEAD_DIM: u32 = config::HEAD_DIM;
pub const D_REL: u32 = config::D_REL;
/// Key chunks of the baseline (INT8 excluded): a row folds its chunks in order, so its bits never depend on its call.
pub const GLOBAL_CHUNK: u32 = 256;
pub const SLIDING_CHUNK: u32 = 128;
/// Keys a K/V tile holds (attention_body.h TILE); a ring holds whole tiles.
pub const TILE_KEYS: u32 = 64;
/// (row, head) pairs a work-group holds: 2 tiles of 16 for ink2_attn, 4 for ink2_attn_pq.
pub const DECODE_PAIRS: u32 = 32;
pub const PROMPT_PAIRS: u32 = 64;
/// Most rows a call takes the decode kernel for (the verify windows); more rows run the prompt kernel in windows.
pub const DECODE_ROWS: u32 = 32;
/// The cap a prompt window's tile count comes from: 512 / 21-row tiles = 24 tiles = 504 rows for Mini.
pub const WINDOW_ROWS: u32 = 512;
/// The kernel's softmax scale, 1 / sqrt(head_dim) in f32.
pub const SCALE: f32 = 0.088_388_346;

pub type Ptr = usize;

/// `p` moved `bytes` on.
pub fn at(p: Ptr, bytes: usize) -> Ptr {
    p.wrapping_add(bytes)
}

/// The attention launch's refusals (the device trait may also surface the
/// mock's `Invalid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2Geometry,
    TooManyTiles,
    BuiltWithoutKernels,
    Inkling2RingTiles,
    Inkling2RingShort,
    Inkling2Streams,
    Inkling2Partials,
    Inkling2PromptRow0,
    Inkling2Tiles,
    Inkling2PartialRoom,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2Geometry => "Inkling2Geometry",
            Error::TooManyTiles => "TooManyTiles",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::Inkling2RingTiles => "Inkling2RingTiles",
            Error::Inkling2RingShort => "Inkling2RingShort",
            Error::Inkling2Streams => "Inkling2Streams",
            Error::Inkling2Partials => "Inkling2Partials",
            Error::Inkling2PromptRow0 => "Inkling2PromptRow0",
            Error::Inkling2Tiles => "Inkling2Tiles",
            Error::Inkling2PartialRoom => "Inkling2PartialRoom",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

/// One stream's rows in a call (attention.cl Seg): rows row0.. at positions
/// p0.., its caches `off` elements in.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub row0: i32,
    pub n: i32,
    pub p0: i32,
    pub pad: i32,
    pub off: i64,
}

/// A work-group's rows: segment `seg`, rows `row`.. of it (attention_body.h's int2 tile).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tile {
    pub seg: i32,
    pub row: i32,
}

/// Mini's geometry, the one the single image is compiled for (attention_common.h's defaults, no -D is passed to ocloc).
pub const COMPILED: Geometry = Geometry {
    heads: 24,
    kv_heads: 8,
    extent: 1024,
};

/// What the image is built for: attention_common.h's HEADS, KVH and EXTENT
/// (the head and rel widths are fixed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub heads: u32,
    pub kv_heads: u32,
    pub extent: u32,
}

impl Geometry {
    /// The geometry of a config's attention; refuses one other than the compiled one (no per-geometry build yet).
    pub fn from_text(t: config::Text) -> Result<Geometry, Error> {
        let l = t.local;
        if l.q != t.global.q || l.kv != t.global.kv || l.dim != HEAD_DIM || t.global.dim != HEAD_DIM {
            return Err(Error::Inkling2Geometry);
        }
        if t.d_rel != D_REL
            || t.window != t.rel_extent
            || l.kv == 0
            || l.q % l.kv != 0
        {
            return Err(Error::Inkling2Geometry);
        }
        let g = Geometry {
            heads: l.q,
            kv_heads: l.kv,
            extent: t.window,
        };
        g.check()?;
        Ok(g)
    }

    /// Refuses a geometry other than the compiled one, or a group wider than a decode tile's pairs.
    pub fn check(self) -> Result<(), Error> {
        if self.kv_heads == 0 || self.heads % self.kv_heads != 0 || self.group() > DECODE_PAIRS {
            return Err(Error::Inkling2Geometry);
        }
        if self.heads != COMPILED.heads
            || self.kv_heads != COMPILED.kv_heads
            || self.extent != COMPILED.extent
        {
            return Err(Error::Inkling2Geometry);
        }
        Ok(())
    }

    /// Query heads a key head.
    pub fn group(self) -> u32 {
        self.heads / self.kv_heads
    }

    /// Rows a work-group holds: decode (ink2_attn) or prompt (ink2_attn_pq).
    pub fn tile_rows(self, prompt: bool) -> u32 {
        let pairs: u32 = if prompt { PROMPT_PAIRS } else { DECODE_PAIRS };
        pairs / self.group()
    }

    /// Bytes of the bias table of `rows` rows (bf16) and of their partials of `stride` chunks.
    pub fn table_bytes(self, rows: usize) -> usize {
        rows * self.heads as usize * self.extent as usize * 2
    }

    pub fn partial_bytes(self, rows: usize, stride: u32) -> usize {
        rows * self.heads as usize * stride as usize * (HEAD_DIM as usize * 4 + 8)
    }
}

/// A layer's cache shape: `window` 0 is a global layer; `ring` slots a key head (a multiple of 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub window: u32,
    pub ring: u32,
    pub chunk: u32,
}

impl Layer {
    pub fn sliding(window: u32, rows: u32) -> Layer {
        Layer {
            window,
            ring: ring_for(window, rows),
            chunk: SLIDING_CHUNK,
        }
    }

    pub fn global(capacity: u32) -> Layer {
        Layer {
            window: 0,
            ring: align_forward(capacity as usize, TILE_KEYS as usize) as u32,
            chunk: GLOBAL_CHUNK,
        }
    }

    /// Bytes of one stream's K (or V) cache with `kv` key heads: [kv][ring][128] bf16.
    pub fn cache_bytes(self, kv: usize) -> usize {
        self.ring as usize * kv * HEAD_DIM as usize * 2
    }
}

fn align_forward(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Sliding ring slots: the window plus a call's rows less one, so a chunk never overwrites keys it still reads.
pub fn ring_for(window: u32, rows: u32) -> u32 {
    align_forward(window as usize + rows as usize - 1, TILE_KEYS as usize) as u32
}

/// The ring the tiles assume: whole 64-key tiles (no read wraps); window + rows - 1 slots, or a global layer's rows.
pub fn ring_fits(l: Layer, rows: u32) -> Result<(), Error> {
    if l.ring == 0 || l.ring % TILE_KEYS != 0 {
        return Err(Error::Inkling2RingTiles);
    }
    if l.window == 0 && rows > l.ring {
        return Err(Error::Inkling2RingShort);
    }
    if l.window as u64 + rows as u64 > l.ring as u64 + 1 {
        return Err(Error::Inkling2RingShort);
    }
    Ok(())
}

/// Partials a (row, head) needs for positions below `context`: a sliding row's window, every global chunk.
pub fn slots_for(l: Layer, context: usize) -> u32 {
    if l.window > 0 {
        return (l.window - 1) / l.chunk + 2;
    }
    ((context - 1) / l.chunk as usize + 1) as u32
}

/// Chunk blocks (grid z) of a tile of `tile_rows` rows: sliding spans its rows and window, a global one the stride.
pub fn chunk_blocks(l: Layer, tile_rows: u32, stride: u32) -> u32 {
    if l.window == 0 {
        return stride;
    }
    (tile_rows - 1 + l.window) / l.chunk + 2
}

/// The partial slot chunk `c` of a row at `pos` is stored in; null outside the row's keys (stores nothing).
pub fn partial_slot(l: Layer, c: usize, pos: usize) -> Option<usize> {
    let lo = if l.window > 0 {
        (pos + 1).saturating_sub(l.window as usize)
    } else {
        0
    };
    if c < lo / l.chunk as usize || c > pos / l.chunk as usize {
        return None;
    }
    Some(c - lo / l.chunk as usize)
}

/// The work-groups' tiles of a call's segments, `tile_rows` rows each; returns how many were written.
pub fn tiles(segs: &[Seg], tile_rows: u32, out: &mut [Tile]) -> Result<usize, Error> {
    let mut n: usize = 0;
    for (i, s) in segs.iter().enumerate() {
        let mut row: usize = 0;
        while row < s.n as usize {
            if n == out.len() {
                return Err(Error::TooManyTiles);
            }
            out[n] = Tile {
                seg: i as i32,
                row: row as i32,
            };
            n += 1;
            row += tile_rows as usize;
        }
    }
    Ok(n)
}

/// Tiles of `rows` rows of one segment.
pub fn tile_count(rows: usize, tile_rows: u32) -> usize {
    rows.div_ceil(tile_rows as usize)
}

/// A call's kernel: the decode kernel up to `decode_rows`, else the prompt kernel, whose tiles are `prompt_pairs` wide.
pub fn is_prompt(rows: u32) -> bool {
    rows > DECODE_ROWS
}

/// Prompt tiles a window holds: as many as the partials fit, at most `window_rows` / tile rows; 0 if none.
pub fn window_tiles(g: Geometry, entries: usize, stride: u32) -> usize {
    let t = g.tile_rows(true);
    let fit = entries / (g.heads as usize * stride as usize) / t as usize;
    fit.min(WINDOW_ROWS as usize / t as usize)
}

/// The constants ink2_prep takes from config.json (Mini: qk 22.63, rel 8, floor 8,192, alpha 0.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prep {
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor: f32,
    pub alpha: f32,
    pub eps: f32,
}

impl Prep {
    pub fn from_text(t: config::Text) -> Prep {
        Prep {
            qk_clip: t.qk_clip,
            rel_clip: t.rel_clip,
            floor: t.log_floor as f32,
            alpha: t.log_alpha,
            eps: t.eps,
        }
    }
}

/// A layer's caches (device addresses): K and V rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub k: Ptr,
    pub v: Ptr,
}

/// The call's rows: row arrays are `rows` long, `segs` and `tiles` the tables of `Seg` and `Tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub rows: u32,
    pub pos: Ptr,
    pub seg_of: Ptr,
    pub segs: Ptr,
    pub tiles: Ptr,
    pub n_tiles: u32,
    /// the call's latest row position (a global layer's chunks run to it)
    pub last_pos: u32,
    /// segments in `segs`, stated by every caller: only one stream's rows take the prompt kernel
    pub streams: u32,
    /// the first segment's row0, stated by every caller: a prompt's partials and its merge start at row 0
    pub row0: u32,
}

/// The chunk partials: `stride` chunks a (row, head), in a buffer of `entries` of them (rows x heads x stride at most).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partials {
    pub o: Ptr,
    pub ml: Ptr,
    pub stride: u32,
    pub entries: usize,
}

/// One kernel argument, in the kernel's order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    Ptr(Ptr),
    Int(u64),
    Float(f32),
}

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit,
/// dispatch(kernel, stream, grid, args tuple).
pub trait Device: Sized {
    type Context;
    type Module;
    type Kernel;
    type Stream: Copy;

    fn load(ctx: &Self::Context, image: &[u8]) -> Result<Self::Module, Error>;
    fn unload(module: &Self::Module);
    fn kernel(module: &Self::Module, name: &str, local: [u32; 3]) -> Result<Self::Kernel, Error>;
    fn deinit(kernel: &Self::Kernel);
    fn dispatch(
        kernel: &Self::Kernel,
        stream: Self::Stream,
        grid: [u32; 3],
        args: &[Arg],
    ) -> Result<(), Error>;
}

/// The `attention` image's launches, over a [`Device`].
pub struct Kernels<D: Device> {
    pub geometry: Geometry,
    pub mod_: D::Module,
    pub prep: D::Kernel,
    pub rel_table: D::Kernel,
    pub attn: D::Kernel,
    pub attn_pq: D::Kernel,
    pub merge: D::Kernel,
}

impl<D: Device> Kernels<D> {
    pub fn load(ctx: &D::Context, image: &[u8], geometry: Geometry) -> Result<Kernels<D>, Error> {
        geometry.check()?;
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let prep = D::kernel(&mod_, "ink2_prep", [16, 1, 1])?;
        let rel_table = match D::kernel(&mod_, "ink2_rel_table", [256, 1, 1]) {
            Ok(k) => k,
            Err(e) => {
                D::deinit(&prep);
                D::unload(&mod_);
                return Err(e);
            }
        };
        let attn = match D::kernel(&mod_, "ink2_attn", [128, 1, 1]) {
            Ok(k) => k,
            Err(e) => {
                D::deinit(&prep);
                D::deinit(&rel_table);
                D::unload(&mod_);
                return Err(e);
            }
        };
        let attn_pq = match D::kernel(&mod_, "ink2_attn_pq", [128, 1, 1]) {
            Ok(k) => k,
            Err(e) => {
                D::deinit(&prep);
                D::deinit(&rel_table);
                D::deinit(&attn);
                D::unload(&mod_);
                return Err(e);
            }
        };
        let merge = match D::kernel(&mod_, "ink2_merge", [128, 1, 1]) {
            Ok(k) => k,
            Err(e) => {
                D::deinit(&prep);
                D::deinit(&rel_table);
                D::deinit(&attn);
                D::deinit(&attn_pq);
                D::unload(&mod_);
                return Err(e);
            }
        };
        Ok(Kernels {
            geometry,
            mod_,
            prep,
            rel_table,
            attn,
            attn_pq,
            merge,
        })
    }

    pub fn unload(self) {
        D::deinit(&self.prep);
        D::deinit(&self.rel_table);
        D::deinit(&self.attn);
        D::deinit(&self.attn_pq);
        D::deinit(&self.merge);
        D::unload(&self.mod_);
    }
}

/// The launches over a [`Device`].
pub struct Attention<D: Device>(std::marker::PhantomData<D>);

impl<D: Device> Attention<D> {
    /// q, rel (per head) and k, v (per key head, at slot pos % ring of the
    /// row's segment) from the projections.
    #[allow(clippy::too_many_arguments)]
    pub fn prep(
        k: &Kernels<D>,
        s: D::Stream,
        r: Rows,
        l: Layer,
        c: Prep,
        raw: [Ptr; 4],
        scales: [Ptr; 2],
        q: Ptr,
        rel: Ptr,
        kv: Cache,
    ) -> Result<(), Error> {
        let g = k.geometry;
        let args = [
            Arg::Ptr(raw[0]),
            Arg::Ptr(raw[1]),
            Arg::Ptr(raw[2]),
            Arg::Ptr(raw[3]),
            Arg::Ptr(scales[0]),
            Arg::Ptr(scales[1]),
            Arg::Ptr(r.pos),
            Arg::Ptr(r.seg_of),
            Arg::Ptr(r.segs),
            Arg::Ptr(q),
            Arg::Ptr(rel),
            Arg::Ptr(kv.k),
            Arg::Ptr(kv.v),
            Arg::Int(l.ring as u64),
            Arg::Int(u64::from(l.window == 0)),
            Arg::Float(c.qk_clip),
            Arg::Float(c.rel_clip),
            Arg::Float(c.floor),
            Arg::Float(c.alpha),
            Arg::Float(c.eps),
        ];
        D::dispatch(
            &k.prep,
            s,
            [r.rows, g.heads + 2 * g.kv_heads, 1],
            &args,
        )
    }

    /// The bias table of each (row, head): its rel vector against the layer's rel_logits_proj [16][extent].
    pub fn rel_table(
        k: &Kernels<D>,
        s: D::Stream,
        r: Rows,
        rel: Ptr,
        proj: Ptr,
        tab: Ptr,
    ) -> Result<(), Error> {
        let args = [Arg::Ptr(rel), Arg::Ptr(proj), Arg::Ptr(tab)];
        D::dispatch(
            &k.rel_table,
            s,
            [r.rows * k.geometry.heads, 1, 1],
            &args,
        )
    }

    /// Chunk partials, then the merge: up to `decode_rows` rows run ink2_attn, more run ink2_attn_pq in windows.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        k: &Kernels<D>,
        s: D::Stream,
        r: Rows,
        l: Layer,
        p: Partials,
        q: Ptr,
        kv: Cache,
        tab: Ptr,
        sink: Ptr,
        gate: Ptr,
        out: Ptr,
    ) -> Result<(), Error> {
        let g = k.geometry;
        ring_fits(l, r.rows)?;
        if r.streams == 0 {
            return Err(Error::Inkling2Streams);
        }
        if slots_for(l, r.last_pos as usize + 1) > p.stride {
            return Err(Error::Inkling2Partials);
        }
        let prompt = is_prompt(r.rows);
        if prompt && r.streams != 1 {
            return Err(Error::Inkling2Streams);
        }
        if prompt && r.row0 != 0 {
            return Err(Error::Inkling2PromptRow0);
        }
        let tile_rows = g.tile_rows(prompt);
        if prompt {
            if r.n_tiles != tile_count(r.rows as usize, tile_rows) as u32 {
                return Err(Error::Inkling2Tiles);
            }
            if window_tiles(g, p.entries, p.stride) == 0 {
                return Err(Error::Inkling2PartialRoom);
            }
        } else if p.entries < r.rows as usize * g.heads as usize * p.stride as usize {
            return Err(Error::Inkling2PartialRoom);
        }
        let z = chunk_blocks(l, tile_rows, p.stride);
        if !prompt {
            let args = [
                Arg::Ptr(q),
                Arg::Ptr(kv.k),
                Arg::Ptr(kv.v),
                Arg::Ptr(tab),
                Arg::Ptr(r.segs),
                Arg::Ptr(r.tiles),
                Arg::Ptr(p.o),
                Arg::Ptr(p.ml),
                Arg::Int(l.ring as u64),
                Arg::Int(l.window as u64),
                Arg::Int(l.chunk as u64),
                Arg::Int(0),
                Arg::Int(p.stride as u64),
                Arg::Float(SCALE),
            ];
            D::dispatch(&k.attn, s, [r.n_tiles, g.kv_heads, z], &args)?;
            return Self::merge(k, s, g.heads, l, p, r.rows, r.pos, sink, gate, out);
        }
        let per = window_tiles(g, p.entries, p.stride);
        let mut t0: usize = 0;
        while t0 < r.n_tiles as usize {
            let nt = per.min(r.n_tiles as usize - t0) as u32;
            let r0: usize = t0 * tile_rows as usize;
            let rn = (nt as usize * tile_rows as usize).min(r.rows as usize - r0) as u32;
            let args = [
                Arg::Ptr(q),
                Arg::Ptr(kv.k),
                Arg::Ptr(kv.v),
                Arg::Ptr(tab),
                Arg::Ptr(r.segs),
                Arg::Ptr(at(r.tiles, t0 * std::mem::size_of::<Tile>())),
                Arg::Ptr(p.o),
                Arg::Ptr(p.ml),
                Arg::Int(l.ring as u64),
                Arg::Int(l.window as u64),
                Arg::Int(l.chunk as u64),
                Arg::Int(0),
                Arg::Int(p.stride as u64),
                Arg::Float(SCALE),
                Arg::Int(r0 as u64),
            ];
            D::dispatch(&k.attn_pq, s, [nt, g.kv_heads, z], &args)?;
            Self::merge(
                k,
                s,
                g.heads,
                l,
                p,
                rn,
                at(r.pos, r0 * 4),
                at(sink, r0 * g.heads as usize * 2),
                at(gate, r0 * g.heads as usize * HEAD_DIM as usize * 2),
                at(out, r0 * g.heads as usize * HEAD_DIM as usize * 2),
            )?;
            t0 += per;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn merge(
        k: &Kernels<D>,
        s: D::Stream,
        heads: u32,
        l: Layer,
        p: Partials,
        rows: u32,
        pos: Ptr,
        sink: Ptr,
        gate: Ptr,
        out: Ptr,
    ) -> Result<(), Error> {
        let args = [
            Arg::Ptr(p.o),
            Arg::Ptr(p.ml),
            Arg::Ptr(sink),
            Arg::Ptr(gate),
            Arg::Ptr(pos),
            Arg::Ptr(out),
            Arg::Int(l.window as u64),
            Arg::Int(l.chunk as u64),
            Arg::Int(0),
            Arg::Int(p.stride as u64),
        ];
        D::dispatch(&k.merge, s, [rows * heads, 1, 1], &args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use std::cell::RefCell;

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");

    const MINI_GEOMETRY: Geometry = Geometry {
        heads: 24,
        kv_heads: 8,
        extent: 1024,
    };

    fn mini_text() -> config::Text {
        let mut why = config::Why::default();
        config::parse(MINI, &mut why).expect("mini fixture parses").text
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Launch {
        id: usize,
        grid: [u32; 3],
        args: Vec<Arg>,
    }

    struct MockState {
        names: [Option<String>; 8],
        locals: [[u32; 3]; 8],
        made: usize,
        live_kernels: usize,
        live_modules: usize,
        fail_at: usize,
        launches: Vec<Launch>,
        count: usize,
    }

    impl MockState {
        fn new() -> Self {
            MockState {
                names: Default::default(),
                locals: [[0; 3]; 8],
                made: 0,
                live_kernels: 0,
                live_modules: 0,
                fail_at: 99,
                launches: Vec::new(),
                count: 0,
            }
        }

        fn reset(&mut self) {
            self.made = 0;
            self.live_kernels = 0;
            self.live_modules = 0;
            self.fail_at = 99;
            self.launches.clear();
            self.count = 0;
        }
    }

    thread_local! {
        static MOCK: RefCell<MockState> = RefCell::new(MockState::new());
    }

    struct Mock;

    impl Device for Mock {
        type Context = u8;
        type Module = Module;
        type Kernel = Kernel;
        type Stream = u8;

        fn load(_ctx: &u8, _image: &[u8]) -> Result<Module, Error> {
            MOCK.with(|m| {
                let mut m = m.borrow_mut();
                m.live_modules += 1;
            });
            Ok(Module { live: true })
        }

        fn unload(_module: &Module) {
            MOCK.with(|m| m.borrow_mut().live_modules -= 1);
        }

        fn kernel(_module: &Module, name: &str, local: [u32; 3]) -> Result<Kernel, Error> {
            MOCK.with(|m| {
                let mut m = m.borrow_mut();
                if m.made == m.fail_at {
                    return Err(Error::Invalid);
                }
                let at = m.made;
                m.names[at] = Some(name.to_string());
                m.locals[at] = local;
                m.made += 1;
                m.live_kernels += 1;
                Ok(Kernel { id: m.made })
            })
        }

        fn deinit(_kernel: &Kernel) {
            MOCK.with(|m| m.borrow_mut().live_kernels -= 1);
        }

        fn dispatch(
            kernel: &Kernel,
            _stream: u8,
            grid: [u32; 3],
            args: &[Arg],
        ) -> Result<(), Error> {
            MOCK.with(|m| {
                let mut m = m.borrow_mut();
                m.launches.push(Launch {
                    id: kernel.id,
                    grid,
                    args: args.to_vec(),
                });
                m.count += 1;
            });
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    struct Module {
        #[allow(dead_code)]
        live: bool,
    }

    #[derive(Clone, Copy)]
    struct Kernel {
        id: usize,
    }

    fn clear_launches() {
        MOCK.with(|m| {
            let mut m = m.borrow_mut();
            m.count = 0;
            m.launches.clear();
        });
    }

    type A = Attention<Mock>;

    fn loaded() -> Kernels<Mock> {
        MOCK.with(|m| m.borrow_mut().reset());
        let ctx: u8 = 0;
        Kernels::<Mock>::load(&ctx, b"image", MINI_GEOMETRY).expect("loads")
    }

    const fn ptr(n: usize) -> Ptr {
        n
    }

    fn call(rows: u32, streams: u32, last_pos: u32) -> Rows {
        Rows {
            rows,
            pos: ptr(0x1000),
            seg_of: ptr(0x2000),
            segs: ptr(0x3000),
            tiles: ptr(0x4000),
            n_tiles: tile_count(rows as usize, MINI_GEOMETRY.tile_rows(is_prompt(rows))) as u32,
            last_pos,
            streams,
            row0: 0,
        }
    }

    const NO_CACHE: Cache = Cache {
        k: ptr(0x5000),
        v: ptr(0x6000),
    };

    fn part(stride: u32, entries: usize) -> Partials {
        Partials {
            o: ptr(0x7000),
            ml: ptr(0x8000),
            stride,
            entries,
        }
    }

    fn attend(kern: &Kernels<Mock>, r: Rows, l: Layer, p: Partials) -> Result<(), Error> {
        A::attend(
            kern,
            0,
            r,
            l,
            p,
            ptr(0x9000),
            NO_CACHE,
            ptr(0xa000),
            ptr(0xb000),
            ptr(0xc000),
            ptr(0xd000),
        )
    }

    #[test]
    fn inkling2_xpu_attention_the_baselines_chunks_tiles_and_partial_slots_at_minis_shapes() {
        // upstream xpu_attention_test.zig:15
        assert_eq!(GLOBAL_CHUNK, 256);
        assert_eq!(SLIDING_CHUNK, 128);
        assert_eq!(MINI_GEOMETRY.tile_rows(false), 10);
        assert_eq!(MINI_GEOMETRY.tile_rows(true), 21);
        assert_eq!(std::mem::size_of::<Seg>(), 24);
        assert_eq!(std::mem::size_of::<Tile>(), 8);
        let g = Layer::global(1 << 20);
        assert_eq!(slots_for(g, 1 << 20), 4096);
        assert_eq!(slots_for(g, 1), 1);
        let s = Layer::sliding(1024, 2048);
        assert_eq!(slots_for(s, 1 << 20), 9);
        assert_eq!(s.ring, 3072);
        assert_eq!(Layer::sliding(1024, 65).ring, 1088);
        assert_eq!(s.cache_bytes(8), 3072 * 8 * 256);
        assert_eq!(Layer::global(131073).ring, 131136);
        assert_eq!(MINI_GEOMETRY.partial_bytes(1, 4096), 24 * 4096 * 520);
        assert_eq!(MINI_GEOMETRY.table_bytes(2048), 100_663_296);
        let want = 1.0f32 / (HEAD_DIM as f32).sqrt();
        assert_eq!(SCALE, want);
    }

    #[test]
    fn inkling2_xpu_attention_every_chunk_a_row_reads_has_a_partial_slot_and_a_tiles_blocks_reach_its_last_rows_chunk() {
        // upstream xpu_attention_test.zig:36
        let l = Layer::sliding(1024, 2048);
        for pos in [0usize, 1, 127, 128, 1023, 1024, 1025, 5000, 70001] {
            let lo = (pos + 1).saturating_sub(l.window as usize);
            for c in (lo / l.chunk as usize)..(pos / l.chunk as usize + 1) {
                assert!(partial_slot(l, c, pos).unwrap() < slots_for(l, pos + 1) as usize);
            }
            assert_eq!(
                partial_slot(l, pos / l.chunk as usize + 1, pos),
                None
            );
        }
        for rows in [10u32, 21] {
            for first in 0..3000usize {
                let lo_chunk = (first + 1).saturating_sub(l.window as usize) / l.chunk as usize;
                assert!(
                    ((first + rows as usize - 1) / l.chunk as usize)
                        < lo_chunk + chunk_blocks(l, rows, 9) as usize
                );
            }
        }
        assert_eq!(chunk_blocks(Layer::global(4096), 10, 17), 17);
    }

    #[test]
    fn inkling2_xpu_attention_tiles_hold_the_rows_of_one_segment_and_cover_each_segment() {
        // upstream xpu_attention_test.zig:53
        let mut out: [Tile; 16] = Default::default();
        let segs = [
            Seg {
                row0: 0,
                n: 11,
                p0: 0,
                pad: 0,
                off: 0,
            },
            Seg {
                row0: 11,
                n: 1,
                p0: 900,
                pad: 0,
                off: 1 << 20,
            },
        ];
        let n = tiles(&segs, 10, &mut out).unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            &out[0..3],
            &[
                Tile { seg: 0, row: 0 },
                Tile { seg: 0, row: 10 },
                Tile { seg: 1, row: 0 },
            ]
        );
        assert_eq!(tiles(&segs, 10, &mut out[0..2]), Err(Error::TooManyTiles));
        assert_eq!(tile_count(2048, 21), 98);
        assert!(!is_prompt(32) && is_prompt(33));
    }

    #[test]
    fn inkling2_xpu_attention_a_prompt_window_holds_the_partials_the_buffer_has_at_most_24_tiles_of_21_rows_504_rows_none_if_one_tile_does_not_fit() {
        // upstream xpu_attention_test.zig:64
        assert_eq!(window_tiles(MINI_GEOMETRY, 1 << 30, 9), 24);
        assert_eq!(
            window_tiles(MINI_GEOMETRY, 2 * 21 * 24 * 4096, 4096),
            2
        );
        assert_eq!(
            window_tiles(MINI_GEOMETRY, 2 * 21 * 24 * 4096 + 21 * 24 * 4095, 4096),
            2
        );
        assert_eq!(window_tiles(MINI_GEOMETRY, 21 * 24 * 4096 - 1, 4096), 0);
    }

    #[test]
    fn inkling2_xpu_attention_the_geometry_comes_from_the_config_a_config_other_than_the_compiled_images_is_refused() {
        // upstream xpu_attention_test.zig:71
        let mut text = mini_text();
        let g = Geometry::from_text(text).unwrap();
        assert_eq!(g, MINI_GEOMETRY);
        let keep = text;
        text.global.q += 8;
        assert_eq!(
            Geometry::from_text(text),
            Err(Error::Inkling2Geometry)
        );
        text = keep;
        text.rel_extent = 2048;
        assert_eq!(
            Geometry::from_text(text),
            Err(Error::Inkling2Geometry)
        );
        text = keep;
        text.local.kv = 7;
        text.global.kv = 7;
        assert_eq!(
            Geometry::from_text(text),
            Err(Error::Inkling2Geometry)
        );
        // Small (q 48, kv 8) parses as a config but the image is compiled for Mini's 24 heads: refused, so are its loads
        text = keep;
        text.local.q = 48;
        text.global.q = 48;
        assert_eq!(
            Geometry::from_text(text),
            Err(Error::Inkling2Geometry)
        );
        let small = Geometry {
            heads: 48,
            kv_heads: 8,
            extent: 1024,
        };
        let ctx: u8 = 0;
        assert_eq!(
            Kernels::<Mock>::load(&ctx, b"image", small).err(),
            Some(Error::Inkling2Geometry)
        );
        // a group wider than a decode tile's 32 pairs would make tileRows 0
        assert_eq!(
            (Geometry {
                heads: 264,
                kv_heads: 8,
                extent: 1024
            }).check(),
            Err(Error::Inkling2Geometry)
        );
        assert_eq!(
            (Geometry {
                heads: 24,
                kv_heads: 0,
                extent: 1024
            }).check(),
            Err(Error::Inkling2Geometry)
        );
        assert_eq!(MINI_GEOMETRY.check(), Ok(()));
        // the prep constants of the baseline's launch
        let c = Prep::from_text(keep);
        assert_eq!(
            c,
            Prep {
                qk_clip: 22.627_417_f32,
                rel_clip: 8.0,
                floor: 8192.0,
                alpha: 0.1,
                eps: 1e-6,
            }
        );
    }

    #[test]
    fn inkling2_xpu_attention_the_loader_refuses_an_empty_image_and_names_the_five_kernels_with_their_group_sizes() {
        // upstream xpu_attention_test.zig:193
        MOCK.with(|m| m.borrow_mut().reset());
        let ctx: u8 = 0;
        assert_eq!(
            Kernels::<Mock>::load(&ctx, b"", MINI_GEOMETRY).err(),
            Some(Error::BuiltWithoutKernels)
        );
        assert_eq!(MOCK.with(|m| m.borrow().live_modules), 0);
        let kern = loaded();
        let want = ["ink2_prep", "ink2_rel_table", "ink2_attn", "ink2_attn_pq", "ink2_merge"];
        MOCK.with(|m| {
            let m = m.borrow();
            for (name, i) in want.iter().zip(0..) {
                assert_eq!(m.names[i].as_deref(), Some(*name));
            }
            let locals = [16, 256, 128, 128, 128];
            for i in 0..5 {
                assert_eq!(m.locals[i][0], locals[i]);
            }
        });
        kern.unload();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.live_kernels, 0);
            assert_eq!(m.live_modules, 0);
        });
    }

    #[test]
    fn inkling2_xpu_attention_a_kernel_the_module_lacks_releases_what_was_made() {
        // upstream xpu_attention_test.zig:207
        MOCK.with(|m| {
            let mut m = m.borrow_mut();
            m.reset();
            m.fail_at = 3;
        });
        let ctx: u8 = 0;
        assert_eq!(
            Kernels::<Mock>::load(&ctx, b"image", MINI_GEOMETRY).err(),
            Some(Error::Invalid)
        );
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.live_kernels, 0);
            assert_eq!(m.live_modules, 0);
        });
    }

    #[test]
    fn inkling2_xpu_attention_prep_and_the_bias_table_launch_their_grids_with_the_arguments_in_the_kernels_order() {
        // upstream xpu_attention_test.zig:216
        let kern = loaded();
        let prep_c = Prep::from_text(mini_text());
        let g = Layer::global(8192);
        A::prep(
            &kern,
            0,
            call(5, 1, 4),
            g,
            prep_c,
            [ptr(1), ptr(2), ptr(3), ptr(4)],
            [ptr(5), ptr(6)],
            ptr(7),
            ptr(8),
            NO_CACHE,
        )
        .unwrap();
        A::rel_table(&kern, 0, call(5, 1, 4), ptr(9), ptr(10), ptr(11)).unwrap();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.count, 2);
            let p = &m.launches[0];
            assert_eq!(p.id, 1);
            assert_eq!(p.grid, [5, 40, 1]);
            assert_eq!(p.args.len(), 20);
            for (i, a) in p.args[..6].iter().enumerate() {
                assert_eq!(*a, Arg::Ptr(i + 1));
            }
            assert_eq!(p.args[6], Arg::Ptr(0x1000)); // rpos, rseg, segs
            assert_eq!(p.args[8], Arg::Ptr(0x3000));
            assert_eq!(p.args[9], Arg::Ptr(7)); // q, rel, kc, vc
            assert_eq!(p.args[12], Arg::Ptr(0x6000));
            assert_eq!(p.args[13], Arg::Int(8192)); // ring
            assert_eq!(p.args[14], Arg::Int(1)); // a global layer
            assert_eq!(p.args[16], Arg::Float(8.0));
            assert_eq!(p.args[17], Arg::Float(8192.0));
            assert_eq!(m.launches[1].id, 2);
            assert_eq!(m.launches[1].grid, [120, 1, 1]);
        });
        clear_launches();
        A::prep(
            &kern,
            0,
            call(5, 1, 4),
            Layer::sliding(1024, 5),
            prep_c,
            [ptr(1), ptr(2), ptr(3), ptr(4)],
            [ptr(5), ptr(6)],
            ptr(7),
            ptr(8),
            NO_CACHE,
        )
        .unwrap();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.launches[0].args[14], Arg::Int(0));
        });
    }

    #[test]
    fn inkling2_xpu_attention_a_decode_call_is_one_ink2_attn_over_the_tiles_then_the_merge() {
        // upstream xpu_attention_test.zig:245
        let kern = loaded();
        let sl = Layer::sliding(1024, 8);
        let stride = slots_for(sl, 1);
        clear_launches();
        attend(&kern, call(8, 1, 5000), sl, part(stride, 8 * 24 * stride as usize)).unwrap();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.count, 2);
            let a = &m.launches[0];
            assert_eq!(a.id, 3);
            assert_eq!(a.grid, [1, 8, 10]); // 8 rows: one tile of 10; (9 + 1024) / 128 + 2 blocks
            let want = [
                Arg::Ptr(0x9000),
                Arg::Ptr(0x5000),
                Arg::Ptr(0x6000),
                Arg::Ptr(0xa000),
                Arg::Ptr(0x3000),
                Arg::Ptr(0x4000),
                Arg::Ptr(0x7000),
                Arg::Ptr(0x8000),
                Arg::Int(1088),
                Arg::Int(1024),
                Arg::Int(128),
                Arg::Int(0),
                Arg::Int(9),
                Arg::Float(SCALE),
            ];
            assert_eq!(&a.args[..], &want);
            let mrg = &m.launches[1];
            assert_eq!(mrg.id, 5);
            assert_eq!(mrg.grid, [192, 1, 1]);
            let mw = [
                Arg::Ptr(0x7000),
                Arg::Ptr(0x8000),
                Arg::Ptr(0xb000),
                Arg::Ptr(0xc000),
                Arg::Ptr(0x1000),
                Arg::Ptr(0xd000),
                Arg::Int(1024),
                Arg::Int(128),
                Arg::Int(0),
                Arg::Int(9),
            ];
            assert_eq!(&mrg.args[..], &mw);
        });
        // a global layer takes a block for every chunk of the stride
        clear_launches();
        let g = Layer::global(8192);
        attend(&kern, call(32, 3, 8191), g, part(32, 32 * 24 * 32)).unwrap();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.launches[0].grid, [4, 8, 32]);
            assert_eq!(m.launches[0].id, 3);
        });
    }

    #[test]
    fn inkling2_xpu_attention_a_prompt_runs_ink2_attn_pq_in_windows_each_merged_at_its_own_rows() {
        // upstream xpu_attention_test.zig:270
        let kern = loaded();
        let g = Layer::global(8192);
        let stride: u32 = 32;
        // room for two tiles of 21 rows: 100 rows are 5 tiles, so three windows of 42, 42 and 16 rows
        clear_launches();
        attend(&kern, call(100, 1, 8191), g, part(stride, 2 * 21 * 24 * 32)).unwrap();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.count, 6);
            let grids = [
                [2, 8, 32],
                [1008, 1, 1],
                [2, 8, 32],
                [1008, 1, 1],
                [1, 8, 32],
                [384, 1, 1],
            ];
            let ids = [4usize, 5, 4, 5, 4, 5];
            for i in 0..6 {
                assert_eq!(m.launches[i].grid, grids[i]);
                assert_eq!(m.launches[i].id, ids[i]);
            }
            // the second window starts at tile 2 (16 bytes in), row 42, and its rows' sink, gate, pos and out
            let a = &m.launches[2];
            assert_eq!(a.args[5], Arg::Ptr(0x4000 + 16));
            assert_eq!(a.args[14], Arg::Int(42));
            assert_eq!(a.args.len(), 15);
            let mrg = &m.launches[3];
            assert_eq!(mrg.args[2], Arg::Ptr(0xb000 + 42 * 24 * 2));
            assert_eq!(mrg.args[3], Arg::Ptr(0xc000 + 42 * 24 * 128 * 2));
            assert_eq!(mrg.args[4], Arg::Ptr(0x1000 + 42 * 4));
            assert_eq!(mrg.args[5], Arg::Ptr(0xd000 + 42 * 24 * 128 * 2));
            // the partials start at the buffer's start for every window
            assert_eq!(mrg.args[0], Arg::Ptr(0x7000));
        });
        // a window never passes 24 tiles = 504 rows (window_rows 512 is the cap that count comes from)
        clear_launches();
        let sl = Layer::sliding(1024, 2048);
        attend(&kern, call(1100, 1, 1099), sl, part(9, 1 << 30)).unwrap();
        MOCK.with(|m| {
            let m = m.borrow();
            assert_eq!(m.count, 6); // 53 tiles in windows of 24, 24 and 5
            assert_eq!(m.launches[0].grid[0], 24);
            assert_eq!(m.launches[1].grid[0], 504 * 24);
            assert_eq!(m.launches[4].grid[0], 5);
            assert_eq!(m.launches[5].grid[0], 92 * 24); // the rest: 1100 - 2 x 504 rows
        });
    }

    #[test]
    fn inkling2_xpu_attention_attend_refuses_a_bad_ring_zero_streams_and_short_partials_before_any_launch() {
        // upstream xpu_attention_test.zig:307
        let kern = loaded();
        let mut g = Layer::global(8192);
        g.ring = 8191;
        clear_launches();
        assert_eq!(
            attend(&kern, call(4, 1, 5000), g, part(32, 4 * 24 * 32)),
            Err(Error::Inkling2RingTiles)
        );
        let mut l = Layer::sliding(1024, 4);
        l.ring = 1024; // whole tiles, but four rows' new keys overwrite keys the first row still reads
        assert_eq!(
            attend(&kern, call(4, 1, 5000), l, part(9, 4 * 24 * 9)),
            Err(Error::Inkling2RingShort)
        );
        l.ring = 1088;
        assert_eq!(
            attend(&kern, call(4, 0, 5000), l, part(9, 4 * 24 * 9)),
            Err(Error::Inkling2Streams)
        );
        assert_eq!(
            attend(&kern, call(4, 1, 5000), l, part(8, 4 * 24 * 9)),
            Err(Error::Inkling2Partials)
        );
        assert_eq!(
            attend(&kern, call(4, 1, 5000), l, part(9, 4 * 24 * 9 - 1)),
            Err(Error::Inkling2PartialRoom)
        );
        // a prompt: several streams, a tile table that is not the rows', and a buffer that cannot hold one tile
        let big = Layer::sliding(1024, 100);
        assert_eq!(
            attend(&kern, call(100, 2, 5000), big, part(9, 1 << 30)),
            Err(Error::Inkling2Streams)
        );
        let mut r = call(100, 1, 5000);
        r.n_tiles += 1;
        assert_eq!(
            attend(&kern, r, big, part(9, 1 << 30)),
            Err(Error::Inkling2Tiles)
        );
        assert_eq!(
            attend(&kern, call(100, 1, 5000), big, part(9, 21 * 24 * 9 - 1)),
            Err(Error::Inkling2PartialRoom)
        );
        MOCK.with(|m| assert_eq!(m.borrow().count, 0));
        // a prompt whose segment does not start at row 0 would index partials the merge does not read
        let mut r = call(100, 1, 5000);
        r.row0 = 50;
        assert_eq!(
            attend(&kern, r, big, part(9, 1 << 30)),
            Err(Error::Inkling2PromptRow0)
        );
        // a global ring of 64 holds 64 rows, not 65 (positions 0 and 64 share slot 0); 64 rows: 2 launches
        let mut g64 = Layer::global(64);
        assert_eq!(
            attend(&kern, call(65, 1, 64), g64, part(1, 1 << 30)),
            Err(Error::Inkling2RingShort)
        );
        g64.chunk = GLOBAL_CHUNK;
        attend(&kern, call(64, 1, 63), g64, part(1, 1 << 30)).unwrap();
        attend(&kern, call(100, 1, 5000), big, part(9, 21 * 24 * 9)).unwrap();
        attend(&kern, call(4, 1, 5000), l, part(9, 4 * 24 * 9)).unwrap();
        MOCK.with(|m| assert_eq!(m.borrow().count, 2 * 5 + 2 + 2));
    }
}
