//! Affine lane projections for 1-16 bf16 rows on Metal tensor units. No
//! family or model dependency.
//!
//! Port of `zig/src/core/lane_projection.zig` (384 lines). The refs are the
//! canonical `Ref` (the shape upstream names at lane_projection.zig:138).

pub use crate::moe_route::Ref;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Gpu, Library, Pipeline};

/// Upstream: lane_projection.zig:5-7  the layouts' words (documentation).
pub const WEIGHT_LAYOUT: &str = "u32[N/32][K/group][32][group*bits/32], low-bit-first codes";
pub const REG_LAYOUT: &str = "u32[N/32][K/64][2][32 lanes][4] 4-bit codes, regBlock order";
pub const METADATA_LAYOUT: &str = "bf16[K/group][N][scale,bias]";

/// Upstream: lane_projection.zig:8  Output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Bf16,
    F32,
}

/// Upstream: lane_projection.zig:10  Format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub bits: u8,
    pub group: usize,
}

impl Format {
    /// Upstream: lane_projection.zig:13  validate.
    pub fn validate(&self) -> Result<(), Error> {
        // upstream lane_projection.zig:13 Format.validate: every affine
        // width 2-8 except the unsupported 7-bit packing.
        if !(2..=8).contains(&self.bits) || self.bits == 7 {
            return Err(Error::UnsupportedBits);
        }
        if self.group != 32 && self.group != 64 && self.group != 128 {
            return Err(Error::UnsupportedGroup);
        }
        Ok(())
    }
}

/// Why a layout or a call was refused (upstream's error set).
#[derive(Debug, PartialEq)]
pub enum Error {
    UnsupportedBits,
    UnsupportedGroup,
    UnsupportedCooperativeFormat,
    UnsupportedRegFormat,
    InvalidShape,
    InvalidSchedule,
    InvalidGroupCut,
    PartialOutputNeedsFloat,
    ThreadgroupMemoryLimit,
    InvalidTileRange,
    InvalidStorage,
    OverlappingStorage,
    MisalignedBuffer,
    BufferTooSmall,
    InvalidRows,
    SumsNeedReg,
    TensorUnitsRequired,
    UnsupportedPipelineShape,
    PreparedSumsRequired,
    InvalidOutputStride,
    GpuFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::UnsupportedBits => "unsupported bits",
            Error::UnsupportedGroup => "unsupported group",
            Error::UnsupportedCooperativeFormat => "unsupported cooperative format",
            Error::UnsupportedRegFormat => "unsupported reg format",
            Error::InvalidShape => "invalid shape",
            Error::InvalidSchedule => "invalid schedule",
            Error::InvalidGroupCut => "invalid group cut",
            Error::PartialOutputNeedsFloat => "the partial output needs float",
            Error::ThreadgroupMemoryLimit => "the threadgroup memory passes the limit",
            Error::InvalidTileRange => "invalid tile range",
            Error::InvalidStorage => "invalid storage",
            Error::OverlappingStorage => "overlapping storage",
            Error::MisalignedBuffer => "a buffer is misaligned",
            Error::BufferTooSmall => "a buffer is too small",
            Error::InvalidRows => "invalid rows",
            Error::SumsNeedReg => "the sums need the reg kernel",
            Error::TensorUnitsRequired => "the tensor units are required",
            Error::UnsupportedPipelineShape => "the pipeline's SIMD shape is unsupported",
            Error::PreparedSumsRequired => "the prepared sums need the reg or external-sums kernel",
            Error::InvalidOutputStride => "the output row stride is invalid",
            Error::GpuFailed => "the GPU failed",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// SK, PF and group cuts are fixed per pipeline, never chosen by row count;
/// empty ranges mean all N/32 tiles.
///
/// Upstream: lane_projection.zig:17  Layout.
#[derive(Clone, Copy)]
pub struct Layout<'a> {
    pub n: usize,
    pub k: usize,
    pub format: Format,
    pub sk: usize,
    pub pf: usize,
    pub ranges: &'a [(usize, usize)],
    pub groups: Option<(usize, usize)>,
    pub output: Output,
    /// Prepared sums reuse owned scratch; callers serialize all encodes
    /// using this projection until GPU completion.
    pub precompute_sums: bool,
    pub cooperative: bool,
    /// 4-, 5-, 6-, or 8-bit g64 codes in reg_layout, unpacked into tensor-op
    /// registers.
    pub reg: bool,
    /// Row capacity for reg layouts and opted-in row blocks; cooperative and
    /// scalar layouts take 16.
    pub rows: usize,
    /// Non-reg prompt callers opt into independent 16-row blocks on the
    /// grid's y.
    pub row_blocks: bool,
    /// Elements between output rows (default N): a member of a fused stack
    /// writes its columns of the fused rows.
    pub y_stride: Option<usize>,
    /// Reg layouts: the kernel adds its rows' group sums with the sums pass's
    /// loop (no sums dispatch, same words).
    pub inline_sums: bool,
}

impl Default for Layout<'_> {
    fn default() -> Layout<'static> {
        Layout {
            n: 0,
            k: 0,
            format: Format { bits: 4, group: 64 },
            sk: 1,
            pf: 1,
            ranges: &[],
            groups: None,
            output: Output::Bf16,
            precompute_sums: false,
            cooperative: false,
            reg: false,
            rows: REG_ROWS,
            row_blocks: false,
            y_stride: None,
            inline_sums: false,
        }
    }
}

impl Layout<'_> {
    /// Upstream: lane_projection.zig:17 with defaults — the shape plus the
    /// format, the rest defaulted.
    pub fn new(n: usize, k: usize, bits: u8, group: usize) -> Layout<'static> {
        Layout { n, k, format: Format { bits, group }, ..Default::default() }
    }

    /// Upstream: lane_projection.zig:39  validate.
    pub fn validate(&self) -> Result<(), Error> {
        self.format.validate()?;
        if self.cooperative && self.format.bits != 4 {
            return Err(Error::UnsupportedCooperativeFormat);
        }
        let b = self.format.bits;
        let reg_bits = b == 4 || b == 5 || b == 6 || b == 8;
        if self.reg
            && (self.cooperative
                || !reg_bits
                || self.format.group != 64
                || !self.precompute_sums)
        {
            return Err(Error::UnsupportedRegFormat);
        }
        if (self.cooperative || self.reg) && self.n % 32 != 0 {
            return Err(Error::InvalidShape);
        }
        if let Some(s) = self.y_stride
            && (s < self.n || s > i32::MAX as usize / 16)
        {
            return Err(Error::InvalidOutputStride);
        }
        if self.n == 0
            || self.n % 16 != 0
            || self.k == 0
            || self.k % self.format.group != 0
            || self.n > i32::MAX as usize / 16
            || self.k > i32::MAX as usize / 16
        {
            return Err(Error::InvalidShape);
        }
        if self.sk == 0 || self.sk > 32 || (self.pf != 1 && self.pf != 2) {
            return Err(Error::InvalidSchedule);
        }
        if self.cooperative {
            if self.rows != REG_ROWS {
                return Err(Error::InvalidSchedule);
            }
        } else {
            let floor = if self.reg { REG_ROWS } else { 16 };
            if self.rows < floor || self.rows % 16 != 0 || self.rows > MAX_REG_ROWS {
                return Err(Error::InvalidSchedule);
            }
        }
        let g = self.group_cut();
        if g.1 == 0
            || g.0 >= self.k / self.format.group
            || g.1 > self.k / self.format.group - g.0
        {
            return Err(Error::InvalidGroupCut);
        }
        if self.groups.is_some() && self.output != Output::F32 {
            return Err(Error::PartialOutputNeedsFloat);
        }
        // Conservative declared storage, including the single-SK unused
        // reduction array.
        if self.threadgroup_bytes() > 32768 {
            return Err(Error::ThreadgroupMemoryLimit);
        }
        let mut end: usize = 0;
        for &(r0, r1) in self.ranges {
            if r1 == 0 || r0 < end || r0 >= self.tile_count() || r1 > self.tile_count() - r0 {
                return Err(Error::InvalidTileRange);
            }
            end = r0 + r1;
        }
        let _ = self.n.checked_mul(self.k).ok_or(Error::InvalidShape)?;
        Ok(())
    }

    /// Upstream: lane_projection.zig:63  groupCut.
    pub fn group_cut(&self) -> (usize, usize) {
        self.groups.unwrap_or((0, self.k / self.format.group))
    }

    /// 32-column tiles over N; a last tile of 16 columns is padded with zero
    /// codes and never stored.
    ///
    /// Upstream: lane_projection.zig:64  tileCount.
    pub fn tile_count(&self) -> usize {
        self.n.div_ceil(32)
    }

    /// Upstream: lane_projection.zig:69  tiles.
    pub fn tiles(&self) -> usize {
        if self.ranges.is_empty() {
            return self.tile_count();
        }
        self.ranges.iter().map(|&(_, r1)| r1).sum()
    }

    /// Upstream: lane_projection.zig:74  threadgroupBytes.
    pub fn threadgroup_bytes(&self) -> usize {
        self.sk * 32 * self.format.group
            + (self.sk.saturating_sub(1)).max(1) * 16 * 32 * std::mem::size_of::<f32>()
    }

    /// Upstream: lane_projection.zig:80  weightWords.
    pub fn weight_words(&self) -> usize {
        self.tile_count() * 32 * (self.k / 32) * self.format.bits as usize
    }

    /// MLX's packed W for this layout: N rows of K*bits/32 words.
    ///
    /// Upstream: lane_projection.zig:85  sourceWords.
    pub fn source_words(&self) -> usize {
        self.n * (self.k / 32) * self.format.bits as usize
    }

    /// Upstream: lane_projection.zig:90  metadataElements.
    pub fn metadata_elements(&self) -> usize {
        self.n * (self.k / self.format.group) * 2
    }

    /// Upstream: lane_projection.zig:94  packedBytes.
    pub fn packed_bytes(&self) -> usize {
        self.weight_words() * 4 + self.metadata_elements() * 2
    }
}

/// The kernel source (upstream `kernel_sources.core_lane_projection`).
const CORE_LANE_PROJECTION: &str = include_str!("../../../kernels/metal/core/lane_projection.metal");

/// Upstream: lane_projection.zig:91  source.
pub fn source(l: &Layout<'_>) -> Result<String, Error> {
    l.validate()?;
    let g = l.group_cut();
    let mut text = String::new();
    text.push_str(&format!(
        "#define TF_N {}\n#define TF_K {}\n#define TF_BITS {}\n#define TF_GROUP {}\n#define TF_SK {}\n#define TF_G0 {}\n#define TF_GN {}\n#define TF_PF {}\n#define TF_OUT {}\n",
        l.n,
        l.k,
        l.format.bits,
        l.format.group,
        l.sk,
        g.0,
        g.1,
        l.pf,
        if l.output == Output::F32 { "float" } else { "bfloat" },
    ));
    text.push_str("inline int tf_tile(int j) {\n");
    let mut at: usize = 0;
    for &(r0, r1) in l.ranges {
        text.push_str(&format!(
            "  if (j < {}) return {} + j - {};\n",
            at + r1,
            r0,
            at
        ));
        at += r1;
    }
    text.push_str(if l.ranges.is_empty() {
        "  return j;\n}\n"
    } else {
        "  return 0;\n}\n"
    });
    text.push_str(&format!("#define TF_PRECOMPUTE_SUMS {}\n", l.precompute_sums as u8));
    text.push_str(&format!(
        "#define TF_ROW_BLOCKS {}\n",
        (l.row_blocks && !l.reg && !l.cooperative && l.rows > 16) as u8
    ));
    if l.reg {
        text.push_str("#define TF_REG 1\n");
    }
    if l.inline_sums {
        text.push_str("#define TF_INLINE_SUMS 1\n");
    }
    if let Some(s) = l.y_stride {
        text.push_str(&format!("#define TF_YS {s}\n"));
    }
    text.push_str(CORE_LANE_PROJECTION);
    Ok(text)
}

/// Exact byte copies of MLX affine W, S and B into the kernel's layouts (no
/// dequantization); storage disjoint.
///
/// Upstream: lane_projection.zig:110  pack.
pub fn pack(
    l: &Layout<'_>,
    w: &[u32],
    scales: &[u16],
    biases: &[u16],
    out_w: &mut [u32],
    out_sb: &mut [u16],
) -> Result<(), Error> {
    l.validate()?;
    let ng = l.k / l.format.group;
    let wp = l.format.group * l.format.bits as usize / 32;
    let row_words = l.k / 32 * l.format.bits as usize;
    if w.len() != l.source_words()
        || scales.len() != l.n * ng
        || biases.len() != l.n * ng
        || out_w.len() != l.weight_words()
        || out_sb.len() != l.metadata_elements()
    {
        return Err(Error::InvalidStorage);
    }
    if overlap_bytes(by_u32(w), by_u32(out_w))
        || overlap_bytes(by_u16(scales), by_u32(out_w))
        || overlap_bytes(by_u16(biases), by_u32(out_w))
        || overlap_bytes(by_u16(scales), by_u16(out_sb))
        || overlap_bytes(by_u16(biases), by_u16(out_sb))
        || overlap_bytes(by_u32(out_w), by_u16(out_sb))
    {
        return Err(Error::OverlappingStorage);
    }
    for tile in 0..l.tile_count() {
        for g in 0..ng {
            for col in 0..32 {
                let n = tile * 32 + col;
                let dst = ((tile * ng + g) * 32 + col) * wp;
                if n >= l.n {
                    out_w[dst..dst + wp].fill(0);
                    continue;
                }
                let src = n * row_words + g * wp;
                out_w[dst..dst + wp].copy_from_slice(&w[src..src + wp]);
                let sb = (g * l.n + n) * 2;
                out_sb[sb] = scales[n * ng + g];
                out_sb[sb + 1] = biases[n * ng + g];
            }
        }
    }
    Ok(())
}

fn by_u32(v: &[u32]) -> &[u8] {
    // SAFETY: the slice's own bytes, even length by construction.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 4) }
}

fn by_u16(v: &[u16]) -> &[u8] {
    // SAFETY: the slice's own bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 2) }
}

fn overlap_bytes(a: &[u8], b: &[u8]) -> bool {
    let aa = a.as_ptr() as usize;
    let bb = b.as_ptr() as usize;
    if aa <= bb {
        bb - aa < a.len()
    } else {
        aa - bb < b.len()
    }
}

/// The reg_layout rewrite on the GPU: one library and queue for any number
/// of runs.
///
/// Upstream: lane_projection.zig:163  RegOrder — the host rewrite lives on
/// the port's gpu handle (its queue).
pub struct RegOrder {
    pipe: Pipeline,
    gpu: Box<Gpu>,
}

impl RegOrder {
    /// Upstream: lane_projection.zig:168  init — `core_lane_order`'s
    /// pipeline over a fresh queue.
    pub fn init(device: &Device) -> Result<RegOrder, Error> {
        let lib = Library::from_source(
            device,
            include_str!("../../../kernels/metal/core/lane_order.metal"),
            CompileOptions::mlx(),
        )
        .map_err(|_| Error::GpuFailed)?;
        let pipe = lib
            .pipeline(device, "tf_lane_order", false)
            .map_err(|_| Error::GpuFailed)?;
        // the run's own queue (upstream `device.queue()`)
        Ok(RegOrder { pipe, gpu: Box::new(Gpu::open().ok_or(Error::GpuFailed)?) })
    }

    /// Rewrites tile-order 4-bit g64 words in place into reg_layout and
    /// waits; once per weight, before any reg encode.
    ///
    /// Upstream: lane_projection.zig:180  run.
    pub fn run(&self, jobs: &[Order<'_>]) -> Result<(), Error> {
        for j in jobs {
            if j.n == 0 || j.n % 32 != 0 || j.k == 0 || j.k % 64 != 0 {
                return Err(Error::InvalidShape);
            }
            check_ref(&j.w, j.n * j.k / 2, 4)?;
        }
        let pass = self.gpu.compute_pass();
        let e = pass.encoder();
        e.set_pipeline(&self.pipe);
        for j in jobs {
            e.set_buffer(j.w.buf, j.w.off, 0);
            e.dispatch_groups(
                ((j.n / 32) as u64 * (j.k / 64) as u64, 1, 1),
                (256, 1, 1),
            );
        }
        pass.submit().map_err(|_| Error::GpuFailed)?;
        Ok(())
    }
}

/// Upstream: lane_projection.zig:157  Order.
pub struct Order<'a> {
    pub w: Ref<'a>,
    pub n: usize,
    pub k: usize,
}

/// Upstream: lane_projection.zig:202  regOrder — init and run.
pub fn reg_order(device: &Device, jobs: &[Order<'_>]) -> Result<(), Error> {
    let o = RegOrder::init(device)?;
    o.run(jobs)
}

/// Rewrites host-visible tile-order 8-bit g64 words in place into the 8-bit
/// reg layout (the 4-bit reg order, bytes).
///
/// Upstream: lane_projection.zig:243  regOrder8.
pub fn reg_order8(words: &mut [u32], n: usize, k: usize) -> Result<(), Error> {
    if n == 0 || n % 32 != 0 || k == 0 || k % 64 != 0 || words.len() != n * k / 4 {
        return Err(Error::InvalidShape);
    }
    let mut block = [0u32; 512];
    let mut at: usize = 0;
    while at < words.len() {
        {
            let tiled = &mut words[at..][..512]; // [32 columns][16 words], word i: codes 4i..4i+3
            for lane in 0..32 {
                for w in 0..8 {
                    let col = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1);
                    let first = 2 * (((lane >> 3) & 1) + 4 * (w & 1)) + (lane & 1);
                    let q = w >> 1;
                    let j = 2 * (w & 1);
                    block[(q * 32 + lane) * 4 + j] = tiled[col * 16 + first];
                    block[(q * 32 + lane) * 4 + j + 1] = tiled[col * 16 + first + 4];
                }
            }
        }
        words[at..][..512].copy_from_slice(&block);
        at += 512;
    }
    Ok(())
}

/// Upstream: lane_projection.zig:194  regBlock — reg_layout for one
/// 32-column x 64-code block, in the tensor op's right-input register order
/// (lane_order.metal).
pub fn reg_block(tiled: &[u32; 256], out: &mut [u32; 256]) {
    for (t, o) in out.iter_mut().enumerate() {
        let lane = ((t >> 2) & 31) as u32;
        let w = (4 * (t >> 7) + (t & 3)) as u32;
        let at = ((((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1)) * 8
            + ((lane >> 3) & 1)
            + 4 * (w & 1)) as usize;
        let shift: u32 = 16 * (lane & 1);
        let a = (tiled[at] >> shift) & 0xffff;
        let c = (tiled[at + 2] >> shift) & 0xffff;
        *o = (a & 0xf)
            | ((a >> 4) & 0xf0)
            | ((c & 0xf) << 8)
            | ((c << 4) & 0xf000)
            | (((a >> 4) & 0xf) << 16)
            | (((a >> 8) & 0xf0) << 16)
            | (((c >> 4) & 0xf) << 24)
            | (((c >> 8) & 0xf0) << 24);
    }
}

/// Rows one reg encode takes, as 16-row blocks on the grid's y (a prompt
/// chunk's rows in one weight read).
///
/// Upstream: lane_projection.zig:314  reg_rows.
pub const REG_ROWS: usize = 128;
/// Rows one reg encode may take when its layout says so (`Layout.rows`): a
/// whole prompt chunk in one dispatch.
///
/// Upstream: lane_projection.zig:316  max_reg_rows.
pub const MAX_REG_ROWS: usize = 2048;

/// Group sums of a projection's input: XS[group * stride + row], fp32, each
/// group's values added in order from zero.
///
/// Upstream: lane_projection.zig:300  Sums.
#[derive(Clone, Copy)]
pub struct Sums<'a> {
    pub r: Ref<'a>,
    pub stride: u32,
}

fn check_ref(r: &Ref<'_>, need: usize, alignment: usize) -> Result<(), Error> {
    if r.off % alignment != 0 {
        return Err(Error::MisalignedBuffer);
    }
    let len = r.buf.len();
    if r.off > len || need > len - r.off {
        return Err(Error::BufferTooSmall);
    }
    Ok(())
}

/// Upstream: lane_projection.zig:338  Projection.
pub struct Projection {
    pub pipe: Pipeline,
    pub external_sums: bool,
    pub n: usize,
    pub k: usize,
    pub group_count: usize,
    pub weight_bytes: usize,
    pub metadata_bytes: usize,
    pub output_bytes: usize,
    pub y_stride: usize,
    pub tile_count: usize,
    pub sk: usize,
    pub sums_pipe: Option<Pipeline>,
    pub sums_buffer: Option<Buffer>,
    pub threads_per_slice: usize,
    pub reg: bool,
    pub cooperative: bool,
    /// The kernel adds its own group sums: encode runs no sums pass, and the
    /// sums buffer is only bound.
    pub inline_sums: bool,
    /// Capacity is the reg or opted-in row count on tensor units, otherwise
    /// 16.
    pub max_rows: u32,
    /// A Myelin schedule's 16-row blocks a threadgroup (1, 2 or 4).
    pub row_mult: u8,
    /// Its 32-column tiles a threadgroup (1 or 2).
    pub tile_mult: u8,
    /// Its simdgroups along M a threadgroup (1, 2 or 4).
    pub sg_m: u8,
}

impl Projection {
    /// Upstream: lane_projection.zig:357  init.
    ///
    /// The allocator argument is dropped (`String` cannot fail). The guarded
    /// tensor-unit check and the scalar 6-bit g32 fallback follow upstream.
    pub fn init(device: &Device, l: &Layout<'_>) -> Result<Projection, Error> {
        l.validate()?;
        let units = device.tensor_units();
        if !units
            && (l.format.bits != 6
                || l.format.group != 32
                || l.cooperative
                || l.reg
                || l.precompute_sums)
        {
            return Err(Error::TensorUnitsRequired);
        }
        let capacity: usize = if l.cooperative || !units || (!l.reg && !l.row_blocks) {
            16
        } else {
            l.rows
        };
        let mut kernel_layout = *l;
        if !units && !l.cooperative && !l.reg {
            kernel_layout.rows = capacity;
        }
        let text = source(&kernel_layout)?;
        crate::lane_compile::projection(
            device,
            l,
            &text,
            capacity,
            crate::lane_compile::Schedule::default(),
            None,
        )
    }

    // Upstream `deinit` is the owned drop of the pipeline, sums pipeline and
    // sums buffer.

    /// The compiled kernel (the dense adapters run it on their own
    /// launches; upstream's Projection.pipe field).
    pub fn pipe(&self) -> &tensorfold_metal::Pipeline {
        &self.pipe
    }

    /// Rows one encode takes: the reg or opted-in row count on tensor units,
    /// otherwise 16 (upstream `lane_projection.zig:357  max_rows`).
    pub fn max_rows(&self) -> usize {
        self.max_rows as usize
    }

    /// The group sums pipeline, when the layout precomputes sums
    /// (upstream `lane_projection.zig:349  sums_pipe`).
    pub fn sums_pipe(&self) -> Option<&Pipeline> {
        self.sums_pipe.as_ref()
    }

    /// The precomputed sums scratch (upstream `lane_projection.zig:350
    /// sums_buffer`).
    pub fn sums_buffer(&self) -> Option<&Buffer> {
        self.sums_buffer.as_ref()
    }

    /// Encodes one window; the caller owns buffers through GPU completion
    /// and orders later accesses.
    ///
    /// Upstream: lane_projection.zig:249  encode.
    pub fn encode(
        &self,
        e: &Encoder,
        x: Ref<'_>,
        w: Ref<'_>,
        sb: Ref<'_>,
        y: Ref<'_>,
        rows: u32,
    ) -> Result<(), Error> {
        self.encode_impl(e, x, w, sb, None, y, rows)
    }

    /// Prepared group sums from the input producer: reg or 8-bit g64 lanes,
    /// with no sums dispatch or barrier.
    ///
    /// Upstream: lane_projection.zig:254  encodeSums.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn encode_sums(
        &self,
        e: &Encoder,
        x: Ref<'_>,
        w: Ref<'_>,
        sb: Ref<'_>,
        sums: Sums<'_>,
        y: Ref<'_>,
        rows: u32,
    ) -> Result<(), Error> {
        if !self.reg && !self.external_sums {
            return Err(Error::PreparedSumsRequired);
        }
        if rows == 0 || rows > self.max_rows || sums.stride < rows {
            return Err(Error::InvalidRows);
        }
        check_ref(
            &sums.r,
            ((self.group_count - 1) * sums.stride as usize + rows as usize) * 4,
            4,
        )?;
        self.encode_impl(e, x, w, sb, Some(sums), y, rows)
    }

    /// `tf_lane_sums` of `rows` rows of x into this projection's scratch, and
    /// a barrier; callers order its reuse.
    ///
    /// Upstream: lane_projection.zig:260  encodeOwnSums (through
    /// `lane_sums.zig:10  encode`).
    pub fn encode_own_sums<'a>(
        &'a self,
        e: &Encoder<'_>,
        x: Ref<'_>,
        rows: u32,
    ) -> Result<Sums<'a>, Error> {
        let pipe = self.sums_pipe.as_ref().ok_or(Error::SumsNeedReg)?;
        if rows == 0 || rows > self.max_rows {
            return Err(Error::InvalidRows);
        }
        check_ref(&x, rows as usize * self.k * 2, 2)?;
        let stride: u32 = 16 * rows.div_ceil(16);
        e.set_pipeline(pipe);
        e.set_buffer(x.buf, x.off, 0);
        e.set_value(&(rows as i32), 1);
        let sums_buffer = self.sums_buffer.as_ref().ok_or(Error::SumsNeedReg)?;
        e.set_buffer(sums_buffer, 0, 2);
        e.set_value(&(stride as i32), 3);
        e.dispatch(
            ((stride as usize * self.group_count) as u64, 1, 1),
            (256, 1, 1),
        );
        e.barrier();
        Ok(Sums { r: Ref { buf: sums_buffer, off: 0 }, stride })
    }

    /// Upstream: lane_projection.zig:265  encodeImpl.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    fn encode_impl(
        &self,
        e: &Encoder,
        x: Ref<'_>,
        w: Ref<'_>,
        sb: Ref<'_>,
        given: Option<Sums<'_>>,
        y: Ref<'_>,
        rows: u32,
    ) -> Result<(), Error> {
        if rows == 0 || rows > self.max_rows {
            return Err(Error::InvalidRows);
        }
        let blocks = (rows as usize).div_ceil(16);
        let stride: u32 = match given {
            Some(g) => g.stride,
            None => (16 * blocks) as u32,
        };
        check_ref(&x, rows as usize * self.k * 2, 2)?;
        check_ref(&w, self.weight_bytes, if self.reg { 16 } else { 8 })?;
        check_ref(&sb, self.metadata_bytes, 16)?;
        check_ref(
            &y,
            ((rows as usize - 1) * self.y_stride + self.n) * self.output_bytes,
            self.output_bytes,
        )?;
        if given.is_none() && !self.inline_sums && self.sums_pipe.is_some() {
            let _ = self.encode_own_sums(e, x, rows)?;
        }
        e.set_pipeline(&self.pipe);
        e.set_buffer(x.buf, x.off, 0);
        e.set_buffer(w.buf, w.off, 1);
        e.set_buffer(sb.buf, sb.off, 2);
        let dims = [rows as i32, stride as i32];
        e.set_value(&dims, 3);
        e.set_buffer(y.buf, y.off, 4);
        if let Some(g) = given {
            e.set_buffer(g.r.buf, g.r.off, 5);
        } else if let Some(buffer) = &self.sums_buffer {
            e.set_buffer(buffer, 0, 5);
        }
        let gx = self.tile_count.div_ceil(self.tile_mult as usize);
        let gy = if self.cooperative {
            1
        } else {
            blocks.div_ceil(self.row_mult as usize)
        };
        e.dispatch_groups(
            (gx as u64, gy as u64, 1),
            (
                (self.threads_per_slice * self.sk * self.sg_m as usize) as u64,
                1,
                1,
            ),
        );
        if given.is_none() && self.sums_buffer.is_some() && !self.inline_sums {
            e.barrier();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: lane_projection.zig:305  "layouts reject unsupported
    /// formats, schedules, cuts and overlapping tile reads".
    #[test]
    fn layouts_reject_unsupported_formats_schedules_cuts_and_overlapping_tile_reads() {
        let good = Layout::new(64, 256, 4, 64);
        let s = source(&good).unwrap();
        assert!(s.contains("#define TF_BITS 4\n#define TF_GROUP 64\n"));
        let mut bad = Layout::new(64, 256, 4, 64);
        bad.format.bits = 7;
        assert_eq!(Err(Error::UnsupportedBits), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.format.group = 16;
        assert_eq!(Err(Error::UnsupportedGroup), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.n = 33;
        assert_eq!(Err(Error::InvalidShape), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.k = 96;
        assert_eq!(Err(Error::InvalidShape), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.sk = 0;
        assert_eq!(Err(Error::InvalidSchedule), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.sk = 32;
        assert_eq!(Err(Error::ThreadgroupMemoryLimit), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.pf = 3;
        assert_eq!(Err(Error::InvalidSchedule), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.groups = Some((3, 2));
        assert_eq!(Err(Error::InvalidGroupCut), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.groups = Some((0, 2));
        assert_eq!(Err(Error::PartialOutputNeedsFloat), bad.validate());
        bad = Layout::new(64, 256, 4, 64);
        bad.ranges = &[(0, 1), (0, 1)];
        assert_eq!(Err(Error::InvalidTileRange), bad.validate());
    }

    /// Upstream: `lane_projection_test.zig:7`'s y-stride, 16-row and
    /// width/reg-schedule walks (source defines and validate refusals).
    #[test]
    fn y_stride_row_blocks_and_reg_widths_follow_upstream_validation() {
        let good = Layout::new(64, 256, 4, 64);
        let s = source(&good).unwrap();
        let head = &s[..s.len() - CORE_LANE_PROJECTION.len()];
        assert!(!head.contains("TF_YS"));
        let mut narrow = good;
        narrow.y_stride = Some(96);
        assert!(source(&narrow).unwrap().contains("#define TF_YS 96\n"));
        narrow.y_stride = Some(63);
        assert_eq!(Err(Error::InvalidOutputStride), narrow.validate());
        let mut n48 = Layout::new(48, 256, 4, 64);
        n48.ranges = &[(1, 1)];
        assert_eq!(Ok(()), n48.validate());
        assert_eq!(2, n48.tile_count());
        n48.cooperative = true;
        assert_eq!(Err(Error::InvalidShape), n48.validate());
        n48.cooperative = false;
        n48.reg = true;
        n48.precompute_sums = true;
        assert_eq!(Err(Error::InvalidShape), n48.validate());
        let mut bits = good;
        bits.reg = true;
        bits.precompute_sums = true;
        for b in [4u8, 5, 6, 8] {
            bits.format.bits = b;
            assert_eq!(Ok(()), bits.validate());
        }
        for b in [2u8, 3] {
            bits.format.bits = b;
            assert_eq!(Err(Error::UnsupportedRegFormat), bits.validate());
        }
        bits.format = Format { bits: 4, group: 128 };
        assert_eq!(Err(Error::UnsupportedRegFormat), bits.validate());
        let mut rows = Layout::new(64, 256, 4, 64);
        rows.rows = 64;
        rows.row_blocks = true;
        let src = source(&rows).unwrap();
        assert!(src.contains("#define TF_ROW_BLOCKS 1\n"));
        rows.rows = 16;
        assert!(source(&rows).unwrap().contains("#define TF_ROW_BLOCKS 0\n"));
        let mut inline = good;
        inline.reg = true;
        inline.precompute_sums = true;
        inline.inline_sums = true;
        assert!(source(&inline).unwrap().contains("#define TF_INLINE_SUMS 1\n"));
    }

    /// Upstream: lane_projection.zig:334  "every affine layout packs raw
    /// words and metadata without changing their bits".
    #[test]
    fn every_affine_layout_packs_raw_words_and_metadata_without_changing_their_bits() {
        for bits in [4u8, 6, 8] {
            for group in [32usize, 64, 128] {
                let l = Layout::new(64, 2 * group, bits, group);
                let mut w = vec![0u32; l.weight_words()];
                let mut s = vec![0u16; 128];
                let mut b = vec![0u16; 128];
                let mut pw = vec![0u32; w.len()];
                let mut sb = vec![0u16; 256];
                for (i, v) in w.iter_mut().enumerate() {
                    *v = (i as u32).wrapping_mul(0x9e37_79b9);
                }
                for (i, v) in s.iter_mut().enumerate() {
                    *v = i as u16;
                }
                for (i, v) in b.iter_mut().enumerate() {
                    *v = (65535 - i) as u16;
                }
                pack(&l, &w, &s, &b, &mut pw, &mut sb).unwrap();
                let wp = group * bits as usize / 32;
                for n in 0..64 {
                    for g in 0..2 {
                        let src = (n * 2 + g) * wp;
                        let dst = (((n / 32) * 2 + g) * 32 + n % 32) * wp;
                        assert_eq!(&w[src..src + wp], &pw[dst..dst + wp]);
                        assert_eq!(s[n * 2 + g], sb[(g * 64 + n) * 2]);
                        assert_eq!(b[n * 2 + g], sb[(g * 64 + n) * 2 + 1]);
                    }
                }
                assert_eq!(Err(Error::InvalidStorage), pack(&l, &w[1..], &s, &b, &mut pw, &mut sb));
                // the overlap: the pack's own source and destination the
                // same words — a raw-aliased call the port checks by value
                {
                    let w_ptr = w.as_ptr() as *mut u32;
                    // SAFETY: the two spans alias by construction; the pack
                    // reads before any write refuses them.
                    let aliased = unsafe { std::slice::from_raw_parts_mut(w_ptr, w.len()) };
                    assert_eq!(Err(Error::OverlappingStorage), pack(&l, &w, &s, &b, aliased, &mut sb));
                }
            }
        }
    }

    /// Upstream: `lane_projection_test.zig:64` "every width, group and
    /// 16-row member packs ... zero padding without changing a bit" (the
    /// 48-row last tile's zero pad and source/weight word split).
    #[test]
    fn a_16_row_member_pads_its_last_tile_with_zero_codes() {
        let l = Layout::new(48, 128, 4, 64);
        let mut w = vec![0u32; l.source_words()];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(0x9e37_79b9) | 1;
        }
        let scales = vec![1u16; l.n * 2];
        let biases = vec![2u16; l.n * 2];
        let mut out_w = vec![0xffff_ffffu32; l.weight_words()];
        let mut out_sb = vec![0u16; l.metadata_elements()];
        pack(&l, &w, &scales, &biases, &mut out_w, &mut out_sb).unwrap();
        let ng = l.k / 64;
        let wp = 64 * 4 / 32;
        let row_words = 128 / 32 * 4;
        for n in 0..64 {
            let tile = n / 32;
            let col = n % 32;
            for g in 0..ng {
                let dst = ((tile * ng + g) * 32 + col) * wp;
                if n < l.n {
                    let src = n * row_words + g * wp;
                    assert_eq!(&out_w[dst..dst + wp], &w[src..src + wp]);
                } else {
                    assert_eq!(&out_w[dst..dst + wp], &vec![0u32; wp][..]);
                }
            }
        }
    }

    /// Upstream: lane_projection.zig:366  "reg order puts every code in the
    /// tensor op's right-input register for its lane".
    #[test]
    fn reg_order_puts_every_code_in_the_tensor_ops_right_input_register_for_its_lane() {
        let mut tiled = [0u32; 256];
        for (i, v) in tiled.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(0x7f4a_7c15);
        }
        let mut out = [0u32; 256];
        reg_block(&tiled, &mut out);
        for lane in 0..32usize {
            for w in 0..8usize {
                for j in 0..8usize {
                    // lane l's register 16 kc + 4 nj + e: K 4(l&1) + 8(l>>3&1) + 16 kc + e, column (l>>1&3) + 4(l>>4&1) + 8 nj
                    let q = j & 3;
                    let k = 4 * (lane & 1)
                        + 8 * ((lane >> 3) & 1)
                        + 16 * (2 * (w & 1) + (q >> 1))
                        + 2 * (q & 1)
                        + (j >> 2);
                    let col = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * (w >> 1);
                    let want = (tiled[col * 8 + k / 8] >> (4 * (k % 8))) & 15;
                    let got = (out[(w >> 2) * 128 + lane * 4 + (w & 3)] >> (4 * j)) & 15;
                    assert_eq!(want, got, "lane {lane} w {w} j {j}");
                }
            }
        }
        let mut bad = Layout::new(64, 256, 4, 64);
        bad.reg = true;
        assert_eq!(Err(Error::UnsupportedRegFormat), bad.validate());
        bad.precompute_sums = true;
        bad.validate().unwrap();
        bad.format.group = 128;
        assert_eq!(Err(Error::UnsupportedRegFormat), bad.validate());
    }

    /// The port's own live gate: the projection compiles on this GPU's
    /// tensor units and encodes a row against the host's exact sums (the
    /// affine form: s·codes + b, codes low-bit-first).
    #[test]
    fn the_projection_compiles_and_encodes_against_the_hosts_sums() {
        // the lane projections run on the tensor units alone (the M5 and
        // later, upstream's TensorUnitsRequired); older GPUs skip
        let Some(gpu) = Gpu::open() else {
            return;
        };
        if !gpu.device().tensor_units() {
            return;
        }
        let device = gpu.device();
        let l = Layout::new(64, 128, 4, 64);
        let proj = Projection::init(device, &l).unwrap();
        assert_eq!(l.tiles(), proj.tile_count);
        // the storage: packed weights, metadata, one row of x, y
        let mut w = vec![0u32; l.weight_words()];
        let mut s = vec![0u16; l.n * (l.k / 64)];
        let mut b = vec![0u16; l.n * (l.k / 64)];
        let mut pw = vec![0u32; w.len()];
        let mut sb = vec![0u16; l.metadata_elements()];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(0x9e37_79b9);
        }
        for (i, v) in s.iter_mut().enumerate() {
            *v = 0x3c00 + i as u16; // bf16 near 1
        }
        for (i, v) in b.iter_mut().enumerate() {
            *v = (-(i as i32) as u16).wrapping_add(31);
        }
        pack(&l, &w, &s, &b, &mut pw, &mut sb).unwrap();
        let x_row: Vec<u16> = (0..l.k).map(|i| (0x3c00u16).wrapping_add(i as u16)).collect();
        let w_buf = gpu.buffer_with_data(by_u32(&pw));
        let sb_buf = gpu.buffer_with_data(by_u16(&sb));
        let x_buf = gpu.buffer_with_data(by_u16(&x_row));
        let y_buf = gpu.buffer_with_len(proj.output_bytes * l.n);
        {
            let pass = gpu.compute_pass();
            let enc = pass.encoder();
            proj.encode(
                &enc,
                Ref::whole(&x_buf),
                Ref::whole(&w_buf),
                Ref::whole(&sb_buf),
                Ref::whole(&y_buf),
                1,
            )
            .unwrap();
            pass.submit().unwrap();
        }
        // the host's exact sums per output n
        // SAFETY: the pass above waited.
        let y = unsafe { std::slice::from_raw_parts(y_buf.as_ptr().cast::<u16>(), l.n) };
        for n in 0..l.n {
            let mut sum: f64 = 0.0;
            for g in 0..l.k / 64 {
                let mut dot: f64 = 0.0;
                let mut xs: f64 = 0.0;
                let scale = f32::from_bits((sb[(g * l.n + n) * 2] as u32) << 16) as f64;
                let bias = f32::from_bits((sb[(g * l.n + n) * 2 + 1] as u32) << 16) as f64;
                for j in 0..64 {
                    let k = g * 64 + j;
                    let qv =
                        (pw[((n / 32) * (l.k / 32) * 4 + g * 64) * 4 + (n % 32) * 4 + j / 8] >> (4 * (j % 8))) & 15;
                    let xv = f32::from_bits((x_row[k] as u32) << 16) as f64;
                    dot += qv as f64 * xv;
                    xs += xv;
                }
                sum += scale * dot + bias * xs;
            }
            let got = f32::from_bits((y[n] as u32) << 16) as f64;
            assert!(
                (got - sum).abs() <= sum.abs() / 128.0 + 4e-6 * (sum.abs() * 143.0),
                "n {n}: got {got} want {sum}"
            );
        }
    }
}
