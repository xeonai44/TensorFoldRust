//! Borrowed resident EXL3 projections; fixed tiles keep each row independent of
//! its surrounding window.
//!
//! Port of `zig/src/core/exl3_projection.zig` (528 lines), with its units
//! helpers in [`crate::exl3_projection_units`], the gate/up SwiGLU epilogue in
//! [`crate::exl3_gate_up`], the resident loader in [`crate::exl3_metal_load`],
//! and the serial one-row reference in [`crate::exl3_projection_row_ref`].
//! The views own a cloned Metal buffer handle (the port's `Buffer` is a
//! retaining value copy), matching upstream's `mtl.Buffer` value semantics.

use crate::exl3_format::Width;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

pub use crate::exl3_format as format;
pub use crate::exl3_format::Codebook;
pub use crate::exl3_gate_up as gate_up;
pub use crate::exl3_load as checkpoint;
pub use crate::exl3_metal_load as load;
pub use crate::exl3_projection_decode as decoder;
pub use crate::exl3_projection_row_ref as row_ref;

/// The combined kernel source: `exl3_projection.metal` then `exl3_rows.metal`.
///
/// Upstream: `kernel_sources.core_exl3_rows`.
pub const SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exl3_projection.metal"),
    include_str!("../../../kernels/metal/core/exl3_rows.metal"),
);

/// Why a projection, its views or its pipelines refused (upstream's error
/// names, plus the pipeline compile/load message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream `error.UnsupportedExl3Shape`.
    UnsupportedExl3Shape,
    /// Upstream `error.InvalidExl3Shape` (`encodeRotateIndexed`).
    InvalidExl3Shape,
    /// Upstream `error.UnsupportedExl3Width`.
    UnsupportedExl3Width,
    /// Upstream `error.InvalidExl3Stride`.
    InvalidExl3Stride,
    /// Upstream `error.Overflow`.
    Overflow,
    /// Upstream `error.InvalidExl3Rows`.
    InvalidExl3Rows,
    /// Upstream `error.InvalidExl3View`.
    InvalidExl3View,
    /// Upstream `error.AliasedExl3View`.
    AliasedExl3View,
    /// Upstream `error.InvalidExl3Repeat`.
    InvalidExl3Repeat,
    /// Upstream `error.InvalidExl3Capacity`.
    InvalidExl3Capacity,
    /// Upstream `error.InvalidExl3GroupedRows`.
    InvalidExl3GroupedRows,
    /// Upstream `error.InvalidExl3Experts`.
    InvalidExl3Experts,
    /// Upstream `error.Exl3UnitsUnaligned`.
    Exl3UnitsUnaligned,
    /// Upstream `error.UnsupportedExl3Simd`.
    UnsupportedExl3Simd,
    /// Upstream `error.Exl3GateUpShape` (raised by [`gate_up`]).
    Exl3GateUpShape,
    /// Upstream `error.InvalidExl3GateUpRows` (raised by [`gate_up`]).
    InvalidExl3GateUpRows,
    /// The Metal library or a pipeline refused to compile/load.
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidExl3Shape => f.write_str("InvalidExl3Shape"),
            Error::UnsupportedExl3Shape => f.write_str("UnsupportedExl3Shape"),
            Error::UnsupportedExl3Width => f.write_str("UnsupportedExl3Width"),
            Error::InvalidExl3Stride => f.write_str("InvalidExl3Stride"),
            Error::Overflow => f.write_str("Overflow"),
            Error::InvalidExl3Rows => f.write_str("InvalidExl3Rows"),
            Error::InvalidExl3View => f.write_str("InvalidExl3View"),
            Error::AliasedExl3View => f.write_str("AliasedExl3View"),
            Error::InvalidExl3Repeat => f.write_str("InvalidExl3Repeat"),
            Error::InvalidExl3Capacity => f.write_str("InvalidExl3Capacity"),
            Error::InvalidExl3GroupedRows => f.write_str("InvalidExl3GroupedRows"),
            Error::InvalidExl3Experts => f.write_str("InvalidExl3Experts"),
            Error::Exl3UnitsUnaligned => f.write_str("Exl3UnitsUnaligned"),
            Error::UnsupportedExl3Simd => f.write_str("UnsupportedExl3Simd"),
            Error::Exl3GateUpShape => f.write_str("Exl3GateUpShape"),
            Error::InvalidExl3GateUpRows => f.write_str("InvalidExl3GateUpRows"),
            Error::Compile(e) => write!(f, "compile: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// A buffer and a byte offset into it (upstream `exl3_projection.zig:14 View`).
#[derive(Clone)]
pub struct View {
    pub buffer: Buffer,
    pub offset: usize,
}

impl View {
    /// The view over a cloned buffer handle.
    pub fn new(buffer: &Buffer, offset: usize) -> View {
        View {
            buffer: buffer.clone(),
            offset,
        }
    }

    /// The whole buffer from offset zero.
    pub fn whole(buffer: &Buffer) -> View {
        View::new(buffer, 0)
    }
}

/// How `suh`/`svh` are stored (upstream `exl3_projection.zig:18 ScaleFormat`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScaleFormat {
    #[default]
    F16,
    PackedSigns,
}

/// The output element type (upstream `exl3_projection.zig:19 Output`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Output {
    #[default]
    Bf16,
    F32,
}

fn codebook_int(codebook: Codebook) -> u32 {
    // Upstream `@backingInt(Codebook)`: inst3 = 0, mcg = 1, mul1 = 2.
    match codebook {
        Codebook::Inst3 => 0,
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    }
}

/// W[K,N] stored as trellis[K/16,N/16,8*width.halves] int16, not a
/// conventional [N,K] matrix (upstream `exl3_projection.zig:22 Matrix`).
#[derive(Clone)]
pub struct Matrix {
    pub trellis: View,
    pub suh: View,
    pub svh: View,
    pub bias: Option<View>,
    pub k: usize,
    pub n: usize,
    pub width: Width,
    pub codebook: Codebook,
    pub suh_format: ScaleFormat,
    pub svh_format: ScaleFormat,
    /// Byte strides between tiles; zero derives the checkpoint's stored K-major layout.
    pub tile_k_stride: usize,
    pub tile_n_stride: usize,
}

// These free helpers are the geometry half of `Matrix::validate` and
// `Matrix::storageBytes`, split out so tests can exercise them without Metal
// buffers (upstream constructs a `Matrix` with `undefined` views).

fn tile_bytes_of(width: Width) -> usize {
    width.tile_words() * 2
}

fn n_stride_of(width: Width, tile_n_stride: usize) -> usize {
    if tile_n_stride == 0 {
        tile_bytes_of(width)
    } else {
        tile_n_stride
    }
}

fn k_stride_of(
    n: usize,
    width: Width,
    tile_k_stride: usize,
    tile_n_stride: usize,
) -> Result<usize, Error> {
    if tile_k_stride == 0 {
        (n / 16)
            .checked_mul(n_stride_of(width, tile_n_stride))
            .ok_or(Error::Overflow)
    } else {
        Ok(tile_k_stride)
    }
}

fn validate_geometry(
    k: usize,
    n: usize,
    width: Width,
    codebook: Codebook,
    tile_k_stride: usize,
    tile_n_stride: usize,
) -> Result<(), Error> {
    shape(k, n)?;
    if width.halves < 2
        || width.halves > 16
        || (width.is_half() && (codebook != Codebook::Mul1 || width.halves > 7))
    {
        return Err(Error::UnsupportedExl3Width);
    }
    let n_stride = n_stride_of(width, tile_n_stride);
    let row_bytes = (n / 16).checked_mul(n_stride).ok_or(Error::Overflow)?;
    let k_stride = if tile_k_stride == 0 {
        row_bytes
    } else {
        tile_k_stride
    };
    if n_stride < tile_bytes_of(width)
        || n_stride % 2 != 0
        || k_stride < row_bytes
        || k_stride % 2 != 0
    {
        return Err(Error::InvalidExl3Stride);
    }
    Ok(())
}

fn storage_bytes_for(
    k: usize,
    n: usize,
    width: Width,
    codebook: Codebook,
    tile_k_stride: usize,
    tile_n_stride: usize,
) -> Result<usize, Error> {
    validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride)?;
    let last_k = (k / 16 - 1)
        .checked_mul(k_stride_of(n, width, tile_k_stride, tile_n_stride)?)
        .ok_or(Error::Overflow)?;
    let last_n = (n / 16 - 1)
        .checked_mul(n_stride_of(width, tile_n_stride))
        .ok_or(Error::Overflow)?;
    last_k
        .checked_add(last_n)
        .and_then(|v| v.checked_add(tile_bytes_of(width)))
        .ok_or(Error::Overflow)
}

impl Matrix {
    /// The matrix with upstream's field defaults for the optional bias,
    /// `.mul1` codebook, fp16 scales and derived tile strides.
    pub fn new(
        trellis: View,
        suh: View,
        svh: View,
        k: usize,
        n: usize,
        width: Width,
        codebook: Codebook,
    ) -> Matrix {
        Matrix {
            trellis,
            suh,
            svh,
            bias: None,
            k,
            n,
            width,
            codebook,
            suh_format: ScaleFormat::F16,
            svh_format: ScaleFormat::F16,
            tile_k_stride: 0,
            tile_n_stride: 0,
        }
    }

    /// Upstream: `exl3_projection.zig:37  pub fn validate`.
    pub fn validate(&self) -> Result<(), Error> {
        validate_geometry(
            self.k,
            self.n,
            self.width,
            self.codebook,
            self.tile_k_stride,
            self.tile_n_stride,
        )
    }

    /// Upstream: `exl3_projection.zig:48  pub fn tileBytes`.
    pub fn tile_bytes(&self) -> usize {
        tile_bytes_of(self.width)
    }

    /// Upstream: `exl3_projection.zig:51  pub fn nStride`.
    pub fn n_stride(&self) -> usize {
        n_stride_of(self.width, self.tile_n_stride)
    }

    /// Upstream: `exl3_projection.zig:54  pub fn kStride`.
    pub fn k_stride(&self) -> Result<usize, Error> {
        k_stride_of(self.n, self.width, self.tile_k_stride, self.tile_n_stride)
    }

    /// Upstream: `exl3_projection.zig:57  pub fn storageBytes`.
    pub fn storage_bytes(&self) -> Result<usize, Error> {
        storage_bytes_for(
            self.k,
            self.n,
            self.width,
            self.codebook,
            self.tile_k_stride,
            self.tile_n_stride,
        )
    }

    /// Upstream: `exl3_projection.zig:63  fn checkStorage`.
    fn check_storage(&self) -> Result<usize, Error> {
        let bytes = self.storage_bytes()?;
        let scale_divisor = |f: ScaleFormat| match f {
            ScaleFormat::PackedSigns => 16,
            ScaleFormat::F16 => 1,
        };
        let suh_bytes =
            self.k.checked_mul(2).ok_or(Error::Overflow)? / scale_divisor(self.suh_format);
        let svh_bytes =
            self.n.checked_mul(2).ok_or(Error::Overflow)? / scale_divisor(self.svh_format);
        check(&self.trellis, bytes, 2)?;
        check(&self.suh, suh_bytes, 2)?;
        check(&self.svh, svh_bytes, 2)?;
        if let Some(b) = &self.bias {
            let bias_bytes = self.n.checked_mul(2).ok_or(Error::Overflow)?;
            check(b, bias_bytes, 2)?;
        }
        Ok(bytes)
    }
}

/// Individual expert filtering reads u32 IDs on GPU; repeat top-k slots share
/// one input row (upstream `exl3_projection.zig:74 Routes`).
#[derive(Clone)]
pub struct Routes {
    pub ids: View,
    pub expert_id: u32,
    pub repeat: usize,
}

impl Routes {
    /// Routes for `ids` with upstream's defaults: expert 0, repeat 1.
    pub fn new(ids: View) -> Routes {
        Routes {
            ids,
            expert_id: 0,
            repeat: 1,
        }
    }
}

/// Strides are elements, X is BF16, IDs are u32[count]. Gather/scatter IDs must
/// be in bounds and outputs unique (upstream `exl3_projection.zig:77 Rows`).
#[derive(Clone)]
pub struct Rows {
    pub count: usize,
    pub x_stride: usize,
    pub y_stride: usize,
    pub output: Output,
    pub input_ids: Option<View>,
    pub output_ids: Option<View>,
    /// Required with a corresponding ID map; callers guarantee IDs below these capacities and unique output IDs.
    pub input_rows: usize,
    pub output_rows: usize,
    pub routes: Option<Routes>,
    /// Caller-prepared eight-row tiles, same expert per tile; maxInt(u32) padding must follow valid rows.
    pub grouped: bool,
}

impl Default for Rows {
    fn default() -> Rows {
        Rows {
            count: 0,
            x_stride: 0,
            y_stride: 0,
            output: Output::Bf16,
            input_ids: None,
            output_ids: None,
            input_rows: 0,
            output_rows: 0,
            routes: None,
            grouped: false,
        }
    }
}

/// Metal 3 / tier-2 argument-buffer ABI; borrowed pointers remain resident
/// until the encoded work completes (upstream `exl3_projection.zig:93
/// ExpertDescriptor`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertDescriptor {
    pub trellis: u64,
    pub suh: u64,
    pub svh: u64,
    pub bias: u64,
    pub tile_k_stride: u64,
    pub tile_n_stride: u64,
    pub halves: u32,
    pub codebook: u32,
    pub suh_signs: u32,
    pub svh_signs: u32,
    pub has_bias: u32,
    pub reserved: u32,
}

/// Populate a caller-owned shared descriptor table once; no weight copying,
/// packing or dequantization (upstream `exl3_projection.zig:109 descriptor`).
pub fn descriptor(m: &Matrix) -> Result<ExpertDescriptor, Error> {
    let _ = m.check_storage()?;
    Ok(ExpertDescriptor {
        trellis: address(&m.trellis)?,
        suh: address(&m.suh)?,
        svh: address(&m.svh)?,
        bias: match &m.bias {
            Some(v) => address(v)?,
            None => 0,
        },
        tile_k_stride: m.k_stride()? as u64,
        tile_n_stride: m.n_stride() as u64,
        halves: u32::from(m.width.halves),
        codebook: codebook_int(m.codebook),
        suh_signs: u32::from(m.suh_format == ScaleFormat::PackedSigns),
        svh_signs: u32::from(m.svh_format == ScaleFormat::PackedSigns),
        has_bias: u32::from(m.bias.is_some()),
        reserved: 0,
    })
}

fn address(v: &View) -> Result<u64, Error> {
    let off = u64::try_from(v.offset).map_err(|_| Error::Overflow)?;
    v.buffer
        .gpu_address()
        .checked_add(off)
        .ok_or(Error::Overflow)
}

/// Call once per encoder for indirectly addressed matrices, unless the caller
/// declares them via residency sets (upstream `exl3_projection.zig:131
/// useMatrix`).
pub fn use_matrix(e: &Encoder<'_>, m: &Matrix) {
    // MTLResourceUsage.read = 1.
    const READ: usize = 1;
    e.use_resource(&m.trellis.buffer, READ);
    e.use_resource(&m.suh.buffer, READ);
    e.use_resource(&m.svh.buffer, READ);
    if let Some(b) = &m.bias {
        e.use_resource(&b.buffer, READ);
    }
}

/// Common K,N; descriptor weights must remain resident and disjoint from
/// writable views through completion (upstream `exl3_projection.zig:139
/// Experts`).
#[derive(Clone)]
pub struct Experts {
    pub descriptors: View,
    pub count: usize,
    pub k: usize,
    pub n: usize,
}

/// The compiled projection kernels and their shared codebook LUT (upstream
/// `exl3_projection.zig:141 Pipelines`).
pub struct Pipelines {
    pub rotate_in: Pipeline,
    pub matmul: Pipeline,
    pub rotate_out: Pipeline,
    pub prefill: Option<Pipeline>,
    /// One unrouted row; none sends it through `matmul`, whose bits it equals.
    pub row: Option<Pipeline>,
    /// 2 to 16 unrouted rows, one pipeline a group of `row_groups`, bit-equal to `matmul`; none keeps them on it.
    pub rows: Option<[Pipeline; ROW_GROUPS.len()]>,
    /// The GPU's core count (machine.zig's gpu-core-count), which `takesRows` sizes 3 to 16 rows by; 0 sends 2 only.
    pub gpu_cores: u32,
    /// Decode-path matmul for singly routed rows (indexed == 1); absent when the device refuses it.
    pub route32: Option<Pipeline>,
    /// fp16 codebook values for every 16-bit state, three books back to back; matches tf_exl3_value bit-exact.
    pub lut: Buffer,
}

impl Pipelines {
    /// Two rows always; 3 to 16 while `matmul` launches under 12 simdgroups a
    /// core (M4 Pro and M5 Ultra crossover) (upstream `exl3_projection.zig:158
    /// takesRows`).
    pub fn takes_rows(&self, n: usize, count: usize) -> bool {
        takes_rows_with(self.rows.is_some(), self.gpu_cores, n, count)
    }

    /// Upstream: `exl3_projection.zig:163  pub fn load`.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let rotate_in = lib
            .pipeline(device, "tf_exl3_rotate_in", false)
            .map_err(Error::Compile)?;
        let matmul = lib
            .pipeline(device, "tf_exl3_matmul_hoisted", false)
            .map_err(Error::Compile)?;
        let rotate_out = lib
            .pipeline(device, "tf_exl3_rotate_out", false)
            .map_err(Error::Compile)?;
        let one = lib
            .pipeline(device, "tf_exl3_matmul_row", false)
            .map_err(Error::Compile)?;
        let mut many = Vec::with_capacity(ROW_GROUPS.len());
        for g in ROW_GROUPS {
            let mut buf = [0u8; 32];
            let name = g.name(&mut buf);
            many.push(lib.pipeline(device, name, false).map_err(Error::Compile)?);
        }
        let many: [Pipeline; ROW_GROUPS.len()] = match many.try_into() {
            Ok(many) => many,
            Err(_) => return Err(Error::UnsupportedExl3Simd),
        };
        for p in [&rotate_in, &matmul, &rotate_out, &one]
            .into_iter()
            .chain(many.iter())
        {
            if p.simd_width() != 32 || p.max_threads() < 32 {
                return Err(Error::UnsupportedExl3Simd);
            }
        }
        let prefill = lib
            .pipeline(device, "tf_exl3_matmul_prefill", false)
            .ok()
            .filter(|p| p.simd_width() == 32 && p.max_threads() >= 128);
        let route32 = lib
            .pipeline(device, "tf_exl3_matmul_route32", false)
            .ok()
            .filter(|p| p.simd_width() == 32 && p.max_threads() >= 32);
        let books = [Codebook::Inst3, Codebook::Mcg, Codebook::Mul1];
        let mut lut_bytes = Vec::with_capacity(3 * 65536 * 2);
        for book in books {
            for state in 0..65536u32 {
                let bits = format::codebook_value(book, state as u16);
                lut_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let lut = device.buffer_with_data(&lut_bytes);
        Ok(Pipelines {
            rotate_in,
            matmul,
            rotate_out,
            prefill,
            row: Some(one),
            rows: Some(many),
            gpu_cores: 0,
            route32,
            lut,
        })
    }
}

/// Pure `takesRows` decision: `has_rows` is whether the device loaded the
/// `rows` pipeline array.
pub fn takes_rows_with(has_rows: bool, gpu_cores: u32, n: usize, count: usize) -> bool {
    if !has_rows || !(2..=16).contains(&count) {
        return false;
    }
    count == 2 || n / 16 * count.div_ceil(8) < 12 * gpu_cores as usize
}

/// A launch of 2 to 16 rows: rows each lane keeps (rp) and lanes that share a
/// column's decode (q) (upstream `exl3_projection.zig:224 RowGroup`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGroup {
    pub rp: u32,
    pub q: u32,
}

impl RowGroup {
    /// One-simdgroup threadgroups for `count` rows of `n` columns.
    ///
    /// Upstream: `exl3_projection.zig:229  pub fn groups`.
    pub fn groups(&self, n: usize, count: usize) -> (usize, usize) {
        let per_group = self.rp as usize * self.q as usize;
        ((n * self.q as usize) / 32, count.div_ceil(per_group))
    }

    /// Its kernel's host name, `tf_exl3_matmul_rows{rp}x{q}`.
    ///
    /// Upstream: `exl3_projection.zig:234  pub fn name`.
    pub fn name<'a>(&self, buf: &'a mut [u8; 32]) -> &'a str {
        let text = format!("tf_exl3_matmul_rows{}x{}", self.rp, self.q);
        let bytes = text.as_bytes();
        buf[..bytes.len()].copy_from_slice(bytes);
        std::str::from_utf8(&buf[..bytes.len()]).expect("an ASCII kernel name")
    }
}

/// The launches of 2, 3-4, 5-8 and 9-16 rows
/// (`tf_exl3_matmul_rows{rp}x{q}`) (upstream `exl3_projection.zig:240
/// row_groups`).
pub const ROW_GROUPS: [RowGroup; 4] = [
    RowGroup { rp: 1, q: 2 },
    RowGroup { rp: 1, q: 4 },
    RowGroup { rp: 1, q: 8 },
    RowGroup { rp: 2, q: 8 },
];

/// The group of `ROW_GROUPS` that takes `count` rows (upstream
/// `exl3_projection.zig:243 rowsGroup`).
pub fn rows_group(count: usize) -> usize {
    count.next_power_of_two().trailing_zeros() as usize - 1
}

/// The projection kernels' constant args; public so device tests can launch
/// route32 directly (upstream `exl3_projection.zig:248 Args`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Args {
    pub k: u32,
    pub n: u32,
    pub rows: u32,
    pub halves: u32,
    pub codebook: u32,
    pub su_signs: u32,
    pub sv_signs: u32,
    pub has_bias: u32,
    pub output_f32: u32,
    pub input_ids: u32,
    pub output_ids: u32,
    pub routed: u32,
    pub expert_id: u32,
    pub repeat: u32,
    pub indexed: u32,
    pub experts: u32,
    pub x_stride: u64,
    pub y_stride: u64,
    pub tile_k_stride: u64,
    pub tile_n_stride: u64,
}

/// Upstream: `exl3_projection.zig:271  pub fn shape`.
pub fn shape(k: usize, n: usize) -> Result<(), Error> {
    if k == 0
        || n == 0
        || k % 128 != 0
        || n % 128 != 0
        || k > u32::MAX as usize
        || n > u32::MAX as usize
    {
        return Err(Error::UnsupportedExl3Shape);
    }
    Ok(())
}

/// Upstream: `exl3_projection.zig:275  pub fn rotatedBytes`.
pub fn rotated_bytes(k: usize, rows: usize) -> Result<usize, Error> {
    let bytes = k
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::Overflow)?;
    let rounded = bytes.checked_add(15).ok_or(Error::Overflow)?;
    Ok(rounded & !15usize)
}

/// Caller allocates this once for its largest window; scratch never holds a
/// dequantized full weight matrix (upstream `exl3_projection.zig:281
/// scratchBytes`).
pub fn scratch_bytes(k: usize, n: usize, rows: usize) -> Result<usize, Error> {
    shape(k, n)?;
    if rows == 0 || rows > u32::MAX as usize - 7 {
        return Err(Error::InvalidExl3Rows);
    }
    let rotated = rotated_bytes(k, rows)?;
    let sums = n
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::Overflow)?;
    rotated.checked_add(sums).ok_or(Error::Overflow)
}

/// Upstream: `exl3_projection.zig:286  pub fn check`.
pub fn check(v: &View, bytes: usize, alignment: usize) -> Result<(), Error> {
    let len = v.buffer.len();
    if v.offset % alignment != 0 || v.offset > len || bytes > len - v.offset {
        return Err(Error::InvalidExl3View);
    }
    Ok(())
}

/// Upstream: `exl3_projection.zig:291  pub fn disjoint`.
pub fn disjoint(a: &View, a_bytes: usize, b: &View, b_bytes: usize) -> Result<(), Error> {
    if a.buffer.id() == b.buffer.id()
        && a.offset < b.offset.saturating_add(b_bytes)
        && b.offset < a.offset.saturating_add(a_bytes)
    {
        return Err(Error::AliasedExl3View);
    }
    Ok(())
}

/// Upstream: `exl3_projection.zig:296  pub fn readonly`.
pub fn readonly(
    v: &View,
    bytes: usize,
    y: &View,
    y_bytes: usize,
    scratch: &View,
    scratch_bytes: usize,
) -> Result<(), Error> {
    disjoint(v, bytes, y, y_bytes)?;
    disjoint(v, bytes, scratch, scratch_bytes)
}

/// Upstream: `exl3_projection.zig:300  pub fn rowsArgs`.
pub fn rows_args(
    k: usize,
    n: usize,
    r: &Rows,
    x: &View,
    y: &View,
    scratch: &View,
) -> Result<Args, Error> {
    let scratch_size = scratch_bytes(k, n, r.count)?;
    if r.x_stride < k || r.y_stride < n {
        return Err(Error::InvalidExl3Stride);
    }
    let repeat = r.routes.as_ref().map(|v| v.repeat).unwrap_or(1);
    if repeat == 0 || repeat > u32::MAX as usize || r.count % repeat != 0 {
        return Err(Error::InvalidExl3Repeat);
    }
    if (r.input_ids.is_some() && r.input_rows == 0)
        || (r.output_ids.is_some() && r.output_rows == 0)
    {
        return Err(Error::InvalidExl3Capacity);
    }
    let xrows = if r.input_ids.is_some() {
        r.input_rows
    } else {
        r.count / repeat
    };
    let yrows = if r.output_ids.is_some() {
        r.output_rows
    } else {
        r.count
    };
    let xend = xrows
        .checked_sub(1)
        .ok_or(Error::Overflow)?
        .checked_mul(r.x_stride)
        .and_then(|v| v.checked_add(k))
        .ok_or(Error::Overflow)?;
    let yend = yrows
        .checked_sub(1)
        .ok_or(Error::Overflow)?
        .checked_mul(r.y_stride)
        .and_then(|v| v.checked_add(n))
        .ok_or(Error::Overflow)?;
    let xbytes = xend.checked_mul(2).ok_or(Error::Overflow)?;
    let output_size = if r.output == Output::F32 { 4 } else { 2 };
    let ybytes = yend.checked_mul(output_size).ok_or(Error::Overflow)?;
    check(x, xbytes, 2)?;
    check(y, ybytes, output_size)?;
    check(scratch, scratch_size, 16)?;
    readonly(x, xbytes, y, ybytes, scratch, scratch_size)?;
    disjoint(y, ybytes, scratch, scratch_size)?;
    let id_bytes = r.count.checked_mul(4).ok_or(Error::Overflow)?;
    for optional in [
        r.input_ids.as_ref(),
        r.output_ids.as_ref(),
        r.routes.as_ref().map(|v| &v.ids),
    ]
    .into_iter()
    .flatten()
    {
        check(optional, id_bytes, 4)?;
        readonly(optional, id_bytes, y, ybytes, scratch, scratch_size)?;
    }
    Ok(Args {
        k: k as u32,
        n: n as u32,
        rows: r.count as u32,
        halves: 0,
        codebook: 0,
        su_signs: 0,
        sv_signs: 0,
        has_bias: 0,
        output_f32: u32::from(r.output == Output::F32),
        input_ids: u32::from(r.input_ids.is_some()),
        output_ids: u32::from(r.output_ids.is_some()),
        routed: u32::from(r.routes.is_some()),
        expert_id: r.routes.as_ref().map(|v| v.expert_id).unwrap_or(0),
        repeat: repeat as u32,
        indexed: 0,
        experts: 0,
        x_stride: r.x_stride as u64,
        y_stride: r.y_stride as u64,
        tile_k_stride: 0,
        tile_n_stride: 0,
    })
}

/// Upstream: `exl3_projection.zig:346  pub fn bind`.
pub fn bind(e: &Encoder<'_>, v: &View, index: usize) {
    e.set_buffer(&v.buffer, v.offset, index);
}

/// No allocation or commit; retain all views until completion, disjoint from
/// writes, with valid GPU IDs (upstream `exl3_projection.zig:351 encode`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode(
    p: &Pipelines,
    e: &Encoder<'_>,
    m: &Matrix,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
) -> Result<(), Error> {
    let a = matrix_args(m, x, y, scratch, r)?;
    let bias = m.bias.as_ref().unwrap_or(&m.svh);
    crate::exl3_projection_units::stages(
        p,
        e,
        &a,
        &m.trellis,
        &m.suh,
        &m.svh,
        bias,
        scratch,
        x,
        y,
        scratch,
        r,
        &Middle::Indexed(false),
    );
    Ok(())
}

/// `encode`'s checks of one matrix's views and rows, and the arguments its
/// kernels read (upstream `exl3_projection.zig:357 matrixArgs`).
pub fn matrix_args(
    m: &Matrix,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
) -> Result<Args, Error> {
    let storage_bytes = m.check_storage()?;
    let mut a = rows_args(m.k, m.n, r, x, y, scratch)?;
    if r.grouped {
        return Err(Error::InvalidExl3GroupedRows);
    }
    crate::exl3_projection_units::matrix_writes(m, storage_bytes, y, scratch, r)?;
    a.halves = u32::from(m.width.halves);
    a.codebook = codebook_int(m.codebook);
    a.su_signs = u32::from(m.suh_format == ScaleFormat::PackedSigns);
    a.sv_signs = u32::from(m.svh_format == ScaleFormat::PackedSigns);
    a.has_bias = u32::from(m.bias.is_some());
    a.tile_k_stride = m.k_stride()? as u64;
    a.tile_n_stride = m.n_stride() as u64;
    Ok(a)
}

/// Indexed matmul kernel selection for `encodeIndexed` (`.matmul`) and
/// `encodeIndexedRoute32` (`.route32`) (upstream `exl3_projection.zig:373
/// IndexedRoute`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexedRoute {
    Matmul,
    Route32,
}

/// The middle-stage shape: indexed bool or a unit launch (upstream
/// `exl3_projection_units.zig:161 Middle`).
#[derive(Clone)]
pub enum Middle {
    Indexed(bool),
    Units(crate::exl3_projection_units::UnitsLaunch),
}

/// Pure middle-stage selector used by `encodeIndexed` and
/// `encodeIndexedRoute32` (upstream `exl3_projection.zig:376 indexedMiddle`).
pub fn indexed_middle(route: IndexedRoute, aligned4: bool) -> Middle {
    Middle::Indexed(route == IndexedRoute::Route32 && aligned4)
}

/// GPU routes choose resident descriptors (maxInt padding); stays on `matmul`
/// and never diverts to `route32` (upstream `exl3_projection.zig:381
/// encodeIndexed`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_indexed(
    p: &Pipelines,
    e: &Encoder<'_>,
    experts: &Experts,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
) -> Result<(), Error> {
    encode_indexed_with(p, e, experts, x, y, scratch, r, IndexedRoute::Matmul)
}

/// Explicit Mini EXL3 indexed entry that selects `tf_exl3_matmul_route32`
/// when descriptors are 4-byte aligned (upstream `exl3_projection.zig:386
/// encodeIndexedRoute32`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_indexed_route32(
    p: &Pipelines,
    e: &Encoder<'_>,
    experts: &Experts,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
) -> Result<(), Error> {
    encode_indexed_with(p, e, experts, x, y, scratch, r, IndexedRoute::Route32)
}

#[allow(clippy::too_many_arguments)] // upstream's shape
fn encode_indexed_with(
    p: &Pipelines,
    e: &Encoder<'_>,
    experts: &Experts,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
    route: IndexedRoute,
) -> Result<(), Error> {
    if r.routes.is_none() || experts.count == 0 || experts.count > u32::MAX as usize {
        return Err(Error::InvalidExl3Experts);
    }
    if r.grouped && (r.input_ids.is_none() || r.output_ids.is_none() || r.count % 8 != 0) {
        return Err(Error::InvalidExl3GroupedRows);
    }
    shape(experts.k, experts.n)?;
    let descriptor_bytes = experts
        .count
        .checked_mul(std::mem::size_of::<ExpertDescriptor>())
        .ok_or(Error::Overflow)?;
    check(&experts.descriptors, descriptor_bytes, 8)?;
    let mut a = rows_args(experts.k, experts.n, r, x, y, scratch)?;
    let yrows = if r.output_ids.is_some() {
        r.output_rows
    } else {
        r.count
    };
    let output_size = if r.output == Output::F32 { 4 } else { 2 };
    let ybytes = yrows
        .checked_sub(1)
        .ok_or(Error::Overflow)?
        .checked_mul(r.y_stride)
        .and_then(|v| v.checked_add(experts.n))
        .and_then(|v| v.checked_mul(output_size))
        .ok_or(Error::Overflow)?;
    readonly(
        &experts.descriptors,
        descriptor_bytes,
        y,
        ybytes,
        scratch,
        scratch_bytes(experts.k, experts.n, r.count)?,
    )?;
    a.indexed = if r.grouped { 2 } else { 1 };
    a.experts = experts.count as u32;
    let aligned4 = route == IndexedRoute::Route32 && descriptors_aligned4(experts);
    crate::exl3_projection_units::stages(
        p,
        e,
        &a,
        scratch,
        scratch,
        scratch,
        scratch,
        &experts.descriptors,
        x,
        y,
        scratch,
        r,
        &indexed_middle(route, aligned4),
    );
    Ok(())
}

/// route32 and the tensor-unit kernels decode trellis tiles through aligned
/// 32-bit word loads (upstream `exl3_projection.zig:407 descriptorsAligned4`).
pub fn descriptors_aligned4(experts: &Experts) -> bool {
    let count = experts.count;
    if count == 0 {
        return true;
    }
    let Some(needed) = count.checked_mul(std::mem::size_of::<ExpertDescriptor>()) else {
        return false;
    };
    let bytes = experts.descriptors.buffer.bytes();
    let Some(end) = experts.descriptors.offset.checked_add(needed) else {
        return false;
    };
    if end > bytes.len() {
        return false;
    }
    const TRELLIS: usize = std::mem::offset_of!(ExpertDescriptor, trellis);
    const TILE_K: usize = std::mem::offset_of!(ExpertDescriptor, tile_k_stride);
    const TILE_N: usize = std::mem::offset_of!(ExpertDescriptor, tile_n_stride);
    let size = std::mem::size_of::<ExpertDescriptor>();
    for i in 0..count {
        let at = experts.descriptors.offset + i * size;
        let trellis = u64::from_ne_bytes(
            bytes[at + TRELLIS..at + TRELLIS + 8]
                .try_into()
                .expect("8 bytes"),
        );
        let tile_k = u64::from_ne_bytes(
            bytes[at + TILE_K..at + TILE_K + 8]
                .try_into()
                .expect("8 bytes"),
        );
        let tile_n = u64::from_ne_bytes(
            bytes[at + TILE_N..at + TILE_N + 8]
                .try_into()
                .expect("8 bytes"),
        );
        if (trellis & 3) != 0 || tile_k % 4 != 0 || tile_n % 4 != 0 {
            return false;
        }
    }
    true
}

/// `experts_exl3_units.metal`'s `units_meta` u32 layout (upstream
/// `exl3_projection.zig:416-424`).
pub const UNITS_GU_ARG_WORD: u32 = 0;
pub const UNITS_DOWN_ARG_WORD: u32 = 136;
pub const UNITS_GU2_ARG_WORD: u32 = 140;
pub const UNITS_ACTIVE_WORD: u32 = 4;
pub const UNITS_META_WORDS: u32 = 144;
pub const UNITS_W3_GU_ARG_WORD: u32 = 0;
pub const UNITS_W3_DOWN_ARG_WORD: u32 = 4;
pub const UNITS_W3_WORK_WORD: u32 = 8;
pub const UNITS_W3_META_WORDS: u32 = 512;

/// Upstream: `exl3_projection.zig:426  UnitsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitsArgs {
    pub k: u32,
    pub n: u32,
    pub cap: u32,
    pub experts: u32,
}

pub use crate::exl3_projection_units::{
    UnitsLaunch, encode_rotate_indexed, encode_rotate_shared, encode_units_indexed, rotate_in,
    stages_on, sums, sums_view,
};

// Upstream's `const units_enc = @import("exl3_projection_units.zig");` keeps
// `matrixWrites`, `stages` and each re-export private or public by name.
pub use crate::exl3_projection_units as units;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `exl3_projection.zig:467  test "EXL3 scratch is row compact
    /// and bounded independently of full matrices"`.
    #[test]
    fn exl3_scratch_is_row_compact_and_bounded_independently_of_full_matrices() {
        assert_eq!(214016, scratch_bytes(5120, 2304, 11).unwrap());
        assert_eq!(Err(Error::InvalidExl3Rows), scratch_bytes(128, 128, 0));
        assert_eq!(Err(Error::UnsupportedExl3Shape), scratch_bytes(129, 128, 1));
        assert_eq!(72, std::mem::size_of::<ExpertDescriptor>());
        assert_eq!(96, std::mem::size_of::<Args>());
    }

    /// Upstream: `exl3_projection.zig:475  test "stored per-matrix width and
    /// rectangular strides include public target shapes"`.
    #[test]
    fn stored_per_matrix_width_and_rectangular_strides_include_public_target_shapes() {
        let mut k = 5120usize;
        let mut n = 2304usize;
        let mut width = Width { halves: 6 };
        let mut codebook = Codebook::Mul1;
        let mut tile_k_stride = 0usize;
        let mut tile_n_stride = 0usize;
        validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride).unwrap();
        assert_eq!(
            4423680,
            storage_bytes_for(k, n, width, codebook, tile_k_stride, tile_n_stride).unwrap()
        );
        width.halves = 5;
        validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride).unwrap();
        codebook = Codebook::Mcg;
        assert_eq!(
            Err(Error::UnsupportedExl3Width),
            validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride)
        );
        width.halves = 16;
        k = 1280;
        n = 4096;
        validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride).unwrap();
        tile_n_stride = 258;
        validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride).unwrap();
        tile_k_stride = 256;
        assert_eq!(
            Err(Error::InvalidExl3Stride),
            validate_geometry(k, n, width, codebook, tile_k_stride, tile_n_stride)
        );
    }

    /// Upstream: `exl3_projection.zig:493  test "invalid and overflowing
    /// extents fail before storage arithmetic can wrap"`.
    #[test]
    fn invalid_and_overflowing_extents_fail_before_storage_arithmetic_can_wrap() {
        let width = Width { halves: 6 };
        assert_eq!(
            Err(Error::UnsupportedExl3Shape),
            storage_bytes_for(0, 128, width, Codebook::Mul1, 0, 0)
        );
        let k = 128usize;
        let n = 256usize;
        assert_eq!(
            Err(Error::Overflow),
            validate_geometry(k, n, width, Codebook::Mul1, 0, usize::MAX - 1)
        );
        assert_eq!(
            Err(Error::Overflow),
            storage_bytes_for(
                k,
                n,
                width,
                Codebook::Mul1,
                usize::MAX - 1,
                tile_bytes_of(width)
            )
        );
        assert_eq!(
            Err(Error::InvalidExl3Rows),
            scratch_bytes(128, 128, u32::MAX as usize)
        );
        assert_eq!(
            Err(Error::Overflow),
            scratch_bytes(0xffff_ff80, 0xffff_ff80, 0xffff_ff80)
        );
    }

    fn bf16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// A live single-row projection against the scalar decoder (upstream's
    /// `Metal EXL3 codebooks and half widths match the rotated scalar
    /// projection` walk, reduced to one 128x128 inst3 matrix; skips without a
    /// Metal device).
    #[test]
    fn metal_single_row_projection_matches_the_scalar_reference() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the EXL3 single-row projection test skips");
            return;
        };
        let device = gpu.device();
        let p = Pipelines::load(device).expect("the EXL3 projection pipelines load");
        let k = 128usize;
        let n = 128usize;
        let width = Width { halves: 2 };
        let codebook = Codebook::Inst3;
        let mut rng = crate::contract::zig_random::Random::new(0x4558_4c33);
        let words = (k / 16) * (n / 16) * width.tile_words();
        let mut trellis = vec![0i16; words];
        for w in &mut trellis {
            *w = rng.int_range_i32(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
        let mut trellis_bytes = Vec::with_capacity(words * 2);
        for w in &trellis {
            trellis_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let one_f16 = format::f64_of_f16_rounded(1.0);
        let mut scale_bytes = Vec::with_capacity(k * 2);
        for _ in 0..k {
            scale_bytes.extend_from_slice(&one_f16.to_le_bytes());
        }
        let mut sv_bytes = Vec::with_capacity(n * 2);
        for _ in 0..n {
            sv_bytes.extend_from_slice(&one_f16.to_le_bytes());
        }
        let x_bits: Vec<u16> = (0..k)
            .map(|i| bf16_bits((i as f32 - 64.0) / 32.0))
            .collect();
        let mut x_bytes = Vec::with_capacity(k * 2);
        for bits in &x_bits {
            x_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let trellis_buf = device.buffer_with_data(&trellis_bytes);
        let suh_buf = device.buffer_with_data(&scale_bytes);
        let svh_buf = device.buffer_with_data(&sv_bytes);
        let x_buf = device.buffer_with_data(&x_bytes);
        let y_buf = device.buffer_with_len(n * 4);
        let scratch_len = scratch_bytes(k, n, 1).unwrap();
        let scratch_buf = device.buffer_with_len(scratch_len);
        let m = Matrix::new(
            View::whole(&trellis_buf),
            View::whole(&suh_buf),
            View::whole(&svh_buf),
            k,
            n,
            width,
            codebook,
        );
        let rows = Rows {
            count: 1,
            x_stride: k,
            y_stride: n,
            output: Output::F32,
            ..Default::default()
        };
        let pass = gpu.compute_pass();
        {
            let e = pass.encoder();
            encode(
                &p,
                &e,
                &m,
                &View::whole(&x_buf),
                &View::whole(&y_buf),
                &View::whole(&scratch_buf),
                &rows,
            )
            .expect("the encode validates");
        }
        pass.submit().expect("the dispatch completes");
        let got: Vec<f32> = y_buf
            .bytes()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect();
        let mut block = [0f32; 128];
        for (i, slot) in block.iter_mut().enumerate() {
            let xf = f32::from_bits(u32::from(x_bits[i]) << 16);
            *slot = xf * format::f64_of_f16_bits(one_f16) as f32;
        }
        crate::exl3_projection_decode::hadamard(&mut block);
        let rotated: Vec<u16> = block
            .iter()
            .map(|&v| format::f64_of_f16_rounded(f64::from(v)))
            .collect();
        let mut wq = vec![0u16; k * n];
        format::unpack(width, codebook, &trellis, k / 16, n / 16, &mut wq);
        let mut want = [0f32; 128];
        for (col, slot) in want.iter_mut().enumerate() {
            let mut sum = 0f64;
            for (j, &r) in rotated.iter().enumerate() {
                sum += format::f64_of_f16_bits(r) * format::f64_of_f16_bits(wq[j * n + col]);
            }
            *slot = sum as f32;
        }
        crate::exl3_projection_decode::hadamard(&mut want);
        let sv = format::f64_of_f16_bits(one_f16) as f32;
        for w in &mut want {
            *w *= sv;
        }
        let mag = want.iter().fold(1f32, |m, &w| m.max(w.abs()));
        for (col, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 0.0001 * mag,
                "column {col}: got {g} want {w}"
            );
        }
    }

    /// Upstream: `exl3_projection.zig:512  test "2 to 16 rows take the least
    /// group of 2, 4, 8 or 16 rows that holds them"`.
    #[test]
    fn two_to_sixteen_rows_take_the_least_group_of_2_4_8_or_16_rows_that_holds_them() {
        let want = [0usize, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
        for (count, want) in (2..).zip(want) {
            assert_eq!(want, rows_group(count));
        }
    }

    /// A live check of the combined projection/SwiGLU source and every
    /// pipeline name (skips where no Metal device serves).
    #[test]
    fn metal_pipelines_load_on_the_device() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the EXL3 pipeline load test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).expect("the EXL3 projection pipelines load");
        assert_eq!(3 * 65536 * 2, p.lut.len());
        assert!(p.rows.is_some());
        let q = gate_up::Pipelines::load(gpu.device()).expect("the EXL3 SwiGLU pipeline loads");
        assert_eq!(32, q.swiglu.simd_width());
        assert!(q.swiglu.max_threads() >= 32);
    }

    /// Upstream: `exl3_projection.zig:517  test "3 to 16 rows take the rows
    /// kernels only while matmul would launch under 12 simdgroups a core"`.
    #[test]
    fn three_to_sixteen_rows_take_the_rows_kernels_only_while_matmul_would_launch_under_12_simdgroups_a_core()
     {
        let takes = |cores, n, count| takes_rows_with(true, cores, n, count);
        assert!(takes(20, 5120, 2) && !takes(20, 5120, 1) && !takes(20, 512, 17));
        assert!(takes(20, 2304, 8) && !takes(20, 2304, 9) && takes(20, 1280, 16));
        assert!(!takes(20, 5120, 3));
        assert!(takes(64, 5120, 16) && !takes(64, 32768, 3));
        assert!(takes(0, 32768, 2) && !takes(0, 512, 3));
    }
}
