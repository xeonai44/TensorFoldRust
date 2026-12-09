//! Lane products at any MLX width on the recorded lane kernel's text: one
//! launch per bit-width run, mapped columns.
//!
//! Port of `zig/src/families/flashnext/lane_w.zig`'s host half: the spec, the
//! product and lane handles, the K-slice arithmetic, the rows tile, the kernel
//! function name, the kernel text patching, the column maps and the run
//! tables read from a pack, and the pipeline compile. The driver-bound launch
//! waits on the replay runtime's encoder and pipeline-cache fields.

use crate::pack_lane;
use crate::replay::{self, Buf, Run};
use crate::{generated_sources, variants};

/// The lane's refusals (the source's own set, this half of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneError {
    BadLaneMembers,
    BadLaneRuns,
    BadPackTable,
    LanePatch,
    LaneNot6Bit32,
    LaneShape,
    NoSource,
}

impl std::fmt::Display for LaneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LaneError::BadLaneMembers => "BadLaneMembers",
            LaneError::BadLaneRuns => "BadLaneRuns",
            LaneError::BadPackTable => "BadPackTable",
            LaneError::LanePatch => "LanePatch",
            LaneError::LaneNot6Bit32 => "LaneNot6Bit32",
            LaneError::LaneShape => "LaneShape",
            LaneError::NoSource => "NoSource",
        })
    }
}

impl std::error::Error for LaneError {}

/// One compiled variant: shape, width, row tiles, output stride, column map,
/// words tiled (else MLX's, decode.py nt 0) (lane_w.zig:33 Spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spec {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: u16,
    pub tmr: usize,
    pub ld: usize,
    pub mapped: bool,
    pub tiled: bool,
}

impl Default for Spec {
    fn default() -> Self {
        Spec {
            n: 0,
            k: 0,
            bits: 0,
            group: 0,
            tmr: 0,
            ld: 0,
            mapped: false,
            tiled: true,
        }
    }
}

/// Why a lane read refused: its own checks or the runner's.
#[derive(Debug)]
pub enum LaneIoError {
    Lane(LaneError),
    Replay(replay::Error),
}

impl std::fmt::Display for LaneIoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LaneIoError::Lane(e) => e.fmt(f),
            LaneIoError::Replay(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for LaneIoError {}

impl From<LaneError> for LaneIoError {
    fn from(e: LaneError) -> Self {
        LaneIoError::Lane(e)
    }
}

impl From<replay::Error> for LaneIoError {
    fn from(e: replay::Error) -> Self {
        LaneIoError::Replay(e)
    }
}

/// One run's product: n columns over k inputs at one width, and where its
/// columns land in the fused output (lane_w.zig:13 Product).
#[derive(Clone)]
pub struct Product {
    pub wq: Buf,
    pub sbt: Buf,
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: u16,
    pub map: Option<Buf>,
    pub tiled: bool,
}

/// A lane projection read at its own widths: its runs and the fused output's
/// width (lane_w.zig:16 Wide).
#[derive(Clone)]
pub struct Wide {
    pub runs: Vec<Product>,
    pub n: usize,
}

/// A pack lane: the recorded 6/32 `.wq` and `.sbt`, or its runs at other
/// widths; never both (lane_w.zig:19 Lane).
#[derive(Clone)]
pub struct Lane {
    pub six: Option<Six>,
    pub w: Option<Wide>,
}

/// The recorded 6/32 pair (lane_w.zig:24 Six).
#[derive(Clone)]
pub struct Six {
    pub wq: Buf,
    pub sbt: Buf,
}

impl Lane {
    /// The buffers a 6/32 kernel reads; a lane at other widths has none
    /// (lane_w.zig:27 recorded).
    ///
    /// # Errors
    /// [`LaneError::LaneNot6Bit32`] for a width-run lane.
    pub fn recorded(&self) -> Result<&Six, LaneError> {
        self.six.as_ref().ok_or(LaneError::LaneNot6Bit32)
    }
}

/// A `.runs`/`.members` table read into host memory (variants.zig:25 table).
fn host_table(r: &mut Run, name: &str) -> Result<Vec<u32>, LaneIoError> {
    let e = r.entry(name)?;
    if e.len % 4 != 0 {
        return Err(LaneError::BadPackTable.into());
    }
    let mut bytes = vec![0u8; e.len];
    replay::read_all(e.fd, &mut bytes, e.at)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
        .collect())
}

/// A pack lane's widths: none for a 6/32 lane (no `.runs` table), else its
/// runs, each `.rN` when there are several (lane_w.zig:158 of).
///
/// # Errors
/// A malformed runs or members table, a zero run width, or the runner's own
/// refusal.
pub fn of(r: &mut Run, stem: &str) -> Result<Option<Wide>, LaneIoError> {
    let runs_name = format!("{stem}.runs");
    if !r.index.contains_key(&runs_name) {
        return Ok(None);
    }
    let t = host_table(r, &runs_name)?;
    let n_runs = t.len() / 3;
    if n_runs == 0 || t.len() % 3 != 0 {
        return Err(LaneError::BadLaneRuns.into());
    }
    let run_rows: Vec<usize> = (0..n_runs).map(|i| t[i * 3 + 2] as usize).collect();
    let maps = if n_runs > 1 {
        let members_name = format!("{stem}.members");
        let members = host_table(r, &members_name)?;
        Some(column_maps(&members, &run_rows)?)
    } else {
        None
    };
    let mut runs = Vec::with_capacity(n_runs);
    let mut total = 0;
    for i in 0..n_runs {
        let base = if n_runs == 1 {
            stem.to_owned()
        } else {
            format!("{stem}.r{i}")
        };
        let wq_name = format!("{base}.wq");
        let bits = t[i * 3] as u8;
        let n = run_rows[i];
        if n == 0 || bits == 0 {
            return Err(LaneError::BadLaneRuns.into());
        }
        let k = r.entry(&wq_name)?.len * 8 / (n * usize::from(bits));
        let wq = r.load(&wq_name)?;
        let sbt = r.load(&format!("{base}.sbt"))?;
        let mut product = Product {
            wq,
            sbt,
            n,
            k,
            bits,
            group: t[i * 3 + 1] as u16,
            map: None,
            tiled: pack_lane::tiled(n),
        };
        if let Some(maps) = &maps {
            let mut b = r.buffer(n * 4)?;
            let destination = b.b.bytes_mut();
            for (j, value) in maps[i].iter().enumerate() {
                destination[j * 4..][..4].copy_from_slice(&value.to_ne_bytes());
            }
            product.map = Some(b);
        }
        total += n;
        runs.push(product);
    }
    Ok(Some(Wide { runs, n: total }))
}

/// A pack lane: its runs when not 6/32 ([`of`]), else the recorded `.wq` and
/// `.sbt` (lane_w.zig:195 laneOf).
///
/// # Errors
/// As [`of`], or the recorded pair's load.
pub fn lane_of(r: &mut Run, stem: &str) -> Result<Lane, LaneIoError> {
    if let Some(w) = of(r, stem)? {
        return Ok(Lane {
            six: None,
            w: Some(w),
        });
    }
    Ok(Lane {
        six: Some(Six {
            wq: r.load(&format!("{stem}.wq"))?,
            sbt: r.load(&format!("{stem}.sbt"))?,
        }),
        w: None,
    })
}

/// Compiled variants by their spec (lane_w.zig:36 Cache).
pub type Cache = std::collections::HashMap<Spec, tensorfold_metal::Pipeline>;

/// Why a lane launch was refused: the lane's checks or the Metal compile.
#[derive(Debug)]
pub enum PipelineError {
    Lane(LaneError),
    Compile(String),
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PipelineError::Lane(e) => e.fmt(f),
            PipelineError::Compile(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<LaneError> for PipelineError {
    fn from(e: LaneError) -> Self {
        PipelineError::Lane(e)
    }
}

/// The pipeline for `s` on `device`, compiled once and kept in `cache`
/// (lane_w.zig:83 pipeline). Upstream's tensor-unit query is the device's.
///
/// # Errors
/// [`LaneError::LaneShape`] for a zero width, a width not in fours, or a
/// tiling that disagrees with the width; the compile's own refusal.
pub fn pipeline(
    device: &tensorfold_metal::Device,
    cache: &mut Cache,
    s: Spec,
) -> Result<tensorfold_metal::Pipeline, PipelineError> {
    if s.n == 0 || s.n % 4 != 0 || s.tiled != (s.n % 32 == 0) {
        return Err(LaneError::LaneShape.into());
    }
    if let Some(p) = cache.get(&s) {
        return Ok(p.clone());
    }
    let text = source(template(device.tensor_units())?, s)?;
    let lib = tensorfold_metal::Library::from_source(
        device,
        &text,
        tensorfold_metal::library::CompileOptions::mlx(),
    )
    .map_err(PipelineError::Compile)?;
    let pipe = lib
        .pipeline(device, function_name(&text)?, false)
        .map_err(PipelineError::Compile)?;
    cache.insert(s, pipe.clone());
    Ok(pipe)
}

/// Encode `y[rows, w.n] = x[rows, k] W^T`, every run at its own width
/// (lane_w.zig:101 encode).
///
/// # Errors
/// As [`pipeline`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors upstream lane_w.zig:101 encode"
)]
pub fn encode(
    enc: &tensorfold_metal::Encoder<'_>,
    device: &tensorfold_metal::Device,
    cache: &mut Cache,
    w: &Wide,
    x: &Buf,
    mdims: &Buf,
    rows: usize,
    y: &Buf,
) -> Result<(), PipelineError> {
    let block = row_block(rows);
    let mp = rows.div_ceil(16) * 16;
    for p in &w.runs {
        let s = Spec {
            n: p.n,
            k: p.k,
            bits: p.bits,
            group: p.group,
            tmr: block / 16,
            ld: w.n,
            mapped: p.map.is_some(),
            tiled: p.tiled,
        };
        let pipe = pipeline(device, cache, s)?;
        enc.set_pipeline(&pipe);
        for (j, b) in [x, x, &p.wq, &p.sbt, mdims, y].into_iter().enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
        if let Some(m) = &p.map {
            enc.set_buffer(&m.b, m.off, 6);
        }
        let sk = split_k(p.n, p.k);
        enc.dispatch(
            (
                (p.n.div_ceil(32) * 32 * sk) as u64,
                mp.div_ceil(block) as u64,
                1,
            ),
            ((32 * sk) as u64, 1, 1),
        );
    }
    Ok(())
}

/// Prefetches a lane's weights: the recorded pair, or every run's
/// (lane_w.zig:122 touch; upstream reads the run's own encoder, the port takes it).
pub fn touch(r: &Run, enc: &tensorfold_metal::Encoder<'_>, l: &Lane) {
    if let Some(s) = &l.six {
        for b in [&s.wq, &s.sbt] {
            r.touch(enc, b);
        }
    }
    if let Some(w) = &l.w {
        for p in &w.runs {
            for b in [&p.wq, &p.sbt] {
                r.touch(enc, b);
            }
        }
    }
}

/// `w` on `enc` at `rows` rows, unless the role is knocked out
/// (lane_w.zig:115 launch). Upstream reads the run's own encoder and cache;
/// the encoder is a parameter and the cache is passed beside the run because
/// a pass borrows the GPU the run owns.
///
/// # Errors
/// As [`encode`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors upstream lane_w.zig:115 launch plus the split borrows"
)]
pub fn launch(
    r: &Run,
    enc: &tensorfold_metal::Encoder<'_>,
    cache: &mut Cache,
    w: &Wide,
    role: &str,
    x: &Buf,
    mdims: &Buf,
    rows: usize,
    y: &Buf,
) -> Result<(), PipelineError> {
    if r.skip & Run::class(role) != 0 {
        return Ok(());
    }
    let device = r.device().clone();
    encode(enc, &device, cache, w, x, mdims, rows, y)?;
    if !r.serial {
        enc.barrier();
    }
    Ok(())
}

/// K slices for an n by k product as lane_qmm.split_k: fixed by the shape,
/// never by the row count (lane_w.zig:39 splitK).
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(32);
    let mut sk = 1;
    while sk < 8 && tiles * sk < 1024 && (k / 64) / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

/// Rows tile 16 at a time up to 32 (lane_qmm's ROW_BLOCK): a row's sums never
/// depend on its window (lane_w.zig:96 rowBlock).
pub fn row_block(rows: usize) -> usize {
    rows.div_ceil(16).saturating_mul(16).min(32)
}

/// The kernel function a source defines (lane_w.zig:76 functionName);
/// upstream returns a sentinel-terminated copy, the port a slice.
///
/// # Errors
/// [`LaneError::LanePatch`] without the kernel marker or its `(`.
pub fn function_name(text: &str) -> Result<&str, LaneError> {
    const MARK: &str = "[[kernel]] void ";
    let at = text.find(MARK).ok_or(LaneError::LanePatch)? + MARK.len();
    let end = at + text[at..].find('(').ok_or(LaneError::LanePatch)?;
    Ok(&text[at..end])
}

/// The recorded lane kernel's text for this GPU: the `-lanes` twin without
/// tensor units (lane_w.zig:47 template).
///
/// # Errors
/// [`LaneError::NoSource`] when the recorded text is absent.
pub fn template(tensor_units: bool) -> Result<&'static str, LaneError> {
    let name = if tensor_units {
        "lane_qmm_bytes_grouped_68a0697c6f38c26d.metal"
    } else {
        "lane_qmm_bytes_grouped_68a0697c6f38c26d-lanes.metal"
    };
    generated_sources::SOURCES
        .iter()
        .find(|s| s.name == name)
        .map(|s| s.text)
        .ok_or(LaneError::NoSource)
}

/// `text` with `from` replaced by `to`; it must appear exactly once
/// (lane_w.zig:53 swap).
fn swap(text: &str, from: &str, to: &str) -> Result<String, LaneError> {
    if text.matches(from).count() != 1 {
        return Err(LaneError::LanePatch);
    }
    Ok(text.replace(from, to))
}

/// The lane kernel at `s` (any width staged as bytes, sums over GS, stores at
/// stride `ld`): the recorded arithmetic (lane_w.zig:59 source).
///
/// # Errors
/// [`LaneError::LanePatch`] when a recorded constant or fragment is not
/// exactly once in `text_in`.
pub fn source(text_in: &str, s: Spec) -> Result<String, LaneError> {
    let mut text = text_in.to_owned();
    let consts = [
        ("TMR", s.tmr),
        ("N", s.n),
        ("K", s.k),
        ("SK", split_k(s.n, s.k)),
        ("BITS", s.bits as usize),
        ("GS", s.group as usize),
        ("TILED", usize::from(s.tiled)),
    ];
    for (name, value) in consts {
        text = variants::constant(&text, name, value).map_err(|_| LaneError::LanePatch)?;
    }
    text = swap(
        &text,
        "static_assert(BITS == 5 || BITS == 6 || BITS == 8, \"bytes for 5-, 6- and 8-bit weights\");",
        "static_assert(BITS >= 2 && BITS <= 8, \"codes of 2 to 8 bits staged as bytes\");",
    )?;
    text = swap(
        &text,
        "for (int i = 0; i < 32; i++) acc += float(X[m * K + g * 32 + i]);",
        "for (int i = 0; i < FZ_GS; i++) acc += float(X[m * K + g * FZ_GS + i]);",
    )?;
    let lanes = text.contains("Y[m * N + nn + (j & 1) + 8 * (j >> 1)]");
    text = if lanes {
        swap(
            &text,
            "Y[m * N + nn + (j & 1) + 8 * (j >> 1)]",
            "Y[m * FZ_LD + FZ_COL(nn + (j & 1) + 8 * (j >> 1))]",
        )?
    } else {
        swap(&text, "Y[m * N + nn + j]", "Y[m * FZ_LD + FZ_COL(nn + j)]")?
    };
    if s.mapped {
        text = swap(
            &text,
            "  device bfloat16_t* Y [[buffer(5)]],\n",
            "  device bfloat16_t* Y [[buffer(5)]],\n  const device uint32_t* FZ_MAP [[buffer(6)]],\n",
        )?;
    }
    let col = if s.mapped { "(FZ_MAP[c])" } else { "(c)" };
    Ok(format!(
        "#define FZ_GS {}\n#define FZ_LD {}\n#define FZ_COL(c) {}\n{}",
        s.group, s.ld, col, text
    ))
}

/// Run columns to fused columns from a `.members` table of (run, row in run,
/// row in fused output) per member (lane_w.zig:128 columnMaps). Every fused
/// column must be written exactly once.
///
/// # Errors
/// [`LaneError::BadLaneMembers`] for a run past the table, an empty or
/// inverted member range, or a column outside the fused width or written twice.
pub fn column_maps(members: &[u32], run_rows: &[usize]) -> Result<Vec<Vec<u32>>, LaneError> {
    let mut maps: Vec<Vec<u32>> = run_rows.iter().map(|n| vec![u32::MAX; *n]).collect();
    let count = members.len() / 3;
    for i in 0..count {
        let run = members[i * 3] as usize;
        if run >= run_rows.len() {
            return Err(LaneError::BadLaneMembers);
        }
        let start = members[i * 3 + 1] as usize;
        // a member runs to the next start in its run
        let mut end = run_rows[run];
        for j in 0..count {
            if members[j * 3] as usize == run && members[j * 3 + 1] as usize > start {
                end = end.min(members[j * 3 + 1] as usize);
            }
        }
        if start >= end {
            return Err(LaneError::BadLaneMembers);
        }
        for (offset, column) in maps[run][start..end].iter_mut().enumerate() {
            *column = members[i * 3 + 2] + offset as u32;
        }
    }
    let total: usize = run_rows.iter().sum();
    let mut seen = vec![false; total];
    for map in &maps {
        for &c in map {
            let c = c as usize;
            if c >= total || seen[c] {
                return Err(LaneError::BadLaneMembers);
            }
            seen[c] = true;
        }
    }
    Ok(maps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (lane_w_test.zig:10): every recorded lane
    /// kernel's SK from its shape alone.
    #[test]
    fn split_k_gives_every_recorded_lane_kernels_sk_from_its_shape() {
        let recorded: [[usize; 3]; 7] = [
            [13952, 2560, 4],
            [16480, 2560, 2],
            [2560, 6144, 8],
            [248320, 2560, 1],
            [12800, 2560, 4],
            [2560, 2560, 4],
            [79616, 2560, 1],
        ];
        for [n, k, want] in recorded {
            assert_eq!(split_k(n, k), want, "n {n} k {k}");
        }
    }

    /// Upstream's third walk (lane_w_test.zig:38): a run's columns land at
    /// their members' fused columns, adjacent or not.
    #[test]
    fn a_runs_columns_land_at_their_members_fused_columns() {
        // q 4 rows and idx 2 rows in run 0, v 3 rows in run 1:
        // fused q | k(=run 0 too, 1 row) | v | idx
        let members: [u32; 12] = [0, 0, 0, 0, 4, 4, 1, 0, 5, 0, 5, 8];
        let maps = column_maps(&members, &[7, 3]).unwrap();
        assert_eq!(maps[0], [0, 1, 2, 3, 4, 8, 9]);
        assert_eq!(maps[1], [5, 6, 7]);
        assert_eq!(
            column_maps(&[0, 0, 0, 2, 0, 7], &[7, 3]),
            Err(LaneError::BadLaneMembers)
        );
    }

    /// Upstream's second walk (lane_w_test.zig:15): every recorded lane text
    /// takes any width, a row stride and a column map, and keeps its
    /// arithmetic.
    #[test]
    fn every_recorded_lane_text_takes_any_width_stride_and_column_map() {
        let mut seen = 0;
        for recorded in generated_sources::SOURCES
            .iter()
            .filter(|s| s.name.contains("lane_qmm_bytes_grouped"))
        {
            seen += 1;
            for mapped in [false, true] {
                let out = source(
                    recorded.text,
                    Spec {
                        n: 512,
                        k: 6144,
                        bits: 3,
                        group: 64,
                        tmr: 2,
                        ld: 13952,
                        mapped,
                        tiled: true,
                    },
                )
                .unwrap();
                assert!(out.contains("constexpr int BITS = 3;"));
                assert!(out.contains("constexpr int SK = 8;"));
                assert!(out.contains("constexpr int TMR = 2;"));
                assert!(out.contains("#define FZ_GS 64\n#define FZ_LD 13952\n"));
                assert_eq!(
                    out.matches("FZ_MAP [[buffer(6)]]").count(),
                    usize::from(mapped)
                );
                assert_eq!(out.matches("g * 32 + i").count(), 0);
                // the sums: one fma per scale and bias, unchanged
                assert_eq!(
                    out.matches("fma(").count(),
                    recorded.text.matches("fma(").count()
                );
            }
        }
        assert_eq!(seen, 16);
    }

    /// The rows tile (lane_w.zig:96): whole 16-row tiles, capped at 32.
    #[test]
    fn the_rows_tile_is_whole_sixteens_capped_at_32() {
        for (rows, want) in [(1, 16), (16, 16), (17, 32), (32, 32), (33, 32)] {
            assert_eq!(row_block(rows), want, "rows {rows}");
        }
    }

    /// The kernel function's name, and a text without one refused.
    #[test]
    fn the_kernel_function_name_is_read_from_its_marker() {
        let text = "x\n[[kernel]] void lane_qmm(device float* A [[buffer(0)]]) {\n}";
        assert_eq!(function_name(text).unwrap(), "lane_qmm");
        assert_eq!(function_name("no kernel here"), Err(LaneError::LanePatch));
        assert_eq!(
            function_name("[[kernel]] void broken"),
            Err(LaneError::LanePatch)
        );
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        std::env::temp_dir().join(format!(
            "tensorfold-lane-w-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ))
    }

    fn words(bytes: &[u8], count: usize) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .take(count)
            .collect()
    }

    /// The port's walk for the run tables (upstream lane_w_test.zig:68 reads
    /// them through a whole pack): a written lane reads back as its runs with
    /// their column maps, and a 6/32 lane as its recorded pair.
    #[test]
    fn a_packs_runs_read_back_with_their_maps_and_a_six_bit_lane_as_its_pair() {
        use crate::pack_io::Out;
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let widths = [(8u8, 64usize), (3, 64)];
        let members: Vec<pack_lane::Q> = widths
            .iter()
            .enumerate()
            .map(|(i, (bits, group))| pack_lane::synthetic(40 + i as u8, 4, 64, *bits, *group))
            .collect();
        let mut out = Out::init();
        pack_lane::put_lane(&mut out, "L0.att.proj", &members).unwrap();
        // 32 rows tile, so the uniform 6/32 lane keeps its bytes and no table
        pack_lane::put_lane(
            &mut out,
            "L0.att.o",
            &[pack_lane::synthetic(60, 32, 64, 6, 32)],
        )
        .unwrap();
        let path = temp_path("lane.safetensors");
        out.write(path.to_str().unwrap(), "test").unwrap();
        let mut r = Run::init(gpu);
        r.index_file(path.to_str().unwrap()).unwrap();

        let wide = of(&mut r, "L0.att.proj").unwrap().unwrap();
        assert_eq!(wide.runs.len(), 2);
        assert_eq!(wide.n, 8);
        assert_eq!(
            (wide.runs[0].bits, wide.runs[0].n, wide.runs[0].group),
            (8, 4, 64)
        );
        assert_eq!((wide.runs[1].bits, wide.runs[1].n), (3, 4));
        assert_eq!(wide.runs[0].k, 64);
        // the maps put each run's columns at their fused places
        assert_eq!(
            words(wide.runs[0].map.as_ref().unwrap().b.bytes(), 4),
            [0, 1, 2, 3]
        );
        assert_eq!(
            words(wide.runs[1].map.as_ref().unwrap().b.bytes(), 4),
            [4, 5, 6, 7]
        );
        // a width-run lane refuses the recorded read
        let other = lane_of(&mut r, "L0.att.proj").unwrap();
        assert_eq!(other.recorded().err(), Some(LaneError::LaneNot6Bit32));
        // the 6/32 lane has no runs table: its recorded pair is the lane
        let lane = lane_of(&mut r, "L0.att.o").unwrap();
        assert!(lane.w.is_none());
        let six = lane.recorded().unwrap();
        // 32 rows of 64 columns at 6 bits: twelve words a row
        assert_eq!(six.wq.b.bytes().len(), 32 * (64 * 6 / 32) * 4);
        std::fs::remove_file(&path).unwrap();
    }

    /// The Metal-bound walk: a lane spec compiles from the patched text on this
    /// device and is kept, and a shape the lane cannot read is refused before
    /// any compile.
    #[test]
    fn a_lane_spec_compiles_once_and_is_kept() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let device = gpu.device();
        let mut cache = Cache::new();
        let s = Spec {
            n: 32,
            k: 64,
            bits: 4,
            group: 32,
            tmr: 1,
            ld: 32,
            mapped: false,
            tiled: true,
        };
        pipeline(device, &mut cache, s).unwrap();
        assert_eq!(cache.len(), 1);
        // the second call is the cache hit
        pipeline(device, &mut cache, s).unwrap();
        assert_eq!(cache.len(), 1);
        // a width not in fours has no lane shape
        assert!(matches!(
            pipeline(device, &mut cache, Spec { n: 33, ..s }),
            Err(PipelineError::Lane(LaneError::LaneShape))
        ));
    }

    /// The dispatch walk: a launched run writes its output through the real
    /// lane kernel. Zero tables and inputs make every output zero, which
    /// pins the plumbing (spec, buffers, grid, mdims); the exact arithmetic
    /// is upstream's golden lane test, not yet ported.
    #[test]
    fn a_lane_launch_dispatches_into_its_output() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        // one run: 4 columns over 64 inputs at 4/32
        let wq = gpu.buffer_with_len(4 * (64 * 4 / 32) * 4);
        let sbt = gpu.buffer_with_len((64 / 32) * 4 * 2 * 2);
        let x = gpu.buffer_with_len(64 * 2);
        let mut mdims = gpu.buffer_with_len(8);
        mdims.bytes_mut().copy_from_slice(
            &[1i32, 16]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        let y = gpu.buffer_with_len(4 * 2);
        let wide = Wide {
            runs: vec![Product {
                wq: Buf { b: wq, off: 0 },
                sbt: Buf { b: sbt, off: 0 },
                n: 4,
                k: 64,
                bits: 4,
                group: 32,
                map: None,
                tiled: false,
            }],
            n: 4,
        };
        let r = Run::init(gpu);
        let mut cache = Cache::new();
        let pass = r.gpu.compute_pass();
        let enc = pass.encoder();
        launch(
            &r,
            &enc,
            &mut cache,
            &wide,
            "lane_qmm_bytes_grouped@att.o",
            &Buf { b: x, off: 0 },
            &Buf { b: mdims, off: 0 },
            1,
            &Buf {
                b: y.clone(),
                off: 0,
            },
        )
        .unwrap();
        pass.submit().unwrap();
        assert!(y.bytes().iter().all(|b| *b == 0));
    }
}
