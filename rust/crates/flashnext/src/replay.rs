//! Flash Next on our Metal runtime: the Python engine's recorded kernels
//! (a dump from tools/zig/flashnext_dump.py) replayed from Rust, with our
//! own kernels for wide experts, prompt chunks, block selection and
//! GPU-side rounds.
//!
//! Port of `zig/src/families/flashnext/replay.zig` — this tranche the
//! runner's foundation (upstream lines 1-1460): the constants, Buf,
//! Variant/Site, the Run struct with its index/variants/roles maps, the
//! checked-in compile path (the dump path waits for a MappedFile port and
//! stays a debug seam), the glue/xnew/hc_up pipelines, and the launch
//! helpers (bindV/call/callAs/callRows, hcProject, the experts, the dense
//! projections, the repack). The two structural seams against upstream:
//! the encoder is a parameter, never a Run field (the port's engine
//! contract — the pass opens on the caller's Command), and TP is Phase 3
//! (the experts' own-rows split is the plain path until then).

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::os::fd::{AsRawFd, RawFd};
use std::rc::Rc;

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::sync::SharedEvent;
use tensorfold_metal::{Buffer, Device, Encoder, Gpu, MTLResourceOptions, Pipeline};

use crate::generated_sources;
use crate::roles_gen;
use crate::sources;

// Upstream: replay.zig:18-28 — the pinned runner dimensions live in
// sources.rs with their pin test; the runner re-exports them.
pub use crate::sources::{CAP, CS_ROW, D, GROUPS, LAYERS, MAXR, PLE_TAIL, SO_ROW, VOCAB, WIDE};

#[allow(dead_code)] // the vocabulary head's 32-column tiles; the head tranche reads it
const HEAD_TILES: usize = VOCAB / 32;

/// Upstream: replay.zig:16 — every resident weight and scratch buffer is
/// shared and untracked.
pub fn opts() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// Why a runner step refused (upstream's error set over the foundation).
#[derive(Debug)]
pub enum Error {
    OpenFailed,
    MissingTensor(String),
    NoTensor(String),
    NoSite(String),
    Arity(String),
    NoShape(String),
    DuplicateSite,
    NoSource,
    NoGateup,
    NoKernel,
    HcConstants,
    NoHcHeader,
    BadPackTable,
    LanePatch,
    GdnPatch,
    Compile(String),
    GpuFailed(String),
    Io(std::io::Error),
    Json(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::OpenFailed => write!(f, "the tensor file failed to open"),
            Error::MissingTensor(name) => write!(f, "no tensor {name}"),
            Error::NoTensor(name) => write!(f, "no tensor {name}"),
            Error::NoSite(name) => write!(f, "no launch site {name}"),
            Error::Arity(name) => write!(f, "{name}: the launch's arity is wrong"),
            Error::NoShape(name) => write!(f, "no shape {name}"),
            Error::DuplicateSite => write!(f, "the role table lists a site twice"),
            Error::NoSource => write!(f, "no kernel source for a variant"),
            Error::NoGateup => write!(f, "no qa_expert_gateup variant"),
            Error::NoKernel => write!(f, "no kernel in a source"),
            Error::HcConstants => write!(f, "a recorded hc_up variant lacks the constants"),
            Error::NoHcHeader => write!(f, "no qa_hc_down_row variant for the header"),
            Error::BadPackTable => write!(f, "a pack table is malformed"),
            Error::LanePatch => write!(f, "the lane kernel's patch points missed"),
            Error::GdnPatch => write!(f, "the gdn kernel's patch points missed"),
            Error::Compile(m) => write!(f, "compile: {m}"),
            Error::GpuFailed(m) => write!(f, "gpu: {m}"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Json(m) => write!(f, "json: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<String> for Error {
    fn from(m: String) -> Self {
        Error::Compile(m)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A buffer with an offset, the runner's argument shape (upstream
/// replay.zig:30  Buf).
#[derive(Clone)]
pub struct Buf {
    pub b: Buffer,
    pub off: usize,
}

impl Buf {
    /// The same buffer `bytes` further on.
    pub fn at(&self, bytes: usize) -> Buf {
        Buf { b: self.b.clone(), off: self.off + bytes }
    }
}

/// One tensor of a safetensors file in the index, at its absolute offset
/// (upstream replay.zig:39  Entry; the fd rides the Run's open files).
#[derive(Clone, Copy)]
pub struct Entry {
    pub fd: RawFd,
    pub at: usize,
    pub len: usize,
}

/// A compiled kernel with its argument order (upstream replay.zig:40
/// Variant; the names own their text, the checked-in path fills them from
/// the static role table).
#[derive(Clone)]
pub struct Variant {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub meta: Vec<String>,
    pub pipe: Pipeline,
    pub file: String,
    pub name: String,
    pub text: String,
}

/// One role's launch shape (upstream replay.zig:41  Site).
#[derive(Clone)]
pub struct Site {
    pub v: Rc<Variant>,
    pub grid: (u64, u64, u64),
    pub tg: (u64, u64, u64),
}

/// A hyper-connection's three loaded pieces (upstream replay.zig:1666
/// Hc — the scale and the down's w/s/b and the up's w/s/b; the down pair
/// shares the pack's tensors with the block inject).
#[derive(Clone)]
pub struct Hc {
    pub scale: Buf,
    /// The `.widths` table (down, up) when not 6/32 (variants.zig:124).
    pub w: Option<[[usize; 2]; 2]>,
    pub dw: Buf,
    pub ds: Buf,
    pub db: Buf,
    pub uw: Buf,
    pub us: Buf,
    pub ub: Buf,
}

/// A lane projection's two pack tensors (upstream replay.zig:1667  Lane).
#[derive(Clone)]
pub struct Lane {
    pub wq: Buf,
    pub sbt: Buf,
    /// The lane's runs at other widths, when the pack has them
    /// (lane_w.zig's Wide).
    pub w: Option<crate::lane_w::Wide>,
}

/// The glue pipelines both compile paths share (upstream's compileGlue
/// fields, grouped so one compile fills them together).
pub struct Glue {
    pub kv: Pipeline,
    pub argmax: Pipeline,
    pub add: Pipeline,
    pub argids: Pipeline,
    pub pleids: Pipeline,
    pub copy: Pipeline,
    pub accept: Pipeline,
    pub lookup: Pipeline,
    pub take: Pipeline,
    pub repack_w: Pipeline,
    pub repack_s: Pipeline,
    pub touch: Pipeline,
    pub sel_meta: Pipeline,
    pub pool_abs: Pipeline,
    pub sink: Buf,
}

/// The FZ_XNEW pipelines (upstream's compileXnew fields).
pub struct Xnew {
    pub xgu: Pipeline,
    pub xdown: Pipeline,
    pub dense8: Pipeline,
    pub dense16: Pipeline,
    pub route: Pipeline,
    pub router: Pipeline,
    pub xfused: Pipeline,
    pub xgu_sx: Pipeline,
    pub xdown_sx: Pipeline,
    pub ggu: Pipeline,
    pub gdown: Pipeline,
    pub xpart: Buf,
    pub xdone: Buf,
    pub ul: Buf,
}

/// The runner (upstream replay.zig:892  Run). The fields the dump path
/// alone touches (tp, the recorded plan's maps' dump-only corners) stay
/// Phase 3; the encoder rides the launch calls (the port's engine
/// contract).
pub struct Run {
    pub gpu: Gpu,
    pub index: HashMap<String, Entry>,
    /// the open tensor files, keeping their fds alive
    files: Vec<std::fs::File>,
    pub variants: HashMap<String, Rc<Variant>>,
    /// The lane kernels compiled for this run's widths (lane_w.zig's Cache).
    pub wide_pipes: crate::lane_w::Cache,
    pub roles: HashMap<String, Site>,
    pub shapes: std::cell::RefCell<HashMap<String, Buffer>>,
    pub loaded: usize,
    pub rows: std::cell::Cell<usize>,
    pub fused_xsum: bool,
    pub serial: bool,
    /// The compute pass being encoded into, owned so a cut can swap it
    /// (replay_run.zig's enc; the driver tranche fills it).
    pub enc: Option<tensorfold_metal::owned_pass::Pass>,
    /// The 4/32 expert kernels read scales and biases through the scale index
    /// (replay_run.zig:78).
    pub sb_index: bool,
    /// Each projection's scale-index pair by its codes buffer's identity
    /// (replay_run.zig:79).
    pub sbix: HashMap<crate::scale_index::Key, [Buf; 2]>,
    /// The most distinct pairs any indexed tensor has (replay_run.zig:80).
    pub sb_pairs: usize,
    pub glue: Option<Glue>,
    pub gpu_round: bool,
    /// the arena's history metadata words (RING_WORDS a round; the decode
    /// rounds' ring and its words land with the rounds tranche)
    pub ar: Option<Buf>,
    pub probe: Option<Buf>,
    /// FZ_DBENCH: every layer's router logits, MAXR * 513 floats a layer
    pub lg_probe: Option<Buf>,
    pub xnew: bool,
    pub xnew_pipes: Option<Xnew>,
    pub dense: bool,
    pub dense_target: bool,
    pub skip: u32,
    /// FZ_HCSKIP: hyper-connection knock-outs by kernel (1 norms, 2 downs, 4 ups)
    pub hcskip: u32,
    /// fz_hc_up for the hyper-connection's up projection at 3-8 rows (the recorded kernels' bits)
    pub hc_up: bool,
    pub hc_up_pipe: Option<Pipeline>,
    pub xnew_header: String,
    pub split: bool,
    pub gdn_step: bool,
    pub hc_mma: bool,
    pub event: Option<SharedEvent>,
    pub event_value: u64,
    pub grouped: bool,
    pub gskip: u32,
    pub xpack: bool,
    pub xfused: bool,
    pub xsx: bool,
    pub copy: bool,
    pub prefetch: bool,
    pub lane_new: bool,
    /// groups a simdgroup reads ahead in core lane
    pub lane_pf: usize,
    pub ngram: String,
    /// the DeltaNet window step on fz_gdn (gdn.rs) when set
    pub gdn_pipe: Option<Pipeline>,
    /// GPU-side rounds: fz_gdn keeping one state a layer, kept rows replayed (gdn.rs)
    pub gdn_kept: Option<Pipeline>,
    /// long contexts: the indexer's pool, scores and selection
    pub sel: std::cell::RefCell<Option<Select>>,
    /// the same in GPU-side rounds
    pub gsel: std::cell::RefCell<Option<GSelect>>,
    /// dense lane's compiled pipelines by layout key (upstream's lane_pipes)
    pub lane_pipes: std::cell::RefCell<HashMap<u64, Pipeline>>,
    /// the recorded lane kernels' N, K, SK by variant name (upstream's lane_shape)
    pub lane_shape: std::cell::RefCell<HashMap<String, [usize; 3]>>,
}

impl Run {
    /// The runner over the GPU (upstream constructs the struct directly).
    pub fn init(gpu: Gpu) -> Run {
        Run {
            gpu,
            index: HashMap::new(),
            files: Vec::new(),
            variants: HashMap::new(),
            wide_pipes: HashMap::new(),
            roles: HashMap::new(),
            shapes: std::cell::RefCell::new(HashMap::new()),
            loaded: 0,
            rows: std::cell::Cell::new(1),
            fused_xsum: false,
            serial: false,
            enc: None,
            sb_index: false,
            sbix: HashMap::new(),
            sb_pairs: 0,
            glue: None,
            gpu_round: false,
            ar: None,
            probe: None,
            lg_probe: None,
            xnew: false,
            xnew_pipes: None,
            dense: false,
            dense_target: false,
            skip: 0,
            hcskip: 0,
            hc_up: false,
            hc_up_pipe: None,
            xnew_header: String::new(),
            split: false,
            gdn_step: false,
            hc_mma: false,
            event: None,
            event_value: 0,
            grouped: false,
            gskip: 0,
            xpack: false,
            xfused: false,
            xsx: false,
            copy: false,
            prefetch: false,
            lane_new: false,
            lane_pf: 1,
            ngram: "shard_".to_string(),
            gdn_pipe: None,
            gdn_kept: None,
            sel: std::cell::RefCell::new(None),
            gsel: std::cell::RefCell::new(None),
            lane_pipes: std::cell::RefCell::new(HashMap::new()),
            lane_shape: std::cell::RefCell::new(HashMap::new()),
        }
    }

    pub fn device(&self) -> &Device {
        self.gpu.device()
    }

    /// A zeroed buffer, 64 bytes at least (upstream replay.zig:975
    /// buffer).
    /// Release a buffer the run held (upstream replay's release; the port's
    /// owned handle releases on drop).
    pub fn release(&mut self, buffer: Buffer) {
        drop(buffer);
    }

    pub fn buffer(&self, len: usize) -> Result<Buf> {
        let n = len.max(64);
        let mut b = self.gpu.buffer_with_options(n, opts());
        b.bytes_mut().fill(0);
        Ok(Buf { b, off: 0 })
    }

    /// Every tensor of a safetensors file in the index, at its absolute
    /// offset (upstream replay.zig:982  indexFile).
    pub fn index_file(&mut self, path: &str) -> Result<()> {
        let file = std::fs::File::open(path).map_err(|_| Error::OpenFailed)?;
        let mut head = [0u8; 8];
        read_all(file.as_raw_fd(), &mut head, 0)?;
        let n = u64::from_le_bytes(head) as usize;
        let mut text = vec![0u8; n];
        read_all(file.as_raw_fd(), &mut text, 8)?;
        let parsed: serde_json::Value =
            serde_json::from_slice(&text).map_err(|e| Error::Json(e.to_string()))?;
        let object = parsed
            .as_object()
            .ok_or_else(|| Error::Json("the header is not an object".into()))?;
        let fd = file.as_raw_fd();
        self.files.push(file);
        for (name, spec) in object {
            if name == "__metadata__" {
                continue;
            }
            let offs = spec
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::Json(format!("{name}: no data_offsets")))?;
            let lo = offs[0].as_u64().ok_or_else(|| Error::Json(format!("{name}: bad offset")))?
                as usize;
            let hi = offs[1].as_u64().ok_or_else(|| Error::Json(format!("{name}: bad offset")))?
                as usize;
            self.index.insert(name.clone(), Entry { fd, at: 8 + n + lo, len: hi - lo });
        }
        Ok(())
    }

    /// The index entry named `name` (upstream replay.zig:1003  entry).
    pub fn entry(&self, name: &str) -> Result<Entry> {
        self.index
            .get(name)
            .copied()
            .ok_or_else(|| Error::MissingTensor(name.to_string()))
    }

    /// The tensor named `name` in its own buffer (upstream replay.zig:1010
    /// load).
    pub fn load(&mut self, name: &str) -> Result<Buf> {
        let e = self.entry(name)?;
        let mut b = self.gpu.buffer_with_options(e.len.max(64), opts());
        read_all(e.fd, &mut b.as_mut_ptr_bytes()[..e.len], e.at)?;
        self.loaded += e.len;
        Ok(Buf { b, off: 0 })
    }

    /// Shards `first..first+count` of `suffix` concatenated into one
    /// buffer (PleTables' group; upstream replay.zig:1028  group).
    pub fn group(&mut self, first: usize, count: usize, suffix: &str) -> Result<Buf> {
        let mut total = 0usize;
        for s in first..first + count {
            total += self
                .entry(&format!(
                    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.{}{}.{suffix}",
                    self.ngram, s
                ))?
                .len;
        }
        let mut b = self.gpu.buffer_with_options(total, opts());
        let mut at = 0usize;
        for s in first..first + count {
            let e = self.entry(&format!(
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.{}{}.{suffix}",
                self.ngram, s
            ))?;
            read_all(e.fd, &mut b.as_mut_ptr_bytes()[at..at + e.len], e.at)?;
            at += e.len;
        }
        self.loaded += total;
        Ok(Buf { b, off: 0 })
    }

    /// Checked-in kernels and the role table serve with no dump, each
    /// variant compiled from its embedded source (upstream replay.zig:1046
    /// compileChecked).
    pub fn compile_checked(&mut self) -> Result<()> {
        let lanes = !self.device().tensor_units();
        for e in roles_gen::ENTRIES {
            if self.roles.contains_key(e.site) {
                return Err(Error::DuplicateSite);
            }
            let v = match self.variants.get(e.function) {
                Some(v) => v.clone(),
                None => {
                    let mut name = e.file.to_string();
                    if lanes && e.file.contains("lane_qmm_bytes_grouped") {
                        let at = name.find(".metal").ok_or(Error::NoSource)?;
                        name = format!("{}-lanes{}", &name[..at], &name[at..]);
                    }
                    let src = generated_sources::source(&name).ok_or(Error::NoSource)?;
                    let lib = Library::from_source(
                        self.device(),
                        src,
                        CompileOptions::mlx(),
                    )?;
                    let pipe = lib.pipeline(self.device(), e.function, false)?;
                    let nv = Rc::new(Variant {
                        inputs: e.inputs.iter().map(|s| s.to_string()).collect(),
                        outputs: e.outputs.iter().map(|s| s.to_string()).collect(),
                        meta: e.meta.iter().map(|s| s.to_string()).collect(),
                        pipe,
                        file: name,
                        name: e.function.to_string(),
                        text: src.to_string(),
                    });
                    self.variants.insert(nv.name.clone(), nv.clone());
                    nv
                }
            };
            self.roles.insert(
                e.site.to_string(),
                Site { v, grid: (e.grid[0] as u64, e.grid[1] as u64, e.grid[2] as u64), tg: (e.tg[0] as u64, e.tg[1] as u64, e.tg[2] as u64) },
            );
        }
        self.compile_glue()?;
        if self.xnew {
            // the checked-in gate/up kernel's header (simd_topk, bsilu)
            // with the full-width expert kernels after it
            let text = self
                .variants
                .values()
                .find(|v| v.file.contains("qa_expert_gateup"))
                .map(|v| v.text.clone())
                .ok_or(Error::NoGateup)?;
            self.compile_xnew(&text)?;
        }
        if self.hc_up {
            // the checked-in row kernels then
            match self.compile_hc() {
                Ok(()) => {}
                Err(e) => {
                    eprintln!("fz_hc_up off: {e}");
                    self.hc_up = false;
                }
            }
        }
        Ok(())
    }

    /// The glue and select pipelines both compile paths share (upstream
    /// replay.zig:1109  compileGlue).
    fn compile_glue(&mut self) -> Result<()> {
        let glue = Library::from_source(self.device(), sources::GLUE, CompileOptions::mlx())?;
        let p = |name: &str| -> Result<Pipeline> {
            Ok(glue.pipeline(self.device(), name, false)?)
        };
        let slib = Library::from_source(self.device(), sources::SELECT, CompileOptions::mlx())?;
        let sel_meta = slib.pipeline(self.device(), "fz_sel_meta", false)?;
        let pool_abs = slib.pipeline(self.device(), "fz_idx_pool_abs", false)?;
        let sink = self.buffer(64)?;
        self.glue = Some(Glue {
            kv: p("fz_kv_write")?,
            argmax: p("fz_argmax")?,
            add: p("fz_bcast_add")?,
            argids: p("fz_argmax_ids")?,
            pleids: p("fz_ple_ids")?,
            copy: p("fz_copy_kept")?,
            accept: p("fz_accept")?,
            lookup: p("fz_lookup")?,
            take: p("fz_mtp_take")?,
            repack_w: p("fz_repack_w")?,
            repack_s: p("fz_repack_s")?,
            touch: p("fz_touch")?,
            sel_meta,
            pool_abs,
            sink,
        });
        Ok(())
    }

    /// fz_xgu and friends after the gate/up kernel's header (simd_topk,
    /// bsilu): the recorded or checked-in text (upstream replay.zig:1131
    /// compileXnew).
    fn compile_xnew(&mut self, text: &str) -> Result<()> {
        let cut = text.find("[[kernel]]").ok_or(Error::NoKernel)?;
        let define = if self.xpack { "#define FZ_PACKED 1\n" } else { "#define FZ_PACKED 0\n" };
        let full = format!("{define}{}{}", &text[..cut], sources::XNEW);
        self.xnew_header = format!("{define}{}", &text[..cut]);
        let lib = Library::from_source(self.device(), &full, CompileOptions::mlx())?;
        let p = |name: &str| -> Result<Pipeline> {
            Ok(lib.pipeline(self.device(), name, false)?)
        };
        let xpart = self.buffer(MAXR * 11 * 4 * D * 4)?;
        let xdone = self.buffer(MAXR * 11 * 4)?;
        let ul = self.buffer((1 + 2 * 320 + 320 * 32) * 4)?;
        self.xnew_pipes = Some(Xnew {
            xgu: p("fz_xgu")?,
            xdown: p("fz_xdown")?,
            dense8: p("fz_dense8")?,
            dense16: p("fz_dense16")?,
            route: p("fz_route")?,
            router: p("fz_router")?,
            xfused: p("fz_xfused")?,
            xgu_sx: p("fz_xgu_sx")?,
            xdown_sx: p("fz_xdown_sx")?,
            ggu: p("fz_ggu")?,
            gdown: p("fz_gdown")?,
            xpart,
            xdone,
            ul,
        });
        Ok(())
    }

    /// fz_hc_up after the recorded qa_hc_down_row header, refused unless
    /// every recorded qa_hc_up variant has the constants it takes
    /// (upstream replay.zig:1171  compileHc).
    fn compile_hc(&mut self) -> Result<()> {
        let mut header: Option<String> = None;
        for v in self.variants.values() {
            if v.name.contains("qa_hc_down_row") {
                let text = variant_text(v)?;
                let at = text
                    .find("[[max_total_threads_per_threadgroup")
                    .ok_or(Error::NoKernel)?;
                header = Some(text[..at].to_string());
            }
            if !v.name.contains("qa_hc_up_") {
                continue;
            }
            let text = variant_text(v)?;
            for c in ["int S = 4;", "int D = 2560;", "int BITS = 6;", "int GS = 32;", "int LOW = 320;", "int KS = 10;"] {
                if !text.contains(c) {
                    return Err(Error::HcConstants);
                }
            }
        }
        let src = format!("{}{}", header.ok_or(Error::NoHcHeader)?, sources::HC_UP);
        let lib = Library::from_source(self.device(), &src, CompileOptions::mlx())?;
        self.hc_up_pipe = Some(lib.pipeline(self.device(), "fz_hc_up", false)?);
        Ok(())
    }

    /// One launch of `role` at the current row count, inputs and outputs
    /// in the variant's order (upstream replay.zig:1420  call).
    pub fn call(
        &self,
        enc: &Encoder<'_>,
        role: &str,
        ins: &[Buf],
        outs: &[Buf],
    ) -> Result<()> {
        self.call_as(enc, role, self.rows.get(), ins, outs)
    }

    /// `role` launched as recorded at `as_rows` rows (its kernel reads the
    /// row count at run time; upstream replay.zig:1395  callAs).
    pub fn call_as(
        &self,
        enc: &Encoder<'_>,
        role: &str,
        as_rows: usize,
        ins: &[Buf],
        outs: &[Buf],
    ) -> Result<()> {
        if self.skip & Self::class(role) != 0 {
            return Ok(());
        }
        if self.hcskip != 0 {
            for (i, n) in ["hc_norm", "hc_down", "hc_up"].iter().enumerate() {
                if self.hcskip & (1u32 << i) != 0 && role.contains(n) {
                    return Ok(());
                }
            }
        }
        let name = format!("{role}|{as_rows}");
        let s = self.roles.get(&name).ok_or_else(|| Error::NoSite(name.clone()))?;
        if ins.len() != s.v.inputs.len() || outs.len() != s.v.outputs.len() {
            eprintln!(
                "{name}: {} inputs and {} outputs given, the kernel takes {} and {}",
                ins.len(),
                outs.len(),
                s.v.inputs.len(),
                s.v.outputs.len()
            );
            return Err(Error::Arity(name));
        }
        enc.set_pipeline(&s.v.pipe);
        let mut at = 0usize;
        for (input, b) in s.v.inputs.iter().zip(ins) {
            enc.set_buffer(&b.b, b.off, at);
            at += 1;
            for suffix in ["_shape", "_strides", "_ndim"] {
                for m in &s.v.meta {
                    if m.len() == input.len() + suffix.len()
                        && m.starts_with(input.as_str())
                        && m.ends_with(suffix)
                    {
                        let shape = self
                            .shapes
                            .borrow()
                            .get(m.as_str())
                            .ok_or_else(|| Error::NoShape(m.clone()))?
                            .clone();
                        enc.set_buffer(&shape, 0, at);
                        at += 1;
                    }
                }
            }
        }
        for b in outs {
            enc.set_buffer(&b.b, b.off, at);
            at += 1;
        }
        enc.dispatch(s.grid, s.tg);
        if !self.serial {
            enc.barrier();
        }
        Ok(())
    }

    /// `role` at `rows` rows: the recorded one-row launch with its row
    /// dimension (the one that grows from one row to two) set to `rows`
    /// (upstream replay.zig:1429  callRows).
    pub fn call_rows(
        &self,
        enc: &Encoder<'_>,
        role: &str,
        rows: usize,
        ins: &[Buf],
        outs: &[Buf],
    ) -> Result<()> {
        let s1 = self
            .roles
            .get(&format!("{role}|1"))
            .ok_or_else(|| Error::NoSite(format!("{role}|1")))?;
        let s2 = self
            .roles
            .get(&format!("{role}|2"))
            .ok_or_else(|| Error::NoSite(format!("{role}|2")))?;
        let mut grid = s1.grid;
        if s2.grid.1 != s1.grid.1 {
            grid.1 = rows as u64 * s1.grid.1;
        } else if s2.grid.2 != s1.grid.2 {
            grid.2 = rows as u64 * s1.grid.2;
        }
        self.bind_v(enc, &s1.v, ins, outs)?;
        enc.dispatch(grid, s1.tg);
        if !self.serial {
            enc.barrier();
        }
        Ok(())
    }

    /// The variant's pipeline with its buffers in the recorded order, its
    /// `_shape`/`_strides`/`_ndim` metas reading the Run's shape buffers
    /// (upstream replay.zig:1421  bindV).
    pub fn bind_v(
        &self,
        enc: &Encoder<'_>,
        v: &Variant,
        ins: &[Buf],
        outs: &[Buf],
    ) -> Result<()> {
        bind_shapes(&self.shapes, enc, v, ins, outs)
    }

    /// The launch class of a role, for FZ_PROFILE's knock-outs (upstream
    /// replay.zig:1367  class).
    pub fn class(role: &str) -> u32 {
        const NAMES: [&str; 8] = ["hc_", "lane_qmm", "expert", "router", "gdn", "attn", "ple", "head"];
        if role.contains("@head") {
            return 1 << 7;
        }
        for (i, n) in NAMES.iter().enumerate() {
            if role.contains(n) {
                return 1u32 << i;
            }
        }
        0
    }

    /// A hyper-connection's down then up projection at `as_rows` from
    /// normed streams `hn` (sums of squares in `ssp`): the mixed rows and
    /// inject gates; with `hc_up` the up projection of 3-8 rows on
    /// fz_hc_up (the same bits; upstream replay.zig:1196  hcProject).
    #[allow(clippy::too_many_arguments)] // upstream hcProject's own shape
    pub fn hc_project(
        &self,
        enc: &Encoder<'_>,
        down: &str,
        up: &str,
        as_rows: usize,
        hn: &Buf,
        ssp: &Buf,
        hc: &Hc,
        eps: &Buf,
        rows: &Buf,
        part: &Buf,
        mixed: &Buf,
        inj: &Buf,
    ) -> Result<()> {
        self.call_as(
            enc,
            down,
            as_rows,
            &[hn.clone(), ssp.clone(), hc.scale.clone(), hc.dw.clone(), hc.ds.clone(), hc.db.clone(), eps.clone(), rows.clone()],
            std::slice::from_ref(part),
        )?;
        let ins = [
            hn.clone(),
            ssp.clone(),
            hc.scale.clone(),
            part.clone(),
            hc.uw.clone(),
            hc.us.clone(),
            hc.ub.clone(),
            eps.clone(),
            rows.clone(),
        ];
        if !self.hc_up || !(3..=8).contains(&as_rows) {
            return self.call_as(enc, up, as_rows, &ins, &[mixed.clone(), inj.clone()]);
        }
        if self.skip & Self::class(up) != 0 || self.hcskip & 4 != 0 {
            return Ok(());
        }
        let pipe = self.hc_up_pipe.as_ref().expect("compile_hc set hc_up_pipe");
        let nd: u32 = (hc.dw.b.len() / (WIDE * 6 / 8)) as u32;
        enc.set_pipeline(pipe);
        for (j, b) in ins.iter().chain([mixed, inj]).enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
        enc.set_value(&nd, 11);
        enc.dispatch(
            ((D / 16 * 640) as u64, (as_rows.div_ceil(4)) as u64, 1),
            (640, 1, 1),
        );
        if !self.serial {
            enc.barrier();
        }
        Ok(())
    }

    /// FZ_XPACK: an expert set's rows (gate, up, shared gate, shared up,
    /// down, shared down) to the packed layout (upstream replay.zig:1246
    /// repack) — its own command buffer, waited.
    pub fn repack(&self, ex: &[Buf]) -> Result<()> {
        let pass = self.gpu.command().compute();
        {
        let enc = pass.encoder();
        for j in 0..6 {
            let parts: u32 = if j < 4 { 16 } else { 4 };
            let d = [parts, 5u32];
            let words = ex[j * 3].b.len() / 4;
            let rows = words / (parts as usize * 30);
            let glue = self.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.repack_w);
            enc.set_buffer(&ex[j * 3].b, ex[j * 3].off, 0);
            enc.set_value(&d, 1);
            enc.dispatch(((128 * rows) as u64, 1, 1), (128, 1, 1));
            for k in 1..3 {
                enc.set_pipeline(&glue.repack_s);
                enc.set_buffer(&ex[j * 3 + k].b, ex[j * 3 + k].off, 0);
                enc.set_value(&d, 1);
                enc.dispatch(((128 * rows) as u64, 1, 1), (128, 1, 1));
            }
        }
        }
        pass.submit().map_err(Error::GpuFailed)
    }

    /// FZ_PREFETCH: stream `b` into the cache beside the next launch (no
    /// barrier between them; upstream replay.zig:1273  touch).
    pub fn touch(&self, enc: &Encoder<'_>, b: &Buf) {
        if !self.prefetch {
            return;
        }
        let n: u32 = ((b.b.len() - b.off) / 16) as u32;
        let glue = self.glue.as_ref().expect("compileGlue");
        enc.set_pipeline(&glue.touch);
        enc.set_buffer(&b.b, b.off, 0);
        enc.set_buffer(&glue.sink.b, 0, 1);
        enc.set_value(&n, 2);
        enc.dispatch((256 * 64, 1, 1), (256, 1, 1));
    }

    /// fz_copy_kept: `layers` copies of `n` words from row
    /// (keep + base) of src (row and layer strides in words; upstream
    /// replay.zig:1284  copyKept).
    #[allow(clippy::too_many_arguments)] // upstream copyKept's own shape
    pub fn copy_kept(
        &self,
        enc: &Encoder<'_>,
        src: &Buf,
        dst: &Buf,
        n: usize,
        row: usize,
        src_stride: usize,
        dst_stride: usize,
        layers: usize,
        base: i32,
    ) {
        let glue = self.glue.as_ref().expect("compileGlue");
        enc.set_pipeline(&glue.copy);
        enc.set_buffer(&src.b, src.off, 0);
        enc.set_buffer(&dst.b, dst.off, 1);
        let ar = self.ar.as_ref().expect("the rounds' arena set");
        enc.set_buffer(&ar.b, ar.off, 2);
        let p = [n as u32, row as u32, src_stride as u32, dst_stride as u32];
        enc.set_value(&p, 3);
        enc.set_value(&base, 4);
        enc.dispatch((n as u64, layers as u64, 1), (256, 1, 1));
        if !self.serial {
            enc.barrier();
        }
    }

    /// y = x W for `rows` rows of K inputs through fz_dense (blocks of 8
    /// rows; 16 K-slices for narrow outputs). One row's dense projection
    /// over output tiles [t0, t0 + tn) only (32 outputs a tile), in the
    /// full layout (upstream replay.zig:1299  denseTiles).
    #[allow(clippy::too_many_arguments)] // upstream denseTiles's own shape
    pub fn dense_tiles(
        &self,
        enc: &Encoder<'_>,
        x: &Buf,
        k: usize,
        l: &Lane,
        y: &Buf,
        t0: usize,
        tn: usize,
    ) {
        if tn == 0 {
            return;
        }
        let n = l.wq.b.len() * 4 / (3 * k);
        let narrow = n <= 4096;
        let dims = [1u32, n as u32, k as u32, t0 as u32];
        let pipes = self.xnew_pipes.as_ref().expect("compileXnew");
        enc.set_pipeline(if narrow { &pipes.dense16 } else { &pipes.dense8 });
        enc.set_buffer(&x.b, x.off, 0);
        enc.set_buffer(&l.wq.b, l.wq.off, 1);
        enc.set_buffer(&l.sbt.b, l.sbt.off, 2);
        enc.set_buffer(&y.b, y.off, 3);
        enc.set_value(&dims, 4);
        let sk: usize = if narrow { 16 } else { 8 };
        enc.dispatch(((32 * sk * tn) as u64, 1, 1), ((32 * sk) as u64, 1, 1));
        if !self.serial {
            enc.barrier();
        }
    }

    /// `rows` rows of the same, eight at a time (upstream replay.zig:1320
    /// denseRows).
    pub fn dense_rows(
        &self,
        enc: &Encoder<'_>,
        x: &Buf,
        k: usize,
        l: &Lane,
        rows: usize,
        y: &Buf,
    ) {
        let n = l.wq.b.len() * 4 / (3 * k);
        let narrow = n <= 4096;
        let pipes = self.xnew_pipes.as_ref().expect("compileXnew");
        let mut at = 0usize;
        while at < rows {
            let rr = 8.min(rows - at);
            let dims = [rr as u32, n as u32, k as u32, 0];
            enc.set_pipeline(if narrow { &pipes.dense16 } else { &pipes.dense8 });
            enc.set_buffer(&x.b, x.off + at * k * 2, 0);
            enc.set_buffer(&l.wq.b, l.wq.off, 1);
            enc.set_buffer(&l.sbt.b, l.sbt.off, 2);
            enc.set_buffer(&y.b, y.off + at * n * 2, 3);
            enc.set_value(&dims, 4);
            let sk: usize = if narrow { 16 } else { 8 };
            enc.dispatch(((32 * sk * (n / 32)) as u64, 1, 1), ((32 * sk) as u64, 1, 1));
            if !self.serial {
                enc.barrier();
            }
            at += 8;
        }
    }

    /// The router's logits for up to `rows` rows (the count itself read
    /// from `rows_buf`): fz_router, the recorded kernel's bits with its
    /// rows in parallel, under FZ_XNEW; the recorded launch otherwise
    /// (upstream replay.zig:1338  router).
    #[allow(clippy::too_many_arguments)] // upstream router's own shape
    pub fn router(
        &self,
        enc: &Encoder<'_>,
        role: &str,
        x: &Buf,
        w: &Buf,
        rows_buf: &Buf,
        out: &Buf,
        rows: usize,
    ) -> Result<()> {
        if !self.xnew {
            return self.call(enc, role, &[x.clone(), w.clone(), rows_buf.clone()], std::slice::from_ref(out));
        }
        if self.skip & Self::class(role) != 0 {
            return Ok(());
        }
        let pipes = self.xnew_pipes.as_ref().expect("compileXnew");
        enc.set_pipeline(&pipes.router);
        for (j, b) in [x, w, rows_buf, out].iter().enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
        enc.dispatch_groups(((rows * 513).div_ceil(8) as u64, 1, 1), (256, 1, 1));
        if !self.serial {
            enc.barrier();
        }
        Ok(())
    }

    /// The MoE's routed and shared experts for `rows` rows: gate/up (with
    /// routing) then down (upstream replay.zig:1348  experts; the TP
    /// split is Phase 3, the plain path until then).
    #[allow(clippy::too_many_arguments)] // upstream experts's own shape
    pub fn experts(
        &self,
        enc: &Encoder<'_>,
        gu_role: &str,
        down_role: &str,
        x: &Buf,
        lg: &Buf,
        e: &[Buf; 18],
        act: &Buf,
        pick: &Buf,
        wts: &Buf,
        rows_buf: &Buf,
        y: &Buf,
    ) -> Result<()> {
        if self.skip & (1 << 2) != 0 {
            return Ok(());
        }
        if !self.xnew {
            self.call(
                enc,
                gu_role,
                &[
                    x.clone(), lg.clone(), e[0].clone(), e[1].clone(), e[2].clone(), e[3].clone(),
                    e[4].clone(), e[5].clone(), e[6].clone(), e[7].clone(), e[8].clone(),
                    e[9].clone(), e[10].clone(), e[11].clone(),
                ],
                &[act.clone(), pick.clone(), wts.clone()],
            )?;
            self.call(
                enc,
                down_role,
                &[
                    act.clone(), pick.clone(), e[12].clone(), e[13].clone(), e[14].clone(),
                    e[15].clone(), e[16].clone(), e[17].clone(), rows_buf.clone(),
                ],
                std::slice::from_ref(y),
            )?;
            return Ok(());
        }
        if self.xfused {
            // gate/up and down in one launch
            let pipes = self.xnew_pipes.as_ref().expect("compileXnew");
            enc.set_pipeline(&pipes.xfused);
            let fb: Vec<&Buf> = vec![
                x, lg, &e[0], &e[1], &e[2], &e[3], &e[4], &e[5], &e[6], &e[7], &e[8], &e[9],
                &e[10], &e[11], &e[12], &e[13], &e[14], &e[15], &e[16], &e[17], pick, wts, y,
                &pipes.xpart, &pipes.xdone,
            ];
            for (j, b) in fb.iter().enumerate() {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((512 * 4, (self.rows.get() * 11) as u64, 1), (512, 1, 1));
            if !self.serial {
                enc.barrier();
            }
            return Ok(());
        }
        if self.grouped && self.rows.get() > 1 {
            // each distinct expert read once for every row that picked it
            let pipes = self.xnew_pipes.as_ref().expect("compileXnew");
            if self.gskip & 1 == 0 {
                enc.set_pipeline(&pipes.route);
                for (j, b) in [lg, rows_buf, pick, wts, &pipes.ul].iter().enumerate() {
                    enc.set_buffer(&b.b, b.off, j);
                }
                enc.dispatch((32 * self.rows.get() as u64, 1, 1), (32 * self.rows.get() as u64, 1, 1));
                if !self.serial {
                    enc.barrier();
                }
            }
            if self.gskip & 2 != 0 {
                return Ok(());
            }
            enc.set_pipeline(&pipes.ggu);
            let ggu: Vec<&Buf> = vec![
                x, &pipes.ul, &e[0], &e[1], &e[2], &e[3], &e[4], &e[5], &e[6], &e[7], &e[8],
                &e[9], &e[10], &e[11], act, rows_buf,
            ];
            for (j, b) in ggu.iter().enumerate() {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((128, 80, (self.rows.get() * 10 + 1) as u64), (128, 1, 1));
            if !self.serial {
                enc.barrier();
            }
            if self.gskip & 4 != 0 {
                return Ok(());
            }
            enc.set_pipeline(&pipes.gdown);
            let gdn: Vec<&Buf> = vec![
                act, &pipes.ul, &e[12], &e[13], &e[14], &e[15], &e[16], &e[17], rows_buf, y,
            ];
            for (j, b) in gdn.iter().enumerate() {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((128, 80, (self.rows.get() * 10 + 1) as u64), (128, 1, 1));
            if !self.serial {
                enc.barrier();
            }
            return Ok(());
        }
        let own = [0u32, self.rows.get() as u32, 0, 0]; // TP Phase 3: the whole window is this rank's
        let pairs = self.rows.get() * 11;
        let pipes = self.xnew_pipes.as_ref().expect("compileXnew");
        enc.set_pipeline(if self.xsx { &pipes.xgu_sx } else { &pipes.xgu });
        let gu: Vec<&Buf> = vec![
            x, lg, &e[0], &e[1], &e[2], &e[3], &e[4], &e[5], &e[6], &e[7], &e[8], &e[9], &e[10],
            &e[11], act, pick, wts,
        ];
        for (j, b) in gu.iter().enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
        enc.set_value(&own, 17);
        enc.dispatch((128, 80, pairs as u64), (128, 1, 1));
        if !self.serial {
            enc.barrier();
        }
        enc.set_pipeline(if self.xsx { &pipes.xdown_sx } else { &pipes.xdown });
        let dn: Vec<&Buf> = vec![
            act, pick, &e[12], &e[13], &e[14], &e[15], &e[16], &e[17], rows_buf, y,
        ];
        for (j, b) in dn.iter().enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
        enc.set_value(&own, 10);
        enc.dispatch((128, 80, pairs as u64), (128, 1, 1));
        if !self.serial {
            enc.barrier();
        }
        Ok(())
    }
}

/// A variant's source: the embedded text when the run is checked-in, else
/// its recorded file (upstream replay.zig:1187  variantText).
pub fn variant_text(v: &Variant) -> Result<String> {
    if !v.text.is_empty() {
        return Ok(v.text.clone());
    }
    Ok(std::fs::read_to_string(&v.file)?)
}

/// `pread` whole, restarts on short reads (upstream replay.zig:883
/// readAll).
/// A tensor read into host `u32`s (variants.zig:25 table).
///
/// # Errors
/// The runner's own refusals: a missing tensor, a byte count not in words, or
/// a read failure.
pub fn table(r: &mut Run, name: &str) -> Result<Vec<u32>> {
    let e = r.entry(name)?;
    if e.len % 4 != 0 {
        return Err(Error::BadPackTable);
    }
    let mut bytes = vec![0u8; e.len];
    read_all(e.fd, &mut bytes, e.at)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
        .collect())
}

pub fn read_all(fd: RawFd, dest: &mut [u8], at: usize) -> Result<()> {
    let mut done = 0usize;
    while done < dest.len() {
        let n = unsafe {
            libc::pread(
                fd,
                dest[done..].as_mut_ptr() as *mut std::ffi::c_void,
                dest.len() - done,
                (at + done) as libc::off_t,
            )
        };
        if n < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        if n == 0 {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "the tensor file ended early",
            )));
        }
        done += n as usize;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    /// One device per test process: multiple MTLDevices deadlock the
    /// process teardown (the GLM engine's tests share theirs the same way).
    fn shared_gpu() -> &'static Gpu {
        static GPU: OnceLock<Gpu> = OnceLock::new();
        GPU.get_or_init(|| Gpu::open().expect("no gpu"))
    }

    /// The launch-class bits (upstream replay.zig:1367  class).
    #[test]
    fn the_class_bits_pin() {
        assert_eq!(1 << 0, Run::class("qa_hc_down@ahc"));
        assert_eq!(1 << 1, Run::class("lane_qmm_bytes_grouped@att.o"));
        assert_eq!(1 << 2, Run::class("qa_expert_gateup@moe.gate"));
        assert_eq!(1 << 3, Run::class("q4_router_float@moe"));
        assert_eq!(1 << 4, Run::class("q4_gdn@gdn"));
        assert_eq!(1 << 5, Run::class("q4_attn_prep@att"));
        assert_eq!(1 << 6, Run::class("qa_ple_lookup@ple"));
        assert_eq!(1 << 7, Run::class("lane_qmm_bytes_grouped@head"));
        // the mtp stem keeps the same place bits
        assert_eq!(1 << 5, Run::class("mtp:q4_attn_prep@mtp.att"));
        assert_eq!(0, Run::class("fz_something"));
    }

    /// Buf.at rides the offset (upstream replay.zig:34  at).
    #[test]
    fn buf_at_pins() {
        let gpu = shared_gpu().clone();
        let b = Run::init(gpu).buffer(128).unwrap();
        assert_eq!(0, b.off);
        assert_eq!(64, b.at(64).off);
        assert_eq!(36, b.at(36).off);
        // the chain rides the first offset
        assert_eq!(100, b.at(64).at(36).off);
    }

    /// The compile-checked path over the real sources: every recorded
    /// variant compiles on this device, the role table fills, the glue
    /// pipelines and sink exist, and hc_up's constants hold on the
    /// recorded kernels.
    #[test]
    fn the_checked_compile_builds_every_variant() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        r.hc_up = true; // compile_hc runs (and downgrades on refusal, like upstream)
        r.compile_checked().unwrap();
        // the variants dedupe by mangled function name: fewer variants than sites
        assert_eq!(roles_gen::ENTRIES.len(), r.roles.len());
        assert!(r.variants.len() < r.roles.len(), "the variants dedupe");
        assert!(r.variants.len() > 40);
        let glue = r.glue.as_ref().expect("compileGlue");
        assert_eq!(64, glue.sink.b.len());
        // the hc_up pipeline compiled (the recorded kernels carry the constants)
        if r.hc_up {
            assert!(r.hc_up_pipe.is_some(), "fz_hc_up compiled");
        }
        // xnew is off by default: no expert pipelines
        assert!(r.xnew_pipes.is_none());
        // every role's site resolves through call_as's lookup shape
        let s = r.roles.get("lane_qmm_bytes_grouped@att.o|1").expect("the site");
        assert_eq!(
            "custom_kernel_lane_qmm_bytes_grouped_68a0697c6f38c26d_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t",
            s.v.name
        );
        assert_eq!(5, s.v.inputs.len());
        assert_eq!(1, s.v.outputs.len());
    }

    /// The arity refusal names the site (upstream callAs's arity log).
    #[test]
    fn call_as_refuses_wrong_arity() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        r.compile_checked().unwrap();
        let pass = r.gpu.command().compute();
        let x = r.buffer(64).unwrap();
        let err = {
            let enc = pass.encoder();
            let err = r
                .call_as(
                    &enc,
                    "lane_qmm_bytes_grouped@att.o",
                    1,
                    std::slice::from_ref(&x),
                    std::slice::from_ref(&x),
                )
                .unwrap_err();
            enc.end();
            err
        };
        assert!(matches!(err, Error::Arity(_)), "{err}");
    }

    /// read_all's exact read and its short-file refusal.
    #[test]
    fn read_all_pins() {
        let dir = std::env::temp_dir().join(format!("fz-readall-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blob");
        std::fs::write(&path, b"hello world").unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let fd = f.as_raw_fd();
        let mut buf = [0u8; 5];
        read_all(fd, &mut buf, 6).unwrap();
        assert_eq!(b"world", &buf);
        let mut big = [0u8; 12];
        assert!(read_all(fd, &mut big, 6).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// The decode rounds' constants and helpers (upstream replay.zig:1458-1491).
// ---------------------------------------------------------------------------

pub use crate::sources::{
    AR_ABS_KV, AR_ABS_NK, AR_ABS_POS, AR_CHAIN, AR_CHAIN_STRIDE, AR_HLEN, AR_KV, AR_NK, AR_POS,
    AR_WORDS, RING_WORDS,
};

/// The vocabulary head's 512-best blocks and their tail.
pub const TOP: usize = 512;
pub const KW: usize = 4 * TOP + 3;
/// catchUp's first-block slots: the target's attention layers, then the head.
pub const CATCH: usize = LAYERS / 4 + 1;

/// Slot k's first block into `words` (CATCH slots of 64 words, 256 bytes
/// apart); its byte offset (upstream replay.zig:1477  catchSlot).
pub fn catch_slot(words: &mut [i32], k: usize, first: usize) -> usize {
    words[k * 64] = first as i32;
    k * 256
}

/// The runner's typed i32 view over a buffer's first `n` words (upstream's
/// `buf.slice(i32, n)` on shared storage).
pub fn buf_i32(b: &mut Buffer, n: usize) -> &mut [i32] {
    let bytes = b.as_mut_ptr_bytes();
    assert!(n * 4 <= bytes.len());
    unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut i32, n) }
}

/// The runner's typed f32 view (the same shared-storage rule).
pub fn buf_f32(b: &mut Buffer, n: usize) -> &mut [f32] {
    let bytes = b.as_mut_ptr_bytes();
    assert!(n * 4 <= bytes.len());
    unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut f32, n) }
}

// ---------------------------------------------------------------------------
// Block selection past 512 blocks (upstream replay.zig:1493  Select).
// ---------------------------------------------------------------------------

/// The per-layer accessors the selection rides (upstream's anytype over
/// the sparse-attention layers and the head).
pub trait PooledLayer {
    fn raw(&self) -> &Buf;
    fn pool(&self) -> &Buf;
    fn pooled(&self) -> &Buf;
    fn pooled_n(&self) -> usize;
    fn set_pooled_n(&mut self, n: usize);
}

/// Past 512 complete 4-key blocks the attention reads each row's 512 best
/// blocks and its tail: the recorded pool, scores and selection kernels
/// (dispatched at any context), with per-row metadata from the host
/// (upstream replay.zig:1493  Select).
pub struct Select {
    pub pool: Rc<Variant>,
    pub scores: Rc<Variant>,
    pub select: Rc<Variant>,
    /// encode's first block, read at run time: one window a command buffer
    pub start: Buf,
    /// catchUp's, one slot a layer (CATCH): one command buffer catches up
    /// every layer
    pub starts: Buf,
    pub sc: Buf,
    pub keys: Buf,
    pub complete: Buf,
    pub ends: Buf,
    pub counts: Buf,
    pub sparse: Buf,
    pub pooled_shape: Buffer,
    pub q_shape: Buffer,
    pub sc_shape: Buffer,
    pub ids_shape: Buffer,
    /// prompt rows: the block scores on the tensor units
    pub nax_scores: Option<Pipeline>,
}

impl Select {
    /// The three recorded kernels with their scratch (upstream
    /// replay.zig:1513  init); None when the role table has none.
    pub fn init(r: &mut Run, rows_max: usize) -> Result<Option<Select>> {
        let mut found: [Option<Rc<Variant>>; 3] = [None, None, None];
        for (n, v) in &r.variants {
            if n.contains("q4_idx_pool_") && !n.contains("_rel") {
                found[0] = Some(v.clone());
            }
            if n.contains("q4_idx_scores_") {
                found[1] = Some(v.clone());
            }
            if n.contains("q4_idx_select_") {
                found[2] = Some(v.clone());
            }
        }
        let (pool, scores, select) = match (found[0].clone(), found[1].clone(), found[2].clone()) {
            (Some(p), Some(s), Some(x)) => (p, s, x),
            _ => return Ok(None),
        };
        Ok(Some(Select {
            pool,
            scores,
            select,
            start: r.buffer(16)?,
            starts: r.buffer(CATCH * 256)?,
            sc: r.buffer(rows_max * (CAP / 4) * 4)?,
            keys: r.buffer(rows_max * KW * 4)?,
            complete: r.buffer(rows_max * 4)?,
            ends: r.buffer(rows_max * 4)?,
            counts: r.buffer(rows_max * 4)?,
            sparse: r.buffer(rows_max * 4)?,
            pooled_shape: r.gpu.buffer_with_options(16, opts()),
            q_shape: r.gpu.buffer_with_options(16, opts()),
            sc_shape: r.gpu.buffer_with_options(16, opts()),
            ids_shape: r.gpu.buffer_with_options(16, opts()),
            nax_scores: None,
        }))
    }

    /// The window's per-row metadata from its first position; true when
    /// some row reads selected blocks (upstream replay.zig:1546  meta).
    pub fn meta(&mut self, pos: usize, rows: usize) -> bool {
        let complete = buf_i32(&mut self.complete.b, rows);
        let ends = buf_i32(&mut self.ends.b, rows);
        let counts = buf_i32(&mut self.counts.b, rows);
        let sparse = buf_i32(&mut self.sparse.b, rows);
        let mut any = false;
        for i in 0..rows {
            let e = pos + i + 1;
            let c = e / 4;
            let sp = c > TOP;
            complete[i] = c as i32;
            ends[i] = e as i32;
            counts[i] = if sp { 4 * TOP + e - 4 * c } else { e } as i32;
            sparse[i] = sp as i32;
            any = any || sp;
        }
        any
    }

    /// Before GPU-side rounds: pool each attention layer's and the head's
    /// blocks below `upto`, each from its own slot (upstream replay.zig:1570
    /// catchUp).
    pub fn catch_up(
        &mut self,
        r: &Run,
        enc: &Encoder<'_>,
        m: &mut Model,
        upto: usize,
    ) -> Result<()> {
        let mut k = 0usize;
        for i in 0..m.layers.len() {
            if m.layers[i].linear {
                continue;
            }
            let eps = m.t.eps.clone();
            let log2base = m.t.log2base.clone();
            self.catch_layer(r, enc, &mut m.layers[i], &eps, &log2base, upto, k)?;
            k += 1;
        }
        let eps = m.t.eps.clone();
        let log2base = m.t.log2base.clone();
        self.catch_layer(r, enc, &mut m.mtp, &eps, &log2base, upto, k)
    }

    /// One layer's catch-up, its first block in slot k (the GPU reads it
    /// when it runs the dispatch; upstream replay.zig:1578  catchLayer).
    #[allow(clippy::too_many_arguments)] // upstream catchLayer's own shape
    pub fn catch_layer(
        &mut self,
        r: &Run,
        enc: &Encoder<'_>,
        l: &mut dyn PooledLayer,
        eps: &Buf,
        log2base: &Buf,
        upto: usize,
        k: usize,
    ) -> Result<()> {
        if upto <= l.pooled_n() {
            return Ok(());
        }
        let at = catch_slot(buf_i32(&mut self.starts.b, CATCH * 64), k, l.pooled_n());
        let out = Buf { b: l.pooled().b.clone(), off: l.pooled().off + l.pooled_n() * 128 * 2 };
        r.bind_v(
            enc,
            &self.pool,
            &[l.raw().clone(), Buf { b: self.starts.b.clone(), off: at }, l.pool().clone(), eps.clone(), log2base.clone()],
            std::slice::from_ref(&out),
        )?;
        enc.dispatch((128, (upto - l.pooled_n()) as u64, 1), (128, 1, 1));
        if !r.serial {
            enc.barrier();
        }
        l.set_pooled_n(upto);
        Ok(())
    }

    /// Pool the blocks the window completes, score every complete block
    /// for each row, select each row's keys (upstream replay.zig:1590
    /// encode).
    #[allow(clippy::too_many_arguments)] // upstream encode's own shape
    pub fn encode(
        &mut self,
        serial: bool,
        shapes: &std::cell::RefCell<HashMap<String, Buffer>>,
        enc: &Encoder<'_>,
        l: &mut dyn PooledLayer,
        iq: &Buf,
        eps: &Buf,
        log2base: &Buf,
        pos: usize,
        rows: usize,
    ) -> Result<()> {
        let last = (pos + rows) / 4;
        if last > l.pooled_n() {
            buf_i32(&mut self.start.b, 1)[0] = l.pooled_n() as i32; // read at run time: one window a command buffer
            let out = Buf { b: l.pooled().b.clone(), off: l.pooled().off + l.pooled_n() * 128 * 2 };
            bind_shapes(
                shapes,
                enc,
                &self.pool,
                &[l.raw().clone(), self.start.clone(), l.pool().clone(), eps.clone(), log2base.clone()],
                std::slice::from_ref(&out),
            )?;
            enc.dispatch((128, (last - l.pooled_n()) as u64, 1), (128, 1, 1));
            if !serial {
                enc.barrier();
            }
            l.set_pooled_n(last);
        }
        let nb = l.pooled_n();
        buf_i32(&mut self.pooled_shape, 2).copy_from_slice(&[nb as i32, 128]);
        buf_i32(&mut self.q_shape, 3).copy_from_slice(&[rows as i32, 4, 128]);
        buf_i32(&mut self.sc_shape, 2).copy_from_slice(&[rows as i32, nb as i32]);
        buf_i32(&mut self.ids_shape, 2).copy_from_slice(&[rows as i32, KW as i32]);
        shapes.borrow_mut().insert("POOLED_shape".into(), self.pooled_shape.clone());
        shapes.borrow_mut().insert("Q_shape".into(), self.q_shape.clone());
        shapes.borrow_mut().insert("SC_shape".into(), self.sc_shape.clone());
        if let Some(pipe) = &self.nax_scores {
            enc.set_pipeline(pipe);
            enc.set_buffer(&iq.b, iq.off, 0);
            enc.set_buffer(&l.pooled().b, l.pooled().off, 1);
            let prm = [rows as i32, nb as i32];
            enc.set_value(&prm, 2);
            enc.set_buffer(&self.sc.b, self.sc.off, 3);
            enc.dispatch(
                ((nb.div_ceil(64)) as u64 * 128, (rows.div_ceil(32)) as u64, 1),
                (128, 1, 1),
            );
        } else {
            bind_shapes(
                shapes,
                enc,
                &self.scores,
                &[iq.clone(), l.pooled().clone(), self.complete.clone()],
                std::slice::from_ref(&self.sc),
            )?;
            enc.dispatch(
                ((nb.div_ceil(8)) as u64 * 256, (rows.div_ceil(8)) as u64, 1),
                (256, 1, 1),
            );
        }
        if !serial {
            enc.barrier();
        }
        bind_shapes(
            shapes,
            enc,
            &self.select,
            &[self.sc.clone(), self.complete.clone(), self.ends.clone()],
            std::slice::from_ref(&self.keys),
        )?;
        enc.dispatch((1024 * rows as u64, 1, 1), (1024, 1, 1));
        if !serial {
            enc.barrier();
        }
        Ok(())
    }
}

/// Block selection in GPU-side rounds: fz_sel_meta writes each round's
/// rows, pooling range and pooled count; the pool runs at absolute blocks
/// (up to POOL_BLOCKS a round); scores cover an upper bound of the pooled
/// blocks the host keeps. fz_sel_meta's layout: complete, ends, counts,
/// sparse (MAXR each), then start, count, pooled (upstream replay.zig:1624).
pub const SEL_POOLED: usize = 4 * MAXR + 2;
/// Blocks one round's pool can owe: a window of up to MAXR rows completes
/// at most this many.
pub const POOL_BLOCKS: usize = (MAXR + 3).div_ceil(4);

/// The same in GPU-side rounds (upstream replay.zig:1633  GSelect).
#[derive(Clone)]
pub struct GSelect {
    /// complete`[16]` ends`[16]` counts`[16]` sparse`[16]` start count pooled
    pub sel: Buf,
    pub sc: Buf,
    pub keys: Buf,
    pub pooled_shape: Buffer,
    /// by window rows
    pub q_shape: Vec<Buffer>,
    pub sc_shape: Buffer,
    pub ids_shape: Vec<Buffer>,
    pub nb_ub: usize,
}

impl GSelect {
    pub fn init(r: &mut Run, pooled: usize) -> Result<GSelect> {
        let mut g = GSelect {
            sel: r.buffer(128 * 4)?,
            sc: r.buffer(MAXR * (CAP / 4) * 4)?,
            keys: r.buffer(MAXR * KW * 4)?,
            pooled_shape: r.gpu.buffer_with_options(16, opts()),
            q_shape: Vec::with_capacity(MAXR + 1),
            sc_shape: r.gpu.buffer_with_options(16, opts()),
            ids_shape: Vec::with_capacity(MAXR + 1),
            nb_ub: 0,
        };
        buf_i32(&mut g.sel.b, 128)[SEL_POOLED] = pooled as i32;
        for w in 0..MAXR + 1 {
            g.q_shape.push(i32_buf(r, &[w as i32, 4, 128])?.b);
            g.ids_shape.push(i32_buf(r, &[w as i32, KW as i32])?.b);
        }
        Ok(g)
    }

    pub fn view(&self, at: usize) -> Buf {
        Buf { b: self.sel.b.clone(), off: at * 4 }
    }
}

// ---------------------------------------------------------------------------
// The loaded pieces (upstream replay.zig:1666-1843).
// ---------------------------------------------------------------------------

/// A hyper-connection's seven tensors from the pack (upstream
/// replay.zig:1693  hcOf).
pub fn hc_of(r: &mut Run, stem: &str) -> Result<Hc> {
    Ok(Hc {
        scale: r.load(&format!("{stem}.scale"))?,
        dw: r.load(&format!("{stem}.down.w"))?,
        ds: r.load(&format!("{stem}.down.s"))?,
        db: r.load(&format!("{stem}.down.b"))?,
        uw: r.load(&format!("{stem}.up.w"))?,
        us: r.load(&format!("{stem}.up.s"))?,
        ub: r.load(&format!("{stem}.up.b"))?,
        w: (
            // any width but 6/32 (variants.zig:124-129)
            if r.index.contains_key(&format!("{stem}.widths")) {
                let v = table(r, &format!("{stem}.widths"))?;
                if v.len() != 4 {
                    return Err(Error::BadPackTable);
                }
                Some([
                    [v[0] as usize, v[1] as usize],
                    [v[2] as usize, v[3] as usize],
                ])
            } else {
                None
            }
        ),
    })
}

/// A lane projection's two pack tensors (upstream replay.zig:1703
/// laneOf).
pub fn lane_of(r: &mut Run, stem: &str) -> Result<Lane> {
    Ok(Lane {
        wq: r.load(&format!("{stem}.wq"))?,
        sbt: r.load(&format!("{stem}.sbt"))?,
        w: None,
    })
}

/// A target layer's tensors (upstream replay.zig:1668  Layer).
pub struct Layer {
    pub ahc: Hc,
    /// The experts' widths, when the pack declares them (engine_widths).
    pub xw: Option<crate::engine_widths::Experts>,
    /// The routed experts are TFQ3 sidecars (engine_widths).
    pub tfq3: bool,
    pub mhc: Hc,
    pub linear: bool,
    pub proj: Lane,
    pub out: Lane,
    pub conv: Buf,
    pub alog: Buf,
    pub dt: Buf,
    pub norm: Buf,
    pub qn: Buf,
    pub kn: Buf,
    pub iqn: Buf,
    pub router: Buf,
    /// gate, up, shared gate, shared up (weight, scales, biases), then
    /// down, shared down
    pub ex: [Buf; 18],
    pub cs: [Buf; 2],
    pub so: [Buf; 2],
    pub keys: Buf,
    pub vals: Buf,
    pub raw: Buf,
    pub pool: Buf,
    /// the indexer's pooled block keys [CAP / 4, 128]
    pub pooled: Buf,
    pub pooled_n: usize,
}

impl PooledLayer for Layer {
    fn raw(&self) -> &Buf {
        &self.raw
    }
    fn pool(&self) -> &Buf {
        &self.pool
    }
    fn pooled(&self) -> &Buf {
        &self.pooled
    }
    fn pooled_n(&self) -> usize {
        self.pooled_n
    }
    fn set_pooled_n(&mut self, n: usize) {
        self.pooled_n = n;
    }
}

/// The PLE head's tensors (upstream replay.zig:1710  Ple).
pub struct Ple {
    pub kv: Lane,
    /// The PLE lookup's width (engine_widths).
    pub w: Option<[usize; 2]>,
    pub ks: Buf,
    pub qs: Buf,
    pub cs: Buf,
    pub conv: Buf,
    pub starts: Buf,
    pub tables: [Buf; 3 * GROUPS],
    pub cin: Buf,
    pub hist: [i64; 2],
    pub eos: i64,
    pub mult: [i64; 3],
    pub sizes: [i64; 16],
    pub offsets: [i64; 16],
}

/// Every intermediate a window of up to MAXR rows writes, and the
/// per-window values the kernels read (upstream replay.zig:1727  Tmp).
pub struct Tmp {
    pub h: [Buf; 2],
    pub ssp: Buf,
    pub part: Buf,
    pub mixed: Buf,
    pub inj_a: Buf,
    pub inj_m: Buf,
    pub xs: Buf,
    pub p: Buf,
    pub gout: Buf,
    pub branch: Buf,
    pub lg: Buf,
    pub act: Buf,
    pub pick: Buf,
    pub wts: Buf,
    pub ydown: Buf,
    pub q: Buf,
    pub kout: Buf,
    pub iq: Buf,
    pub po: Buf,
    pub pm: Buf,
    pub aout: Buf,
    pub emb: Buf,
    pub kvp: Buf,
    pub gated: Buf,
    pub hout: Buf,
    pub logits: Buf,
    pub picks: Buf,
    pub rows: Buf,
    pub mdims: Buf,
    pub eps: Buf,
    pub ids8: Buf,
    pub pos8: Buf,
    pub nk8: Buf,
    pub zero8: Buf,
    pub ids81: Buf,
    pub scale: Buf,
    pub log2base: Buf,
    pub ple_ids: Buf,
    pub ple_meta: Buf,
    pub kvmeta: Buf,
    pub vocab: Buf,
}

/// A f32 value in its own buffer (upstream replay.zig:1771  f32Buf).
pub fn f32_buf(r: &mut Run, v: f32) -> Result<Buf> {
    let mut b = r.buffer(4)?;
    buf_f32(&mut b.b, 1)[0] = v;
    Ok(b)
}

/// i32 values in their own buffer (upstream replay.zig:1777  i32Buf).
pub fn i32_buf(r: &mut Run, vals: &[i32]) -> Result<Buf> {
    let mut b = r.buffer(vals.len() * 4)?;
    buf_i32(&mut b.b, vals.len()).copy_from_slice(vals);
    Ok(b)
}

/// One MTP call's per-row values (every call in a command buffer reads its
/// own; upstream replay.zig:1784  Slot).
#[derive(Clone)]
pub struct Slot {
    pub rows: Buf,
    pub md: Buf,
    pub md4: Buf,
    pub ids8: Buf,
    pub pos8: Buf,
    pub nk8: Buf,
    pub kvmeta: Buf,
    pub n_add: Buf,
}

/// Why the draft list refused.
#[derive(Debug, PartialEq)]
pub enum DraftError {
    /// not whole 64-row tiles, empty, or past the vocabulary
    DraftVocab,
}

/// How many token ids the MTP head scores, from the pack's `mtp.draft_ids`
/// bytes, refused unless whole 64-row tiles up to the vocabulary (upstream
/// replay.zig:1787  draftCount).
pub fn draft_count(bytes: usize) -> std::result::Result<usize, DraftError> {
    let n = bytes / 4;
    if n == 0 || n % 64 != 0 || n > VOCAB {
        return Err(DraftError::DraftVocab);
    }
    Ok(n)
}

/// The MTP head: its decoder layer and mixer, the input projections, the
/// cut head, its own attention cache (upstream replay.zig:1802  Mtp).
pub struct Mtp {
    pub ahc: Hc,
    /// The MTP experts' widths and TFQ3 flag (engine_widths).
    pub xw: Option<crate::engine_widths::Experts>,
    pub tfq3: bool,
    pub mhc: Hc,
    pub mix: Hc,
    pub proj: Lane,
    pub out: Lane,
    pub fce: Lane,
    pub fch: Lane,
    pub draft: Lane,
    pub qn: Buf,
    pub kn: Buf,
    pub iqn: Buf,
    pub enorm: Buf,
    pub hnorm: Buf,
    pub router: Buf,
    pub ids: Buf,
    pub ids_n: usize,
    pub ex: [Buf; 18],
    pub keys: Buf,
    pub vals: Buf,
    pub raw: Buf,
    pub pos: usize,
    pub drafted: usize,
    pub h: [Buf; 2],
    pub emb: Buf,
    pub en: Buf,
    pub e: Buf,
    pub hn: Buf,
    pub hs: Buf,
    pub logits: Buf,
    pub pick: Buf,
    pub md1: Buf,
    pub n_ids: Buf,
    /// 0: host calls; GPU-side rounds: chained draft j at j, an absorb of
    /// n rows at MAXR - 1 + n
    pub slots: Vec<Slot>,
    /// the last call's output streams (its kept row)
    pub last: Buf,
    /// its indexer's block pooling (the head's layer is a sparse-attention layer)
    pub pool: Buf,
    pub pooled: Buf,
    pub pooled_n: usize,
    /// its block selection in GPU-side rounds
    pub gsel: Option<GSelect>,
}

impl PooledLayer for Mtp {
    fn raw(&self) -> &Buf {
        &self.raw
    }
    fn pool(&self) -> &Buf {
        &self.pool
    }
    fn pooled(&self) -> &Buf {
        &self.pooled
    }
    fn pooled_n(&self) -> usize {
        self.pooled_n
    }
    fn set_pooled_n(&mut self, n: usize) {
        self.pooled_n = n;
    }
}

#[cfg(test)]
mod rounds_tests {
    use super::*;
    use std::sync::OnceLock;

    fn shared_gpu() -> &'static Gpu {
        static GPU: OnceLock<Gpu> = OnceLock::new();
        GPU.get_or_init(|| Gpu::open().expect("no gpu"))
    }

    /// Catch-up slots: every layer's dispatch reads its own first block
    /// after the later layers' writes (upstream's test).
    #[test]
    fn catch_up_slots_pin() {
        let mut words = [0i32; CATCH * 64];
        let at: Vec<usize> = (0..CATCH)
            .map(|k| catch_slot(&mut words, k, if k + 1 < CATCH { 648 + k } else { 0 })) // pair rank 0: the head pooled none
            .collect();
        for (k, a) in at.iter().enumerate() {
            assert_eq!(
                if k + 1 < CATCH { 648 + k } else { 0 } as i32,
                words[a / 4]
            );
        }
    }

    /// A round's pool covers every block its window completes, a copied
    /// window's 16 rows too (upstream's test).
    #[test]
    fn pool_blocks_cover() {
        for tn in 0..64 {
            for w in 1..MAXR + 1 {
                assert!((tn + w) / 4 - tn / 4 <= POOL_BLOCKS);
            }
        }
        assert_eq!(4, (5 + MAXR) / 4 - 5 / 4);
    }

    /// The MTP head takes any draft list of whole 64-row tiles up to the
    /// vocabulary (upstream's test).
    #[test]
    fn draft_count_pins() {
        assert_eq!(79_616, draft_count(79_616 * 4).unwrap()); // the shipped list, padded to 64
        assert_eq!(135_040, draft_count(135_040 * 4).unwrap()); // it and every CJK id
        assert_eq!(Err(DraftError::DraftVocab), draft_count(79_591 * 4));
        assert_eq!(Err(DraftError::DraftVocab), draft_count((VOCAB + 64) * 4));
        assert_eq!(Err(DraftError::DraftVocab), draft_count(0));
    }

    /// f32Buf and i32Buf write through (the shapes' uploads).
    #[test]
    fn the_small_bufs_write_through() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        let f = f32_buf(&mut r, 0.25).unwrap();
        let mut f_view = f.b.clone();
        assert_eq!(0.25, buf_f32(&mut f_view, 1)[0]);
        let i = i32_buf(&mut r, &[7, -2, 999]).unwrap();
        let mut i_view = i.b.clone();
        assert_eq!(&[7, -2, 999], buf_i32(&mut i_view, 3));
    }

    /// Select::meta's per-row metadata: the sparse flag past 512 blocks,
    /// the counts' tail form (upstream meta's arithmetic).
    #[test]
    fn select_meta_pins() {
        let gpu = shared_gpu().clone();
        let r = Run::init(gpu);
        // a trivial pipeline stands in for the three variants: meta only
        // reads and writes the metadata buffers
        let lib = Library::from_source(
            r.device(),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void fz_noop(device float* x [[buffer(0)]]) {}\n",
            CompileOptions::mlx(),
        )
        .unwrap();
        let pipe = lib.pipeline(r.device(), "fz_noop", false).unwrap();
        let dummy = Rc::new(Variant {
            inputs: vec![], outputs: vec![], meta: vec![],
            pipe, file: String::new(), name: "fz_noop".into(), text: String::new(),
        });
        let mut sel = Select {
            pool: dummy.clone(),
            scores: dummy.clone(),
            select: dummy,
            start: r.buffer(16).unwrap(),
            starts: r.buffer(CATCH * 256).unwrap(),
            sc: r.buffer(16).unwrap(),
            keys: r.buffer(16).unwrap(),
            complete: r.buffer(64).unwrap(),
            ends: r.buffer(64).unwrap(),
            counts: r.buffer(64).unwrap(),
            sparse: r.buffer(64).unwrap(),
            pooled_shape: r.gpu.buffer_with_options(16, opts()),
            q_shape: r.gpu.buffer_with_options(16, opts()),
            sc_shape: r.gpu.buffer_with_options(16, opts()),
            ids_shape: r.gpu.buffer_with_options(16, opts()),
            nax_scores: None,
        };
        // 4 rows from pos 2052: ends 2053..2056, complete 513, counts tail
        let any = sel.meta(2052, 4);
        let mut c_buf = sel.complete.b.clone();
        assert_eq!(&[513, 513, 513, 514], buf_i32(&mut c_buf, 4)); // 2056/4 rounds up the last
        let mut e_buf = sel.ends.b.clone();
        assert_eq!(&[2053, 2054, 2055, 2056], buf_i32(&mut e_buf, 4));
        let mut ct_buf = sel.counts.b.clone();
        // sparse: 4*TOP + e - 4*c = 2048 + 2053 - 2052 = 2049 for the first
        assert_eq!(&[2049, 2050, 2051, 2048], buf_i32(&mut ct_buf, 4));
        let mut sp_buf = sel.sparse.b.clone();
        assert_eq!(&[1, 1, 1, 1], buf_i32(&mut sp_buf, 4));
        assert!(any);
        // below the threshold: dense
        assert!(!sel.meta(0, 2));
        let mut sp2 = sel.sparse.b.clone();
        assert_eq!(&[0, 0], buf_i32(&mut sp2, 2));
        let mut ct2 = sel.counts.b.clone();
        assert_eq!(&[1, 2], buf_i32(&mut ct2, 2));
    }
}

// ---------------------------------------------------------------------------
// The model over a loaded pack (upstream replay.zig:1848-2347).
// ---------------------------------------------------------------------------

/// Why a finished window refused.
#[derive(Debug)]
pub enum ModelError {
    GpuFailed(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::GpuFailed(m) => write!(f, "command buffer failed: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// The model over a loaded pack: the 48 layers, the mixer and head, the
/// n-gram head, every window intermediate, and the MTP head (upstream
/// replay.zig:1848  Model). The encoder rides the calls (the port's
/// engine contract); TP is Phase 3.
pub struct Model {
    pub layers: Vec<Layer>,
    /// The embedding's width and whether the checkpoint has an MTP head
    /// (engine_widths).
    pub embed_w: Option<[usize; 2]>,
    pub has_mtp: bool,
    pub mix: Hc,
    pub head: Lane,
    pub embed: [Buf; 3],
    pub ple: Ple,
    pub t: Tmp,
    pub pos: usize,
    /// the DeltaNet buffer pair holding the state
    pub state: usize,
    /// its row
    pub state_row: usize,
    pub gpu_seconds: f64,
    pub mtp: Mtp,
    /// the last window's streams before the final mixer
    pub last: Buf,
    /// GPU-side rounds with gdn_kept: each window's DeltaNet replay
    /// records, by round parity
    pub recs: Option<[Buf; 2]>,
    /// the record this window writes (the other holds the previous window's)
    pub rec_slot: usize,
    /// DeltaNet states at marks inside a prompt chunk, as a chunk ending
    /// there would leave them
    pub marks: Option<crate::marks::Slots>,
}

impl Model {
    /// The cache position, state and pooled counts back to the start; the
    /// conv state row, the n-gram history and conv tail zeroed (upstream
    /// replay.zig:1868  reset).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.state = 0;
        self.state_row = 0;
        for l in &mut self.layers {
            if l.linear {
                let cs0 = &mut l.cs[0];
                cs0.b.bytes_mut()[cs0.off..cs0.off + CS_ROW].fill(0);
                let so0 = &mut l.so[0];
                so0.b.bytes_mut()[so0.off..so0.off + SO_ROW].fill(0);
            } else {
                l.pooled_n = 0;
            }
        }
        self.ple.hist = [self.ple.eos, self.ple.eos];
        let cin = &mut self.ple.cin;
        let n = (PLE_TAIL + MAXR) * WIDE * 2;
        cin.b.bytes_mut()[cin.off..cin.off + n].fill(0);
        self.mtp.pooled_n = 0;
    }

    /// The replay records when this window keeps one DeltaNet state a
    /// layer (GPU-side rounds with gdn_kept; upstream replay.zig:1886
    /// keptState).
    pub fn kept_state(&self, r: &Run) -> Option<&[Buf; 2]> {
        if r.gpu_round && r.gdn_kept.is_some() {
            self.recs.as_ref()
        } else {
            None
        }
    }

    /// A lane projection: the xsum then the recorded launch, or dense
    /// rows / the core lane (upstream replay.zig:1891  lane).
    #[allow(clippy::too_many_arguments)] // upstream lane's own shape
    pub fn lane(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        x: &Buf,
        k: usize,
        l: &Lane,
        role: &str,
        y: &Buf,
    ) -> Result<()> {
        if r.dense_target {
            r.dense_rows(enc, x, k, l, r.rows.get(), y);
            return Ok(());
        }
        if r.lane_new {
            return crate::dense::lane(r, enc, role, x, l, &self.t.mdims, y);
        }
        if !r.fused_xsum {
            r.call(
                enc,
                if k == D { "lane_qmm_xsum#[2560]" } else { "lane_qmm_xsum#[6144]" },
                &[x.clone(), self.t.mdims.clone()],
                std::slice::from_ref(&self.t.xs),
            )?;
        }
        r.call(
            enc,
            role,
            &[x.clone(), self.t.xs.clone(), l.wq.clone(), l.sbt.clone(), self.t.mdims.clone()],
            std::slice::from_ref(y),
        )
    }

    /// A hyper-connection's down then up (upstream replay.zig:1903
    /// hcProject; the mma rows ride the hc_mma flag).
    #[allow(clippy::too_many_arguments)] // upstream hcProject's own shape
    pub fn hc_project(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        hn: &Buf,
        hc: &Hc,
        down: &str,
        up: &str,
        inj: &Buf,
    ) -> Result<()> {
        let as_rows = if r.hc_mma && r.rows.get() > 1 { 8 } else { r.rows.get() };
        r.hc_project(
            enc,
            down,
            up,
            as_rows,
            hn,
            &self.t.ssp,
            hc,
            &self.t.eps,
            &self.t.rows,
            &self.t.part,
            &self.t.mixed,
            inj,
        )
    }

    /// The MoE rows' norm gates: the grouped kernel's stream update
    /// (upstream replay.zig:1910  grouped; the TP combine is Phase 3).
    pub fn grouped(&self, r: &Run, enc: &Encoder<'_>, h: &Buf, out: &Buf) -> Result<()> {
        r.call(
            enc,
            "q4_hc_norm_grouped#[10240]",
            &[
                h.clone(),
                self.t.inj_m.clone(),
                self.t.ydown.clone(),
                self.t.wts.clone(),
                self.t.lg.clone(),
            ],
            &[out.clone(), self.t.ssp.clone()],
        )
    }

    /// The window's n-gram row ids [rows, 16] after the history
    /// (NGramEmbedding.ids on [history, tokens]; upstream replay.zig:1917
    /// pleIds).
    pub fn ple_ids(&mut self, tokens: &[u32]) {
        let p_mult = self.ple.mult;
        let p_sizes = self.ple.sizes;
        let p_offsets = self.ple.offsets;
        let p_eos = self.ple.eos;
        let mut seq = [0i64; 2 + MAXR];
        seq[0] = self.ple.hist[0];
        seq[1] = self.ple.hist[1];
        for (i, tok) in tokens.iter().enumerate() {
            seq[2 + i] = *tok as i64;
        }
        let mut b = self.t.ple_ids.b.clone();
        let at = self.t.ple_ids.off;
        let n = 16 * MAXR;
        {
            let bytes = &mut b.as_mut_ptr_bytes()[at..at + n * 4];
            let out: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, n) };
            for row in 0..tokens.len() {
                let at = 2 + row;
                let mut before: i64 = -1;
                for (q, v) in seq[..at].iter().enumerate() {
                    if *v == p_eos {
                        before = q as i64;
                    }
                }
                let in_seg = at as i64 - (before + 1);
                let mut sh = [0i64; 3];
                for s in 0..3 {
                    sh[s] = if in_seg >= s as i64 { seq[at - s] } else { p_eos };
                }
                for ng in 2..4 {
                    let mut mixed: i64 = sh[0].wrapping_mul(p_mult[0]);
                    for q in 1..ng {
                        mixed ^= sh[q].wrapping_mul(p_mult[q]);
                    }
                    for k in 0..8 {
                        let hh = (ng - 2) * 8 + k;
                        out[row * 16 + hh] =
                            (mixed.rem_euclid(p_sizes[hh]) + p_offsets[hh]) as u32;
                    }
                }
            }
        }
        self.t.ple_ids = Buf { b, off: at };
    }

    /// The n-gram ids of the window in `ids` hashed on the GPU (the
    /// window's drafts never reach the host; upstream replay.zig:2001
    /// pleIdsGpu).
    pub fn ple_ids_gpu(&self, r: &Run, enc: &Encoder<'_>, rows: usize, ids: &Buf) {
        let glue = r.glue.as_ref().expect("compileGlue");
        if !r.gpu_round {
            // in GPU-side rounds fz_accept keeps the history and the rest is set once
            let p = &self.ple;
            let mut pm_b = self.t.ple_meta.b.clone();
            let at = self.t.ple_meta.off;
            let bytes = &mut pm_b.as_mut_ptr_bytes()[at..at + 39 * 8];
            let pm: &mut [i64] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut i64, 39) };
            pm[0] = p.hist[0];
            pm[1] = p.hist[1];
            pm[2] = p.eos;
            pm[3] = rows as i64;
            for (k, v) in p.mult.iter().enumerate() {
                pm[4 + k] = *v;
            }
            for (k, v) in p.sizes.iter().enumerate() {
                pm[7 + k] = *v;
                pm[23 + k] = p.offsets[k];
            }
        }
        enc.set_pipeline(&glue.pleids);
        for (j, b) in [ids, &self.t.ple_meta, &self.t.ple_ids].iter().enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
        let n: u32 = rows as u32;
        enc.set_value(&n, 3);
        enc.dispatch(((16 * rows) as u64, 1, 1), ((16 * rows) as u64, 1, 1));
        if !r.serial {
            enc.barrier();
        }
    }

    /// A window's per-row values from the cache position (rows, matmul
    /// dims, positions, key counts, kv rows; upstream replay.zig:1944
    /// windowMeta).
    pub fn window_meta(&mut self, r: &Run, rows: usize) {
        if r.gpu_round {
            return; // fz_accept wrote them
        }
        let pos = self.pos;
        let mut rows_b = self.t.rows.b.clone();
        buf_i32(&mut rows_b, 1)[0] = rows as i32;
        let mut mdims = self.t.mdims.b.clone();
        buf_i32(&mut mdims, 2)[0] = rows as i32;
        let mut pos8 = self.t.pos8.b.clone();
        let mut nk8 = self.t.nk8.b.clone();
        {
            let p = buf_i32(&mut pos8, MAXR);
            let nk = buf_i32(&mut nk8, MAXR);
            for i in 0..MAXR {
                p[i] = if i < rows { (pos + i) as i32 } else { 0 };
                nk[i] = if i < rows { (pos + i + 1) as i32 } else { 0 };
            }
        }
        let mut kvm_b = self.t.kvmeta.b.clone();
        let at = self.t.kvmeta.off;
        let bytes = &mut kvm_b.as_mut_ptr_bytes()[at..at + 12];
        let kvm: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 3) };
        kvm[0] = pos as u32;
        kvm[2] = rows as u32;
    }

    /// One forward over `tokens` (a window of up to MAXR rows from the
    /// cache's position): each row's argmax (upstream replay.zig:1958
    /// window).
    pub fn window(&mut self, r: &mut Run, tokens: &[u32], picks: &mut [u32]) -> Result<()> {
        let rows = tokens.len();
        self.window_meta(r, rows);
        {
            let mut b = self.t.ids8.b.clone();
            let at = self.t.ids8.off;
            let bytes = &mut b.as_mut_ptr_bytes()[at..at + MAXR * 4];
            let ids: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, MAXR) };
            for (i, id) in ids.iter_mut().enumerate() {
                *id = if i < rows { tokens[i] } else { 0 };
            }
        }
        self.ple_ids(tokens);
        let pass = r.gpu.command().compute();
        let ids = self.t.ids8.clone();
        {
            let enc = pass.encoder();
            self.window_encode(r, &enc, rows, &ids)?;
        }
        let (start, end) = pass.submit_spanned().map_err(Error::GpuFailed)?;
        self.gpu_seconds += end - start;
        let mut picks_b = self.t.picks.b.clone();
        let at = self.t.picks.off;
        let bytes = &picks_b.as_mut_ptr_bytes()[at..at + rows * 4];
        let got: &[u32] = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, rows) };
        picks[..rows].copy_from_slice(got);
        Ok(())
    }

    /// Encode the window's forward (tokens read from `ids`, n-gram ids
    /// already in t.ple_ids) and its argmax (upstream replay.zig:1975
    /// windowEncode).
    pub fn window_encode(
        &mut self,
        r: &Run,
        enc: &Encoder<'_>,
        rows: usize,
        ids: &Buf,
    ) -> Result<()> {
        r.rows.set(rows);
        if r.gpu_round && r.gsel.borrow().is_some() {
            let gsel = r.gsel.borrow();
            let g = gsel.as_ref().unwrap();
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.sel_meta);
            let ar = r.ar.as_ref().expect("the rounds' arena set");
            enc.set_buffer(&ar.b, ar.off, 0);
            let wu: u32 = rows as u32;
            enc.set_value(&wu, 1);
            enc.set_buffer(&g.sel.b, 0, 2);
            enc.set_buffer(&g.pooled_shape, 0, 3);
            enc.set_buffer(&g.sc_shape, 0, 4);
            enc.dispatch((1, 1, 1), (1, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        let mut cur = 0usize;
        r.call(
            enc,
            "qa_embed_rows@embed",
            &[ids.clone(), self.embed[0].clone(), self.embed[1].clone(), self.embed[2].clone()],
            std::slice::from_ref(&self.t.h[0]),
        )?;
        let mut pending = false; // a MoE's grouped norm waits for the PLE layer's write
        for i in 0..LAYERS {
            if i == 1 {
                // the PLE layer: write the pending MoE back, then the n-gram gate and conv
                self.grouped(r, enc, &self.t.h[cur], &self.t.h[1 - cur])?;
                cur = 1 - cur;
                pending = false;
                let _ = pending;
                let p = &self.ple;
                let mut tabs: Vec<Buf> = Vec::with_capacity(2 + 3 * GROUPS);
                tabs.push(self.t.ple_ids.clone());
                tabs.push(p.starts.clone());
                for table in p.tables.iter().take(3 * GROUPS) {
                    tabs.push(table.clone());
                }
                r.call(enc, "qa_ple_lookup@ple", &tabs, std::slice::from_ref(&self.t.emb))?;
                self.lane(
                    r,
                    enc,
                    &self.t.emb,
                    D,
                    &p.kv,
                    "lane_qmm_bytes_grouped@ple.kv",
                    &self.t.kvp,
                )?;
                r.call(
                    enc,
                    "q4_ple_gate@ple",
                    &[
                        self.t.kvp.clone(),
                        self.t.h[cur].clone(),
                        p.ks.clone(),
                        p.qs.clone(),
                        p.cs.clone(),
                        self.t.eps.clone(),
                    ],
                    &[
                        self.t.gated.clone(),
                        Buf { b: p.cin.b.clone(), off: PLE_TAIL * WIDE * 2 },
                    ],
                )?;
                r.call(
                    enc,
                    "q4_ple_conv@ple",
                    &[
                        p.cin.clone(),
                        p.conv.clone(),
                        self.t.gated.clone(),
                        self.t.h[cur].clone(),
                    ],
                    std::slice::from_ref(&self.t.hout),
                )?;
                r.call(
                    enc,
                    "q4_hc_norm_none#[10240]",
                    std::slice::from_ref(&self.t.hout),
                    &[self.t.h[1 - cur].clone(), self.t.ssp.clone()],
                )?;
            } else if !pending {
                r.call(
                    enc,
                    "q4_hc_norm_none#[10240]",
                    std::slice::from_ref(&self.t.h[cur]),
                    &[self.t.h[1 - cur].clone(), self.t.ssp.clone()],
                )?;
            } else {
                self.grouped(r, enc, &self.t.h[cur], &self.t.h[1 - cur])?;
            }
            cur = 1 - cur;
            let l = &self.layers[i];
            self.hc_project(
                r,
                enc,
                &self.t.h[cur],
                &l.ahc,
                "qa_hc_down@ahc",
                "qa_hc_up@ahc",
                &self.t.inj_a,
            )?;
            let linear = l.linear;
            if linear {
                let l = &self.layers[i];
                self.gdn_layer(r, enc, l, i, rows)?;
            } else {
                self.att_layer(r, enc, i, rows)?;
            }
            let l = &self.layers[i];
            r.call(
                enc,
                "q4_hc_norm_plain#[10240]",
                &[
                    self.t.h[cur].clone(),
                    self.t.inj_a.clone(),
                    self.t.branch.clone(),
                ],
                &[self.t.h[1 - cur].clone(), self.t.ssp.clone()],
            )?;
            cur = 1 - cur;
            r.touch(enc, &l.router);
            self.hc_project(
                r,
                enc,
                &self.t.h[cur],
                &l.mhc,
                "qa_hc_down@mhc",
                "qa_hc_up@mhc",
                &self.t.inj_m,
            )?;
            r.router(
                enc,
                "q4_router_float@moe",
                &self.t.mixed,
                &l.router,
                &self.t.rows,
                &self.t.lg,
                rows,
            )?;
            r.experts(
                enc,
                "qa_expert_gateup@moe.gate",
                "qa_expert_down_y@moe.down",
                &self.t.mixed,
                &self.t.lg,
                &l.ex,
                &self.t.act,
                &self.t.pick,
                &self.t.wts,
                &self.t.rows,
                &self.t.ydown,
            )?;
            if let Some(pb) = &r.probe {
                r.copy_kept(
                    enc,
                    &self.t.pick,
                    &Buf { b: pb.b.clone(), off: pb.off + i * MAXR * 10 * 4 },
                    rows * 10,
                    0,
                    0,
                    0,
                    1,
                    -1,
                );
            }
            if let Some(pb) = &r.lg_probe {
                r.copy_kept(
                    enc,
                    &self.t.lg,
                    &pb.at(i * MAXR * 513 * 4),
                    rows * 513,
                    0,
                    0,
                    0,
                    1,
                    0,
                );
            }
            pending = true;
            let _ = pending;
        }
        self.grouped(r, enc, &self.t.h[cur], &self.t.h[1 - cur])?;
        cur = 1 - cur;
        self.last = self.t.h[cur].clone();
        self.hc_project(
            r,
            enc,
            &self.t.h[cur],
            &self.mix,
            "qa_hc_down@mix",
            "qa_hc_up@mix",
            &self.t.inj_a,
        )?;
        self.lane(r, enc, &self.t.mixed, D, &self.head, "lane_qmm_bytes_grouped@head", &self.t.logits)?;
        let glue = r.glue.as_ref().expect("compileGlue");
        enc.set_pipeline(&glue.argmax);
        enc.set_buffer(&self.t.logits.b, 0, 0);
        enc.set_buffer(&self.t.picks.b, 0, 1);
        enc.set_buffer(&self.t.vocab.b, 0, 2);
        enc.dispatch((1024 * rows as u64, 1, 1), (1024, 1, 1));
        if !r.serial {
            enc.barrier();
        }
        Ok(())
    }

    /// A DeltaNet layer's projection, step and out projection (upstream
    /// windowEncode's linear branch).
    fn gdn_layer(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        l: &Layer,
        i: usize,
        rows: usize,
    ) -> Result<()> {
        self.lane(
            r,
            enc,
            &self.t.mixed,
            D,
            &l.proj,
            "lane_qmm_bytes_grouped@gdn.in",
            &self.t.p,
        )?;
        let a = self.state;
        let cs_in = Buf { b: l.cs[a].b.clone(), off: l.cs[a].off + self.state_row * CS_ROW };
        let so_in = Buf { b: l.so[a].b.clone(), off: l.so[a].off + self.state_row * SO_ROW };
        r.touch(enc, &l.out.wq);
        r.touch(enc, &l.out.sbt);
        let gins = [
            self.t.p.clone(),
            cs_in,
            so_in,
            l.conv.clone(),
            l.alog.clone(),
            l.dt.clone(),
            l.norm.clone(),
            self.t.eps.clone(),
            self.t.rows.clone(),
        ];
        let gouts = [self.t.gout.clone(), l.cs[1 - a].clone(), l.so[1 - a].clone()];
        if let Some(recs) = self.kept_state(r) {
            let li = i - i / 4;
            crate::gdn::step_kept(
                r,
                enc,
                r.gdn_kept.as_ref().unwrap(),
                &gins,
                &gouts[..2],
                &recs[1 - self.rec_slot].at(li * crate::gdn::RECORD),
                &recs[self.rec_slot].at(li * crate::gdn::RECORD),
                r.ar.as_ref().expect("the rounds' arena set"),
                0,
                48,
            );
        } else if let Some(pipe) = &r.gdn_pipe {
            crate::gdn::step(r, enc, pipe, &gins, &gouts, 0, 48);
        } else {
            r.call_as(
                enc,
                "q4_gdn@gdn",
                if r.gdn_step && rows > 1 { 8 } else { rows },
                &gins,
                &gouts,
            )?;
        }
        self.lane(
            r,
            enc,
            &self.t.gout,
            6144,
            &l.out,
            "lane_qmm_bytes_grouped@gdn.out",
            &self.t.branch,
        )
    }

    /// A sparse-attention layer's projection, prep, cache write, (maybe
    /// selected) attention and merge (upstream windowEncode's else
    /// branch).
    fn att_layer(
        &mut self,
        r: &Run,
        enc: &Encoder<'_>,
        li: usize,
        rows: usize,
    ) -> Result<()> {
        {
            let l = &self.layers[li];
            self.lane(
                r,
                enc,
                &self.t.mixed,
                D,
                &l.proj,
                "lane_qmm_bytes_grouped@att.proj",
                &self.t.p,
            )?;
            r.touch(enc, &l.out.wq);
            r.touch(enc, &l.out.sbt);
            r.call(
                enc,
                "q4_attn_prep@att",
                &[
                    self.t.p.clone(),
                    self.t.pos8.clone(),
                    l.qn.clone(),
                    l.kn.clone(),
                    l.iqn.clone(),
                    self.t.eps.clone(),
                    self.t.log2base.clone(),
                ],
                &[self.t.q.clone(), self.t.kout.clone(), self.t.iq.clone()],
            )?;
            if r.skip & (1 << 5) == 0 {
                let glue = r.glue.as_ref().expect("compileGlue");
                enc.set_pipeline(&glue.kv);
                for (j, b) in
                    [&self.t.kout, &self.t.p, &l.keys, &l.vals, &l.raw, &self.t.kvmeta]
                        .iter()
                        .enumerate()
                {
                    enc.set_buffer(&b.b, b.off, j);
                }
                enc.dispatch(((512 * rows) as u64, 1, 1), (256, 1, 1));
            }
            if !r.serial {
                enc.barrier();
            }
        }
        let gpu_round = r.gpu_round;
        let pos = self.pos;
        // the host-run selection, its buffers cloned out of the &mut borrow
        let mut selected: Option<(Buf, Buf, Buf)> = None;
        if !gpu_round && r.sel.borrow().is_some() {
            let any = r.sel.borrow_mut().as_mut().unwrap().meta(pos, rows);
            if any {
                let (iq, eps, l2b) =
                    (self.t.iq.clone(), self.t.eps.clone(), self.t.log2base.clone());
                let l_mut = &mut self.layers[li];
                let mut sl = r.sel.borrow_mut();
                let sl = sl.as_mut().unwrap();
                sl.encode(r.serial, &r.shapes, enc, l_mut, &iq, &eps, &l2b, pos, rows)?;
                selected = Some((sl.keys.clone(), sl.counts.clone(), sl.sparse.clone()));
                let ids_shape = sl.ids_shape.clone();
                r.shapes.borrow_mut().insert("IDS_shape".into(), ids_shape);
            }
        }
        let l = &self.layers[li];
        if gpu_round && r.gsel.borrow().is_some() {
            // the round's selection, all on the GPU
            let gsel = r.gsel.borrow();
            let g = gsel.as_ref().unwrap();
            let sel = r.sel.borrow();
            let sl = sel.as_ref().unwrap();
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.pool_abs);
            for (j, b) in [&l.raw, &g.sel, &l.pool, &self.t.eps, &self.t.log2base, &l.pooled]
                .iter()
                .enumerate()
            {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((128, POOL_BLOCKS as u64, 1), (128, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            r.shapes.borrow_mut().insert("POOLED_shape".into(), g.pooled_shape.clone());
            r.shapes.borrow_mut().insert("Q_shape".into(), g.q_shape[rows].clone());
            r.shapes.borrow_mut().insert("SC_shape".into(), g.sc_shape.clone());
            r.bind_v(
                enc,
                &sl.scores,
                &[self.t.iq.clone(), l.pooled.clone(), g.view(0)],
                std::slice::from_ref(&g.sc),
            )?;
            enc.dispatch(
                ((g.nb_ub.div_ceil(8)) as u64 * 256, (rows.div_ceil(8)) as u64, 1),
                (256, 1, 1),
            );
            if !r.serial {
                enc.barrier();
            }
            r.bind_v(
                enc,
                &sl.select,
                &[g.sc.clone(), g.view(0), g.view(MAXR)],
                std::slice::from_ref(&g.keys),
            )?;
            enc.dispatch((1024 * rows as u64, 1, 1), (1024, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            let dense_ids = r.shapes.borrow().get("IDS_shape").cloned();
            r.shapes.borrow_mut().insert("IDS_shape".into(), g.ids_shape[rows].clone());
            r.call(
                enc,
                "q4_attn_parts#[24, 256]",
                &[
                    self.t.q.clone(),
                    l.keys.clone(),
                    l.vals.clone(),
                    g.keys.clone(),
                    g.view(2 * MAXR),
                    g.view(3 * MAXR),
                    self.t.scale.clone(),
                ],
                &[self.t.po.clone(), self.t.pm.clone()],
            )?;
            if let Some(d) = dense_ids {
                r.shapes.borrow_mut().insert("IDS_shape".into(), d);
            }
        } else if let Some((keys, counts, sparse)) = selected {
            r.call(
                enc,
                "q4_attn_parts#[24, 256]",
                &[
                    self.t.q.clone(),
                    l.keys.clone(),
                    l.vals.clone(),
                    keys,
                    counts,
                    sparse,
                    self.t.scale.clone(),
                ],
                &[self.t.po.clone(), self.t.pm.clone()],
            )?;
        } else {
            r.call(
                enc,
                "q4_attn_parts#[24, 256]",
                &[
                    self.t.q.clone(),
                    l.keys.clone(),
                    l.vals.clone(),
                    self.t.ids81.clone(),
                    self.t.nk8.clone(),
                    self.t.zero8.clone(),
                    self.t.scale.clone(),
                ],
                &[self.t.po.clone(), self.t.pm.clone()],
            )?;
        }
        r.call(
            enc,
            "q4_attn_merge_gate#[24, 16, 256]",
            &[self.t.po.clone(), self.t.pm.clone(), self.t.p.clone()],
            std::slice::from_ref(&self.t.aout),
        )?;
        self.lane(
            r,
            enc,
            &self.t.aout,
            6144,
            &l.out,
            "lane_qmm_bytes_grouped@att.o",
            &self.t.branch,
        )
    }

    /// The MTP head on `rows` rows: each row's next token and the streams
    /// it follows (target or head output, row by row from `streams`);
    /// returns the draft after the last row (the cut head's argmax through
    /// its ids; upstream replay.zig:2125  mtpRun).
    pub fn mtp_run(&mut self, r: &mut Run, nexts: &[u32], streams: &Buf) -> Result<u32> {
        let rows = nexts.len();
        {
            let h = &mut self.mtp;
            h.pos -= h.drafted;
            h.drafted = 0;
            h.pooled_n = h.pooled_n.min(h.pos / 4); // blocks dropped rows completed are pooled again
            let mut b = h.slots[0].ids8.b.clone();
            let at = h.slots[0].ids8.off;
            let bytes = &mut b.as_mut_ptr_bytes()[at..at + MAXR * 4];
            let ids: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, MAXR) };
            for (i, id) in ids.iter_mut().enumerate() {
                *id = if i < rows { nexts[i] } else { 0 };
            }
        }
        let pass = r.gpu.command().compute();
        let ids = self.mtp.slots[0].ids8.clone();
        let pick = self.mtp.pick.clone();
        {
            let enc = pass.encoder();
            self.mtp_encode(r, &enc, 0, rows, &ids, streams, &pick)?;
        }
        let (start, end) = pass.submit_spanned().map_err(Error::GpuFailed)?;
        self.gpu_seconds += end - start;
        self.mtp.pos += rows;
        let mut pick_b = pick.b.clone();
        Ok(buf_i32(&mut pick_b, 1)[0] as u32)
    }

    /// Encode the MTP head at its position on `rows` rows (tokens from
    /// `ids`), its draft written to `out`; meta in `slot` (each call in one
    /// command buffer has its own; upstream replay.zig:2138  mtpEncode).
    #[allow(clippy::too_many_arguments)] // upstream mtpEncode's own shape
    pub fn mtp_encode(
        &mut self,
        r: &Run,
        enc: &Encoder<'_>,
        slot: usize,
        rows: usize,
        ids: &Buf,
        streams: &Buf,
        out: &Buf,
    ) -> Result<()> {
        if !r.gpu_round {
            self.mtp_meta(slot, rows)?;
        }
        self.mtp_layer(r, enc, slot, rows, ids, streams, out)
    }

    /// The slot's per-row values from the head's position (upstream
    /// replay.zig:2146  mtpMeta).
    pub fn mtp_meta(&self, slot: usize, rows: usize) -> Result<()> {
        let h = &self.mtp;
        let sl = &h.slots[slot];
        let pos = h.pos;
        let mut b = sl.rows.b.clone();
        buf_i32(&mut b, 1)[0] = rows as i32;
        let mut b = sl.md.b.clone();
        buf_i32(&mut b, 2)[0] = rows as i32;
        let mut b = sl.md4.b.clone();
        {
            let md = buf_i32(&mut b, 2);
            md[0] = (4 * rows) as i32;
            md[1] = (16 * (4 * rows).div_ceil(16)) as i32; // rows padded to whole 16-row tiles
        }
        let mut pos8 = sl.pos8.b.clone();
        let mut nk8 = sl.nk8.b.clone();
        {
            let p = buf_i32(&mut pos8, MAXR);
            let nk = buf_i32(&mut nk8, MAXR);
            for i in 0..MAXR {
                p[i] = if i < rows { (pos + i) as i32 } else { 0 };
                nk[i] = if i < rows { (pos + i + 1) as i32 } else { 0 };
            }
        }
        let mut b = sl.kvmeta.b.clone();
        let at = sl.kvmeta.off;
        let bytes = &mut b.as_mut_ptr_bytes()[at..at + 12];
        let kvm: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 3) };
        kvm[0] = pos as u32;
        kvm[1] = CAP as u32;
        kvm[2] = rows as u32;
        let mut b = sl.n_add.b.clone();
        let at = sl.n_add.off;
        let bytes = &mut b.as_mut_ptr_bytes()[at..at + 4];
        let n: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 1) };
        n[0] = (rows * WIDE) as u32;
        Ok(())
    }

    /// The MTP layer whole (upstream replay.zig:2166  mtpLayer; the TP
    /// draft split is Phase 3).
    #[allow(clippy::too_many_arguments, dropping_references)] // upstream mtpLayer's own shape; the drops re-take h after its mut use
    pub fn mtp_layer(
        &mut self,
        r: &Run,
        enc: &Encoder<'_>,
        slot: usize,
        rows: usize,
        ids: &Buf,
        streams: &Buf,
        out: &Buf,
    ) -> Result<()> {
        let gpu_round = r.gpu_round;
        let dense = r.dense;
        let fused_xsum = r.fused_xsum;
        // the host-run selection's cloned pieces, decided before the
        // launches (the meta mutates the Select and the head's pooled_n)
        let mut selected: Option<(Buf, Buf, Buf)> = None;
        if !gpu_round && r.sel.borrow().is_some() {
            let any = r.sel.borrow_mut().as_mut().unwrap().meta(self.mtp.pos, rows);
            if any {
                let (iq, eps, l2b) =
                    (self.t.iq.clone(), self.t.eps.clone(), self.t.log2base.clone());
                let hpos = self.mtp.pos;
                let h = &mut self.mtp;
                let mut sl = r.sel.borrow_mut();
                let sl = sl.as_mut().unwrap();
                sl.encode(r.serial, &r.shapes, enc, h, &iq, &eps, &l2b, hpos, rows)?;
                selected = Some((sl.keys.clone(), sl.counts.clone(), sl.sparse.clone()));
                let ids_shape = sl.ids_shape.clone();
                r.shapes.borrow_mut().insert("IDS_shape".into(), ids_shape);
            }
        }
        let t = &self.t;
        let h = &self.mtp;
        let sl = &h.slots[slot];
        r.rows.set(rows);
        r.call(
            enc,
            "mtp:qa_embed_rows@embed",
            &[ids.clone(), self.embed[0].clone(), self.embed[1].clone(), self.embed[2].clone()],
            std::slice::from_ref(&h.emb),
        )?;
        r.call(
            enc,
            "mtp:q4_rms_rows@mtp.enorm",
            &[h.emb.clone(), h.enorm.clone(), t.eps.clone()],
            std::slice::from_ref(&h.en),
        )?;
        if !fused_xsum {
            r.call(
                enc,
                "mtp:lane_qmm_xsum#[2560]",
                &[h.en.clone(), sl.md.clone()],
                std::slice::from_ref(&t.xs),
            )?;
        }
        if dense {
            r.dense_rows(enc, &h.en, D, &h.fce, rows, &h.e);
        } else {
            r.call(
                enc,
                "mtp:lane_qmm_bytes_grouped@mtp.fce",
                &[
                    h.en.clone(),
                    t.xs.clone(),
                    h.fce.wq.clone(),
                    h.fce.sbt.clone(),
                    sl.md.clone(),
                ],
                std::slice::from_ref(&h.e),
            )?;
        }
        r.call(
            enc,
            "mtp:q4_rms_rows@mtp.hnorm",
            &[streams.clone(), h.hnorm.clone(), t.eps.clone()],
            std::slice::from_ref(&h.hn),
        )?;
        if !fused_xsum {
            r.call(
                enc,
                "mtp:lane_qmm_xsum#[4R, 2560]",
                &[h.hn.clone(), sl.md4.clone()],
                std::slice::from_ref(&t.xs),
            )?;
        }
        if dense {
            r.dense_rows(enc, &h.hn, D, &h.fch, 4 * rows, &h.hs);
        } else {
            r.call(
                enc,
                "mtp:lane_qmm_bytes_grouped@mtp.fch",
                &[
                    h.hn.clone(),
                    t.xs.clone(),
                    h.fch.wq.clone(),
                    h.fch.sbt.clone(),
                    sl.md4.clone(),
                ],
                std::slice::from_ref(&h.hs),
            )?;
        }
        {
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.add);
            for (j, b) in [&h.e, &h.hs, &h.h[0], &sl.n_add].iter().enumerate() {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch(((rows * WIDE) as u64, 1, 1), (256, 1, 1));
        }
        if !r.serial {
            enc.barrier();
        }
        r.call(
            enc,
            "mtp:q4_hc_norm_none#[10240]",
            std::slice::from_ref(&h.h[0]),
            &[h.h[1].clone(), t.ssp.clone()],
        )?;
        self.mtp_project(
            r,
            enc,
            &h.h[1],
            &h.ahc,
            "mtp:qa_hc_down@mtp.ahc",
            "mtp:qa_hc_up@mtp.ahc",
            &t.inj_a,
            &sl.rows,
        )?;
        if !fused_xsum {
            r.call(
                enc,
                "mtp:lane_qmm_xsum#[2560]",
                &[t.mixed.clone(), sl.md.clone()],
                std::slice::from_ref(&t.xs),
            )?;
        }
        if dense {
            r.dense_rows(enc, &t.mixed, D, &h.proj, rows, &t.p);
        } else {
            r.call(
                enc,
                "mtp:lane_qmm_bytes_grouped@mtp.att.proj",
                &[
                    t.mixed.clone(),
                    t.xs.clone(),
                    h.proj.wq.clone(),
                    h.proj.sbt.clone(),
                    sl.md.clone(),
                ],
                std::slice::from_ref(&t.p),
            )?;
        }
        r.call(
            enc,
            "mtp:q4_attn_prep@mtp.att",
            &[
                t.p.clone(),
                sl.pos8.clone(),
                h.qn.clone(),
                h.kn.clone(),
                h.iqn.clone(),
                t.eps.clone(),
                t.log2base.clone(),
            ],
            &[t.q.clone(), t.kout.clone(), t.iq.clone()],
        )?;
        {
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.kv);
            for (j, b) in [&t.kout, &t.p, &h.keys, &h.vals, &h.raw, &sl.kvmeta]
                .iter()
                .enumerate()
            {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch(((512 * rows) as u64, 1, 1), (256, 1, 1));
        }
        if !r.serial {
            enc.barrier();
        }
        if gpu_round && h.gsel.is_some() {
            // the call's selection on the GPU, from its own first position
            #[allow(clippy::unnecessary_unwrap)] // the borrow checker wants the explicit branch
            let g = h.gsel.as_ref().unwrap();
            let sel = r.sel.borrow();
            let ss = sel.as_ref().unwrap();
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.sel_meta);
            enc.set_buffer(&sl.pos8.b, sl.pos8.off - 4, 0); // fz_sel_meta reads the first position at [1]
            let wu: u32 = rows as u32;
            enc.set_value(&wu, 1);
            enc.set_buffer(&g.sel.b, 0, 2);
            enc.set_buffer(&g.pooled_shape, 0, 3);
            enc.set_buffer(&g.sc_shape, 0, 4);
            enc.dispatch((1, 1, 1), (1, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            enc.set_pipeline(&glue.pool_abs);
            for (j, b) in [&h.raw, &g.sel, &h.pool, &t.eps, &t.log2base, &h.pooled]
                .iter()
                .enumerate()
            {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((128, POOL_BLOCKS as u64, 1), (128, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            r.shapes.borrow_mut().insert("POOLED_shape".into(), g.pooled_shape.clone());
            r.shapes.borrow_mut().insert("Q_shape".into(), g.q_shape[rows].clone());
            r.shapes.borrow_mut().insert("SC_shape".into(), g.sc_shape.clone());
            r.bind_v(
                enc,
                &ss.scores,
                &[t.iq.clone(), h.pooled.clone(), g.view(0)],
                std::slice::from_ref(&g.sc),
            )?;
            enc.dispatch(
                ((g.nb_ub.div_ceil(8)) as u64 * 256, (rows.div_ceil(8)) as u64, 1),
                (256, 1, 1),
            );
            if !r.serial {
                enc.barrier();
            }
            r.bind_v(
                enc,
                &ss.select,
                &[g.sc.clone(), g.view(0), g.view(MAXR)],
                std::slice::from_ref(&g.keys),
            )?;
            enc.dispatch((1024 * rows as u64, 1, 1), (1024, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            let dense_ids = r.shapes.borrow().get("IDS_shape").cloned();
            r.shapes.borrow_mut().insert("IDS_shape".into(), g.ids_shape[rows].clone());
            r.call(
                enc,
                "mtp:q4_attn_parts#[24, 256]",
                &[
                    t.q.clone(),
                    h.keys.clone(),
                    h.vals.clone(),
                    g.keys.clone(),
                    g.view(2 * MAXR),
                    g.view(3 * MAXR),
                    t.scale.clone(),
                ],
                &[t.po.clone(), t.pm.clone()],
            )?;
            if let Some(d) = dense_ids {
                r.shapes.borrow_mut().insert("IDS_shape".into(), d);
            }
        } else if let Some((keys, counts, sparse)) = selected.clone() {
            // one call a command buffer
            r.call(
                enc,
                "mtp:q4_attn_parts#[24, 256]",
                &[
                    t.q.clone(),
                    h.keys.clone(),
                    h.vals.clone(),
                    keys,
                    counts,
                    sparse,
                    t.scale.clone(),
                ],
                &[t.po.clone(), t.pm.clone()],
            )?;
        } else {
            r.call(
                enc,
                "mtp:q4_attn_parts#[24, 256]",
                &[
                    t.q.clone(),
                    h.keys.clone(),
                    h.vals.clone(),
                    t.ids81.clone(),
                    sl.nk8.clone(),
                    t.zero8.clone(),
                    t.scale.clone(),
                ],
                &[t.po.clone(), t.pm.clone()],
            )?;
        }
        r.call(
            enc,
            "mtp:q4_attn_merge_gate#[24, 16, 256]",
            &[t.po.clone(), t.pm.clone(), t.p.clone()],
            std::slice::from_ref(&t.aout),
        )?;
        if rows > 1 {
            // only the kept row goes on: the host's last row, or the row
            // the GPU's verdict kept, into row 0
            let glue = r.glue.as_ref().expect("compileGlue");
            let keep: &Buf = if gpu_round {
                r.ar.as_ref().expect("the rounds' arena set")
            } else {
                &sl.rows
            };
            enc.set_pipeline(&glue.take);
            for (j, b) in [&t.aout, &h.h[1], &t.inj_a, keep].iter().enumerate() {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((WIDE as u64, 1, 1), (256, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        r.rows.set(1);
        if !fused_xsum {
            r.call(
                enc,
                "mtp:lane_qmm_xsum#[6144]",
                &[t.aout.clone(), h.md1.clone()],
                std::slice::from_ref(&t.xs),
            )?;
        }
        if dense {
            r.dense_rows(enc, &t.aout, 6144, &h.out, 1, &t.branch);
        } else {
            r.call(
                enc,
                "mtp:lane_qmm_bytes_grouped@mtp.att.o",
                &[
                    t.aout.clone(),
                    t.xs.clone(),
                    h.out.wq.clone(),
                    h.out.sbt.clone(),
                    h.md1.clone(),
                ],
                std::slice::from_ref(&t.branch),
            )?;
        }
        r.call(
            enc,
            "mtp:q4_hc_norm_plain#[10240]",
            &[h.h[1].clone(), t.inj_a.clone(), t.branch.clone()],
            &[h.h[0].clone(), t.ssp.clone()],
        )?;
        self.mtp_project(
            r,
            enc,
            &h.h[0],
            &h.mhc,
            "mtp:qa_hc_down@mtp.mhc",
            "mtp:qa_hc_up@mtp.mhc",
            &t.inj_m,
            &h.md1,
        )?;
        r.router(
            enc,
            "mtp:q4_router_float@mtp.moe",
            &t.mixed,
            &h.router,
            &h.md1,
            &t.lg,
            1,
        )?;
        r.experts(
            enc,
            "mtp:qa_expert_gateup@mtp.moe.gate",
            "mtp:qa_expert_down_y@mtp.moe.down",
            &t.mixed,
            &t.lg,
            &h.ex,
            &t.act,
            &t.pick,
            &t.wts,
            &h.md1,
            &t.ydown,
        )?;
        r.call(
            enc,
            "mtp:q4_hc_norm_grouped#[10240]",
            &[h.h[0].clone(), t.inj_m.clone(), t.ydown.clone(), t.wts.clone(), t.lg.clone()],
            &[h.h[1].clone(), t.ssp.clone()],
        )?;
        drop(t);
        drop(h);
        drop(sl);
        self.mtp.last = self.mtp.h[1].clone();
        let h = &self.mtp;
        self.mtp_project(
            r,
            enc,
            &h.h[1],
            &h.mix,
            "mtp:qa_hc_down@mtp.mix",
            "mtp:qa_hc_up@mtp.mix",
            &t.inj_a,
            &h.md1,
        )?;
        let x = &t.mixed;
        if !fused_xsum {
            r.call(
                enc,
                "mtp:lane_qmm_xsum#[2560]",
                &[x.clone(), h.md1.clone()],
                std::slice::from_ref(&t.xs),
            )?;
        }
        if dense {
            r.dense_rows(enc, x, D, &h.draft, 1, &h.logits);
        } else {
            r.call(
                enc,
                "mtp:lane_qmm_bytes_grouped@mtp.draft",
                &[
                    x.clone(),
                    t.xs.clone(),
                    h.draft.wq.clone(),
                    h.draft.sbt.clone(),
                    h.md1.clone(),
                ],
                std::slice::from_ref(&h.logits),
            )?;
        }
        {
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.argids);
            for (j, b) in [&h.logits, out, &h.n_ids, &h.ids].iter().enumerate() {
                enc.set_buffer(&b.b, b.off, j);
            }
            enc.dispatch((1024, 1, 1), (1024, 1, 1));
        }
        if !r.serial {
            enc.barrier();
        }
        Ok(())
    }

    /// The MTP head's hc pair with its own rows buffer (upstream
    /// replay.zig:2331  mtpProject).
    #[allow(clippy::too_many_arguments)] // upstream mtpProject's own shape
    pub fn mtp_project(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        hn: &Buf,
        hc: &Hc,
        down: &str,
        up: &str,
        inj: &Buf,
        rows: &Buf,
    ) -> Result<()> {
        r.call(
            enc,
            down,
            &[
                hn.clone(),
                self.t.ssp.clone(),
                hc.scale.clone(),
                hc.dw.clone(),
                hc.ds.clone(),
                hc.db.clone(),
                self.t.eps.clone(),
                rows.clone(),
            ],
            std::slice::from_ref(&self.t.part),
        )?;
        r.call(
            enc,
            up,
            &[
                hn.clone(),
                self.t.ssp.clone(),
                hc.scale.clone(),
                self.t.part.clone(),
                hc.uw.clone(),
                hc.us.clone(),
                hc.ub.clone(),
                self.t.eps.clone(),
                rows.clone(),
            ],
            &[self.t.mixed.clone(), inj.clone()],
        )
    }

    /// Absorb `nexts.len` rows (chunks of up to MAXR) from `streams`;
    /// returns the draft after the last row (upstream replay.zig:2342
    /// mtpAbsorb).
    pub fn mtp_absorb(&mut self, r: &mut Run, nexts: &[u32], streams: &Buf) -> Result<u32> {
        let mut at = 0usize;
        let mut d = 0u32;
        while at < nexts.len() {
            let n = MAXR.min(nexts.len() - at);
            d = self.mtp_run(
                r,
                &nexts[at..at + n],
                &Buf { b: streams.b.clone(), off: streams.off + at * WIDE * 2 },
            )?;
            at += n;
        }
        Ok(d)
    }

    /// One chained draft after `draft`, from the head's last output row;
    /// its cache entry is trimmed next absorb (upstream replay.zig:2352
    /// mtpChain).
    pub fn mtp_chain(&mut self, r: &mut Run, draft: u32) -> Result<u32> {
        let prev = self.mtp.last.clone();
        let rows_before = self.mtp.drafted;
        self.mtp.drafted = 0;
        let d = self.mtp_run(r, &[draft], &prev)?;
        self.mtp.drafted = rows_before + 1;
        Ok(d)
    }

    /// Keep the window's first `keep` rows: the DeltaNet state of row
    /// keep-1, the n-gram history and conv tail (upstream replay.zig:2358
    /// keepRows).
    pub fn keep_rows(&mut self, tokens: &[u32], keep: usize) {
        self.state = 1 - self.state;
        self.state_row = keep - 1;
        self.pos += keep;
        for l in &mut self.layers {
            if !l.linear {
                l.pooled_n = l.pooled_n.min(self.pos / 4); // a block a rejected row completed is pooled again
            }
        }
        let mut b = self.ple.cin.b.clone();
        let at = self.ple.cin.off;
        let row = WIDE * 2;
        b.as_mut_ptr_bytes()
            .copy_within(at + keep * row..at + (keep + PLE_TAIL) * row, at);
        for tok in &tokens[..keep] {
            self.ple.hist = [self.ple.hist[1], *tok as i64];
        }
    }
}

// ---------------------------------------------------------------------------
// The draft-depth rule and copy lanes (upstream replay.zig:2349-2409).
// ---------------------------------------------------------------------------

/// Drafts a round from recent landing: 3 (prose), 6 while drafts land
/// (code-like text), the widest window while nearly all land (copied
/// text). FZ_PROFILE's knock-out bit for speed-up mode's exchanges: the
/// bit after Run.class's eight.
pub const TP_CLASS: u32 = 1 << 8;

/// The depth rule (upstream replay.zig:2349  DepthRule).
pub struct DepthRule {
    /// moving average of the head's drafts landed over drafts offered
    pub rate: f64,
    pub depth: usize,
    /// speed-up mode: even windows only (an odd window's last row costs a
    /// Mac a whole expert row)
    pub pair: bool,
}

impl Default for DepthRule {
    fn default() -> Self {
        DepthRule { rate: 0.6, depth: 3, pair: false }
    }
}

impl DepthRule {
    pub fn pick(&self) -> usize {
        self.depth
    }

    /// A head round's drafts and how many landed: 3, 6 or 8 drafts on one
    /// Mac, 3 or 7 on the pair (copied rounds set their own width;
    /// upstream replay.zig:2358  update).
    pub fn update(&mut self, depth: usize, landed: usize) {
        self.rate = 0.7 * self.rate + 0.3 * landed as f64 / depth as f64;
        if self.pair {
            if self.depth == 3 && self.rate > 0.95 {
                self.depth = 7;
            } else if self.depth == 7 && self.rate < 0.8 {
                self.depth = 3;
            }
            return;
        }
        if self.depth == 3 && self.rate > 0.8 {
            self.depth = 6;
        } else if self.depth == 6 && self.rate > 0.74 {
            self.depth = 8;
        } else if self.depth == 8 && self.rate < 0.62 {
            self.depth = 6;
        } else if self.depth == 6 && self.rate < 0.65 {
            self.depth = 3;
        }
    }
}

/// Copy lanes: the longest suffix of `hist` (`min`..8 tokens) seen
/// earlier; the tokens after its latest earlier occurrence go into `out`.
/// Returns how many (0 when nothing matches; upstream replay.zig:2389
/// copyDrafts).
pub fn copy_drafts(hist: &[u32], min: usize, out: &mut [u32]) -> usize {
    let n = hist.len();
    if n < min + 1 {
        return 0;
    }
    let mut len = 8.min(n - 1);
    while len >= min {
        let suffix = &hist[n - len..];
        let mut end = n - 1;
        loop {
            if hist[end - len..end] == *suffix {
                let k = out.len().min(n - end);
                out[..k].copy_from_slice(&hist[end..end + k]);
                return k;
            }
            if end == len {
                break;
            }
            end -= 1;
        }
        len -= 1;
    }
    0
}

/// The variant's binding over the shapes map alone (the selection's
/// encode rides it while the Run's fields are split-borrowed).
pub fn bind_shapes(
    shapes: &std::cell::RefCell<HashMap<String, Buffer>>,
    enc: &Encoder<'_>,
    v: &Variant,
    ins: &[Buf],
    outs: &[Buf],
) -> Result<()> {
    if ins.len() != v.inputs.len() || outs.len() != v.outputs.len() {
        return Err(Error::Arity(v.name.clone()));
    }
    enc.set_pipeline(&v.pipe);
    let mut at = 0usize;
    for (input, b) in v.inputs.iter().zip(ins) {
        enc.set_buffer(&b.b, b.off, at);
        at += 1;
        for suffix in ["_shape", "_strides", "_ndim"] {
            for m in &v.meta {
                if m.len() == input.len() + suffix.len()
                    && m.starts_with(input.as_str())
                    && m.ends_with(suffix)
                {
                    let shape = shapes
                        .borrow()
                        .get(m.as_str())
                        .ok_or_else(|| Error::NoShape(m.clone()))?
                        .clone();
                    enc.set_buffer(&shape, 0, at);
                    at += 1;
                }
            }
        }
    }
    for b in outs {
        enc.set_buffer(&b.b, b.off, at);
        at += 1;
    }
    Ok(())
}

#[cfg(test)]
mod model_tests {
    use super::*;
    use std::sync::OnceLock;

    fn shared_gpu() -> &'static Gpu {
        static GPU: OnceLock<Gpu> = OnceLock::new();
        GPU.get_or_init(|| Gpu::open().expect("no gpu"))
    }

    /// The depth rule: the pair keeps even windows, the single Mac climbs
    /// to 8 and falls back (upstream's test).
    #[test]
    fn the_depth_rule_pins() {
        let mut pair = DepthRule { pair: true, ..Default::default() };
        for _ in 0..20 {
            pair.update(pair.pick(), pair.pick());
        }
        assert_eq!(7, pair.pick());
        for _ in 0..20 {
            pair.update(pair.pick(), 1);
        }
        assert_eq!(3, pair.pick());
        let mut one = DepthRule::default();
        for _ in 0..20 {
            one.update(one.pick(), one.pick());
        }
        assert_eq!(8, one.pick());
    }

    /// Copy lanes: the longest suffix seen earlier, its tokens after the
    /// latest earlier occurrence (upstream copyDrafts's arithmetic).
    #[test]
    fn copy_drafts_pins() {
        let mut out = [0u32; 16];
        // "a b c" then "a b c" again: the suffix a b c matches at end=3,
        // the tokens after are a b c
        let hist = [1u32, 2, 3, 1, 2, 3];
        assert_eq!(3, copy_drafts(&hist, 2, &mut out));
        assert_eq!(&[1, 2, 3], &out[..3]);
        // nothing matches
        assert_eq!(0, copy_drafts(&[1u32, 2, 3, 4], 3, &mut out));
        // too short for the min
        assert_eq!(0, copy_drafts(&[1u32, 2], 2, &mut out));
    }

    /// The n-gram ids: the history rides in, eos restarts the segment, the
    /// hashes mix modulo the table sizes (upstream pleIds's arithmetic).
    #[test]
    fn ple_ids_pin() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        let mut m = test_support::dummy_model(&mut r, 4, 3);
        m.ple.hist = [100, 101];
        m.ple.eos = 5;
        m.ple.mult = [3, 5, 7];
        // sizes small and prime-ish so the modulo bites; offsets 1000·hh
        for k in 0..16 {
            m.ple.sizes[k] = 97 + k as i64;
            m.ple.offsets[k] = 1000 * (k as i64 + 1);
        }
        let toks = [42u32, 43, 44];
        m.ple_ids(&toks);
        let mut b = m.t.ple_ids.b.clone();
        let at = m.t.ple_ids.off;
        let bytes = &b.as_mut_ptr_bytes()[at..at + 16 * MAXR * 4];
        let ids: &[u32] =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, 16 * MAXR) };
        // row 0: sh = [seq[at], seq[at-1], seq[at-2]] = [42, 101, 100] (no
        // eos in the history), and every ng's mix starts at sh[0]·mult[0]
        // and xors sh[q]·mult[q] for q < ng (ng=2 mixes sh[1] too)
        let mixed2 = (42i64 * 3) ^ (101 * 5); // 126 ^ 505 = 391
        assert_eq!(391, mixed2);
        assert_eq!((mixed2 % 97 + 1000) as u32, ids[0]); // 3 + 1000
        assert_eq!((mixed2 % 98 + 2000) as u32, ids[1]); // 97 + 2000
        // ng=3: mixed ^= sh[2]*7 = 391 ^ 700 = 827; hh 8..16
        let mixed3 = mixed2 ^ (100i64 * 7);
        assert_eq!(827, mixed3);
        assert_eq!((mixed3 % (97 + 8) + 1000 * 9) as u32, ids[8]);
        // row 2: sh = [44, 43, 42]
        let mixed_row2_ng2 = (44i64 * 3) ^ (43 * 5); // 132 ^ 215 = 83
        assert_eq!((mixed_row2_ng2 % 97 + 1000) as u32, ids[2 * 16]); // 83 + 1000
        // the empty rows past tokens.len() stay zero
        assert_eq!(0, ids[3 * 16]);
    }

    /// The window's per-row meta: positions, key counts, kv rows (upstream
    /// windowMeta's arithmetic).
    #[test]
    fn window_meta_pins() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        let mut m = test_support::dummy_model(&mut r, 4, 3);
        m.pos = 7;
        m.window_meta(&r, 3);
        let mut b = m.t.rows.b.clone();
        assert_eq!(3, buf_i32(&mut b, 1)[0]);
        let mut b = m.t.mdims.b.clone();
        assert_eq!(3, buf_i32(&mut b, 2)[0]);
        let mut b = m.t.pos8.b.clone();
        let p = buf_i32(&mut b, MAXR);
        assert_eq!(&[7, 8, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], p);
        let mut b = m.t.nk8.b.clone();
        let nk = buf_i32(&mut b, MAXR);
        assert_eq!(&[8, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], nk);
        let mut b = m.t.kvmeta.b.clone();
        let at = m.t.kvmeta.off;
        let bytes = &b.as_mut_ptr_bytes()[at..at + 12];
        let kvm: &[u32] = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, 3) };
        assert_eq!(&[7, 0, 3], kvm);
        // gpu rounds leave the meta alone (fz_accept wrote it)
        let mut r2 = Run::init(shared_gpu().clone());
        r2.gpu_round = true;
        m.window_meta(&r2, 5);
        let mut b = m.t.rows.b.clone();
        assert_eq!(3, buf_i32(&mut b, 1)[0]);
    }

    /// Keep rows: the state pair flips, the row lands, the pooled counts
    /// shrink to the kept blocks, the conv tail slides and the history
    /// moves (upstream keepRows's arithmetic).
    #[test]
    fn keep_rows_pins() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        let mut m = test_support::dummy_model(&mut r, 8, 6);
        m.reset();
        // a mark of bytes in the conv tail to watch slide
        let row = WIDE * 2;
        {
            let mut b = m.ple.cin.b.clone();
            let at = m.ple.cin.off;
            let bytes = &mut b.as_mut_ptr_bytes();
            bytes[at + 3 * row] = 0xAB; // row 3's first byte
        }
        // pooled counts above the kept blocks shrink
        m.layers[0].pooled_n = 999; // a linear layer keeps its count
        m.layers[3].pooled_n = 999; // an attention layer (i % 4 == 3)
        m.keep_rows(&[9u32, 10, 11, 12], 3);
        assert_eq!(1, m.state);
        assert_eq!(2, m.state_row);
        assert_eq!(3, m.pos);
        assert_eq!(999, m.layers[0].pooled_n); // linear layers untouched
        assert_eq!(0, m.layers[3].pooled_n); // 3/4 rounds down to 0
        // the conv tail: row 3's byte moved to row 0
        let mut b = m.ple.cin.b.clone();
        let at = m.ple.cin.off;
        let bytes = b.as_mut_ptr_bytes();
        assert_eq!(0xAB, bytes[at]);
        // the history: the kept tokens (0..keep = 9, 10, 11) shift in
        assert_eq!([10i64, 11], m.ple.hist);
    }

    /// reset: the position and state to zero, the history to eos, the
    /// conv row zeroed (upstream Model.reset).
    #[test]
    fn reset_pins() {
        let gpu = shared_gpu().clone();
        let mut r = Run::init(gpu);
        let mut m = test_support::dummy_model(&mut r, 8, 6);
        m.pos = 44;
        m.state = 1;
        m.ple.hist = [1, 2];
        m.layers[3].pooled_n = 12;
        {
            let mut b = m.ple.cin.b.clone();
            b.as_mut_ptr_bytes()[m.ple.cin.off] = 0xCD;
        }
        m.reset();
        assert_eq!(0, m.pos);
        assert_eq!(0, m.state);
        assert_eq!([7i64, 7], m.ple.hist); // eos
        assert_eq!(0, m.layers[3].pooled_n);
        let mut b = m.ple.cin.b.clone();
        assert_eq!(0, b.as_mut_ptr_bytes()[m.ple.cin.off]);
        assert_eq!(0, m.mtp.pooled_n);
    }

    /// draft_count's pins ride here too (the ModelError split's neighbor).
    #[test]
    fn the_model_error_display_pins() {
        assert_eq!(
            "command buffer failed: boom",
            ModelError::GpuFailed("boom".into()).to_string()
        );
    }
}

/// The tests' shared dummy model (the bookkeeping paths ride it; the
/// buffers are the real sizes the pieces touch).
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// A dummy model over 64-byte buffers: the bookkeeping paths ride it.
    pub(crate) fn dummy_model(r: &mut Run, layers: usize, linear: usize) -> Model {
        let b = |r: &mut Run| r.buffer(64).unwrap();
        let hc = |r: &mut Run| Hc {
            scale: b(r),
            dw: b(r),
            ds: b(r),
            db: b(r),
            uw: b(r),
            us: b(r),
            ub: b(r),
            w: None,
        };
        let lane = |r: &mut Run| Lane { wq: b(r), sbt: b(r), w: None };
        let mut ls = Vec::new();
        for i in 0..layers {
            ls.push(Layer {
                xw: None,
                tfq3: false,
                ahc: hc(r),
                mhc: hc(r),
                linear: i % 4 != 3,
                proj: lane(r),
                out: lane(r),
                conv: b(r),
                alog: b(r),
                dt: b(r),
                norm: b(r),
                qn: b(r),
                kn: b(r),
                iqn: b(r),
                router: b(r),
                ex: std::array::from_fn(|_| b(r)),
                cs: [r.buffer(CS_ROW).unwrap(), r.buffer(CS_ROW).unwrap()],
                so: [r.buffer(SO_ROW).unwrap(), r.buffer(SO_ROW).unwrap()],
                keys: b(r),
                vals: b(r),
                raw: b(r),
                pool: b(r),
                pooled: b(r),
                pooled_n: 0,
            });
        }
        let _ = linear;
        let slots = (0..2 * MAXR)
            .map(|_| Slot {
                rows: b(r),
                md: b(r),
                md4: b(r),
                ids8: b(r),
                pos8: b(r),
                nk8: b(r),
                kvmeta: b(r),
                n_add: b(r),
            })
            .collect();
        Model {
            embed_w: None,
            has_mtp: false,
            layers: ls,
            mix: hc(r),
            head: lane(r),
            embed: [b(r), b(r), b(r)],
            ple: Ple {
                w: None,
                kv: lane(r),
                ks: b(r),
                qs: b(r),
                cs: b(r),
                conv: b(r),
                starts: b(r),
                tables: std::array::from_fn(|_| b(r)),
                cin: r.buffer((PLE_TAIL + MAXR) * WIDE * 2).unwrap(),
                hist: [0, 0],
                eos: 7,
                mult: [11, 13, 17],
                sizes: [1 << 20; 16],
                offsets: [0; 16],
            },
            t: Tmp {
                h: [b(r), b(r)],
                ssp: b(r),
                part: b(r),
                mixed: b(r),
                inj_a: b(r),
                inj_m: b(r),
                xs: b(r),
                p: b(r),
                gout: b(r),
                branch: b(r),
                lg: b(r),
                act: b(r),
                pick: b(r),
                wts: b(r),
                ydown: b(r),
                q: b(r),
                kout: b(r),
                iq: b(r),
                po: b(r),
                pm: b(r),
                aout: b(r),
                emb: b(r),
                kvp: b(r),
                gated: b(r),
                hout: b(r),
                logits: b(r),
                picks: b(r),
                rows: b(r),
                mdims: b(r),
                eps: b(r),
                ids8: b(r),
                pos8: b(r),
                nk8: b(r),
                zero8: b(r),
                ids81: b(r),
                scale: b(r),
                log2base: b(r),
                ple_ids: r.buffer(16 * MAXR * 4).unwrap(),
                ple_meta: r.buffer(39 * 8).unwrap(),
                kvmeta: b(r),
                vocab: b(r),
            },
            pos: 0,
            state: 0,
            state_row: 0,
            gpu_seconds: 0.0,
            mtp: Mtp {
                xw: None,
                tfq3: false,
                ahc: hc(r),
                mhc: hc(r),
                mix: hc(r),
                proj: lane(r),
                out: lane(r),
                fce: lane(r),
                fch: lane(r),
                draft: lane(r),
                qn: b(r),
                kn: b(r),
                iqn: b(r),
                enorm: b(r),
                hnorm: b(r),
                router: b(r),
                ids: b(r),
                ids_n: 0,
                ex: std::array::from_fn(|_| b(r)),
                keys: b(r),
                vals: b(r),
                raw: b(r),
                pos: 0,
                drafted: 0,
                h: [b(r), b(r)],
                emb: b(r),
                en: b(r),
                e: b(r),
                hn: b(r),
                hs: b(r),
                logits: b(r),
                pick: b(r),
                md1: b(r),
                n_ids: b(r),
                slots,
                last: b(r),
                pool: b(r),
                pooled: b(r),
                pooled_n: 0,
                gsel: None,
            },
            last: b(r),
            recs: None,
            rec_slot: 0,
            marks: None,
        }
    }

}

impl Model {
    /// The model over a loaded pack: the 48 layers, the mixer and head,
    /// the n-gram head, every window intermediate, and the MTP head
    /// (upstream engine.zig:289-425's construction; the checkpoint's mlp
    /// experts ride the index, the rest the pack).
    pub fn load(
        r: &mut Run,
        ple_values: &crate::config::PleRef,
        attention_scale: f64,
    ) -> Result<Model> {
        let b = |r: &mut Run, n: usize| r.buffer(n);
        let mut layers: Vec<Layer> = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let linear = i % 4 != 3;
            let ahc = hc_of(r, &format!("L{i}.ahc"))?;
            let mhc = hc_of(r, &format!("L{i}.mhc"))?;
            let router = r.load(&format!("L{i}.moe.router"))?;
            let (proj, out, conv, alog, dt, norm, qn, kn, iqn, keys, vals, raw, pool, pooled);
            if linear {
                proj = lane_of(r, &format!("L{i}.gdn.in"))?;
                out = lane_of(r, &format!("L{i}.gdn.out"))?;
                conv = r.load(&format!("L{i}.gdn.conv"))?;
                alog = r.load(&format!("L{i}.gdn.alog"))?;
                dt = r.load(&format!("L{i}.gdn.dt"))?;
                norm = r.load(&format!("L{i}.gdn.norm"))?; // its state views come from rounds()
                qn = conv.clone();
                kn = conv.clone();
                iqn = conv.clone();
                keys = conv.clone();
                vals = conv.clone();
                raw = conv.clone();
                pool = conv.clone();
                pooled = conv.clone();
            } else {
                proj = lane_of(r, &format!("L{i}.att.proj"))?;
                out = lane_of(r, &format!("L{i}.att.o"))?;
                qn = r.load(&format!("L{i}.att.qn"))?;
                kn = r.load(&format!("L{i}.att.kn"))?;
                iqn = r.load(&format!("L{i}.att.iqn"))?;
                keys = b(r, 2 * CAP * 256 * 2)?;
                vals = b(r, 2 * CAP * 256 * 2)?;
                raw = b(r, CAP * 128 * 2)?;
                pool = r.load(&format!("L{i}.att.pool"))?;
                pooled = b(r, CAP / 4 * 128 * 2)?;
                conv = qn.clone();
                alog = qn.clone();
                dt = qn.clone();
                norm = qn.clone();
            }
            let mut ex: [Buf; 18] = {
                let mut ex: Vec<Buf> = Vec::with_capacity(18);
                for proj_name in [
                    "switch_mlp.gate_proj",
                    "switch_mlp.up_proj",
                    "shared_expert.gate_proj",
                    "shared_expert.up_proj",
                    "switch_mlp.down_proj",
                    "shared_expert.down_proj",
                ] {
                    for suffix in ["weight", "scales", "biases"] {
                        ex.push(r.load(&format!(
                            "language_model.model.layers.{i}.mlp.{proj_name}.{suffix}"
                        ))?);
                    }
                }
                ex.try_into().map_err(|_| Error::NoTensor("ex".into()))?
            };
            if r.xpack {
                r.repack(&ex)?;
            }
            layers.push(Layer {
                xw: None,
                tfq3: false,
                ahc,
                mhc,
                linear,
                proj,
                out,
                conv,
                alog,
                dt,
                norm,
                qn,
                kn,
                iqn,
                router,
                ex: {
                    // the pack loads untracked; repack mutates in place
                    let _ = &mut ex;
                    ex
                },
                cs: [g_cs_placeholder(r)?, g_cs_placeholder(r)?],
                so: [g_cs_placeholder(r)?, g_cs_placeholder(r)?],
                keys,
                vals,
                raw,
                pool,
                pooled,
                pooled_n: 0,
            });
        }
        let mix = hc_of(r, "mix")?;
        let head = lane_of(r, "head")?;
        let embed = [
            r.load("language_model.model.embed_tokens.weight")?,
            r.load("language_model.model.embed_tokens.scales")?,
            r.load("language_model.model.embed_tokens.biases")?,
        ];
        let ple = Ple {
            w: None,
            kv: lane_of(r, "ple.kv")?,
            ks: r.load("ple.ks")?,
            qs: r.load("ple.qs")?,
            cs: r.load("ple.cs")?,
            conv: r.load("ple.conv")?,
            starts: r.load("ple.starts")?,
            tables: {
                let mut tables: Vec<Buf> = Vec::with_capacity(3 * GROUPS);
                for g in 0..GROUPS {
                    tables.push(r.group(16 * g, 16, "weight")?);
                    tables.push(r.group(16 * g, 16, "scales")?);
                    tables.push(r.group(16 * g, 16, "biases")?);
                }
                tables.try_into().map_err(|_| Error::NoTensor("tables".into()))?
            },
            cin: b(r, (PLE_TAIL + MAXR) * WIDE * 2)?,
            hist: [ple_values.eos, ple_values.eos],
            eos: ple_values.eos,
            mult: ple_values.multipliers,
            sizes: ple_values.sizes,
            offsets: ple_values.offsets,
        };
        let t = Tmp {
            h: [b(r, MAXR * WIDE * 2)?, b(r, MAXR * WIDE * 2)?],
            ssp: b(r, MAXR * 10 * 4 * 4)?,
            part: b(r, 10 * MAXR * 324 * 4)?,
            mixed: b(r, MAXR * D * 2)?,
            inj_a: b(r, MAXR * 4 * 2)?,
            inj_m: b(r, MAXR * 4 * 2)?,
            xs: b(r, 192 * 16 * 4)?,
            p: b(r, MAXR * 16480 * 2)?,
            gout: b(r, MAXR * 6144 * 2)?,
            branch: b(r, MAXR * D * 2)?,
            lg: b(r, MAXR * 513 * 4)?,
            act: b(r, MAXR * 11 * 640 * 2)?,
            pick: b(r, MAXR * 10 * 4)?,
            wts: b(r, MAXR * 10 * 4)?,
            ydown: b(r, MAXR * 11 * D * 2)?,
            q: b(r, MAXR * 24 * 256 * 2)?,
            kout: b(r, MAXR * 2 * 256 * 2)?,
            iq: b(r, MAXR * 4 * 128 * 2)?,
            po: b(r, MAXR * 24 * 16 * 256 * 4)?,
            pm: b(r, MAXR * 24 * 16 * 2 * 4)?,
            aout: b(r, MAXR * 6144 * 2)?,
            emb: b(r, MAXR * D * 2)?,
            kvp: b(r, MAXR * (WIDE + D) * 2)?,
            gated: b(r, MAXR * WIDE * 2)?,
            hout: b(r, MAXR * WIDE * 2)?,
            logits: b(r, MAXR * VOCAB * 2)?,
            picks: b(r, MAXR * 4)?,
            rows: i32_buf(r, &[1])?,
            mdims: i32_buf(r, &[1, 16, 0, 0, 0, 0, 0, 0])?,
            eps: r.load("eps")?,
            ids8: i32_buf(r, &[0i32; MAXR])?,
            pos8: i32_buf(r, &[0i32; MAXR])?,
            nk8: i32_buf(r, &[0i32; MAXR])?,
            zero8: i32_buf(r, &[0i32; MAXR])?,
            ids81: i32_buf(r, &[0i32; MAXR])?,
            scale: f32_buf(r, attention_scale as f32)?,
            log2base: f32_buf(r, 23.253_496)?,
            ple_ids: i32_buf(r, &[0i32; 16 * MAXR])?,
            ple_meta: b(r, 39 * 8)?,
            kvmeta: i32_buf(r, &[0, CAP as i32, 1])?,
            vocab: i32_buf(r, &[VOCAB as i32])?,
        };
        // the MTP head
        let ids_n = draft_count(r.entry("mtp.draft_ids")?.len).map_err(|_| Error::NoTensor("draft ids".into()))?;
        let ids = r.load("mtp.draft_ids")?;
        let ex_mtp: [Buf; 18] = {
            let mut ex: Vec<Buf> = Vec::with_capacity(18);
            for proj_name in [
                "switch_mlp.gate_proj",
                "switch_mlp.up_proj",
                "shared_expert.gate_proj",
                "shared_expert.up_proj",
                "switch_mlp.down_proj",
                "shared_expert.down_proj",
            ] {
                for suffix in ["weight", "scales", "biases"] {
                    ex.push(r.load(&format!(
                        "language_model.mtp.layers.0.mlp.{proj_name}.{suffix}"
                    ))?);
                }
            }
            ex.try_into().map_err(|_| Error::NoTensor("mtp ex".into()))?
        };
        let slots: Vec<Slot> = (0..2 * MAXR)
            .map(|_| Slot {
                rows: i32_buf(r, &[1]).unwrap(),
                md: i32_buf(r, &[1, 16, 0, 0, 0, 0, 0, 0]).unwrap(),
                md4: i32_buf(r, &[4, 16, 0, 0, 0, 0, 0, 0]).unwrap(),
                ids8: i32_buf(r, &[0i32; MAXR]).unwrap(),
                pos8: i32_buf(r, &[0i32; MAXR]).unwrap(),
                nk8: i32_buf(r, &[0i32; MAXR]).unwrap(),
                kvmeta: i32_buf(r, &[0, CAP as i32, 1]).unwrap(),
                n_add: i32_buf(r, &[0]).unwrap(),
            })
            .collect();
        let mtp = Mtp {
            xw: None,
            tfq3: false,
            ahc: hc_of(r, "mtp.ahc")?,
            mhc: hc_of(r, "mtp.mhc")?,
            mix: hc_of(r, "mtp.mix")?,
            proj: lane_of(r, "mtp.att.proj")?,
            out: lane_of(r, "mtp.att.o")?,
            fce: lane_of(r, "mtp.fce")?,
            fch: lane_of(r, "mtp.fch")?,
            draft: lane_of(r, "mtp.draft")?,
            qn: r.load("mtp.att.qn")?,
            kn: r.load("mtp.att.kn")?,
            iqn: r.load("mtp.att.iqn")?,
            enorm: r.load("mtp.enorm.scale")?,
            hnorm: r.load("mtp.hnorm.scale")?,
            router: r.load("mtp.moe.router")?,
            ids,
            ids_n,
            ex: ex_mtp,
            keys: b(r, 2 * CAP * 256 * 2)?,
            vals: b(r, 2 * CAP * 256 * 2)?,
            raw: b(r, CAP * 128 * 2)?,
            pos: 0,
            drafted: 0,
            h: [b(r, MAXR * WIDE * 2)?, b(r, MAXR * WIDE * 2)?],
            emb: b(r, MAXR * D * 2)?,
            en: b(r, MAXR * D * 2)?,
            e: b(r, MAXR * D * 2)?,
            hn: b(r, MAXR * WIDE * 2)?,
            hs: b(r, MAXR * WIDE * 2)?,
            logits: b(r, ids_n * 2)?,
            pick: b(r, 16)?,
            md1: i32_buf(r, &[1, 16, 0, 0, 0, 0, 0, 0])?,
            n_ids: i32_buf(r, &[ids_n as i32])?,
            slots,
            last: b(r, MAXR * WIDE * 2)?,
            pool: r.load("mtp.att.pool")?,
            pooled: b(r, CAP / 4 * 128 * 2)?,
            pooled_n: 0,
            gsel: None,
        };
        let kc = i32_buf(r, &[1, 2, CAP as i32, 256])?;
        r.shapes.borrow_mut().insert("Kc_shape".into(), kc.b);
        let ids = i32_buf(r, &[MAXR as i32, 1])?;
        r.shapes.borrow_mut().insert("IDS_shape".into(), ids.b);
        Ok(Model {
            embed_w: None,
            has_mtp: true,
            layers,
            mix,
            head,
            embed,
            ple,
            t,
            pos: 0,
            state: 0,
            state_row: 0,
            gpu_seconds: 0.0,
            mtp,
            last: Buf { b: Buf { b: r.gpu.buffer_with_len(64), off: 0 }.b, off: 0 },
            recs: None,
            rec_slot: 0,
            marks: None,
        })
    }
}

fn g_cs_placeholder(r: &mut Run) -> Result<Buf> {
    // the state views land in rounds(); the load hands back small stand-ins
    r.buffer(64)
}

impl Model {
    /// The slot's per-row values from the head's position, over a slot the
    /// caller holds (the rounds' slots re-point at the arena; upstream
    /// mtpMeta's sl argument).
    pub fn mtp_meta_slot(&self, sl: &mut Slot, rows: usize) -> Result<()> {
        let h = &self.mtp;
        let pos = h.pos;
        let mut b = sl.rows.b.clone();
        buf_i32(&mut b, 1)[0] = rows as i32;
        let mut b = sl.md.b.clone();
        buf_i32(&mut b, 2)[0] = rows as i32;
        let mut b = sl.md4.b.clone();
        {
            let md = buf_i32(&mut b, 2);
            md[0] = (4 * rows) as i32;
            md[1] = (16 * (4 * rows).div_ceil(16)) as i32;
        }
        let mut pos8 = sl.pos8.b.clone();
        let mut nk8 = sl.nk8.b.clone();
        {
            let p = buf_i32(&mut pos8, MAXR);
            let nk = buf_i32(&mut nk8, MAXR);
            for i in 0..MAXR {
                p[i] = if i < rows { (pos + i) as i32 } else { 0 };
                nk[i] = if i < rows { (pos + i + 1) as i32 } else { 0 };
            }
        }
        let mut b = sl.kvmeta.b.clone();
        let at = sl.kvmeta.off;
        let bytes = &mut b.as_mut_ptr_bytes()[at..at + 12];
        let kvm: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 3) };
        kvm[0] = pos as u32;
        kvm[1] = CAP as u32;
        kvm[2] = rows as u32;
        let mut b = sl.n_add.b.clone();
        let at = sl.n_add.off;
        let bytes = &mut b.as_mut_ptr_bytes()[at..at + 4];
        let n: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 1) };
        n[0] = (rows * WIDE) as u32;
        Ok(())
    }

}

/// The hyper-connection's optional `.widths` table (variants.zig:124):
/// read into width pairs when present, none when absent, and a short
/// table refused.
#[test]
fn a_hyper_connections_widths_table_is_read_only_when_valid() {
    use crate::pack_io::Out;
    let mut out = Out::init();
    for stem in ["L0.ahc", "L1.ahc", "L2.ahc"] {
        for part in ["scale", "down.w", "down.s", "down.b", "up.w", "up.s", "up.b"] {
            out.put(&format!("{stem}.{part}"), "U8", &[16], vec![0u8; 16]);
        }
    }
    out.put(
        "L0.ahc.widths",
        "U32",
        &[4],
        [4u32, 64, 8, 32].into_iter().flat_map(u32::to_ne_bytes).collect(),
    );
    out.put(
        "L2.ahc.widths",
        "U32",
        &[3],
        [4u32, 64, 8].into_iter().flat_map(u32::to_ne_bytes).collect(),
    );
    let path = std::env::temp_dir().join(format!(
        "fz-hc-widths-{}.safetensors",
        std::process::id()
    ));
    out.write(path.to_str().unwrap(), "test").unwrap();
    let Some(gpu) = Gpu::open() else {
        return;
    };
    let mut r = Run::init(gpu);
    r.index_file(path.to_str().unwrap()).unwrap();
    assert_eq!(hc_of(&mut r, "L0.ahc").unwrap().w, Some([[4, 64], [8, 32]]));
    assert_eq!(hc_of(&mut r, "L1.ahc").unwrap().w, None);
    assert!(matches!(hc_of(&mut r, "L2.ahc"), Err(Error::BadPackTable)));
    std::fs::remove_file(&path).unwrap();
}
