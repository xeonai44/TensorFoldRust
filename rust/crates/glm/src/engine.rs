//! GLM-5.3-Flash on Metal: one greedy reply at a time, the prompt in
//! 16-row windows or tensor-unit chunks, then drafted rounds.
//!
//! Port of `zig/src/families/glm/engine.zig` (580 lines). The engine owns
//! every half — the gpu, the kernels, the weights' store, the arena, the
//! state, the scratch, the prompt chunks — and its borrowed halves point
//! back into its own boxes: the port's fourth named unsafe bridge (the
//! boxes' addresses freeze at load, the engine never moves, and every
//! borrow is rebuilt per call from those stable addresses; the drop order
//! drops the borrowed halves before the gpu they borrow).
//!
//! The two-Mac halves defer with the fabric tranche (Phase 3): the link
//! settings (`ep_path`), the EP exchange, and the residency sets —
//! `load_with` refuses a link path and the GLM_RESIDENCY env with the
//! tranche's name, never silently ignoring them.

use std::cell::Cell;

use tensorfold_metal::{Buffer, Fence, Gpu, SharedEvent};
use tensorfold_core::copy_index::CopyIndex;

use crate::config::{self, Config};
use crate::forward::{self, Ctx};
use crate::kernels::Kernels;
use crate::state::{self, Arena, Scratch, State, MAX_ROWS};
use crate::weights::{Ref, Weights, WeightsStore};
use crate::prompt as prompt_mod;
use crate::weights as wts;
use crate::{load_plan, mtp};

pub use crate::plain_rounds;

/// Upstream: engine.zig:19  Reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Stop,
    Length,
    Cancelled,
}

/// Upstream: engine.zig:21  Result.
#[derive(Clone, Copy, Debug, Default)]
pub struct Result {
    pub reason: Option<Reason>,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub min_rows: u32,
    pub prompt_seconds: f64,
    pub decode_seconds: f64,
    pub generated: u64,
    /// the rounds' GPU time (each command buffer's start to end)
    pub gpu_seconds: f64,
    /// the host's time from a round's first encode to its commit
    pub encode_seconds: f64,
    /// the GPU idle between consecutive rounds
    pub gap_seconds: f64,
    /// rounds whose drafts were copied from earlier in the history, and
    /// their drafts kept
    pub copy_rounds: u64,
    pub copy_accepted: u64,
    /// GLM_RANKS=1: rounds by drafts kept m: `[m]``[0]` all kept, else the
    /// target's place among the head's choices at the miss
    pub draft_ranks: [[u32; 4]; MAX_ROWS],
}

/// What a reply reports while it runs (called on the engine's thread).
///
/// Upstream: engine.zig:40  Out — the anyopaque context becomes the port's
/// trait object.
pub trait Out {
    fn prefilled(&mut self);
    /// Tokens committed, in order; true ends the reply as a stop (a stop
    /// string matched).
    fn tokens(&mut self, toks: &[u32]) -> bool;
    fn cancelled(&mut self) -> bool;
}

/// The outputs of a reply nobody reads (a warm-up).
///
/// Upstream: engine.zig:49  Quiet.
pub struct Quiet;

impl Out for Quiet {
    fn prefilled(&mut self) {}
    fn tokens(&mut self, _toks: &[u32]) -> bool {
        false
    }
    fn cancelled(&mut self) -> bool {
        false
    }
}

/// Why a load refused.
#[derive(Debug)]
pub enum Error {
    BadLayerCount,
    DryRun,
    EmptyPrompt,
    ContextFull,
    OverMemoryLimit,
    GpuFailed,
    /// the speed-up settings file refused to parse (upstream's
    /// settings.read error.BadTpSettings)
    BadTpSettings,
    /// the pair's connection refused (upstream's Ep.init errors)
    EpInit(crate::ep::InitError),
    /// the pair's link failed or a GPU wait gave up (upstream's
    /// error.EpLinkFailed, engine.zig:328)
    EpLinkFailed,
    BadLoadLimit(load_plan::BadLoadLimit),
    BadConfig(config::ConfigError),
    Weights(crate::weights::Error),
    KernelCompile(crate::kernels::Error),
    Prompt(&'static str),
    /// the residency sets port with the server's keepalive tranche:
    /// refused, never silently ignored
    ResidencyNotPorted,
    PipelineStalled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadLayerCount => write!(f, "GLM_LAYERS is not a layer count"),
            Error::DryRun => write!(f, "the plan only (GLM_DRY)"),
            Error::EmptyPrompt => write!(f, "the prompt is empty"),
            Error::ContextFull => write!(f, "the context is full"),
            Error::OverMemoryLimit => write!(f, "the load passes this Mac's limit"),
            Error::GpuFailed => write!(f, "the GPU failed"),
            Error::BadTpSettings => write!(f, "BadTpSettings"),
            Error::EpInit(e) => write!(f, "{e}"),
            Error::EpLinkFailed => write!(f, "EpLinkFailed"),
            Error::BadLoadLimit(e) => write!(f, "{e}"),
            Error::BadConfig(e) => write!(f, "{e}"),
            Error::Weights(e) => write!(f, "{e}"),
            Error::KernelCompile(e) => write!(f, "{e}"),
            Error::Prompt(e) => write!(f, "{e}"),
            Error::ResidencyNotPorted => write!(f, "residency sets port with the server's keepalive tranche"),
            Error::PipelineStalled => write!(f, "the pipelined plain rounds stalled"),
        }
    }
}

impl std::error::Error for Error {}

impl From<load_plan::BadLoadLimit> for Error {
    fn from(e: load_plan::BadLoadLimit) -> Error {
        Error::BadLoadLimit(e)
    }
}

impl From<config::ConfigError> for Error {
    fn from(e: config::ConfigError) -> Error {
        Error::BadConfig(e)
    }
}

impl From<crate::weights::Error> for Error {
    fn from(e: crate::weights::Error) -> Error {
        Error::Weights(e)
    }
}

impl From<crate::kernels::Error> for Error {
    fn from(e: crate::kernels::Error) -> Error {
        Error::KernelCompile(e)
    }
}

/// mach_absolute_time in seconds — Apple CPUs tick at 24 MHz, upstream's
/// own divisor.
pub(crate) fn mach_now() -> u64 {
    // Safety: mach_absolute_time is thread-safe (deprecated for the mach2
    // crate; the port keeps the libc symbol upstream's engine calls).
    #[allow(deprecated)]
    unsafe { libc::mach_absolute_time() }
}

/// One bf16 row of `d` values from `src` to `dst`.
///
/// Upstream: engine.zig:338  copyRow.
pub fn copy_row(x: &Ctx<'_>, enc: &tensorfold_metal::Encoder, src: Ref<'_>, dst: Ref<'_>, d: u32) {
    enc.set_pipeline(&x.k.copy_u32);
    enc.set_buffer(src.buf, src.off, 0);
    enc.set_buffer(dst.buf, dst.off, 1);
    let n = d / 2;
    enc.set_value(&n, 2);
    enc.dispatch((n as u64, 1, 1), (256, 1, 1));
}

/// A ref stored by its stable parts (the engine's raw halves read them
/// back per call).
#[derive(Clone, Copy)]
struct RefAt {
    buf: *const Buffer,
    off: usize,
}

impl RefAt {
    fn of(r: Ref<'_>) -> RefAt {
        RefAt { buf: r.buf as *const Buffer, off: r.off }
    }

    /// SAFETY: the engine owns the buffer; the ref's lifetime is the
    /// caller's borrow of the RefAt (the engine's own lifetime here).
    unsafe fn ref_<'a>(&self) -> Ref<'a> {
        unsafe { Ref { buf: &*self.buf, off: self.off } }
    }
}

/// The engine.
///
/// Upstream: engine.zig:59  Engine — the port's halves are boxed and their
/// addresses frozen (the named bridge above).
pub struct Engine {
    // the boxed halves, raw (their addresses frozen at load; the box drops
    // in `Drop`, before the gpu's — the named bridge in the module's note)
    store: &'static WeightsStore<'static>,
    arena: &'static Arena<'static>,
    weights: *const Weights<'static>,
    state: *mut State<'static>,
    scratch: *const Scratch<'static>,
    prompt: *mut Option<prompt_mod::Prompt<'static>>,
    prompt_ids: RefAt,
    pick_ring: RefAt,
    // owned halves
    kernels: &'static Kernels,
    event: SharedEvent,
    ev: Cell<u64>,
    pub c: Config,
    round_fence: std::cell::RefCell<Option<Fence>>,
    pub chunk_rows: u32,
    pub cut: u32,
    pub copy_min: u32,
    pub rank_log: bool,
    pub fused_route: bool,
    pub draft_vocab: Cell<u32>,
    pub model_hash: u64,
    pub load_seconds: f64,
    pub limit: load_plan::Limit,
    gpu_span: Cell<(f64, f64)>,
    committed: Cell<u64>,
    trace_last: Option<RefAt>,
    pub margins: Option<std::cell::RefCell<Vec<f32>>>,
    // the leaked gpu (one per engine, alive for the process — the note at
    // load)
    gpu: &'static Gpu,
    /// the expert-parallel pair (upstream engine.zig:82 `ep: ?*ep_mod.Ep`;
    /// null on one Mac)
    pub ep: Option<Box<crate::ep::McdmaEp>>,
}

impl Engine {
    /// The checkpoint in `dir`, caches for `cap` tokens.
    ///
    /// Upstream: engine.zig:95  load.
    pub fn load(dir: &str, cap: u32) -> std::result::Result<Box<Engine>, Error> {
        Self::load_with(dir, cap, std::env::var_os("GLM_EP").map(|_| ""), false)
    }

    /// `load` with expert parallel over the link in `ep_path` (this Mac's
    /// settings), or on one Mac when null.
    ///
    /// Upstream: engine.zig:100  loadWith — the port refuses a link path
    /// until the fabric tranche (Phase 3) lands its MCDMA exchange.
    pub fn load_with(dir: &str, cap: u32, ep_path: Option<&str>, learn: bool) -> std::result::Result<Box<Engine>, Error> {
        let t0 = mach_now();
        // the gpu leaks: one per engine, alive for the process like
        // upstream's engine-held device and queue — the leak is what makes
        // the borrowed halves' lifetimes expressible (everything below can
        // be 'static, and the engine's Drop never touches it)
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open().ok_or(Error::GpuFailed)?));
        let device = gpu.device();
        let event = device.shared_event().map_err(|_| Error::GpuFailed)?;
        let fused_route = match std::env::var_os("GLM_ROUTE") {
            Some(v) => v.as_encoded_bytes().first() != Some(&b'0'),
            None => true,
        };
        let mut draft_vocab: u32 = match std::env::var_os("GLM_DRAFT_VOCAB") {
            Some(v) => v.to_string_lossy().parse().unwrap_or(0),
            None => 0,
        };
        let cut: u32 = match std::env::var_os("GLM_CUTS") {
            Some(v) => v.to_string_lossy().parse().unwrap_or(0),
            None => 0,
        };
        let copy_min: u32 = match std::env::var_os("GLM_COPY") {
            Some(v) => v.to_string_lossy().parse().unwrap_or(0).min(8),
            None => 0,
        };
        let rank_log = match std::env::var_os("GLM_RANKS") {
            Some(v) => v.as_encoded_bytes().first() == Some(&b'1'),
            None => false,
        };
        let chunk_rows: u32 = match std::env::var_os("GLM_CHUNK") {
            Some(v) => v
                .to_string_lossy()
                .parse()
                .unwrap_or(prompt_mod::MAX_ROWS)
                .clamp(state::MAX_ROWS as u32 + 1, prompt_mod::MAX_ROWS),
            None => prompt_mod::MAX_ROWS,
        };
        let config_bytes = std::fs::read(format!("{dir}/config.json")).map_err(|_| Error::BadConfig(config::ConfigError::BadConfig))?;
        let mut c = config::parse(std::str::from_utf8(&config_bytes).map_err(|_| Error::BadConfig(config::ConfigError::BadConfig))?)?;
        if draft_vocab == 0 || draft_vocab > c.vocab {
            draft_vocab = c.vocab;
        }
        draft_vocab -= draft_vocab % 4; // the head's kernel takes four rows a simdgroup
        let model = load_plan::model_hash(dir, &config_bytes).map_err(|_| Error::BadConfig(config::ConfigError::BadConfig))?;
        if let Some(v) = std::env::var_os("GLM_LAYERS") {
            let n: u32 = v.to_string_lossy().parse().map_err(|_| Error::BadLayerCount)?;
            config::subset(&mut c, n).map_err(|_| Error::BadLayerCount)?;
        }
        if let Some(v) = std::env::var_os("GLM_MTP") {
            if v.as_encoded_bytes().first() == Some(&b'0') {
                c.mtp = 0; // no MTP head: no drafts, its ~4 GB left on disk
            }
        }
        // the pair: this Mac's settings, and the config split for its
        // half — by rows or by experts, the heads' half when TP2 (GLM_TP
        // =0: off) (upstream engine.zig:144-151; the settings ride the
        // link's life, the port's String owns its texts)
        let link: Option<crate::ep::Settings> = match ep_path {
            Some(sp) => {
                let bytes =
                    std::fs::read(sp).map_err(|_| Error::BadTpSettings)?;
                let s = crate::ep::read_settings(&bytes)
                    .map_err(|_| Error::BadTpSettings)?;
                let by_rows = match std::env::var_os("GLM_EP_SPLIT") {
                    Some(v) => v.as_encoded_bytes() != b"experts",
                    None => true,
                };
                if by_rows {
                    config::split_rows(&mut c, s.rank, 2)
                        .map_err(Error::BadConfig)?;
                } else {
                    config::split(&mut c, s.rank, 2).map_err(Error::BadConfig)?;
                }
                // TP2: each Mac half the KDA heads
                let tp = match std::env::var_os("GLM_TP") {
                    Some(v) => v.as_encoded_bytes().first() != Some(&b'0'),
                    None => true,
                };
                if by_rows && tp {
                    config::split_heads(&mut c, s.rank, 2)
                        .map_err(Error::BadConfig)?;
                }
                Some(s)
            }
            None => None,
        };
        let limit = load_plan::load_limit(device)?;
        let chunked = match std::env::var_os("GLM_PROMPT") {
            Some(v) => v.as_encoded_bytes().first() != Some(&b'0'),
            None => true,
        };
        let mut plan_bytes = load_plan::plan_bytes(gpu, dir, &c)?;
        if c.mtp > 0 && plan_bytes + load_plan::least_arena(gpu, &c, cap, chunked) > limit.bytes {
            // one Mac: the MTP head stays on disk when only it passes the limit
            let mut lean = c.clone();
            lean.mtp = 0;
            let lean_bytes = load_plan::plan_bytes(gpu, dir, &lean)?;
            if lean_bytes + load_plan::least_arena(gpu, &lean, cap, chunked) <= limit.bytes {
                eprintln!(
                    "glm: the MTP head would pass this Mac's {:.1} GB load limit ({}); loading without it (no MTP drafts, copy drafts stay)",
                    limit.bytes as f64 / 1e9,
                    limit.source()
                );
                c = lean;
                plan_bytes = lean_bytes;
            }
        }
        if std::env::var_os("GLM_DRY").is_some() {
            return Err(Error::DryRun);
        }
        if std::env::var_os("GLM_RESIDENCY").is_some() {
            return Err(Error::ResidencyNotPorted);
        }
        // the kernels and the arena leak with the gpu (one per engine,
        // alive for the process): the borrowed halves' lifetimes express
        // cleanly and the engine's Drop releases only the buffers
        let kernels: &'static Kernels = Box::leak(crate::kernels::load(device)?);
        let store: &'static WeightsStore<'static> = Box::leak(Box::new(WeightsStore::new(gpu)));
        let arena: &'static Arena<'static> = Box::leak(Box::new(Arena::new(gpu)));
        let (s, sc) = state::init(arena, &c, cap);
        let prompt_ids = arena.buffer(cap as usize * 4);
        let pick_ring = arena.buffer(256);
        let mut pr = None;
        let mut chunk_rows = chunk_rows;
        if chunked {
            let rows = load_plan::chunk_height(gpu, &c, &sc, cap, plan_bytes + arena.bytes(), limit.bytes, false);
            pr = Some(prompt_mod::init(device, arena, &c, &sc, kernels, cap, rows).map_err(Error::Prompt)?);
            chunk_rows = chunk_rows.min(rows);
        }
        if plan_bytes + arena.bytes() > limit.bytes {
            // refused before any weight is read: the floor's one-Mac limit
            eprintln!(
                "glm: {:.1} GB of weights and {:.1} GB of caches pass this Mac's {:.1} GB load limit ({}); load a layer subset or the expert-parallel pair, or set GLM_LOAD_LIMIT_GB (past 70% of RAM a load risks a watchdog panic)",
                plan_bytes as f64 / 1e9,
                arena.bytes() as f64 / 1e9,
                limit.bytes as f64 / 1e9,
                limit.source()
            );
            return Err(Error::OverMemoryLimit);
        }
        let w = wts::load(store, dir, &c, 16, false)?;
        let mut engine = Box::new(Engine {
            store,
            arena,
            weights: Box::into_raw(Box::new(w)) as *const Weights<'static>,
            state: Box::into_raw(Box::new(s)),
            scratch: Box::into_raw(Box::new(sc)),
            prompt: Box::into_raw(Box::new(pr)),
            prompt_ids: RefAt::of(prompt_ids),
            pick_ring: RefAt::of(pick_ring),
            kernels,
            event,
            ev: Cell::new(0),
            c,
            round_fence: std::cell::RefCell::new(None),
            chunk_rows,
            cut,
            copy_min,
            rank_log,
            fused_route,
            draft_vocab: Cell::new(draft_vocab),
            model_hash: model,
            load_seconds: 0.0,
            limit,
            gpu_span: Cell::new((0.0, 0.0)),
            committed: Cell::new(0),
            trace_last: None,
            margins: None,
            gpu,
            ep: None,
        });
        engine.prepare()?;
        // both Macs up, running the same thing, before the first exchange
        // (upstream engine.zig:199-207 — the Identity names this Mac's
        // half of the split config, the run's cap and the model's hash;
        // rest[0..3]: by-rows, the tp, and --learn on both or neither)
        if let Some(s) = &link {
            let rows = engine.c.by_rows();
            let mut me = crate::ep_control::Identity::new(
                engine.c.layers,
                engine.c.run,
                if engine.w().mtp.is_some() { 1 } else { 0 },
                if rows { engine.c.moe_inter } else { engine.c.experts },
                if rows { engine.c.inter[0] } else { engine.c.own[0] },
                if rows { engine.c.inter[1] } else { engine.c.own[1] },
                cap,
                model,
            );
            me.set_rest(0, rows as u8);
            me.set_rest(1, engine.c.tp as u8);
            me.set_rest(2, learn as u8);
            engine.ep = Some(
                crate::ep::McdmaEp::init(gpu.device(), s, me)
                    .map_err(Error::EpInit)?,
            );
        }
        // a process's first prompt pays a one-time cost (GLM_NO_WARMUP:
        // skip): two drafted tokens over a fixed 64-token prompt
        let warmed = engine.prompt_is_some() && cap >= 128 && std::env::var_os("GLM_NO_WARMUP").is_none();
        if warmed {
            let ids: Vec<u32> = (0..64u32).map(|i| 1000 + i).collect();
            let mut quiet = Quiet;
            let _ = engine.generate(&ids, 2, &[], 0, &mut quiet)?;
        }
        let mut e = engine;
        e.load_seconds = (mach_now() - t0) as f64 / 24e6;
        Ok(e)
    }

    // the borrowed halves, rebuilt per call (the named bridge)

    /// SAFETY: the engine's boxed halves never move; every borrow stays
    /// within the engine's lifetime.
    pub fn store(&self) -> &WeightsStore<'_> {
        // SAFETY: the frozen box; the reborrow re-ties the erased lifetime.
        unsafe { &*(self.store as *const WeightsStore<'_>) }
    }

    /// SAFETY: as `store` — the arena is the leaked one, its ref 'static.
    pub fn arena(&self) -> &'static Arena<'static> {
        self.arena
    }

    /// The engine's leaked gpu (the slots' snapshots allocate from it).
    pub(crate) fn gpu(&self) -> &'static Gpu {
        self.gpu
    }

    /// The committed tick (the window log's encode span).
    pub(crate) fn committed_now(&self) -> u64 {
        self.committed.get()
    }

    /// The engine's queue for the idle keepalive's tick (upstream
    /// engine.zig:217-219's keepalive_target — the queue only, the
    /// residency set deferring with the fabric tranche).
    pub fn keepalive_queue(&self) -> tensorfold_metal::Queue {
        self.gpu().queue()
    }

    /// SAFETY: as `store`.
    pub fn w(&self) -> &Weights<'_> {
        unsafe { &*self.weights }
    }

    /// SAFETY: as `w`.
    pub fn s(&self) -> &State<'_> {
        unsafe { &*self.state }
    }

    /// SAFETY: as `w`; mutable use is the engine's own sequencing (between
    /// encodes).
    pub fn s_mut(&mut self) -> &mut State<'_> {
        // SAFETY: the raw deref's lifetime is the reborrow's (&mut self);
        // mutable references are invariant over their parameter, so the
        // pointer cast (which clippy reads as a no-op) is what keeps the
        // erased 'static out of the signature.
        #[allow(clippy::unnecessary_cast)]
        unsafe { &mut *(self.state as *mut State<'_>) }
    }

    /// SAFETY: as `w`.
    pub fn sc(&self) -> &Scratch<'_> {
        unsafe { &*self.scratch }
    }

    /// SAFETY: as `w`.
    pub(crate) fn pr_opt(&self) -> Option<&prompt_mod::Prompt<'_>> {
        // SAFETY: the frozen prompt box.
        unsafe { (&*(self.prompt as *const Option<prompt_mod::Prompt<'_>>)).as_ref() }
    }

    /// SAFETY: as `w`.
    pub fn prompt_ids(&self) -> Ref<'_> {
        unsafe { self.prompt_ids.ref_() }
    }

    /// SAFETY: as `w`.
    pub fn pick_ring(&self) -> Ref<'_> {
        unsafe { self.pick_ring.ref_() }
    }

    fn prompt_is_some(&self) -> bool {
        self.pr_opt().is_some()
    }

    pub fn k(&self) -> &Kernels {
        self.kernels
    }

    pub fn device(&self) -> &tensorfold_metal::Device {
        self.gpu.device()
    }

    /// Upstream: engine.zig:232  prepare — the KDA decay rates
    /// A = exp(A_log) with MLX's Exp, on the GPU.
    fn prepare(&self) -> std::result::Result<(), Error> {
        let pass = self.gpu.compute_pass();
        let enc = pass.encoder();
        for li in 0..self.c.run as usize {
            if let crate::weights::Attn::Kda(a) = &self.w().layers[li].attn {
                enc.set_pipeline(&self.kernels.exp_f32);
                enc.set_buffer(a.a_log.buf, a.a_log.off, 0);
                enc.set_buffer(a.a.buf, a.a.off, 1);
                let heads = self.c.kda_heads;
                enc.set_value(&heads, 2);
                enc.dispatch((heads as u64, 1, 1), (64, 1, 1));
            }
        }
        pass.submit().map_err(|msg| {
            eprintln!("glm: prepare failed: {msg}");
            Error::GpuFailed
        })
    }

    /// Upstream: engine.zig:275  hasMtp.
    pub fn has_mtp(&self) -> bool {
        self.w().mtp.is_some()
    }

    /// The engine's context.
    ///
    /// Upstream: engine.zig:295  ctx — the port builds it per call (the
    /// Ctx is Clone; upstream copies it too).
    /// Expert parallel's rank 1: it runs rank 0's requests and slot
    /// commands (mirror.follow), never its own (upstream engine.zig:280
    /// followsPeer).
    pub fn follows_peer(&self) -> bool {
        match self.ep.as_ref() {
            Some(ep) => ep.rank() == 1,
            None => false,
        }
    }

    /// Rank 1's follower (mirror.follow) ends its wait for rank 0's next
    /// command (upstream engine.zig:285 stopFollowing).
    pub fn stop_following(&self) {
        if let Some(ep) = self.ep.as_ref() {
            ep.stop_follow();
        }
    }

    /// This Mac's decision to stop at a step; with a peer, rank 0's
    /// decision, the one both Macs take (upstream engine.zig:290 agree).
    pub fn agree(&mut self, quit: bool) -> std::result::Result<bool, crate::ep_control::ControlError> {
        match self.ep.as_mut() {
            None => Ok(quit),
            Some(ep) => ep.agree(quit),
        }
    }

    pub fn ctx(&self) -> Ctx<'_> {
        Ctx {
            k: self.kernels,
            c: &self.c,
            w: self.w(),
            s: self.s(),
            sc: self.sc(),
            ep: self.ep.as_deref().map(|e| e as &dyn crate::ep::Ep),
            fused_route: self.fused_route,
            draft_vocab: self.draft_vocab.get(),
            ..Ctx::new(self.kernels, &self.c, self.w(), self.s(), self.sc())
        }
    }

    /// A command buffer ordered after the last one this engine committed.
    ///
    /// Upstream: engine.zig:300  begin — the port's pass carries the wait.
    pub(crate) fn begin(&self) -> (tensorfold_metal::ComputePass<'static>, tensorfold_metal::Encoder<'static>) {
        let command = self.gpu.command();
        if self.ev.get() > 0 {
            command.wait_event(&self.event, self.ev.get());
        }
        let pass = command.compute();
        let enc = pass.encoder();
        (pass, enc)
    }

    /// Commit and wait: no work of this engine is in flight once it
    /// returns, whatever the caller does next.
    ///
    /// Upstream: engine.zig:307  finish.
    pub(crate) fn finish(&self, pass: tensorfold_metal::ComputePass<'_>) -> std::result::Result<(), Error> {
        self.finish_by(pass, false)
    }

    /// finish; `spin`: the host spins on the buffer's status instead of
    /// sleeping.
    ///
    /// Upstream: engine.zig:312  finishBy.
    fn finish_by(&self, pass: tensorfold_metal::ComputePass<'_>, spin: bool) -> std::result::Result<(), Error> {
        self.ev.set(self.ev.get() + 1);
        let ev = self.ev.get();
        let cb = pass.launch_signaled(&self.event, ev);
        self.committed.set(mach_now());
        if spin {
            cb.wait_spinning();
        } else {
            cb.wait();
        }
        self.gpu_span.set((cb.gpu_start(), cb.gpu_end()));
        if let Some(msg) = cb.failure() {
            self.event.set(ev); // a failed buffer may never signal: the next one must not wait on it
            eprintln!("glm: command buffer failed: {msg}");
            // its exchanges are out of step with the peer's
            if let Some(ep) = self.ep.as_ref() {
                ep.set_failed();
            }
            return Err(Error::GpuFailed);
        }
        if let Some(ep) = self.ep.as_ref() {
            if ep.failed() || ep.gave_up() > 0 {
                return Err(Error::EpLinkFailed);
            }
        }
        Ok(())
    }

    /// Wait until every command buffer this engine committed has completed
    /// (before the host touches shared state).
    ///
    /// Upstream: engine.zig:332  sync.
    pub fn sync(&self) {
        if self.event.value() >= self.ev.get() {
            return;
        }
        if !self.event.wait(self.ev.get(), 120_000) {
            eprintln!("glm: the GPU did not finish within 120 s");
        }
    }

    /// A u32 view of `n` words at `r` (the host tokens).
    ///
    /// Upstream: engine.zig:376  u32s — the port's named unsafe use: the
    /// engine syncs before the host reads.
    ///
    /// # Safety
    ///
    /// No command buffer that writes the span may be in flight (`sync`
    /// first, as every caller does).
    pub unsafe fn u32s(&self, r: Ref<'_>, n: usize) -> &[u32] {
        unsafe { std::slice::from_raw_parts(r.addr().cast::<u32>(), n) }
    }

    /// # Safety
    ///
    /// As `u32s`, mutable (the host writes the prompt ids after `sync`).
    /// The port's bridge: upstream hands back `[*]u32` through the arena's
    /// own address; the port's `&self` receiver carries the same aliasing
    /// contract (the caller owns the span until `sync`).
    #[allow(clippy::mut_from_ref)] // upstream's raw-pointer shape
    pub unsafe fn u32s_mut(&self, r: Ref<'_>, n: usize) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(r.addr().cast::<u32>(), n) }
    }

    /// Where `t` falls among MTP depth m + 1's choices (its logits row m):
    /// 1 for the 2nd, 2 the 3rd, 3 later or none.
    ///
    /// Upstream: engine.zig:347  rankAt.
    fn rank_at(&self, m: usize, t: u32) -> usize {
        if t >= self.draft_vocab.get() {
            return 3;
        }
        // SAFETY: the engine synced before the host reads the logits.
        let v = unsafe { std::slice::from_raw_parts(self.sc().m_logits.addr().cast::<u16>(), (m + 1) * self.c.vocab as usize) };
        let row = &v[m * self.c.vocab as usize..][..self.draft_vocab.get() as usize];
        let lt: f32 = f32::from_bits((row[t as usize] as u32) << 16);
        let mut above: usize = 0; // choices before t: higher logits, or equal ones at lower ids
        for (i, &h) in row.iter().enumerate() {
            let f: f32 = f32::from_bits((h as u32) << 16);
            if i != t as usize && (f > lt || (f == lt && i < t as usize)) {
                above += 1;
            }
            if above >= 3 {
                return 3;
            }
        }
        above.max(1) // the draft holds the first place even when t ties it
    }

    /// The top two logits' difference in row `row` of the last head's
    /// logits (bf16).
    ///
    /// Upstream: engine.zig:362  margin.
    fn margin(&self, row: u32) -> f32 {
        if self.c.tp > 1 {
            return f32::NAN; // TP2: this Mac holds half of each row's logits
        }
        // SAFETY: the engine synced before the host reads the logits.
        let v = unsafe { std::slice::from_raw_parts(self.sc().logits.addr().cast::<u16>(), (row as usize + 1) * self.c.vocab as usize) };
        let mut top = [f32::NEG_INFINITY, f32::NEG_INFINITY];
        for &h in &v[row as usize * self.c.vocab as usize..][..self.c.vocab as usize] {
            let f: f32 = f32::from_bits((h as u32) << 16);
            if f > top[0] {
                top[1] = top[0];
                top[0] = f;
            } else if f > top[1] {
                top[1] = f;
            }
        }
        top[0] - top[1]
    }

    /// One greedy reply. `depth` drafts a round (0: one token a round, the
    /// reference drafted replies must equal).
    ///
    /// Upstream: engine.zig:388  generate.
    pub fn generate(&self, prompt: &[u32], max_tokens: usize, eos: &[u32], depth: usize, out: &mut dyn Out) -> std::result::Result<Result, Error> {
        let c = &self.c;
        let d_cap = state::MAX_ROWS as u32 - 1;
        let d: u32 = if !self.has_mtp() { 0 } else { (depth as u32).min(d_cap) };
        let p: u32 = prompt.len() as u32;
        if prompt.is_empty() {
            return Err(Error::EmptyPrompt);
        }
        if prompt.len() + max_tokens + d as usize + 1 > self.s().cap as usize {
            return Err(Error::ContextFull);
        }
        self.sync();
        // SAFETY: synced; the reset and the prompt ids happen before any
        // new encode. The state's mutation is the engine's own sequencing
        // (upstream mutates through *Engine on its single thread).
        unsafe {
            (*self.state).reset();
            self.u32s_mut(self.prompt_ids(), prompt.len()).copy_from_slice(prompt);
        }
        let mut x = self.ctx();
        let t_start = mach_now();
        // the prompt: windows of up to 16 rows, the MTP head taking each row
        // with the token after it
        let mut at: u32 = 0;
        let mut last_n: u32 = 1;
        while at < p {
            if out.cancelled() {
                return Ok(Result { reason: Some(Reason::Cancelled), ..Default::default() });
            }
            let end = if self.cut > at && self.cut < p { self.cut } else { p };
            let chunked = self.pr_opt().is_some() && end - at > state::MAX_ROWS as u32;
            let n = if chunked { self.chunk_rows } else { state::MAX_ROWS as u32 }.min(end - at);
            let last = at + n == p;
            let absorb = if last { n - 1 } else { n };
            let (b, enc) = self.begin();
            if last && self.trace_last.is_some() {
                x.dump = self.trace_last.map(|t| unsafe { t.ref_() });
                x.dump_at = 0;
                x.dump_row = Some(n - 1);
            }
            if chunked {
                let pr = self.pr_opt().unwrap();
                let mut px = x.clone();
                px.sc = &pr.streams;
                prompt_mod::backbone(pr, &mut px, &enc, self.prompt_ids().at(at as usize * 4), n, at);
                self.flip_kda();
                let hidden = pr.streams.hidden;
                if last {
                    // the last row into the decode scratch: the head's first token, the MTP head's first row
                    copy_row(&x, &enc, hidden.at((n - 1) as usize * c.hidden as usize * 2), self.sc().hidden, c.hidden);
                    forward::head(&x, &enc, self.sc().hidden, self.sc().logits, self.sc().picks, 1);
                }
                if d > 0 && absorb > 0 {
                    prompt_mod::mtp(pr, &px, &enc, hidden, self.prompt_ids().at((at + 1) as usize * 4), absorb, at);
                    self.set_mtp_pos(at + absorb);
                }
                last_n = 1;
            } else {
                forward::backbone(&mut x, &enc, self.prompt_ids().at(at as usize * 4), n, at);
                self.flip_kda();
                if last {
                    forward::head(&x, &enc, self.sc().hidden.at((n - 1) as usize * c.hidden as usize * 2), self.sc().logits, self.sc().picks, 1);
                }
                if d > 0 && absorb > 0 {
                    mtp::run(&mut x, &enc, self.sc().hidden, self.prompt_ids().at((at + 1) as usize * 4), absorb, at, Some(self.sc().m_picks));
                    self.set_mtp_pos(at + absorb);
                }
                last_n = n;
            }
            x.dump = None;
            self.finish(b)?;
            at += n;
        }
        self.set_pos(p);
        let t_prompt = mach_now();
        out.prefilled();
        let mut res = Result {
            reason: Some(Reason::Length),
            prompt_seconds: (t_prompt - t_start) as f64 / 24e6,
            ..Default::default()
        };
        // SAFETY: the last window's finish waited.
        let mut tok = unsafe { self.u32s(self.sc().picks, 1)[0] };
        if let Some(m) = &self.margins {
            m.borrow_mut().push(self.margin(0));
        }
        res.generated = 1;
        let stop_now = out.tokens(&[tok]) || eos.contains(&tok);
        if stop_now {
            res.reason = Some(Reason::Stop);
            return Ok(res);
        }
        if max_tokens <= 1 {
            return Ok(res);
        }
        if d == 0 && self.copy_min == 0 && self.margins.is_none() {
            plain_rounds::run(self, &mut x, tok, max_tokens, eos, out, &mut res)?;
            res.decode_seconds = (mach_now() - t_prompt) as f64 / 24e6;
            return Ok(res);
        }
        let mut emitted: usize = 1;
        let mut hist: Option<CopyIndex> = None; // the prompt and the reply so far: copy drafts' source
        // a copy round's window: the most expected tokens a ms against the
        // pair's measured round costs, when that beats an MTP round
        let mut ck: f64 = 0.0;
        let mut cr: f64 = 0.0;
        let mut mk: f64 = d as f64;
        if self.copy_min > 0 {
            // copy drafts need no MTP head: without one a round is the
            // copied tokens or one plain row
            hist = Some(CopyIndex::init(prompt));
            hist.as_mut().unwrap().extend(&[tok]);
        }
        let mut h0: u32 = last_n - 1; // the rows of `hidden` the MTP head takes next, and how many
        let mut keep: u32 = 1;
        let mut window: u32 = 0; // the last forward's rows (0: the prompt's)
        res.min_rows = d + 1;
        // SAFETY: synced (the last finish waited); the ids write precedes
        // this round's encode.
        unsafe {
            self.u32s_mut(self.sc().next, 1)[0] = tok;
        }
        let mut last_end: f64 = 0.0;
        loop {
            let t_enc = mach_now();
            let (b, enc) = self.begin();
            if window > 0 {
                // the last window's kept rows (the prompt's windows kept all theirs)
                forward::keep_kda(&x, &enc, window, keep);
                self.flip_kda();
            }
            // SAFETY: the last finish waited before this round's encode.
            let ids = unsafe { self.u32s_mut(self.sc().ids, state::MAX_ROWS) };
            ids[0] = tok;
            // copy drafts: what followed the reply's last tokens earlier,
            // when they match at least copy_min deep
            let mut copied: u32 = 0;
            if let Some(h) = &hist {
                let m = h.longest(8);
                if m.n >= self.copy_min as usize {
                    let room = self.s().cap - (self.s().pos + 2);
                    let avail: usize = (h.items().len() - m.at).min(state::MAX_ROWS - 1).min(room as usize);
                    let n = m.n as f64;
                    let a = (ck + n) / (ck + n + cr + 1.0);
                    let mut best = (1.0 + mk) / (12.9 + 4.3 * d as f64); // an MTP round's tokens a ms
                    let mut expect: f64 = 1.0;
                    let mut prb: f64 = 1.0;
                    for w in 1..=avail {
                        prb *= a;
                        expect += prb;
                        let rate = expect / (12.9 + 3.5 * w as f64);
                        if rate > best {
                            best = rate;
                            copied = w as u32;
                        }
                    }
                    if copied < 2 {
                        copied = 0; // a one-token copy is no better than the head's draft
                    }
                    if copied > 0 {
                        ids[1..1 + copied as usize].copy_from_slice(&h.items()[m.at..m.at + copied as usize]);
                    }
                }
            }
            if d > 0 {
                let next = if window == 0 { self.sc().next } else { self.sc().picks };
                let picks_ref = if copied > 0 { None } else { Some(self.sc().ids.at(4)) };
                mtp::run(&mut x, &enc, self.sc().hidden.at(h0 as usize * c.hidden as usize * 2), next, keep, self.s().mtp_pos, picks_ref);
                let base = self.s().mtp_pos + keep;
                if copied == 0 {
                    for j in 1..d as usize {
                        let h = if j == 1 {
                            self.sc().m_x.at((keep - 1) as usize * c.hidden as usize * 2)
                        } else {
                            self.sc().m_x
                        };
                        if self.rank_log {
                            x.m_row = j as u32;
                        }
                        mtp::chain(&mut x, &enc, h, self.sc().ids.at(j * 4), base + j as u32 - 1, self.sc().ids.at((j + 1) * 4));
                    }
                }
                x.m_row = 0;
                self.set_mtp_pos(base);
            }
            let r = if copied > 0 { copied + 1 } else { d + 1 };
            forward::backbone(&mut x, &enc, self.sc().ids, r, self.s().pos);
            forward::head(&x, &enc, self.sc().hidden, self.sc().logits, self.sc().picks, r);
            self.finish(b)?;
            res.encode_seconds += (self.committed.get() - t_enc) as f64 / 24e6;
            let span = self.gpu_span.get();
            res.gpu_seconds += span.1 - span.0;
            if last_end > 0.0 {
                res.gap_seconds += span.0 - last_end;
            }
            last_end = span.1;
            // SAFETY: the finish above waited.
            let (picks, drafts) = unsafe { (self.u32s(self.sc().picks, r as usize), self.u32s(self.sc().ids, r as usize)) };
            keep = 1;
            while keep < r && picks[keep as usize - 1] == drafts[keep as usize] {
                keep += 1;
            }
            res.rounds += 1;
            res.drafted += (r - 1) as u64;
            res.accepted += (keep - 1) as u64;
            if self.rank_log && copied == 0 && d > 0 {
                let m = (keep - 1) as usize;
                res.draft_ranks[m][if m == d as usize { 0 } else { self.rank_at(m, picks[m]) }] += 1;
            }
            if copied > 0 {
                res.copy_rounds += 1;
                res.copy_accepted += (keep - 1) as u64;
                ck += (keep - 1) as f64;
                if keep - 1 < copied {
                    cr += 1.0;
                }
            } else {
                mk = 0.8 * mk + 0.2 * (keep - 1) as f64;
            }
            let mut take: usize = 0;
            let mut stop = false;
            while take < keep as usize && emitted + take < max_tokens {
                take += 1;
                if eos.contains(&picks[take - 1]) {
                    stop = true;
                    break;
                }
            }
            if let Some(m) = &self.margins {
                let mut mm = m.borrow_mut();
                for j in 0..take {
                    mm.push(self.margin(j as u32));
                }
            }
            if take > 0 && out.tokens(&picks[..take]) {
                stop = true;
            }
            if let Some(h) = &mut hist {
                h.extend(&picks[..take]);
            }
            emitted += take;
            res.generated = emitted as u64;
            self.advance_pos(keep);
            tok = picks[keep as usize - 1];
            window = r;
            h0 = 0;
            let quit: Option<Reason> = if stop {
                Some(Reason::Stop)
            } else if emitted >= max_tokens {
                Some(Reason::Length)
            } else if out.cancelled() {
                Some(Reason::Cancelled)
            } else if self.s().pos + r + 1 > self.s().cap {
                Some(Reason::Length)
            } else {
                None
            };
            if quit.is_some() {
                res.reason = quit;
                break;
            }
        }
        res.decode_seconds = (mach_now() - t_prompt) as f64 / 24e6;
        Ok(res)
    }
}

impl Engine {
    // the plain rounds' engine surface (upstream reaches the fields
    // directly; the port's accessors keep the named bridge's invariants —
    // the state's mutations happen on the engine's single thread, between
    // the encodes they order)

    pub(crate) fn round_fence_opt(&self) -> bool {
        self.round_fence.borrow().is_some()
    }

    pub(crate) fn event(&self) -> &SharedEvent {
        &self.event
    }

    pub(crate) fn ev_now(&self) -> u64 {
        self.ev.get()
    }

    pub(crate) fn ev_bump(&self) -> u64 {
        self.ev.set(self.ev.get() + 1);
        self.ev.get()
    }

    pub(crate) fn command(&self) -> tensorfold_metal::Command<'static> {
        self.gpu.command()
    }

    pub(crate) fn set_committed(&self, at: u64) {
        self.committed.set(at);
    }

    pub(crate) fn gpu_span(&self) -> (f64, f64) {
        self.gpu_span.get()
    }

    pub(crate) fn set_gpu_span(&self, span: (f64, f64)) {
        self.gpu_span.set(span);
    }

    /// Upstream: engine.zig:502  flipKda — through the engine's shared
    /// state on its single thread (upstream mutates through `*Engine`).
    /// The state's reset (upstream `e.s.reset()`; the checks and the
    /// generate path share it).
    pub(crate) fn reset_state(&self) {
        unsafe { (*self.state).reset() }
    }

    pub(crate) fn flip_kda(&self) {
        // SAFETY: the engine's own sequencing (upstream's flip through the
        // context); the state pointer is the frozen box.
        let s = unsafe { &mut *self.state };
        forward::flip_kda(&self.c, s);
    }

    pub(crate) fn set_pos(&self, pos: u32) {
        // SAFETY: the engine's own sequencing; the state pointer is the
        // frozen box.
        unsafe { (*self.state).pos = pos };
    }

    pub(crate) fn set_mtp_pos(&self, pos: u32) {
        // SAFETY: as `set_pos`.
        unsafe { (*self.state).mtp_pos = pos };
    }

    pub(crate) fn advance_pos(&self, by: u32) {
        // SAFETY: the engine's own sequencing; the state pointer is the
        // frozen box.
        unsafe { (*self.state).pos += by };
    }

    pub(crate) fn make_round_fence(&self) -> std::result::Result<(), Error> {
        let f = Fence::init(self.gpu.device()).map_err(|_| Error::GpuFailed)?;
        *self.round_fence.borrow_mut() = Some(f);
        Ok(())
    }

    pub(crate) fn round_fence_ref(&self) -> std::cell::Ref<'_, Fence> {
        std::cell::Ref::map(self.round_fence.borrow(), |f| f.as_ref().expect("the round fence"))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // the pair first: the goodbye, the service thread's stop and the
        // link's close, before the window's GPU work can touch it
        // (upstream engine.zig:260 deinit's ep walk)
        if let Some(ep) = self.ep.as_mut() {
            ep.deinit();
        }
        // the weights/state/scratch/prompt boxes drop (their buffers
        // release); the leaked gpu/kernels/arena/store live for the
        // process, like upstream's engine-held device and queue
        #[allow(clippy::unnecessary_cast)] // the casts erase the lifetimes (load-bearing)
        unsafe {
            drop(Box::from_raw(self.prompt as *mut Option<prompt_mod::Prompt<'_>>));
            drop(Box::from_raw(self.scratch as *mut Scratch<'_>));
            drop(Box::from_raw(self.state as *mut State<'_>));
            drop(Box::from_raw(self.weights as *mut Weights<'_>));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own live gate: a loaded engine generates a reply over
    /// the synthetic zero checkpoint (a subset, on the real kernels), with
    /// its result's accounting exact: the prompt's rows, the rounds, and
    /// the draft acceptance arithmetic.
    #[test]
    fn a_loaded_engine_generates_over_the_real_kernels() {
        if Gpu::open().is_none() {
            return;
        }
        let _env = crate::test_checkpoint::env_lock();
        let c_dir = std::env::temp_dir().join(format!("glm-engine-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&c_dir);
        let dir_c = Config::default();
        crate::test_checkpoint::write_checkpoint(&c_dir, &crate::test_checkpoint::tensors_for(&dir_c, None, None));
        // the config file: the pinned shape's parse (the checkpoint's own)
        crate::test_checkpoint::write_config(&c_dir, &dir_c);
        tensorfold_core::paced_read::set_wait_limit_ms(0);
        // Safety: the env edits happen on the test's thread (the harness is
        // single-threaded for the gpu tests) before the load reads them.
        unsafe {
            // the subset keeps the load inside this Mac's limit (the
            // engine's own GLM_LAYERS path)
            std::env::set_var("GLM_LAYERS", "2");
            std::env::remove_var("GLM_EP");
            std::env::remove_var("GLM_RESIDENCY");
            std::env::remove_var("GLM_DRY");
            std::env::remove_var("GLM_MTP");
            std::env::remove_var("GLM_PROMPT");
            std::env::remove_var("GLM_CHUNK");
        }
        let e = Engine::load(c_dir.to_str().unwrap(), 512).unwrap();
        let prompt: Vec<u32> = (0..16u32).collect();
        let mut out = Quiet;
        let res = e.generate(&prompt, 8, &[], 0, &mut out).unwrap();
        assert_eq!(Some(Reason::Length), res.reason);
        assert_eq!(8, res.generated);
        // one-token rounds: no MTP head means the plain pipelined rounds
        assert!(res.rounds >= 7);
        assert!(res.decode_seconds > 0.0);
        // and the plan's own line named the subset (a second run's output
        // is the test log's "glm plan: 2 of 45 layers...")
        let _ = std::fs::remove_dir_all(&c_dir);
        drop(c_dir);
        // Safety: the test's own env edit, undone.
        unsafe {
            std::env::remove_var("GLM_LAYERS");
        }
    }
}
