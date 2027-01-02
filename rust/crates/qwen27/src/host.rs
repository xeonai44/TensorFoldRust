//! Qwen's state and GPU completion callbacks behind the shared native
//! serial host.
//!
//! Port of `zig/src/native/qwen27_host.zig` (200 lines) — the qwen27 host
//! glue: the runner's serial walks, the drafter's takeover, and the
//! prompt-cache snapshots over the family's snapshot pool. macOS-gated.

#![cfg(target_os = "macos")]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tensorfold_engine::Id;
use tensorfold_engine::engine::Info;
use tensorfold_engine::engine::Status;
use tensorfold_engine::event::Stats;
use tensorfold_engine::request::Request;
use tensorfold_engine::sampling::Sampling;
use tensorfold_lanes::serial_host::{self, Driver};

use crate::decode_round::Runner;
use crate::dflash::draft::Draft;
use crate::dflash::runtime_model::Model as DraftModel;
use crate::model::Model;
use crate::session::Session;

/// Why a host refused (upstream qwen27_host.zig's error set over the
/// walks').
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TargetBinding,
    ContextFull,
    DraftNotAttached,
    BadDraftOptions,
    RoundNotReady,
    HostBusy,
    DraftAlreadyAttached,
    CacheOverCap,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::TargetBinding => "the host does not bind this model",
            Error::ContextFull => "the context does not fit the model",
            Error::DraftNotAttached => "no drafter is attached",
            Error::BadDraftOptions => "the draft's options are wrong",
            Error::RoundNotReady => "the runner is not ready for this round",
            Error::HostBusy => "the serialized host is busy",
            Error::DraftAlreadyAttached => "a drafter is already attached",
            Error::CacheOverCap => "the prompt cache budget would pass the memory cap",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The state's snapshots over the family's snapshot pool (upstream
/// qwen27_host.zig:95  Snaps — the prompt cache's save/restore arm). The
/// raw pointers share the driver's contract (one worker).
unsafe impl Send for Snaps {}
unsafe impl Sync for Snaps {}

pub struct Snaps {
    pub runner: *mut Runner,
    pub draft: Option<*mut DraftModel>,
}

impl tensorfold_lanes::prompt_cache::Snapshots for Snaps {
    fn bytes(&self, at: u32) -> u64 {
        let r = unsafe { &*self.runner };
        let d = self.draft.map(|p| unsafe { &*p });
        crate::snapshot::bytes(r, d, at) as u64
    }

    fn save(
        &mut self,
        _owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<tensorfold_lanes::prompt_cache::Saved, tensorfold_lanes::prompt_cache::StoreError>
    {
        let r = unsafe { &mut *self.runner };
        let d = self.draft.map(|p| unsafe { &mut *p });
        let st = r
            .save(d, at)
            .map_err(|_| tensorfold_lanes::prompt_cache::StoreError::NotAtMark)?;
        Ok(Box::new(st))
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        saved: &tensorfold_lanes::prompt_cache::Saved,
    ) -> Result<(), tensorfold_lanes::prompt_cache::StoreError> {
        let r = unsafe { &mut *self.runner };
        let st = saved
            .downcast_ref::<crate::snapshot::State>()
            .ok_or(tensorfold_lanes::prompt_cache::StoreError::CopyFailed)?;
        let d = self.draft.map(|p| unsafe { &mut *p });
        r.restore(d, st)
            .map_err(|_| tensorfold_lanes::prompt_cache::StoreError::CopyFailed)
    }

    fn drop_saved(&mut self, saved: tensorfold_lanes::prompt_cache::Saved) {
        // the State drops with the box (the buffer's own release)
        drop(saved);
    }

    fn saved_ptr(_saved: &tensorfold_lanes::prompt_cache::Saved) -> *mut core::ffi::c_void {
        std::ptr::null_mut() // the port's restore takes the downcast, not the pointer
    }
}

/// The qwen27 driver over the runner and the drafter (upstream
/// qwen27_host.zig:14  Host's callback arms). The raw pointers ride the
/// port's bridge: the serialized host owns the worker thread and its
/// callbacks run serialized, exactly upstream's single-worker contract.
#[allow(non_snake_case)]
unsafe impl Send for Qwen27Driver {}

pub struct Qwen27Driver {
    runner: *mut Runner,
    draft: Option<*mut Draft>,
    capacity: u32,
}

impl Qwen27Driver {
    /// The host's attach (upstream qwen27_host.zig:172  attach): the
    /// runner's single stream at the context's capacity.
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's pointer signatures
    pub fn attach(runner: *mut Runner, context: u32) -> Result<Qwen27Driver, Error> {
        let r = unsafe { &*runner };
        let max_position = r.max_position_limit();
        let capacity = if context == 0 {
            max_position.min(32768)
        } else {
            context
        };
        if capacity == 0 || capacity > max_position {
            return Err(Error::ContextFull);
        }
        Ok(Qwen27Driver {
            runner,
            draft: None,
            capacity,
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The drafter's attach (upstream qwen27_host.zig:186  attachDraft).
    pub fn attach_draft(&mut self, draft: *mut Draft) -> Result<(), Error> {
        if self.draft.is_some() {
            return Err(Error::DraftAlreadyAttached);
        }
        self.draft = Some(draft);
        Ok(())
    }

    /// The session over the runner (the port's raw-pointer bridge; the
    /// walk runs under the serialized host's lock).
    fn session(&self) -> Session<'static> {
        Session {
            runner: unsafe { &mut *self.runner },
            reference_tree: false,
        }
    }
}

impl Driver for Qwen27Driver {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn info(&self) -> Info {
        Info {
            name: "qwen27".into(),
            lanes: 1,
            context_window: self.capacity,
            prefill_step: 128,
            ..Info::default()
        }
    }

    fn reset(&mut self) -> Result<(), String> {
        match self.draft {
            Some(d) => unsafe { &mut *d }.reset().map_err(|e| e.to_string()),
            None => unsafe { &mut *self.runner }
                .reset(0)
                .map_err(|e| e.to_string()),
        }
    }

    fn prompt_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), String> {
        match self.draft {
            Some(d) => unsafe { &mut *d }
                .prompt_chunk(ids, last)
                .map_err(|e| e.to_string()),
            None => self
                .session()
                .prompt_chunk(ids, last)
                .map_err(|e| e.to_string()),
        }
    }

    fn decode_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), String> {
        match self.draft {
            Some(d) => unsafe { &mut *d }
                .decode_chunk(ids, last)
                .map_err(|e| e.to_string()),
            None => self
                .session()
                .decode_chunk(ids, last)
                .map_err(|e| e.to_string()),
        }
    }

    fn draw(&mut self, sampling: Option<Sampling>) -> Result<u32, String> {
        let r = unsafe { &*self.runner };
        let state = r.state();
        if state.0 || state.1 || r.offset(0) == 0 {
            return Err("RoundNotReady".into());
        }
        if let Some(s) = sampling {
            let (vocab, buffer) = r.logits();
            let words: Vec<f64> = buffer.bytes()[r.offset(0) as usize * vocab * 2..][..vocab * 2]
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64)
                .collect();
            let ids: Vec<u64> = (0..vocab as u64).collect();
            return tensorfold_engine::sampling::choose(&words, &ids, r.offset(0) as u64, s)
                .map(|t| t as u32)
                .map_err(|e| e.to_string());
        }
        self.session().greedy().map_err(|e| e.to_string())
    }

    fn advance(&mut self, token: u32) -> Result<(), String> {
        match self.draft {
            Some(d) => unsafe { &mut *d }.advance(token).map_err(|e| e.to_string()),
            None => self.session().step(token).map_err(|e| e.to_string()),
        }
    }

    fn has_drafts(&self) -> bool {
        self.draft.is_some()
    }

    fn draft_batch(
        &mut self,
        remaining: u32,
        eos: &[u32],
    ) -> Result<Option<serial_host::Batch>, String> {
        let Some(d) = self.draft else {
            return Err("DraftNotAttached".into());
        };
        unsafe { &mut *d }
            .batch(remaining, eos)
            .map(|b| {
                Some(serial_host::Batch {
                    tokens: b.tokens,
                    stats: Stats {
                        rounds: b.rounds as u64,
                        drafted: b.drafted as u64,
                        accepted: b.accepted as u64,
                        min_rows: b.min_rows,
                        ..Stats::default()
                    },
                })
            })
            .map_err(|e| e.to_string())
    }

    fn draft_begin(
        &mut self,
        _prompt: &[u32],
        _max_tokens: u32,
        _eos: &[u32],
    ) -> Result<(), String> {
        Ok(())
    }

    fn fed(&mut self) -> Option<u64> {
        Some(unsafe { &*self.runner }.offset(0) as u64)
    }
}

/// `--prompt-cache-gib` and its override for the Qwen27 direct host
/// (upstream `qwen27_served.zig:44-45  Options.cache_gib` /
/// `cache_over_cap`), plus the host accounting inputs
/// (`qwen27_served.zig:248-251`, `:499-510`) the direct host's room/later
/// footprint reads when a caller supplies them.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheOptions {
    pub gib: Option<f64>,
    pub over_cap: bool,
    pub accounting: crate::qwen27_served::HostAccounting,
}

/// The host's pieces (upstream qwen27_host.zig's Host; the serial host
/// itself rides the port's `serial_host::Host`, and the prompt cache's
/// enable walk arms through `qwen27_served::enable_cache_plan`).
/// The host's raw pointers share the driver's contract (one worker).
unsafe impl Send for Qwen27Host {}
unsafe impl Sync for Qwen27Host {}

pub struct Qwen27Host {
    // Safety: the raw pointers share the driver's contract (one worker;
    // the Arc's Send/Sync ride the serialized host's own single-worker
    // shape — upstream's Host rides *Model/*Runner the same way).
    pub runner: *mut Runner,
    pub driver: Qwen27Driver,
    host: Arc<serial_host::Host<Snaps>>,
    pub draft: Option<Box<Draft>>,
    /// the host's close flag (the engine's own walks check it; the
    /// serial host's closing covers the worker)
    #[allow(dead_code)]
    closing: Arc<AtomicBool>,
    /// whether a prompt-cache store was attached (`advertiseCache`'s
    /// capability source, `qwen27_served.zig:526-528` / `lane_host.zig:204-205`)
    cache_armed: bool,
    prompt_cache_plan: Option<tensorfold_engine::PromptCachePlan>,
}

impl Qwen27Host {
    /// The host's open (upstream qwen27_host.zig:180  open → attach): the
    /// model's load, the runner over one stream at the capacity, and the
    /// worker's start with the automatic prompt cache.
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's pointer signatures
    pub fn open(model: Box<Model>, context: u32) -> Result<Arc<Qwen27Host>, Error> {
        Self::open_with_cache(model, context, CacheOptions::default())
    }

    /// `open` with the serve flags' prompt-cache budget
    /// (`qwen27_served.zig:517 enableCache`): plan beside the room, arm the
    /// store with `cacheRules` when the budget is positive and advertise the
    /// capability fields.
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's pointer signatures
    pub fn open_with_cache(
        model: Box<Model>,
        context: u32,
        cache: CacheOptions,
    ) -> Result<Arc<Qwen27Host>, Error> {
        let model: &'static mut Model = Box::leak(model);
        let runner = Runner::init(model as *mut Model, 1, capacity_of(context, model))
            .map_err(|_| Error::ContextFull)?;
        let runner = Box::into_raw(Box::new(runner));
        let driver = Qwen27Driver::attach(runner, context)?;
        // Host room/later accounting (qwen27_served.zig:248-251, :499-510,
        // :519): the later footprint counts every unready slot's K/V rows and
        // a drafter ring or MTP slot, the GDN pool's unleased rollback bank,
        // the loaded vision tower's first use and the ANE share's priced
        // cache bytes; the device room subtracts the device's allocated bytes
        // (the metal wrapper's `Device::allocated` reading unless a caller
        // injects an accounting value). The room comes from the device
        // working set (the OS footprint reading in cache_fit still counts
        // loaded weights).
        let r = unsafe { &*runner };
        let device = r.device();
        let allocated = crate::qwen27_served::device_allocated_or(
            device.allocated(),
            cache.accounting.device_allocated,
        );
        let device_room =
            crate::qwen27_served::host_device_room(device.max_working_set(), allocated, None);
        let share_bytes =
            crate::qwen27_served::share_cache_bytes(cache.accounting.share.as_ref(), &model.config)
                .unwrap_or(0);
        let room_inputs = crate::qwen27_served::HostRoomInputs {
            ram: crate::cache_fit::ram(),
            footprint: crate::cache_fit::footprint(),
            device_room,
            slots: r.slots(),
            ready: r.slots(),
            slot_bytes: r.slot_bytes(),
            ring_bytes: cache.accounting.ring.bytes(),
            missing_before_bytes: r.missing_before_bytes(),
            tower_first_use: cache.accounting.tower_first_use(),
            share_cache_bytes: share_bytes,
            guards: crate::share_fit::Guards::read().unwrap_or_default(),
        };
        let accounting = crate::qwen27_served::host_room(&room_inputs);
        let (room, later) = accounting
            .map(|a| (a.room, a.later))
            .unwrap_or((0, u64::MAX));
        let starts = crate::qwen27_resume::message_starts(model.config.looped).unwrap_or(0);
        let arm = crate::qwen27_served::enable_cache_plan(
            cache.gib,
            cache.over_cap,
            room,
            later,
            128,
            starts,
        )
        .map_err(|_| Error::CacheOverCap)?;
        let cache_armed = arm.is_some();
        let prompt_cache_plan = arm.as_ref().map(|a| a.plan);
        let snaps = Snaps {
            runner,
            draft: None,
        };
        let driver_box: Box<dyn Driver + Send> = Box::new(driver);
        let store = arm.map(|a| {
            tensorfold_lanes::prompt_cache::Store::new(snaps, a.rules, a.plan.budget_bytes)
        });
        let hooks: Option<Box<dyn serial_host::CacheHooks<Snaps> + Send>> = if store.is_some() {
            Some(Box::new(crate::qwen27_served::Qwen27CacheHooks))
        } else {
            None
        };
        let host = serial_host::Host::init_with_hooks(driver_box, store, hooks)
            .inspect_err(|_| {
                unsafe { drop(Box::from_raw(runner)) };
            })
            .map_err(|_| Error::HostBusy)?;
        Ok(Arc::new(Qwen27Host {
            runner,
            driver: Qwen27Driver::attach(runner, context)?,
            host,
            draft: None,
            closing: Arc::new(AtomicBool::new(false)),
            cache_armed,
            prompt_cache_plan,
        }))
    }

    /// The engine a server drives (the submit/cancel/status trio).
    pub fn submit(
        &self,
        id: Id,
        request: Request<'static>,
        sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
    ) -> Result<(), tensorfold_engine::engine::SubmitError> {
        self.host.submit(id, request, sink)
    }

    pub fn cancel(&self, id: Id) {
        self.host.cancel(id);
    }

    pub fn status(&self, stream_tokens: &mut [u32]) -> Status {
        self.host.status(stream_tokens)
    }

    /// The drafter's attach (upstream qwen27_host.zig:186 enableDraft —
    /// the busy gate, the draft's open, the driver's `draft_batch` wire
    /// under the serial host's lock, the host keeping the box for its
    /// drop).
    pub fn enable_draft(
        self: &Arc<Self>,
        dir: &str,
        mode: crate::dflash::operators::Mode,
    ) -> Result<(), Error> {
        if !self.host.idle() {
            return Err(Error::HostBusy);
        }
        let (_model, draft) =
            Draft::open(self.runner, dir, mode).map_err(|_| Error::BadDraftOptions)?;
        let draft = Box::into_raw(draft);
        // the worker's driver carries the pointer: its draft_batch walk
        // derefs it (upstream's `h.serial.driver.draft_batch = Host.batch`)
        let attached = self.host.on_driver(|d| {
            d.as_any_mut()
                .downcast_mut::<Qwen27Driver>()
                .expect("the qwen27 driver")
                .attach_draft(draft)
        });
        if attached.is_err() {
            // the box returns to the caller's drop
            unsafe { drop(Box::from_raw(draft)) };
            return attached.map_err(|_| Error::DraftAlreadyAttached);
        }
        // the host keeps the raw form; the drop owns it (the host's
        // draft box rides an unsafe alias — the Arc's shared read is the
        // worker's, the box's owner is the drop's walk)
        let host_ptr = Arc::as_ptr(self) as *mut Qwen27Host;
        unsafe {
            (*host_ptr).draft = Some(Box::from_raw(draft));
        }
        Ok(())
    }

    /// The runner's generation read (the draft's taps' target).
    pub fn generation(&mut self) -> Result<crate::dflash::generation::Generation, Error> {
        Err(Error::DraftNotAttached) // the generation rides the draft's own batch; not re-created here
    }
}

fn capacity_of(context: u32, model: &Model) -> u32 {
    let max = model.config.max_position as u32;
    if context == 0 {
        max.min(32768)
    } else {
        context
    }
}

#[allow(unused)]
fn stats_witness(_: &Stats) {}

/// The engine the server drives: the serialized host's contract over
/// the qwen27 driver (upstream serial_host.zig:54's engine — the keepalive
/// hook rides the runner's queue, the Metal-only hook this family sets).
impl tensorfold_engine::Engine for Qwen27Host {
    fn info(&self) -> tensorfold_engine::Info {
        let mut info = self.host.info();
        crate::qwen27_served::advertise_cache(&mut info, self.cache_armed, self.prompt_cache_plan);
        info
    }

    /// Upstream serial_host.zig's submit — the spans validate where the
    /// contract's wrapper validates them.
    fn submit(
        &self,
        id: tensorfold_engine::Id,
        request: Box<tensorfold_engine::Request<'static>>,
        sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
    ) -> Result<(), tensorfold_engine::engine::SubmitError> {
        // the queued request's box: the serial host's queue owns it from
        // here (upstream's queued Job holds the same request)
        self.host.submit(id, *request, sink)
    }

    fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::Memory> {
        // upstream serial_host's memory slot rides the driver's counts;
        // the qwen27 host keeps none (the serial host's null slot)
        None
    }

    fn cancel(&self, id: tensorfold_engine::Id) {
        self.host.cancel(id)
    }

    fn status(&self, stream_tokens: &mut [u32]) -> tensorfold_engine::Status {
        self.host.status(stream_tokens)
    }

    /// The runner's queue as the idle keepalive's tick (upstream
    /// qwen27_host.zig:161's warm target — the queue only).
    fn keepalive(&self) -> Option<std::sync::Arc<dyn Fn() + Send + Sync>> {
        let queue = unsafe { (*self.runner).queue_handle() };
        let warm = tensorfold_metal::keepalive::Target {
            queue,
            sets: Vec::new(),
        };
        Some(std::sync::Arc::new(move || {
            warm.tick();
        }))
    }
}
