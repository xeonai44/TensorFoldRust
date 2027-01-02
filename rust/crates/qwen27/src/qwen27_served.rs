//! Qwen3.8-27B on the lane host: the host-visible prompt-cache and room helpers.
//!
//! Port of `zig/src/native/qwen27_served.zig`'s host-testable surface
//! (lines 138-310): `keepEnd`, `takeRoom`, `cacheRules` and `Left`. The
//! Metal host, lane backend, startup and device wiring remain a device gap.

use crate::qwen27_resume::{checkpoint_fits, pin_reply_history};
use tensorfold_engine::{Info, PromptCachePlan};
use tensorfold_lanes::cache_modes;
use tensorfold_lanes::prompt_cache::{Rules, Snapshots, Store};
use tensorfold_lanes::serial_host::{CacheHooks, CacheView};
use tensorfold_lanes::stream::{MarkHook, Reason, Spec, Stream};

/// The prompt bank may capture marks without splitting; only request starts are guaranteed cold cuts.
///
/// Upstream: `qwen27_served.zig:225  pub fn cacheRules`.
#[must_use]
pub fn cache_rules(chunk: u32, message_starts: u8) -> Rules {
    Rules {
        warm: tensorfold_core::prompt_rules::Warm::On,
        chunk,
        chunk_marks: false,
        message_starts,
        ..Default::default()
    }
}

/// A planned prompt cache arm: the store's rules and its startup plan.
///
/// Upstream: `qwen27_served.zig:517  fn enableCache`'s plan and Store rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheArm {
    pub rules: Rules,
    pub plan: PromptCachePlan,
}

/// The host plan for `enableCache` (`qwen27_served.zig:517-524`) with the
/// process readings injected: no arm when the plan's budget is zero, else the
/// store's rules (`cacheRules`, `:512`) and plan.
///
/// # Errors
/// The budget refusal text when an explicit budget would pass the cap or load
/// limit.
#[allow(clippy::too_many_arguments)] // upstream enableCache's readings/room/later/rules parameters
pub fn enable_cache_plan_with(
    total_ram: u64,
    loaded: u64,
    limit: Option<u64>,
    gib: Option<f64>,
    over_cap: bool,
    room: u64,
    later: u64,
    chunk: u32,
    message_starts: u8,
) -> Result<Option<CacheArm>, String> {
    let spare = room.saturating_sub(later);
    let plan = crate::cache_fit::budget_beside_with(
        total_ram, loaded, limit, gib, over_cap, spare, later, "",
    )?;
    if plan.budget_bytes == 0 {
        return Ok(None);
    }
    Ok(Some(CacheArm {
        rules: cache_rules(chunk, message_starts),
        plan,
    }))
}

/// `enable_cache_plan_with` over this process's OS readings, the production
/// arm for the Qwen27 direct host.
///
/// # Errors
/// The budget refusal text when an explicit budget would pass the cap.
pub fn enable_cache_plan(
    gib: Option<f64>,
    over_cap: bool,
    room: u64,
    later: u64,
    chunk: u32,
    message_starts: u8,
) -> Result<Option<CacheArm>, String> {
    enable_cache_plan_with(
        crate::cache_fit::ram().unwrap_or(0),
        crate::cache_fit::footprint().unwrap_or(0),
        None,
        gib,
        over_cap,
        room,
        later,
        chunk,
        message_starts,
    )
}

/// Advertise the direct host's cache capabilities: `enableCache`'s three
/// `Info` fields (`qwen27_served.zig:526-528`) and the cache-salt capability
/// that upstream's `LaneHost` derives from its attached store
/// (`lane_host.zig:204-205`), mirrored here because the Qwen27 direct host is
/// the serial host rather than a lane host.
pub fn advertise_cache(info: &mut Info, armed: bool, plan: Option<PromptCachePlan>) {
    if armed {
        info.cache_salt = true;
        info.warm_turns = true;
        info.prompt_cache = true;
        info.prompt_cache_plan = plan;
    }
}

/// Vision tower first-use bytes (`qwen27_images.zig:33 Vision.firstUse`):
/// the tower's scratch and the image rows buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionInputs {
    pub tower_scratch_bytes: u64,
    pub image_rows_bytes: u64,
}

/// The image rows buffer's bytes: `capacity` image tokens by the model's
/// width in bf16 (`qwen27_images.zig:20 Vision.rows`).
#[must_use]
pub fn vision_image_rows_bytes(image_tokens: u32, hidden: usize) -> u64 {
    u64::from(image_tokens)
        .saturating_mul(hidden as u64)
        .saturating_mul(2)
}

/// The tower's first-use bytes: scratch plus image rows
/// (`qwen27_images.zig:33`).
#[must_use]
pub fn vision_first_use(inputs: VisionInputs) -> u64 {
    inputs
        .tower_scratch_bytes
        .saturating_add(inputs.image_rows_bytes)
}

/// Vision inputs priced from the checkpoint's vision config and image budget:
/// the tower plan's scratch (`core/qwen_vl/tower.zig:91 memoryPlan`) and the
/// bf16 rows buffer.
///
/// # Errors
/// [`crate::qwen_vl::weights::Error::Overflow`] on a size that does not fit.
pub fn vision_inputs_for(
    vision: &crate::qwen_vl::config::Config,
    image_tokens: u32,
    hidden: usize,
) -> Result<VisionInputs, crate::qwen_vl::weights::Error> {
    let memory = crate::qwen_vl::tower::memory_plan(vision, image_tokens)?;
    Ok(VisionInputs {
        tower_scratch_bytes: memory.scratch as u64,
        image_rows_bytes: vision_image_rows_bytes(image_tokens, hidden),
    })
}

/// A drafter ring's per-slot bytes: `window * stride` with the ring's span
/// and row stride (`dflash/runtime_model.zig:150 ring`, `qwen27_served.zig:250
/// laterBytes`).
#[must_use]
pub fn draft_ring_bytes(config: &crate::dflash::config::Config) -> u64 {
    u64::from(config.span()).saturating_mul(u64::from(config.ring_width()).saturating_mul(2))
}

/// The SenseNova-Loop MTP drafter's per-stream slot bytes (`sn_mtp.zig:71
/// slotBytes` over `:67 kvSlotBytes`) at `capacity` tokens.
#[must_use]
pub fn mtp_slot_bytes(config: &crate::config::Config, capacity: usize) -> u64 {
    crate::sn_mtp::kv_slot_bytes(config, capacity) as u64
}

/// The per-unready-slot ring selection of `laterBytes` (`qwen27_served.zig:250`):
/// a loaded DFlash drafter's ring, else a loaded MTP head's slot, else none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotRing {
    #[default]
    None,
    Draft {
        window: u32,
        stride: u64,
    },
    Mtp {
        slot_bytes: u64,
    },
}

impl SlotRing {
    /// The drafter ring of `config` (`runtime_model.zig:150`).
    #[must_use]
    pub fn from_draft(config: &crate::dflash::config::Config) -> SlotRing {
        SlotRing::Draft {
            window: config.span(),
            stride: u64::from(config.ring_width()).saturating_mul(2),
        }
    }

    /// The MTP head's slot bytes at `capacity` tokens (`sn_mtp.zig:71`).
    #[must_use]
    pub fn from_mtp(config: &crate::config::Config, capacity: usize) -> SlotRing {
        SlotRing::Mtp {
            slot_bytes: mtp_slot_bytes(config, capacity),
        }
    }

    /// Bytes each slot past the ready ones takes.
    #[must_use]
    pub fn bytes(self) -> u64 {
        match self {
            SlotRing::None => 0,
            SlotRing::Draft { window, stride } => u64::from(window).saturating_mul(stride),
            SlotRing::Mtp { slot_bytes } => slot_bytes,
        }
    }
}

/// The loaded ANE share's priced cache bytes (`model.zig:277 shareCacheBytes`):
/// no loaded share reserves nothing.
///
/// # Errors
/// [`crate::ane_mlp::Error`] from the share pricing.
pub fn share_cache_bytes(
    share: Option<&crate::ane_mlp::Share>,
    config: &crate::config::Config,
) -> Result<u64, crate::ane_mlp::Error> {
    match share {
        Some(share) => share.cache_bytes(config),
        None => Ok(0),
    }
}

/// The host's remaining device room beside the weights and margin
/// (`qwen27_served_helpers.zig:15 room`): `prompt_memory.room` with the
/// device's allocated reading; a bad cap or zero room refuses to 0.
#[must_use]
pub fn host_device_room(max_working_set: u64, allocated: u64, cap: Option<&str>) -> u64 {
    let real = usize::try_from(max_working_set).unwrap_or(usize::MAX);
    let used = usize::try_from(allocated).unwrap_or(usize::MAX);
    crate::prompt_memory::room(real, used, cap).unwrap_or(0) as u64
}

/// The device's allocated reading used for host room accounting: a caller's
/// injected accounting value wins, otherwise the device wrapper's own
/// `device.allocated` reading (`qwen27_served_helpers.zig:15 room`).
#[must_use]
pub fn device_allocated_or(device_allocated: u64, injected: Option<u64>) -> u64 {
    injected.unwrap_or(device_allocated)
}

/// The host-supplied accounting inputs `enableCache`'s room/later footprint
/// reads (`qwen27_served.zig:248-251`, `:499-510`, `:216`): the optional
/// vision tower's first-use bytes, a drafter/MTP slot ring, a loaded ANE
/// share's cache bytes and the device's allocated reading. The direct host
/// supplies none by default (their live construction stays a device gap).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostAccounting {
    pub vision: Option<VisionInputs>,
    pub ring: SlotRing,
    pub share: Option<crate::ane_mlp::Share>,
    pub device_allocated: Option<u64>,
}

impl HostAccounting {
    /// The loaded tower's first-use bytes (0 when no vision tower is loaded).
    #[must_use]
    pub fn tower_first_use(&self) -> u64 {
        self.vision.map_or(0, vision_first_use)
    }

    /// The later slots' bytes with this accounting's ring
    /// (`qwen27_served.zig:248-251 laterBytes`).
    #[must_use]
    pub fn later_bytes(
        &self,
        slots: u32,
        ready: u32,
        slot_bytes: u64,
        missing_before_bytes: u64,
    ) -> u64 {
        later_bytes(
            slots,
            ready,
            slot_bytes,
            self.ring.bytes(),
            missing_before_bytes,
        )
    }

    /// The future slot, tower and loaded-share footprint
    /// (`qwen27_served.zig:505 laterFootprint`); share pricing or checked
    /// overflow refuses.
    ///
    /// # Errors
    /// [`crate::ane_mlp::Error`] from the share pricing, or
    /// [`crate::ane_mlp::Error::Overflow`] when `later + tower + share`
    /// overflows.
    pub fn later_footprint(
        &self,
        config: &crate::config::Config,
        slots: u32,
        ready: u32,
        slot_bytes: u64,
        missing_before_bytes: u64,
    ) -> Result<u64, crate::ane_mlp::Error> {
        let later = self.later_bytes(slots, ready, slot_bytes, missing_before_bytes);
        let share = share_cache_bytes(self.share.as_ref(), config)?;
        later_footprint(later, self.tower_first_use(), share).ok_or(crate::ane_mlp::Error::Overflow)
    }
}

/// The memory readings and host-visible pieces `enableCache`'s room/later
/// accounting combines (upstream `qwen27_served.zig:216`, `:248-251`,
/// `:499-510`): device room, later slots/ring/missing-before bytes, and the
/// optional vision tower and loaded share bytes.
#[derive(Clone, Copy, Debug)]
pub struct HostRoomInputs {
    pub ram: Option<u64>,
    pub footprint: Option<u64>,
    pub device_room: u64,
    pub slots: u32,
    pub ready: u32,
    pub slot_bytes: u64,
    pub ring_bytes: u64,
    pub missing_before_bytes: u64,
    pub tower_first_use: u64,
    pub share_cache_bytes: u64,
    pub guards: crate::share_fit::Guards,
}

/// The bounded host room result: cache room beside `later`, the later slot
/// footprint, the optional share's room and the slot-0 rewind room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostRoom {
    pub room: u64,
    pub later: u64,
    pub share_room: u64,
    pub rewind_room: u64,
}

/// Combine [`later_bytes`], [`later_footprint`], [`share_room_with`] and
/// [`later_room_with`] for host open (`qwen27_served.zig:216`, `:248-251`,
/// `:499-510`, `:519`); overflow of the checked footprint refuses (`None`).
#[must_use]
pub fn host_room(inputs: &HostRoomInputs) -> Option<HostRoom> {
    let pending = later_bytes(
        inputs.slots,
        inputs.ready,
        inputs.slot_bytes,
        inputs.ring_bytes,
        inputs.missing_before_bytes,
    );
    let later = later_footprint(pending, inputs.tower_first_use, inputs.share_cache_bytes)?;
    let share_room = share_room_with(inputs.ram, inputs.footprint, later, inputs.guards);
    let rewind_room = later_room_with(inputs.ram, inputs.footprint, Some(later), inputs.guards);
    Some(HostRoom {
        room: inputs.device_room.saturating_sub(later),
        later,
        share_room,
        rewind_room,
    })
}

/// A transient lane `Stream` view over the serial host's bounded cache view
/// so Qwen27's host hooks (`qwen27_served.zig:109-120`) run unchanged.
fn stream_for<'a>(view: &'a CacheView<'_>, hook: Option<MarkHook<'a>>) -> Stream<'a> {
    let mut spec = Spec::new("qwen27-serial", view.prompt, view.max_new);
    spec.chunks = view.chunks;
    spec.decode_spans = view.decode_spans;
    spec.history_len = view.history_len;
    spec.key = view.key;
    spec.reuse.marks = view.marks;
    spec.reuse.hook = hook;
    spec.reuse.generation = view.generation;
    let mut s = Stream::init(spec);
    if view.context.len() > view.prompt.len() {
        s.context
            .extend_from_slice(&view.context[view.prompt.len()..]);
    }
    s.finished = view.finished;
    s.reason = view.reason;
    s
}

/// Qwen27's `enableCache` host hooks over the serial host's store: the
/// unplanned checkpoint admission (`qwen27_served.zig:115 Host.checkpoint`,
/// `qwen27_resume.zig:188 cachePoint`), the keep-reply end
/// (`qwen27_served.zig:109 Host.keepReply`) and the slot release guard
/// (`qwen27_slots.zig:443`). The bounded `CacheView` stands in for the lane
/// `Stream` upstream receives through its backend hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen27CacheHooks;

impl<F: Snapshots + Send + Sync + 'static> CacheHooks<F> for Qwen27CacheHooks {
    fn checkpoint_point(
        &mut self,
        _store: &Store<F>,
        view: &CacheView<'_>,
        at: usize,
        chunk: usize,
    ) -> u32 {
        let enabled = !view.salted && view.max_new > 0;
        crate::qwen27_resume::cache_point(
            enabled,
            at,
            chunk,
            view.prompt.len(),
            view.history_len,
            view.marks,
            view.chunks,
            view.decode_spans,
        )
    }

    fn checkpoint(&mut self, store: &mut Store<F>, view: &CacheView<'_>, at: u32) -> bool {
        let fired = std::rc::Rc::new(std::cell::Cell::new(false));
        let seen = std::rc::Rc::clone(&fired);
        let hook = MarkHook::new(move |_s, _at| seen.set(true));
        let mut s = stream_for(view, Some(hook));
        checkpoint_hook(store, &mut s, at) && fired.get()
    }

    fn keep_reply(&mut self, store: &mut Store<F>, view: &CacheView<'_>, stands: u32) -> bool {
        let s = stream_for(view, None);
        keep_reply_hook(Some(store), &s, stands);
        true
    }

    fn release(&mut self, store: &mut Store<F>, view: &CacheView<'_>, stands: u32) -> bool {
        let s = stream_for(view, None);
        release_hook(Some(store), view.failed, &s, 0, &[stands]);
        true
    }
}

/// A new slot's bytes against the room it found, plus the kept states' bytes freed since (their buffers' own sizes).
///
/// Upstream: `qwen27_served.zig:198  const Left`.
fn fits(free: usize, held: u64, store_held: u64, bytes: usize) -> bool {
    (free as u64).saturating_add(held.saturating_sub(store_held)) >= bytes as u64
}

/// Whether a new slot's `bytes` fit in `free`, once kept prompt states (never the one `restoring`) give theirs back.
///
/// Upstream: `qwen27_served.zig:186  pub fn takeRoom`.
///
/// `restoring` is the opaque saved pointer (`F::saved_ptr`) of the entry the
/// pass resumes, never evicted.
pub fn take_room<F: Snapshots>(
    cache: Option<&mut Store<F>>,
    free: usize,
    bytes: usize,
    restoring: Option<usize>,
    prompt: &[u32],
) -> bool {
    let Some(store) = cache else {
        return free >= bytes;
    };
    let held = store.held();
    let ok = store.give_back(restoring, prompt, |current| {
        fits(free, held, current, bytes)
    });
    let freed = held.saturating_sub(store.held());
    if freed > 0 {
        eprintln!(
            "Qwen3.8-27B: kept prompt states gave {:.1} GiB back for a stream's slot",
            tensorfold_core::cuda_kv_pool::to_gib(freed)
        );
    }
    if !ok {
        eprintln!(
            "Qwen3.8-27B: a slot needs {:.1} GiB and {:.1} GiB is free beside the weights and the margin: the request waits for a stream to end",
            tensorfold_core::cuda_kv_pool::to_gib(bytes as u64),
            tensorfold_core::cuda_kv_pool::to_gib(free as u64 + freed),
        );
    }
    ok
}

/// The reply-end snapshot, retaining a matching pre-reply cache state too when both fit.
///
/// Upstream: `qwen27_served.zig:127  pub fn keepEnd`.
pub fn keep_end<F: Snapshots>(store: &mut Store<F>, s: &Stream<'_>, stands: u32) {
    let prompt = s.prompt_len as u32;
    let tokens = &s.context;
    if tokens.len() == prompt as usize
        || stands + 1 < tokens.len() as u32
        || stands > tokens.len() as u32
    {
        return;
    }
    let spans = cache_modes::reply(s.decode_spans, prompt, stands);
    // an image prompt's rows go by their images (the request's cache key), as its lookups and marks do
    let mut keyed = tokens.clone();
    if s.key.len() == prompt as usize {
        keyed[..prompt as usize].copy_from_slice(s.key);
    }
    // Keep the history too when both copies fit; otherwise the reply end keeps its ordinary priority.
    let history = if s.history_len > 0 {
        let n = keyed.len().min(s.history_len as usize + 1);
        store.find(&keyed[..n], s.chunks, &spans)
    } else {
        None
    };
    let pin = history.and_then(|id| {
        let e = store.entry(id);
        if pin_reply_history(store, e, s.history_len, stands) {
            Some(id)
        } else {
            None
        }
    });
    let borrowed = pin.and_then(|id| store.reborrow(store.entry(id).serial));
    let previous_gen = store.request_gen();
    if s.reuse.generation != 0 {
        store.set_request_gen(s.reuse.generation);
    }
    let _ = store.keep_born(
        &keyed,
        prompt,
        stands,
        s as *const Stream<'_> as *mut core::ffi::c_void,
        s.chunks,
        &spans,
    );
    store.set_request_gen(previous_gen);
    if let Some(id) = borrowed {
        store.release(id);
    }
}

/// The constrained checkpoint hook's admission (upstream `Host.checkpoint`):
/// a fallback never displaces a kept state or spends room promised to later marks.
///
/// Upstream: `qwen27_served.zig:108  fn checkpoint`.
pub fn checkpoint_room<F: Snapshots>(store: &mut Store<F>, s: &Stream<'_>, at: u32) -> bool {
    let key = if !s.key.is_empty() { s.key } else { s.prompt() };
    checkpoint_fits(store, key, at, s.reuse.marks, s.decode_spans)
}

/// `Host.keepReply`'s hook body (`qwen27_served.zig:110-112`): when the
/// store is armed, keep the reply end at the slot's standing row.
pub fn keep_reply_hook<F: Snapshots>(store: Option<&mut Store<F>>, s: &Stream<'_>, stands: u32) {
    if let Some(store) = store {
        keep_end(store, s, stands);
    }
}

/// `Host.checkpoint` (`qwen27_served.zig:115-120`): admit the unplanned
/// checkpoint through `checkpointFits`, then fire the stream's reuse hook at
/// `at` only when it fits.
pub fn checkpoint_hook<F: Snapshots>(store: &mut Store<F>, s: &mut Stream<'_>, at: u32) -> bool {
    let fits = {
        let key = if !s.key.is_empty() { s.key } else { s.prompt() };
        checkpoint_fits(store, key, at, s.reuse.marks, s.decode_spans)
    };
    if fits {
        let mut hook = s.reuse.hook.take();
        if let Some(h) = hook.as_mut() {
            h.at(s as *mut Stream<'_>, at);
        }
        s.reuse.hook = hook;
    }
    fits
}

/// The release hook's guard (`qwen27_slots.zig:443`): a finished reply that
/// neither failed nor was cancelled/error keeps its state before its slot is
/// released.
#[must_use]
pub fn release_keeps_stream(failed: bool, finished: bool, reason: Reason) -> bool {
    !failed && finished && !matches!(reason, Reason::Cancelled | Reason::Error)
}

/// `Host.keepReply` as the release hook (`qwen27_served.zig:108-112`): over
/// the runner's slot offsets, call [`keep_reply_hook`] with the slot's
/// standing row on a cleanly finished stream.
pub fn release_hook<F: Snapshots>(
    store: Option<&mut Store<F>>,
    failed: bool,
    s: &Stream<'_>,
    slot: u32,
    offsets: &[u32],
) {
    if !release_keeps_stream(failed, s.finished, s.reason) {
        return;
    }
    let Some(&stands) = offsets.get(slot as usize) else {
        return;
    };
    keep_reply_hook(store, s, stands);
}

/// Memory the slots past the ready ones take on first use: their K/V rows and
/// taps rings, plus the GDN's missing before-bank (`qwen27_served.zig:248
/// laterBytes`).
#[must_use]
pub fn later_bytes(
    slots: u32,
    ready: u32,
    slot_bytes: u64,
    ring_bytes: u64,
    missing_before_bytes: u64,
) -> u64 {
    let pending = u64::from(slots.saturating_sub(ready));
    pending
        .saturating_mul(slot_bytes.saturating_add(ring_bytes))
        .saturating_add(missing_before_bytes)
}

/// Reserve later buffers and the loaded share's priced bytes beside the later
/// slots (`qwen27_served.zig:505 laterFootprint`): checked `later + tower +
/// share` (upstream's `std.math.add` overflow refusal becomes `None`).
#[must_use]
pub fn later_footprint(later: u64, tower_first_use: u64, share_cache_bytes: u64) -> Option<u64> {
    later
        .checked_add(tower_first_use)?
        .checked_add(share_cache_bytes)
}

/// The optional share's room after residency with injected guards
/// (`qwen27_served.zig:216 shareRoom`): unknown readings refuse it, and guards
/// only reduce the room.
#[must_use]
pub fn share_room_with(
    ram: Option<u64>,
    footprint: Option<u64>,
    later: u64,
    guards: crate::share_fit::Guards,
) -> u64 {
    crate::share_fit::room(ram, footprint, later, guards)
}

/// The room under the load limit beside later buffers (`qwen27_served.zig:499
/// laterRoom`): unreadable guards or an overflowing footprint yield 0.
#[must_use]
pub fn later_room_with(
    ram: Option<u64>,
    footprint: Option<u64>,
    later: Option<u64>,
    guards: crate::share_fit::Guards,
) -> u64 {
    let Some(later) = later else {
        return 0;
    };
    crate::share_fit::room(ram, footprint, later, guards)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen27_resume::Standing;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_lanes::prompt_cache::{Saved, StoreError};
    use tensorfold_lanes::stream::{Reuse, Spec};

    struct FakeStates {
        live: Arc<AtomicUsize>,
    }

    impl Snapshots for FakeStates {
        fn bytes(&self, at: u32) -> u64 {
            u64::from(at) << 16
        }

        fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(at))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }

        fn drop_saved(&mut self, _saved: Saved) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }

        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            saved
                .downcast_ref::<u32>()
                .map_or(std::ptr::null_mut(), |v| {
                    v as *const u32 as *mut core::ffi::c_void
                })
        }
    }

    fn store_of(live: Arc<AtomicUsize>, rules: Rules, budget: u64) -> Store<FakeStates> {
        Store::new(FakeStates { live }, rules, budget)
    }

    /// Upstream: `qwen27_served_test.zig` "--prompt-cache-gib 40: a later 192k-token slot takes its room back from kept states, never the one it restores".
    #[test]
    fn prompt_cache_gib_40_a_later_192k_token_slot_takes_its_room_back_from_kept_states_never_the_one_it_restores()
     {
        let g: u64 = 1 << 30;
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live.clone(), Rules::default(), 40 * g);
        let mut tokens = vec![0u32; 200_000];
        for (k, at) in [100_000u32, 150_000, 190_000].into_iter().enumerate() {
            for (i, t) in tokens.iter_mut().enumerate() {
                *t = (k * 1_000_000 + i) as u32;
            }
            assert!(store.keep(
                &tokens[..at as usize + 1],
                at,
                std::ptr::null_mut(),
                &[],
                &[]
            ));
        }
        let restoring = FakeStates::saved_ptr(&store.entries()[2].saved) as usize;
        let slot: usize = 12_900_000_000;
        assert!(!take_room::<FakeStates>(
            None,
            4 * g as usize,
            slot,
            None,
            &tokens
        ));
        assert!(take_room(
            Some(&mut store),
            4 * g as usize,
            slot,
            Some(restoring),
            &tokens
        ));
        assert_eq!(store.entries().len(), 1);
        assert_eq!(
            FakeStates::saved_ptr(&store.entries()[0].saved) as usize,
            restoring
        );
        assert!(!take_room(
            Some(&mut store),
            0,
            2 * slot,
            Some(restoring),
            &tokens
        ));
        assert_eq!(live.load(Ordering::SeqCst), 1);
    }

    /// Upstream: `qwen27_served_test.zig` "a reply's end keeps its prompt's born: newest conversations precede redundant history under pressure".
    #[test]
    fn a_replys_end_keeps_its_prompts_born_newest_conversations_precede_redundant_history_under_pressure()
     {
        let at: u32 = 5000;
        for keep_others in [false, true] {
            for roomy in [false, true] {
                let rows: u64 = 3 * u64::from(at) + if roomy { 107 } else { 100 };
                let live = Arc::new(AtomicUsize::new(0));
                let mut store = store_of(
                    live.clone(),
                    Rules {
                        warm: tensorfold_core::prompt_rules::Warm::On,
                        ..Default::default()
                    },
                    rows << 16,
                );
                store.set_keep_others(keep_others);
                let other: Vec<u32> = (0..at + 7).collect();
                assert!(store.keep(&other, at, std::ptr::null_mut(), &[], &[]));
                let tokens: Vec<u32> = (0..at + 107).map(|i| 1_000_000 + i).collect();
                let prompt = &tokens[..at as usize + 7];
                assert!(store.keep(prompt, at, std::ptr::null_mut(), &[], &[]));
                let mut s = Stream::init(Spec {
                    history_len: at,
                    ..Spec::new("reply", prompt, 100)
                });
                s.context.extend_from_slice(&tokens[at as usize + 7..]);
                keep_end(&mut store, &s, tokens.len() as u32);
                let newest_other = store.find(&other, &[], &[]);
                assert_eq!(newest_other.is_some(), roomy || keep_others);
                if let Some(id) = newest_other {
                    assert_eq!(store.entry(id).at, at);
                }
                let reply = store.entries()[store.entries().len() - 1].at;
                assert_eq!(reply, tokens.len() as u32);
                let born = store.entries()[store.entries().len() - 1].born;
                assert_eq!(born, at + 7);
                assert_eq!(store.entries().len(), if roomy { 3 } else { 2 });
                assert_eq!(store.entries().len(), live.load(Ordering::SeqCst));
                if roomy || !keep_others {
                    let history = store.find(prompt, &[], &[]).expect("history evicted");
                    assert_eq!(store.entry(history).at, at);
                    let plan = store.begin(prompt, at, &[], &[], std::ptr::null_mut(), &[]);
                    assert_eq!(plan.from, at);
                    assert_eq!(store.counts.hits, 1);
                } else {
                    assert!(store.find(prompt, &[], &[]).is_none());
                }
            }
        }
    }

    /// Upstream: `qwen27_served_test.zig` "Qwen27 interior state uses a guaranteed cold request cut".
    #[test]
    fn qwen27_interior_state_uses_a_guaranteed_cold_request_cut() {
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live, cache_rules(2048, 0), 32 << 30);
        let mut tokens = vec![7u32; 128 * 1024 + 64];
        let mut starts = Vec::new();
        let mut at: u32 = 2048;
        while (at as usize) < tokens.len() {
            starts.push(at);
            at += 2048;
        }
        let len = tokens.len() as u32;
        let p = store.begin_user(
            &tokens,
            len - 8,
            16,
            len - 8,
            &[],
            &starts,
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(p.marks, vec![16, 129024, len - 8]);
        for &m in &p.marks {
            assert!(store.keep(&tokens, m, std::ptr::null_mut(), &starts, &[]));
        }
        let last = tokens.len() - 512;
        tokens[last] += 1;
        let followup = store.begin_user(
            &tokens,
            len - 8,
            16,
            len - 8,
            &[],
            &starts,
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(followup.from, 129024);
        assert!(store.held() <= store.budget());
    }

    /// Port-added: `keepEnd` restores the store's request generation after a reply keep.
    #[test]
    fn keep_end_restores_the_stores_request_generation_after_a_reply_keep() {
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(live, Rules::default(), 1 << 30);
        store.set_request_gen(99);
        let tokens = vec![5u32; 120];
        let mut s = Stream::init(Spec::new("gen", &tokens[..100], 20));
        s.reuse = Reuse {
            generation: 7,
            ..Reuse::default()
        };
        s.context.extend_from_slice(&tokens[100..]);
        keep_end(&mut store, &s, 119);
        assert_eq!(store.request_gen(), 99);
        assert_eq!(store.entries().len(), 1);
    }

    /// Port-added: `keepEnd` and the checkpoint admission follow the slot's standing and marks.
    #[test]
    fn keep_end_keeps_the_reply_end_and_checkpoint_room_follows_the_streams_key_and_marks() {
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(
            live,
            Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        let prompt = vec![1u32; 48];
        let mut s = Stream::init(Spec::new("reply", &prompt, 8));
        s.context.extend_from_slice(&[2, 3, 4, 5, 6, 7, 8, 9]);
        keep_end(&mut store, &s, 55);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.entries()[0].at, 55);
        let marks = [32u32];
        let s2 = Stream::init(Spec {
            reuse: Reuse {
                marks: &marks,
                ..Reuse::default()
            },
            ..Spec::new("chk", &prompt, 1)
        });
        assert!(checkpoint_room(&mut store, &s2, 32));
        let _ = Standing::default();
    }

    /// Port-added: `enableCache`'s host plan (`qwen27_served.zig:517`) builds
    /// the store rules (`cacheRules` `:512`) and returns no arm for a zero
    /// budget; readings are injected instead of read from the process.
    #[test]
    fn enable_cache_plan_builds_cache_rules_and_arms_only_with_a_positive_budget() {
        let gib = 1u64 << 30;
        let total = 256 * gib;
        let loaded = 172 * gib;
        let room = 100 * gib;
        let later = 4 * gib;
        let arm = enable_cache_plan_with(total, loaded, None, None, false, room, later, 2048, 4)
            .unwrap()
            .expect("automatic cache arms");
        assert_eq!(arm.rules, cache_rules(2048, 4));
        assert_eq!(arm.rules.warm, tensorfold_core::prompt_rules::Warm::On);
        assert_eq!(arm.rules.chunk, 2048);
        assert!(!arm.rules.chunk_marks);
        assert_eq!(arm.rules.message_starts, 4);
        assert!(arm.plan.budget_bytes > 0);
        assert_eq!(
            arm.plan.budget_bytes,
            crate::cache_fit::default_budget(total / 100 * 70 - (loaded + later) - 2 * gib)
        );
        assert_eq!(arm.plan.ready_footprint_bytes, Some(loaded));
        assert_eq!(
            arm.plan.source,
            tensorfold_engine::PromptCacheSource::PhysicalFootprint
        );

        assert!(
            enable_cache_plan_with(total, loaded, None, Some(0.0), false, room, later, 2048, 0)
                .unwrap()
                .is_none()
        );
        let refused =
            enable_cache_plan_with(total, loaded, None, Some(8.0), false, room, later, 2048, 0)
                .expect_err("past cap");
        assert!(refused.contains("--prompt-cache-gib 8"));
        let over =
            enable_cache_plan_with(total, loaded, None, Some(8.0), true, room, later, 2048, 0)
                .unwrap()
                .expect("override arms");
        assert_eq!(over.plan.budget_bytes, 8 * gib);
        assert_eq!(over.plan.over_cap, Some(true));
        assert!(over.plan.explicit_budget);

        // No memory readings: automatic falls back to the 16 GiB floor beside spare room.
        let free = enable_cache_plan_with(0, 0, None, None, false, 20 * gib, 0, 128, 0)
            .unwrap()
            .expect("automatic floor");
        assert_eq!(free.plan.budget_bytes, 16 * gib);
        assert_eq!(
            free.plan.source,
            tensorfold_engine::PromptCacheSource::MetalWorkingSet
        );
    }

    /// Port-added: `enableCache`'s Info fields (`qwen27_served.zig:526-528`)
    /// plus the dynamic `cache_salt` capability (`lane_host.zig:204-205`) for
    /// the serial-host Qwen27 direct host.
    #[test]
    fn advertise_cache_sets_capabilities_only_when_a_store_is_armed() {
        use tensorfold_engine::{Info, PromptCachePlan};
        let plan = PromptCachePlan {
            budget_bytes: 6 << 30,
            ..PromptCachePlan::default()
        };
        let mut info = Info::default();
        advertise_cache(&mut info, false, Some(plan));
        assert!(!info.prompt_cache);
        assert!(!info.cache_salt);
        assert!(!info.warm_turns);
        assert_eq!(info.prompt_cache_plan, None);

        let mut info = Info::default();
        advertise_cache(&mut info, true, Some(plan));
        assert!(info.prompt_cache);
        assert!(info.cache_salt);
        assert!(info.warm_turns);
        assert_eq!(info.prompt_cache_plan, Some(plan));
        assert!(info.capability(tensorfold_engine::Capability::CacheSalt));
        assert!(info.capability(tensorfold_engine::Capability::PromptCache));
        assert!(info.capability(tensorfold_engine::Capability::WarmTurns));
    }

    /// Mirrors `qwen27_served.zig:108-120` / `qwen27_slots.zig:443`:
    /// `enableCache`'s keep-reply, checkpoint and release hooks.
    #[test]
    fn keep_checkpoint_and_release_hooks_follow_the_cache_rules() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use tensorfold_lanes::stream::{MarkHook, Reason};

        // keepReply: the finished reply's end is kept at the slot's standing row.
        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(
            live.clone(),
            Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        let prompt = vec![1u32; 48];
        let mut reply = Stream::init(Spec::new("reply", &prompt, 4));
        reply.context.extend_from_slice(&[2, 3, 4, 5]);
        keep_reply_hook(Some(&mut store), &reply, 52);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.entries()[0].at, 52);
        assert_eq!(live.load(Ordering::SeqCst), 1);
        // No store armed: the hook does nothing.
        keep_reply_hook::<FakeStates>(None, &reply, 52);

        // checkpoint: fires the reuse hook only when checkpointFits admits the state.
        let seen = Rc::new(RefCell::new(Vec::new()));
        let seen_hook = Rc::clone(&seen);
        let mut stream = Stream::init(Spec {
            reuse: Reuse {
                hook: Some(MarkHook::new(move |_s, at| seen_hook.borrow_mut().push(at))),
                ..Reuse::default()
            },
            ..Spec::new("chk", &prompt, 4)
        });
        let live = Arc::new(AtomicUsize::new(0));
        let mut roomy = store_of(live, Rules::default(), 1 << 30);
        assert!(checkpoint_hook(&mut roomy, &mut stream, 32));
        assert_eq!(*seen.borrow(), vec![32]);
        // Already served at the same position: refused, no hook.
        assert!(roomy.keep(&prompt, 32, std::ptr::null_mut(), &[], &[]));
        assert!(!checkpoint_hook(&mut roomy, &mut stream, 32));
        assert_eq!(*seen.borrow(), vec![32]);

        // A tight budget reserves the future mark's bytes and refuses the checkpoint.
        let live = Arc::new(AtomicUsize::new(0));
        let mut tight = store_of(live, Rules::default(), 32 * 65536);
        let marks = [48u32];
        let mut tight_stream = Stream::init(Spec {
            reuse: Reuse {
                marks: &marks,
                hook: Some(MarkHook::new({
                    let seen_tight = Rc::clone(&seen);
                    move |_s, at| seen_tight.borrow_mut().push(at + 100)
                })),
                ..Reuse::default()
            },
            ..Spec::new("tight", &prompt, 4)
        });
        assert!(!checkpoint_hook(&mut tight, &mut tight_stream, 32));
        assert_eq!(*seen.borrow(), vec![32]);
        // A zero position is never a checkpoint.
        assert!(!checkpoint_hook(&mut tight, &mut tight_stream, 0));

        // release hook: only a cleanly finished stream keeps its slot's state.
        let live = Arc::new(AtomicUsize::new(0));
        let offsets = [0u32, 52u32];
        for (failed, finished, reason, kept) in [
            (false, false, Reason::Stop, false),
            (true, true, Reason::Stop, false),
            (false, true, Reason::Cancelled, false),
            (false, true, Reason::Error, false),
            (false, true, Reason::Stop, true),
            (false, true, Reason::Length, true),
        ] {
            let mut store = store_of(
                live.clone(),
                Rules {
                    min_prompt: 0,
                    ..Default::default()
                },
                1 << 30,
            );
            let mut s = Stream::init(Spec::new("rel", &prompt, 4));
            s.context.extend_from_slice(&[2, 3, 4, 5]);
            s.finished = finished;
            s.reason = reason;
            release_hook(Some(&mut store), failed, &s, 1, &offsets);
            assert_eq!(
                !store.entries().is_empty(),
                kept,
                "{failed} {finished} {reason:?}"
            );
            if kept {
                assert_eq!(store.entries()[0].at, 52);
            }
            // A slot past the offsets list does nothing.
            if kept {
                release_hook(Some(&mut store), failed, &s, 9, &offsets);
                assert_eq!(store.entries().len(), 1);
            }
        }
    }

    /// Port-added: the vision/tower, draft-ring, MTP-slot and ANE-share
    /// inputs to `enableCache`'s `laterFootprint` (`qwen27_served.zig:248-251`,
    /// `:499-510`, `:216`; `qwen27_images.zig:33`; `dflash/runtime_model.zig:150`;
    /// `sn_mtp.zig:67-71`; `model.zig:277`) price and combine with checked
    /// arithmetic, and `host_device_room` mirrors `qwen27_served_helpers.zig:15`.
    #[test]
    fn vision_mtp_draft_and_share_accounting_inputs_feed_later_and_room() {
        let config = crate::config::Config::default();
        let draft = crate::dflash::config::Config::default();
        let ring = draft_ring_bytes(&draft);
        assert_eq!(
            ring,
            u64::from(draft.span()) * u64::from(draft.ring_width()) * 2
        );
        assert!(ring > 0);
        assert_eq!(SlotRing::from_draft(&draft).bytes(), ring);

        let capacity = 8192usize;
        let mtp = mtp_slot_bytes(&config, capacity);
        assert_eq!(mtp, crate::sn_mtp::kv_slot_bytes(&config, capacity) as u64);
        assert_eq!(
            mtp,
            (2 * config.kv_dim() * capacity * 2
                + crate::sn_mtp_scratch::MAX_DEPTH as usize * 16
                + (crate::sn_mtp_scratch::MAX_DEPTH as usize + 1) * config.hidden * 2)
                as u64
        );
        assert_eq!(SlotRing::from_mtp(&config, capacity).bytes(), mtp);

        let vc = crate::qwen_vl::config::Config::parse(
            crate::qwen_vl::config::SAMPLE_CONFIG,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        let vision = vision_inputs_for(&vc, 4096, config.hidden).unwrap();
        assert_eq!(vision.tower_scratch_bytes, 961_675_264);
        assert_eq!(vision.image_rows_bytes, 4096 * config.hidden as u64 * 2);
        assert_eq!(
            vision_first_use(vision),
            vision.tower_scratch_bytes + vision.image_rows_bytes
        );
        assert_eq!(vision_image_rows_bytes(128, 5120), 128 * 5120 * 2);

        let share = crate::ane_mlp::Share {
            columns: 3072,
            slices: 4,
            footprint_growth: None,
        };
        assert_eq!(share_cache_bytes(None, &config), Ok(0));
        assert_eq!(
            share_cache_bytes(Some(&share), &config),
            share.cache_bytes(&config)
        );
        let bad_share = crate::ane_mlp::Share {
            columns: 0,
            ..share
        };
        assert_eq!(
            share_cache_bytes(Some(&bad_share), &config),
            Err(crate::ane_mlp::Error::BadAneShare)
        );

        let inputs = HostAccounting {
            vision: Some(vision),
            ring: SlotRing::from_mtp(&config, capacity),
            share: Some(share),
            device_allocated: Some(6 << 30),
        };
        let slots = 4;
        let ready = 2;
        let slot_bytes = 2 << 30;
        let missing = 256 << 20;
        let expected_later = u64::from(slots - ready) * (slot_bytes + mtp) + missing;
        let expected =
            expected_later + vision_first_use(vision) + share.cache_bytes(&config).unwrap();
        assert_eq!(
            inputs.later_footprint(&config, slots, ready, slot_bytes, missing),
            Ok(expected)
        );
        let guarded = crate::share_fit::Guards {
            ram_cap: Some(64 << 30),
            footprint_floor: Some(20 << 30),
        };
        let room_inputs = HostRoomInputs {
            ram: Some(64 << 30),
            footprint: Some(18 << 30),
            device_room: host_device_room(48 << 30, inputs.device_allocated.unwrap(), None),
            slots,
            ready,
            slot_bytes,
            ring_bytes: inputs.ring.bytes(),
            missing_before_bytes: missing,
            tower_first_use: inputs.tower_first_use(),
            share_cache_bytes: share.cache_bytes(&config).unwrap(),
            guards: guarded,
        };
        let room = host_room(&room_inputs).unwrap();
        assert_eq!(room.later, expected);
        assert_eq!(room.room, room_inputs.device_room - expected);
        assert_eq!(
            room.share_room,
            share_room_with(Some(64 << 30), Some(18 << 30), expected, guarded)
        );
        assert_eq!(room.rewind_room, room.share_room);

        // qwen27_served_helpers.zig:15 room: working set minus allocated and margin.
        assert_eq!(
            host_device_room(16 << 30, 4 << 30, None),
            16 * (1 << 30) - 4 * (1 << 30) - crate::prompt_memory::margin(16 << 30) as u64
        );
        assert_eq!(host_device_room(16 << 30, 4 << 30, Some("0")), 0);
        assert_eq!(host_device_room(16 << 30, 20 << 30, None), 0);
        assert_eq!(later_footprint(u64::MAX, 1, 0), None);
        // The metal device wrapper's allocated reading is the default; an
        // injected accounting reading still wins.
        assert_eq!(device_allocated_or(7 << 30, None), 7 << 30);
        assert_eq!(device_allocated_or(7 << 30, Some(3 << 30)), 3 << 30);
    }

    /// Port-added: the room/later accounting of `qwen27_served.zig:216`,
    /// `:248-251`, `:499-510` with injected readings and guards.
    #[test]
    fn room_and_later_cache_accounting_matches_upstream_formulas() {
        use crate::share_fit::Guards;
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        // laterBytes: slots past ready take slotBytes + ring bytes each, plus
        // the GDN missing-before bytes.
        assert_eq!(
            later_bytes(8, 2, 3 * gib, 512 * mib, 7 * mib),
            6 * (3 * gib + 512 * mib) + 7 * mib
        );
        assert_eq!(later_bytes(1, 1, 3 * gib, 512 * mib, 0), 0);
        // draft ring vs sensenova slot ring: one ring per later slot.
        assert_eq!(later_bytes(4, 1, 2 * gib, gib, 0), 9 * gib);

        // laterFootprint: checked later + tower + loaded share.
        assert_eq!(
            later_footprint(2 * gib, gib, 512 * mib),
            Some(3 * gib + 512 * mib)
        );
        assert_eq!(later_footprint(u64::MAX, 1, 0), None);
        assert_eq!(later_footprint(1, u64::MAX, 1), None);
        assert_eq!(later_footprint(1, 1, u64::MAX), None);

        // shareRoom: guards only reduce the room and unknown readings refuse it.
        let total = 32 * gib;
        let used = 14 * gib;
        let guards = Guards::default();
        assert_eq!(
            share_room_with(Some(total), Some(used), 2 * gib, guards),
            total / 100 * 70 - used - 2 * gib - 2 * gib
        );
        assert_eq!(share_room_with(None, Some(used), 0, guards), 0);
        assert_eq!(share_room_with(Some(total), None, 0, guards), 0);
        let limited = Guards {
            ram_cap: Some(32 * gib),
            footprint_floor: Some(20 * gib),
        };
        assert!(
            share_room_with(Some(256 * gib), Some(used), 0, limited)
                < share_room_with(Some(256 * gib), Some(used), 0, guards)
        );

        // laterRoom: an unreadable/overflowing later footprint yields 0.
        assert_eq!(
            later_room_with(Some(total), Some(used), Some(2 * gib), guards),
            share_room_with(Some(total), Some(used), 2 * gib, guards)
        );
        assert_eq!(later_room_with(Some(total), Some(used), None, guards), 0);
        // A rewind room at the exact later edge remains usable.
        let later = 2 * gib;
        let edge = total / 100 * 70 - 2 * gib;
        let ready = edge - later - 512 * mib;
        assert_eq!(
            later_room_with(Some(total), Some(ready), Some(later), guards),
            512 * mib
        );
    }

    /// Port-added: the host room helper combines later slots, tower/share
    /// bytes, guards and the rewind room exactly as `qwen27_served.zig:216`,
    /// `:248-251`, `:499-510` do; an overflowing footprint refuses.
    #[test]
    fn host_room_combines_later_tower_share_and_rewind_accounting() {
        use crate::share_fit::Guards;
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        let total = 64 * gib;
        let used = 20 * gib;
        let inputs = HostRoomInputs {
            ram: Some(total),
            footprint: Some(used),
            device_room: 40 * gib,
            slots: 4,
            ready: 1,
            slot_bytes: 2 * gib,
            ring_bytes: 512 * mib,
            missing_before_bytes: 64 * mib,
            tower_first_use: 256 * mib,
            share_cache_bytes: 512 * mib,
            guards: Guards::default(),
        };
        let room = host_room(&inputs).expect("roomy");
        let pending = later_bytes(4, 1, 2 * gib, 512 * mib, 64 * mib);
        let later = later_footprint(pending, 256 * mib, 512 * mib).unwrap();
        assert_eq!(room.later, later);
        assert_eq!(room.room, 40 * gib - later);
        assert_eq!(
            room.share_room,
            share_room_with(Some(total), Some(used), later, Guards::default())
        );
        assert_eq!(
            room.rewind_room,
            later_room_with(Some(total), Some(used), Some(later), Guards::default())
        );
        // Unknown readings leave the share and rewind rooms unusable while
        // the cache room still follows the device reading.
        let unknown = HostRoomInputs {
            ram: None,
            footprint: None,
            ..inputs
        };
        let r = host_room(&unknown).unwrap();
        assert_eq!(r.room, 40 * gib - later);
        assert_eq!(r.share_room, 0);
        assert_eq!(r.rewind_room, 0);
        // Checked overflow refuses the whole footprint.
        let overflow = HostRoomInputs {
            tower_first_use: u64::MAX,
            ..inputs
        };
        assert_eq!(host_room(&overflow), None);
    }

    /// Port-added: `Qwen27CacheHooks` drives the keep/checkpoint/release
    /// hooks over the serial host's bounded `CacheView` (upstream
    /// `qwen27_served.zig:109-120`, `qwen27_slots.zig:443`).
    #[test]
    fn cache_hooks_checkpoint_keep_and_release_over_the_serial_view() {
        use tensorfold_lanes::serial_host::{CacheHooks, CacheView};
        let prompt = vec![1u32; 48];
        let reply = [2u32, 3, 4, 5];
        let mut context = prompt.clone();
        context.extend_from_slice(&reply);
        let spans: [[u32; 2]; 0] = [];
        let marks = [32u32];
        let mut hooks = Qwen27CacheHooks;

        let live = Arc::new(AtomicUsize::new(0));
        let mut store = store_of(
            live.clone(),
            Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        let base = CacheView {
            prompt: &prompt,
            context: &prompt,
            chunks: &[],
            decode_spans: &spans,
            key: &[],
            history_len: 32,
            max_new: 4,
            marks: &[],
            finished: false,
            failed: false,
            reason: Reason::None,
            salted: false,
            generation: 0,
        };
        assert_eq!(hooks.checkpoint_point(&store, &base, 0, 16), 16);
        let salted = CacheView {
            salted: true,
            ..base
        };
        assert_eq!(hooks.checkpoint_point(&store, &salted, 0, 16), 0);
        let marked = CacheView {
            marks: &marks,
            ..base
        };
        assert_eq!(hooks.checkpoint_point(&store, &marked, 0, 16), 0);
        // The hook fires at a warranted history cut (history_len 32, no mark
        // at 32); the host performs the keep after admission.
        assert!(hooks.checkpoint(&mut store, &base, 16));
        assert_eq!(store.entries().len(), 0);

        let reply_view = CacheView {
            context: &context,
            ..base
        };
        assert!(hooks.keep_reply(&mut store, &reply_view, 52));
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.entries()[0].at, 52);
        // release keeps a cleanly finished stream and refuses cancelled/failed ones.
        let mut released = store_of(
            live.clone(),
            Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        let clean = CacheView {
            finished: true,
            reason: Reason::Stop,
            ..reply_view
        };
        assert!(hooks.release(&mut released, &clean, 52));
        assert_eq!(released.entries().len(), 1);
        let mut cancelled_store = store_of(
            live,
            Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        let cancelled = CacheView {
            finished: true,
            reason: Reason::Cancelled,
            ..reply_view
        };
        assert!(hooks.release(&mut cancelled_store, &cancelled, 52));
        assert!(cancelled_store.entries().is_empty());
    }
}
