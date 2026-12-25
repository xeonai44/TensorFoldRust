//! The native CUDA server's KV page pool: a paging family's plan and pages,
//! and its cache split into slots and copied rows.
//!
//! Port of `zig/src/native/cuda_kv_pool.zig` (600 lines): the pure census,
//! wrapped-plan, cache-split, staging and budget/plan policy. The live pool
//! `Watch`/`install` and the store's device attachment need a CUDA driver and
//! are not ported here.

use crate::kv_pool::{self, Budget, Layout, Plan};

/// Upstream: `cuda_kv_pool.zig:13  pub const Plan`.
pub use crate::kv_pool::Plan as CudaPlan;

/// What the serve options ask of the pool (upstream's `api.Open` fields).
#[derive(Clone, Debug, PartialEq)]
pub struct KvOpen {
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub prompt_cache_gib: Option<f64>,
    pub keep: Option<i64>,
    pub learn: bool,
    pub learn_conversations: bool,
}

impl Default for KvOpen {
    fn default() -> KvOpen {
        KvOpen {
            lanes: 8,
            lanes_fixed: false,
            prompt_cache_gib: None,
            keep: None,
            learn: false,
            learn_conversations: false,
        }
    }
}

/// What a loaded family's pool declarations say (`@hasField` / `@hasDecl` in
/// upstream become this record).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadedKv {
    pub layout: Option<Layout>,
    pub engine_paged: bool,
    pub all_on_pages: bool,
    pub own_prompt_cache: bool,
    pub free_streams: u32,
    pub snap_bytes: u64,
    /// `Some` when the loaded struct carries `host_snaps`; `None` falls back
    /// to the family's `snap_host` declaration.
    pub host_snaps: Option<bool>,
    pub device_snaps: bool,
    pub carve_bytes: u64,
    pub window_rows: u64,
}

/// A CUDA family's pool declarations (`snap_*`, `keeps_no_prompts`,
/// `window_rows`).
pub trait KvFamily {
    const SNAP_SLOTS: bool = false;
    const SNAP_SAVE: bool = false;
    const SNAP_RESERVED: bool = false;
    const SNAP_HOST: bool = false;
    const SNAP_PLACE: bool = false;
    const KEEPS_NO_PROMPTS: bool = false;

    /// `windowRows`/`window_rows`: the rows past a stream's window its pages
    /// hold, when the family declares them.
    fn window_rows() -> Option<u64> {
        None
    }
}

/// The real native cache bytes the room pays for (cuda_memory.zig
/// `cacheBytes`).
#[must_use]
pub fn cache_bytes(asked: Option<f64>, room: u64, streams: u64) -> u64 {
    let left = room.saturating_sub(streams);
    if let Some(g) = asked {
        let want = if g > 0.0 { (g * (1u64 << 30) as f64) as u64 } else { 0 };
        return left.min(want);
    }
    // A sentinel asks for the historical floor while placement has not
    // counted streams yet.
    if room == u64::MAX {
        left.min(16 << 30)
    } else {
        let floor = 16 << 30;
        left.min(floor.max(left / 2))
    }
}

/// Free streams use no room; admit all asked when they fit, refusing zero or
/// an oversized fixed count (cuda_memory.zig `admit`).
fn admit(room: u64, stream: u64, free: u32, asked: u32, fixed: bool) -> Result<u32, ()> {
    let more: u32 = match room.checked_div(stream) {
        Some(q) => u32::try_from(q).unwrap_or(u32::MAX),
        None => asked,
    };
    let fits = free.saturating_add(more);
    if fits == 0 {
        return Err(());
    }
    if fits >= asked {
        return Ok(asked);
    }
    if fixed {
        Err(())
    } else {
        Ok(fits)
    }
}

/// The rows past a stream's window a family's load set, else its build
/// constant, else none.
#[must_use]
pub fn window_rows<F: KvFamily>() -> u64 {
    F::window_rows().unwrap_or(0)
}

/// Upstream: `cuda_kv_pool.zig:11  pub fn layout`.
#[must_use]
pub fn layout(loaded: &LoadedKv) -> Option<Layout> {
    loaded.layout
}

/// Upstream: `cuda_kv_pool.zig:17  pub fn enginePaged`.
#[must_use]
pub fn engine_paged(loaded: &LoadedKv) -> bool {
    loaded.engine_paged
}

/// A pool's counts in tokens, and whether a contiguous run exists where the
/// family needs one.
///
/// Upstream: `cuda_kv_pool.zig:61  pub fn census`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Census {
    pub capacity: u64,
    pub available: u64,
    pub reclaimable: u64,
    pub promised: u64,
    pub run: Option<bool>,
}

/// A paged pool's source: the pool, token size of a page and run length.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub pool: &'a kv_pool::Pool,
    pub page_tokens: u64,
    pub run_pages: usize,
}

#[must_use]
pub fn census(src: &Source<'_>) -> Census {
    let p = src.pool;
    let t = src.page_tokens;
    Census {
        capacity: p.total() as u64 * t,
        available: p.available() as u64 * t,
        reclaimable: p.reclaimable() as u64 * t,
        promised: p.promised as u64 * t,
        run: if src.run_pages > 0 {
            Some(p.find_run(src.run_pages).is_some())
        } else {
            None
        },
    }
}

/// The plan's view of a wrapped family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Served {
    pub layout: Option<Layout>,
    pub room: u64,
}

/// Drafter buffers join the fixed part; no free stream pays its window first.
///
/// Upstream: `cuda_kv_pool.zig:89  pub fn served`.
#[must_use]
pub fn served(
    l: Option<Layout>,
    free_streams: u32,
    family_bytes: u64,
    stream_bytes: u64,
    room: u64,
) -> Served {
    let Some(mut out) = l else {
        return Served {
            layout: None,
            room,
        };
    };
    out.fixed_bytes += stream_bytes.saturating_sub(family_bytes);
    Served {
        layout: Some(out),
        room: if free_streams == 0 {
            room.saturating_sub(stream_bytes)
        } else {
            room
        },
    }
}

/// Whether prompt states go to host memory.
///
/// Upstream: `cuda_kv_pool.zig:292  pub fn host`.
#[must_use]
pub fn host<F: KvFamily>(loaded: &LoadedKv) -> bool {
    loaded.host_snaps.unwrap_or(F::SNAP_HOST)
}

/// Kept states in device memory on the host's budget, unless
/// `--learn-conversations`' disk tier reads them on the host.
fn device(loaded: &LoadedKv, o: &KvOpen) -> bool {
    loaded.device_snaps && !(o.learn_conversations && o.learn)
}

/// Upstream: `cuda_kv_pool.zig:301  pub fn stagingBytes`.
#[must_use]
pub fn staging_bytes<F: KvFamily>(loaded: &LoadedKv, host_budget: u64) -> u64 {
    if !F::SNAP_SLOTS {
        return 0;
    }
    if host::<F>(loaded) && host_budget > 0 {
        loaded.snap_bytes
    } else {
        0
    }
}

/// `keeps_no_prompts = true` means no prompt store: a zero cache budget is
/// allowed; a positive one is refused.
///
/// Upstream: `cuda_kv_pool.zig:145  pub fn keepsNoPrompts`.
#[must_use]
pub fn keeps_no_prompts<F: KvFamily>() -> bool {
    F::KEEPS_NO_PROMPTS
}

fn named(o: &KvOpen) -> Option<usize> {
    o.keep.map(|k| k.max(0) as usize)
}

fn host_budget(o: &KvOpen, bytes: u64) -> u64 {
    if named(o) == Some(0) {
        0
    } else {
        bytes
    }
}

/// The cache the plan starts from: `--prompt-cache-gib`'s or the default
/// floor, none for a family that keeps no prompts.
fn cache_wanted<F: KvFamily>(o: &KvOpen) -> u64 {
    if keeps_no_prompts::<F>() {
        0
    } else {
        cache_bytes(o.prompt_cache_gib, u64::MAX, 0)
    }
}

/// The cache's snapshot slots and copied rows' bytes (`snaps` 0: a family
/// without slots keeps its cache whole).
///
/// Upstream: `cuda_kv_pool.zig:210  pub const Kept`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept {
    pub snaps: usize,
    pub copied: u64,
    pub snap_bytes: u64,
    pub host: bool,
    pub device: bool,
    pub most: usize,
}

impl Default for Kept {
    fn default() -> Kept {
        Kept {
            snaps: 0,
            copied: 0,
            snap_bytes: 0,
            host: false,
            device: false,
            most: usize::MAX,
        }
    }
}

/// Upstream: `cuda_kv_pool.zig:222  pub fn kept`.
#[must_use]
pub fn kept<F: KvFamily>(
    loaded: &LoadedKv,
    paged: Option<&Plan>,
    o: &KvOpen,
    room: u64,
    held: u64,
    host_bytes: u64,
    host_mode: bool,
) -> Kept {
    if host_mode {
        let budget = host_budget(o, host_bytes);
        return Kept {
            snaps: 0,
            copied: budget,
            snap_bytes: staging_bytes::<F>(loaded, budget),
            host: true,
            device: device(loaded, o),
            most: named(o).unwrap_or(usize::MAX),
        };
    }
    // on pages the plan set the cache aside already; `held` counts every
    // stream at a whole window
    if !F::SNAP_SLOTS {
        let copied = if !F::SNAP_SAVE {
            0
        } else if let Some(p) = paged {
            p.copied.saturating_add(p.kept)
        } else {
            cache_bytes(o.prompt_cache_gib, room, held)
        };
        return Kept {
            copied,
            ..Kept::default()
        };
    }
    let b = loaded.snap_bytes;
    let s = if let Some(p) = paged {
        kv_pool::split(p.snaps as u64 * b + p.copied, b, Some(p.snaps))
    } else {
        kv_pool::split(
            cache_bytes(o.prompt_cache_gib, room, held),
            b,
            named(o),
        )
    };
    Kept {
        snaps: s.snaps,
        copied: s.copied,
        snap_bytes: b,
        ..Kept::default()
    }
}

/// The asked cache (16 GiB unless `--prompt-cache-gib` says) whole beside
/// the streams, by the startup plan's arithmetic.
///
/// Upstream: `cuda_kv_pool.zig:150  fn fits`.
#[must_use]
pub fn fits<F: KvFamily>(
    loaded: &LoadedKv,
    o: &KvOpen,
    room: u64,
    window: u64,
    stream_bytes: u64,
) -> bool {
    let want = cache_wanted::<F>(o);
    let rows = window_rows::<F>();
    if let Some(l) = layout(loaded) {
        return kv_pool::holds(
            &l,
            &Budget {
                room,
                engine: 0,
                lanes: o.lanes,
                fixed: o.lanes_fixed,
                cache: want,
                snaps: named(o),
                window: window + rows,
                engine_paged: engine_paged(loaded),
                asked: o.prompt_cache_gib.is_some(),
                ..Budget::default()
            },
        );
    }
    let Ok(n) = admit(
        room,
        stream_bytes,
        loaded.free_streams,
        o.lanes,
        o.lanes_fixed,
    ) else {
        return false;
    };
    room.saturating_sub(stream_bytes * u64::from(n.saturating_sub(loaded.free_streams)))
        >= want
}

/// Plan streams first, then half their remaining room with a 16 GiB floor,
/// unless the cache was explicit.
///
/// Upstream: `cuda_kv_pool.zig:165  pub fn budgetOf`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn budget_of<F: KvFamily>(
    l: &Layout,
    room: u64,
    o: &KvOpen,
    window: u64,
    host_mode: bool,
    engine_paged: bool,
    kept_ppm: u32,
    slots: Option<usize>,
) -> Budget {
    let rows = window_rows::<F>();
    let want = if host_mode { 0 } else { cache_wanted::<F>(o) };
    let mut out = Budget {
        room,
        engine: 0,
        lanes: o.lanes,
        fixed: o.lanes_fixed,
        cache: want,
        snaps: slots.or_else(|| named(o)),
        window: window + rows,
        engine_paged,
        kept_ppm: if host_mode { 0 } else { kept_ppm },
        slots_only: slots.is_some(),
        asked: o.prompt_cache_gib.is_some(),
    };
    if out.asked || host_mode || keeps_no_prompts::<F>() {
        return out;
    }
    let mut probe = out;
    probe.cache = u64::MAX;
    let Ok(all) = kv_pool::plan(l, &probe) else {
        return out;
    };
    let left = if !engine_paged && out.window > 0 {
        room.saturating_sub(
            u64::from(all.lanes - 1).saturating_mul(
                l.fixed_bytes
                    + (l.pages(out.window) + l.run_pages()) as u64 * l.page_bytes(),
            ),
        )
    } else {
        all.snaps as u64 * l.snap_bytes + all.copied + all.kept
    };
    out.cache = cache_bytes(None, left, 0);
    out
}

/// The pool beside the engine's own sequence (in `model`: a window, or on
/// pages its fixed part); `Err(problem)` when it does not fit.
///
/// Upstream: `cuda_kv_pool.zig:194  pub fn plan`.
///
/// # Errors
/// The refusal's words (`NoStream` or `TooMany`).
#[allow(clippy::too_many_arguments)]
pub fn plan<F: KvFamily>(
    l: &Layout,
    room: u64,
    o: &KvOpen,
    window: u64,
    host_mode: bool,
    engine_paged: bool,
    kept_ppm: u32,
    slots: Option<usize>,
) -> Result<Plan, String> {
    let rows = window_rows::<F>();
    let budget = budget_of::<F>(l, room, o, window, host_mode, engine_paged, kept_ppm, slots);
    kv_pool::plan(l, &budget).map_err(|e| {
        let to_gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        match e {
            kv_pool::Error::NoStream => {
                if engine_paged {
                    format!(
                        "the CUDA memory budget fits no stream beside the model: one at a {window}-token window takes {:.2} GiB of KV pages, and the budget leaves {:.2} GiB",
                        to_gib(l.pages(window + rows) as u64 * l.page_bytes()),
                        to_gib(room)
                    )
                } else {
                    "the CUDA memory budget fits no stream beside the model".to_string()
                }
            }
            kv_pool::Error::TooMany => format!(
                "--parallel {} needs {:.2} GiB for its other streams' fixed parts, state runs and a page each, and the CUDA memory budget leaves {:.2} GiB: serve fewer, or free device memory",
                o.lanes,
                to_gib(
                    u64::from(o.lanes - 1)
                        * (l.fixed_bytes + (1 + l.run_pages()) as u64 * l.page_bytes())
                ),
                to_gib(room)
            ),
        }
    })
}

/// The startup line's cache: the asked `TF_KV_SHARE` slots (GLM), those that
/// fit, or over the pool's pages, or `cache`.
///
/// Upstream: `cuda_kv_pool.zig:264  pub fn cacheText`.
#[must_use]
pub fn cache_text(
    over_pages: bool,
    asked: Option<usize>,
    paged: Option<&Plan>,
    l: Option<&Layout>,
    planned: Option<&Budget>,
    cache: &str,
) -> String {
    let Some(n) = asked else {
        return if over_pages {
            ", the prompt cache over the pool's pages".to_string()
        } else {
            cache.to_string()
        };
    };
    let snaps = paged.expect("paged plan for asked slots").snaps;
    let slot = l.expect("layout for asked slots").snap_bytes;
    let to_gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    if snaps > 0 && snaps >= n {
        return format!(
            ", {snaps} kept states' slots ({:.1} GiB) and the prompt cache over the pool's pages",
            to_gib(snaps as u64 * slot)
        );
    }
    let h = kv_pool::holding(
        l.expect("layout for asked slots"),
        planned.expect("budget for asked slots"),
        n,
    );
    let more = match h.0 {
        Some(gib) => format!("--prompt-cache-gib {gib} holds all {n}"),
        None => format!("the room holds {} at any --prompt-cache-gib", h.1),
    };
    if snaps == 0 {
        return format!(
            ", no prompt cache (none of TF_KV_SHARE={n} kept states' slots fit; {more})"
        );
    }
    format!(
        ", {snaps} of TF_KV_SHARE={n} kept states' slots ({:.1} GiB; {more}) and the prompt cache over the pool's pages",
        to_gib(snaps as u64 * slot)
    )
}

/// Upstream's `toGib`: GiB as a float.
#[must_use]
pub fn to_gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::Pool;

    /// A pool whose snapshots and staging are declared, no slots.
    struct Fixture;
    impl KvFamily for Fixture {
        const SNAP_SLOTS: bool = true;
        const SNAP_SAVE: bool = true;
    }
    /// A family without snapshot slots that saves prompt copies.
    struct Copies;
    impl KvFamily for Copies {
        const SNAP_SAVE: bool = true;
    }
    /// A family that keeps no prompts.
    struct Promptless;
    impl KvFamily for Promptless {
        const KEEPS_NO_PROMPTS: bool = true;
    }
    /// A family whose own rows are pages, with 8 window rows.
    struct Owned;
    impl KvFamily for Owned {
        const SNAP_SAVE: bool = true;
        fn window_rows() -> Option<u64> {
            Some(8)
        }
    }
    struct Fixed;
    impl KvFamily for Fixed {
        fn window_rows() -> Option<u64> {
            Some(8)
        }
    }
    struct Dynamic;
    impl KvFamily for Dynamic {
        fn window_rows() -> Option<u64> {
            Some(32)
        }
    }
    struct Empty;
    impl KvFamily for Empty {}

    fn open(lanes: u32) -> KvOpen {
        KvOpen {
            lanes,
            ..KvOpen::default()
        }
    }

    fn loaded_host() -> LoadedKv {
        LoadedKv {
            host_snaps: Some(true),
            snap_bytes: 8 << 20,
            ..LoadedKv::default()
        }
    }

    /// Upstream: `cuda_kv_pool.zig` "a pool's census is in tokens, and a run
    /// shows only where the family needs one".
    #[test]
    fn a_pools_census_is_in_tokens_and_a_run_shows_only_where_the_family_needs_one() {
        let mut p = Pool::init(8, 64);
        let mut l = kv_pool::Lease::default();
        p.promise(&mut l, 3).unwrap();
        let _ = p.take(&mut l).unwrap();
        let plain = census(&Source {
            pool: &p,
            page_tokens: 64,
            run_pages: 0,
        });
        assert_eq!(
            plain,
            Census {
                capacity: 512,
                available: 320,
                reclaimable: 0,
                promised: 128,
                run: None
            }
        );
        assert_eq!(
            census(&Source {
                pool: &p,
                page_tokens: 64,
                run_pages: 4
            })
            .run,
            Some(true)
        );
        assert_eq!(
            census(&Source {
                pool: &p,
                page_tokens: 64,
                run_pages: 8
            })
            .run,
            Some(false)
        );
        p.finish(&mut l);
    }

    /// Upstream: `cuda_kv_pool.zig` "a wrapped family's plan: drafter buffers a
    /// stream, a first window without a free stream".
    #[test]
    fn a_wrapped_familys_plan_drafter_buffers_a_stream_and_a_first_window_without_a_free_stream() {
        let l = Layout {
            fixed_bytes: 10,
            token_bytes: 1,
            page_tokens: 4,
            snap_bytes: 1,
            ..Layout::default()
        };
        let nemotron = served(Some(l), 1, 500, 500, 1000);
        assert_eq!(nemotron.layout.unwrap().fixed_bytes, 10);
        assert_eq!(nemotron.room, 1000);
        let qwen = served(Some(l), 0, 500, 530, 1000);
        assert_eq!(qwen.layout.unwrap().fixed_bytes, 40);
        assert_eq!(qwen.room, 470);
        assert_eq!(served(None, 0, 1, 2, 3).layout, None);
    }

    /// Upstream: `cuda_kv_pool.zig` "the startup line names TF_KV_SHARE's
    /// slots, and when the cache holds fewer, how many of how many and the
    /// cache for all".
    #[test]
    fn the_startup_line_names_tf_kv_shares_slots_and_when_fewer_how_many_of_how_many() {
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1,
            page_tokens: 64,
            snap_bytes: 180 << 20,
            ..Layout::default()
        };
        let p = Plan {
            lanes: 2,
            snaps: 16,
            copied: 0,
            pages: 100,
            ..Plan::default()
        };
        let roomy = Budget {
            room: 64 << 30,
            engine: 0,
            lanes: 2,
            cache: 16 << 30,
            snaps: Some(16),
            slots_only: true,
            ..Budget::default()
        };
        assert_eq!(
            cache_text(true, Some(16), Some(&p), Some(&l), Some(&roomy), ", own"),
            ", 16 kept states' slots (2.8 GiB) and the prompt cache over the pool's pages"
        );
        let mut some = p;
        some.snaps = 13;
        assert_eq!(
            cache_text(true, Some(16), Some(&some), Some(&l), Some(&roomy), ", own"),
            ", 13 of TF_KV_SHARE=16 kept states' slots (2.3 GiB; --prompt-cache-gib 3 holds all 16) and the prompt cache over the pool's pages"
        );
        let mut tight = roomy;
        tight.room = (12 << 30) / 5;
        assert_eq!(
            cache_text(true, Some(16), Some(&some), Some(&l), Some(&tight), ", own"),
            ", 13 of TF_KV_SHARE=16 kept states' slots (2.3 GiB; the room holds 13 at any --prompt-cache-gib) and the prompt cache over the pool's pages"
        );
        let mut strip = tight;
        strip.room = 2976 << 20;
        some.snaps = 15;
        assert_eq!(
            cache_text(true, Some(16), Some(&some), Some(&l), Some(&strip), ", own"),
            ", 15 of TF_KV_SHARE=16 kept states' slots (2.6 GiB; --prompt-cache-gib 3 holds all 16) and the prompt cache over the pool's pages"
        );
        some.snaps = 0;
        assert_eq!(
            cache_text(true, Some(16), Some(&some), Some(&l), Some(&roomy), ", own"),
            ", no prompt cache (none of TF_KV_SHARE=16 kept states' slots fit; --prompt-cache-gib 3 holds all 16)"
        );
        tight.room = 100 << 20;
        assert_eq!(
            cache_text(true, Some(16), Some(&some), Some(&l), Some(&tight), ", own"),
            ", no prompt cache (none of TF_KV_SHARE=16 kept states' slots fit; the room holds 0 at any --prompt-cache-gib)"
        );
        assert_eq!(
            cache_text(true, None, Some(&p), Some(&l), Some(&roomy), ", own"),
            ", the prompt cache over the pool's pages"
        );
        assert_eq!(
            cache_text(false, None, None, None, None, ", own"),
            ", own"
        );
    }

    /// Upstream: `cuda_kv_pool.zig` "kv merge: a host cache spends no device
    /// snapshot slots or copied-row budget".
    #[test]
    fn a_host_cache_spends_no_device_snapshot_slots_or_copied_row_budget() {
        let loaded = LoadedKv {
            host_snaps: Some(true),
            snap_bytes: 8 << 20,
            ..LoadedKv::default()
        };
        let o = KvOpen {
            lanes: 4,
            prompt_cache_gib: Some(1.0),
            ..KvOpen::default()
        };
        let k = kept::<Fixture>(&loaded, None, &o, 256 << 20, 0, 1 << 30, host::<Fixture>(&loaded));
        assert_eq!(k.snaps, 0);
        assert_eq!(k.copied, 1 << 30);
        assert!(!k.device);
    }

    /// Upstream: `cuda_kv_pool.zig` "kv merge: an integrated GPU's host-budget
    /// cache names device memory, unless the disk tier keeps it on the host".
    #[test]
    fn an_integrated_gpus_host_budget_cache_names_device_memory_unless_disk_keeps_it_on_host() {
        let loaded = LoadedKv {
            host_snaps: Some(true),
            device_snaps: true,
            snap_bytes: 8 << 20,
            ..LoadedKv::default()
        };
        let o = KvOpen {
            lanes: 4,
            prompt_cache_gib: Some(8.0),
            ..KvOpen::default()
        };
        let k = kept::<Copies>(&loaded, None, &o, 256 << 20, 0, 8 << 30, true);
        assert!(k.host && k.device);
        let mut learning = o;
        learning.learn = true;
        learning.learn_conversations = true;
        let disk = kept::<Copies>(&loaded, None, &learning, 256 << 20, 0, 8 << 30, true);
        assert!(disk.host && !disk.device);
        assert_eq!(disk.snap_bytes, 0);
    }

    /// Upstream: `cuda_kv_pool.zig` "kv merge: host armed-state staging is
    /// reserved once before planning the page pool".
    #[test]
    fn host_armed_state_staging_is_reserved_once_before_planning_the_page_pool() {
        let loaded = loaded_host();
        assert_eq!(staging_bytes::<Fixture>(&loaded, 1 << 30), 8 << 20);
        assert_eq!(staging_bytes::<Fixture>(&loaded, 0), 0);
    }

    /// Upstream: `cuda_kv_pool.zig` "kv pages: a family without snapshot slots
    /// keeps the paged plan's cache, not what window-sized streams leave".
    #[test]
    fn a_family_without_snapshot_slots_keeps_the_paged_plans_cache() {
        let l = Layout {
            fixed_bytes: 180 << 20,
            token_bytes: 13_056,
            page_tokens: 512,
            snap_bytes: 0,
            ..Layout::default()
        };
        let p = kv_pool::plan(
            &l,
            &Budget {
                room: 40 << 30,
                engine: 0,
                lanes: 4,
                cache: 16 << 30,
                ..Budget::default()
            },
        )
        .unwrap();
        let o = KvOpen {
            lanes: 4,
            ..KvOpen::default()
        };
        let k = kept::<Copies>(&LoadedKv::default(), Some(&p), &o, 40 << 30, 3 * (12 << 30), 0, false);
        assert_eq!(k.copied, 16 << 30);
        assert_eq!(k.snaps, 0);
        assert_eq!(
            kept::<Copies>(&LoadedKv::default(), None, &o, 40 << 30, 3 * (12 << 30), 0, false).copied,
            4 << 30
        );
    }

    /// Upstream: `cuda_kv_pool.zig` "kv pages: an engine whose own rows are
    /// pages plans a window of them first, refuses a room under it, and says
    /// so".
    #[test]
    fn an_engine_whose_own_rows_are_pages_plans_a_window_first_and_refuses_a_room_under_it() {
        let l = Layout {
            fixed_bytes: 180 << 20,
            token_bytes: 13_056,
            page_tokens: 512,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = KvOpen {
            lanes: 4,
            prompt_cache_gib: Some(4.0),
            ..KvOpen::default()
        };
        let with_layout = LoadedKv {
            layout: Some(l),
            engine_paged: true,
            ..LoadedKv::default()
        };
        assert!(engine_paged(&with_layout));
        assert!(!engine_paged(&LoadedKv {
            layout: Some(l),
            ..LoadedKv::default()
        }));
        let p = plan::<Owned>(&l, 40 << 30, &o, 8192, false, true, 0, None).unwrap();
        assert_eq!(p.lanes, 4);
        assert_eq!(p.pages, 4 * 17);
        let floor = 17 * l.page_bytes();
        let why = plan::<Owned>(&l, floor - 1, &o, 8192, false, true, 0, None).unwrap_err();
        assert!(why.contains("8192-token window"), "{why}");
        let room = 4 * floor + 3 * (180 << 20) + (16 << 30);
        let loaded = LoadedKv {
            layout: Some(l),
            engine_paged: true,
            free_streams: 1,
            ..LoadedKv::default()
        };
        let unasked = open(4);
        assert!(fits::<Owned>(&loaded, &unasked, room, 8192, 0));
        assert!(!fits::<Owned>(&loaded, &unasked, room - 1, 8192, 0));
        let each = (180 << 20) + l.page_bytes();
        assert!(fits::<Owned>(&loaded, &o, floor + 3 * each + (4 << 30), 8192, 0));
        assert!(!fits::<Owned>(
            &loaded,
            &o,
            floor + 3 * each + (4 << 30) - 1,
            8192,
            0
        ));
    }

    /// Upstream: `cuda_kv_pool.zig` "CUDA cache default scales pool copies
    /// after full stream windows without cutting lanes".
    #[test]
    fn cuda_cache_default_scales_pool_copies_after_full_stream_windows_without_cutting_lanes() {
        let gib: u64 = 1 << 30;
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1 << 20,
            page_tokens: 1,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = open(8);
        let b = budget_of::<Empty>(&l, 88 * gib, &o, 6144, false, true, 0, None);
        let p = kv_pool::plan(&l, &b).unwrap();
        assert_eq!(p.lanes, 8);
        assert_eq!(b.cache, 20 * gib);
        assert_eq!(p.copied, 20 * gib);
        let mut explicit = o.clone();
        explicit.prompt_cache_gib = Some(8.0);
        assert_eq!(
            budget_of::<Empty>(&l, 88 * gib, &explicit, 6144, false, true, 0, None).cache,
            8 * gib
        );
        explicit.prompt_cache_gib = Some(0.0);
        assert_eq!(
            budget_of::<Empty>(&l, 88 * gib, &explicit, 6144, false, true, 0, None).cache,
            0
        );
    }

    /// Upstream: `cuda_kv_pool.zig` "CUDA cache default leaves seven full
    /// windows beside an unpaged engine".
    #[test]
    fn cuda_cache_default_leaves_seven_full_windows_beside_an_unpaged_engine() {
        let gib: u64 = 1 << 30;
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1 << 20,
            page_tokens: 1,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = open(8);
        let b = budget_of::<Empty>(&l, 88 * gib, &o, 8192, false, false, 0, None);
        let p = kv_pool::plan(&l, &b).unwrap();
        assert_eq!(p.lanes, 8);
        assert_eq!(b.cache, 16 * gib);
        assert_eq!(p.pages, 7 * 8192);
        assert_eq!(p.copied, 16 * gib);
    }

    /// Upstream: `cuda_kv_pool.zig` "CUDA cache default uses half of unpaged
    /// room when it exceeds the floor".
    #[test]
    fn cuda_cache_default_uses_half_of_unpaged_room_when_it_exceeds_the_floor() {
        let gib: u64 = 1 << 30;
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1 << 20,
            page_tokens: 1,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = open(8);
        let b = budget_of::<Empty>(&l, 104 * gib, &o, 8192, false, false, 0, None);
        let p = kv_pool::plan(&l, &b).unwrap();
        assert_eq!(b.cache, 24 * gib);
        assert_eq!(p.lanes, 8);
        assert_eq!(p.pages, 7 * 8192);
        assert_eq!(p.copied, 24 * gib);
    }

    /// Upstream: `cuda_kv_pool.zig` "CUDA cache default leaves no copies when
    /// unpaged windows use all room".
    #[test]
    fn cuda_cache_default_leaves_no_copies_when_unpaged_windows_use_all_room() {
        let gib: u64 = 1 << 30;
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1 << 20,
            page_tokens: 1,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = open(8);
        let b = budget_of::<Empty>(&l, 56 * gib, &o, 8192, false, false, 0, None);
        let p = kv_pool::plan(&l, &b).unwrap();
        assert_eq!(b.cache, 0);
        assert_eq!(p.lanes, 8);
        assert_eq!(p.pages, 7 * 8192);
        assert_eq!(p.copied, 0);
    }

    /// Upstream: `cuda_kv_pool.zig` "kv pages: a family that keeps no prompts
    /// plans no cache, so its streams take the pages one would have".
    #[test]
    fn a_family_that_keeps_no_prompts_plans_no_cache_so_its_streams_take_the_pages() {
        let gib: u64 = 1 << 30;
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1 << 20,
            page_tokens: 1,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = open(8);
        for (engine_paged, room, window) in [(true, 88 * gib, 6144), (false, 104 * gib, 8192)] {
            assert!(budget_of::<Empty>(&l, room, &o, window, false, engine_paged, 0, None).cache > 0);
            assert_eq!(
                budget_of::<Promptless>(&l, room, &o, window, false, engine_paged, 0, None).cache,
                0
            );
            let plain = plan::<Empty>(&l, room, &o, window, false, engine_paged, 0, None).unwrap();
            let none =
                plan::<Promptless>(&l, room, &o, window, false, engine_paged, 0, None).unwrap();
            assert!(plain.copied > 0 && none.copied == 0 && none.kept == 0 && none.taken == 0);
            assert!(none.pages >= plain.pages);
            assert_eq!(plain.lanes, none.lanes);
        }
        let tight = Layout {
            fixed_bytes: 180 << 20,
            token_bytes: 13_056,
            page_tokens: 512,
            snap_bytes: 0,
            ..Layout::default()
        };
        for paged in [true, false] {
            let loaded = LoadedKv {
                layout: Some(tight),
                engine_paged: paged,
                free_streams: 1,
                ..LoadedKv::default()
            };
            assert!(fits::<Promptless>(&loaded, &o, 3 << 29, 8192, 0));
            assert!(!fits::<Empty>(&loaded, &o, 3 << 29, 8192, 0));
        }
    }

    /// Upstream: `cuda_kv_pool.zig` "KV admission: a refusal prices the running
    /// states beside the fixed part and KV page".
    #[test]
    fn kv_admission_refusal_prices_the_running_states_beside_the_fixed_part_and_kv_page() {
        let l = Layout {
            fixed_bytes: 1 << 30,
            token_bytes: 1 << 28,
            page_tokens: 4,
            snap_bytes: 1,
            run_bytes: 1 << 30,
            ..Layout::default()
        };
        let o = KvOpen {
            lanes: 2,
            lanes_fixed: true,
            prompt_cache_gib: Some(0.0),
            ..KvOpen::default()
        };
        let why = plan::<Empty>(&l, 2 << 30, &o, 8, false, false, 0, None).unwrap_err();
        assert!(why.contains("needs 3.00 GiB"), "{why}");
        assert!(why.contains("state runs"), "{why}");
    }

    /// Upstream: `cuda_kv_pool.zig` "KV pool plan: a family's load-set window
    /// rows before its build constant, and none without either".
    #[test]
    fn a_familys_load_set_window_rows_come_before_its_build_constant_and_none_without_either() {
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1 << 20,
            page_tokens: 1,
            snap_bytes: 0,
            ..Layout::default()
        };
        let o = KvOpen {
            lanes: 8,
            prompt_cache_gib: Some(0.0),
            ..KvOpen::default()
        };
        assert_eq!(
            budget_of::<Fixed>(&l, 88 << 30, &o, 8192, false, false, 0, None).window,
            8192 + 8
        );
        assert_eq!(
            budget_of::<Dynamic>(&l, 88 << 30, &o, 8192, false, false, 0, None).window,
            8192 + 32
        );
        assert_eq!(
            budget_of::<Empty>(&l, 88 << 30, &o, 8192, false, false, 0, None).window,
            8192
        );
    }

    /// Port-added walk: `cache_bytes`'s floor/sentinel and explicit values.
    #[test]
    fn cache_bytes_matches_the_floor_sentinel_and_explicit_values() {
        let gib: u64 = 1 << 30;
        assert_eq!(cache_bytes(None, u64::MAX, 0), 16 * gib);
        assert_eq!(cache_bytes(None, 88 * gib, 8 * gib), 40 * gib);
        assert_eq!(cache_bytes(None, 56 * gib, 56 * gib), 0);
        assert_eq!(cache_bytes(Some(8.0), 88 * gib, 8 * gib), 8 * gib);
        assert_eq!(cache_bytes(Some(0.0), 88 * gib, 8 * gib), 0);
        assert_eq!(cache_bytes(Some(100.0), 88 * gib, 8 * gib), 80 * gib);
    }

    /// Port-added walk: `kept`'s host path keeps the named slot ceiling, and
    /// `keep = 0` reserves no host budget.
    #[test]
    fn kept_host_mode_keeps_the_named_ceiling_and_keep_zero_reserves_no_host_budget() {
        let loaded = loaded_host();
        let mut o = open(4);
        o.keep = Some(2);
        o.learn_conversations = true;
        o.learn = true;
        let k = kept::<Fixture>(&loaded, None, &o, 0, 0, 8 << 30, true);
        assert_eq!(k.most, 2);
        assert_eq!(k.copied, 8 << 30);
        assert!(!k.device);
        o.keep = Some(0);
        let none = kept::<Fixture>(&loaded, None, &o, 0, 0, 8 << 30, true);
        assert_eq!(none.copied, 0);
        assert_eq!(none.snap_bytes, 0);
        assert_eq!(none.most, 0);
    }
}
