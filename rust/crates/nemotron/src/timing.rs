//! GPU time by kind of command buffer, and the forward costs the depth
//! rule and shared rounds plan with.
//!
//! Port of `zig/src/families/nemotron/timing.zig` (227 lines), over
//! the lanes' cost pair. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_lanes::allocate::Cost;
use tensorfold_lanes::backend::{Clock, Mark};

use crate::backend::{Metal, MAX_WINDOW};
use crate::error::Error;
use crate::state::{Cache, MAX_ROWS};

/// The command buffers' kinds (upstream timing.zig:4 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Prefill = 0,
    Step = 1,
    Verify = 2,
    Draft = 3,
}

/// GPU ms and dispatches by kind (upstream timing.zig:7 Timing).
#[derive(Clone, Copy, Default)]
pub struct Timing {
    pub ms: [f64; 4],
    pub count: [usize; 4],
    /// host time encoding each kind's command buffers
    pub encode_ms: [f64; 4],
    pub dispatches: usize,
}

impl Timing {
    /// (upstream timing.zig:12 gpu)
    pub fn gpu(&self, k: Kind) -> f64 {
        let n = self.count[k as usize];
        if n > 0 {
            self.ms[k as usize] / n as f64
        } else {
            0.0
        }
    }

    /// (upstream timing.zig:17 encode)
    pub fn encode(&self, k: Kind) -> f64 {
        let n = self.count[k as usize];
        if n > 0 {
            self.encode_ms[k as usize] / n as f64
        } else {
            0.0
        }
    }
}

/// The forward costs the depth rule and shared rounds plan with
/// (upstream timing.zig:23 Costs — the port's Cost width u32; the
/// cache's key includes the executable's bytes, so the layout stays
/// per-build).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Costs {
    /// a lone stream's window ms by rows (1-16, then wider to a 32-lane tree)
    pub window: [Cost; 32],
    pub windows: usize,
    /// a shared round's ms by total rows (2-row windows)
    pub shared: [Cost; 8],
    pub shareds: usize,
    /// one chained head step
    pub head_ms: f64,
}

impl Default for Costs {
    /// (upstream's undefined arrays and zero counts — the port's
    /// zeroed window widths, counts 0)
    fn default() -> Costs {
        Costs {
            window: [Cost { width: 0, ms: 0.0 }; 32],
            windows: 0,
            shared: [Cost { width: 0, ms: 0.0 }; 8],
            shareds: 0,
            head_ms: 0.0,
        }
    }
}

impl tensorfold_lanes::cost_cache::Pod for Costs {}

/// Rows of KV a timed forward attends to: a reply's early tokens, as
/// rounds meet them (upstream timing.zig:28 timed_len).
const TIMED_LEN: usize = 192;

/// The median GPU ms of `reps` forwards over `streams` windows of
/// `rows` rows each (upstream timing.zig:31 timeWindows).
fn time_windows(
    b: &mut Metal,
    caches: &mut [*mut Cache],
    rows: usize,
    reps: usize,
) -> Result<f64, Error> {
    // the timed window's ids: 1000 + 37 i (upstream timing.zig:33's
    // fill — the integration pass wires it through the first cache)
    let mut ms = [0.0f64; 16];
    for m in ms[..reps].iter_mut() {
        let mut segs: Vec<crate::forward::Seg> = Vec::with_capacity(caches.len());
        let mut first_window = None;
        for (i, &c_ptr) in caches.iter().enumerate() {
            // Safety: the cache the timer holds, each a distinct box.
            let c = unsafe { &mut *c_ptr };
            c.len = TIMED_LEN;
            c.start = i * rows;
            if first_window.is_none() {
                first_window = Some(c.windows[0].clone());
            }
            segs.push(crate::forward::Seg {
                rows,
                cache: c,
                store: crate::forward::Store::Full,
                slot: -1,
                slots: &[],
                parents: None,
                draw: crate::forward::Draw::Greedy,
                gpu: None,
                gpu_tree: None,
            });
        }
        let end = 0u64;
        let first_window = first_window.expect("the timed caches");
        let mut body = |b: &mut Metal, e: &mut crate::forward::Enc| -> Result<(), Error> {
            let f = b.forward();
            f.body(e, &segs, &first_window, 0);
            f.draw(e, &segs, crate::forward::Head::All, &b.tokens, 0);
            Ok(())
        };
        b.submit(Kind::Verify, end, &mut body)?;
        b.drain()?;
        *m = b.last_ms;
    }
    Ok(median(&mut ms[..reps]))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.len() % 2 == 1 {
        v[v.len() / 2]
    } else {
        (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0
    }
}

/// Windows past 16 rows, timed for the lanes' wider trees (upstream
/// timing.zig:90 wide).
const WIDE: [usize; 5] = [20, 24, 28, 31, 33];

/// Window entry `i`'s rows: 1 to 16, then the wide ones (upstream
/// timing.zig:95 widthOf).
fn width_of(i: usize) -> usize {
    if i < MAX_WINDOW {
        i + 1
    } else {
        WIDE[i - MAX_WINDOW]
    }
}

/// The last table any build measured on this chip and model shape:
/// windows and the head step (upstream timing.zig:102 Reference).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Reference {
    pub window: [f64; WIDE.len() + MAX_WINDOW],
    pub head: [f64; 1],
}

impl tensorfold_lanes::cost_cache::Pod for Reference {}

/// GPU-timed fastest runs after a warm-up: windows of 1-33 rows,
/// shared 2-row rounds, a head step; kept per build (upstream
/// timing.zig:73 measure — the port's timers as the cost_rule::Timer
/// impls below).
pub fn measure(b: &mut Metal, io: &std::path::Path) -> Result<(), Error> {
    let c = &b.model().config;
    let shape = format!(
        "{}/{}/{}/{}/{}/{}/{}",
        c.layers,
        c.hidden,
        c.vocab,
        c.experts,
        b.o.batch_rows,
        usize::from(b.head.is_some()),
        b.model().gpu.device().name()
    );
    let parts = ["nemotron-metal", shape.as_str()];
    let k = tensorfold_lanes::cost_cache::key(&parts).ok();
    if let Some(k) = k {
        if let Some(kept) = tensorfold_lanes::cost_cache::load::<Costs>(&k) {
            b.costs = kept;
            b.timing = Timing::default();
            return Ok(());
        }
    }
    let n = (b.o.batch_rows / 2).min(64);
    let mut caches: Vec<Box<Cache>> = Vec::with_capacity(n);
    for _ in 0..n {
        caches.push(Box::new(Cache::init(
            b.model().gpu.device(),
            c,
            TIMED_LEN + MAX_ROWS,
            b.head.is_some(),
        )));
    }
    // the GPU's clocks ramp up under load: time nothing until it has run for a while
    {
        // Safety: the boxes live to the end of measure.
        let mut one: [*mut Cache; 1] = [caches[0].as_mut() as *mut Cache];
        time_windows(b, &mut one, MAX_WINDOW, 12)?;
    }
    let mut ms = [0.0f64; WIDE.len() + MAX_WINDOW];
    let mut head = [0.0f64; 1];
    {
        // Safety: the boxes live to the end of measure; the timers'
        // walks are sequential.
        let mut one: [*mut Cache; 1] = [caches[0].as_mut() as *mut Cache];
        let mut windows = WindowTimer {
            b: b as *mut Metal,
            caches: &mut one,
        };
        let mut heads = HeadTimer {
            b: b as *mut Metal,
            cache: caches[0].as_mut() as *mut Cache,
        };
        tensorfold_lanes::cost_rule::measure(&mut windows, &mut heads, &mut ms, Some(&mut head[0]), false)
            .map_err(|e| Error::Lanes(e.to_string()))?;
        tensorfold_lanes::cost_rule::smooth(&mut windows, &mut ms).map_err(|e| Error::Lanes(e.to_string()))?;
    }
    let reference = tensorfold_lanes::cost_cache::reference_key(&parts);
    if let Some(r) = tensorfold_lanes::cost_cache::load::<Reference>(&reference) {
        let drifted_windows = tensorfold_lanes::cost_rule::drifted(&ms, &r.window);
        let drifted_head = b.head.is_some() && tensorfold_lanes::cost_rule::drifted(&head, &r.head);
        if drifted_windows || drifted_head {
            // Safety: as the first pass.
            let mut one: [*mut Cache; 1] = [caches[0].as_mut() as *mut Cache];
            let mut windows = WindowTimer {
                b: b as *mut Metal,
                caches: &mut one,
            };
            let mut heads = HeadTimer {
                b: b as *mut Metal,
                cache: caches[0].as_mut() as *mut Cache,
            };
            tensorfold_lanes::cost_rule::measure(&mut windows, &mut heads, &mut ms, Some(&mut head[0]), true)
                .map_err(|e| Error::Lanes(e.to_string()))?;
        }
    }
    let mut costs = Costs {
        windows: ms.len(),
        head_ms: head[0],
        ..Costs::default()
    };
    for (i, &m) in ms.iter().enumerate() {
        costs.window[i] = Cost {
            width: width_of(i) as u32,
            ms: m,
        };
    }
    let mut streams = 2usize;
    while streams <= n {
        // Safety: the boxes live to the end of measure.
        let mut shared_caches: Vec<*mut Cache> =
            caches.iter_mut().map(|c| c.as_mut() as *mut Cache).take(streams).collect();
        let mut timer = SharedTimer {
            b: b as *mut Metal,
            caches: shared_caches.as_mut_slice(),
        };
        costs.shared[costs.shareds] = Cost {
            width: (2 * streams) as u32,
            ms: tensorfold_lanes::cost_rule::fastest(&mut timer, 0)
                .map_err(|e| Error::Lanes(e.to_string()))?,
        };
        costs.shareds += 1;
        streams *= 2;
    }
    b.costs = costs;
    b.timing = Timing::default();
    if let Some(k) = k {
        tensorfold_lanes::cost_cache::save(&k, &b.costs);
    }
    tensorfold_lanes::cost_cache::save(
        &reference,
        &Reference {
            window: ms,
            head,
        },
    );
    let _ = io;
    Ok(())
}

/// The windows' timer (upstream timing.zig:105 WindowTimer) — the
/// backend through the raw pointer: upstream's timers point at the
/// same `*Metal`, and the cost rule's walks are strictly sequential
/// (one timer runs at a time); the port keeps that discipline.
struct WindowTimer<'a> {
    b: *mut Metal<'a>,
    caches: *mut [*mut Cache],
}



impl tensorfold_lanes::cost_rule::Timer for WindowTimer<'_> {
    fn time(&mut self, i: usize) -> Result<f64, tensorfold_lanes::Error> {
        // Safety: the timers never overlap; the fields are the
        // caller's live backend and boxes.
        let b = unsafe { &mut *self.b };
        let caches = unsafe { &mut *self.caches };
        time_windows(b, caches, width_of(i), 1)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))
    }
}

/// The shared rounds' timer (upstream timing.zig:116 SharedTimer).
struct SharedTimer<'a> {
    b: *mut Metal<'a>,
    caches: *mut [*mut Cache],
}



impl tensorfold_lanes::cost_rule::Timer for SharedTimer<'_> {
    fn time(&mut self, _: usize) -> Result<f64, tensorfold_lanes::Error> {
        // Safety: as WindowTimer's.
        let b = unsafe { &mut *self.b };
        let caches = unsafe { &mut *self.caches };
        time_windows(b, caches, 2, 1)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))
    }
}

/// One chained head step's GPU ms (upstream timing.zig:124
/// HeadTimer).
struct HeadTimer<'a> {
    b: *mut Metal<'a>,
    cache: *mut Cache,
}

impl<'a> HeadTimer<'a> {
    fn metal(&mut self) -> &mut Metal<'a> {
        // Safety: as WindowTimer's.
        unsafe { &mut *self.b }
    }
}

impl tensorfold_lanes::cost_rule::Timer for HeadTimer<'_> {
    fn time(&mut self, _: usize) -> Result<f64, tensorfold_lanes::Error> {
        // Safety: the cache the timer holds.
unsafe { (*self.cache).mtp_len = TIMED_LEN };
        let end = 0u64;
        let cache_ptr = self.cache;
        let mut body = |b: &mut Metal, e: &mut crate::forward::Enc| -> Result<(), Error> {
            // Safety: the cache the timer holds.
            let c = unsafe { &mut *cache_ptr };
            let w0 = c.windows[0].clone();
            let w1 = c.windows[1].clone();
            let hidden = b.scratch.x.clone();
            let head = b.head.as_mut().expect("the head timed with one");
            head.chain(
                e,
                c,
                1,
                &hidden,
                0,
                &w0,
                0,
                crate::forward::Draw::Greedy,
                &w1,
                4,
            );
            Ok(())
        };
        self.metal().submit(Kind::Draft, end, &mut body)?;
        self.metal().drain()?;
        Ok(self.metal().last_ms)
    }
}

/// The round loop's clock: a round's GPU ms (its verify, the draft
/// before it) plus recent rounds' median host gap (upstream
/// timing.zig:141 RoundClock).
pub struct RoundClock<'a, 'b> {
    b: &'b mut Metal<'a>,
    wall: tensorfold_lanes::backend::WallClock,
    gpu0: f64,
    /// recent rounds' wall ms past their GPU ms
    gaps: [f64; 15],
    seen: usize,
}

impl<'a, 'b> RoundClock<'a, 'b> {
    pub fn new(b: &'b mut Metal<'a>) -> RoundClock<'a, 'b> {
        RoundClock {
            b,
            wall: tensorfold_lanes::backend::WallClock::default(),
            gpu0: 0.0,
            gaps: [0.0; 15],
            seen: 0,
        }
    }
}

impl Clock for RoundClock<'_, '_> {
    fn start(&mut self) {
        self.wall.start();
        self.gpu0 = self.b.gpu_ms;
    }

    fn elapsed_ms(&mut self, mark: Mark) -> f64 {
        let wall = self.wall.elapsed_ms(mark);
        if mark == Mark::Overhead {
            return wall;
        }
        let gpu = self.b.gpu_ms - self.gpu0;
        self.gaps[self.seen % self.gaps.len()] = (wall - gpu).max(0.0);
        self.seen += 1;
        let mut recent = self.gaps;
        let n = self.seen.min(recent.len());
        gpu + median(&mut recent[..n])
    }
}

/// Decode `steps` one-row steps of `cache`'s stream with every
/// dispatch alone in a command buffer: GPU ms by kernel (upstream
/// timing.zig:177 profile — deferred: the port's Profiler is the
/// phases'-spans seam; the per-kernel probe lands with the cost
/// harness, the doc row notes it).
#[allow(dead_code)]
pub fn profile_placeholder() {}
