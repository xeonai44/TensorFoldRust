//! The boot calibration over any backend: the measurement and its storage
//! given a Target, a Pass and a clock.
//!
//! Port of `zig/src/families/deepseek_v41/calib_lanes.zig` (266 lines) and
//! the two host walks in `calib_pass_test.zig` (:136, :149). The Zig
//! `Device`'s raw-pointer vtable becomes generic `Target`/`Pass` plus safe
//! hook closures; no GPU code is touched.

use std::path::Path;

use tensorfold_core::environment_read::Process;

use crate::draft_calib_env::{self as calib_env, Knobs, Record, Shape as Want};
use crate::draft_calib_measure::{self as cm, Method};
use crate::draft_costs::Costs;
use crate::draft_dspark::{self as dspark, Shape};
use crate::draft_iface::{Ask, Pass, Proposal, Segment, Target};
use crate::phases;

/// Untimed and timed passes run back to back for the pass's entry
/// (upstream `steady_warm` / `steady_reps`).
const STEADY_WARM: usize = 1;
const STEADY_REPS: usize = 5;

/// Prompt rows prefilled in the first slot.
pub const PREFIX_ROWS: usize = 4;

/// The boot calibration's refusals (upstream's error names plus wrapped
/// module/backend failures).
#[derive(Debug)]
pub enum Error {
    CalibPrompt,
    CalibContext,
    CalibBlock,
    CalibPlan,
    CalibFollower,
    CalibImplausible,
    Measure(cm::Error),
    Env(calib_env::Error),
    Backend(tensorfold_lanes::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::CalibPrompt => f.write_str("CalibPrompt"),
            Error::CalibContext => f.write_str("CalibContext"),
            Error::CalibBlock => f.write_str("CalibBlock"),
            Error::CalibPlan => f.write_str("CalibPlan"),
            Error::CalibFollower => f.write_str("CalibFollower"),
            Error::CalibImplausible => f.write_str("CalibImplausible"),
            Error::Measure(e) => e.fmt(f),
            Error::Env(e) => e.fmt(f),
            Error::Backend(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<cm::Error> for Error {
    fn from(e: cm::Error) -> Self {
        Error::Measure(e)
    }
}

impl From<calib_env::Error> for Error {
    fn from(e: calib_env::Error) -> Self {
        Error::Env(e)
    }
}

impl From<tensorfold_lanes::Error> for Error {
    fn from(e: tensorfold_lanes::Error) -> Self {
        Error::Backend(e)
    }
}

/// The measurement's result (`calib_lanes.zig:22  Measured`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Measured {
    pub costs: Costs,
    /// rank 0's rows 1..rows as kept (the lower of sweep and recheck), ms
    pub kept: [f64; cm::MAX_ROWS],
    pub rows: u32,
    /// slots the windows used, timed runs
    pub n: u32,
    pub runs: usize,
    /// runs timed (the plan's, less those a spent budget dropped, and untimed warm-ups)
    pub timed: usize,
    /// the drafter's ingest of a few committed rows within the pass, fastest timed run, ms (0: not timed apart)
    pub ingest_ms: f64,
    /// the same ingest the first time after the windows, ms
    pub ingest_first_ms: f64,
    /// prompt rows run into slots, and the windows (untimed warm-ups included) the measurement ran
    pub prefill_rows: u32,
    pub windows: usize,
    /// seconds in the prompt's prefills and in the timed runs
    pub prefill_s: f64,
    pub runs_s: f64,
}

/// `boot`'s result: the measured table and the stored entry's path (null when nothing was stored).
#[derive(Clone, Debug, PartialEq)]
pub struct Boot {
    pub costs: Costs,
    pub path: Option<String>,
}

/// The calibration hook closure shapes.
pub type MarkHook = Box<dyn FnMut() -> Result<u64, Error>>;
pub type GatherHook = Box<dyn FnMut(&[i64], &mut [i64]) -> Result<(), Error>>;
pub type PendingHook = Box<dyn FnMut(u32) -> bool>;
pub type DropHook = Box<dyn FnMut(u32) -> Result<(), Error>>;
pub type DetachHook = Box<dyn FnMut()>;
pub type IngestHook = Box<dyn FnMut(u32) -> Result<(), Error>>;

/// A backend's calibration hooks: its target and pass, plain numbers, every
/// rank's clock and the slot chores. Upstream's function pointers become
/// boxed closures and `Target`/`Pass` generic parameters; `pass` is optional
/// as upstream's nullable vtable slot.
pub struct Device<T: Target, P: Pass> {
    pub target: T,
    pub pass: Option<P>,
    pub slots: u32,
    pub limit: u64,
    /// a timed window's rows at most
    pub rows: u32,
    pub world: u32,
    pub vocab: u32,
    pub shape: Shape,
    /// a timed run's start or end on every rank (ns): the leader marks, each rank syncs and reads its clock
    pub mark: MarkHook,
    /// every rank's samples (`ours`, ns) into `all` [world][ours.len]
    pub gather: GatherHook,
    /// the slot's prefill left a verify tail pending
    pub has_pending: PendingHook,
    /// a timed window's rows dropped, the slot's text kept
    pub drop_window: DropHook,
    /// swaps the session store out for the run and back after it (null: no store)
    pub detach: Option<DetachHook>,
    /// the committed rows a pass ingests first, inside a timed pass (null: the pass is its proposal alone)
    pub ingest: Option<IngestHook>,
    /// the shared windows timed past `rows`, ascending
    pub wide: Vec<u32>,
    /// the timing method where no knob names one
    pub base: Method,
    /// the measured table is written to the calibration directory
    pub store: bool,
}

/// The calibration prompt (rank 0): the calibration text's ids over the
/// checkpoint's tokenizer (upstream `promptOf`, calib_lanes.zig:80).
///
/// Labelled adaptation: allocator/io are omitted; a missing or unreadable
/// tokenizer logs only outside tests and falls back to the fixed ids.
#[must_use]
pub fn prompt_of(dir: &Path, vocab: u32) -> Vec<u32> {
    let tok_dir = std::env::var("TF_DSV41_GRAMMAR_TOKENIZER")
        .ok()
        .unwrap_or_else(|| dir.to_string_lossy().into_owned());
    match crate::tokenizer::Tokenizer::load(&tok_dir) {
        Ok(tok) => {
            let mut ids = tok.encode_all(cm::TEXT.as_bytes());
            let mut fb = [0u32; 64];
            cm::prompt_ids(&mut ids, vocab, &mut fb).to_vec()
        }
        Err(e) => {
            if !cfg!(test) {
                eprintln!("calibration: no tokenizer in {tok_dir} ({e}); the fixed fallback ids");
            }
            let mut fb = [0u32; 64];
            cm::fallback_ids(vocab, &mut fb).to_vec()
        }
    }
}

/// Rank 0: the measurement on the loaded engine (upstream `measure`,
/// calib_lanes.zig:97).
///
/// # Errors
/// The calibration refusals, a plan/sample refusal or a hook/backend error.
#[allow(clippy::too_many_lines, reason = "mirrors upstream measure's single loop")]
pub fn measure<T: Target, P: Pass>(
    mut d: Device<T, P>,
    ids: &[u32],
    how: Method,
    rows_cap: u64,
) -> Result<Measured, Error> {
    let rows = d.rows;
    let plan = cm::Plan::init_wide(
        d.slots,
        rows_cap,
        rows,
        how,
        d.pass.is_some(),
        &d.wide,
    )?;
    if ids.len() < 2 {
        return Err(Error::CalibPrompt);
    }
    // a few prompt rows in slot 0, one in the others: a prefill reads the
    // experts its rows route to, so it stays short
    let mut lens = [0usize; 4];
    for (i, l) in lens.iter_mut().enumerate().take(plan.n as usize) {
        *l = if i == 0 { PREFIX_ROWS + 1 } else { 2 };
        if (*l as u64) + rows as u64 + 2 > d.limit {
            return Err(Error::CalibContext);
        }
    }
    // rank 0's session store detached: a calibration text is neither resumed nor saved
    let mut detach = d.detach.take();
    if let Some(f) = detach.as_mut() {
        f();
    }
    let result = (|| -> Result<Measured, Error> {
        let began_prefill = phases::now_ns();
        prefill_all(&mut d, ids, &lens[..plan.n as usize])?;
        let prefill_ns = phases::now_ns().saturating_sub(began_prefill);
        // the timed runs, in the plan's order; each between two marks on every rank
        let n_runs = plan.runs.len();
        let mut samples = vec![0i64; n_runs];
        // each window's tokens are the text's own that follow the slot's prompt
        let mut toks = [[0u32; cm::MAX_ROWS]; 4];
        for (i, &l) in lens.iter().enumerate().take(plan.n as usize) {
            for j in 0..rows as usize {
                toks[i][j] = ids[(l - 1 + j) % ids.len()];
            }
        }
        let shape = d.shape;
        if shape.block > cm::MAX_ROWS as u32 {
            return Err(Error::CalibBlock);
        }
        let mut drafts = [0u32; cm::MAX_ROWS];
        let mut conf = [0f32; cm::MAX_ROWS];
        let mut chosen = [[0u32; cm::MAX_ROWS]; 4];
        let began = phases::now_ns();
        let mut timed: usize = 0;
        let mut windows: usize = 0;
        let mut ingest_best: f64 = f64::INFINITY;
        let mut ingest_first: f64 = 0.0;
        for at in 0..n_runs {
            let run = plan.runs[at];
            let now = phases::now_ns();
            if how.budget_ms > 0
                && now.saturating_sub(began) > u64::from(how.budget_ms) * 1_000_000
                && !run.must
                && plan.repeat(at)
            {
                samples[at] = cm::SKIPPED;
                continue;
            }
            if run.what == cm::What::Draft {
                let p0 = lens[0] as u64 - 1;
                let asks = [Ask {
                    slot: 0,
                    anchor: ids[lens[0] - 1],
                    start: p0,
                    params: dspark::Params::of(None, p0),
                }];
                let mut props = [Proposal {
                    drafts: &mut drafts[..shape.block as usize],
                    conf: &mut conf[..shape.block as usize],
                    cand: None,
                    base: None,
                }];
                // a round's pass the way serving runs it: back to back, the first after the windows left untimed
                let pairs: usize = if run.warm { 1 } else { STEADY_WARM + STEADY_REPS };
                let mut best: i64 = i64::MAX;
                for k in 0..pairs {
                    let t0 = (d.mark)()?;
                    let mut t1 = t0;
                    if let Some(f) = d.ingest.as_mut() {
                        f(0)?;
                        t1 = (d.mark)()?;
                    }
                    let pass = d.pass.as_mut().ok_or(Error::CalibPlan)?;
                    pass.propose(&asks, &mut props)?;
                    let t2 = (d.mark)()?;
                    if run.warm {
                        break;
                    }
                    if k == 0 {
                        ingest_first = (t1 - t0) as f64 / 1e6;
                    }
                    if k < STEADY_WARM {
                        continue;
                    }
                    best = best.min((t2 - t0) as i64);
                    ingest_best = ingest_best.min((t1 - t0) as f64 / 1e6);
                }
                samples[at] = if run.warm { 0 } else { best };
                timed += 1;
                continue;
            }
            let draws: [u64; cm::MAX_ROWS] = [0; cm::MAX_ROWS];
            let mut rowbufs: [Vec<tensorfold_lanes::LogprobRow>; 4] =
                std::array::from_fn(|_| Vec::new());
            let mut rows_iter = rowbufs.iter_mut();
            let mut choices: Vec<Vec<u32>> = Vec::new();
            let mut keys: Vec<(u32, usize)> = Vec::new();
            let mut segs: Vec<Segment<'_>> = Vec::new();
            for s in run.segments().iter().copied() {
                if s.slot >= plan.n {
                    return Err(Error::CalibPlan);
                }
                let n = s.rows as usize;
                keys.push((s.slot, n));
                choices.push(vec![0u32; n]);
                let slot = s.slot as usize;
                let rb = rows_iter.next().expect("at most four segments");
                segs.push(Segment {
                    slot: s.slot,
                    start: (lens[slot] - 1) as u64,
                    tokens: &toks[slot][..n],
                    parents: None,
                    draws: &draws[..n],
                    sampling: None,
                    masks: &[],
                    logprobs: None,
                    logrows: rb.as_mut_slice(),
                });
            }
            let t0 = (d.mark)()?;
            d.target.window(&mut segs, &mut choices)?;
            let t1 = (d.mark)()?;
            for (i, &(slot, n)) in keys.iter().enumerate() {
                chosen[slot as usize][..n].copy_from_slice(&choices[i][..n]);
            }
            samples[at] = (t1 - t0) as i64;
            timed += 1;
            windows += 1;
            for s in run.segments() {
                (d.drop_window)(s.slot)?;
            }
        }
        for i in 0..plan.n as usize {
            let slot = i as u32;
            d.target.release(slot);
            if let Some(p) = d.pass.as_mut() {
                p.reset(slot);
            }
        }
        // every rank's samples; each entry the slower rank's
        let w = d.world as usize;
        let mut all = vec![0i64; samples.len() * w];
        (d.gather)(&samples, &mut all)?;
        let mut ranks: Vec<Vec<f64>> = Vec::with_capacity(w);
        for k in 0..w {
            let mut ms = vec![0f64; samples.len()];
            for (y, &ns) in ms.iter_mut().zip(&all[k * samples.len()..][..samples.len()]) {
                if ns == cm::SKIPPED {
                    *y = -1.0;
                    continue;
                }
                if ns < 0 {
                    return Err(Error::CalibFollower);
                }
                *y = ns as f64 / 1e6;
            }
            let mut v = vec![0f64; plan.entries()];
            plan.values(&ms, &mut v)?;
            ranks.push(v);
        }
        let mut prefill_rows: u32 = 0;
        for &l in lens.iter().take(plan.n as usize) {
            prefill_rows += (l - 1) as u32;
        }
        let spent = phases::now_ns().saturating_sub(began) as f64;
        let rank_refs: Vec<&[f64]> = ranks.iter().map(Vec::as_slice).collect();
        let mut out = Measured {
            costs: plan.build(&rank_refs)?,
            rows,
            n: plan.n,
            runs: plan.runs.len(),
            timed,
            ingest_ms: if ingest_best.is_finite() {
                ingest_best
            } else {
                0.0
            },
            ingest_first_ms: ingest_first,
            prefill_rows,
            windows,
            prefill_s: prefill_ns as f64 / 1e9,
            runs_s: spent / 1e9,
            ..Measured::default()
        };
        out.kept[..rows as usize]
            .copy_from_slice(&ranks[0][1..rows as usize + 1]);
        Ok(out)
    })();
    if let Some(f) = detach.as_mut() {
        f();
    }
    result
}

/// Every slot's prompt run into it (drafter reset, text but its last token,
/// a pending verify tail kept) (upstream `prefillAll`, calib_lanes.zig:217).
fn prefill_all<T: Target, P: Pass>(
    d: &mut Device<T, P>,
    ids: &[u32],
    lens: &[usize],
) -> Result<(), Error> {
    for (i, &l) in lens.iter().enumerate() {
        let slot = i as u32;
        if let Some(p) = d.pass.as_mut() {
            p.reset(slot);
        }
        let _ = d.target.prefill(slot, &ids[..l - 1], None, (l - 1) as u64)?;
        if (d.has_pending)(slot) {
            d.target.keep(slot, &[0])?;
        }
    }
    Ok(())
}

/// `TF_DSV41_CALIB=measure` / zig at open: prompt, measurement, stored entry,
/// boot lines; table + stored file (or null) (upstream `boot`,
/// calib_lanes.zig:227).
///
/// # Errors
/// As [`measure`] plus [`Error::CalibImplausible`].
pub fn boot<T: Target, P: Pass>(
    d: Device<T, P>,
    dir: &Path,
    k: &Knobs,
    want: Want,
) -> Result<Boot, Error> {
    let how = cm::method_from(&Process, d.base)?;
    let rows_cap = calib_env::depth_settings(&Process)?.max_rows;
    let began_prompt = phases::now_ns();
    let ids = prompt_of(dir, d.vocab);
    let t0 = phases::now_ns();
    let prompt_s = t0.saturating_sub(began_prompt) as f64 / 1e9;
    let store = d.store;
    let mut got = measure(d, &ids, how, rows_cap)?;
    if !got.costs.plausible() {
        if !cfg!(test) {
            eprintln!(
                "calibration: a pass of {:.2} ms against a 1-row window of {:.2} ms is not a measurement to price drafts by",
                got.costs.draft,
                got.costs.window_ms(1)
            );
        }
        return Err(Error::CalibImplausible);
    }
    let secs = phases::now_ns().saturating_sub(t0) as f64 / 1e9;
    if !cfg!(test) {
        eprintln!(
            "dsv41 calib method (zig): table {:?}, {:?} of {} after {} warm-up(s), rows 1-{} cycled, rows 1-{} rechecked, rows 9+ {} runs; {} slots, {} timed runs, a {}-token text; rows 1-4 kept {:.3} / {:.3} / {:.3} / {:.3} ms (rank 0)",
            how.shape,
            how.stat,
            how.reps,
            how.warm,
            how.cycle,
            how.recheck,
            how.deep,
            got.n,
            got.runs,
            ids.len(),
            got.kept[0],
            got.kept[1],
            got.kept[2],
            got.kept[3]
        );
    }
    let mut path: Option<String> = None;
    if store {
        if let Some(to) = calib_env::dir_of(k) {
            let now_s = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            match calib_env::store(
                &to,
                want,
                &got.costs,
                &Record {
                    method: how,
                    seconds: secs,
                    kept: got.kept[..got.rows as usize].to_vec(),
                    tokens: ids.len(),
                },
                now_s,
            ) {
                Ok(p) => path = Some(p),
                Err(e) => {
                    if !cfg!(test) {
                        eprintln!("calibration: the table was not stored in {to} ({e})");
                    }
                }
            }
        }
    }
    if !cfg!(test) {
        let rungs = [1u32, 2, 4, 6, 8, 16, 17, 24, 32];
        let mut rows = String::new();
        let mut times = String::new();
        let mut first = true;
        for r in rungs {
            if r as usize <= got.costs.verify.len() {
                if !first {
                    rows.push('/');
                }
                rows.push_str(&r.to_string());
                first = false;
            }
        }
        first = true;
        for r in rungs {
            if r as usize <= got.costs.verify.len() {
                if !first {
                    times.push_str(", ");
                }
                times.push_str(&format!("{:.1}", got.costs.window_ms(i64::from(r))));
                first = false;
            }
        }
        eprintln!(
            "dsv41 calibration (zig): draft {:.2} ms (ingest {:.2}, first {:.2}), slot {:.2} ms, verify {} ms, measured in {:.2} s over {} timed runs (tokenizer and text {:.2} s, {} prompt rows in {:.2} s, {} windows and passes in {:.2} s){}",
            got.costs.draft,
            got.ingest_ms,
            got.ingest_first_ms,
            got.costs.slot,
            times,
            secs,
            got.timed,
            prompt_s,
            got.prefill_rows,
            got.prefill_s,
            got.windows,
            got.runs_s,
            match &path {
                Some(p) => format!(" (stored {p})"),
                None => " (not stored)".to_owned(),
            }
        );
    }
    let _ = &mut got;
    Ok(Boot {
        costs: got.costs,
        path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_costs;
    use crate::draft_iface as iface;
    use crate::draft_twin::{Dims, Drafter, Twin};
    use std::cell::RefCell;
    use std::rc::Rc;
    use tensorfold_lanes::sampling::Sampling;

    struct FakeState {
        twin: Twin,
        drafter: Drafter,
        now: u64,
        cold: bool,
        cold_ms: f64,
        plen: [u64; 4],
    }

    fn ns(ms: f64) -> u64 {
        (ms * 1e6) as u64
    }

    struct FakeTarget(Rc<RefCell<FakeState>>);
    struct FakePass(Rc<RefCell<FakeState>>);

    impl Target for FakeTarget {
        fn prefill(
            &mut self,
            slot: u32,
            ids: &[u32],
            smp: Option<Sampling>,
            draw: u64,
        ) -> Result<u32, tensorfold_lanes::Error> {
            let mut f = self.0.borrow_mut();
            let FakeState {
                twin, drafter, plen, ..
            } = &mut *f;
            plen[slot as usize] = ids.len() as u64;
            let ring = drafter.shape.ring();
            for pos in 0..ids.len() {
                drafter.tags[slot as usize][pos % ring as usize] = pos as i64;
            }
            twin.prefill(slot, ids, smp, draw)
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), tensorfold_lanes::Error> {
            let mut f = self.0.borrow_mut();
            let mut rows: u64 = 0;
            for s in segments.iter() {
                rows += s.tokens.len() as u64;
            }
            f.now += ns(28.0 + 6.6 * (rows as f64 - 1.0) + if rows > 16 { 28.0 } else { 0.0 });
            f.cold = true;
            let FakeState { twin, .. } = &mut *f;
            twin.window(segments, choices)
        }
        fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), tensorfold_lanes::Error> {
            let mut f = self.0.borrow_mut();
            let FakeState { twin, .. } = &mut *f;
            twin.keep(slot, path)
        }
        fn taps(&self, _slot: u32) -> iface::Taps<'_> {
            // The calibration walk itself never reads taps; the feed hook
            // reads the shared twin's taps directly below.
            iface::Taps::default()
        }
        fn release(&mut self, slot: u32) {
            self.0.borrow_mut().twin.release(slot);
        }
    }

    impl Pass for FakePass {
        fn ingest(
            &mut self,
            slot: u32,
            start: u64,
            taps: iface::Taps<'_>,
            rows: &[u32],
        ) -> Result<(), tensorfold_lanes::Error> {
            let mut f = self.0.borrow_mut();
            let FakeState {
                drafter,
                now,
                cold,
                cold_ms,
                ..
            } = &mut *f;
            *now += ns(0.7 + if *cold { *cold_ms } else { 0.0 });
            *cold = false;
            drafter.ingest(slot, start, taps, rows)
        }
        fn propose(
            &mut self,
            asks: &[Ask],
            out: &mut [Proposal<'_>],
        ) -> Result<(), tensorfold_lanes::Error> {
            let mut f = self.0.borrow_mut();
            f.now += ns(6.0);
            let FakeState { drafter, .. } = &mut *f;
            drafter.propose(asks, out)
        }
        fn reset(&mut self, slot: u32) {
            self.0.borrow_mut().drafter.reset(slot);
        }
        fn markov(&self) -> Option<dspark::Markov<'_>> {
            None
        }
    }

    fn fake_feed(rc: &Rc<RefCell<FakeState>>, slot: u32) -> Result<(), Error> {
        let mut f = rc.borrow_mut();
        let FakeState {
            twin,
            drafter,
            now,
            cold,
            cold_ms,
            plen,
        } = &mut *f;
        let tp = twin.run_taps(slot);
        let n = tp.rows.min(plen[slot as usize] as u32).min(3);
        if n == 0 {
            return Ok(());
        }
        let mut rows = [0u32; 3];
        for (i, r) in rows.iter_mut().enumerate().take(n as usize) {
            *r = tp.rows - n + i as u32;
        }
        let taps = twin.run_taps(slot);
        *now += ns(0.7 + if *cold { *cold_ms } else { 0.0 });
        *cold = false;
        drafter
            .ingest(slot, plen[slot as usize] - u64::from(n), taps, &rows[..n as usize])
            .map_err(Error::Backend)
    }

    fn measured(cold_ms: f64) -> Result<Measured, Error> {
        let twin = Twin::new(Dims::default(), 4);
        let drafter = Drafter::new(&twin, 4);
        let shape = drafter.shape;
        let rc = Rc::new(RefCell::new(FakeState {
            twin,
            drafter,
            now: 0,
            cold: false,
            cold_ms,
            plen: [0; 4],
        }));
        let mark = {
            let rc = Rc::clone(&rc);
            Box::new(move || Ok(rc.borrow().now))
        };
        let drop_window = {
            let rc = Rc::clone(&rc);
            Box::new(move |slot| {
                rc.borrow_mut().twin.drop(slot);
                Ok(())
            })
        };
        let ingest = {
            let rc = Rc::clone(&rc);
            Box::new(move |slot| fake_feed(&rc, slot))
        };
        let dev = Device {
            target: FakeTarget(Rc::clone(&rc)),
            pass: Some(FakePass(Rc::clone(&rc))),
            slots: 4,
            limit: 1000,
            rows: 16,
            world: 1,
            vocab: 48,
            shape,
            mark,
            gather: Box::new(|ours, all| {
                all.copy_from_slice(ours);
                Ok(())
            }),
            has_pending: Box::new(|_| false),
            drop_window,
            detach: None,
            ingest: Some(ingest),
            wide: cm::LAUNCH_WIDE.to_vec(),
            base: cm::LAUNCH_BOUND,
            store: false,
        };
        let mut ids = [0u32; 64];
        for (i, x) in ids.iter_mut().enumerate() {
            *x = 1 + (i % 30) as u32;
        }
        measure(dev, &ids, cm::LAUNCH_BOUND, 64)
    }

    /// Mirrors `calib_pass_test.zig:136` test "the pass is timed warm: a cold
    /// first ingest after the windows is not the table's pass".
    #[test]
    fn the_pass_is_timed_warm_a_cold_first_ingest_after_the_windows_is_not_the_tables_pass() {
        let cold = measured(55.0).unwrap();
        let warm = measured(0.0).unwrap();
        // an ingest of 0.7 ms and a propose of 6 ms, however cold the first ingest after the windows is
        assert!((6.7 - warm.costs.draft).abs() <= 0.01, "{}", warm.costs.draft);
        assert!(
            (warm.costs.draft - cold.costs.draft).abs() <= 0.01,
            "{} vs {}",
            warm.costs.draft,
            cold.costs.draft
        );
        assert!((0.7 - cold.ingest_ms).abs() <= 0.01, "{}", cold.ingest_ms);
        assert!(cold.ingest_first_ms > 50.0);
        assert!(cold.costs.plausible());
    }

    /// Mirrors `calib_pass_test.zig:149` test "a pass dearer than twice a
    /// 1-row round is not a table to use".
    #[test]
    fn a_pass_dearer_than_twice_a_1_row_round_is_not_a_table_to_use() {
        let v = vec![28.4, 37.5];
        assert!(Costs {
            verify: v.clone(),
            draft: 6.42,
            slot: 0.0
        }
        .plausible());
        assert!(!Costs {
            verify: v.clone(),
            draft: 60.31,
            slot: 0.0
        }
        .plausible());
        assert!(!Costs {
            verify: v.clone(),
            draft: f64::NAN,
            slot: 0.0
        }
        .plausible());
        assert!(matches!(
            Costs::parse_json(br#"{"verify": [28.4, 37.5], "draft": 105.0, "slot": 8.0}"#),
            Err(draft_costs::Error::ImplausibleCosts)
        ));
        let ok = Costs::parse_json(br#"{"verify": [28.4, 37.5], "draft": 6.4, "slot": 8.0}"#).unwrap();
        assert_eq!(6.4, ok.draft);
    }

    /// Port-added: `promptOf` uses the fixed fallback ids when the
    /// checkpoint folder holds no tokenizer.
    #[test]
    fn prompt_of_falls_back_without_a_tokenizer() {
        let dir = std::env::temp_dir().join(format!("tf-dsv41-calib-empty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let got = prompt_of(&dir, 48);
        let mut fb = [0u32; 64];
        assert_eq!(cm::fallback_ids(48, &mut fb), got.as_slice());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
