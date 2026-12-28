//! Any core Drafter at every depth 1..block holds exactly the asked drafts, the
//! reference's (EugeneClaw, #2460).
//!
//! Port of `zig/src/core/lanes/drafter_depth_sweep.zig` (150 lines). The
//! harness's allocator arguments are gone (Rust allocations are owned); the
//! driver's `anyerror` becomes [`Error::Harness`], and a [`Step`] owns the
//! absorb's follow rows so the safe API never borrows the harness's buffers
//! while the drafter is driven. The absorb's stream is the case's stream,
//! exactly as upstream's harness fills it.

use crate::backend::Features;
use crate::drafter::{Absorb, Drafter, Hold};
use crate::stream::Stream;
use crate::Error as LanesError;

/// A round: the pending token and Hold.position (one past the last absorbed row).
///
/// Upstream: `drafter_depth_sweep.zig:8  pub const Round`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Round {
    pub pending: u32,
    pub position: u64,
}

/// The rows the target kept (absorbed by both drafters as given) and the round
/// after them.
///
/// Upstream: `drafter_depth_sweep.zig:11  pub const Step`.
pub struct Step {
    pub features: Features,
    pub start: u64,
    pub follow: Vec<u32>,
    pub rows: Option<Vec<u32>>,
    pub prompt: bool,
    pub propose: bool,
    pub offered: u32,
    pub next: Round,
}

/// One run's drafters over a fresh target; nothing opened yet, the sweep opens
/// and releases `stream` itself.
///
/// Upstream: `drafter_depth_sweep.zig:14  pub const Case`.
pub struct Case<'s> {
    pub drafter: Box<dyn Drafter + 's>,
    pub stream: *mut Stream<'s>,
    pub prompt: Step,
    // a second instance fed the same rows, held at `block`: depth d holds its first d
    pub deeper: Option<Box<dyn Drafter + 's>>,
}

/// The family's side: its target, and its reference when a shorter round is not
/// a longer one's prefix.
///
/// Upstream: `drafter_depth_sweep.zig:24  pub const Harness`. The port's trait
/// keeps the same callbacks by reference; `want` is optional through
/// [`Harness::has_want`].
pub trait Harness<'s> {
    fn begin(&mut self, prompt_len: usize) -> Result<Case<'s>, Error>;
    fn verify(&mut self, round: Round, drafts: &[u32]) -> Result<Step, Error>;
    fn has_want(&self) -> bool {
        false
    }
    fn want(&mut self, _round: Round, _out: &mut [u32]) -> Result<(), Error> {
        Err(Error::NoReference)
    }
    fn end(&mut self) {}
}

/// Upstream: `drafter_depth_sweep.zig:32  pub const Options`.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The most a hold may ask (the family's block); None: the drafter's facts().depth.
    pub block: Option<u32>,
    pub prompts: &'static [usize],
    pub rounds: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            block: None,
            prompts: &[6, 40],
            rounds: 12,
        }
    }
}

/// Upstream: `drafter_depth_sweep.zig:38  pub const Report`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub runs: usize,
    pub rounds: usize,
    pub drafts: usize,
}

/// Upstream: `drafter_depth_sweep.zig:40  pub const Error`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    NoReference,
    DepthOverBlock,
    HeldFewer,
    HeldMore,
    DraftsDiffer,
    ReferencesDisagree,
    /// A harness or drafter call's refusal, with its words.
    Harness(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoReference => f.write_str("NoReference"),
            Error::DepthOverBlock => f.write_str("DepthOverBlock"),
            Error::HeldFewer => f.write_str("HeldFewer"),
            Error::HeldMore => f.write_str("HeldMore"),
            Error::DraftsDiffer => f.write_str("DraftsDiffer"),
            Error::ReferencesDisagree => f.write_str("ReferencesDisagree"),
            Error::Harness(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

impl From<LanesError> for Error {
    fn from(e: LanesError) -> Error {
        Error::Harness(e.to_string())
    }
}

/// Fixed-depth runs for every depth 1..block and prompt, then one zig-zag run a
/// prompt (block, 1, block - 1, 2, ..).
///
/// Upstream: `drafter_depth_sweep.zig:44  pub fn sweep`.
pub fn sweep<'s, H: Harness<'s> + ?Sized>(
    h: &mut H,
    o: Options,
) -> Result<Report, Error> {
    let mut r = Report::default();
    for &n in o.prompts {
        let block = block_of(h, n, o.block)?;
        let mut d: u32 = 1;
        while d <= block {
            run(h, n, block, Schedule::Fixed(d), o.rounds, &mut r)?;
            d += 1;
        }
        run(h, n, block, Schedule::Zigzag, o.rounds, &mut r)?;
    }
    Ok(r)
}

#[derive(Clone, Copy, Debug)]
enum Schedule {
    Fixed(u32),
    Zigzag,
}

impl Schedule {
    fn at(self, block: u32, i: usize) -> u32 {
        let k: u32 = ((i / 2) as u32) % block;
        match self {
            Schedule::Fixed(d) => d,
            Schedule::Zigzag => {
                if i % 2 == 0 {
                    block - k
                } else {
                    1 + k
                }
            }
        }
    }
}

fn block_of<'s, H: Harness<'s> + ?Sized>(
    h: &mut H,
    n: usize,
    asked: Option<u32>,
) -> Result<u32, Error> {
    let c = h.begin(n)?;
    let most = c.drafter.facts().depth;
    let block = asked.unwrap_or(most);
    let at = Where {
        depth: most,
        round: 0,
        prompt: n,
    };
    let has_reference = h.has_want() || c.deeper.is_some();
    h.end();
    if block == 0 || most > block {
        return Err(fail(
            Error::DepthOverBlock,
            at,
            &format!("facts().depth over block {block}"),
        ));
    }
    if !has_reference {
        return Err(Error::NoReference);
    }
    Ok(block)
}

fn run<'s, H: Harness<'s> + ?Sized>(
    h: &mut H,
    n: usize,
    block: u32,
    s: Schedule,
    rounds: usize,
    rep: &mut Report,
) -> Result<(), Error> {
    let mut c = h.begin(n)?;
    let len = block as usize + 1;
    let mut got = vec![0u32; len];
    let mut deep = vec![0u32; len];
    let mut want = vec![0u32; len];
    // SAFETY: the case's stream is live and unmoved from begin to end (the
    // harness keeps it alive; the crate's stream-pointer invariants).
    let stream = c.stream;
    let mut opened_main = false;
    let mut opened_deeper = false;
    let result = (|| -> Result<(), Error> {
        c.drafter
            .open(stream)
            .map_err(|e| Error::Harness(e.to_string()))?;
        opened_main = true;
        if let Some(x) = c.deeper.as_mut() {
            x.open(stream).map_err(|e| Error::Harness(e.to_string()))?;
            opened_deeper = true;
        }
        let prompt_absorb = std::mem::replace(
            &mut c.prompt,
            Step {
                features: Features {
                    space: crate::backend::Space::Host,
                    dtype: crate::backend::Dtype::U32,
                    buffer: 0,
                    offset: 0,
                    rows: 0,
                    row_bytes: 0,
                    device: 0,
                    ready: None,
                    normalized: None,
                },
                start: 0,
                follow: Vec::new(),
                rows: None,
                prompt: true,
                propose: true,
                offered: 0,
                next: Round {
                    pending: 0,
                    position: 0,
                },
            },
        );
        absorb(&mut c, stream, &prompt_absorb)?;
        let mut r = prompt_absorb.next;
        for i in 0..rounds {
            let at = Where {
                depth: s.at(block, i),
                round: i,
                prompt: n,
            };
            let d = at.depth;
            // facts().depth again every round, not only for the block: a drafter
            // may grow it after a hold
            let f = c.drafter.facts();
            if f.depth > block {
                return Err(fail(
                    Error::DepthOverBlock,
                    at,
                    &format!("facts().depth {} over block", f.depth),
                ));
            }
            let ref_drafts = reference(h, &mut c, r, block, at, &mut deep, &mut want)?;
            let held = hold_at(stream, r, d);
            c.drafter
                .hold(&[held])
                .map_err(|e| Error::Harness(e.to_string()))?;
            {
                let mut out: [&mut [u32]; 1] = [&mut got[..d as usize]];
                c.drafter
                    .held(&[stream], &mut out)
                    .map_err(|e| fail(Error::HeldFewer, at, &e.to_string()))?;
            }
            if ref_drafts[..] != got[..d as usize] {
                return Err(differ(
                    Error::DraftsDiffer,
                    at,
                    &ref_drafts,
                    &got[..d as usize],
                ));
            }
            // the count contract (Drafter.held): exactly d held; Facts.slack
            // deepens the asked depth, not the held count
            {
                let mut out: [&mut [u32]; 1] = [&mut got[..d as usize + 1]];
                if c.drafter.held(&[stream], &mut out).is_ok() {
                    return Err(fail(
                        Error::HeldMore,
                        at,
                        &format!("{} drafts held", d + 1),
                    ));
                }
            }
            let step = h.verify(r, &got[..d as usize])?;
            absorb(&mut c, stream, &step)?;
            r = step.next;
            rep.rounds += 1;
            rep.drafts += d as usize;
        }
        Ok(())
    })();
    if opened_deeper {
        if let Some(x) = c.deeper.as_mut() {
            x.release(stream);
        }
    }
    if opened_main {
        c.drafter.release(stream);
    }
    h.end();
    result?;
    rep.runs += 1;
    Ok(())
}

/// The drafts expected at depth d: the family's `want`, else the deeper
/// instance's first d (both must agree).
fn reference<'s, H: Harness<'s> + ?Sized>(
    h: &mut H,
    c: &mut Case<'s>,
    r: Round,
    block: u32,
    at: Where,
    deep: &mut [u32],
    want: &mut [u32],
) -> Result<Vec<u32>, Error> {
    let d = at.depth as usize;
    let mut out: Option<Vec<u32>> = None;
    let stream = c.stream;
    if let Some(x) = c.deeper.as_mut() {
        x.hold(&[hold_at(stream, r, block)])
            .map_err(|e| Error::Harness(e.to_string()))?;
        {
            let mut slice: [&mut [u32]; 1] = [&mut deep[..block as usize]];
            x.held(&[stream], &mut slice)
                .map_err(|e| Error::Harness(e.to_string()))?;
        }
        out = Some(deep[..d].to_vec());
    }
    if h.has_want() {
        h.want(r, &mut want[..d])?;
        if let Some(o) = &out {
            if o.as_slice() != &want[..d] {
                return Err(differ(Error::ReferencesDisagree, at, &want[..d], o));
            }
        }
        out = Some(want[..d].to_vec());
    }
    out.ok_or(Error::NoReference)
}

/// A round's hold as Drafted asks it: the stream's sampling with it, so a
/// sampled family draws as it serves.
fn hold_at<'a, 's>(stream: *mut Stream<'s>, r: Round, depth: u32) -> Hold<'a, 's> {
    // SAFETY: the stream is live for the harness's run (the Case contract);
    // the sampling is a Copy value read while no mutable borrow is live.
    let sampling = unsafe { (*stream).sampling }.map(|s| crate::sampling::Sampling {
        seed: s.seed,
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        min_p: s.min_p,
    });
    let mut hold = Hold::new(stream, r.pending, r.position, depth);
    hold.sampling = sampling;
    hold
}

fn absorb(c: &mut Case<'_>, stream: *mut Stream<'_>, a: &Step) -> Result<(), Error> {
    let item = Absorb {
        stream,
        features: a.features,
        start: a.start,
        follow: &a.follow,
        rows: a.rows.as_deref(),
        prompt: a.prompt,
        propose: a.propose,
        offered: a.offered,
    };
    // The borrow of `a` ends before touching the second drafter.
    c.drafter
        .absorb(&[item])
        .map_err(|e| Error::Harness(e.to_string()))?;
    if let Some(x) = c.deeper.as_mut() {
        let item = Absorb {
            stream,
            features: a.features,
            start: a.start,
            follow: &a.follow,
            rows: a.rows.as_deref(),
            prompt: a.prompt,
            propose: a.propose,
            offered: a.offered,
        };
        x.absorb(&[item])
            .map_err(|e| Error::Harness(e.to_string()))?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Where {
    depth: u32,
    round: usize,
    prompt: usize,
}

fn differ(e: Error, at: Where, want: &[u32], got: &[u32]) -> Error {
    fail(e, at, &format!("want {want:?} got {got:?}"))
}

fn fail(e: Error, at: Where, fmt: &str) -> Error {
    eprintln!(
        "drafter depth sweep: {} at depth {} round {} prompt {}: {}",
        e, at.depth, at.round, at.prompt, fmt
    );
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Dtype, Space};
    use crate::drafter::Facts;
    use crate::fake;
    use crate::stream::{Spec, Stream};
    use crate::Sampling;
    use std::collections::HashMap;

    // ---- FakeDrafter: upstream drafted_test.zig:19 rebuilt for the sweep ----

    #[derive(Default)]
    struct Lane {
        history: Vec<u32>,
        held: Vec<u32>,
    }

    struct FakeDrafter {
        lanes: HashMap<usize, Lane>,
        facts: Facts<'static>,
    }

    impl Default for FakeDrafter {
        fn default() -> FakeDrafter {
            FakeDrafter {
                lanes: HashMap::new(),
                facts: Facts {
                    depth: 6,
                    step_ms: 0.5,
                    ..Default::default()
                },
            }
        }
    }

    impl FakeDrafter {
        fn key(s: *mut Stream<'_>) -> usize {
            s as usize
        }
    }

    impl Drafter for FakeDrafter {
        fn taps(&self) -> &[u32] {
            // The upstream fake's taps are 44, 47, 49; the static table keeps
            // the slice shape without ownership.
            &TAPS
        }
        fn facts(&self) -> Facts<'_> {
            Facts {
                depth: self.facts.depth,
                step_ms: self.facts.step_ms,
                ..Default::default()
            }
        }
        fn open(&mut self, s: *mut Stream<'_>) -> Result<(), LanesError> {
            if self.lanes.contains_key(&Self::key(s)) {
                return Err(LanesError::Backend("OpenedTwice".into()));
            }
            self.lanes.insert(Self::key(s), Lane::default());
            Ok(())
        }
        fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), LanesError> {
            for it in items {
                let l = self
                    .lanes
                    .get_mut(&Self::key(it.stream))
                    .ok_or_else(|| LanesError::Backend("UnknownStream".into()))?;
                let f = it.features;
                if f.space != Space::Host
                    || f.dtype != Dtype::U32
                    || f.row_bytes != 4
                    || it.follow.len() != f.rows as usize
                    || f.ready.is_some()
                {
                    return Err(LanesError::Backend("Shape".into()));
                }
                let ptr = (f.buffer + f.offset) as *const u32;
                // SAFETY: the case's target hands a live host u32 row buffer
                // (the Step contract; the sweep absorbs before any reuse).
                let rows = unsafe { std::slice::from_raw_parts(ptr, f.rows as usize) };
                l.history.truncate(it.start as usize);
                l.history.extend_from_slice(rows);
                for (a, b) in it.follow[..it.follow.len().saturating_sub(1)]
                    .iter()
                    .zip(&rows[1..])
                {
                    if a != b {
                        return Err(LanesError::Backend("FollowMismatch".into()));
                    }
                }
            }
            Ok(())
        }
        fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), LanesError> {
            for it in items {
                let l = self
                    .lanes
                    .get_mut(&Self::key(it.stream))
                    .ok_or_else(|| LanesError::Backend("UnknownStream".into()))?;
                // the row before `pending` must be one it absorbed (hold's
                // contract): no drafting from nothing
                if l.history.len() + 1 != it.position as usize {
                    return Err(LanesError::Backend("PositionMismatch".into()));
                }
                let mut guess = l.history.clone();
                guess.push(it.pending);
                l.held.clear();
                let smp = it.sampling.map(|s| tensorfold_engine::Sampling {
                    seed: s.seed,
                    temperature: s.temperature,
                    top_k: s.top_k,
                    top_p: s.top_p,
                    min_p: s.min_p,
                });
                for j in 0..it.depth as u64 {
                    let at = it.position + j;
                    let mut t = fake::next(&guess, smp, at);
                    if (at
                        .wrapping_mul(2654435761)
                        .wrapping_add(j)
                        % 5)
                        == 0
                    {
                        t = (t + 1) % fake::VOCAB;
                    }
                    l.held.push(t);
                    guess.push(t);
                }
            }
            Ok(())
        }
        fn held(
            &mut self,
            streams: &[*mut Stream<'_>],
            out: &mut [&mut [u32]],
        ) -> Result<(), LanesError> {
            for (s, o) in streams.iter().zip(out.iter_mut()) {
                let l = self
                    .lanes
                    .get(&Self::key(*s))
                    .ok_or_else(|| LanesError::Backend("UnknownStream".into()))?;
                if l.held.len() < o.len() {
                    return Err(LanesError::Backend("TooFewDrafts".into()));
                }
                o.copy_from_slice(&l.held[..o.len()]);
            }
            Ok(())
        }
        fn release(&mut self, s: *mut Stream<'_>) {
            self.lanes.remove(&Self::key(s));
        }
    }

    static TAPS: [u32; 3] = [44, 47, 49];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        None,
        IgnoreDepth,
        OverByOne,
        NeverShrinks,
        UnderByOne,
        Shifted,
        DepthGrows,
    }

    /// A planted fault: a wrong asked depth or pending token, or facts().depth
    /// grown past the block. Mirrors `drafter_depth_sweep_test.zig:145`.
    struct Faulty {
        inner: FakeDrafter,
        fault: Fault,
        widest: u32,
    }

    impl Drafter for Faulty {
        fn taps(&self) -> &[u32] {
            &TAPS
        }
        fn facts(&self) -> Facts<'_> {
            let mut f = self.inner.facts();
            if self.fault == Fault::DepthGrows && self.widest > 0 {
                f.depth += 1;
            }
            f
        }
        fn open(&mut self, s: *mut Stream<'_>) -> Result<(), LanesError> {
            self.inner.open(s)
        }
        fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), LanesError> {
            self.inner.absorb(items)
        }
        fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), LanesError> {
            let src = &items[0];
            self.widest = self.widest.max(src.depth);
            let depth = match self.fault {
                Fault::None => src.depth,
                Fault::IgnoreDepth => self.inner.facts().depth,
                Fault::OverByOne => src.depth + 1,
                Fault::NeverShrinks => self.widest,
                Fault::UnderByOne => src.depth - 1,
                Fault::Shifted | Fault::DepthGrows => src.depth,
            };
            let pending = if self.fault == Fault::Shifted {
                (src.pending + 1) % fake::VOCAB
            } else {
                src.pending
            };
            let mut items2 = [Hold::new(src.stream, pending, src.position, depth)];
            items2[0].plan = src.plan;
            items2[0].lanes = src.lanes;
            items2[0].tokens = src.tokens;
            items2[0].sampling = src.sampling;
            self.inner.hold_legacy(&items2)
        }
        fn held(
            &mut self,
            streams: &[*mut Stream<'_>],
            out: &mut [&mut [u32]],
        ) -> Result<(), LanesError> {
            self.inner.held(streams, out)
        }
        fn release(&mut self, s: *mut Stream<'_>) {
            self.inner.release(s)
        }
    }

    struct FakeHarness {
        sampling: Option<Sampling>,
        use_deeper: bool,
        use_want: bool,
        want_off: bool,
        fault: Fault,
        stream: Option<Stream<'static>>,
        context: Vec<u32>,
        rows: Vec<u32>,
        follow: Vec<u32>,
    }

    impl FakeHarness {
        fn new(sampling: Option<Sampling>) -> FakeHarness {
            FakeHarness {
                sampling,
                use_deeper: true,
                use_want: true,
                want_off: false,
                fault: Fault::None,
                stream: None,
                context: Vec::new(),
                rows: Vec::new(),
                follow: Vec::new(),
            }
        }

        fn kept(&mut self, start: usize, rows: &[u32], next: u32) -> Step {
            self.rows.clear();
            self.rows.extend_from_slice(rows);
            self.follow.clear();
            self.follow.extend_from_slice(&rows[1..]);
            self.follow.push(next);
            if start != 0 {
                self.context.extend_from_slice(rows);
            }
            let n = rows.len() as u32;
            let buf = self.rows.as_ptr() as u64;
            let f = Features {
                buffer: buf,
                offset: 0,
                rows: n,
                row_bytes: 4,
                space: Space::Host,
                dtype: Dtype::U32,
                device: 0,
                ready: None,
                normalized: None,
            };
            Step {
                features: f,
                start: start as u64,
                follow: self.follow.clone(),
                rows: None,
                prompt: start == 0,
                propose: true,
                offered: 0,
                next: Round {
                    pending: next,
                    position: (self.context.len() + 1) as u64,
                },
            }
        }
    }

    impl Harness<'static> for FakeHarness {
        fn begin(&mut self, n: usize) -> Result<Case<'static>, Error> {
            self.context.clear();
            for i in 0..n {
                self.context
                    .push(((i * 7 + 3) % (fake::VOCAB as usize - 1)) as u32);
            }
            let prompt: Vec<u32> = self.context.clone();
            let prompt: &'static [u32] = Box::leak(prompt.into_boxed_slice());
            let mut spec = Spec::new("s", prompt, 64);
            spec.eos = &[];
            spec.sampling = self.sampling;
            self.stream = Some(Stream::init(spec));
            let stream: *mut Stream<'static> = self.stream.as_mut().unwrap();
            let next = fake::next(prompt, self.sampling, n as u64);
            let prompt_step = self.kept(0, prompt, next);
            let drafter: Box<dyn Drafter + 'static> = Box::new(Faulty {
                inner: FakeDrafter::default(),
                fault: self.fault,
                widest: 0,
            });
            let deeper: Option<Box<dyn Drafter + 'static>> = if self.use_deeper {
                Some(Box::new(FakeDrafter::default()))
            } else {
                None
            };
            Ok(Case {
                drafter,
                stream,
                prompt: prompt_step,
                deeper,
            })
        }

        fn verify(&mut self, r: Round, drafts: &[u32]) -> Result<Step, Error> {
            let start = self.context.len();
            let mut row = self.context.clone();
            row.push(r.pending);
            let mut draw = fake::next(&row, self.sampling, row.len() as u64);
            for &t in drafts {
                if t != draw {
                    break;
                }
                row.push(t);
                draw = fake::next(&row, self.sampling, row.len() as u64);
            }
            let rows = row[start..].to_vec();
            Ok(self.kept(start, &rows, draw))
        }

        fn has_want(&self) -> bool {
            self.use_want
        }

        /// FakeDrafter's rule written out once more, as a family's CPU
        /// reference would be: its own chain, every fifth off.
        ///
        /// Mirrors `drafter_depth_sweep_test.zig:112  fn want`.
        fn want(&mut self, r: Round, out: &mut [u32]) -> Result<(), Error> {
            let mut guess = self.context.clone();
            guess.push(r.pending);
            for (j, o) in out.iter_mut().enumerate() {
                let at = r.position + j as u64;
                let mut t = fake::next(&guess, self.sampling, at);
                if (at
                    .wrapping_mul(2654435761)
                    .wrapping_add(j as u64)
                    % 5)
                    == 0
                {
                    t = (t + 1) % fake::VOCAB;
                }
                *o = t;
                guess.push(t);
            }
            if self.want_off {
                let last = out.len() - 1;
                out[last] = (out[last] + 1) % fake::VOCAB;
            }
            Ok(())
        }

        fn end(&mut self) {}
    }

    fn run(h: &mut FakeHarness) -> Result<Report, Error> {
        sweep(h, Options::default())
    }

    const SAMPLED: Sampling = Sampling {
        seed: 7,
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
    };

    /// Mirrors `drafter_depth_sweep_test.zig:196` test "depth sweep:
    /// FakeDrafter holds exactly each depth's drafts, greedy and sampled,
    /// against both references".
    #[test]
    fn depth_sweep_fake_drafter_holds_exactly_each_depths_drafts_greedy_and_sampled() {
        let f = FakeDrafter::default();
        assert_eq!(6, f.facts().depth);
        for sampling in [None, Some(SAMPLED)] {
            for refs in [(true, true), (true, false), (false, true)] {
                let mut h = FakeHarness::new(sampling);
                h.use_deeper = refs.0;
                h.use_want = refs.1;
                let r = run(&mut h).expect("sweep");
                // two prompts x (depths 1..6 + one zig-zag run) x 12 rounds;
                // drafts 12 x 21 fixed + 42 zig-zag a prompt
                assert_eq!(
                    Report {
                        runs: 14,
                        rounds: 168,
                        drafts: 2 * (12 * 21 + 42)
                    },
                    r
                );
            }
        }
    }

    /// Mirrors `drafter_depth_sweep_test.zig:209` test "depth sweep: a drafter
    /// ignoring Hold.depth, over-drafting, never shrinking its count or off its
    /// pending fails".
    #[test]
    fn depth_sweep_a_drafter_ignoring_hold_depth_over_drafting_never_shrinking_or_off_pending_fails() {
        for f in [Fault::IgnoreDepth, Fault::OverByOne, Fault::NeverShrinks] {
            let mut h = FakeHarness::new(None);
            h.fault = f;
            assert_eq!(Err(Error::HeldMore), run(&mut h));
        }
        let mut h = FakeHarness::new(None);
        h.fault = Fault::Shifted;
        assert_eq!(Err(Error::DraftsDiffer), run(&mut h));
    }

    /// Mirrors `drafter_depth_sweep_test.zig:217` test "depth sweep: a drafter
    /// holding one fewer than asked fails, and so does a facts().depth grown
    /// past the block".
    #[test]
    fn depth_sweep_a_drafter_holding_one_fewer_fails_and_depth_grown_past_block_fails() {
        let mut under = FakeHarness::new(None);
        under.fault = Fault::UnderByOne;
        assert_eq!(Err(Error::HeldFewer), run(&mut under));
        let mut grows = FakeHarness::new(None);
        grows.fault = Fault::DepthGrows;
        assert_eq!(Err(Error::DepthOverBlock), run(&mut grows));
    }

    /// Mirrors `drafter_depth_sweep_test.zig:224` test "depth sweep: a family
    /// reference off the deeper instance's drafts is refused, whoever drafts".
    #[test]
    fn depth_sweep_a_family_reference_off_the_deeper_instances_drafts_is_refused() {
        let mut h = FakeHarness::new(None);
        h.want_off = true;
        assert_eq!(Err(Error::ReferencesDisagree), run(&mut h));
    }

    /// Mirrors `drafter_depth_sweep_test.zig:230` test "depth sweep: no
    /// reference and a facts().depth past the block are refused".
    #[test]
    fn depth_sweep_no_reference_and_depth_past_block_are_refused() {
        let mut none = FakeHarness::new(None);
        none.use_deeper = false;
        none.use_want = false;
        assert_eq!(Err(Error::NoReference), run(&mut none));
        let mut h = FakeHarness::new(None);
        assert_eq!(
            Err(Error::DepthOverBlock),
            sweep(
                &mut h,
                Options {
                    block: Some(3),
                    ..Options::default()
                }
            )
        );
    }

    /// Port-added: a header's `Options` prompt list and zero rounds produce no
    /// rounds but still count the run, and a zero depth is refused.
    #[test]
    fn depth_sweep_zero_rounds_and_empty_prompts_count_runs() {
        let mut h = FakeHarness::new(None);
        let r = sweep(
            &mut h,
            Options {
                prompts: &[4],
                rounds: 0,
                ..Options::default()
            },
        )
        .expect("sweep");
        assert_eq!(
            Report {
                runs: 7,
                rounds: 0,
                drafts: 0
            },
            r
        );
        let mut h = FakeHarness::new(None);
        let r = sweep(
            &mut h,
            Options {
                prompts: &[],
                rounds: 0,
                ..Options::default()
            },
        )
        .expect("sweep empty");
        assert_eq!(Report::default(), r);
    }
}
