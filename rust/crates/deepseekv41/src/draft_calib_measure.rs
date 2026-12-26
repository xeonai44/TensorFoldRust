//! `TF_DSV41_CALIB=measure` host side: the boot calibration run plan and its
//! samples to [`Costs`].
//!
//! Port of `zig/src/families/deepseek_v41/draft/calib_measure.zig` (432
//! lines) and its host tests (`calib_measure_test.zig`, 183 lines) against
//! `fixtures/calib-measure-golden.json`. `calib_gpu.zig` (the device runner)
//! is not ported.

use tensorfold_core::environment_read::{self, Plain, ReadEnvironment};

use crate::draft_costs::{self, Costs, Point};

/// Upstream: `calib_measure.zig:6  pub const max_rows`.
pub const MAX_ROWS: usize = 16;
/// Upstream: `calib_measure.zig:7  pub const early`.
pub const EARLY: u32 = 8;
/// Upstream: `calib_measure.zig:8  pub const light_reps`.
pub const LIGHT_REPS: u32 = 3;
/// Upstream: `calib_measure.zig:9  pub const cut`.
pub const CUT: u32 = 7;
/// Upstream: `calib_measure.zig:10  pub const slot_rows`.
pub const SLOT_ROWS: u32 = draft_costs::SLOT_ROWS as u32;
/// Upstream: `calib_measure.zig:11  pub const wide`.
pub const WIDE: [u32; 4] = draft_costs::WIDE;
/// Upstream: `calib_measure.zig:12  pub const deep_from`.
pub const DEEP_FROM: u32 = 8;
/// Upstream: `calib_measure.zig:13  pub const max_samples`.
pub const MAX_SAMPLES: usize = 64;
/// Upstream: `calib_measure.zig:42  pub const essential_reps`.
pub const ESSENTIAL_REPS: usize = 2;
/// Upstream: `calib_measure.zig:45  pub const sparse_rows`.
pub const SPARSE_ROWS: [u32; 9] = [1, 2, 3, 4, 5, 6, 8, 12, 16];
/// Upstream: `calib_measure.zig:48  pub const skipped`.
pub const SKIPPED: i64 = i64::MIN;
/// Upstream: `calib_measure.zig:54  pub const launch_wide`.
pub const LAUNCH_WIDE: [u32; 2] = [17, 32];

/// The module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    NoRuns,
    TooManyRuns,
    TooManyRows,
    BadRows,
    BadSamples,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::NoRuns => "NoRuns",
            Error::TooManyRuns => "TooManyRuns",
            Error::TooManyRows => "TooManyRows",
            Error::BadRows => "BadRows",
            Error::BadSamples => "BadSamples",
        })
    }
}

impl std::error::Error for Error {}

fn value<T: Plain, E: ReadEnvironment + ?Sized>(
    env: &E,
    name: &str,
    default: T,
) -> Result<T, Error> {
    let raw = env.get(name);
    let parsed = environment_read::parse(name, raw.as_deref())
        .map_err(|_| Error::InvalidEnvironment)?;
    Ok(match parsed {
        Some(n) => T::decode(n),
        None => default,
    })
}

/// Upstream: `calib_measure.zig:15  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Shape {
    #[default]
    Raw,
    Fit,
}

/// Upstream: `calib_measure.zig:16  pub const Stat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Stat {
    #[default]
    Median,
    Min,
}

/// The timing method (`TF_DSV41_CALIB_SHAPE`, `_REPS`, `_WARM`, `_STAT`,
/// `_RECHECK`, `_CYCLE`, `_DEEP_REPS`).
///
/// Upstream: `calib_measure.zig:19  pub const Method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Method {
    pub reps: u32,
    pub warm: u32,
    pub stat: Stat,
    pub recheck: u32,
    pub shape: Shape,
    pub cycle: u32,
    pub deep: u32,
    pub budget_ms: u32,
    pub sparse: bool,
}

impl Default for Method {
    fn default() -> Method {
        Method {
            reps: 5,
            warm: 3,
            stat: Stat::Median,
            recheck: 4,
            shape: Shape::Raw,
            cycle: 4,
            deep: 5,
            budget_ms: 0,
            sparse: false,
        }
    }
}

/// The method for a backend whose launch carries at most 16 rows.
///
/// Upstream: `calib_measure.zig:51  pub const launch_bound`.
pub const LAUNCH_BOUND: Method = Method {
    reps: 3,
    warm: 1,
    stat: Stat::Min,
    recheck: 0,
    shape: Shape::Raw,
    cycle: 4,
    deep: 5,
    budget_ms: 1000,
    sparse: true,
};

/// Upstream: `calib_measure.zig:60  pub fn method`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed knob.
pub fn method<E: ReadEnvironment + ?Sized>(env: &E) -> Result<Method, Error> {
    method_from(env, Method::default())
}

/// `method` where a backend's own defaults (`base`) stand in for the
/// reference's when the shape is not named.
///
/// Upstream: `calib_measure.zig:65  pub fn methodFrom`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed knob.
pub fn method_from<E: ReadEnvironment + ?Sized>(
    env: &E,
    base: Method,
) -> Result<Method, Error> {
    let raw_shape = env.get("TF_DSV41_CALIB_SHAPE");
    let named = environment_read::parse("TF_DSV41_CALIB_SHAPE", raw_shape.as_deref())
        .map_err(|_| Error::InvalidEnvironment)?;
    let shape = match named {
        Some(0) => Shape::Raw,
        Some(1) => Shape::Fit,
        Some(_) => return Err(Error::InvalidEnvironment),
        None => base.shape,
    };
    let d = match named {
        None => base,
        Some(0) => Method::default(),
        Some(_) => Method {
            shape: Shape::Fit,
            warm: 2,
            recheck: 2,
            cycle: 0,
            deep: 3,
            ..Method::default()
        },
    };
    let stat_idx = value::<u64, _>(env, "TF_DSV41_CALIB_STAT", d.stat as u64)?;
    let stat = match stat_idx {
        0 => Stat::Median,
        1 => Stat::Min,
        _ => return Err(Error::InvalidEnvironment),
    };
    Ok(Method {
        reps: value(env, "TF_DSV41_CALIB_REPS", d.reps)?,
        warm: value(env, "TF_DSV41_CALIB_WARM", d.warm)?,
        stat,
        recheck: value(env, "TF_DSV41_CALIB_RECHECK", d.recheck)?,
        shape,
        cycle: value(env, "TF_DSV41_CALIB_CYCLE", d.cycle)?,
        deep: value(env, "TF_DSV41_CALIB_DEEP_REPS", d.deep)?,
        budget_ms: value(env, "TF_DSV41_CALIB_BUDGET_MS", d.budget_ms)?,
        sparse: d.sparse,
    })
}

fn median_of(xs: &mut [f64]) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = xs.len() / 2;
    if xs.len() % 2 == 1 {
        xs[m]
    } else {
        (xs[m - 1] + xs[m]) / 2.0
    }
}

/// The median (mean of the middle two when even) or minimum of a window's
/// timed runs.
///
/// Upstream: `calib_measure.zig:84  pub fn statistic`.
///
/// # Errors
/// [`Error::NoRuns`] for an empty window; [`Error::TooManyRuns`] past
/// [`MAX_SAMPLES`].
pub fn statistic(samples: &[f64], stat: Stat) -> Result<f64, Error> {
    if samples.is_empty() {
        return Err(Error::NoRuns);
    }
    if samples.len() > MAX_SAMPLES {
        return Err(Error::TooManyRuns);
    }
    let mut xs = samples.to_vec();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if stat == Stat::Min {
        return Ok(xs[0]);
    }
    let m = xs.len() / 2;
    Ok(if xs.len() % 2 == 1 {
        xs[m]
    } else {
        (xs[m - 1] + xs[m]) / 2.0
    })
}

/// The median of pairwise slopes, then the median intercept.
///
/// Upstream: `calib_measure.zig:104  pub fn fitLine`.
///
/// # Errors
/// [`Error::NoRuns`] when fewer than two points are given.
pub fn fit_line(rows: &[f64], ys: &[f64]) -> Result<(f64, f64), Error> {
    let mut slopes = Vec::new();
    for i in 0..rows.len() {
        for j in i + 1..rows.len() {
            slopes.push((ys[j] - ys[i]) / (rows[j] - rows[i]));
        }
    }
    if slopes.is_empty() {
        return Err(Error::NoRuns);
    }
    let slope = median_of(&mut slopes);
    let bases: Vec<f64> = rows
        .iter()
        .zip(ys)
        .map(|(r, y)| y - slope * r)
        .collect();
    let base = median_of(&mut bases.clone());
    Ok((base, slope))
}

/// VERSION 3's table: 1 row as measured, 2..8 on a fitted line, 9+ on their
/// own line from the 8-row value, monotone.
///
/// Upstream: `calib_measure.zig:119  pub fn fit`.
///
/// # Errors
/// [`Error::TooManyRows`] past [`MAX_ROWS`].
pub fn fit(v: &[f64]) -> Result<Vec<f64>, Error> {
    if v.len() < 3 {
        return Ok(v.to_vec());
    }
    let first = v.len().min(DEEP_FROM as usize);
    if v.len() > MAX_ROWS {
        return Err(Error::TooManyRows);
    }
    let mut xs = [0.0f64; MAX_ROWS];
    let mut ys = [0.0f64; MAX_ROWS];
    for (r, i) in (2..=first).zip(0..) {
        xs[i] = r as f64;
        ys[i] = v[r - 1];
    }
    let (base, slope) = fit_line(&xs[..first - 1], &ys[..first - 1])?;
    let mut out = vec![0.0f64; v.len()];
    out[0] = v[0];
    for r in 2..=first {
        out[r - 1] = base + slope * r as f64;
    }
    if v.len() > first {
        for (r, i) in (first..=v.len()).zip(0..) {
            xs[i] = r as f64;
            ys[i] = v[r - 1];
        }
        let (_, slope2) = fit_line(&xs[..v.len() - first + 1], &ys[..v.len() - first + 1])?;
        for r in first + 1..=v.len() {
            out[r - 1] = out[first - 1] + slope2.max(0.0) * (r - first) as f64;
        }
    }
    for i in 1..out.len() {
        out[i] = out[i].max(out[i - 1]);
    }
    Ok(out)
}

/// `raw` = monotone, `fit` = fit.
///
/// Upstream: `calib_measure.zig:146  pub fn tableOf`.
///
/// # Errors
/// As [`fit`].
pub fn table_of(times: &[f64], shape: Shape) -> Result<Vec<f64>, Error> {
    if shape == Shape::Fit {
        return fit(times);
    }
    let mut t = times.to_vec();
    draft_costs::monotone(&mut t);
    Ok(t)
}

/// `total` rows over `out.len()` slots, as even as can be (the first slots one
/// more).
///
/// Upstream: `calib_measure.zig:154  pub fn split`.
pub fn split(total: u32, out: &mut [u32]) {
    let n = out.len() as u32;
    for (i, o) in out.iter_mut().enumerate() {
        *o = total / n + u32::from((i as u32) < total % n);
    }
}

/// The wide buckets `slots` slots can time, past `rows`, from `list`.
///
/// Upstream: `calib_measure.zig:161  pub fn pickWide`.
pub fn pick_wide(
    slots: u32,
    rows_cap: u64,
    rows: u32,
    list: &[u32],
    out: &mut [u32; 4],
) -> usize {
    let mut n = 0usize;
    let top = rows_cap.min(u64::from(SLOT_ROWS) * u64::from(slots.max(1)));
    for &b in list {
        if rows < b && u64::from(b) <= top && n < out.len() {
            out[n] = b;
            n += 1;
        }
    }
    n
}

/// The reference's wide buckets.
///
/// Upstream: `calib_measure.zig:172  pub fn wideBuckets`.
pub fn wide_buckets(slots: u32, rows_cap: u64, rows: u32, out: &mut [u32; 4]) -> usize {
    pick_wide(slots, rows_cap, rows, &WIDE, out)
}

fn ceil_div(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Upstream: `calib_measure.zig:180  pub const Seg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub slot: u32,
    pub rows: u32,
}

/// Upstream: `calib_measure.zig:181  pub const What`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    Sweep(u32),
    Recheck(u32),
    Shared(u32),
    Draft,
}

/// Upstream: `calib_measure.zig:182  pub const Run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub segs: [Seg; 4],
    pub nsegs: u8,
    pub warm: bool,
    pub what: What,
    pub must: bool,
}

impl Run {
    fn empty(warm: bool, what: What, nsegs: u8) -> Run {
        Run {
            segs: [Seg { slot: 0, rows: 0 }; 4],
            nsegs,
            warm,
            what,
            must: false,
        }
    }

    /// The timed run's segments.
    ///
    /// Upstream: `calib_measure.zig:195  segments`.
    #[must_use]
    pub fn segments(&self) -> &[Seg] {
        &self.segs[..self.nsegs as usize]
    }
}

/// Rows marked -1 take the line between their timed neighbours.
///
/// Upstream: `calib_measure.zig:200  fn interpolate`.
///
/// # Errors
/// [`Error::NoRuns`] when empty or the endpoints are untimed.
pub fn interpolate(v: &mut [f64]) -> Result<(), Error> {
    if v.is_empty() || v[v.len() - 1] < 0.0 || v[0] < 0.0 {
        return Err(Error::NoRuns);
    }
    let mut lo = 0usize;
    for i in 1..v.len() {
        if v[i] < 0.0 {
            continue;
        }
        for k in lo + 1..i {
            v[k] = v[lo]
                + (v[i] - v[lo]) * (k - lo) as f64 / (i - lo) as f64;
        }
        lo = i;
    }
    Ok(())
}

/// The measurement's timed runs, in the reference order.
///
/// Upstream: `calib_measure.zig:214  pub const Plan`.
#[derive(Clone, Debug)]
pub struct Plan {
    pub rows: u32,
    pub n: u32,
    pub wide_buf: [u32; 4],
    pub nwide: u32,
    pub per_slot: bool,
    pub draft: bool,
    pub m: Method,
    pub runs: Vec<Run>,
}

fn one(r: u32, warm: bool, recheck: bool) -> Run {
    let mut x = Run::empty(
        warm,
        if recheck {
            What::Recheck(r)
        } else {
            What::Sweep(r)
        },
        1,
    );
    x.segs[0] = Seg { slot: 0, rows: r };
    x
}

fn wide_run(b: u32, j: u32, warm: bool) -> Run {
    let k = ceil_div(b, SLOT_ROWS) as usize;
    let mut parts = [0u32; 4];
    split(b, &mut parts[..k]);
    let mut x = Run::empty(warm, What::Shared(j), k as u8);
    for i in 0..k {
        x.segs[i] = Seg {
            slot: i as u32,
            rows: parts[i],
        };
    }
    x
}

impl Plan {
    /// Upstream: `calib_measure.zig:228  pub fn init`.
    ///
    /// # Errors
    /// As [`Plan::init_wide`].
    pub fn new(
        slots: u32,
        rows_cap: u64,
        rows: u32,
        m: Method,
        draft: bool,
    ) -> Result<Plan, Error> {
        Plan::init_wide(slots, rows_cap, rows, m, draft, &WIDE)
    }

    /// `init` timing the shared windows of `list` in place of the reference's.
    ///
    /// Upstream: `calib_measure.zig:233  pub fn initWide`.
    ///
    /// # Errors
    /// [`Error::BadRows`] unless `1 <= rows <= MAX_ROWS`.
    pub fn init_wide(
        slots: u32,
        rows_cap: u64,
        rows: u32,
        m: Method,
        draft: bool,
        list: &[u32],
    ) -> Result<Plan, Error> {
        if rows == 0 || rows > MAX_ROWS as u32 {
            return Err(Error::BadRows);
        }
        let mut p = Plan {
            rows,
            n: 1,
            wide_buf: [0; 4],
            nwide: 0,
            per_slot: false,
            draft,
            m,
            runs: Vec::new(),
        };
        let mut wide = [0u32; 4];
        let wn = pick_wide(slots, rows_cap, rows, list, &mut wide);
        p.wide_buf = wide;
        p.nwide = wn as u32;
        let w = &wide[..wn];
        let want = if wn > 0 {
            2.max(ceil_div(w[wn - 1], SLOT_ROWS))
        } else {
            2
        };
        p.n = slots.max(1).min(want);
        p.per_slot = p.n >= 2 && rows >= 8;
        if m.sparse {
            p.sparse_passes(w);
            return Ok(p);
        }
        p.block(rows.min(EARLY), false);
        for r in EARLY + 1..=rows {
            p.add(
                &[Seg { slot: 0, rows: r }],
                What::Sweep(r),
                1,
                m.deep,
            );
        }
        let mut j = 0u32;
        if p.per_slot {
            p.add(
                &[
                    Seg { slot: 0, rows: 4 },
                    Seg { slot: 1, rows: 4 },
                ],
                What::Shared(j),
                1,
                LIGHT_REPS,
            );
            j += 1;
        }
        for &b in w {
            let wr = wide_run(b, j, false);
            p.add(wr.segments(), What::Shared(j), 1, LIGHT_REPS);
            j += 1;
        }
        p.block(m.recheck.min(rows), true);
        if draft {
            p.add(&[], What::Draft, 1, LIGHT_REPS);
        }
        Ok(p)
    }

    fn sparse_passes(&mut self, w: &[u32]) {
        self.runs.push(one(1, true, false));
        if self.draft {
            self.runs.push(Run::empty(true, What::Draft, 0));
        }
        for _ in 0..self.m.reps {
            for &r in &SPARSE_ROWS {
                if r <= self.rows {
                    self.runs.push(one(r, false, false));
                }
            }
            let mut j = 0u32;
            if self.per_slot {
                let mut x = Run::empty(false, What::Shared(j), 2);
                x.segs[0] = Seg { slot: 0, rows: 4 };
                x.segs[1] = Seg { slot: 1, rows: 4 };
                self.runs.push(x);
                j += 1;
            }
            for &b in w {
                self.runs.push(wide_run(b, j, false));
                j += 1;
            }
            if self.draft {
                self.runs.push(Run::empty(false, What::Draft, 0));
            }
        }
        if self.per_slot {
            for _ in 0..ESSENTIAL_REPS {
                let mut eight = one(8, false, false);
                eight.must = true;
                self.runs.push(eight);
                let mut pair = Run::empty(false, What::Shared(0), 2);
                pair.must = true;
                pair.segs[0] = Seg { slot: 0, rows: 4 };
                pair.segs[1] = Seg { slot: 1, rows: 4 };
                self.runs.push(pair);
            }
        }
    }

    /// The wide buckets the plan times.
    ///
    /// Upstream: `calib_measure.zig:289  wideBucketsOf`.
    #[must_use]
    pub fn wide_buckets_of(&self) -> &[u32] {
        &self.wide_buf[..self.nwide as usize]
    }

    /// Entries a rank gathers: `[draft, rows 1..rows, shared windows...]`.
    ///
    /// Upstream: `calib_measure.zig:294  entries`.
    #[must_use]
    pub fn entries(&self) -> usize {
        1 + self.rows as usize
            + self.nwide as usize
            + usize::from(self.per_slot)
    }

    fn block(&mut self, hi: u32, recheck: bool) {
        let cyc = self.m.cycle.min(hi);
        for k in 0..self.m.warm + self.m.reps {
            for r in 1..=cyc {
                self.runs.push(one(r, k < self.m.warm, recheck));
            }
        }
        for r in cyc + 1..=hi {
            for k in 0..self.m.warm + self.m.reps {
                self.runs.push(one(r, k < self.m.warm, recheck));
            }
        }
    }

    fn add(&mut self, segs: &[Seg], what: What, warm: u32, reps: u32) {
        for k in 0..warm + reps {
            let mut x = Run::empty(k < warm, what, segs.len() as u8);
            x.segs[..segs.len()].copy_from_slice(segs);
            self.runs.push(x);
        }
    }

    /// One rank's kept ms `[draft, rows 1..rows (lower of sweep, recheck),
    /// shared...]` from `runs`-order samples.
    ///
    /// Upstream: `calib_measure.zig:333  pub fn values`.
    ///
    /// # Errors
    /// [`Error::BadSamples`], [`Error::NoRuns`], [`Error::TooManyRuns`].
    pub fn values(&self, samples: &[f64], out: &mut [f64]) -> Result<(), Error> {
        if samples.len() != self.runs.len() || out.len() != self.entries() {
            return Err(Error::BadSamples);
        }
        let mut buf = [0.0f64; MAX_SAMPLES];
        out[0] = 0.0;
        for i in 0..self.rows as usize {
            let stat = self.stat(samples, What::Sweep(i as u32 + 1), &mut buf)?;
            out[1 + i] = match stat {
                Some(x) => x,
                None if self.m.sparse => -1.0,
                None => return Err(Error::NoRuns),
            };
        }
        if self.m.sparse {
            interpolate(&mut out[1..1 + self.rows as usize])?;
        }
        for i in 0..self.rows as usize {
            if let Some(x) = self.stat(samples, What::Recheck(i as u32 + 1), &mut buf)? {
                out[1 + i] = out[1 + i].min(x);
            }
        }
        let ns = self.nwide as usize + usize::from(self.per_slot);
        for j in 0..ns {
            let stat = self.stat(samples, What::Shared(j as u32), &mut buf)?;
            out[1 + self.rows as usize + j] = stat.ok_or(Error::NoRuns)?;
        }
        if self.draft {
            out[0] = self
                .stat(samples, What::Draft, &mut buf)?
                .ok_or(Error::NoRuns)?;
        }
        Ok(())
    }

    /// Run `at` repeats an entry an earlier run timed.
    ///
    /// Upstream: `calib_measure.zig:353  pub fn repeat`.
    #[must_use]
    pub fn repeat(&self, at: usize) -> bool {
        let run = self.runs[at];
        self.runs[..at]
            .iter()
            .any(|r| !r.warm && r.what == run.what)
    }

    fn stat(
        &self,
        samples: &[f64],
        what: What,
        buf: &mut [f64; MAX_SAMPLES],
    ) -> Result<Option<f64>, Error> {
        let mut n = 0usize;
        for (r, &x) in self.runs.iter().zip(samples) {
            if !r.warm && x >= 0.0 && r.what == what {
                if n == buf.len() {
                    return Err(Error::TooManyRuns);
                }
                buf[n] = x;
                n += 1;
            }
        }
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(statistic(&buf[..n], self.m.stat)?))
    }

    /// The shared table: per-rank microsecond ints, max over ranks, table_of,
    /// Costs.slot, wide buckets, extended.
    ///
    /// Upstream: `calib_measure.zig:368  pub fn build`.
    ///
    /// # Errors
    /// [`Error::BadSamples`], [`Error::NoRuns`], [`Error::TooManyRuns`],
    /// [`Error::TooManyRows`].
    pub fn build(&self, ranks: &[&[f64]]) -> Result<Costs, Error> {
        let e = self.entries();
        let mut both = vec![0.0f64; e];
        for i in 0..e {
            let mut hi = i64::MIN;
            for v in ranks {
                if v.len() != e {
                    return Err(Error::BadSamples);
                }
                hi = hi.max(draft_costs::round_even(v[i] * 1000.0));
            }
            both[i] = hi as f64 / 1000.0;
        }
        let table = table_of(
            &both[1..1 + self.rows as usize],
            self.m.shape,
        )?;
        let mut rest = &both[1 + self.rows as usize..];
        let mut per_slot = 0.0f64;
        if self.per_slot {
            per_slot = (rest[0] - table[7]).max(0.0);
            rest = &rest[1..];
        }
        let mut pts = [Point { rows: 0, ms: 0.0 }; 4];
        let nw = self.nwide as usize;
        for (i, (&b, &t)) in self.wide_buckets_of().iter().zip(rest.iter()).take(nw).enumerate() {
            pts[i] = Point {
                rows: b,
                ms: t - per_slot * f64::from(ceil_div(b, SLOT_ROWS) - 1),
            };
        }
        Ok(Costs {
            verify: draft_costs::extend(&table, &pts[..nw]),
            draft: both[0],
            slot: per_slot,
        })
    }
}

/// The calibration text (prose, a numbered explanation and code).
///
/// Upstream: `calib_measure.zig:409  pub const text`.
pub const TEXT: &str = r#"The committee met on Tuesday to review the quarterly results. Revenue grew by eleven percent, driven mostly
by the new subscription plans, while operating costs stayed flat. Two questions remained open: whether to expand
the support team before the summer, and how to price the enterprise tier for customers with more than fifty seats.

Here is a short function that answers the second question from the usage data:

```python
def enterprise_price(seats: int, base: float = 12.0, discount: float = 0.15) -> float:
    """Monthly price for a team: the first fifty seats at the base rate, the rest discounted."""
    if seats <= 50:
        return seats * base
    return 50 * base + (seats - 50) * base * (1.0 - discount)


for team in (10, 50, 120):
    print(f"{team} seats: ${enterprise_price(team):,.2f} a month")
```

In summary, the pricing keeps small teams unchanged and rewards larger ones, and the"#;

/// Upstream: `calib_measure.zig:433  pub const prompt_max`.
pub const PROMPT_MAX: usize = 256;

/// Ids below `vocab` (filtered in place), the first `PROMPT_MAX`, or the
/// fallback ids when fewer than 16 remain.
///
/// Upstream: `calib_measure.zig:436  pub fn promptIds`.
pub fn prompt_ids<'a>(ids: &'a mut [u32], vocab: u32, fb: &'a mut [u32; 64]) -> &'a [u32] {
    let mut n = 0usize;
    for i in 0..ids.len() {
        let t = ids[i];
        if t < vocab && n < PROMPT_MAX {
            ids[n] = t;
            n += 1;
        }
    }
    if n >= 16 {
        return &ids[..n];
    }
    fallback_ids(vocab, fb)
}

/// 64 ids spread over the vocabulary by a fixed rule.
///
/// Upstream: `calib_measure.zig:448  pub fn fallbackIds`.
pub fn fallback_ids(vocab: u32, out: &mut [u32; 64]) -> &[u32] {
    let m: u64 = (i64::from(vocab) - 2).max(1) as u64;
    for (i, o) in out.iter_mut().enumerate() {
        *o = ((7919u64 * (i as u64 + 1) + 104729) % m + 1) as u32;
    }
    &out[..]
}

/// Slot `i`'s prompt is `prompt_len` less its last `CUT * i` tokens (when
/// more than 8 remain).
///
/// Upstream: `calib_measure.zig:458  pub fn cutOf`.
#[must_use]
pub fn cut_of(prompt_len: usize, i: u32) -> usize {
    let c = CUT as usize * i as usize;
    if prompt_len > c + 8 {
        prompt_len - c
    } else {
        prompt_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::collections::HashMap;

    const GOLDEN: &str = include_str!("../fixtures/calib-measure-golden.json");

    struct Env(HashMap<String, String>);

    impl ReadEnvironment for Env {
        fn get(&self, name: &str) -> Option<String> {
            self.0.get(name).cloned()
        }
    }

    impl Env {
        fn of(v: &Value) -> Env {
            let mut m = HashMap::new();
            if let Some(o) = v.as_object() {
                for (k, x) in o {
                    if let Some(s) = x.as_str() {
                        m.insert(k.clone(), s.to_owned());
                    }
                }
            }
            Env(m)
        }
    }

    fn num(v: &Value) -> f64 {
        v.as_f64().expect("number")
    }

    fn floats(v: &Value) -> Vec<f64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(num)
            .collect()
    }

    /// Mirrors `calib_measure_test.zig:41  test "the measurement equals Python's calib.measure: runs, gathered ints and the table"`.
    #[test]
    fn the_measurement_equals_pythons_calib_measure() {
        let parsed: Value = serde_json::from_str(GOLDEN).expect("golden");
        let cases = parsed["cases"].as_array().expect("cases");
        assert!(cases.len() >= 5);
        for cv in cases {
            let m = method(&Env::of(&cv["env"])).expect("method");
            let slots = cv["slots"].as_u64().expect("slots") as u32;
            let p = Plan::new(
                slots,
                cv["cap"].as_u64().expect("cap"),
                MAX_ROWS as u32,
                m,
                cv["draft"].as_bool().expect("draft"),
            )
            .expect("plan");
            assert_eq!(cv["n"].as_u64().expect("n") as u32, p.n);
            let wide = cv["wide"].as_array().expect("wide");
            assert_eq!(wide.len(), p.wide_buckets_of().len());
            for (w, &b) in wide.iter().zip(p.wide_buckets_of()) {
                assert_eq!(w.as_u64().expect("wide") as u32, b);
            }
            let calls = cv["calls"].as_array().expect("calls");
            assert_eq!(calls.len(), p.runs.len());
            for (call, run) in calls.iter().zip(&p.runs) {
                if let Some(s) = call.as_str() {
                    assert_eq!("draft", s);
                    assert!(run.what == What::Draft && run.nsegs == 0);
                    continue;
                }
                let segs = call.as_array().expect("segs");
                assert_eq!(segs.len(), run.nsegs as usize);
                for (s, r) in segs.iter().zip(run.segments()) {
                    let a = s.as_array().expect("seg");
                    assert_eq!(a[0].as_u64().expect("slot") as u32, r.slot);
                    assert_eq!(a[1].as_u64().expect("rows") as u32, r.rows);
                }
            }
            let mut ranks: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            for rk in 0..2 {
                let samples = floats(&cv["samples"][rk]);
                ranks[rk] = vec![0.0f64; p.entries()];
                p.values(&samples, &mut ranks[rk]).expect("values");
                let ints = cv["ints"][rk].as_array().expect("ints");
                assert_eq!(ints.len(), ranks[rk].len());
                for (want, &got) in ints.iter().zip(&ranks[rk]) {
                    assert_eq!(
                        want.as_i64().expect("int"),
                        draft_costs::round_even(got * 1000.0)
                    );
                }
            }
            let got = p.build(&[&ranks[0], &ranks[1]]).expect("build");
            let want = &cv["costs"];
            let verify = want["verify"].as_array().expect("verify");
            assert_eq!(verify.len(), got.verify.len());
            for (x, &y) in verify.iter().zip(&got.verify) {
                assert_eq!(num(x), y);
            }
            assert_eq!(num(&want["draft"]), got.draft);
            assert_eq!(num(&want["slot"]), got.slot);
            let ints = got.encode();
            let back = Costs::decode(&ints).expect("decode");
            for (&x, &y) in back.verify.iter().zip(&got.verify) {
                assert_eq!(
                    ((draft_costs::round_even(y * 1000.0)).max(1)) as f64 / 1000.0,
                    x
                );
            }
        }
    }

    /// Mirrors `calib_measure_test.zig:97  test "method, statistic, table_of, extend, split, wide_buckets and fallback_ids equal Python's"`.
    #[test]
    fn pure_helpers_equal_pythons() {
        let parsed: Value = serde_json::from_str(GOLDEN).expect("golden");
        let pure = &parsed["pure"];
        for x in pure["statistic"].as_array().expect("statistic") {
            let xs = floats(&x["xs"]);
            assert_eq!(num(&x["median"]), statistic(&xs, Stat::Median).unwrap());
            assert_eq!(num(&x["min"]), statistic(&xs, Stat::Min).unwrap());
        }
        for x in pure["table"].as_array().expect("table") {
            let times = floats(&x["times"]);
            for (sh, tag) in [(Shape::Raw, "raw"), (Shape::Fit, "fit")] {
                let want = floats(&x[tag]);
                let got = table_of(&times, sh).unwrap();
                assert_eq!(want, got);
            }
        }
        for x in pure["extend"].as_array().expect("extend") {
            let table = floats(&x["table"]);
            let pts: Vec<Point> = x["points"]
                .as_array()
                .expect("points")
                .iter()
                .map(|v| Point {
                    rows: v[0].as_u64().expect("rows") as u32,
                    ms: num(&v[1]),
                })
                .collect();
            let got = draft_costs::extend(&table, &pts);
            assert_eq!(floats(&x["out"]), got);
        }
        for x in pure["split"].as_array().expect("split") {
            let mut out = [0u32; 8];
            let n = x["n"].as_u64().expect("n") as usize;
            split(x["total"].as_u64().expect("total") as u32, &mut out[..n]);
            let want = x["out"].as_array().expect("out");
            for (w, &g) in want.iter().zip(&out[..n]) {
                assert_eq!(w.as_u64().expect("out") as u32, g);
            }
        }
        for x in pure["wide"].as_array().expect("wide") {
            let mut buf = [0u32; 4];
            let n = wide_buckets(
                x["slots"].as_u64().expect("slots") as u32,
                x["cap"].as_u64().expect("cap"),
                MAX_ROWS as u32,
                &mut buf,
            );
            let want = x["out"].as_array().expect("out");
            assert_eq!(want.len(), n);
            for (w, &g) in want.iter().zip(&buf[..n]) {
                assert_eq!(w.as_u64().expect("out") as u32, g);
            }
        }
        assert_eq!(pure["text"].as_str().expect("text"), TEXT);
        let mut methods = 0usize;
        for x in pure["method"].as_array().expect("method") {
            let got = method(&Env::of(&x["env"]));
            let want = &x["out"];
            if want.is_null() {
                assert!(got.is_err());
                continue;
            }
            let m = got.expect("method");
            assert_eq!(want["reps"].as_u64().unwrap() as u32, m.reps);
            assert_eq!(want["warm"].as_u64().unwrap() as u32, m.warm);
            assert_eq!(want["recheck"].as_u64().unwrap() as u32, m.recheck);
            assert_eq!(want["cycle"].as_u64().unwrap() as u32, m.cycle);
            assert_eq!(want["deep"].as_u64().unwrap() as u32, m.deep);
            assert_eq!(want["stat"].as_str().unwrap(), stat_tag(m.stat));
            assert_eq!(want["shape"].as_str().unwrap(), shape_tag(m.shape));
            methods += 1;
        }
        assert!(methods >= 4);
        for x in pure["fallback"].as_array().expect("fallback") {
            let mut buf = [0u32; 64];
            let got = fallback_ids(x["vocab"].as_u64().expect("vocab") as u32, &mut buf);
            let out = x["out"].as_array().expect("out");
            for (w, &g) in out.iter().zip(got) {
                assert_eq!(w.as_u64().expect("out") as u32, g);
            }
        }
    }

    fn stat_tag(s: Stat) -> &'static str {
        match s {
            Stat::Median => "median",
            Stat::Min => "min",
        }
    }

    fn shape_tag(s: Shape) -> &'static str {
        match s {
            Shape::Raw => "raw",
            Shape::Fit => "fit",
        }
    }

    /// Mirrors `calib_measure_test.zig:168  test "the calibration prompt: ids past the vocabulary dropped, at most 256, fallback under 16; slot cuts"`.
    #[test]
    fn the_calibration_prompt_filters_and_cuts() {
        let mut ids = [0u32; 300];
        for (i, t) in ids.iter_mut().enumerate() {
            *t = if i % 10 == 3 { 200_000 } else { i as u32 };
        }
        let mut fb = [0u32; 64];
        let got = prompt_ids(&mut ids, 129_280, &mut fb);
        assert_eq!(got.len(), 256);
        assert_eq!(got[3], 4);
        let mut few = [1u32, 2, 3];
        let mut fb2 = [0u32; 64];
        assert_eq!(prompt_ids(&mut few, 129_280, &mut fb2).len(), 64);
        assert_eq!(cut_of(120, 0), 120);
        assert_eq!(cut_of(120, 1), 113);
        assert_eq!(cut_of(20, 2), 20);
        assert!(TEXT.ends_with("and the") && TEXT.starts_with("The committee"));
    }
}
