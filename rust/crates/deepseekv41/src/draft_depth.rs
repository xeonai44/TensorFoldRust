//! Cost-derived DSpark depth: verify the `k` drafts maximizing
//! `E(k) - lambda verify[k]`; clock-free, so ranks agree.
//!
//! Port of `zig/src/families/deepseek_v41/draft/depth.zig` (450 lines): the
//! pure host depth rule, its rate rings, joint allocation with expansion and
//! sibling trees, plus the two host tests.

use crate::calib::{Calibration, Stats};
use crate::draft_costs::Costs;
use crate::draft_joint::{self, PySum};
use crate::draft_tree::{self, Dup, Plan};

pub const RATE_WINDOW: usize = 16;
pub const SLOT_ROWS: usize = 16;
const COSTS_ROWS: usize = 64;

/// `[E(0) .. E(len)]`: tokens a round verifying `k` drafts commits on
/// average, into `out` (len + 1).
///
/// Upstream: `depth.zig:16  pub fn expectedTokens`.
pub fn expected_tokens(qs: &[f64], out: &mut [f64]) {
    let mut run = 1.0;
    let mut e = 1.0;
    if out.is_empty() {
        return;
    }
    out[0] = 1.0;
    for (i, &q) in qs.iter().enumerate() {
        if i + 1 >= out.len() {
            break;
        }
        run *= q;
        e += run;
        out[i + 1] = e;
    }
}

/// The best depth and its surplus.
///
/// Upstream: `depth.zig:28  pub const Best`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    pub k: usize,
    pub surplus: f64,
}

/// The `k` from `least` to `len(qs)` (bounded by the table) maximizing
/// `E(k) - rate verify[k]`; ties to the smaller `k`.
///
/// Upstream: `depth.zig:31  pub fn bestK`.
#[must_use]
pub fn best_k(qs: &[f64], verify: &[f64], rate: f64, least: usize) -> Best {
    let mut es = [0.0f64; SLOT_ROWS + 1];
    let n = qs.len().min(SLOT_ROWS);
    expected_tokens(&qs[..n], &mut es[..=n]);
    if verify.is_empty() {
        return Best { k: 0, surplus: f64::NEG_INFINITY };
    }
    let top = n.min(verify.len() - 1);
    let mut best = Best { k: 0, surplus: f64::NEG_INFINITY };
    let mut k = least;
    while k <= top {
        let s = es[k] - rate * verify[k];
        if s > best.surplus + 1e-12 {
            best = Best { k, surplus: s };
        }
        k += 1;
    }
    best
}

/// Upstream: `depth.zig:12  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Cost,
    Static,
}

/// The knobs (`TF_DSV41_DEPTH`, `_DRAFT_DEPTH`, `_DRAFT_SKIP`, `_DEPTH_JOINT`,
/// `_DEPTH_FAIR`, `_DEPTH_HOST_MS`, `_GRAPH_ROWS_MAX`).
///
/// Upstream: `depth.zig:15  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub mode: Mode,
    pub cap: usize,
    pub skip: bool,
    pub joint: u8,
    pub fair: f64,
    pub host_ms: f64,
    pub max_rows: u64,
    pub code_accept: bool,
    pub context_bucket: u64,
    pub plain_streams: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            mode: Mode::Cost,
            cap: 5,
            skip: true,
            joint: 1,
            fair: draft_joint::FAIR,
            host_ms: draft_joint::HOST_MS,
            max_rows: 64,
            code_accept: false,
            context_bucket: 2048,
            plain_streams: 0,
        }
    }
}

/// The last `RATE_WINDOW` rounds: (tokens, modelled ms), oldest first.
///
/// Upstream: `depth.zig:60  pub const Ring`.
#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub items: [Round; RATE_WINDOW],
    pub len: usize,
    pub head: usize,
}

/// Upstream: `depth.zig:57  pub const Round`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Round {
    pub tokens: f64,
    pub ms: f64,
}

impl Default for Ring {
    fn default() -> Ring {
        Ring {
            items: [Round::default(); RATE_WINDOW],
            len: 0,
            head: 0,
        }
    }
}

impl Ring {
    /// Upstream: `depth.zig:65  pub fn push`.
    pub fn push(&mut self, x: Round) {
        self.items[(self.head + self.len) % RATE_WINDOW] = x;
        if self.len < RATE_WINDOW {
            self.len += 1;
        } else {
            self.head = (self.head + 1) % RATE_WINDOW;
        }
    }

    fn sums(&self) -> Round {
        let mut tokens = 0.0f64; // whole tokens: exact
        let mut ms = PySum::default();
        for i in 0..self.len {
            let x = self.items[(self.head + i) % RATE_WINDOW];
            tokens += x.tokens;
            ms.add(x.ms);
        }
        Round {
            tokens,
            ms: ms.total(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct First {
    pub token: u32,
    pub p: f64,
}

/// Upstream: `depth.zig:84  pub const Slot`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Slot {
    pub rounds: Ring,
    pub used: [f64; SLOT_ROWS],
    pub used_len: usize,
    pub drafted: bool,
    pub first: Option<First>,
    pub q1: Option<f64>,
    pub rows: usize,
    pub keep: usize,
    pub ms: Option<f64>,
}

impl Slot {
    fn use_conf(&mut self, conf: &[f64]) {
        self.used_len = conf.len().min(SLOT_ROWS);
        self.used[..self.used_len].copy_from_slice(&conf[..self.used_len]);
    }
}

#[derive(Clone, Copy, Debug)]
struct Acc {
    slot: u32,
    tokens: f64,
    rows: u64,
    drafted: bool,
}

/// Upstream: `depth.zig:103  pub const Depth`.
#[derive(Clone, Debug)]
pub struct Depth {
    pub set: Settings,
    pub costs: Costs,
    pub cal: Calibration,
    pub stats: Stats,
    pub slots: Vec<Option<Slot>>,
    acc: Vec<Acc>,
    agg: [Ring; COSTS_ROWS + 1],
    pub expanded_rounds: u64,
    pub expanded_rows: u64,
    pub forward_rows: u64,
}

impl Depth {
    /// `costs` is copied; `block` is the DSpark block (the calibration's positions).
    ///
    /// Upstream: `depth.zig:119  pub fn init`.
    #[must_use]
    pub fn new(costs: Costs, block: usize, set: Settings) -> Depth {
        Depth {
            set,
            costs,
            cal: Calibration::new(block),
            stats: Stats {
                positions: block,
                ..Stats::default()
            },
            slots: Vec::new(),
            acc: Vec::new(),
            agg: [Ring::default(); COSTS_ROWS + 1],
            expanded_rounds: 0,
            expanded_rows: 0,
            forward_rows: 16,
        }
    }

    /// Upstream: `depth.zig:132  pub fn reset`.
    pub fn reset(&mut self, slot: u32) {
        if (slot as usize) < self.slots.len() {
            self.slots[slot as usize] = None;
        }
    }

    fn ensure(&mut self, slot: u32) {
        while self.slots.len() <= slot as usize {
            self.slots.push(None);
        }
        if self.slots[slot as usize].is_none() {
            self.slots[slot as usize] = Some(Slot::default());
        }
    }

    /// Upstream: `depth.zig:136  pub fn state`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    pub fn state(&mut self, slot: u32) -> Result<&mut Slot, std::convert::Infallible> {
        self.ensure(slot);
        Ok(self.slots[slot as usize].as_mut().unwrap())
    }

    /// The slot's committed tokens per modelled ms over its recent rounds
    /// (two a drafting 2-row round before any).
    ///
    /// Upstream: `depth.zig:144  pub fn rate`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    pub fn rate(&mut self, slot: u32) -> Result<f64, std::convert::Infallible> {
        self.ensure(slot);
        let st = self.slots[slot as usize].as_mut().unwrap();
        if st.rounds.len > 0 {
            let s = st.rounds.sums();
            return Ok(s.tokens / s.ms);
        }
        Ok(2.0 / (self.costs.window_ms(2) + self.costs.draft))
    }

    fn least(&self, alone: bool, first: Option<u32>) -> usize {
        usize::from(!(self.set.skip && alone && first.is_some()))
    }

    /// Drafts to verify of `conf` (`1 .. min(most, len, cap)`; `0 ..` when
    /// alone with zero depth on and `first` known).
    ///
    /// Upstream: `depth.zig:158  pub fn choose`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    pub fn choose(
        &mut self,
        slot: u32,
        conf: &[f64],
        most: usize,
        alone: bool,
        first: Option<u32>,
    ) -> Result<usize, std::convert::Infallible> {
        let top = most.min(conf.len()).min(self.set.cap);
        self.ensure(slot);
        {
            let st = self.slots[slot as usize].as_mut().unwrap();
            st.first = None;
            st.q1 = None;
            st.ms = None;
            if top == 0 {
                st.used_len = 0;
                st.drafted = false;
                return Ok(0);
            }
        }
        let mut k = top;
        if self.set.mode == Mode::Cost {
            let mut qs = [0.0f64; SLOT_ROWS];
            for (j, p) in conf[..top].iter().enumerate() {
                qs[j] = self.cal.q(j, *p);
            }
            let lo = self.least(alone, first);
            let r = self.rate(slot)?;
            k = lo.max(best_k(&qs[..top], &self.costs.verify, r, lo).k.min(top));
            let st = self.slots[slot as usize].as_mut().unwrap();
            st.q1 = Some(qs[0]);
            if k == 0 {
                if let Some(f) = first {
                    st.first = Some(First {
                        token: f,
                        p: conf[0],
                    });
                }
            }
        }
        let st = self.slots[slot as usize].as_mut().unwrap();
        st.use_conf(&conf[..k]);
        st.drafted = true;
        Ok(k)
    }

    /// Modelled ms of a round: its window of `rows` total rows, each further
    /// window's overhead, the pass.
    ///
    /// Upstream: `depth.zig:185  pub fn roundMs`.
    #[must_use]
    pub fn round_ms(&self, rows: u64, windows: u64, drafted: bool) -> f64 {
        self.costs.rows_ms(rows as i64)
            + self.costs.slot * windows.saturating_sub(1) as f64
            + if drafted { self.costs.draft } else { 0.0 }
            + if self.set.joint == 2 {
                self.set.host_ms
            } else {
                0.0
            }
    }

    /// The open round's commits -> one (tokens, modelled ms) of the aggregate
    /// rate by its windows.
    ///
    /// Upstream: `depth.zig:191  fn close`.
    fn close(&mut self) {
        if self.acc.is_empty() {
            return;
        }
        let mut tokens = 0.0f64;
        let mut rows = 0u64;
        let mut drafted = false;
        for a in &self.acc {
            tokens += a.tokens;
            rows += a.rows;
            drafted = drafted || a.drafted;
        }
        let n = self.acc.len();
        let ms = self.round_ms(rows, n as u64, drafted);
        self.agg[n.min(COSTS_ROWS)].push(Round { tokens, ms });
        self.acc.clear();
    }

    /// The aggregate rate of a round of `windows` windows, else two tokens a
    /// drafting window.
    ///
    /// Upstream: `depth.zig:207  pub fn jointRate`.
    #[must_use]
    pub fn joint_rate(&self, windows: usize) -> f64 {
        let r = &self.agg[windows.min(COSTS_ROWS)];
        if r.len > 0 {
            let s = r.sums();
            return s.tokens / s.ms;
        }
        let n = windows.max(1) as u64;
        (2.0 * n as f64) / self.round_ms(2 * n, n, true)
    }

    /// The slot's recent tokens a round, null before its first commit.
    ///
    /// Upstream: `depth.zig:218  pub fn tpr`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    pub fn tpr(&mut self, slot: u32) -> Result<Option<f64>, std::convert::Infallible> {
        self.ensure(slot);
        let st = self.slots[slot as usize].as_mut().unwrap();
        if st.rounds.len == 0 {
            return Ok(None);
        }
        Ok(Some(
            st.rounds.sums().tokens / st.rounds.len as f64,
        ))
    }

    fn eligible(&mut self, a: &Ask<'_>) -> bool {
        self.ensure(a.slot);
        let st = self.slots[a.slot as usize].as_mut().unwrap();
        let rounds = st.rounds.len;
        a.position <= 4096
            && rounds >= 4
            && self.tpr(a.slot).ok().flatten().is_some_and(|t| t >= 3.0)
    }

    fn expandable(&mut self, a: &Ask<'_>, k: usize) -> bool {
        let top = a
            .most
            .min(a.conf.len())
            .min(self.set.cap)
            .min(SLOT_ROWS - 1);
        // Keep context graph keys stable. Past the linear buckets leave the old policy in charge.
        top > k
            && self.set.context_bucket > 0
            && a.position.saturating_add(top as u64) < 16 * self.set.context_bucket
            && (a.position.saturating_add(k as u64)) / self.set.context_bucket
                == a.position.saturating_add(top as u64) / self.set.context_bucket
            && self.eligible(a)
    }

    /// Keep every old depth as a floor. Prose/cold slots are frozen; any
    /// long-context ask preserves the whole round.
    ///
    /// Upstream: `depth.zig:239  fn expand`.
    fn expand(
        &mut self,
        asks: &[Ask<'_>],
        others: u64,
        other_windows: usize,
        ks: &mut [usize],
    ) {
        if !self.set.code_accept
            || self.set.mode != Mode::Cost
            || self.set.joint == 2
            || others != 0
            || asks.len() < 2
        {
            return;
        }
        for a in asks {
            if a.position > 4096 {
                return;
            }
        }
        let mut baseline_rows: u64 = 0;
        for k in ks.iter() {
            baseline_rows += 1 + *k as u64;
        }
        let bucket: u64 = {
            // These are rowtab.BUCKETS. Never enlarge the existing graph or turn one forward into two.
            let mut chosen = None;
            for r in [1u64, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64] {
                if r >= baseline_rows && r <= self.forward_rows {
                    chosen = Some(r);
                    break;
                }
            }
            match chosen {
                Some(r) => r,
                None => return,
            }
        };
        if baseline_rows >= self.set.max_rows.min(bucket) {
            return;
        }
        let mut any = false;
        for (a, k) in asks.iter().zip(ks.iter()) {
            any = any || self.expandable(a, *k);
        }
        if !any {
            return; // cold/prose/full windows allocate no policy scratch
        }
        let mut qbuf = vec![[0.0f64; SLOT_ROWS]; asks.len()];
        let mut info: Vec<(usize, usize)> = Vec::with_capacity(asks.len());
        for (i, (a, k)) in asks.iter().zip(ks.iter()).enumerate() {
            let top_available = a
                .most
                .min(a.conf.len())
                .min(self.set.cap)
                .min(SLOT_ROWS - 1);
            let active = self.expandable(a, *k);
            let top = if active { top_available } else { *k };
            for (j, p) in a.conf[..top].iter().enumerate() {
                qbuf[i][j] = self.cal.q(j, *p);
            }
            info.push((*k, top));
        }
        let slots: Vec<draft_joint::Slot<'_>> = (0..asks.len())
            .map(|i| draft_joint::Slot {
                qs: &qbuf[i][..info[i].1],
                least: info[i].0,
                top: info[i].1,
                weight: 1.0,
            })
            .collect();
        let n = asks.len() + other_windows;
        let fixed = self.costs.draft + self.costs.slot * n.saturating_sub(1) as f64;
        let added = draft_joint::expand(
            &slots,
            others,
            &self.costs,
            fixed,
            self.set.max_rows.min(bucket),
            Some(bucket),
            ks,
        );
        if added == 0 {
            return;
        }
        self.expanded_rounds += 1;
        self.expanded_rows += added as u64;
        for (a, k) in asks.iter().zip(ks.iter()) {
            self.ensure(a.slot);
            let conf = &a.conf[..*k];
            let st = self.slots[a.slot as usize].as_mut().unwrap();
            st.use_conf(conf);
        }
    }

    /// Every DSpark slot's k of one round, together; `others`: rows of the
    /// round's other windows. Writes `ks`.
    ///
    /// Upstream: `depth.zig:276  pub fn chooseJoint`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    pub fn choose_joint(
        &mut self,
        asks: &[Ask<'_>],
        others: u64,
        other_windows: usize,
        alone_in: Option<bool>,
        ks: &mut [usize],
    ) -> Result<(), std::convert::Infallible> {
        self.close();
        let alone = alone_in.unwrap_or(asks.len() == 1 && other_windows == 0)
            && asks.len() == 1
            && other_windows == 0;
        if self.set.joint == 0
            || self.set.mode == Mode::Static
            || alone
            || asks.len() + other_windows <= 1
        {
            for (a, k) in asks.iter().zip(ks.iter_mut()) {
                *k = self.choose(a.slot, a.conf, a.most, alone, a.first)?;
            }
            // Exact-row single windows have no paid padding to spend.
            return Ok(());
        }
        let two = self.set.joint == 2;
        let mut qbuf = vec![[0.0f64; SLOT_ROWS]; asks.len()];
        let mut tops = vec![0usize; asks.len()];
        let mut leasts = vec![0usize; asks.len()];
        let mut weights = vec![1.0f64; asks.len()];
        for (i, a) in asks.iter().enumerate() {
            let t = a
                .most
                .min(a.conf.len())
                .min(self.set.cap)
                .min(SLOT_ROWS - 1);
            tops[i] = t;
            self.ensure(a.slot);
            let mut q1 = None;
            {
                let st = self.slots[a.slot as usize].as_mut().unwrap();
                st.first = None;
                st.q1 = None;
                st.ms = None;
                for (j, p) in a.conf[..t].iter().enumerate() {
                    qbuf[i][j] = self.cal.q(j, *p);
                }
                if t > 0 {
                    q1 = Some(qbuf[i][0]);
                }
                st.q1 = q1;
            }
            leasts[i] = usize::from(!(t == 0 || (two && self.set.skip && a.first.is_some())));
        }
        let r = self.joint_rate(asks.len() + other_windows);
        if two {
            let mut tp = Vec::with_capacity(asks.len());
            for a in asks {
                tp.push(self.tpr(a.slot)?);
            }
            draft_joint::weights(&tp, self.set.fair, &mut weights);
        }
        let slots: Vec<draft_joint::Slot<'_>> = (0..asks.len())
            .map(|i| draft_joint::Slot {
                qs: &qbuf[i][..tops[i]],
                least: leasts[i],
                top: tops[i],
                weight: weights[i],
            })
            .collect();
        let _ = draft_joint::allocate(
            &slots,
            others,
            &self.costs,
            r,
            self.set.max_rows,
            ks,
        );
        self.expand(asks, others, other_windows, ks);
        let mut rows: u64 = others;
        let mut drafts: u64 = 0;
        let mut zero: u64 = 0;
        for ((a, k), t) in asks.iter().zip(ks.iter()).zip(tops.iter()) {
            self.ensure(a.slot);
            let st = self.slots[a.slot as usize].as_mut().unwrap();
            st.use_conf(&a.conf[..*k]);
            st.drafted = *t > 0;
            if *k == 0 && *t > 0 {
                if let Some(f) = a.first {
                    st.first = Some(First {
                        token: f,
                        p: a.conf[0],
                    });
                }
                zero += 1;
            }
            rows += 1 + *k as u64;
            drafts += *k as u64;
        }
        self.stats.joint[0] += 1;
        self.stats.joint[1] += rows;
        self.stats.joint[2] += drafts;
        self.stats.joint[3] += zero;
        Ok(())
    }

    /// `choose` with first-position siblings (`sibs`: their calibrated
    /// chances); `dup`: `tree.plan`'s duplicate pricing.
    ///
    /// Upstream: `depth.zig:336  pub fn chooseTree`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    #[allow(clippy::too_many_arguments)]
    pub fn choose_tree(
        &mut self,
        slot: u32,
        conf: &[f64],
        most: usize,
        sibs: &[f64],
        alone: bool,
        first: Option<u32>,
        dup: Dup,
        sib_rows: usize,
    ) -> Result<TreeChoice, std::convert::Infallible> {
        let top = most.min(conf.len()).min(self.set.cap);
        if top == 0 || self.set.mode == Mode::Static || sibs.is_empty() {
            return Ok(TreeChoice {
                k: self.choose(slot, conf, most, alone, first)?,
                lens: [0; 3],
            });
        }
        self.ensure(slot);
        {
            let st = self.slots[slot as usize].as_mut().unwrap();
            st.first = None;
            st.q1 = None;
            st.ms = None;
        }
        let mut qs = [0.0f64; SLOT_ROWS];
        for (j, p) in conf[..top].iter().enumerate() {
            qs[j] = self.cal.q(j, *p);
        }
        let lo = self.least(alone, first);
        let rate = self.rate(slot)?;
        let p: Plan = draft_tree::plan(
            &qs[..top],
            sibs,
            &qs[1..top],
            &self.costs.verify,
            rate,
            lo,
            dup,
            sib_rows.min(top),
            SLOT_ROWS,
        );
        let mut out = TreeChoice {
            k: lo.max(p.k.min(top)),
            lens: p.lens,
        };
        self.ensure(slot);
        let st = self.slots[slot as usize].as_mut().unwrap();
        st.q1 = Some(qs[0]);
        if out.k == 0 {
            if let Some(f) = first {
                st.first = Some(First {
                    token: f,
                    p: conf[0],
                });
            }
            out.lens = [0; 3];
        }
        if out.lens[0] + out.lens[1] + out.lens[2] > 0 {
            st.ms = Some(p.ms + self.costs.draft);
        }
        st.use_conf(&conf[..out.k]);
        st.drafted = true;
        Ok(out)
    }

    /// The slot's last window had `rows` rows (its main chain's) and committed
    /// `keep`; `tokens`: a tree round's.
    ///
    /// Upstream: `depth.zig:360  pub fn record`.
    ///
    /// # Errors
    /// None (the allocator-free port).
    pub fn record(
        &mut self,
        slot: u32,
        rows: usize,
        keep: usize,
        tokens: Option<usize>,
    ) -> Result<(), std::convert::Infallible> {
        if self.acc.iter().any(|a| a.slot == slot) {
            self.close();
        }
        self.ensure(slot);
        let drafted = self.slots[slot as usize].as_ref().unwrap().drafted;
        let got = tokens.unwrap_or(keep) as f64;
        self.acc.push(Acc {
            slot,
            tokens: got,
            rows: rows as u64,
            drafted,
        });
        let window_ms = self.costs.window_ms(rows as i64);
        let draft_ms = self.costs.draft;
        let st = self.slots[slot as usize].as_mut().unwrap();
        if st.drafted {
            let used_len = st.used_len.min(rows.saturating_sub(1));
            let q1 = st.q1;
            let first_missing = st.first.is_none();
            {
                let used = &st.used[..used_len];
                self.cal.record(used, keep);
                self.stats.rounds += 1;
                if first_missing {
                    self.stats.add(
                        q1,
                        used.len(),
                        keep,
                        if !used.is_empty() { Some(keep > 1) } else { None },
                    );
                }
            }
            let _ = used_len;
        }
        let mut ms = window_ms + if st.drafted { draft_ms } else { 0.0 };
        if let Some(m) = st.ms {
            ms = m;
        }
        st.rounds.push(Round { tokens: got, ms });
        st.used_len = 0;
        st.drafted = false;
        st.ms = None;
        st.rows = rows;
        st.keep = keep;
        Ok(())
    }

    /// After `record`: the token the window chose after its last kept row
    /// teaches a zero-depth round's first draft.
    ///
    /// Upstream: `depth.zig:385  pub fn bonus`.
    pub fn bonus(&mut self, slot: u32, token: u32) {
        if slot as usize >= self.slots.len() {
            return;
        }
        let Some(st) = self.slots[slot as usize].as_mut() else {
            return;
        };
        let Some(f) = st.first.take() else {
            return;
        };
        if st.rows != 1 || st.keep != 1 {
            return;
        }
        let kept = token == f.token;
        let q1 = st.q1;
        self.cal.record(&[f.p], if kept { 2 } else { 1 });
        self.stats.zero += 1;
        self.stats.add(q1, 0, 1, Some(kept));
    }
}

impl Depth {
    /// Upstream: `depth.zig:307  pub const TreeChoice`.
    pub fn tree_choice(k: usize, lens: [usize; 3]) -> TreeChoice {
        TreeChoice { k, lens }
    }

    /// Upstream: `depth.zig:306  pub const Ask`.
    #[must_use]
    pub fn ask<'a>(
        slot: u32,
        conf: &'a [f64],
        most: usize,
        first: Option<u32>,
        position: u64,
    ) -> Ask<'a> {
        Ask {
            slot,
            conf,
            most,
            first,
            position,
        }
    }
}

/// One slot's ask in a shared round.
///
/// Upstream: `depth.zig:306  pub const Ask`.
#[derive(Clone, Copy, Debug)]
pub struct Ask<'a> {
    pub slot: u32,
    pub conf: &'a [f64],
    pub most: usize,
    pub first: Option<u32>,
    pub position: u64,
}

impl<'a> Ask<'a> {
    #[must_use]
    pub fn new(slot: u32, conf: &'a [f64], most: usize, first: Option<u32>) -> Ask<'a> {
        Ask {
            slot,
            conf,
            most,
            first,
            position: u64::MAX,
        }
    }
}

/// Upstream: `depth.zig:305  pub const TreeChoice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TreeChoice {
    pub k: usize,
    pub lens: [usize; 3],
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the expected-token chain and the surplus tie rule.
    #[test]
    fn expected_tokens_chain_and_best_k_tie_to_the_smaller_k() {
        let mut out = [0.0; 5];
        expected_tokens(&[0.5, 0.5, 0.5, 0.5], &mut out);
        assert_eq!(out, [1.0, 1.5, 1.75, 1.875, 1.9375]);
        // flat verify costs: equal surplus keeps the smaller k
        let verify = [0.0, 1.0, 2.0, 3.0, 4.0];
        let qs = [1.0, 1.0, 1.0, 1.0];
        let b = best_k(&qs, &verify, 1.0, 1);
        assert_eq!(b.k, 1);
        assert_eq!(best_k(&qs, &verify, 1.0, 2).k, 2);
    }

    /// Mirrors `depth.zig:398  test "a lone window skips a weak first draft and keeps a strong chain"`.
    #[test]
    fn a_lone_window_skips_a_weak_first_draft_and_keeps_a_strong_chain() {
        let mut verify = [0.0f64; 16];
        for (r, v) in verify.iter_mut().enumerate() {
            *v = 21.4 + 4.6 * r as f64;
        }
        let mut d = Depth::new(
            Costs {
                verify: verify.to_vec(),
                draft: 3.52,
                slot: 0.65,
            },
            5,
            Settings::default(),
        );
        assert_eq!(
            d.choose(0, &[0.05, 0.05, 0.05, 0.05, 0.05], 5, true, Some(7))
                .unwrap(),
            0
        );
        d.record(0, 1, 1, None).unwrap();
        d.bonus(0, 7); // the skipped draft would have been kept
        assert!(d.cal.kept[0] == 1.0 && d.stats.zero == 1);
        assert_eq!(
            d.choose(0, &[0.05, 0.05, 0.05, 0.05, 0.05], 5, false, Some(7))
                .unwrap(),
            1
        );
        assert_eq!(
            d.choose(1, &[0.99, 0.99, 0.99, 0.99, 0.99], 5, true, Some(7))
                .unwrap(),
            5
        );
    }

    /// Mirrors `depth.zig:412  test "high acceptance fills paid padding and preserves cold, prose, context and forward limits"`.
    #[test]
    fn high_acceptance_fills_paid_padding_and_preserves_cold_prose_context_and_forward_limits() {
        let mut verify = [0.0f64; 64];
        for (i, v) in verify.iter_mut().enumerate() {
            *v = 20.0 + 3.0 * i as f64;
        }
        const CONF: [f64; 5] = [0.95; 5];
        let asks = [
            Ask::new(0, &CONF, 5, None),
            Ask::new(1, &CONF, 5, None),
            Ask::new(2, &CONF, 5, None),
            Ask::new(3, &CONF, 5, None),
        ];
        let mut asks = asks;
        for a in &mut asks {
            a.position = 100;
        }
        for case in 0..7usize {
            let mut d = Depth::new(
                Costs {
                    verify: verify.to_vec(),
                    draft: 4.0,
                    slot: 0.0,
                },
                5,
                Settings {
                    code_accept: true,
                    ..Settings::default()
                },
            );
            d.forward_rows = if case == 1 { 16 } else { 64 };
            if case == 2 {
                d.set.max_rows = 20;
            }
            let mut input = asks;
            if case == 3 {
                input[0].position = 4097;
            }
            if case == 4 {
                for a in &mut input {
                    a.position = 2043;
                }
            }
            for slot in 0..4u32 {
                let st = d.state(slot).unwrap();
                for _ in 0..(if case == 5 { 3 } else { 4 }) {
                    st.rounds.push(Round {
                        tokens: if case == 6 { 2.0 } else { 4.0 },
                        ms: 40.0,
                    });
                }
            }
            let mut ks = [4usize, 3, 3, 3]; // 17 real rows, already paying for a 24-row graph
            d.expand(&input, 0, 0, &mut ks);
            let mut rows = 4usize;
            for &k in &ks {
                rows += k;
            }
            if case == 0 {
                assert_eq!(ks, [5, 5, 5, 5]);
                assert_eq!(d.expanded_rows, 7);
            } else if case == 2 {
                assert_eq!(rows, 20);
            } else {
                assert_eq!(ks, [4, 3, 3, 3]);
                assert_eq!(d.expanded_rounds, 0);
            }
        }
    }
}
