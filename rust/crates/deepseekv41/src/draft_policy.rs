//! The DSpark depth as the lane engine's row policy (`lanes.trim`); commits
//! feed calibration, rates and the counterfactual report.
//!
//! Port of `zig/src/families/deepseek_v41/draft/policy.zig` (197 lines). The
//! policy holds an `Rc<RefCell<Shared>>` clone of the backend's shared state
//! instead of upstream's `owner: *Lanes`, so `choose`/`commit` look up stream
//! states and drive the depth without a raw backend pointer.

#![allow(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "trim::Commit carries *mut Stream under the lanes crate's invariants"
)]

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::trim::{Choice, Commit, Trim, Window};
use tensorfold_lanes::Error;

use crate::calib::SibCal;
use crate::draft_acclog;
use crate::draft_depth::{self, Depth};
use crate::draft_lanes::{MAX_SIBLINGS, Shared, St};
use crate::draft_tree::Dup;

/// The trim adapter handed to `lanes::Engine`. Upstream: `policy.zig:13
/// pub const Policy` (with `Depth`, `SibCal`, `trees` and `sib_wins` living in
/// [`Shared`]).
pub(crate) struct PolicyTrim {
    shared: Rc<RefCell<Shared>>,
    sib_rows: usize,
    dup: Dup,
    plain_streams: usize,
}

impl PolicyTrim {
    pub(crate) fn new(
        shared: Rc<RefCell<Shared>>,
        sib_rows: usize,
        dup: Dup,
        plain_streams: usize,
    ) -> PolicyTrim {
        PolicyTrim {
            shared,
            sib_rows,
            dup,
            plain_streams,
        }
    }

    fn choose_rows(
        &self,
        windows: &[Window],
        alone: bool,
        out: &mut [Choice],
    ) -> Result<(), Error> {
        struct Meta {
            key: usize,
            slot: u32,
            conf: Vec<f64>,
            most: usize,
            first: Option<u32>,
            position: u64,
            window: usize,
        }
        let mut metas: Vec<Meta> = Vec::new();
        let mut others: u64 = 0;
        let mut other_windows: usize = 0;
        {
            let sh = self.shared.borrow();
            for (i, w) in windows.iter().enumerate() {
                let key = w.stream as usize;
                let st = sh.streams.get(&key);
                let active = w.drafted && st.is_some_and(|s| s.n > 0);
                if !active {
                    others += u64::from(w.rows);
                    other_windows += 1;
                    continue;
                }
                let st = st.expect("active window has a stream state");
                let main = (st.n as usize).min(w.rows.saturating_sub(1) as usize);
                metas.push(Meta {
                    key,
                    slot: st.slot,
                    conf: st.conf[..main].to_vec(),
                    most: main,
                    first: Some(st.held[0]),
                    position: st.start,
                    window: i,
                });
            }
        }
        if self.plain_streams > 0 && windows.len() >= self.plain_streams {
            for m in &metas {
                out[m.window] = Choice {
                    count: 0,
                    nodes: None,
                };
            }
            return Ok(());
        }
        if metas.is_empty() {
            return Ok(());
        }
        let single = alone && metas.len() == 1 && other_windows == 0;
        if single {
            let m = &metas[0];
            let mut sh = self.shared.borrow_mut();
            let Shared {
                streams,
                depth,
                sibcal,
                ..
            } = &mut *sh;
            let st = streams
                .get_mut(&m.key)
                .expect("active window has a stream state");
            let w = &windows[m.window];
            if st.n_sib > 0
                && w.parents.is_some()
                && w.rows.saturating_sub(1) == st.nodes()
            {
                let ask = draft_depth::Ask {
                    slot: m.slot,
                    conf: &m.conf,
                    most: m.most,
                    first: m.first,
                    position: m.position,
                };
                out[m.window] = lone_tree(depth, sibcal, self.dup, self.sib_rows, st, &ask);
                return Ok(());
            }
        }
        let asks: Vec<draft_depth::Ask<'_>> = metas
            .iter()
            .map(|m| draft_depth::Ask {
                slot: m.slot,
                conf: &m.conf,
                most: m.most,
                first: m.first,
                position: m.position,
            })
            .collect();
        let mut ks = vec![0usize; asks.len()];
        let mut sh = self.shared.borrow_mut();
        let Shared { streams, depth, .. } = &mut *sh;
        let _ = depth.choose_joint(&asks, others, other_windows, Some(single), &mut ks);
        for (m, k) in metas.iter().zip(ks) {
            if let Some(st) = streams.get_mut(&m.key) {
                out[m.window] = Choice {
                    count: k as u32,
                    nodes: None,
                };
                show(st, k, &[]);
            }
        }
        Ok(())
    }

    /// `TF_DSV41_ACCEPT_LOG`: the round's windows, each drafted slot's raw /
    /// calibrated confidences and chosen depth. Upstream: `policy.zig:45
    /// fn logRound`.
    fn log_round(&self, windows: &[Window]) {
        struct Owned {
            slot: u32,
            start: u64,
            most: usize,
            k: usize,
            conf: Vec<f64>,
            q: Vec<f64>,
        }
        let sh = self.shared.borrow();
        let mut total: u64 = 0;
        let mut others: u64 = 0;
        let mut owned: Vec<Owned> = Vec::new();
        for w in windows {
            total += u64::from(w.rows);
            let key = w.stream as usize;
            let st = sh.streams.get(&key);
            let active = w.drafted && st.is_some_and(|s| s.n > 0);
            if !active {
                others += u64::from(w.rows);
                continue;
            }
            let s = st.expect("active window has a stream state");
            let mut k: usize = 0;
            if s.shown_set {
                for &n in &s.shown {
                    k += usize::from(n < s.n);
                }
            }
            let main = (s.n as usize).min(w.rows.saturating_sub(1) as usize);
            let mut q = Vec::with_capacity(main);
            for (j, &c) in s.conf[..main].iter().enumerate() {
                q.push(sh.depth.cal.q(j, c));
            }
            owned.push(Owned {
                slot: s.slot,
                start: s.start,
                most: main,
                k,
                conf: s.conf[..main].to_vec(),
                q,
            });
        }
        let asks: Vec<draft_acclog::Ask<'_>> = owned
            .iter()
            .map(|a| draft_acclog::Ask {
                slot: a.slot,
                start: a.start,
                most: a.most,
                k: a.k,
                conf: &a.conf,
                q: &a.q,
            })
            .collect();
        draft_acclog::choose(windows.len(), total, others, &asks);
    }

    fn commit_round(&mut self, c: Commit<'_>) -> Result<(), Error> {
        let key = c.stream as usize;
        let mut sh = self.shared.borrow_mut();
        let Shared {
            streams,
            depth,
            sibcal,
            trees,
            sib_wins,
            ..
        } = &mut *sh;
        let Some(st) = streams.get_mut(&key) else {
            return Ok(());
        };
        let shown_set = st.shown_set;
        st.shown_set = false;
        let slot = st.slot;
        // Safety: the stream is live under the lanes crate invariants while the
        // engine commits its round.
        let stream = unsafe { &*c.stream };
        draft_acclog::commit(
            slot,
            c.rows,
            c.path.len(),
            c.drafted,
            stream.finished,
            stream.emitted().len(),
            stream.max_new,
        );
        let rows = c.rows as usize;
        if !shown_set || !c.drafted {
            let _ = depth.record(slot, rows, c.path.len(), None);
            depth.bonus(slot, c.bonus);
            return Ok(());
        }
        let mut main_rows: usize = 1;
        let mut any_sib = false;
        for &n in &st.shown {
            if n < st.n {
                main_rows += 1;
            } else {
                any_sib = true;
            }
        }
        if !any_sib {
            let _ = depth.record(slot, rows, c.path.len(), None);
            depth.bonus(slot, c.bonus);
            return Ok(());
        }
        // the branch the target chose: its first row's node, a sibling root or
        // the main chain's first draft
        let won: Option<usize> = if c.path.len() > 1 {
            c.path[1]
                .checked_sub(1)
                .and_then(|i| st.shown.get(i as usize))
                .copied()
                .and_then(|node| sibling_of(st, node))
        } else {
            None
        };
        let mut seen = [false; MAX_SIBLINGS];
        for &n in &st.shown {
            if let Some(j) = sibling_of(st, n) {
                seen[j] = true;
            }
        }
        for j in 0..st.n_sib as usize {
            if seen[j] {
                sibcal.record(j, st.sib[j].p, won == Some(j));
            }
        }
        *trees += 1;
        *sib_wins += u64::from(won.is_some());
        let main_keep = if won.is_none() { c.path.len() } else { 1 };
        let _ = depth.record(slot, main_rows, main_keep, Some(c.path.len()));
        depth.bonus(slot, c.bonus);
        Ok(())
    }
}

impl Trim for PolicyTrim {
    fn choose(
        &mut self,
        windows: &[Window],
        alone: bool,
        out: &mut [Choice],
    ) -> Result<(), Error> {
        self.choose_rows(windows, alone, out)?;
        if std::env::var_os("TF_DSV41_ACCEPT_LOG").is_some() {
            self.log_round(windows);
        }
        Ok(())
    }

    fn commit(&mut self, c: Commit<'_>) -> Result<(), Error> {
        self.commit_round(c)
    }
}

/// A lone window with siblings: `tree.plan` picks the main chain's k and each
/// sibling's rows. Upstream: `policy.zig:113  fn loneTree`.
fn lone_tree(
    depth: &mut Depth,
    sibcal: &SibCal,
    dup: Dup,
    sib_rows: usize,
    st: &mut St,
    ask: &draft_depth::Ask<'_>,
) -> Choice {
    let n_sib = st.n_sib as usize;
    let mut sibs = [0.0f64; MAX_SIBLINGS];
    for (j, q) in sibs.iter_mut().enumerate().take(n_sib) {
        *q = sibcal.q(j, st.sib[j].p);
    }
    let c = depth
        .choose_tree(
            ask.slot,
            ask.conf,
            ask.most,
            &sibs[..n_sib],
            true,
            ask.first,
            dup,
            sib_rows,
        )
        .unwrap_or_default();
    let mut lens = [0u32; MAX_SIBLINGS];
    let mut total = c.k as u32;
    for j in 0..n_sib {
        lens[j] = c.lens[j].min(st.sib_len[j] as usize) as u32;
        total += lens[j];
    }
    if total as usize == c.k {
        show(st, c.k, &[]);
        return Choice {
            count: c.k as u32,
            nodes: None,
        };
    }
    // the main chain's first k, then each sibling's first rows (node indices in
    // the held tree's order)
    let mut nodes = vec![0u32; total as usize];
    for (i, n) in nodes.iter_mut().take(c.k).enumerate() {
        *n = i as u32;
    }
    let mut at = c.k;
    let mut node = st.n;
    for (j, &l) in lens.iter().enumerate().take(n_sib) {
        let l = l as usize;
        for i in 0..l {
            nodes[at + i] = node + i as u32;
        }
        at += l;
        node += st.sib_len[j];
    }
    show(st, c.k, &lens[..n_sib]);
    Choice {
        count: total,
        nodes: Some(nodes),
    }
}

/// Remember what the window verifies: `k` main drafts, then `lens[j]` rows of
/// sibling j. Upstream: `policy.zig:142  fn show`.
fn show(st: &mut St, k: usize, lens: &[u32]) {
    st.shown.clear();
    for i in 0..k {
        st.shown.push(i as u32);
    }
    let mut node = st.n;
    for (j, &l) in lens.iter().enumerate() {
        for i in 0..l {
            st.shown.push(node + i);
        }
        node += st.sib_len[j];
    }
    st.shown_set = true;
}

/// The sibling a node belongs to (None: the main chain). Upstream:
/// `policy.zig:154  fn siblingOf`.
fn sibling_of(st: &St, node: u32) -> Option<usize> {
    if node < st.n {
        return None;
    }
    let mut at = st.n;
    for (j, &l) in st.sib_len.iter().enumerate().take(st.n_sib as usize) {
        if node < at + l {
            return Some(j);
        }
        at += l;
    }
    None
}
