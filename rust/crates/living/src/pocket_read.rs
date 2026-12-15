//! A pocket lesson's read phase: its examples side by side through the
//! trainer, each row's slot inputs labelled.
//!
//! Partial port of `zig/src/living/pocket_read.zig` (232 lines): the row
//! planning and keeping. `again` and `once` follow with the trainer's taps.

use tensorfold_core::wyhash::Wyhash;

use crate::lesson_examples::Example;
use crate::pocket::{Buffers, Key, Label, Phase};
use crate::pocket_fit::Kind;
use crate::pocket_pack as pack;
use crate::train_mode::{Mode, Result as StepResult, Seq};
use crate::trainer::Trainer;

/// Every third row of another prompt is one the fact's neurons stay silent
/// on.
///
/// Upstream: `pocket_read.zig:13  const stride`.
const STRIDE: usize = 3;

/// Every eighth row of a conversation before a question, read with the first
/// question asked after it.
///
/// Upstream: `pocket_read.zig:14  const sample`.
const SAMPLE: usize = 8;

/// What the last read phase read: each example's fingerprint, the pocket's
/// weights then, whether it read to its end.
///
/// Upstream: `pocket_read.zig:17  pub const Seen`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    pub keys: Vec<u64>,
    pub state: u64,
    pub whole: bool,
    /// The conversations whose own rows were read (each with its first
    /// question).
    pub talks: Vec<u64>,
}

/// An example and what it is to the fact, as one number.
fn key(ex: &Example<'_>, kind: Kind) -> u64 {
    let mut h = Wyhash::init(kind as u8 as u64);
    for id in ex.ids {
        h.update(&id.to_ne_bytes());
    }
    for v in [ex.start, ex.decide, ex.subject, ex.value, ex.context] {
        h.update(&v.to_ne_bytes());
    }
    h.final_()
}

/// The pocket's weights as one number.
fn state(p: &Buffers, swiglu: bool) -> u64 {
    let mut h = Wyhash::init(0);
    for field in [&p.up, &p.down] {
        for v in field {
            h.update(&v.to_ne_bytes());
        }
    }
    for v in &p.used {
        h.update(&(*v as u64).to_ne_bytes());
    }
    if swiglu {
        for v in &p.gate {
            h.update(&v.to_ne_bytes());
        }
    }
    h.final_()
}

/// A read row: its place in its example and what it is to the fact.
///
/// Upstream: `pocket_read.zig:121  const Row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub row: u32,
    pub l: Label,
}

/// Whether a lesson begun again keeps the last read's rows: all of them when
/// the pocket and their list are as it found; returns how many.
///
/// Upstream: `pocket_read.zig:34  pub fn again`.
pub fn again(p: &mut Buffers, swiglu: bool) -> usize {
    let now = state(p, swiglu);
    if p.read.whole && p.read.state == now {
        let same = p.read.keys.iter().enumerate().all(|(i, k)| {
            p.pick_read(i)
                .map(|got| key(&got.ex, got.kind) == *k)
                .unwrap_or(false)
        });
        if same {
            let kept = p.read.keys.len();
            p.read.whole = false;
            return kept;
        }
    }
    p.read.keys.clear();
    p.read.talks.clear();
    p.read.state = now;
    p.read.whole = false;
    0
}

/// Plans one example's read rows: its reply, subject and value rows, then
/// the rows to stay silent on, appending their labels to `out`.
///
/// Upstream: `pocket_read.zig:172  fn plan`.
pub fn plan(
    p: &mut Buffers,
    ex: &Example<'_>,
    kind: Kind,
    which: u32,
    from: usize,
    every: usize,
    out: &mut Vec<Row>,
) {
    let own = kind != Kind::Steady;
    // the fact's own subjects and the tokens before them: another prompt
    // naming the same is where its neurons may fire
    let subject = if own && p.split[1] > 0 {
        crate::pocket::subject_row(ex)
    } else {
        None
    };
    if let Some(r) = subject {
        if !p.subjects.contains(&ex.ids[r]) {
            p.subjects.push(ex.ids[r]);
        }
        if r > 0 && !p.leads.contains(&ex.ids[r - 1]) {
            p.leads.push(ex.ids[r - 1]);
        }
    }
    // its value row: the fact's own where the value comes, another answer's
    // (an earlier fact's) one to stay silent on
    let value = if p.split[2] > 0 {
        crate::pocket::value_row(ex)
    } else {
        None
    };
    out.push(Row {
        row: ex.decide,
        l: Label {
            kind,
            key: Some(Key::Reply),
            ex: which,
            row: ex.decide,
        },
    });
    if let Some(r) = subject {
        out.push(Row {
            row: r as u32,
            l: Label {
                kind,
                key: Some(Key::Subject),
                ex: which,
                row: r as u32,
            },
        });
    }
    if let Some(r) = value {
        out.push(Row {
            row: r as u32,
            l: if own {
                Label {
                    kind,
                    key: Some(Key::Value),
                    ex: which,
                    row: r as u32,
                }
            } else {
                Label {
                    kind: Kind::Other,
                    key: None,
                    ex: which,
                    row: r as u32,
                }
            },
        });
    }
    // rows to stay silent on: all of its own examples', every third of
    // others' (every `every`-th of a conversation)
    let mut r = if every > 0 { 0 } else { from };
    while r < ex.ids.len() - 1 {
        if r == ex.decide as usize || subject == Some(r) || value == Some(r) {
            r += 1;
            continue;
        }
        let named = p.split[1] > 0 && p.subjects.contains(&ex.ids[r]);
        // a conversation's row, read only every `every`-th
        let before = r < from;
        if named
            && (own
                || !p.strict
                || (!p.silencing && r > 0 && p.leads.contains(&ex.ids[r - 1])))
        {
            // the fact's own subject (in its examples, or after the token its
            // questions put first): left free
            out.push(Row {
                row: r as u32,
                l: Label {
                    kind: Kind::None,
                    key: Some(Key::Subject),
                    ex: which,
                    row: r as u32,
                },
            });
        } else if if before {
            named || r % every == 0
        } else {
            own || named || r % STRIDE == 0
        } {
            out.push(Row {
                row: r as u32,
                l: Label {
                    kind: Kind::Other,
                    key: None,
                    ex: which,
                    row: r as u32,
                },
            });
        }
        r += 1;
    }
}

/// Stages one labelled row: every learned layer's normalized inputs, then
/// the label.
///
/// Upstream: `pocket_read.zig:200  fn keep`.
pub fn keep<T: Trainer>(p: &mut Buffers, t: &mut T, r: usize, l: Label) {
    for i in 0..p.moe.len() {
        let layer = p.moe[i];
        p.rows.extend_from_slice(t.normed(layer, r));
    }
    p.labels.push(l);
}

/// One conversation example read by the trainer's taps.
///
/// Upstream: `pocket_read.zig:109  fn tapOne`. The `TF_SLIDE_TAP_CHECK`
/// diagnostic is not ported.
///
/// # Errors
/// The trainer's refusal.
pub fn tap_one<T: Trainer>(
    p: &mut Buffers,
    t: &mut T,
    ex: &Example<'_>,
    kind: Kind,
    which: u32,
) -> Result<(), T::Error> {
    let mut h = Wyhash::init(0);
    for id in &ex.ids[..ex.context as usize] {
        h.update(&id.to_ne_bytes());
    }
    let talk = h.final_();
    let fresh = !p.read.talks.contains(&talk);
    if fresh {
        p.read.talks.push(talk);
    }
    let mut rows = Vec::new();
    plan(
        p,
        ex,
        kind,
        which,
        ex.context as usize,
        if fresh { SAMPLE } else { 0 },
        &mut rows,
    );
    rows.sort_by_key(|r| r.row);
    // a row two labels share (a reply row that is also its value's) tapped
    // once, read by both
    let mut want: Vec<u32> = Vec::new();
    for r in &rows {
        if want.last() != Some(&r.row) {
            want.push(r.row);
        }
    }
    let per = p.moe.len() * p.hidden;
    let mut got = vec![0u16; want.len() * per];
    // the rows a pass reads: all but the last token, which only a pass's
    // target reads
    t.tap_rows(
        &ex.ids[..ex.ids.len() - 1],
        ex.context as usize,
        &want,
        &p.moe,
        &mut got,
    )?;
    let mut at: usize = 0;
    for r in rows {
        while want[at] != r.row {
            at += 1;
        }
        p.rows.extend_from_slice(&got[at * per..][..per]);
        p.labels.push(r.l);
    }
    Ok(())
}

/// As many of the next examples as one pass holds, side by side (one in a
/// conversation alone, by taps); then the fit; false while more remain.
///
/// Upstream: `pocket_read.zig:57  pub fn once`.
///
/// # Errors
/// The trainer's refusal.
pub fn once<T: Trainer>(p: &mut Buffers, t: &mut T) -> Result<bool, T::Error> {
    let per_pass = t.span_count();
    let tapping = T::TAP_ROWS;
    let Some(first) = p.pick_read(p.at) else {
        p.read.whole = true;
        p.next(Phase::Fit);
        return Ok(false);
    };
    let first_kind = first.kind;
    if tapping && first.ex.context > 0 {
        let ids = first.ex.ids.to_vec();
        let ex = Example { ids: &ids, ..first.ex };
        let which = p.at as u32;
        tap_one(p, t, &ex, first_kind, which)?;
        p.read.keys.push(key(&ex, first_kind));
        p.at += 1;
        return Ok(false);
    }
    let mut seqs: Vec<Seq<'_>> = Vec::with_capacity(per_pass);
    let mut kinds: Vec<Kind> = Vec::with_capacity(per_pass);
    while seqs.len() < per_pass {
        let Some(got) = p.pick_read(p.at + seqs.len()) else {
            break;
        };
        if tapping && got.ex.context > 0 {
            break;
        }
        seqs.push(pack::seq(&got.ex));
        kinds.push(got.kind);
    }
    let m = pack::fits(t, &seqs);
    let mut out = vec![StepResult::default(); m];
    t.pass(&seqs[..m], Mode::Keys, pack::TURN, &mut out[..m])?;
    let mut rows = Vec::new();
    for (i, kind) in kinds.iter().copied().enumerate().take(m) {
        let got = p.pick_read(p.at + i).expect("a read example");
        let ids = got.ex.ids.to_vec();
        let ex = Example { ids: &ids, ..got.ex };
        rows.clear();
        plan(p, &ex, kind, (p.at + i) as u32, 0, 0, &mut rows);
        for r in rows.iter().copied() {
            let at = t.pass_spans()[i].at + r.row as usize;
            keep(p, t, at, r.l);
        }
        p.read.keys.push(key(&ex, kind));
    }
    p.at += m;
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket_pack::PackedTrainer;
    use crate::train_mode::Span;

    struct Taps {
        normed: Vec<u16>,
        probe: crate::pocket_locate::Probe,
    }

    impl PackedTrainer for Taps {
        type Error = ();

        fn packs(&self) -> bool {
            false
        }

        fn span_count(&self) -> usize {
            0
        }

        fn pack(&self) -> usize {
            0
        }

        fn pass(
            &mut self,
            _seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: crate::lesson_route::Turn,
            _out: &mut [StepResult],
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    impl Trainer for Taps {
        fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
            &self.normed[row..row + 1]
        }

        fn pass_spans(&self) -> &[Span] {
            &[]
        }

        fn tap_rows(
            &mut self,
            _ids: &[u32],
            _context: usize,
            _want: &[u32],
            _moe: &[usize],
            _out: &mut [u16],
        ) -> Result<(), ()> {
            Ok(())
        }

        fn prefixes_most(&self) -> usize {
            0
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }
        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            _ex: &crate::lesson_examples::Example<'_>,
            _layer: Option<usize>,
            _row: usize,
        ) -> Result<f32, ()> {
            Ok(0.0)
        }

    
        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config::default()
        }

        fn set_nudge(&mut self, _nudge: crate::train_mode::Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut []
        }

        fn push(&self) -> &[f32] {
            &[]
        }

        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
        ) -> Result<crate::train_mode::Result, ()> {
            Ok(crate::train_mode::Result::default())
        }

        fn residual(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn key(&self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn sites_first(&self) -> usize {
            0
        }

        fn sites_cap(&self) -> usize {
            1
        }

        fn site(&mut self, _layer: usize) -> crate::editor::Site<'_> {
            crate::editor::Site {
                a: &mut [],
                b: &mut [],
                in_dim: 0,
                out_dim: 0,
            }
        }

        fn attach(&mut self) {}

        fn sites_needs(&self) -> &[f32] {
            &[]
        }

        fn set_site_need(&mut self, _block: usize, _value: f32) {}

        fn sites_close(&mut self) {}

        fn sites_rank(&self) -> usize {
            0
        }

        fn sites_restore(&mut self) {}

        fn sites_keep(&mut self) {}

        fn sites_open(&mut self, _coef: &[f32]) -> Result<(), ()> {
            Ok(())
        }

        fn score(&self) -> &[f32] {
            &[]
        }

        fn projected(&self, _layer: usize, _row: usize) -> &[f32] {
            &[]
        }

        fn sites_frame(&mut self) {}

        fn sites_aim(&mut self, _layer: usize, _dir: &[f32], _weight: f32, _mean: f32) {}

        fn sites_clear(&mut self) {}

        fn set_sketched(&mut self, _rows: usize) {}
}

    /// Upstream's read walk needs the full owner; this one pins the planned
    /// rows and the kept labels.
    #[test]
    fn the_rows_are_planned_and_kept() {
        let ids = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let ex = Example {
            ids: &ids,
            start: 6,
            decide: 5,
            subject: 2,
            value: 5,
            ..Example::default()
        };
        let mut p = Buffers::new(1, 1, 1);
        p.moe.push(0);
        p.split = [6, 2, 4];
        let mut rows = Vec::new();
        plan(&mut p, &ex, Kind::Fact, 0, 0, 0, &mut rows);
        // the reply, the subject and the value, then each other row once
        assert_eq!(
            rows.iter().map(|r| (r.row, r.l.kind, r.l.key)).collect::<Vec<_>>(),
            [
                (5, Kind::Fact, Some(Key::Reply)),
                (2, Kind::Fact, Some(Key::Subject)),
                (5, Kind::Fact, Some(Key::Value)),
                (0, Kind::Other, None),
                (1, Kind::Other, None),
                (3, Kind::Other, None),
                (4, Kind::Other, None),
                (6, Kind::Other, None),
            ]
        );
        assert_eq!(p.subjects, [2]);
        assert_eq!(p.leads, [1]);
        let mut t = Taps {
            normed: vec![7u16; 8],
            probe: crate::pocket_locate::Probe::default(),
        };
        keep(&mut p, &mut t, 0, rows[0].l);
        assert_eq!(p.labels.len(), 1);
        assert_eq!(p.rows, [7u16]);
    }

    #[derive(Default)]
    struct Fake {
        spans: Vec<Span>,
        normed: Vec<u16>,
        taps: usize,
        passes: Vec<usize>,
        probe: crate::pocket_locate::Probe,
    }

    impl PackedTrainer for Fake {
        type Error = ();

        fn packs(&self) -> bool {
            true
        }

        fn span_count(&self) -> usize {
            self.spans.len()
        }

        fn pack(&self) -> usize {
            4
        }

        fn pass(
            &mut self,
            seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: crate::lesson_route::Turn,
            out: &mut [StepResult],
        ) -> Result<(), ()> {
            self.passes.push(seqs.len());
            for o in out {
                *o = StepResult::default();
            }
            Ok(())
        }
    }

    impl Trainer for Fake {
        fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
            &self.normed[row..row + 1]
        }

        fn pass_spans(&self) -> &[Span] {
            &self.spans
        }

        const TAP_ROWS: bool = true;

        fn tap_rows(
            &mut self,
            _ids: &[u32],
            _context: usize,
            want: &[u32],
            _moe: &[usize],
            out: &mut [u16],
        ) -> Result<(), ()> {
            self.taps += 1;
            for (i, _) in want.iter().enumerate() {
                out[i] = i as u16;
            }
            Ok(())
        }
        fn prefixes_most(&self) -> usize {
            0
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }
        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            _ex: &crate::lesson_examples::Example<'_>,
            _layer: Option<usize>,
            _row: usize,
        ) -> Result<f32, ()> {
            Ok(0.0)
        }

    
        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config::default()
        }

        fn set_nudge(&mut self, _nudge: crate::train_mode::Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut []
        }

        fn push(&self) -> &[f32] {
            &[]
        }

        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
        ) -> Result<crate::train_mode::Result, ()> {
            Ok(crate::train_mode::Result::default())
        }

        fn residual(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn key(&self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn sites_first(&self) -> usize {
            0
        }

        fn sites_cap(&self) -> usize {
            1
        }

        fn site(&mut self, _layer: usize) -> crate::editor::Site<'_> {
            crate::editor::Site {
                a: &mut [],
                b: &mut [],
                in_dim: 0,
                out_dim: 0,
            }
        }

        fn attach(&mut self) {}

        fn sites_needs(&self) -> &[f32] {
            &[]
        }

        fn set_site_need(&mut self, _block: usize, _value: f32) {}

        fn sites_close(&mut self) {}

        fn sites_rank(&self) -> usize {
            0
        }

        fn sites_restore(&mut self) {}

        fn sites_keep(&mut self) {}

        fn sites_open(&mut self, _coef: &[f32]) -> Result<(), ()> {
            Ok(())
        }

        fn score(&self) -> &[f32] {
            &[]
        }

        fn projected(&self, _layer: usize, _row: usize) -> &[f32] {
            &[]
        }

        fn sites_frame(&mut self) {}

        fn sites_aim(&mut self, _layer: usize, _dir: &[f32], _weight: f32, _mean: f32) {}

        fn sites_clear(&mut self) {}

        fn set_sketched(&mut self, _rows: usize) {}
}

    /// Upstream's read walk needs the real trainer; this one pins the pass
    /// batching, the tap path and the begin-again check.
    #[test]
    fn the_read_phase_batches_taps_and_begins_again() {
        let ids = [0u32, 1, 2, 3];
        let ex = Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            value: 3,
            ..Example::default()
        };
        let mut p = Buffers::new(1, 1, 1);
        p.moe.push(0);
        p.answered.push(crate::lesson_examples::Owned::from(&ex));
        p.answered.push(crate::lesson_examples::Owned::from(&ex));
        let mut t = Fake {
            spans: vec![
                Span {
                    at: 0,
                    rows: 3,
                    ..Span::default()
                };
                2
            ],
            normed: vec![5u16; 16],
            ..Fake::default()
        };
        // one pass holds one sequence (two would take six rows of four)
        assert!(!once(&mut p, &mut t).expect("a read"));
        assert_eq!(t.passes, [1]);
        assert_eq!(p.at, 1);
        assert!(!p.labels.is_empty());

        // a conversation example goes by taps
        let talk_ids = [9u32, 8, 7, 6, 5];
        let talk = Example {
            ids: &talk_ids,
            start: 4,
            decide: 3,
            context: 2,
            ..Example::default()
        };
        p.answered.clear();
        p.answered.push(crate::lesson_examples::Owned::from(&talk));
        p.at = 0;
        assert!(!once(&mut p, &mut t).expect("a tap"));
        assert_eq!(t.taps, 1);

        // a begun-again lesson keeps its rows only if the pocket and list match
        p.read.whole = true;
        p.read.state = state(&p, false);
        p.read.keys.clear();
        assert_eq!(again(&mut p, false), 0);
        p.read.whole = true;
        p.read.keys = (0..p.answered.len() + p.labels.len())
            .filter_map(|i| p.pick_read(i).map(|g| key(&g.ex, g.kind)))
            .collect();
        let n = p.read.keys.len();
        p.read.state = state(&p, false);
        assert_eq!(again(&mut p, false), n);
        assert!(!p.read.whole);
    }

}
