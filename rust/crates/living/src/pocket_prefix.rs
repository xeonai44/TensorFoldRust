//! A pocket fact's answers' prompts run once: their rows before any of its
//! neurons fires never change while it learns.
//!
//! Port of `zig/src/living/pocket_prefix.zig` (100 lines).

use crate::pocket::Buffers;
use crate::pocket_fit::dot_bf16;
use crate::pocket_pack as pack;
use crate::trainer::Trainer;
use crate::train_mode::{Mode, Result as StepResult, Seq, Span};

/// Rows a prefix must hold to be worth a slot.
///
/// Upstream: `pocket_prefix.zig:10  const least`.
const LEAST: usize = 16;

/// An answer's prefix: its rows before any open neuron fires (once a whole
/// pass shows them), and its slot once drawn.
///
/// Upstream: `pocket_prefix.zig:13  const Kept`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kept {
    pub seen: bool,
    pub skip: usize,
    pub slot: Option<u32>,
}

/// The open fact's answers' prefixes (its own answers first, then those that
/// are to stay).
///
/// Upstream: `pocket_prefix.zig:16  pub const Prefixes`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prefixes {
    pub list: Vec<Kept>,
    pub slots: u32,
    /// Rows its steps did not run again.
    pub skipped: usize,
    /// The pocket's input weights the prefixes were found under.
    pub inputs: u64,
}

impl Prefixes {
    /// A fact's `n` answers begun, no prefix known.
    ///
    /// Upstream: `pocket_prefix.zig:27  pub fn begin`.
    pub fn begin(&mut self, n: usize) {
        self.list.clear();
        self.list.resize(n, Kept::default());
        self.slots = 0;
        self.skipped = 0;
        self.inputs = 0;
    }
}

/// A round of outputs begun: the prefixes found kept while the pocket's
/// input weights are as they were found under.
///
/// Upstream: `pocket_prefix.zig:37  pub fn round`.
pub fn round(p: &mut Buffers, s: &mut Prefixes) {
    let mut h = tensorfold_core::wyhash::Wyhash::init(0);
    for v in &p.up {
        h.update(&v.to_ne_bytes());
    }
    for v in &p.used {
        h.update(&(*v as u64).to_ne_bytes());
    }
    let now = h.final_();
    if now == s.inputs {
        return;
    }
    for k in s.list.iter_mut() {
        *k = Kept::default();
    }
    s.slots = 0;
    s.inputs = now;
}

/// The slots freed with their states (a further round runs its answers'
/// prefixes again from their next draw).
///
/// Upstream: `pocket_prefix.zig:49  pub fn release`.
///
/// # Errors
/// The trainer's refusal.
pub fn release<T: Trainer>(t: &mut T, s: &mut Prefixes) -> Result<(), T::Error> {
    t.prefix_slots(0)?;
    for k in s.list.iter_mut() {
        k.slot = None;
    }
    s.slots = 0;
    Ok(())
}

/// The drawn answers (`which`: their indexes) set to skip prefixes in slots;
/// those shown but not yet kept primed first.
///
/// Upstream: `pocket_prefix.zig:56  pub fn use`.
///
/// # Errors
/// A pass of more than 32 sequences, or the trainer's refusal.
pub fn use_<T: Trainer>(
    t: &mut T,
    s: &mut Prefixes,
    seqs: &mut [Seq<'_>],
    which: &[usize],
) -> Result<(), T::Error> {
    if !t.packs() {
        return Ok(());
    }
    let most = t.prefixes_most();
    // (sequence index, prefix index) of the slots drawn this round
    let mut drawn: Vec<(usize, usize)> = Vec::new();
    for (idx, w) in which.iter().copied().enumerate() {
        let Some(q) = seqs.get_mut(idx) else {
            break;
        };
        let k = s.list[w];
        if k.slot.is_none() && k.seen && k.skip >= LEAST && (s.slots as usize) < most {
            let slot = s.slots;
            s.list[w].slot = Some(slot);
            s.slots += 1;
            drawn.push((idx, w));
        }
        if let Some(slot) = s.list[w].slot {
            q.skip = k.skip;
            q.slot = slot;
            s.skipped += k.skip;
        }
    }
    if drawn.is_empty() {
        return Ok(());
    }
    t.prefix_slots(s.slots)?;
    let fresh: Vec<Seq<'_>> = drawn
        .iter()
        .map(|(idx, w)| {
            let k = s.list[*w];
            Seq {
                ids: &seqs[*idx].ids[..k.skip + 1],
                start: k.skip,
                decide: k.skip - 1,
                slot: k.slot.expect("a drawn slot"),
                ..Seq::default()
            }
        })
        .collect();
    let mut got = vec![StepResult::default(); fresh.len()];
    let mut at = 0;
    while at < fresh.len() {
        let m = pack::fits(t, &fresh[at..]);
        t.pass(&fresh[at..][..m], Mode::Prime, pack::TURN, &mut got[..m])?;
        at += m;
    }
    Ok(())
}

/// Answer `which` (`sq` at `sp`, run whole): its rows before an open neuron
/// fires, its decision, answer and nudges.
///
/// Upstream: `pocket_prefix.zig:87  pub fn learn`.
pub fn learn<T: Trainer>(
    p: &mut Buffers,
    t: &mut T,
    s: &mut Prefixes,
    sq: &Seq<'_>,
    sp: &Span,
    which: usize,
) {
    let k = s.list[which];
    if k.seen || sq.skip > 0 {
        return;
    }
    s.list[which].seen = true;
    let mut limit = sq.decide.min(sq.start - 1);
    for (mask, row) in sq.nudge.layers.into_iter().zip(sq.nudge.rows) {
        if mask != 0 {
            limit = limit.min(row);
        }
    }
    let mut skip = limit;
    'rows: for r in 0..limit {
        let row = sp.row(r);
        for x in &p.taken {
            if dot_bf16(p.up_at(x.slot, x.neuron), t.normed(p.moe[x.slot], row)) > 0.0 {
                skip = r;
                break 'rows;
            }
        }
        for x in &p.joint.joint {
            if dot_bf16(p.up_at(x.slot, x.neuron), t.normed(p.moe[x.slot], row)) > 0.0 {
                skip = r;
                break 'rows;
            }
        }
    }
    s.list[which].skip = skip;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket_pack::PackedTrainer;
    use crate::pocket::Taken;

    #[derive(Default)]
    struct Fake {
        slots: Vec<u32>,
        passes: Vec<(usize, Mode)>,
        normed: Vec<u16>,
        probe: crate::pocket_locate::Probe,
    }

    impl PackedTrainer for Fake {
        type Error = ();

        fn packs(&self) -> bool {
            true
        }

        fn span_count(&self) -> usize {
            4
        }

        fn pack(&self) -> usize {
            64
        }

        fn pass(
            &mut self,
            seqs: &[Seq<'_>],
            mode: Mode,
            _turn: crate::lesson_route::Turn,
            out: &mut [StepResult],
        ) -> Result<(), ()> {
            self.passes.push((seqs.len(), mode));
            for o in out {
                *o = StepResult::default();
            }
            Ok(())
        }
    }

    impl Trainer for Fake {
        fn prefixes_most(&self) -> usize {
            8
        }

        fn prefix_slots(&mut self, n: u32) -> Result<(), ()> {
            self.slots.push(n);
            Ok(())
        }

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

    /// Upstream has no walk; this one pins the slot draw, the priming pass,
    /// the row skip and the weight-digest reset.
    #[test]
    fn prefixes_draw_slots_prime_and_skip() {
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut p = Buffers::new(1, 1, 1);
        p.moe.push(0);
        p.up[0] = 1.0;
        p.used[0] = 1;
        p.taken.push(Taken {
            slot: 0,
            neuron: 0,
            key: crate::pocket::Key::Reply,
        });
        let mut s = Prefixes::default();
        s.begin(1);
        let mut t = Fake {
            normed: vec![0u16; 32],
            ..Fake::default()
        };
        round(&mut p, &mut s);
        s.list[0].seen = true;
        s.list[0].skip = 16;
        let inputs = s.inputs;
        round(&mut p, &mut s); // unchanged weights: the prefixes stay
        assert_eq!(s.inputs, inputs);
        let mut seqs = [Seq {
            ids: &ids,
            ..Seq::default()
        }];
        use_(&mut t, &mut s, &mut seqs, &[0]).expect("used");
        assert_eq!(s.slots, 1);
        assert_eq!(seqs[0].skip, 16);
        assert_eq!(seqs[0].slot, 0);
        assert_eq!(t.slots, [1]);
        assert_eq!(t.passes, [(1, Mode::Prime)]);

        // the neuron fires at row 3: the skip ends there
        let sq = Seq {
            ids: &ids,
            start: 8,
            decide: 6,
            ..Seq::default()
        };
        t.normed = vec![0u16; 32];
        t.normed[3] = 0x3f80; // 1.0 in bf16
        let sp = Span {
            at: 0,
            rows: 8,
            ..Span::default()
        };
        let mut s2 = Prefixes::default();
        s2.begin(1);
        learn(&mut p, &mut t, &mut s2, &sq, &sp, 0);
        assert_eq!(s2.list[0].skip, 3);

        release(&mut t, &mut s).expect("released");
        assert_eq!(t.slots, [1, 0]);
        assert_eq!(s.list[0].slot, None);
    }
}
