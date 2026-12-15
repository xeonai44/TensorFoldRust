//! The host a living lesson drives: the model's pocket, its weights and its
//! shards -- the narrow seams together, plus the trainer and the shard codes.
//!
//! Port of the host surface `zig/src/living/whole.zig`'s `Hooks` calls.

use crate::editor::Codes;
use crate::pocket::PocketHost;
use crate::pocket_load::PocketLoadHost;
use crate::pocket_save::PocketSaveHost;

/// The host a whole lesson reaches.
///
/// Every seam shares the pocket's one error type.
pub trait Host:
    PocketLoadHost<Error = <Self as PocketHost>::Error>
    + PocketHost
    + PocketSaveHost<Error = <Self as PocketHost>::Error>
{
    /// The backend trainer.
    type Trainer: crate::trainer::Trainer<Error = <Self as PocketHost>::Error>;

    /// The trainer, made once.
    ///
    /// # Errors
    /// The host's refusal.
    fn trainer(&mut self) -> Result<Self::Trainer, <Self as PocketHost>::Error>;

    /// The served model's layer count.
    fn layers(&self) -> usize;

    /// The rows one pass reads at most.
    fn max_rows(&self) -> usize;

    /// Layer `layer`'s codes.
    ///
    /// # Errors
    /// The host's refusal.
    fn codes(&mut self, layer: usize) -> Result<Codes<'_>, <Self as PocketHost>::Error>;

    /// Rounds the change into `fresh`; returns how many codes changed.
    ///
    /// # Errors
    /// The host's refusal.
    #[allow(clippy::too_many_arguments)]
    fn add_rounded(
        &mut self,
        fresh: &mut [u32],
        scales: &[u16],
        biases: &[u16],
        d: usize,
        w: usize,
        delta: &[f32],
        h: &[f32],
        add: f32,
    ) -> Result<usize, <Self as PocketHost>::Error>;

    /// Publishes layer `layer`.
    ///
    /// # Errors
    /// The host's refusal.
    fn commit(&mut self, layer: usize) -> Result<(), <Self as PocketHost>::Error>;

    /// Writes the trainer's open block to the model's shards; returns the
    /// bytes.
    ///
    /// # Errors
    /// The host's refusal.
    fn write(
        &mut self,
        t: &mut Self::Trainer,
        ranks: usize,
    ) -> Result<usize, <Self as PocketHost>::Error>;
}

/// A host is an editor host.
impl<H: Host> crate::editor::EditorHost for H {
    type Error = <H as PocketHost>::Error;

    fn codes(&mut self, layer: usize) -> Result<Codes<'_>, Self::Error> {
        <H as Host>::codes(self, layer)
    }

    fn add_rounded(
        &mut self,
        fresh: &mut [u32],
        scales: &[u16],
        biases: &[u16],
        d: usize,
        w: usize,
        delta: &[f32],
        h: &[f32],
        add: f32,
    ) -> Result<usize, Self::Error> {
        <H as Host>::add_rounded(self, fresh, scales, biases, d, w, delta, h, add)
    }

    fn commit(&mut self, layer: usize) -> Result<(), Self::Error> {
        <H as Host>::commit(self, layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::Site;
    use crate::family::Layout;

    #[derive(Default)]
    struct FakeTrainer {
        probe: crate::pocket_locate::Probe,
    }

    impl crate::pocket_pack::PackedTrainer for FakeTrainer {
        type Error = ();

        fn packs(&self) -> bool {
            false
        }

        fn span_count(&self) -> usize {
            0
        }

        fn pack(&self) -> usize {
            64
        }

        fn pass(
            &mut self,
            _seqs: &[crate::train_mode::Seq<'_>],
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
            _out: &mut [crate::train_mode::Result],
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    impl crate::trainer::Trainer for FakeTrainer {
        fn normed(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn pass_spans(&self) -> &[crate::train_mode::Span] {
            &[]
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

        fn residual(&self, _layer: usize, _row: usize) -> &[u16] {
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

        fn site(&mut self, _layer: usize) -> Site<'_> {
            Site {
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

    impl crate::pocket::LessonTrainer for FakeTrainer {
        fn count(&self) -> crate::pocket_clock::Count {
            crate::pocket_clock::Count { passes: 0, rows: 0 }
        }
    }

    impl crate::pocket_values::ValueTrainer for FakeTrainer {
        fn push_at(&self, _i: usize, _key: usize, _layer: usize) -> &[f32] {
            &[]
        }

        fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
            &mut []
        }

        fn gate_at(&self, _layer: usize, _row: usize) -> f32 {
            0.0
        }

        fn set_from(&mut self, _from: &[u32]) {}
    }

    #[derive(Default)]
    struct Fake {
        words: Vec<u32>,
        scales: Vec<u16>,
        biases: Vec<u16>,
        committed: usize,
    }

    impl PocketHost for Fake {
        type Error = ();

        fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ()> {
            Ok(())
        }

        fn pocket_swiglu(
            &mut self,
            _: u32,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    impl PocketLoadHost for Fake {
        type Error = ();

        fn layout(&self) -> Layout {
            let mut learn = crate::family::Layers::empty();
            learn.set(0);
            Layout {
                hidden: 4,
                width: 2,
                layers: 3,
                widen: learn,
                learn,
            }
        }

        fn pocket_read(
            &mut self,
            _layer: usize,
            up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            up.fill(1.0);
            Ok(2)
        }

        fn pocket_read_swiglu(
            &mut self,
            _layer: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            Ok(1)
        }
    }

    impl PocketSaveHost for Fake {
        type Error = ();

        fn pocket_save(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            Ok(7)
        }

        fn pocket_save_swiglu(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            Ok(9)
        }
    }

    impl Host for Fake {
        type Trainer = FakeTrainer;

        fn trainer(&mut self) -> Result<FakeTrainer, ()> {
            Ok(FakeTrainer::default())
        }

        fn layers(&self) -> usize {
            3
        }

        fn max_rows(&self) -> usize {
            4096
        }

        fn codes(&mut self, _layer: usize) -> Result<Codes<'_>, ()> {
            Ok(Codes {
                words: &mut self.words,
                scales: &self.scales,
                biases: &self.biases,
            })
        }

        fn add_rounded(
            &mut self,
            fresh: &mut [u32],
            _scales: &[u16],
            _biases: &[u16],
            _d: usize,
            _w: usize,
            _delta: &[f32],
            _h: &[f32],
            _add: f32,
        ) -> Result<usize, ()> {
            fresh.fill(1);
            Ok(fresh.len())
        }

        fn commit(&mut self, _layer: usize) -> Result<(), ()> {
            self.committed += 1;
            Ok(())
        }

        fn write(&mut self, _t: &mut FakeTrainer, _ranks: usize) -> Result<usize, ()> {
            Ok(0)
        }
    }

    /// A host is every narrow seam, and a learner makes its trainer once.
    #[test]
    fn a_host_is_every_seam() {
        let mut h = Fake {
            words: vec![0; 2],
            scales: vec![1; 2],
            biases: vec![0; 2],
            committed: 0,
        };
        let mut up = [0f32; 8];
        let mut down = [0f32; 8];
        let used = h.pocket_read(0, &mut up, &mut down).expect("read");
        assert_eq!(used, 2);
        assert_eq!(up, [1.0; 8]);
        h.pocket(0, &up, &down, 2).expect("uploaded");
        assert_eq!(
            h.pocket_save(&[0], 2, &mut up.clone(), &mut down.clone())
                .expect("saved"),
            7
        );
        h.commit(0).expect("committed");
        assert_eq!(h.committed, 1);
        assert_eq!(<Fake as Host>::codes(&mut h, 0).expect("codes").scales.len(), 2);
        assert_eq!(PocketLoadHost::layout(&h).layers, 3);

        // a learner makes its trainer once
        let mut l: crate::learner::Learner<FakeTrainer> = crate::learner::Learner::new();
        l.ready(&mut h).expect("ready");
        assert!(l.trainer.is_some());
        assert!(l.choice.is_some());
        assert_eq!(l.asks.len(), 4);
        assert_eq!(l.asks[0].len(), 3);
        l.ready(&mut h).expect("already ready");

        // the whole flow starts a pocket lesson on the ready trainer
        crate::whole::start_pocket(&mut l, &mut h, &crate::families::QWEN4_EXP).expect("started");
        assert!(l.pocketed);
        assert_eq!(l.phase, crate::learner::Phase::Pocket);
        let mut t = l.trainer.take().expect("the trainer is ready");
        assert!(crate::whole::save(&mut l, &mut t, &mut h, &crate::families::QWEN4_EXP).expect("saved"));
        crate::whole::settle(&mut l, &mut t, &mut h, &crate::families::QWEN4_EXP).expect("settled");
        l.trainer = Some(t);
        let mut t = l.trainer.take().expect("the trainer is ready");
        crate::whole::reroute(&mut l, &mut t, &mut h, &crate::families::QWEN4_EXP).expect("rerouted");
        l.trainer = Some(t);

        // and a whole lesson begins on the pocket method
        l.method = crate::whole::Method::Pocket;
        let mut t = l.trainer.take().expect("the trainer is ready");
        crate::whole::begin(
            &mut l,
            &crate::lesson_examples::OwnedLesson::default(),
            &mut t,
            &mut h,
            &crate::families::QWEN4_EXP,
        )
        .expect("began");
        assert_eq!(l.phase, crate::learner::Phase::Pocket);

        // the learner's own begin over a lesson
        l.phase = crate::learner::Phase::Idle;
        let ids = [1u32, 2, 3];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            start: 2,
            decide: 1,
            subject: 1,
            ..Default::default()
        };
        let lesson = crate::lesson_examples::Lesson {
            train: vec![ex],
            steps: 1,
            ..Default::default()
        };
        l.begin(&mut t, &mut h, &crate::families::QWEN4_EXP, lesson)
            .expect("began");
        assert_eq!(l.phase, crate::learner::Phase::Pocket);
        assert_eq!(l.answers.len(), 1);
        l.trainer = Some(t);

        // an audit reads the live pocket without opening a lesson
        l.phase = crate::learner::Phase::Idle;
        l.whole = true;
        l.method = crate::whole::Method::Pocket;
        let mut audit = crate::pocket_audit::Audit::init(&mut l, &mut h, &crate::families::QWEN4_EXP)
            .expect("an audit");
        let prompt = [1u32, 2, 3, 4];
        let neurons = [crate::pocket_audit::NeuronRef {
            layer: 0,
            neuron: 0,
        }];
        let mut out = [crate::pocket_audit::Fired::default(); 1];
        let mut t = l.trainer.take().expect("the trainer is ready");
        audit
            .read(&mut t, &prompt, &neurons, &mut out, &crate::families::QWEN4_EXP, 4096)
            .expect("read");
        l.trainer = Some(t);
        assert_eq!(out[0].activation, 0.0);
        let mut t = l.trainer.take().expect("the trainer is ready");
        assert!(matches!(
            audit.read(&mut t, &[], &neurons, &mut out, &crate::families::QWEN4_EXP, 4096),
            Err(crate::pocket_audit::AuditError::PromptTooLong)
        ));
        l.trainer = Some(t);
        assert_eq!(l.phase, crate::learner::Phase::Idle);
    }
}
