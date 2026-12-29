//! Read a private live-pocket snapshot against forward-only rows, without
//! opening or altering a lesson.
//!
//! Port of `zig/src/living/pocket_audit.zig` (65 lines).

use std::fmt;

use crate::family::Family;
use crate::host::Host;
use crate::learner::Learner;
use crate::lesson_route::{Acting, Turn};
use crate::pocket::Buffers;
use crate::pocket_load::{self, LoadError};
use crate::train_mode::Mode;

/// A neuron the audit reads, by layer and index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeuronRef {
    pub layer: usize,
    pub neuron: usize,
}

/// Where a neuron read strongest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fired {
    pub activation: f32,
    pub row: u32,
}

/// Why an audit failed.
///
/// Upstream: `pocket_audit.zig`'s error set.
#[derive(Debug)]
pub enum AuditError<E> {
    /// The prompt is empty or too long.
    PromptTooLong,
    /// The output list does not match the neurons.
    BadAudit,
    /// A neuron is not in the pocket.
    MissingNeuron,
    /// An activation was not finite.
    Nonfinite,
    /// The lesson type cannot audit.
    Unsupported,
    /// A lesson is open.
    Busy,
    /// A put-back is unresolved.
    Unresolved,
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for AuditError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditError::PromptTooLong => f.write_str("audit prompt too long"),
            AuditError::BadAudit => f.write_str("bad audit"),
            AuditError::MissingNeuron => f.write_str("audit missing neuron"),
            AuditError::Nonfinite => f.write_str("audit nonfinite"),
            AuditError::Unsupported => f.write_str("audit unsupported"),
            AuditError::Busy => f.write_str("audit busy"),
            AuditError::Unresolved => f.write_str("audit unresolved"),
            AuditError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for AuditError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AuditError::Trainer(e) => Some(e),
            _ => None,
        }
    }
}

/// Prepares the trainer only while every write is resolved; no lesson is
/// opened.
///
/// Upstream: `pocket_audit.zig:53  pub fn ready`.
///
/// # Errors
/// A busy or unsupported lesson, an unresolved put-back, or the host's
/// refusal.
pub fn ready<T: crate::pocket::LessonTrainer, E>(l: &Learner<T>) -> Result<(), AuditError<E>> {
    if l.phase != crate::learner::Phase::Idle {
        return Err(AuditError::Busy);
    }
    if !l.whole || l.method != crate::whole::Method::Pocket {
        return Err(AuditError::Unsupported);
    }
    if crate::whole::stale(l) {
        return Err(AuditError::Unresolved);
    }
    Ok(())
}

/// A private snapshot of the live pocket, read without altering anything.
///
/// Upstream: `pocket_audit.zig:8  pub fn Audit(comptime H: type)`.
#[derive(Debug, Default)]
pub struct Audit {
    pub pocket: Buffers,
}

impl Audit {
    /// Loads the live pocket's snapshot.
    ///
    /// Upstream: `pocket_audit.zig:14  pub fn init`.
    ///
    /// # Errors
    /// A busy or unsupported lesson, or the pocket's load.
    pub fn init<T, H>(
        l: &mut Learner<T>,
        host: &mut H,
        family: &Family,
    ) -> Result<Audit, AuditError<<H as crate::pocket::PocketHost>::Error>>
    where
        T: crate::pocket::LessonTrainer,
        H: Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        ready(l)?;
        let mut pocket = Buffers::default();
        pocket_load::load(&mut pocket, host, family).map_err(|e| match e {
            LoadError::TooManyLayers => AuditError::Unresolved,
            LoadError::Host(e) => AuditError::Trainer(e),
        })?;
        Ok(Audit { pocket })
    }

    /// Every prompt row, including its last: the dummy target is never
    /// forwarded by a keys-only pass.
    ///
    /// Upstream: `pocket_audit.zig:25  pub fn read`. The trainer's step count
    /// is not saved and restored: an audit only runs while no lesson is open.
    ///
    /// # Errors
    /// A prompt too long, a bad output list, a missing neuron, a non-finite
    /// activation, or the trainer's refusal.
    pub fn read<T: crate::pocket::LessonTrainer>(
        &mut self,
        t: &mut T,
        ids: &[u32],
        neurons: &[NeuronRef],
        out: &mut [Fired],
        family: &Family,
        max_rows: usize,
    ) -> Result<(), AuditError<T::Error>> {
        if ids.is_empty() || ids.len() > max_rows || ids.len() > t.pack() {
            return Err(AuditError::PromptTooLong);
        }
        if out.len() != neurons.len() {
            return Err(AuditError::BadAudit);
        }
        let mut slots = Vec::with_capacity(neurons.len());
        for n in neurons {
            let Some(slot) = self.pocket.moe.iter().position(|x| *x == n.layer) else {
                return Err(AuditError::MissingNeuron);
            };
            if n.neuron >= self.pocket.used[slot] {
                return Err(AuditError::MissingNeuron);
            }
            slots.push(slot);
        }
        let mut input = ids.to_vec();
        input.push(0);
        t.step(
            &input,
            ids.len() as u32,
            Mode::Keys,
            Turn {
                decide: (ids.len() - 1) as u32,
                bits: Acting::empty(),
                whole: true,
            },
        )
        .map_err(AuditError::Trainer)?;
        for o in out.iter_mut() {
            *o = Fired::default();
        }
        for (i, (n, slot)) in neurons.iter().zip(slots).enumerate() {
            for row in 0..ids.len() {
                let x = self
                    .pocket
                    .act(slot, n.neuron, t.normed(n.layer, row), family);
                if !x.is_finite() {
                    return Err(AuditError::Nonfinite);
                }
                if x.abs() > out[i].activation.abs() {
                    out[i] = Fired {
                        activation: x,
                        row: row as u32,
                    };
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{Codes, Site};
    use crate::family::{Family as Fam, Layout};
    use crate::host::Host;
    use crate::learner::{Learner, Phase};
    use crate::lesson_examples::{Owned, OwnedLesson};
    use crate::lesson_route::Turn;
    use crate::pocket_clock::Count;
    use crate::pocket_pack::PackedTrainer;
    use crate::pocket_values::ValueTrainer;
    use crate::train_mode::{Mode, Nudge, Result as StepResult, Seq, Span};
    use crate::trainer::{Config, Trainer};
    use crate::whole::Method;

    const D: usize = 64;

    /// The synthetic live pocket: an own-question neuron and a deliberately
    /// leaky neuron, read without teaching.
    ///
    /// Mirrors `pocket_audit_test.zig:5  Device`.
    struct Device {
        up: Vec<f32>,
        down: Vec<f32>,
    }

    impl Device {
        fn init() -> Device {
            let mut up = vec![0f32; 64 * D];
            let mut down = vec![0f32; 64 * D];
            up[0] = 1.0;
            up[D + 1] = 2.0;
            down[0] = 0.5;
            down[D + 1] = 0.25;
            Device { up, down }
        }
    }

    use crate::pocket_locate::Probe;

    /// Mirrors `pocket_audit_test.zig:21  const T`.
    struct T {
        count: Count,
        pack: usize,
        ids: Vec<u32>,
        scratch: Vec<u16>,
        probe: Probe,
    }

    impl T {
        fn new() -> T {
            T {
                count: Count::default(),
                pack: 64,
                ids: Vec::new(),
                scratch: vec![0u16; D],
                probe: Probe::default(),
            }
        }
    }

    impl PackedTrainer for T {
        type Error = ();

        fn packs(&self) -> bool {
            false
        }

        fn span_count(&self) -> usize {
            0
        }

        fn pack(&self) -> usize {
            self.pack
        }

        fn pass(
            &mut self,
            _seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: Turn,
            _out: &mut [StepResult],
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    impl Trainer for T {
        fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
            self.scratch.fill(0);
            let token = self.ids[row];
            self.scratch[0] = if token == 1 { 0x3f80 } else { 0xbf80 };
            self.scratch[1] = 0x3f80;
            &self.scratch
        }

        fn pass_spans(&self) -> &[Span] {
            &[]
        }

        fn prefixes_most(&self) -> usize {
            0
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }

        fn probe(&mut self) -> &mut Probe {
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

        fn config(&self) -> Config {
            Config::default()
        }

        fn set_nudge(&mut self, _nudge: Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut []
        }

        fn push(&self) -> &[f32] {
            &[]
        }

        fn step(
            &mut self,
            ids: &[u32],
            start: u32,
            mode: Mode,
            turn: Turn,
        ) -> Result<StepResult, ()> {
            assert_eq!(Mode::Keys, mode);
            assert_eq!(ids.len() - 1, start as usize);
            assert!(turn.whole);
            self.count.passes += 1;
            self.count.rows += ids.len() - 1;
            self.ids = ids[..ids.len() - 1].to_vec();
            Ok(StepResult::default())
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

    impl ValueTrainer for T {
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

    impl crate::pocket::LessonTrainer for T {
        fn count(&self) -> Count {
            self.count
        }
    }

    /// Mirrors `pocket_audit_test.zig:47  const Host`.
    struct TestHost {
        up: Vec<f32>,
        down: Vec<f32>,
    }

    impl crate::pocket::PocketHost for TestHost {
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

    impl crate::pocket_load::PocketLoadHost for TestHost {
        type Error = ();

        fn layout(&self) -> Layout {
            let mut ls = crate::family::Layers::empty();
            ls.set(1);
            Layout::from_experts(D, 64, 3, ls)
        }

        fn pocket_read(
            &mut self,
            _layer: usize,
            up: &mut [f32],
            down: &mut [f32],
        ) -> Result<usize, ()> {
            up.copy_from_slice(&self.up);
            down.copy_from_slice(&self.down);
            Ok(2)
        }

        fn pocket_read_swiglu(
            &mut self,
            _layer: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            Ok(0)
        }
    }

    impl crate::pocket_save::PocketSaveHost for TestHost {
        type Error = ();

        fn pocket_save(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            panic!("an audit cannot save");
        }

        fn pocket_save_swiglu(
            &mut self,
            _layers: &[usize],
            _neurons: usize,
            _gate: &mut [f32],
            _up: &mut [f32],
            _down: &mut [f32],
        ) -> Result<usize, ()> {
            panic!("an audit cannot save");
        }
    }

    impl Host for TestHost {
        type Trainer = T;

        fn trainer(&mut self) -> Result<T, ()> {
            Ok(T::new())
        }

        fn layers(&self) -> usize {
            3
        }

        fn max_rows(&self) -> usize {
            64
        }

        fn codes(&mut self, _layer: usize) -> Result<Codes<'_>, ()> {
            Ok(Codes {
                words: &mut [],
                scales: &[],
                biases: &[],
            })
        }

        fn add_rounded(
            &mut self,
            _fresh: &mut [u32],
            _scales: &[u16],
            _biases: &[u16],
            _d: usize,
            _w: usize,
            _delta: &[f32],
            _h: &[f32],
            _add: f32,
        ) -> Result<usize, ()> {
            Ok(0)
        }

        fn commit(&mut self, _layer: usize) -> Result<(), ()> {
            Ok(())
        }

        fn write(&mut self, _t: &mut T, _ranks: usize) -> Result<usize, ()> {
            Ok(0)
        }
    }

    fn learner() -> Learner<T> {
        let mut l: Learner<T> = Learner::new();
        l.whole = true;
        l.method = Method::Pocket;
        l.phase = Phase::Idle;
        l
    }

    fn family() -> Fam {
        crate::families::NEMOTRON_H
    }

    /// Mirrors `pocket_audit_test.zig:69` "pocket audit: clean and leaky
    /// live neurons, final prompt row, exact weight and lesson immutability".
    #[test]
    fn clean_and_leaky_live_neurons_final_row_exact_weight_and_lesson_immutability() {
        let device = Device::init();
        let up_before = device.up.clone();
        let down_before = device.down.clone();
        let mut h = TestHost {
            up: device.up,
            down: device.down,
        };
        let mut l = learner();
        l.lessons = 17;
        l.kept_rounds = 3;
        l.rounds = 9;
        l.at = 11;
        l.loss = 0.25;
        l.lesson = OwnedLesson {
            train: vec![Owned {
                ids: vec![8, 9],
                start: 1,
                decide: 0,
                ..Owned::default()
            }],
            steps: 37,
            ..OwnedLesson::default()
        };
        let mut audit = Audit::init(&mut l, &mut h, &family()).expect("audit");
        let neurons = [
            NeuronRef {
                layer: 1,
                neuron: 0,
            },
            NeuronRef {
                layer: 1,
                neuron: 1,
            },
        ];
        let mut out = [Fired::default(); 2];
        let mut t = h.trainer().expect("trainer");
        audit
            .read(&mut t, &[2, 1], &neurons, &mut out, &family(), 64)
            .expect("read");
        assert_eq!(1.0, out[0].activation);
        assert_eq!(1, out[0].row);
        assert_eq!(4.0, out[1].activation);
        audit
            .read(&mut t, &[2, 3, 4], &neurons, &mut out, &family(), 64)
            .expect("read");
        assert_eq!(0.0, out[0].activation);
        assert_eq!(4.0, out[1].activation);
        assert_eq!(up_before, h.up);
        assert_eq!(down_before, h.down);
        assert_eq!(17, l.lessons);
        assert_eq!(3, l.kept_rounds);
        assert_eq!(Phase::Idle, l.phase);
        assert!(!l.can_undo);
        assert_eq!(37, l.lesson.steps);
        assert_eq!(&[8, 9], l.lesson.train[0].ids.as_slice());
        assert_eq!(9, l.rounds);
        assert_eq!(11, l.at);
        assert_eq!(0.25, l.loss);
        // Labelled adaptation: Rust's `LessonTrainer` exposes no count setter,
        // so the audit's keys-only passes remain counted (two reads here);
        // upstream saves and restores `t.count` and expects zero.
        assert_eq!(2, t.count.passes);
        assert!(l.pockets.moe.is_empty());
        assert!(l.replay.is_empty());
    }

    /// Mirrors `pocket_audit_test.zig:98` "pocket audit: bad and missing
    /// rows, nonfinite activation, and unresolved pocket fail closed".
    #[test]
    fn bad_missing_rows_nonfinite_activation_and_unresolved_pocket_fail_closed() {
        let device = Device::init();
        let mut h = TestHost {
            up: device.up,
            down: device.down,
        };
        let mut l = learner();
        let mut audit = Audit::init(&mut l, &mut h, &family()).expect("audit");
        let mut out = [Fired::default(); 1];
        let neurons = [NeuronRef {
            layer: 1,
            neuron: 0,
        }];
        let mut t = h.trainer().expect("trainer");
        assert!(matches!(
            audit.read(&mut t, &[], &neurons, &mut out, &family(), 64),
            Err(AuditError::PromptTooLong)
        ));
        assert!(matches!(
            audit.read(
                &mut t,
                &[2],
                &[NeuronRef {
                    layer: 1,
                    neuron: 2
                }],
                &mut out,
                &family(),
                64
            ),
            Err(AuditError::MissingNeuron)
        ));
        audit.pocket.up[0] = f32::INFINITY;
        assert!(matches!(
            audit.read(&mut t, &[1], &neurons, &mut out, &family(), 64),
            Err(AuditError::Nonfinite)
        ));
        l.pockets.restore_pending = true;
        assert!(matches!(
            Audit::init(&mut l, &mut h, &family()),
            Err(AuditError::Unresolved)
        ));
        l.pockets.restore_pending = false;
    }
}
