//! The learner over a stand-in host and trainer on the CPU: a whole pocket
//! lesson read, fitted, stepped, saved.
//!
//! Port of `zig/src/living/host_test.zig` (327 lines): the lesson walks. The
//! save-recovery walks follow; the allocation-failure one is not portable
//! (Rust has no failing allocator).

use tensorfold_core::wyhash::Wyhash;

use crate::family::{Family, Layers, Layout};
use crate::families;
use crate::host::Host;
use crate::learner::Learner;
use crate::lesson_examples::{Example, Lesson};
use crate::lesson_route::Turn;
use crate::pocket_clock::Count;
use crate::pocket_locate::Probe;
use crate::pocket_pack::PackedTrainer;
use crate::train_mode::{Mode, Nudge, Result as StepResult, Seq, Span};
use crate::trainer::{Config, Trainer};

const D: usize = 64;
const LAYERS: usize = 8;

/// The toy's one error type: the shrink's, or an injected save failure.
#[derive(Debug)]
pub(crate) enum ToyError {
    Shrink(crate::pocket_shrink::Error),
    InjectedSave,
    UploadFailed,
}

impl std::fmt::Display for ToyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToyError::Shrink(e) => write!(f, "{e}"),
            ToyError::InjectedSave => f.write_str("injected save failure"),
            ToyError::UploadFailed => f.write_str("upload failed"),
        }
    }
}

impl std::error::Error for ToyError {}

impl From<crate::pocket_shrink::Error> for ToyError {
    fn from(e: crate::pocket_shrink::Error) -> ToyError {
        ToyError::Shrink(e)
    }
}

/// A deterministic stand-in for Zig's seeded PRNG.
struct Rng(u64);

impl Rng {
    fn float(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.float().max(f32::MIN_POSITIVE);
        let u2 = self.float();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// A trainer with the pocket's hooks and nothing of routed blocks.
#[derive(Default)]
pub(crate) struct Toy {
    spans: Vec<Span>,
    pack: usize,
    count: Count,
    nudge: Nudge,
    from: Vec<u32>,
    /// Each pass row's hash of the tokens through it.
    rows: Vec<u64>,
    scratch: Vec<u16>,
    push: Vec<f32>,
    delta: Vec<f32>,
    /// Gate scales read.
    gates: std::cell::Cell<usize>,
    probe: Probe,
}

impl Toy {
    pub(crate) fn new() -> Toy {
        Toy {
            pack: 64,
            from: vec![u32::MAX; LAYERS],
            scratch: vec![0; D],
            push: vec![0.0; D],
            delta: vec![0.0; D],
            ..Toy::default()
        }
    }

    fn lay(&mut self, seqs: &[Seq<'_>]) -> Result<(), ToyError> {
        self.rows.clear();
        self.spans.clear();
        for q in seqs {
            self.spans.push(Span {
                at: self.rows.len(),
                rows: q.ids.len() - 1 - q.skip,
                skip: q.skip,
                slot: q.slot,
            });
            let mut h = Wyhash::init(0);
            for (r, id) in q.ids[..q.ids.len() - 1].iter().enumerate() {
                h.update(&id.to_ne_bytes());
                if r >= q.skip {
                    self.rows.push(h.final_());
                }
            }
        }
        self.count.passes += 1;
        self.count.rows += self.rows.len();
        Ok(())
    }
}

impl crate::pocket_pack::PackedTrainer for Toy {
    type Error = ToyError;

    fn packs(&self) -> bool {
        false
    }

    fn span_count(&self) -> usize {
        // the pass holds a fixed span array, as Zig's `[4]Span` does
        4
    }

    fn pack(&self) -> usize {
        self.pack
    }

    fn pass(
        &mut self,
        seqs: &[Seq<'_>],
        mode: Mode,
        _turn: Turn,
        out: &mut [StepResult],
    ) -> Result<(), ToyError> {
        self.lay(seqs)?;
        for o in out[..seqs.len()].iter_mut() {
            *o = StepResult {
                loss: if mode == Mode::Keys { 0.0 } else { 0.5 },
                recalled: true,
            };
        }
        Ok(())
    }
}

impl crate::pocket_values::ValueTrainer for Toy {
    fn push_at(&self, _i: usize, _key: usize, _layer: usize) -> &[f32] {
        &self.push
    }

    fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
        &mut self.delta
    }

    fn gate_at(&self, _layer: usize, _row: usize) -> f32 {
        self.gates.set(self.gates.get() + 1);
        0.25
    }

    fn set_from(&mut self, from: &[u32]) {
        self.from = from.to_vec();
    }
}

impl crate::pocket::LessonTrainer for Toy {
    fn count(&self) -> Count {
        self.count
    }
}

impl Trainer for Toy {
    fn normed(&mut self, l: usize, row: usize) -> &[u16] {
        // unit-sized noise from the row's hash, so different contexts read
        // apart
        let mut rng = Rng(self.rows[row] ^ (l as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for x in self.scratch.iter_mut() {
            *x = ((1.0 + rng.normal()).to_bits() >> 16) as u16;
        }
        &self.scratch
    }

    fn pass_spans(&self) -> &[Span] {
        &self.spans
    }

    fn prefixes_most(&self) -> usize {
        4
    }

    fn prefix_slots(&mut self, _n: u32) -> Result<(), ToyError> {
        Ok(())
    }

    fn probe(&mut self) -> &mut Probe {
        &mut self.probe
    }

    fn causal_logit(
        &mut self,
        _ex: &Example<'_>,
        _layer: Option<usize>,
        _row: usize,
    ) -> Result<f32, ToyError> {
        Ok(0.0)
    }

    fn config(&self) -> Config {
        Config {
            layers: LAYERS,
            hidden: D,
            shared_width: 128,
            moe: vec![true; LAYERS],
        }
    }

    fn set_nudge(&mut self, nudge: Nudge) {
        self.nudge = nudge;
    }

    fn delta(&mut self) -> &mut [f32] {
        &mut self.delta
    }

    fn push(&self) -> &[f32] {
        &self.push
    }

    fn step(
        &mut self,
        ids: &[u32],
        start: u32,
        mode: Mode,
        turn: Turn,
    ) -> Result<StepResult, ToyError> {
        let seq = Seq {
            ids,
            start: start as usize,
            decide: turn.decide as usize,
            ..Seq::default()
        };
        let mut out = [StepResult::default(); 1];
        self.pass(&[seq], mode, turn, &mut out)?;
        Ok(out[0])
    }

    fn residual(&mut self, l: usize, row: usize) -> &[u16] {
        self.normed(l + 100, row)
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

    fn sites_open(&mut self, _coef: &[f32]) -> Result<(), ToyError> {
        Ok(())
    }

    fn score(&self) -> &[f32] {
        &[]
    }

    fn projected(&self, _layer: usize, _row: usize) -> &[f32] {
        &[]
    }

    fn sites_frame(&mut self) {}

    fn sites_clear(&mut self) {}

    fn set_sketched(&mut self, _rows: usize) {}

    fn sites_aim(&mut self, _layer: usize, _dir: &[f32], _weight: f32, _mean: f32) {}

    fn tap_rows(
        &mut self,
        _ids: &[u32],
        _context: usize,
        _want: &[u32],
        _moe: &[usize],
        _out: &mut [u16],
    ) -> Result<(), ToyError> {
        Ok(())
    }
}

/// How the next save is made to fail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FailSave {
    #[default]
    None,
    Before,
    Partial,
}

/// What the learner handed the host.
#[derive(Default)]
struct Seen {
    fail_save: FailSave,
    partial: bool,
    dir: Option<String>,
    disk: u64,
    uploads: usize,
    saved: usize,
    gate_ok: bool,
    up_ok: bool,
    written: Vec<usize>,
}

impl Seen {
    fn new(dir: Option<String>) -> Seen {
        Seen {
            dir,
            gate_ok: true,
            up_ok: true,
            ..Seen::default()
        }
    }
}

/// A host over the toy trainer for one family.
struct TestHost {
    seen: Seen,
    family: Family,
}

impl TestHost {
    fn write_image(&mut self, gate: &[f32], up: &[f32]) -> Result<(), ToyError> {
        let mut h = Wyhash::init(0);
        for v in gate {
            h.update(&v.to_ne_bytes());
        }
        for v in up {
            h.update(&v.to_ne_bytes());
        }
        if self.seen.fail_save == FailSave::Before {
            return Err(ToyError::InjectedSave);
        }
        let image = h.final_();
        self.seen.disk = if self.seen.fail_save == FailSave::Partial {
            image ^ 1
        } else {
            image
        };
        if let Some(dir) = &self.seen.dir {
            std::fs::write(
                std::path::Path::new(dir).join("saved.bin"),
                self.seen.disk.to_ne_bytes(),
            )
            .expect("the image writes");
        }
        if self.seen.fail_save == FailSave::Partial {
            self.seen.partial = true;
            return Err(ToyError::InjectedSave);
        }
        Ok(())
    }
}

impl crate::pocket::PocketHost for TestHost {
    type Error = ToyError;

    fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ToyError> {
        self.seen.uploads += 1;
        Ok(())
    }

    fn pocket_swiglu(
        &mut self,
        _: u32,
        gate: &[f32],
        up: &[f32],
        _: &[f32],
        _: usize,
    ) -> Result<(), ToyError> {
        self.seen.uploads += 1;
        if self.seen.saved > 0 {
            // after a save the rows are as written, each rounded its own way
            return Ok(());
        }
        let sharp = self.family.neuron.sharp;
        for (g, w) in gate.iter().zip(up) {
            if (g - sharp * sharp * w).abs() > 1e-5 * g.abs() + 1e-30 {
                self.seen.up_ok = false;
            }
        }
        Ok(())
    }
}

impl crate::pocket_load::PocketLoadHost for TestHost {
    type Error = ToyError;

    fn layout(&self) -> Layout {
        let mut every = Layers::empty();
        for l in 0..LAYERS {
            every.set(l);
        }
        Layout::from_experts(D, 128, LAYERS, every)
    }

    fn pocket_read(&mut self, _: usize, _: &mut [f32], _: &mut [f32]) -> Result<usize, ToyError> {
        Ok(0)
    }

    fn pocket_read_swiglu(
        &mut self,
        _: usize,
        _: &mut [f32],
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, ToyError> {
        Ok(0)
    }
}

impl crate::pocket_save::PocketSaveHost for TestHost {
    type Error = ToyError;

    fn save_begin(&mut self) {
        if let Some(dir) = &self.seen.dir {
            tensorfold_core::save_guard::begin(std::path::Path::new(dir)).expect("the save guard begins");
        }
    }

    fn save_finish(&mut self) {
        if let Some(dir) = &self.seen.dir {
            tensorfold_core::save_guard::finish(std::path::Path::new(dir)).expect("the save guard finishes");
        }
    }

    fn pocket_save(
        &mut self,
        written: &[usize],
        _: usize,
        up: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, ToyError> {
        self.seen.saved += 1;
        self.seen.written = written.to_vec();
        self.write_image(&[], up)?;
        Ok(1)
    }

    fn pocket_save_swiglu(
        &mut self,
        written: &[usize],
        _: usize,
        gate: &mut [f32],
        up: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, ToyError> {
        self.seen.saved += 1;
        self.seen.written = written.to_vec();
        self.write_image(gate, up)?;
        let sharp = self.family.neuron.sharp;
        for (g, w) in gate.iter().zip(up.iter()) {
            if (g - sharp * sharp * w).abs() > 1e-5 * g.abs() + 1e-30 {
                self.seen.gate_ok = false;
            }
        }
        // handed back as a writer would: rounded, so the learner takes u
        // from the up rows as written
        Ok(1)
    }
}

impl Host for TestHost {
    type Trainer = Toy;

    fn trainer(&mut self) -> Result<Toy, ToyError> {
        Ok(Toy::new())
    }

    fn layers(&self) -> usize {
        LAYERS
    }

    fn max_rows(&self) -> usize {
        64
    }

    fn codes(&mut self, _layer: usize) -> Result<crate::editor::Codes<'_>, ToyError> {
        Ok(crate::editor::Codes {
            words: &mut [],
            scales: &[],
            biases: &[],
        })
    }

    fn add_rounded(
        &mut self,
        _: &mut [u32],
        _: &[u16],
        _: &[u16],
        _: usize,
        _: usize,
        _: &[f32],
        _: &[f32],
        _: f32,
    ) -> Result<usize, ToyError> {
        Ok(0)
    }

    fn commit(&mut self, _layer: usize) -> Result<(), ToyError> {
        Ok(())
    }

    fn write(&mut self, _t: &mut Toy, _ranks: usize) -> Result<usize, ToyError> {
        Ok(0)
    }
}

/// A fact's question and answer: token `who` picks whose fact it is, so its
/// rows read apart from others'.
fn qa(who: u32, k: u32) -> Vec<u32> {
    vec![1, 2, who, 40 + k, 5, 90 + who, 91, 92]
}

/// The digest of a pocket's weights and counts.
fn state(p: &crate::pocket::Buffers) -> u64 {
    let mut h = Wyhash::init(0);
    for field in [&p.gate, &p.up, &p.down] {
        for v in field {
            h.update(&v.to_ne_bytes());
        }
    }
    for v in &p.used {
        h.update(&(*v as u64).to_ne_bytes());
    }
    h.final_()
}

fn run(family: Family) {
    let mut host = TestHost {
        seen: Seen::new(None),
        family,
    };
    let mut l: Learner<Toy> = Learner::new();

    let train_ids: Vec<Vec<u32>> = (0..6).map(|k| qa(7, k)).collect();
    let held_ids: Vec<Vec<u32>> = (0..2).map(|k| qa(7, 10 + k)).collect();
    let other_ids: Vec<Vec<u32>> = (0..8).map(|k| qa(20 + k, k)).collect();
    fn ex(ids: &[u32]) -> Example<'_> {
        Example {
            ids,
            start: 5,
            decide: 4,
            ..Example::default()
        }
    }
    let train: Vec<Example<'_>> = train_ids.iter().map(|v| ex(v)).collect();
    let held: Vec<Example<'_>> = held_ids.iter().map(|v| ex(v)).collect();
    let other: Vec<Example<'_>> = other_ids.iter().map(|v| ex(v)).collect();

    let mut t = Toy::new();
    l.begin(
        &mut t,
        &mut host,
        &family,
        Lesson {
            train: train.clone(),
            held: held.clone(),
            keep: other.clone(),
            ..Lesson::default()
        },
    )
    .expect("began");
    let mut report = None;
    let mut steps = 0;
    loop {
        let s = l.advance(&mut t, &mut host, &family).expect("a step");
        if let Some(r) = s.report {
            report = Some(r);
        }
        if s.done {
            break;
        }
        steps += 1;
        assert!(steps < 10_000);
    }
    let report = report.expect("a report");
    match &report {
        crate::learner::Report::Learned { recalled, .. } => assert!(*recalled),
        other => panic!("unexpected {other:?}"),
    }
    let mut placed = [crate::pocket::Placed {
        layer: 0,
        neuron: 0,
        key: crate::pocket::Key::Reply,
    }; 64];
    let got = l.pockets.placed(&mut placed);
    assert!(!got.is_empty());
    for x in got {
        assert!(x.layer > 0 && x.layer < LAYERS - 1);
    }
    assert!(host.seen.uploads > 0);
    // A reported verdict already used the exact saved form; rounding again
    // changes no weight bit.
    let before = state(&l.pockets);
    l.pockets
        .as_written(&mut host, &family)
        .expect("written");
    assert_eq!(before, state(&l.pockets));
    // the save: through the family's own hook, every learning layer handed
    // over
    l.begin(
        &mut t,
        &mut host,
        &family,
        Lesson {
            save: true,
            ..Lesson::default()
        },
    )
    .expect("save began");
    while !l.advance(&mut t, &mut host, &family).expect("a step").done {}
    assert_eq!(host.seen.saved, 1);
    assert_eq!(host.seen.written.len(), LAYERS - 1);
    assert!(host.seen.gate_ok && host.seen.up_ok);
    if family.neuron.gated {
        assert!(t.gates.get() > 0);
    }
}

#[test]
fn a_pocket_lesson_over_a_stand_in_relu2_host() {
    run(families::NEMOTRON_H);
}

#[test]
fn a_pocket_lesson_over_a_stand_in_gated_swiglu_host() {
    run(families::QWEN4_EXP);
}

#[test]
fn a_swiglu_lesson_uses_the_identical_judged_save_gate() {
    run(families::QWEN3_5);
}

fn save_failure(family: Family, partial: bool) {
    let dir = std::env::temp_dir().join(format!(
        "tf-host-save-{}-{partial}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a temp folder");
    let mut host = TestHost {
        seen: Seen::new(Some(dir.to_str().expect("a path").to_string())),
        family,
    };
    let mut t = Toy::new();
    let mut l: Learner<Toy> = Learner::new();
    let train_ids: Vec<Vec<u32>> = (0..6).map(|k| qa(7, k)).collect();
    let held_ids: Vec<Vec<u32>> = (0..2).map(|k| qa(7, 10 + k)).collect();
    fn ex(ids: &[u32]) -> Example<'_> {
        Example {
            ids,
            start: 5,
            decide: 4,
            ..Example::default()
        }
    }
    let train: Vec<Example<'_>> = train_ids.iter().map(|v| ex(v)).collect();
    let held: Vec<Example<'_>> = held_ids.iter().map(|v| ex(v)).collect();
    l.begin(
        &mut t,
        &mut host,
        &family,
        Lesson {
            train: train.clone(),
            held: held.clone(),
            ..Lesson::default()
        },
    )
    .expect("began");
    let mut graph_learned = false;
    let mut steps = 0;
    loop {
        let s = l.step(&mut t, &mut host, &family);
        if let Some(crate::learner::Report::Learned { recalled, .. }) = s.report {
            graph_learned = recalled;
        }
        if s.done {
            break;
        }
        steps += 1;
        assert!(steps < 10_000);
    }
    assert!(graph_learned && l.kept_rounds > 0 && l.pocketed);
    let accepted = state(&l.pockets);
    host.seen.fail_save = if partial {
        FailSave::Partial
    } else {
        FailSave::Before
    };
    l.begin(
        &mut t,
        &mut host,
        &family,
        Lesson {
            save: true,
            ..Lesson::default()
        },
    )
    .expect("save began");
    let failed = l.step(&mut t, &mut host, &family);
    assert!(failed.done);
    assert!(matches!(failed.report, Some(crate::learner::Report::Failed(_))));
    assert_eq!(accepted, state(&l.pockets));
    assert!(graph_learned && failed.stale);
    assert_eq!(partial, host.seen.partial);
    assert!(tensorfold_core::save_guard::check(&dir).is_err());
    assert!(l
        .begin(
            &mut t,
            &mut host,
            &family,
            Lesson {
                train: train.clone(),
                held: held.clone(),
                ..Lesson::default()
            }
        )
        .is_err());
    host.seen.fail_save = FailSave::None;
    l.begin(
        &mut t,
        &mut host,
        &family,
        Lesson {
            save: true,
            ..Lesson::default()
        },
    )
    .expect("save began");
    let repaired = l.step(&mut t, &mut host, &family);
    assert!(repaired.done && repaired.report.is_none() && !repaired.stale);
    assert_eq!(accepted, state(&l.pockets));
    tensorfold_core::save_guard::check(&dir).expect("the guard is clear");
    let disk = std::fs::read(dir.join("saved.bin")).expect("the saved image");
    assert_eq!(host.seen.disk.to_ne_bytes().as_slice(), disk.as_slice());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_writer_error_before_the_write_preserves_the_accepted_lesson() {
    for family in [families::QWEN4_EXP, families::QWEN3_5] {
        save_failure(family, false);
    }
}

#[test]
fn a_partial_save_preserves_the_accepted_lesson_and_retry_reconciles_disk() {
    for family in [families::QWEN4_EXP, families::QWEN3_5] {
        save_failure(family, true);
    }
}
