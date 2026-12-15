//! The actual pocket output fitter corrects a planted belief at its located
//! layers and leaves a neighbour exact.
//!
//! Port of `zig/src/living/correction_test.zig` (294 lines): the five walks.
//!
//! Upstream's `Toy` holds `*P` where `P` is the pocket itself, so its
//! `logits` reads the live pocket while the pocket is driving it. Rust
//! cannot alias one owner mutably that way. The redesign keeps the forward
//! the pocket uploads into in a shared cell (`Rc<RefCell<Forward>>`): the
//! device host writes it and the trainer reads it, each borrow short and
//! never across a call into the other. The pocket stays a separate owner, and
//! the walks mirror any direct pocket mutation into the forward the way a
//! real upload would.

use std::cell::RefCell;
use std::rc::Rc;

use crate::family::{Family, Layers, Layout};
use crate::families;
use crate::host_test::{Toy as Base, ToyError};
use crate::lesson_examples::{Example, Owned};
use crate::lesson_route::Turn;
use crate::pocket::{Buffers, Key, Learned, LessonTrainer, PocketHost, Taken};
use crate::pocket_clock::Count;
use crate::pocket_fit::Fit;
use crate::pocket_load::PocketLoadHost;
use crate::pocket_pack::{self as pack, PackedTrainer};
use crate::pocket_values::ValueTrainer;
use crate::train_mode::{Mode, Nudge, Result as StepResult, Seq, Span};
use crate::trainer::{Config, Trainer};

const F: Family = families::NEMOTRON_H;
const D: usize = 64;
const LAYERS: usize = 8;

const NEW_IDS: [u32; 4] = [2, 9, 7, 0];
const OLD_IDS: [u32; 4] = [2, 9, 7, 1];
const HELD_IDS: [u32; 4] = [8, 9, 4, 0];
const NEIGHBOUR: [u32; 4] = [2, 10, 7, 2];

fn new_ex() -> Example<'static> {
    Example {
        ids: &NEW_IDS,
        start: 3,
        decide: 2,
        subject: 1,
        ..Example::default()
    }
}

fn old_ex() -> Example<'static> {
    Example {
        ids: &OLD_IDS,
        start: 3,
        decide: 2,
        subject: 1,
        ..Example::default()
    }
}

fn held_ex() -> Example<'static> {
    Example {
        ids: &HELD_IDS,
        start: 3,
        decide: 2,
        subject: 1,
        ..Example::default()
    }
}

/// The forward as the device holds it: the layers a pocket learns at and
/// each slot's live rows, what the trainer's logits read.
#[derive(Clone, Debug, Default)]
struct Forward {
    moe: Vec<usize>,
    up: Vec<f32>,
    down: Vec<f32>,
    gate: Vec<f32>,
    used: Vec<usize>,
    neurons: usize,
    hidden: usize,
}

type Shared = Rc<RefCell<Forward>>;

/// The forward mirrored from the pocket: after a direct mutation the device
/// would have been uploaded.
fn mirror(shared: &Shared, p: &Buffers) {
    let mut f = shared.borrow_mut();
    f.moe = p.moe.clone();
    f.neurons = p.neurons;
    f.hidden = p.hidden;
    f.up = p.up.clone();
    f.down = p.down.clone();
    f.gate = p.gate.clone();
    f.used = p.used.clone();
}

/// The shard device: every learning layer carries a pocket, all of them
/// learn.
#[derive(Clone)]
struct Device {
    f: Shared,
}

impl Device {
    fn layout() -> Layout {
        let mut all = Layers::empty();
        for l in 0..LAYERS {
            all.set(l);
        }
        Layout::from_experts(D, 128, LAYERS, all)
    }

    fn read(&mut self, l: usize, up: &mut [f32], down: &mut [f32]) -> usize {
        let f = self.f.borrow();
        let Some(slot) = f.moe.iter().position(|x| *x == l) else {
            up.fill(0.0);
            down.fill(0.0);
            return 0;
        };
        let n = f.neurons * f.hidden;
        up.copy_from_slice(&f.up[slot * n..][..n]);
        down.copy_from_slice(&f.down[slot * n..][..n]);
        f.used[slot]
    }

    fn write(&mut self, l: u32, up: &[f32], down: &[f32], used: usize) -> Result<(), ToyError> {
        let mut f = self.f.borrow_mut();
        if let Some(slot) = f.moe.iter().position(|x| *x == l as usize) {
            let n = f.neurons * f.hidden;
            f.up[slot * n..][..n].copy_from_slice(up);
            f.down[slot * n..][..n].copy_from_slice(down);
            f.used[slot] = used;
        }
        Ok(())
    }
}

impl PocketHost for Device {
    type Error = ToyError;

    fn pocket(
        &mut self,
        layer: u32,
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), ToyError> {
        self.write(layer, up, down, used)
    }

    fn pocket_swiglu(
        &mut self,
        layer: u32,
        _gate: &[f32],
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), ToyError> {
        self.write(layer, up, down, used)
    }
}

impl PocketLoadHost for Device {
    type Error = ToyError;

    fn layout(&self) -> Layout {
        Device::layout()
    }

    fn pocket_read(
        &mut self,
        l: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, ToyError> {
        Ok(self.read(l, up, down))
    }

    fn pocket_read_swiglu(
        &mut self,
        l: usize,
        _gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, ToyError> {
        Ok(self.read(l, up, down))
    }
}

/// The trainer standing in for upstream's `Toy`: the forward's logits from
/// the shared device cell, its own bias and gradient state.
struct Toy {
    base: Base,
    f: Shared,
    bias: [[f64; 3]; LAYERS],
    current: Vec<u32>,
    ablated: Option<usize>,
    scale: f64,
    spans: [Span; 1],
    nudge: Nudge,
    count: Count,
    input: Vec<u16>,
    residual_row: Vec<u16>,
    gradient: Vec<f32>,
    delta: Vec<f32>,
    quiet_gradient: Vec<f32>,
}

impl Toy {
    fn new(f: Shared) -> Toy {
        Toy {
            base: Base::new(),
            f,
            bias: [[0.0; 3]; LAYERS],
            current: Vec::new(),
            ablated: None,
            scale: 1.0,
            spans: [Span::default(); 1],
            nudge: Nudge::default(),
            count: Count { passes: 0, rows: 0 },
            input: vec![0; D],
            residual_row: vec![0x3f80; D],
            gradient: vec![0.0; D],
            delta: vec![0.0; D],
            quiet_gradient: vec![0.0; D],
        }
    }

    /// Upstream: `correction_test.zig:56  fn reaches`.
    fn reaches(layer: usize) -> bool {
        layer == 1 || layer == 5
    }

    /// Upstream: `correction_test.zig:65  fn logits`.
    fn logits(&mut self, ids: &[u32]) -> [f64; 3] {
        self.current = ids.to_vec();
        let x = self.normed(0, 1).to_vec();
        let mut out = [0.0, 0.0, 0.2];
        if ids[1] == 9 {
            for (l, b) in self.bias.iter().enumerate() {
                if self.ablated == Some(l) {
                    continue;
                }
                for (o, v) in out.iter_mut().zip(b) {
                    *o += v;
                }
            }
        } else {
            out[2] = 2.0;
        }
        let family = F;
        let f = self.f.borrow();
        for (slot, l) in f.moe.iter().enumerate() {
            for n in 0..f.used[slot] {
                // The subject-to-answer readout is absent at other layers,
                // including the planted wrong placement.
                if !Toy::reaches(*l) {
                    continue;
                }
                let d = f.hidden;
                let at = (slot * f.neurons + n) * d;
                let z = crate::pocket_fit::dot_bf16(&f.up[at..][..d], &x);
                let zg = if family.neuron.inputs() == 2 {
                    crate::pocket_fit::dot_bf16(&f.gate[at..][..d], &x)
                } else {
                    0.0
                };
                let activation =
                    crate::neuron::act(family.neuron.act.into(), family.neuron.sharp, z, zg);
                for (o, value) in out.iter_mut().zip(&f.down[at..][..3]) {
                    *o += activation as f64 * self.scale * *value as f64;
                }
            }
        }
        out
    }

    /// Upstream: `correction_test.zig:82  fn best`.
    fn best(scores: [f64; 3]) -> u32 {
        let mut at = 0;
        for (i, v) in scores.iter().enumerate() {
            if *v > scores[at] {
                at = i;
            }
        }
        at as u32
    }

    /// Upstream: `correction_test.zig:89  fn loss`.
    fn loss(scores: [f64; 3], target: u32) -> f64 {
        let total: f64 = scores.iter().map(|v| v.exp()).sum();
        total.ln() - scores[target as usize]
    }
}

impl PackedTrainer for Toy {
    type Error = ToyError;

    fn packs(&self) -> bool {
        false
    }

    fn span_count(&self) -> usize {
        self.spans.len()
    }

    fn pack(&self) -> usize {
        16
    }

    /// Upstream: `correction_test.zig:94  pub fn pass`.
    fn pass(
        &mut self,
        seqs: &[Seq<'_>],
        _mode: Mode,
        _turn: Turn,
        out: &mut [StepResult],
    ) -> Result<(), ToyError> {
        let ex = &seqs[0];
        self.scale = ex.scale as f64;
        let scores = self.logits(ex.ids);
        let total: f64 = scores.iter().map(|v| v.exp()).sum();
        self.gradient.fill(0.0);
        let target = ex.ids[ex.start];
        for (i, (v, g)) in scores.iter().zip(self.gradient.iter_mut()).enumerate() {
            *g = ((v.exp() / total) - if i == target as usize { 1.0 } else { 0.0 }) as f32;
        }
        self.spans[0] = Span {
            at: 0,
            rows: ex.ids.len() - 1,
            skip: 0,
            slot: 0,
        };
        self.count.passes += 1;
        self.count.rows += ex.ids.len() - 1;
        out[0] = StepResult {
            loss: Toy::loss(scores, target) as f32,
            recalled: Toy::best(scores) == target,
        };
        Ok(())
    }
}

impl ValueTrainer for Toy {
    fn push_at(&self, _i: usize, _key: usize, layer: usize) -> &[f32] {
        if Toy::reaches(layer) {
            &self.gradient
        } else {
            &self.quiet_gradient
        }
    }

    fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
        &mut self.delta
    }

    fn gate_at(&self, layer: usize, row: usize) -> f32 {
        self.base.gate_at(layer, row)
    }

    fn set_from(&mut self, from: &[u32]) {
        self.base.set_from(from);
    }
}

impl LessonTrainer for Toy {
    fn count(&self) -> Count {
        self.count
    }
}

impl Trainer for Toy {
    const TAP_ROWS: bool = false;
    const CAUSAL_LOGIT: bool = true;

    /// Upstream: `correction_test.zig:48  pub fn normed`.
    fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
        self.input.fill(0);
        if row == 1 {
            let at = if self.current.get(1) == Some(&9) { 0 } else { 1 };
            self.input[at] = 0x3f80;
        }
        &self.input
    }

    fn pass_spans(&self) -> &[Span] {
        &self.spans
    }

    /// Upstream: `correction_test.zig:113  pub fn causalLogit`.
    fn causal_logit(
        &mut self,
        ex: &Example<'_>,
        layer: Option<usize>,
        row: usize,
    ) -> Result<f32, ToyError> {
        self.scale = 1.0;
        self.ablated = if row == 1 { layer } else { None };
        let v = self.logits(ex.ids)[ex.ids[ex.start as usize] as usize];
        self.ablated = None;
        Ok(v as f32)
    }

    fn config(&self) -> Config {
        self.base.config()
    }

    fn set_nudge(&mut self, nudge: Nudge) {
        self.nudge = nudge;
    }

    fn delta(&mut self) -> &mut [f32] {
        &mut self.delta
    }

    fn push(&self) -> &[f32] {
        &self.gradient
    }

    /// Upstream: `correction_test.zig:108  pub fn step`.
    fn step(
        &mut self,
        ids: &[u32],
        start: u32,
        mode: Mode,
        turn: Turn,
    ) -> Result<StepResult, ToyError> {
        let mut result = [StepResult::default(); 1];
        let seq = Seq {
            ids,
            start: start as usize,
            decide: turn.decide as usize,
            nudge: self.nudge,
            ..Seq::default()
        };
        self.pass(&[seq], mode, turn, &mut result)?;
        Ok(result[0])
    }

    /// Upstream: `correction_test.zig:53  pub fn residual`.
    fn residual(&mut self, _layer: usize, _row: usize) -> &[u16] {
        &self.residual_row
    }

    fn key(&self, layer: usize, row: usize) -> &[u16] {
        self.base.key(layer, row)
    }

    fn tap_rows(
        &mut self,
        ids: &[u32],
        context: usize,
        want: &[u32],
        moe: &[usize],
        out: &mut [u16],
    ) -> Result<(), ToyError> {
        self.base.tap_rows(ids, context, want, moe, out)
    }

    fn prefixes_most(&self) -> usize {
        self.base.prefixes_most()
    }

    fn prefix_slots(&mut self, n: u32) -> Result<(), ToyError> {
        self.base.prefix_slots(n)
    }

    fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
        self.base.probe()
    }

    fn sites_first(&self) -> usize {
        self.base.sites_first()
    }

    fn sites_cap(&self) -> usize {
        self.base.sites_cap()
    }

    fn site(&mut self, layer: usize) -> crate::editor::Site<'_> {
        self.base.site(layer)
    }

    fn attach(&mut self) {
        self.base.attach();
    }

    fn sites_needs(&self) -> &[f32] {
        self.base.sites_needs()
    }

    fn set_site_need(&mut self, block: usize, value: f32) {
        self.base.set_site_need(block, value);
    }

    fn sites_close(&mut self) {
        self.base.sites_close();
    }

    fn sites_rank(&self) -> usize {
        self.base.sites_rank()
    }

    fn sites_restore(&mut self) {
        self.base.sites_restore();
    }

    fn sites_keep(&mut self) {
        self.base.sites_keep();
    }

    fn sites_open(&mut self, coef: &[f32]) -> Result<(), ToyError> {
        self.base.sites_open(coef)
    }

    fn score(&self) -> &[f32] {
        self.base.score()
    }

    fn projected(&self, layer: usize, row: usize) -> &[f32] {
        self.base.projected(layer, row)
    }

    fn sites_frame(&mut self) {
        self.base.sites_frame();
    }

    fn sites_aim(&mut self, layer: usize, dir: &[f32], weight: f32, mean: f32) {
        self.base.sites_aim(layer, dir, weight, mean);
    }

    fn sites_clear(&mut self) {
        self.base.sites_clear();
    }

    fn set_sketched(&mut self, rows: usize) {
        self.base.set_sketched(rows);
    }
}

type Failure = Box<dyn std::error::Error>;

/// Upstream: `correction_test.zig:134  fn init`.
fn init() -> (Buffers, Shared, Device) {
    let shared: Shared = Rc::new(RefCell::new(Forward::default()));
    let mut host = Device { f: shared.clone() };
    let mut p = Buffers {
        mode: crate::pocket::Mode::Subject,
        locate: crate::pocket_locate::State {
            enabled: true,
            ..Default::default()
        },
        split: [0, 10, 0],
        ..Buffers::default()
    };
    p.answered.push(Owned::from(&new_ex()));
    p.against.push(Owned::from(&old_ex()));
    p.held.push(Owned::from(&held_ex()));
    crate::pocket_load::load(&mut p, &mut host, &F).expect("loaded");
    p.mark().expect("marked");
    mirror(&shared, &p);
    (p, shared, host)
}

/// Upstream: `correction_test.zig:148  fn place`.
fn place(p: &mut Buffers, m: &mut Toy, host: &mut Device) -> Result<(), Failure> {
    m.bias[1][1] = 0.6;
    m.bias[5][1] = 0.4;
    while !crate::pocket_locate::once(p, m)? {}
    for (slot, l) in p.moe.clone().into_iter().enumerate() {
        assert_eq!(l == 1 || l == 5, p.locate.chosen[slot]);
        if !p.locate.chosen[slot] {
            continue;
        }
        p.used[slot] = 1;
        p.up_at_mut(slot, 0)[0] = 1.0;
        p.taken.push(Taken {
            slot,
            neuron: 0,
            key: Key::Subject,
        });
        p.learned.push(Learned {
            slot,
            neuron: 0,
            key: Key::Subject,
            start: 0,
            count: 0,
            subject: 9,
            lesson: 1,
        });
    }
    p.values.begin(p.taken.len(), D, 1);
    p.next(crate::pocket::Phase::Values);
    mirror(&host.f, p);
    Ok(())
}

/// Upstream: `correction_test.zig:164  fn fit`.
fn fit(p: &mut Buffers, m: &mut Toy, host: &mut Device) -> Result<(), Failure> {
    let mut units = 0;
    while !p.step(m, host, &F)? {
        units += 1;
        if units > 1000 {
            return Err("correction did not finish".into());
        }
    }
    Ok(())
}

/// Upstream: `correction_test.zig:168  test "correction: actual output
/// fitter overturns a planted belief, preserves its neighbour and undoes
/// exactly"`.
#[test]
fn the_fitter_overturns_a_planted_belief_and_undoes_exactly() -> Result<(), Failure> {
    let (mut p, shared, mut host) = init();
    let mut m = Toy::new(shared);
    place(&mut p, &mut m, &mut host)?;
    let before_bias = m.bias;
    let untouched = m.logits(&NEIGHBOUR);
    assert_eq!(Toy::best(m.logits(&NEW_IDS)), 1);
    fit(&mut p, &mut m, &mut host)?;
    assert!(p.recalled());
    assert_eq!(Toy::best(m.logits(&NEW_IDS)), 0);
    assert_eq!(Toy::best(m.logits(&HELD_IDS)), 0);
    assert_eq!(untouched, m.logits(&NEIGHBOUR));
    assert_eq!(before_bias, m.bias);
    p.undo(&mut host, &F)?;
    assert_eq!(Toy::best(m.logits(&NEW_IDS)), 1);
    assert_eq!(untouched, m.logits(&NEIGHBOUR));
    Ok(())
}

/// Upstream: `correction_test.zig:186  test "correction: deletion gives back
/// the original logits and put-back is exact"`.
#[test]
fn a_deletion_gives_back_the_original_logits_and_put_back_is_exact() -> Result<(), Failure> {
    let (mut p, shared, mut host) = init();
    let mut m = Toy::new(shared);
    place(&mut p, &mut m, &mut host)?;
    let original = m.logits(&NEW_IDS);
    fit(&mut p, &mut m, &mut host)?;
    let accepted = crate::pocket_mark::hash(&p);
    let corrected = m.logits(&NEW_IDS);
    crate::pocket_forget::forget(&mut p, &mut host, &F, &[[1, 0], [5, 0]])?;
    assert_eq!(original, m.logits(&NEW_IDS));
    crate::pocket_forget::unforget(&mut p, &mut host, &F)?;
    assert_eq!(accepted, crate::pocket_mark::hash(&p));
    assert_eq!(corrected, m.logits(&NEW_IDS));
    Ok(())
}

/// Upstream: `correction_test.zig:201  test "correction: opposing gradient
/// matches a central FP64 difference of new CE minus half old CE"`.
#[test]
fn the_opposing_gradient_matches_a_central_difference() -> Result<(), Failure> {
    let (mut p, shared, mut host) = init();
    let mut m = Toy::new(shared.clone());
    place(&mut p, &mut m, &mut host)?;
    let mut result = [StepResult::default(); 1];
    m.pass(
        &[Seq {
            ids: &NEW_IDS,
            start: 3,
            decide: 2,
            ..Seq::default()
        }],
        Mode::Target,
        pack::TURN,
        &mut result,
    )?;
    let mut grad = vec![0f32; 2 * D];
    for j in 0..2 {
        grad[j * D..][..D].copy_from_slice(&m.gradient);
    }
    crate::pocket_correction::add(&mut p, &mut m, &F, &mut grad, 1)?;
    for (j, x) in p.taken.clone().into_iter().enumerate() {
        for col in 0..3 {
            let at = (x.slot * p.neurons + x.neuron) * p.hidden + col;
            let mut set = |v: f32| {
                p.down[at] = v;
                shared.borrow_mut().down[at] = v;
            };
            set(0.001);
            let plus = m.logits(&NEW_IDS);
            let high = Toy::loss(plus, 0) - 0.5 * Toy::loss(plus, 1);
            let delta = 0.001f64;
            set(-0.001);
            let minus = m.logits(&NEW_IDS);
            let low = Toy::loss(minus, 0) - 0.5 * Toy::loss(minus, 1);
            set(0.0);
            let want = grad[j * D + col] as f64;
            assert!(
                ((high - low) / (2.0 * delta) - want).abs() <= 0.00001,
                "column {col} of neuron {j}: {} vs {want}",
                (high - low) / (2.0 * delta)
            );
        }
    }
    Ok(())
}

/// Upstream: `correction_test.zig:225  test "correction: a planted wrong
/// layer cannot pass the actual output fitter's held-out checks"`.
#[test]
fn a_planted_wrong_layer_cannot_pass_the_held_out_checks() -> Result<(), Failure> {
    let (mut p, shared, mut host) = init();
    let mut m = Toy::new(shared);
    place(&mut p, &mut m, &mut host)?;
    let original = m.logits(&NEW_IDS);
    let adjacent = m.logits(&NEIGHBOUR);
    let frozen = m.bias;
    // Move both exact subject detectors from the located belief layers to an
    // irrelevant layer before fitting.
    for x in p.taken.clone() {
        p.up_at_mut(x.slot, x.neuron).fill(0.0);
        p.used[x.slot] = 0;
    }
    p.taken.clear();
    p.learned.clear();
    let wrong = p.moe.iter().position(|x| *x == 3).expect("layer 3");
    p.used[wrong] = 1;
    p.up_at_mut(wrong, 0)[0] = 1.0;
    p.taken.push(Taken {
        slot: wrong,
        neuron: 0,
        key: Key::Subject,
    });
    p.learned.push(Learned {
        slot: wrong,
        neuron: 0,
        key: Key::Subject,
        start: 0,
        count: 0,
        subject: 9,
        lesson: 1,
    });
    p.values.begin(1, D, 1);
    mirror(&host.f, &p);
    fit(&mut p, &mut m, &mut host)?;
    assert!(!p.recalled());
    assert_eq!(original, m.logits(&NEW_IDS));
    assert_eq!(Toy::best(m.logits(&HELD_IDS)), 1);
    assert_eq!(adjacent, m.logits(&NEIGHBOUR));
    assert_eq!(frozen, m.bias);
    Ok(())
}

/// Upstream: `correction_test.zig:254  test "capacity: a checked interior
/// deletion can be reused only by opt-in and a failed new lesson restores it
/// exactly"`.
#[test]
fn a_checked_interior_deletion_is_reused_only_by_opt_in() -> Result<(), Failure> {
    let (mut p, _shared, mut host) = init();
    let slot = 0;
    p.used[slot] = p.neurons;
    for n in 0..p.neurons {
        p.up_at_mut(slot, n)[0] = 1.0;
        p.down_at_mut(slot, n)[0] = 0.25;
        p.learned.push(Learned {
            slot,
            neuron: n,
            key: Key::Subject,
            start: 0,
            count: 0,
            subject: 9,
            lesson: (n + 1) as u32,
        });
    }
    let layer = p.moe[slot] as u16;
    crate::pocket_forget::forget(&mut p, &mut host, &F, &[[layer, 1]])?;
    assert_eq!(p.neurons, p.used[slot]);
    let vacancy = crate::pocket_vacancy::next(&p, slot);
    assert_eq!(vacancy, None);
    let deleted = crate::pocket_mark::hash(&p);
    let adjacent_up = p.up_at(slot, 2)[0];
    let adjacent_down = p.down_at(slot, 2)[0];
    let silent_down = p.down_at(slot, 1)[0];
    p.mark()?;
    p.reuse_deleted = true;
    assert_eq!(crate::pocket_vacancy::next(&p, slot), Some(1));
    p.retired.push([slot, 1]);
    assert_eq!(crate::pocket_vacancy::next(&p, slot), None);
    p.retired.clear();
    p.learned.push(Learned {
        slot,
        neuron: 1,
        key: Key::Subject,
        start: 0,
        count: 0,
        subject: 9,
        lesson: 2,
    });
    assert_eq!(crate::pocket_vacancy::next(&p, slot), None);
    p.learned.pop();
    let mut detector = vec![0f32; D];
    detector[0] = 2.0;
    p.take(
        slot,
        Key::Subject,
        crate::pocket::FitInput {
            u: &detector,
            f: Fit::default(),
            kinds: &[],
            d: D,
            family: &F,
        },
    )
    .expect("taken");
    assert_eq!(p.taken[0].neuron, 1);
    assert_eq!(p.used[slot], p.neurons);
    assert_eq!(adjacent_up, p.up_at(slot, 2)[0]);
    assert_eq!(adjacent_down, p.down_at(slot, 2)[0]);
    p.undo(&mut host, &F)?;
    assert_eq!(deleted, crate::pocket_mark::hash(&p));
    assert_eq!(silent_down, p.down_at(slot, 1)[0]);
    p.reuse_deleted = false;
    assert_eq!(crate::pocket_vacancy::next(&p, slot), None);
    Ok(())
}
