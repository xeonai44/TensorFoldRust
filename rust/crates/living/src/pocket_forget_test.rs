//! A fact deleted on request, put back, saved: the device side.
//!
//! Port of `zig/src/living/pocket_forget_test.zig` (502 lines): the walks
//! over the fake device. The failure-injection walks follow.

use crate::families;
use crate::family::{Family, Layers, Layout};
use crate::host_test::{Toy, ToyError};
use crate::pocket::{Buffers, Key, Learned, PocketHost};
use crate::pocket_load::PocketLoadHost;
use crate::pocket_save::PocketSaveHost;

const F: Family = families::NEMOTRON_H;
const D: usize = 64;
const LAYERS: usize = 4;
const WIDTH: usize = F.neurons * D;

fn round_layers(up: &mut [f32], down: &mut [f32]) {
    crate::shards::round(&F, D, &mut [up], down).expect("rounded");
}

/// The backend: the pocket as the shards loaded it, and each layer's live
/// copy as the forward reads it.
#[derive(Clone)]
struct Device {
    loaded_up: [Vec<f32>; LAYERS],
    loaded_down: [Vec<f32>; LAYERS],
    loaded_used: [usize; LAYERS],
    up: [Vec<f32>; LAYERS],
    down: [Vec<f32>; LAYERS],
    used: [usize; LAYERS],
    uploads: usize,
    saves: usize,
    /// The upload, counted from one, that fails once (0: none).
    fail_at: usize,
    /// The upload, counted from one, from which every upload fails (0: none).
    fail_from: usize,
    /// Every upload fails.
    failing: bool,
}

impl Default for Device {
    fn default() -> Device {
        Device {
            loaded_up: std::array::from_fn(|_| vec![0.0; WIDTH]),
            loaded_down: std::array::from_fn(|_| vec![0.0; WIDTH]),
            loaded_used: [0; LAYERS],
            up: std::array::from_fn(|_| vec![0.0; WIDTH]),
            down: std::array::from_fn(|_| vec![0.0; WIDTH]),
            used: [0; LAYERS],
            uploads: 0,
            saves: 0,
            fail_at: 0,
            fail_from: 0,
            failing: false,
        }
    }
}

impl Device {
    fn pocket_read(&mut self, l: usize, up: &mut [f32], down: &mut [f32]) -> usize {
        up.copy_from_slice(&self.loaded_up[l]);
        down.copy_from_slice(&self.loaded_down[l]);
        self.up[l].copy_from_slice(&self.loaded_up[l]);
        self.down[l].copy_from_slice(&self.loaded_down[l]);
        self.used[l] = self.loaded_used[l];
        self.loaded_used[l]
    }

    fn pocket_write(
        &mut self,
        l: usize,
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), ToyError> {
        if self.failing || self.uploads + 1 == self.fail_at || (self.fail_from > 0 && self.uploads + 1 >= self.fail_from) {
            self.uploads += 1;
            return Err(ToyError::UploadFailed);
        }
        self.up[l].copy_from_slice(up);
        self.down[l].copy_from_slice(down);
        self.used[l] = used;
        self.uploads += 1;
        Ok(())
    }

    /// Every layer's shared expert carries a pocket; all of them learn.
    fn model_layout(&self) -> Layout {
        let mut has = Layers::empty();
        for l in 0..LAYERS {
            has.set(l);
        }
        Layout::from_experts(D, 64, LAYERS, has)
    }
}

impl PocketHost for Device {
    type Error = ToyError;

    fn pocket(&mut self, l: u32, up: &[f32], down: &[f32], used: usize) -> Result<(), ToyError> {
        self.pocket_write(l as usize, up, down, used)
    }

    fn pocket_swiglu(
        &mut self,
        l: u32,
        _gate: &[f32],
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), ToyError> {
        self.pocket_write(l as usize, up, down, used)
    }
}

impl PocketLoadHost for Device {
    type Error = ToyError;

    fn layout(&self) -> Layout {
        self.model_layout()
    }

    fn pocket_read(&mut self, l: usize, up: &mut [f32], down: &mut [f32]) -> Result<usize, ToyError> {
        Ok(Device::pocket_read(self, l, up, down))
    }

    fn pocket_read_swiglu(
        &mut self,
        l: usize,
        _gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, ToyError> {
        Ok(Device::pocket_read(self, l, up, down))
    }
}

impl PocketSaveHost for Device {
    type Error = ToyError;

    fn pocket_save(
        &mut self,
        _layers: &[usize],
        _neurons: usize,
        _up: &mut [f32],
        _down: &mut [f32],
    ) -> Result<usize, ToyError> {
        self.saves += 1;
        Ok(0)
    }

    fn pocket_save_swiglu(
        &mut self,
        _layers: &[usize],
        _neurons: usize,
        _gate: &mut [f32],
        _up: &mut [f32],
        _down: &mut [f32],
    ) -> Result<usize, ToyError> {
        self.saves += 1;
        Ok(0)
    }
}

impl crate::host::Host for Device {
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

/// Three facts as saved: A at (0, 0) and (1, 0); B at (0, 1) and (2, 0);
/// C at (0, 2) and (1, 1), lessons 0, 1, 2.
fn three(h: &mut Device, p: &mut Buffers) {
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
    let mut rng = Rng(11);
    let held = [[0usize, 0, 0], [1, 0, 0], [0, 1, 1], [2, 0, 1], [0, 2, 2], [1, 1, 2]];
    for x in held {
        for k in 0..D {
            h.loaded_up[x[0]][x[1] * D + k] = rng.normal() * 0.05;
            h.loaded_down[x[0]][x[1] * D + k] = rng.normal() * 0.2;
        }
        h.loaded_used[x[0]] = h.loaded_used[x[0]].max(x[1] + 1);
    }
    // the shards hold 4-bit values: the pocket as a save left it
    for l in 0..LAYERS {
        let mut up_row = std::mem::take(&mut h.loaded_up[l]);
        let mut down_row = std::mem::take(&mut h.loaded_down[l]);
        round_layers(&mut up_row, &mut down_row);
        h.loaded_up[l] = up_row;
        h.loaded_down[l] = down_row;
    }
    crate::pocket_load::load(p, h, &F).expect("loaded");
    for (i, x) in held.iter().enumerate() {
        p.learned.push(Learned {
            slot: x[0],
            neuron: x[1],
            key: Key::Reply,
            start: i,
            count: 1,
            subject: 0,
            lesson: x[2] as u32,
        });
    }
    // C, the last lesson, found A's and B's
    p.learned_before = 4;
}

/// Upstream: `pocket_forget_test.zig:228  test "a replaced fact's neurons are
/// zero already: nothing to delete, nothing changed or kept"`.
#[test]
fn a_replaced_facts_neurons_are_zero_already() {
    let mut h = Device::default();
    let mut p = Buffers::default();
    three(&mut h, &mut p);
    p.retire(&mut h, &F, &[[0, 0], [1, 0]]).expect("retired");
    let up = p.up.clone();
    let down = p.down.clone();
    let sent = h.uploads;
    assert_eq!(
        crate::pocket_forget::forget(&mut p, &mut h, &F, &[[0, 0], [1, 0]]).expect("forgotten"),
        0
    );
    assert!(!crate::pocket_forget::pending(&p));
    assert_eq!(sent, h.uploads);
    assert_eq!(up, p.up);
    assert_eq!(down, p.down);
    assert_eq!(p.learned.len(), 6);
}

/// Upstream: `pocket_forget_test.zig:250  test "deleting every fact empties
/// the pocket, and the delete still waits for a save to write it"`.
#[test]
fn deleting_every_fact_empties_the_pocket() {
    let mut h = Device::default();
    let mut p = Buffers::default();
    three(&mut h, &mut p);
    assert_eq!(
        crate::pocket_forget::forget(
            &mut p,
            &mut h,
            &F,
            &[[0, 0], [1, 0], [0, 1], [2, 0], [0, 2], [1, 1]]
        )
        .expect("forgotten"),
        6
    );
    assert!(p.empty());
    assert!(crate::pocket_forget::pending(&p));
    for row in &h.up[..LAYERS - 1] {
        assert!(row.iter().all(|v| *v == 0.0));
    }
    assert_eq!(p.retired_lessons, [0, 1, 2]);
    assert_eq!(p.learned_before, 0);
}

/// The neurons the walks delete: { (0, 1), (2, 0) }.
const B_NEURONS: [[u16; 2]; 2] = [[0, 1], [2, 0]];

/// Upstream: `pocket_forget_test.zig:176  test "a lesson begun before a
/// delete, then taken out, never brings back what the delete cut"`.
#[test]
fn a_lesson_begun_before_a_delete_never_brings_back_what_it_cut() {
    let mut h = Device::default();
    let mut p = Buffers::default();
    three(&mut h, &mut p);
    // a lesson began; a refused save left its mark in place
    p.mark().expect("marked");
    assert_eq!(crate::pocket_forget::forget(&mut p, &mut h, &F, &B_NEURONS).expect("forgotten"), 2);
    p.undo(&mut h, &F).expect("undone");
    for g in B_NEURONS {
        let at = (g[0] as usize * p.neurons + g[1] as usize) * p.hidden;
        assert!(p.up[at..][..p.hidden].iter().all(|v| *v == 0.0));
    }
}

/// Upstream: `pocket_forget_test.zig:188  test "a delete put back restores
/// every bit it changed, in the pocket and in the forward"`.
#[test]
fn a_delete_put_back_restores_every_bit() {
    let mut h = Device::default();
    let mut p = Buffers::default();
    three(&mut h, &mut p);
    // C's outputs off the grid, as a lesson not yet saved leaves them: the
    // delete's rounding moves them
    let at = 2 * p.hidden;
    for v in p.down[at..][..p.hidden].iter_mut() {
        *v *= 1.001;
    }
    p.upload(&mut h, 0, 0, false, F.neuron.sharp).expect("uploaded");
    let up = p.up.clone();
    let down = p.down.clone();
    let used = p.used.clone();
    let learned = p.learned.clone();
    let live_up = h.up.clone();
    let live_down = h.down.clone();
    let live_used = h.used;
    assert_eq!(crate::pocket_forget::forget(&mut p, &mut h, &F, &B_NEURONS).expect("forgotten"), 2);
    assert_eq!(crate::pocket_forget::unforget(&mut p, &mut h, &F).expect("put back"), 2);
    assert_eq!(up, p.up);
    assert_eq!(down, p.down);
    assert_eq!(used, p.used);
    assert_eq!(learned, p.learned);
    assert_eq!(p.learned_before, 4);
    assert!(p.retired_lessons.is_empty());
    for l in 0..LAYERS - 1 {
        assert_eq!(live_up[l], h.up[l]);
        assert_eq!(live_down[l], h.down[l]);
        assert_eq!(live_used[l], h.used[l]);
    }
    assert!(!crate::pocket_forget::pending(&p));
    // with nothing to put back, a second put-back changes nothing
    let sent = h.uploads;
    assert_eq!(crate::pocket_forget::unforget(&mut p, &mut h, &F).expect("nothing"), 0);
    assert_eq!(sent, h.uploads);
    assert_eq!(p.learned.len(), 6);
}

/// Upstream: `pocket_forget_test.zig:264  test "a save after the last fact is
/// deleted writes the emptied pocket; an untaught one stays unwritten"`.
#[test]
fn a_save_after_the_last_delete_writes_the_emptied_pocket() {
    use crate::learner::Learner;
    let mut t = Toy::new();
    let mut h = Device::default();
    // a model never taught: nothing in the pocket, nothing written
    let mut untaught: Learner<Toy> = Learner::new();
    crate::pocket_load::load(&mut untaught.pockets, &mut h, &F).expect("loaded");
    assert!(crate::whole::save(&mut untaught, &mut t, &mut h, &F).expect("saved"));
    assert_eq!(h.saves, 0);
    let mut l: Learner<Toy> = Learner::new();
    three(&mut h, &mut l.pockets);
    crate::pocket_forget::forget(
        &mut l.pockets,
        &mut h,
        &F,
        &[[0, 0], [1, 0], [0, 1], [2, 0], [0, 2], [1, 1]],
    )
    .expect("forgotten");
    assert!(crate::whole::save(&mut l, &mut t, &mut h, &F).expect("saved"));
    assert_eq!(h.saves, 1);
    assert!(!crate::pocket_forget::pending(&l.pockets));
}

/// The pocket's state a delete may change, copied.
#[derive(Clone)]
struct Copy {
    up: Vec<f32>,
    down: Vec<f32>,
    used: Vec<usize>,
    learned: Vec<Learned>,
    learned_before: usize,
    retired: Vec<u32>,
}

impl Copy {
    fn of(p: &Buffers) -> Copy {
        Copy {
            up: p.up.clone(),
            down: p.down.clone(),
            used: p.used.clone(),
            learned: p.learned.clone(),
            learned_before: p.learned_before,
            retired: p.retired_lessons.clone(),
        }
    }

    fn expect_same(&self, p: &Buffers) {
        self.expect_fields(p);
        assert!(!crate::pocket_forget::pending(p));
    }

    /// The pocket in memory as copied, its snapshot kept or not.
    fn expect_fields(&self, p: &Buffers) {
        assert_eq!(self.up, p.up);
        assert_eq!(self.down, p.down);
        assert_eq!(self.used, p.used);
        assert_eq!(self.learned, p.learned);
        assert_eq!(self.learned_before, p.learned_before);
        assert_eq!(self.retired, p.retired_lessons);
    }
}

/// The forward's layers as the device holds them, for the pocket's slots.
fn expect_live(before: &Device, now: &Device) {
    for l in 0..LAYERS - 1 {
        assert_eq!(before.up[l], now.up[l]);
        assert_eq!(before.down[l], now.down[l]);
        assert_eq!(before.used[l], now.used[l]);
    }
}

/// Upstream: `pocket_forget_test.zig:321  test "multi-fact delete: one cut
/// restores every weight and record of two facts and their retained
/// neighbour"`.
#[test]
fn a_multi_fact_delete_restores_every_weight_and_record() {
    let mut h = Device::default();
    let mut p = Buffers::default();
    three(&mut h, &mut p);
    let at = 2 * p.hidden;
    let row = p.down[at..][..p.hidden].to_vec();
    for v in p.down[at..][..p.hidden].iter_mut() {
        *v *= 1.001;
    }
    p.upload(&mut h, 0, 0, false, F.neuron.sharp).expect("uploaded");
    let _ = row;
    let before = Copy::of(&p);
    let live = h.clone();
    let both = [[0u16, 0], [1, 0], [0, 1], [2, 0]];
    assert_eq!(crate::pocket_forget::forget(&mut p, &mut h, &F, &both).expect("forgotten"), 4);
    for g in both {
        let at = (g[0] as usize * p.neurons + g[1] as usize) * p.hidden;
        assert!(p.up[at..][..p.hidden].iter().all(|v| *v == 0.0));
    }
    assert_eq!(before.up[2 * p.hidden..3 * p.hidden], p.up[at..][..p.hidden]);
    assert_eq!(crate::pocket_forget::unforget(&mut p, &mut h, &F).expect("put back"), 3);
    before.expect_same(&p);
    expect_live(&live, &h);
}

/// Upstream: `pocket_forget_test.zig:350  test "an allocation or an upload
/// that fails anywhere in a delete leaves the pocket and the forward as they
/// were"` -- its upload-failure and failing-device parts; the allocation loop
/// is not portable (Rust has no failing allocator).
#[test]
fn an_upload_failure_leaves_the_pocket_and_forward_as_they_were() {
    for at in [1usize, 2] {
        let mut h = Device::default();
        let mut p = Buffers::default();
        three(&mut h, &mut p);
        let before = Copy::of(&p);
        let live = h.clone();
        h.fail_at = h.uploads + at;
        assert!(crate::pocket_forget::forget(&mut p, &mut h, &F, &B_NEURONS).is_err());
        before.expect_same(&p);
        expect_live(&live, &h);
        // and a retry goes through
        assert_eq!(
            crate::pocket_forget::forget(&mut p, &mut h, &F, &B_NEURONS).expect("retried"),
            2
        );
    }
    // a device that takes no upload: put back in memory, the snapshot kept
    // and the pocket stale until one lands
    let mut h = Device::default();
    let mut p = Buffers::default();
    three(&mut h, &mut p);
    let before = Copy::of(&p);
    let live = h.clone();
    h.failing = true;
    assert!(crate::pocket_forget::forget(&mut p, &mut h, &F, &B_NEURONS).is_err());
    before.expect_fields(&p);
    assert!(crate::pocket_forget::stale(&p) && crate::pocket_forget::pending(&p));
    h.failing = false;
    assert_eq!(crate::pocket_forget::unforget(&mut p, &mut h, &F).expect("put back"), 2);
    before.expect_same(&p);
    expect_live(&live, &h);
}
