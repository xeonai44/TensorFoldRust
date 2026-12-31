//! A single saved fact, a fresh learner, then another fact through actual
//! affine shards.
//!
//! Port of `zig/src/living/restart_fixture.zig` (156 lines),
//! `zig/src/living_restart_test.zig` (160 lines) and the restart store of
//! `zig/src/living_restart_store.zig` (71 lines). The Zig fixture's host
//! pointer is shared through an `Rc<RefCell<FixtureState>>` between the host
//! and its trainer; temporary folders are owned `TempDir`s.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::families;
use crate::family::{Family, Layers, Layout};
use crate::host::Host;
use crate::learner::{Learner, Report};
use crate::lesson_examples::{Example, Lesson};
use crate::pocket::PocketHost;
use crate::pocket_clock::Count;
use crate::pocket_fit::dot_bf16;
use crate::pocket_load::PocketLoadHost;
use crate::pocket_locate::Probe;
use crate::pocket_pack::PackedTrainer;
use crate::pocket_save::PocketSaveHost;
use crate::pocket_shrink;
use crate::shards::{HostCore, WriteError};
use crate::train_mode::{Mode, Nudge, Result as StepResult, Seq, Span};
use crate::trainer::{Config, Trainer};

/// Upstream `restart_fixture.zig:6-8`.
pub const D: usize = 64;
/// Upstream `restart_fixture.zig:7`.
pub const N: usize = 64;
/// Upstream `restart_fixture.zig:8`.
pub const WIDTH: usize = D * N;

/// Upstream `living_restart_test.zig:7`.
pub const BASE: &str = "backbone.layers.0.mixer.shared_experts.";

/// Why the restart fixture refused.
#[derive(Debug)]
pub enum FixtureError {
    Shrink(pocket_shrink::Error),
    Write(WriteError),
    Io(std::io::Error),
    Invalid(String),
}

impl std::fmt::Display for FixtureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FixtureError::Shrink(e) => write!(f, "{e}"),
            FixtureError::Write(e) => write!(f, "{e}"),
            FixtureError::Io(e) => write!(f, "{e}"),
            FixtureError::Invalid(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for FixtureError {}

impl From<pocket_shrink::Error> for FixtureError {
    fn from(e: pocket_shrink::Error) -> FixtureError {
        FixtureError::Shrink(e)
    }
}

impl From<WriteError> for FixtureError {
    fn from(e: WriteError) -> FixtureError {
        FixtureError::Write(e)
    }
}

impl From<tensorfold_core::shard_edit::ShardEditError> for FixtureError {
    fn from(e: tensorfold_core::shard_edit::ShardEditError) -> FixtureError {
        FixtureError::Write(e.into())
    }
}

impl From<std::io::Error> for FixtureError {
    fn from(e: std::io::Error) -> FixtureError {
        FixtureError::Io(e)
    }
}

/// A temporary folder removed on drop (upstream `std.testing.tmpDir`).
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// A fresh folder under the system temp directory.
    pub fn new(prefix: &str) -> TempDir {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let unique = format!(
            "tf-{prefix}-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = base.join(unique);
        std::fs::create_dir_all(&path).expect("a temp folder");
        TempDir { path }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn u32_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn u16_bytes(halves: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(halves.len() * 2);
    for h in halves {
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn read_words(bytes: &[u8]) -> Result<Vec<u32>, FixtureError> {
    if bytes.len() % 4 != 0 {
        return Err(FixtureError::Invalid("word bytes".into()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_halves(bytes: &[u8]) -> Result<Vec<u16>, FixtureError> {
    if bytes.len() % 2 != 0 {
        return Err(FixtureError::Invalid("half bytes".into()));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

/// The real shard store over `dir`: creates the zeros checkpoint and reads
/// the widened pocket back (upstream `living_restart_test.zig:12-58` and
/// `living_restart_store.zig:11-58`).
pub struct Store;

impl Store {
    /// Upstream `living_restart_test.zig:16  fn init`.
    pub fn init(dir: &Path) -> Result<(), FixtureError> {
        let words = vec![0u32; D * N / 8];
        let halves = vec![0u16; D * N / 64];
        let word_bytes = u32_bytes(&words);
        let half_bytes = u16_bytes(&halves);
        let shape_weight = [N, D / 8];
        let shape_affine = [N, D / 64];
        let mut names: Vec<String> = Vec::new();
        let mut shapes: Vec<[usize; 2]> = Vec::new();
        let mut datas: Vec<&[u8]> = Vec::new();
        for proj in ["up_proj", "down_proj"] {
            for (j, leaf) in ["weight", "scales", "biases"].into_iter().enumerate() {
                names.push(format!("{BASE}{proj}.{leaf}"));
                if j == 0 {
                    shapes.push(shape_weight);
                    datas.push(&word_bytes);
                } else {
                    shapes.push(shape_affine);
                    datas.push(&half_bytes);
                }
            }
        }
        let path = dir.join("model.safetensors");
        let tensors: Vec<tensorfold_core::shard_edit::New<'_>> = (0..names.len())
            .map(|i| tensorfold_core::shard_edit::New {
                name: &names[i],
                dtype: if i % 3 == 0 {
                    tensorfold_core::DType::U32
                } else {
                    tensorfold_core::DType::BF16
                },
                shape: &shapes[i],
                bytes: datas[i],
            })
            .collect();
        tensorfold_core::shard_edit::create(&path, &[("format", "mlx")], &tensors)?;
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"nemotron_h","moe_shared_expert_intermediate_size":64}"#,
        )?;
        Ok(())
    }

    /// Upstream `living_restart_test.zig:31  pub fn read`.
    pub fn read(dir: &Path, up: &mut [f32], down: &mut [f32]) -> Result<(), FixtureError> {
        let path = dir.join("model.safetensors");
        let bytes = std::fs::read(&path)?;
        let st = tensorfold_core::SafeTensors::parse(&bytes)
            .map_err(|_| FixtureError::Invalid("bad safetensors".into()))?;
        let q = families::NEMOTRON_H.quant;
        for (proj, p) in [("up_proj", 0usize), ("down_proj", 1usize)] {
            let wt = st
                .get(&format!("{BASE}{proj}.weight"))
                .ok_or_else(|| FixtureError::Invalid("missing weight".into()))?;
            let st_ = st
                .get(&format!("{BASE}{proj}.scales"))
                .ok_or_else(|| FixtureError::Invalid("missing scales".into()))?;
            let bt = st
                .get(&format!("{BASE}{proj}.biases"))
                .ok_or_else(|| FixtureError::Invalid("missing biases".into()))?;
            let w = read_words(wt.data)?;
            let s = read_halves(st_.data)?;
            let b = read_halves(bt.data)?;
            for r in 0..D {
                let mut ws = [0u32; 8];
                let start = if p == 0 {
                    (N + r) * D / 8
                } else {
                    r * (N + N) / 8 + N / 8
                };
                let g = if p == 0 { N + r } else { r * 2 + 1 };
                if start + 8 > w.len() || g >= s.len() || g >= b.len() {
                    return Err(FixtureError::Invalid("short shard".into()));
                }
                ws.copy_from_slice(&w[start..start + 8]);
                let mut row = [0f32; D];
                crate::affine::dequantize(q, &ws, &[s[g]], &[b[g]], &mut row);
                if p == 0 {
                    up[r * D..][..D].copy_from_slice(&row);
                } else {
                    for (k, x) in row.iter().enumerate() {
                        down[k * D + r] = *x;
                    }
                }
            }
        }
        Ok(())
    }
}

/// The fixture's persisted weights and use count.
#[derive(Clone, Debug)]
pub struct FixtureState {
    pub dir: PathBuf,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub used: usize,
}

impl FixtureState {
    pub fn new(dir: PathBuf) -> FixtureState {
        FixtureState {
            dir,
            up: vec![0.0; WIDTH],
            down: vec![0.0; WIDTH],
            used: 0,
        }
    }
}

/// Upstream `restart_fixture.zig:9  Fixture(Store)`'s host half.
pub struct RestartHost {
    pub state: Rc<RefCell<FixtureState>>,
}

impl RestartHost {
    #[must_use]
    pub fn new(dir: PathBuf) -> RestartHost {
        RestartHost {
            state: Rc::new(RefCell::new(FixtureState::new(dir))),
        }
    }

    #[must_use]
    pub fn up(&self) -> Vec<f32> {
        self.state.borrow().up.clone()
    }

    #[must_use]
    pub fn down(&self) -> Vec<f32> {
        self.state.borrow().down.clone()
    }

    #[must_use]
    pub fn used(&self) -> usize {
        self.state.borrow().used
    }

    #[must_use]
    pub fn make_trainer(&self) -> RestartTrainer {
        RestartTrainer::new(self.state.clone())
    }

    /// Upstream `restart_fixture.zig:142  pub fn reopen`.
    pub fn reopen(&mut self) -> Result<(), FixtureError> {
        let dir = self.state.borrow().dir.clone();
        let mut up = vec![0.0; WIDTH];
        let mut down = vec![0.0; WIDTH];
        Store::read(&dir, &mut up, &mut down)?;
        let mut used = 0usize;
        for k in 0..N {
            if !up[k * D..][..D].iter().all(|v| *v == 0.0) {
                used = k + 1;
            }
        }
        let mut s = self.state.borrow_mut();
        s.up = up;
        s.down = down;
        s.used = used;
        Ok(())
    }
}

fn fixture_layout() -> Layout {
    let mut has = Layers::empty();
    has.set(0);
    Layout::from_experts(D, 64, 2, has)
}

impl PocketHost for RestartHost {
    type Error = FixtureError;

    fn pocket(
        &mut self,
        _: u32,
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), FixtureError> {
        let mut s = self.state.borrow_mut();
        s.up.clear();
        s.up.extend_from_slice(up);
        s.down.clear();
        s.down.extend_from_slice(down);
        s.used = used;
        Ok(())
    }

    fn pocket_swiglu(
        &mut self,
        _: u32,
        _gate: &[f32],
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), FixtureError> {
        self.pocket(0, up, down, used)
    }
}

impl PocketLoadHost for RestartHost {
    type Error = FixtureError;

    fn layout(&self) -> Layout {
        fixture_layout()
    }

    fn pocket_read(
        &mut self,
        _: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, FixtureError> {
        let s = self.state.borrow();
        up.copy_from_slice(&s.up);
        down.copy_from_slice(&s.down);
        Ok(s.used)
    }

    fn pocket_read_swiglu(
        &mut self,
        layer: usize,
        _gate: &mut [f32],
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, FixtureError> {
        self.pocket_read(layer, up, down)
    }
}

impl PocketSaveHost for RestartHost {
    type Error = FixtureError;

    fn pocket_save(
        &mut self,
        layers: &[usize],
        neurons: usize,
        up: &mut [f32],
        down: &mut [f32],
    ) -> Result<usize, FixtureError> {
        let dir = self.state.borrow().dir.clone();
        let lay = fixture_layout();
        let mut inputs = [&mut *up];
        let bytes = crate::shards::Io::<HostCore>::write(
            &dir,
            &families::NEMOTRON_H,
            lay,
            layers,
            neurons,
            &mut inputs,
            down,
        )?;
        let mut s = self.state.borrow_mut();
        s.up.clear();
        s.up.extend_from_slice(inputs[0]);
        s.down.clear();
        s.down.extend_from_slice(down);
        Ok(bytes)
    }

    fn pocket_save_swiglu(
        &mut self,
        _: &[usize],
        _: usize,
        _: &mut [f32],
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<usize, FixtureError> {
        Err(FixtureError::Invalid("nemotron has no swiglu".into()))
    }
}

impl Host for RestartHost {
    type Trainer = RestartTrainer;

    fn trainer(&mut self) -> Result<RestartTrainer, FixtureError> {
        Ok(self.make_trainer())
    }

    fn layers(&self) -> usize {
        2
    }

    fn max_rows(&self) -> usize {
        64
    }

    fn codes(&mut self, _layer: usize) -> Result<crate::editor::Codes<'_>, FixtureError> {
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
    ) -> Result<usize, FixtureError> {
        Ok(0)
    }

    fn commit(&mut self, _layer: usize) -> Result<(), FixtureError> {
        Ok(())
    }

    fn write(&mut self, _t: &mut RestartTrainer, _ranks: usize) -> Result<usize, FixtureError> {
        Ok(0)
    }
}

/// Upstream `restart_fixture.zig:24  Trainer`.
pub struct RestartTrainer {
    state: Rc<RefCell<FixtureState>>,
    pack: usize,
    spans: Vec<Span>,
    from: Vec<u32>,
    nudge: Nudge,
    count: Count,
    rows: [[u16; D]; 64],
    pushes: [[f32; D]; 8],
    scratch: [f32; D],
    probe: Probe,
}

impl RestartTrainer {
    fn new(state: Rc<RefCell<FixtureState>>) -> RestartTrainer {
        RestartTrainer {
            state,
            pack: 64,
            spans: vec![Span::default(); 8],
            from: vec![u32::MAX; 2],
            nudge: Nudge::default(),
            count: Count::default(),
            rows: [[0u16; D]; 64],
            pushes: [[0.0f32; D]; 8],
            scratch: [0.0f32; D],
            probe: Probe::default(),
        }
    }
}

impl PackedTrainer for RestartTrainer {
    type Error = FixtureError;

    fn packs(&self) -> bool {
        false
    }

    fn span_count(&self) -> usize {
        self.spans.len()
    }

    fn pack(&self) -> usize {
        self.pack
    }

    /// Upstream `restart_fixture.zig:55  pass`.
    fn pass(
        &mut self,
        seqs: &[Seq<'_>],
        mode: Mode,
        _turn: crate::lesson_route::Turn,
        out: &mut [StepResult],
    ) -> Result<(), FixtureError> {
        let mut at: usize = 0;
        for (s, q) in seqs.iter().enumerate() {
            if s >= self.spans.len() || q.ids.len() < 2 {
                return Err(FixtureError::Invalid("pass shape".into()));
            }
            self.spans[s] = Span {
                at,
                rows: q.ids.len() - 1,
                ..Span::default()
            };
            for r in 0..q.ids.len() - 1 {
                let mut x = [1.0f32; D];
                let idx = if r == q.decide {
                    q.ids[0] as usize
                } else {
                    8 + r
                };
                x[idx] = 8.0;
                for k in 0..D {
                    self.rows[at + r][k] = (x[k].to_bits() >> 16) as u16;
                }
            }
            let mut y = [0.0f32; D];
            let xrow = self.rows[at + q.decide];
            {
                let host = self.state.borrow();
                for k in 0..host.used {
                    let z = dot_bf16(&host.up[k * D..][..D], &xrow);
                    let scale: f32 = if mode == Mode::Target
                        && k >= self.from.first().copied().unwrap_or(u32::MAX) as usize
                    {
                        q.scale
                    } else {
                        1.0
                    };
                    for (o, w) in host.down[k * D..][..D].iter().enumerate() {
                        y[o] += scale * z.max(0.0) * z.max(0.0) * w;
                    }
                }
            }
            let mut loss: f32 = 0.0;
            let mut other: f32 = 0.4;
            let answer = q.ids[0] as usize;
            for o in 0..D {
                let v = y[o];
                let want: f32 = if o == answer {
                    1.0
                } else if o == 0 {
                    -1.0
                } else {
                    0.0
                };
                let g = v - want;
                self.pushes[s][o] = g;
                loss += g * g / 2.0;
                if o != answer {
                    other = other.max(v);
                }
            }
            out[s] = StepResult {
                loss,
                recalled: y[answer] > other,
            };
            at += q.ids.len() - 1;
        }
        self.count.passes += 1;
        self.count.rows += at;
        Ok(())
    }
}

impl crate::pocket_values::ValueTrainer for RestartTrainer {
    fn push_at(&self, i: usize, _key: usize, _layer: usize) -> &[f32] {
        &self.pushes[i]
    }

    fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
        &mut self.scratch
    }

    fn gate_at(&self, _layer: usize, _row: usize) -> f32 {
        1.0
    }

    fn set_from(&mut self, from: &[u32]) {
        self.from.clear();
        self.from.extend_from_slice(from);
    }
}

impl crate::pocket::LessonTrainer for RestartTrainer {
    fn count(&self) -> Count {
        self.count
    }
}

impl Trainer for RestartTrainer {
    fn normed(&mut self, _: usize, row: usize) -> &[u16] {
        &self.rows[row]
    }

    fn pass_spans(&self) -> &[Span] {
        &self.spans
    }

    fn prefixes_most(&self) -> usize {
        0
    }

    fn prefix_slots(&mut self, _: u32) -> Result<(), FixtureError> {
        Ok(())
    }

    fn probe(&mut self) -> &mut Probe {
        &mut self.probe
    }

    fn causal_logit(
        &mut self,
        _: &Example<'_>,
        _: Option<usize>,
        _: usize,
    ) -> Result<f32, FixtureError> {
        Ok(0.0)
    }

    fn config(&self) -> Config {
        Config {
            layers: 2,
            hidden: D,
            shared_width: 64,
            moe: vec![true; 2],
        }
    }

    fn set_nudge(&mut self, nudge: Nudge) {
        self.nudge = nudge;
    }

    fn delta(&mut self) -> &mut [f32] {
        &mut self.scratch
    }

    fn push(&self) -> &[f32] {
        &self.pushes[0]
    }

    /// Upstream `restart_fixture.zig:117  step`.
    fn step(
        &mut self,
        ids: &[u32],
        start: u32,
        mode: Mode,
        turn: crate::lesson_route::Turn,
    ) -> Result<StepResult, FixtureError> {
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

    fn residual(&mut self, _: usize, row: usize) -> &[u16] {
        &self.rows[row]
    }

    fn key(&self, _: usize, _: usize) -> &[u16] {
        &[]
    }

    fn sites_first(&self) -> usize {
        0
    }

    fn sites_cap(&self) -> usize {
        1
    }

    fn site(&mut self, _: usize) -> crate::editor::Site<'_> {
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

    fn set_site_need(&mut self, _: usize, _: f32) {}

    fn sites_close(&mut self) {}

    fn sites_rank(&self) -> usize {
        0
    }

    fn sites_restore(&mut self) {}

    fn sites_keep(&mut self) {}

    fn sites_open(&mut self, _: &[f32]) -> Result<(), FixtureError> {
        Ok(())
    }

    fn score(&self) -> &[f32] {
        &[]
    }

    fn projected(&self, _: usize, _: usize) -> &[f32] {
        &[]
    }

    fn sites_frame(&mut self) {}

    fn sites_aim(&mut self, _: usize, _: &[f32], _: f32, _: f32) {}

    fn sites_clear(&mut self) {}

    fn set_sketched(&mut self, _: usize) {}

    fn tap_rows(
        &mut self,
        _: &[u32],
        _: usize,
        _: &[u32],
        _: &[usize],
        _: &mut [u16],
    ) -> Result<(), FixtureError> {
        Ok(())
    }
}

/// Teach one fact through the real learner until it reports or refuses.
///
/// Upstream `restart_fixture.zig:123  pub fn teach`.
///
/// # Errors
/// A failed lesson report, an unrecalled verdict, or no verdict in 10,000
/// steps.
pub fn teach(
    l: &mut Learner<RestartTrainer>,
    t: &mut RestartTrainer,
    host: &mut RestartHost,
    fact: u32,
    keep: &[Example<'_>],
) -> Result<(), String> {
    let family: Family = families::NEMOTRON_H;
    let ids = [fact, 2, 3, 4];
    let held_ids = [fact, 7, 3, 4];
    let train = [Example {
        ids: &ids,
        start: 3,
        decide: 2,
        ..Example::default()
    }];
    let held = [Example {
        ids: &held_ids,
        start: 3,
        decide: 2,
        ..Example::default()
    }];
    l.begin(
        t,
        host,
        &family,
        Lesson {
            train: train.to_vec(),
            held: held.to_vec(),
            keep: keep.to_vec(),
            ..Lesson::default()
        },
    )
    .map_err(|e| format!("begin: {e}"))?;
    for _ in 0..10000 {
        let s = l.step(t, host, &family);
        if let Some(r) = s.report {
            match r {
                Report::Failed(why) => {
                    eprintln!("restart fixture failed: {why}");
                    return Err("LessonFailed".into());
                }
                Report::Learned { recalled, .. } => {
                    if !recalled {
                        eprintln!(
                            "fact {fact}: not recalled, used {}, down {:?}",
                            host.used(),
                            &host.down()[..4]
                        );
                        return Err("LessonNotRecalled".into());
                    }
                }
            }
        }
        if s.done {
            return Ok(());
        }
    }
    Err("NoVerdict".into())
}

/// Save the open learner's pocket and assert the save reported cleanly.
///
/// Upstream `restart_fixture.zig:149  pub fn save`.
///
/// # Errors
/// The begin or step refusal.
pub fn save(
    l: &mut Learner<RestartTrainer>,
    t: &mut RestartTrainer,
    host: &mut RestartHost,
) -> Result<(), String> {
    let family: Family = families::NEMOTRON_H;
    l.begin(
        t,
        host,
        &family,
        Lesson {
            save: true,
            ..Lesson::default()
        },
    )
    .map_err(|e| format!("begin save: {e}"))?;
    let s = l.step(t, host, &family);
    if !(s.done && s.report.is_none() && !s.stale) {
        return Err("save did not finish cleanly".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::NEMOTRON_H;
    use crate::lesson_examples::Owned;

    fn bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    fn forward(up: &[f32], down: &[f32], x: &[f32; D]) -> [f32; D] {
        let mut y = [0.5f32; D];
        for k in 0..N {
            let mut dot: f32 = 0.0;
            for i in 0..D {
                dot += x[i] * up[k * D + i];
            }
            let z = dot.max(0.0);
            for i in 0..D {
                y[i] += z * z * down[k * D + i];
            }
        }
        y
    }

    /// Upstream: `living_restart_test.zig:92  test "qualification: learn one
    /// fact, save, restart and teach a second without losing the first"`.
    #[test]
    fn qualification_learn_one_fact_save_restart_and_teach_a_second_without_losing_the_first() {
        let tmp = TempDir::new("living-restart");
        let dir = tmp.path().to_path_buf();
        Store::init(&dir).expect("store init");
        let mut host = RestartHost::new(dir.clone());
        {
            let mut t = host.make_trainer();
            let mut l: Learner<RestartTrainer> = Learner::new();
            teach(&mut l, &mut t, &mut host, 1, &[]).expect("fact 1");
            save(&mut l, &mut t, &mut host).expect("save 1");
            assert_eq!(host.used(), 1);
        }
        host.reopen().expect("reopen 1");
        assert_eq!(host.used(), 1);
        let saved_up = host.up();
        let old_ids = [1u32, 2, 3, 4];
        let old = [Example {
            ids: &old_ids,
            start: 3,
            decide: 2,
            ..Example::default()
        }];
        let owned_old: Vec<Owned> = old.iter().map(Owned::from).collect();
        let mut t = host.make_trainer();
        let mut l: Learner<RestartTrainer> = Learner::new();
        teach(&mut l, &mut t, &mut host, 2, &old).expect("fact 2");
        assert_eq!(host.used(), 2);
        assert_eq!(&saved_up[..D], &host.up()[..D]);
        assert!(l.recalls(&mut t, &owned_old, false).expect("recalls old"));
        save(&mut l, &mut t, &mut host).expect("save 2");
        host.reopen().expect("reopen 2");
        assert!(
            l.recalls(&mut t, &owned_old, false)
                .expect("recalls after reopen")
        );
        let before_up = host.up();
        let before_down = host.down();
        let before_file = std::fs::read(dir.join("model.safetensors")).expect("file");
        teach(&mut l, &mut t, &mut host, 3, &old).expect("fact 3");
        l.begin(
            &mut t,
            &mut host,
            &NEMOTRON_H,
            Lesson {
                undo: true,
                ..Lesson::default()
            },
        )
        .expect("undo begin");
        assert!(l.step(&mut t, &mut host, &NEMOTRON_H).done);
        assert_eq!(bits(&before_up), bits(&host.up()));
        assert_eq!(bits(&before_down), bits(&host.down()));
        save(&mut l, &mut t, &mut host).expect("save after undo");
        host.reopen().expect("reopen undo");
        assert_eq!(bits(&before_up), bits(&host.up()));
        assert_eq!(bits(&before_down), bits(&host.down()));
        let after_file = std::fs::read(dir.join("model.safetensors")).expect("file");
        assert_eq!(before_file, after_file);
    }

    /// Upstream: `living_restart_test.zig:124  test "multi-fact delete: saved
    /// disjoint rows equal never taught forward bytes after reopen"`.
    #[test]
    fn multi_fact_delete_saved_disjoint_rows_equal_never_taught_forward_bytes_after_reopen() {
        let tmp = TempDir::new("living-restart-delete");
        let dir = tmp.path().to_path_buf();
        Store::init(&dir).expect("store init");
        let mut host = RestartHost::new(dir.clone());
        {
            let mut s = host.state.borrow_mut();
            s.used = 3;
            for k in 0..3 {
                s.up[k * D + k] = 15.0;
                for j in 0..D {
                    s.down[k * D + j] = 15.0;
                }
            }
        }
        {
            let mut up = host.up();
            let mut down = host.down();
            let lay = fixture_layout();
            let mut inputs = [&mut up[..]];
            crate::shards::Io::<HostCore>::write(
                &dir,
                &NEMOTRON_H,
                lay,
                &[0],
                N,
                &mut inputs,
                &mut down,
            )
            .expect("write seeded");
            let mut s = host.state.borrow_mut();
            s.up = up;
            s.down = down;
        }
        host.reopen().expect("reopen seeded");
        let old_down = host.down();
        let mut reference_up = host.up();
        reference_up[..2 * D].fill(0.0);
        let reference_down = host.down();
        let mut t = host.make_trainer();
        let mut l: Learner<RestartTrainer> = Learner::new();
        l.begin(
            &mut t,
            &mut host,
            &NEMOTRON_H,
            Lesson {
                forget: vec![[0, 0], [0, 1]],
                ..Lesson::default()
            },
        )
        .expect("forget begin");
        let step = l.step(&mut t, &mut host, &NEMOTRON_H);
        assert!(step.done);
        match step.report {
            Some(Report::Learned { steps, .. }) => assert_eq!(steps, 2),
            other => panic!("unexpected report {other:?}"),
        }
        save(&mut l, &mut t, &mut host).expect("save delete");
        host.reopen().expect("reopen delete");
        assert_eq!(bits(&old_down), bits(&host.down()));
        assert_eq!(reference_up, host.up());
        for case in 0..9 {
            let mut x = [0.25f32; D];
            x[case] = 2.0;
            let want = forward(&reference_up, &reference_down, &x);
            let got = forward(&host.up(), &host.down(), &x);
            assert_eq!(bits(&want), bits(&got), "case {case}");
        }
    }
}
