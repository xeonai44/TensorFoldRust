//! The living Pocket owner.
//!
//! Partial port of `zig/src/living/pocket.zig`: the keying records and the row
//! rules. The owner itself (its neuron buffers, upload and lesson flow) follows.

use crate::lesson_examples::{Example, Owned};
use crate::pocket_fit::Kind;

/// Where a neuron fires: the reply's first row, the named subject's last
/// token, or the row before the answer's value.
///
/// Upstream: `pocket.zig:30  pub const Key`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Reply = 0,
    Subject = 1,
    Value = 2,
}

/// Keying: auto gives the subject the share of questions naming it (if half
/// or more), the rest to the reply.
///
/// Upstream: `pocket.zig:33  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    Reply,
    Subject,
    /// Half at the subject, half at the reply (relation-aware).
    Both,
}

/// Where a lesson is.
///
/// Upstream: `pocket.zig`'s `phase` field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    Read,
    Fit,
    Values,
    Check,
    #[default]
    Done,
}

/// Neurons a fact takes, at the layers that tell its questions apart best.
///
/// Upstream: `pocket.zig:26  const per_fact`.
pub const PER_FACT: usize = 10;

/// Of those, the ones before its answer's value, when its answers show one.
///
/// Upstream: `pocket.zig:27  const value_neurons`.
pub const VALUE_NEURONS: usize = 4;

/// The fitted rows `take` writes: input weights, fit summary, row kinds,
/// hidden width and family.
#[derive(Clone, Copy, Debug)]
pub struct FitInput<'a> {
    pub u: &'a [f32],
    pub f: crate::pocket_fit::Fit,
    pub kinds: &'a [crate::pocket_fit::Kind],
    pub d: usize,
    pub family: &'a crate::family::Family,
}

/// The trainer surface the lesson dispatcher drives.
pub trait LessonTrainer:
    crate::trainer::Trainer + crate::pocket_values::ValueTrainer
{
    /// The trainer's passes and rows so far.
    fn count(&self) -> crate::pocket_clock::Count;
}

/// Why a lesson step failed.
///
/// Upstream: `pocket.zig:325  step`'s error set.
#[derive(Debug)]
pub enum StepError<E> {
    /// The read phase's refusal.
    Read(E),
    /// The placement's.
    Locate(crate::pocket_locate::LocatePassError<E>),
    /// The fit's.
    Place(crate::pocket_place::PlaceError<E>),
    /// The values or check phase's.
    Values(crate::pocket_values::ValueError<E>),
}

impl<E: std::fmt::Display> std::fmt::Display for StepError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepError::Read(e) => write!(f, "{e}"),
            StepError::Locate(e) => write!(f, "{e}"),
            StepError::Place(e) => write!(f, "{e}"),
            StepError::Values(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for StepError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StepError::Read(e) => Some(e),
            StepError::Locate(e) => Some(e),
            StepError::Place(e) => Some(e),
            StepError::Values(e) => Some(e),
        }
    }
}

/// One lesson's examples, as [`Buffers::begin`] takes them.
#[derive(Clone, Copy, Debug)]
pub struct Lesson<'a> {
    pub answered: &'a [Example<'a>],
    pub prompts: &'a [Example<'a>],
    pub held: &'a [Example<'a>],
    pub steady: &'a [&'a [Example<'a>]],
    /// Whether the trainer can read a causal logit (Zig's `causalLogit`
    /// declaration).
    pub causal: bool,
}

/// A neuron as placed: its layer, its index there and its key.
///
/// Upstream: `pocket.zig:39  pub const Placed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub layer: usize,
    pub neuron: usize,
    pub key: Key,
}

/// Where the open fact's lesson stands: its phase, its unit `at` of `of` (0:
/// unknown), its outputs' loss.
///
/// Upstream: `pocket.zig:517  pub const Progress`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    pub phase: Phase,
    pub at: usize,
    pub of: usize,
    pub loss: f32,
}

/// One read row: what it is to the fact, which key, its example and row.
///
/// Upstream: `pocket.zig:45  pub const Label`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label {
    pub kind: Kind,
    pub key: Option<Key>,
    pub ex: u32,
    pub row: u32,
}

/// Another prompt's answer a subject neuron of the open fact fires on (most
/// at `row`): it is to stay as it was.
///
/// Upstream: `pocket.zig:48  const Keep`.
#[derive(Clone, Debug, PartialEq)]
pub struct Keep {
    pub ex: Owned,
    pub row: usize,
}

/// A read example and what it is to the fact.
///
/// Upstream: `pocket.zig:399  pickRead`'s return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Read<'a> {
    pub ex: Example<'a>,
    pub kind: Kind,
}

/// One neuron a fact took.
///
/// Upstream: `pocket.zig:42  pub const Learned`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Learned {
    pub slot: usize,
    pub neuron: usize,
    pub key: Key,
    pub start: usize,
    pub count: usize,
    pub subject: u32,
    pub lesson: u32,
}

/// An earlier neuron the open fact fitted again; its input weights from
/// before are kept for an undo.
///
/// Upstream: `pocket.zig:51  const Refit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refit {
    pub slot: usize,
    pub neuron: usize,
}

/// What read row `l` is to neurons keyed `key`: their own key rows as read,
/// every other row one they stay silent on.
///
/// Upstream: `pocket.zig:70  pub fn kindFor`.
pub fn kind_for(l: Label, key: Key) -> Kind {
    if l.key == Some(key) {
        l.kind
    } else if l.kind == Kind::Steady {
        Kind::Steady
    } else {
        Kind::Other
    }
}

/// The subject's last token row, when it names one.
///
/// Upstream: `pocket.zig:36  pub fn subjectRow`.
pub fn subject_row(ex: &Example<'_>) -> Option<usize> {
    if ex.subject > 0 && (ex.subject as usize) < ex.start as usize {
        Some(ex.subject as usize)
    } else {
        None
    }
}

/// The row whose next token begins the answer's value (None: it never says
/// it).
///
/// Upstream: `pocket.zig:41  pub fn valueRow`.
pub fn value_row(ex: &Example<'_>) -> Option<usize> {
    if ex.value > 0 && ex.value + 1 >= ex.start && (ex.value as usize) + 1 < ex.ids.len() {
        Some(ex.value as usize)
    } else {
        None
    }
}

/// The row of `ex` that neurons keyed `key` fire at.
///
/// Upstream: `pocket.zig:194  keyRow`.
pub fn key_row(ex: &Example<'_>, key: Key) -> Option<usize> {
    match key {
        Key::Reply => Some(ex.decide as usize),
        Key::Subject => subject_row(ex),
        Key::Value => value_row(ex),
    }
}

/// Neuron `n` of `slot`'s row in `which`, `d` values.
///
/// Upstream: `pocket.zig:215  neuron` (the family's neuron count is a
/// parameter here, since the family config is not ported).
pub fn neuron(which: &mut [f32], neurons: usize, slot: usize, n: usize, d: usize) -> &mut [f32] {
    &mut which[(slot * neurons + n) * d..][..d]
}

/// One neuron the open fact fits, staged by a shrink or joint step.
///
/// Upstream: `pocket.zig`'s `Taken`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Taken {
    pub slot: usize,
    pub neuron: usize,
    pub key: Key,
}

/// The owner's per-slot neuron rows and bookkeeping.
///
/// Partial port of `pocket.zig`'s `Self` fields: the buffers `upload`,
/// `pocket_joint`, `pocket_shrink.act` and `pocket_vacancy.next` read. The
/// host and the lesson flow follow.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Buffers {
    pub hidden: usize,
    pub neurons: usize,
    /// The layers a pocket learns at (the layout's), its slots in order.
    pub moe: Vec<usize>,
    /// The model's layers, as the layout gives them.
    pub layers: usize,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub gate: Vec<f32>,
    pub scratch: Vec<f32>,
    pub used: Vec<usize>,
    /// Opt-in reuse of silent interior neurons left by checked deletion.
    pub reuse_deleted: bool,
    /// Every neuron a fact took, this session.
    pub learned: Vec<Learned>,
    /// The last retire's (slot, neuron), put back if the newer fact fails.
    pub retired: Vec<[usize; 2]>,
    /// [retired, 2, D]: their input and output weights from before.
    pub retired_w: Vec<f32>,
    /// Lessons retired before the last retire, which a put-back returns to.
    pub retired_marks: usize,
    /// A retire is in flight.
    pub retire_pending: bool,
    /// The rows each fired on, its fact's key rows.
    pub pos: Vec<u16>,
    /// Lessons a newer fact replaced: their answers no longer stay.
    pub retired_lessons: Vec<u32>,
    /// The open fact's lesson, which its neurons record.
    pub lesson: u32,
    /// `learned` and `pos` as the open fact found them, for an undo.
    pub learned_before: usize,
    pub pos_before: usize,
    /// A lesson's complete checkpoint, restored when a newer fact fails.
    pub snap: crate::pocket_mark::Snap<Learned>,
    /// The one staged removal.
    pub shrink: crate::pocket_shrink::State,
    /// Causal placement's state.
    pub locate: crate::pocket_locate::State,
    /// The open fact's neurons on each key: reply, subject, value.
    pub split: [usize; 3],
    /// The open fact's own answers, more wordings of them, and held-out answers.
    pub answered: Vec<Owned>,
    pub prompts: Vec<Owned>,
    pub held: Vec<Owned>,
    /// Other prompts' answers, by conversation.
    pub steady: Vec<Vec<Owned>>,
    /// The read rows labelled so far.
    pub labels: Vec<Label>,
    /// The next example to read.
    pub at: usize,
    /// The open fact's subject tokens.
    pub subjects: Vec<u32>,
    /// The tokens before them: after another, the subject is someone
    /// else's.
    pub leads: Vec<u32>,
    /// The subject word after another token is someone else's.
    pub strict: bool,
    /// Other prompts naming the subject as its questions do stay silent
    /// too.
    pub silencing: bool,
    /// [read, slots, D]: each read row's inputs at every slot.
    pub rows: Vec<u16>,
    /// Earlier neurons the open fact fitted again.
    pub refits: Vec<Refit>,
    /// [refits, D]: their input weights from before.
    pub refit_up: Vec<f32>,
    /// SwiGLU: [refits, D], their gate rows from before.
    pub refit_gate: Vec<f32>,
    /// What the last read phase read.
    pub read: crate::pocket_read::Seen,
    /// The outputs' fitting state.
    pub values: crate::pocket_values::State,
    /// What the last delete changed, kept to put back.
    pub forgot: crate::pocket_forget::Kept,
    /// Where the lesson's time goes.
    pub clock: crate::pocket_clock::Clock,
    /// Where the lesson is.
    pub phase: Phase,
    /// Other prompts naming the subject as its questions do stay silent too.
    pub keeping: bool,
    /// The key mode as asked.
    pub mode: Mode,
    /// Some neurons before the answer's value.
    pub valuing: bool,
    /// A checkpoint restore is in flight.
    pub restore_pending: bool,
    /// A save is in flight.
    pub save_pending: bool,
    /// The writer did not reproduce the live values.
    pub saved_mismatch: bool,
    pub taken: Vec<Taken>,
    /// Earlier facts' neurons, their outputs and answers, fitted with the
    /// open fact's.
    pub joint: crate::pocket_joint::Joint,
    /// The lesson each replayed answer came from.
    pub replay_lessons: Vec<u32>,
    /// Old answers of a correction, owned by the enclosing lesson.
    pub against: Vec<Owned>,
    /// Other prompts' answers its subject neurons fire on, to stay.
    pub keeps: Vec<Keep>,
    /// Half a step's answers to stay are those that read worst.
    pub worst: bool,
    /// Held-out answers that came back token for token.
    pub back: usize,
}

impl Buffers {
    /// Rows for `slots` slots of a family width.
    pub fn new(hidden: usize, neurons: usize, slots: usize) -> Buffers {
        let rows = slots * neurons * hidden;
        Buffers {
            hidden,
            neurons,
            moe: Vec::new(),
            layers: 0,
            up: vec![0.0; rows],
            down: vec![0.0; rows],
            gate: vec![0.0; rows],
            scratch: vec![0.0; rows],
            used: vec![0; slots],
            reuse_deleted: false,
            learned: Vec::new(),
            retired: Vec::new(),
            retired_w: Vec::new(),
            retired_marks: 0,
            retire_pending: false,
            pos: Vec::new(),
            retired_lessons: Vec::new(),
            lesson: 0,
            learned_before: 0,
            pos_before: 0,
            snap: crate::pocket_mark::Snap::new(),
            shrink: crate::pocket_shrink::State::default(),
            locate: crate::pocket_locate::State::default(),
            split: [PER_FACT, 0, 0],
            answered: Vec::new(),
            prompts: Vec::new(),
            held: Vec::new(),
            steady: Vec::new(),
            labels: Vec::new(),
            at: 0,
            subjects: Vec::new(),
            leads: Vec::new(),
            strict: true,
            silencing: false,
            rows: Vec::new(),
            refits: Vec::new(),
            refit_up: Vec::new(),
            refit_gate: Vec::new(),
            read: crate::pocket_read::Seen::default(),
            values: crate::pocket_values::State::default(),
            forgot: crate::pocket_forget::Kept::default(),
            joint: crate::pocket_joint::Joint::default(),
            replay_lessons: Vec::new(),
            clock: crate::pocket_clock::Clock::default(),
            phase: Phase::Done,
            keeping: true,
            mode: Mode::Auto,
            valuing: false,
            restore_pending: false,
            save_pending: false,
            saved_mismatch: false,
            taken: Vec::new(),
            against: Vec::new(),
            keeps: Vec::new(),
            worst: false,
            back: 0,
        }
    }

    /// Slot `slot`'s up row.
    pub fn up_row(&self, slot: usize) -> &[f32] {
        let n = self.neurons * self.hidden;
        &self.up[slot * n..][..n]
    }

    /// Slot `slot`'s down row.
    pub fn down_row(&self, slot: usize) -> &[f32] {
        let n = self.neurons * self.hidden;
        &self.down[slot * n..][..n]
    }

    /// Neuron `n` of `slot`'s up row.
    pub fn up_at(&self, slot: usize, n: usize) -> &[f32] {
        let d = self.hidden;
        &self.up[(slot * self.neurons + n) * d..][..d]
    }

    /// Neuron `n` of `slot`'s up row, mutably.
    pub fn up_at_mut(&mut self, slot: usize, n: usize) -> &mut [f32] {
        let d = self.hidden;
        &mut self.up[(slot * self.neurons + n) * d..][..d]
    }

    /// Neuron `n` of `slot`'s down row.
    pub fn down_at(&self, slot: usize, n: usize) -> &[f32] {
        let d = self.hidden;
        &self.down[(slot * self.neurons + n) * d..][..d]
    }

    /// Neuron `n` of `slot`'s down row, mutably.
    pub fn down_at_mut(&mut self, slot: usize, n: usize) -> &mut [f32] {
        let d = self.hidden;
        &mut self.down[(slot * self.neurons + n) * d..][..d]
    }

    /// Neuron `n` of `slot`'s gate row, mutably.
    pub fn gate_at_mut(&mut self, slot: usize, n: usize) -> &mut [f32] {
        let d = self.hidden;
        &mut self.gate[(slot * self.neurons + n) * d..][..d]
    }

    /// Neuron `n` of `slot`'s gate row.
    pub fn gate_at(&self, slot: usize, n: usize) -> &[f32] {
        let d = self.hidden;
        &self.gate[(slot * self.neurons + n) * d..][..d]
    }

    /// Neuron n of `slot`'s activation at input x (bf16): relu(u x)^2, or
    /// silu(g x) (u x) / sharp.
    ///
    /// Upstream: `pocket.zig:220  pub fn act`.
    pub fn act(&self, slot: usize, n: usize, x: &[u16], family: &crate::family::Family) -> f32 {
        let z = crate::pocket_fit::dot_bf16(self.up_at(slot, n), x);
        let zg = if family.neuron.inputs() == 2 {
            crate::pocket_fit::dot_bf16(self.gate_at(slot, n), x)
        } else {
            0.0
        };
        crate::neuron::act(family.neuron.act.into(), family.neuron.sharp, z, zg)
    }

    /// A SwiGLU neuron's gate row set from its input weights as they are now.
    ///
    /// Upstream: `pocket.zig:228  pub fn gateFrom`.
    pub fn gate_from(&mut self, slot: usize, n: usize, family: &crate::family::Family) {
        if family.neuron.inputs() != 2 {
            return;
        }
        let d = self.hidden;
        let at = (slot * self.neurons + n) * d;
        crate::neuron::gate_row(family.neuron.sharp, &self.up[at..][..d], &mut self.gate[at..][..d]);
    }

    /// Slot `slot`'s gate row.
    pub fn gate_row(&self, slot: usize) -> &[f32] {
        let n = self.neurons * self.hidden;
        &self.gate[slot * n..][..n]
    }
}

/// The host a pocket uploads its rows to.
///
/// Upstream: `pocket.zig:387  upload`'s `host` parameter (its `pocket` and
/// `pocketSwiglu` calls).
pub trait PocketHost {
    /// Why an upload failed.
    type Error;

    /// Slot `layer`'s neurons into the forward: relu^2 as u.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket(
        &mut self,
        layer: u32,
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), Self::Error>;

    /// SwiGLU as its gate rows and up rows u / sharp.
    ///
    /// # Errors
    /// The host's refusal.
    fn pocket_swiglu(
        &mut self,
        layer: u32,
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        used: usize,
    ) -> Result<(), Self::Error>;
}

impl Buffers {
    /// Slot `slot`'s neurons into the forward.
    ///
    /// Upstream: `pocket.zig:387  pub fn upload`. The family's `swiglu` flag and
    /// `sharp` scale are parameters here.
    ///
    /// # Errors
    /// The host's refusal.
    pub fn upload<H: PocketHost>(
        &mut self,
        host: &mut H,
        layer: u32,
        slot: usize,
        swiglu: bool,
        sharp: f32,
    ) -> Result<(), H::Error> {
        let n = self.neurons * self.hidden;
        if swiglu {
            crate::neuron::up_row(sharp, &self.up[slot * n..][..n], &mut self.scratch[..n]);
            host.pocket_swiglu(
                layer,
                &self.gate[slot * n..][..n],
                &self.scratch[..n],
                &self.down[slot * n..][..n],
                self.used[slot],
            )
        } else {
            host.pocket(
                layer,
                &self.up[slot * n..][..n],
                &self.down[slot * n..][..n],
                self.used[slot],
            )
        }
    }

    /// The open fact's neurons on each key: reply, subject, value.
    ///
    /// Upstream: `pocket.zig:174  pub fn pickSplit`.
    pub fn pick_split(&self, lists: &[&[Example<'_>]], answered: &[Example<'_>]) -> [usize; 3] {
        let valued = answered.iter().filter(|ex| value_row(ex).is_some()).count();
        let on_value = if self.mode == Mode::Auto
            && self.valuing
            && valued > 0
            && 2 * valued >= answered.len()
        {
            VALUE_NEURONS
        } else {
            0
        };
        let rest = PER_FACT - on_value;
        let mut asked = 0;
        let mut named = 0;
        for xs in lists {
            for ex in *xs {
                asked += 1;
                named += subject_row(ex).is_some() as usize;
            }
        }
        if named == 0 || self.mode == Mode::Reply {
            return [rest, 0, on_value];
        }
        if self.mode == Mode::Subject {
            return [0, rest, on_value];
        }
        if self.mode == Mode::Both {
            return [rest / 2, rest - rest / 2, on_value];
        }
        if 2 * named < asked {
            return [rest, 0, on_value];
        }
        let on = (rest * named + asked / 2) / asked;
        [rest - on, on, on_value]
    }

    /// Sets the forward's start row for each layer from the open fact's neurons.
    ///
    /// Upstream: `pocket.zig:414  pub fn open`.
    pub fn open<T: crate::pocket_values::ValueTrainer>(&self, t: &mut T) {
        let mut from = vec![u32::MAX; self.layers];
        for x in &self.taken {
            let l = self.moe[x.slot];
            from[l] = from[l].min(x.neuron as u32);
        }
        t.set_from(&from);
    }

    /// Slot `slot` rounded as a save writes it.
    ///
    /// Upstream: `pocket.zig:494  pub fn roundSlot`.
    ///
    /// # Errors
    /// A row that does not match the family, a non-finite weight, or a layer
    /// that rounds again.
    pub fn round_slot(
        &mut self,
        family: &crate::family::Family,
        slot: usize,
    ) -> Result<(), crate::pocket_round::RoundError<()>> {
        crate::pocket_round::slot(self, family, slot)
    }

    /// Every used slot rounded and uploaded.
    ///
    /// Upstream: `pocket.zig:498  pub fn asWritten`.
    ///
    /// # Errors
    /// A row that does not match the family, a non-finite weight, a layer
    /// that rounds again, or the host's refusal.
    pub fn as_written<H: PocketHost>(
        &mut self,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<(), crate::pocket_round::RoundError<H::Error>> {
        crate::pocket_round::as_written(self, host, family)
    }

    /// Learned neurons into the shards, then into the forward as the shards
    /// hold them (quantized); the bytes.
    ///
    /// Upstream: `pocket.zig:501  pub fn save`.
    ///
    /// # Errors
    /// A pending shrink, a writer that changed the values, or the host's
    /// refusal.
    pub fn save<H: crate::pocket_save::PocketSaveHost>(
        &mut self,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<usize, crate::pocket_save::SaveError<H::Error>> {
        crate::pocket_save::save(self, host, family)
    }

    /// Checkpoints the owner's state, refusing while a removal or put-back
    /// is unresolved.
    ///
    /// Upstream: `pocket.zig:153  pub fn mark`.
    ///
    /// # Errors
    /// A pending shrink, or an unresolved put-back.
    pub fn mark(&mut self) -> Result<(), crate::pocket_mark::MarkError> {
        if self.shrink.pending {
            return Err(crate::pocket_mark::MarkError::ShrinkPending);
        }
        if self.restore_pending
            || self.retire_pending
            || self.saved_mismatch
            || self.save_pending
            || self.forgot.stale
        {
            return Err(crate::pocket_mark::MarkError::PocketUnresolved);
        }
        crate::pocket_mark::mark(self);
        Ok(())
    }

    /// The open fact's neurons back to zero and free, and the earlier
    /// neurons it fitted again as they were.
    ///
    /// Upstream: `pocket.zig:353  pub fn undo`.
    ///
    /// # Errors
    /// The host's refusal, or a restore that did not come back.
    pub fn undo<H: PocketHost>(
        &mut self,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<(), crate::pocket_mark::RestoreError<H::Error>> {
        let d = self.hidden;
        let swiglu = family.neuron.inputs() == 2;
        let sharp = family.neuron.sharp;
        self.restore_pending = self.snap.valid;
        if crate::pocket_mark::restore(self, host, family)? {
            self.restore_pending = false;
            self.shrink.reset();
            self.refits.clear();
            self.refit_up.clear();
            self.refit_gate.clear();
            self.joint.joint.clear();
            self.joint.joint_down.clear();
            self.joint.joint_answers.clear();
            self.taken.clear();
            return Ok(());
        }
        self.learned.truncate(self.learned_before);
        self.pos.truncate(self.pos_before);
        // the last taken first, so a slot's count comes back down past each
        // of its neurons
        for k in self.taken.clone().into_iter().rev() {
            let at = (k.slot * self.neurons + k.neuron) * d;
            self.up[at..][..d].fill(0.0);
            self.down[at..][..d].fill(0.0);
            if swiglu {
                self.gate[at..][..d].fill(0.0);
            }
            if k.neuron + 1 == self.used[k.slot] {
                self.used[k.slot] -= 1;
            }
            self.upload(host, self.moe[k.slot] as u32, k.slot, swiglu, sharp)
                .map_err(crate::pocket_mark::RestoreError::Host)?;
        }
        for (j, r) in self.refits.clone().into_iter().enumerate() {
            let at = (r.slot * self.neurons + r.neuron) * d;
            let up = self.refit_up[j * d..][..d].to_vec();
            self.up[at..][..d].copy_from_slice(&up);
            if swiglu {
                let gate = self.refit_gate[j * d..][..d].to_vec();
                self.gate[at..][..d].copy_from_slice(&gate);
            }
            self.upload(host, self.moe[r.slot] as u32, r.slot, swiglu, sharp)
                .map_err(crate::pocket_mark::RestoreError::Host)?;
        }
        self.refits.clear();
        self.refit_up.clear();
        let mut joint = std::mem::take(&mut self.joint);
        let result = joint.put_back(self, host, swiglu, sharp);
        self.joint = joint;
        result.map_err(crate::pocket_mark::RestoreError::Host)?;
        self.refit_gate.clear();
        self.taken.clear();
        Ok(())
    }

    /// A replaced fact's neurons, (layer, neuron) each, zeroed where they
    /// sit; their places stay taken.
    ///
    /// Upstream: `pocket.zig:240  pub fn retire`.
    ///
    /// # Errors
    /// The pocket load's or the host's refusal.
    pub fn retire<H: crate::pocket_forget::ForgetHost>(
        &mut self,
        host: &mut H,
        family: &crate::family::Family,
        gone: &[[u16; 2]],
    ) -> Result<(), crate::pocket_load::LoadError<<H as PocketHost>::Error>> {
        crate::pocket_load::load(self, host, family)?;
        let d = self.hidden;
        self.retired.reserve(gone.len());
        self.retired_w.reserve(gone.len() * 2 * d);
        self.retired_lessons.reserve(self.learned.len());
        self.retire_pending = true;
        self.retired.clear();
        self.retired_w.clear();
        self.retired_marks = self.retired_lessons.len();
        'removing: for g in gone {
            let Some(slot) = self.moe.iter().position(|x| *x == g[0] as usize) else {
                continue;
            };
            let k = g[1] as usize;
            if k >= self.used[slot] {
                continue;
            }
            if self
                .retired
                .iter()
                .any(|old| old[0] == slot && old[1] == k)
            {
                continue 'removing;
            }
            for e in &self.learned {
                if e.slot == slot && e.neuron == k && !self.retired_lessons.contains(&e.lesson) {
                    self.retired_lessons.push(e.lesson);
                }
            }
            self.retired.push([slot, k]);
            let up = self.up_at(slot, k).to_vec();
            let down = self.down_at(slot, k).to_vec();
            self.retired_w.extend_from_slice(&up);
            self.retired_w.extend_from_slice(&down);
            self.up_at_mut(slot, k).fill(0.0);
            self.down_at_mut(slot, k).fill(0.0);
            let layer = self.moe[slot] as u32;
            self.upload(
                host,
                layer,
                slot,
                family.neuron.inputs() == 2,
                family.neuron.sharp,
            )
            .map_err(crate::pocket_load::LoadError::Host)?;
        }
        self.retire_pending = false;
        eprintln!("slide pocket: {} neurons of replaced facts zeroed", gone.len());
        Ok(())
    }

    /// The last retire undone: its neurons as they were (the fact that
    /// replaced theirs was not learned).
    ///
    /// Upstream: `pocket.zig:267  pub fn unretire`.
    ///
    /// # Errors
    /// The pocket load's or the host's refusal.
    pub fn unretire<H: crate::pocket_forget::ForgetHost>(
        &mut self,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<(), crate::pocket_load::LoadError<<H as PocketHost>::Error>> {
        crate::pocket_load::load(self, host, family)?;
        let d = self.hidden;
        self.retire_pending = true;
        for (i, r) in self.retired.clone().into_iter().enumerate() {
            let at = (r[0] * self.neurons + r[1]) * d;
            let up = self.retired_w[2 * i * d..][..d].to_vec();
            let down = self.retired_w[(2 * i + 1) * d..][..d].to_vec();
            self.up[at..][..d].copy_from_slice(&up);
            self.down[at..][..d].copy_from_slice(&down);
            let layer = self.moe[r[0]] as u32;
            self.upload(
                host,
                layer,
                r[0],
                family.neuron.inputs() == 2,
                family.neuron.sharp,
            )
            .map_err(crate::pocket_load::LoadError::Host)?;
        }
        eprintln!(
            "slide pocket: {} neurons of replaced facts put back",
            self.retired.len()
        );
        self.retired_lessons.truncate(self.retired_marks);
        self.retired.clear();
        self.retired_w.clear();
        self.retire_pending = false;
        Ok(())
    }

    /// One unit: a read, the fits, an output answer or a held-out answer
    /// judged; true once the neurons are judged.
    ///
    /// Upstream: `pocket.zig:325  pub fn step`.
    ///
    /// # Errors
    /// The read, placement, fit or values step's refusal.
    pub fn step<T, H>(
        &mut self,
        t: &mut T,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<bool, StepError<<T as crate::pocket_pack::PackedTrainer>::Error>>
    where
        T: LessonTrainer,
        H: PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        use crate::pocket_clock::Part;
        let part = match self.phase {
            Phase::Read => Part::Read,
            Phase::Fit => Part::Fit,
            Phase::Values => {
                if self.values.judging {
                    Part::Judge
                } else {
                    Part::Values
                }
            }
            Phase::Check => Part::Check,
            Phase::Done => return Ok(true),
        };
        let t0 = crate::pocket_clock::now();
        let before = t.count();
        let done = match self.phase {
            Phase::Read => crate::pocket_read::once(self, t).map_err(StepError::Read)?,
            Phase::Fit => {
                if crate::pocket_locate::once(self, t).map_err(StepError::Locate)? {
                    crate::pocket_place::all(self, host, family).map_err(StepError::Place)?
                } else {
                    false
                }
            }
            Phase::Values => crate::pocket_values::value_once(self, t, host, family)
                .map_err(StepError::Values)?,
            Phase::Check => crate::pocket_values::check_once(self, t, host, family)
                .map_err(StepError::Values)?,
            Phase::Done => true,
        };
        self.clock
            .add(part, crate::pocket_clock::now() - t0, before, t.count());
        if self.phase == Phase::Done {
            self.clock.end();
        }
        Ok(done)
    }

    /// Starts a lesson over the given examples: loads the pocket, checkpoints
    /// it, plans its key split and read phase.
    ///
    /// Upstream: `pocket.zig:284  pub fn begin`.
    ///
    /// # Errors
    /// The pocket load's refusal.
    pub fn begin<H: crate::pocket_forget::ForgetHost>(
        &mut self,
        host: &mut H,
        family: &crate::family::Family,
        lesson: Lesson<'_>,
    ) -> Result<(), crate::pocket_load::LoadError<<H as PocketHost>::Error>> {
        let Lesson {
            answered,
            prompts,
            held,
            steady,
            causal,
        } = lesson;
        crate::pocket_load::load(self, host, family)?;
        crate::pocket_mark::mark(self);
        self.answered = answered.iter().map(Owned::from).collect();
        self.prompts = prompts.iter().map(Owned::from).collect();
        self.held = held.iter().map(Owned::from).collect();
        self.steady = steady.iter().map(|xs| xs.iter().map(Owned::from).collect()).collect();
        let legacy = std::env::var("TF_SLIDE_PLACEMENT").is_ok_and(|v| v == "legacy");
        self.locate.enabled = causal && !legacy;
        self.shrink.reset();
        let against = self.against.clone();
        self.split = if !against.is_empty() {
            [0, PER_FACT, 0]
        } else {
            let lists: Vec<&[Example<'_>]> = vec![answered, prompts];
            self.pick_split(&lists, answered)
        };
        {
            let lists: Vec<&[Example<'_>]> = vec![answered, prompts];
            crate::pocket_selection::log(self, &lists, answered);
        }
        eprintln!(
            "slide pocket: the fact's neurons: {} at the reply's first row, {} at its questions' subject, {} before its answer's value",
            self.split[0], self.split[1], self.split[2]
        );
        self.taken.clear();
        self.keeps.clear();
        let kept = crate::pocket_read::again(self, family.neuron.inputs() == 2);
        if kept == 0 {
            self.rows.clear();
            self.labels.clear();
            self.subjects.clear();
            self.leads.clear();
        }
        // the last fact's refits stay with it: kept with it, or already put
        // back by its undo
        self.refits.clear();
        self.refit_up.clear();
        self.joint.joint.clear();
        self.joint.joint_down.clear();
        self.refit_gate.clear();
        self.learned_before = self.learned.len();
        self.pos_before = self.pos.len();
        self.clock = crate::pocket_clock::Clock::default();
        self.next(Phase::Read);
        self.at = kept;
        Ok(())
    }

    /// Moves to the values phase.
    ///
    /// Upstream: `pocket.zig:348  pub fn more`.
    pub fn more(&mut self) {
        self.next(Phase::Values);
    }

    /// Whether no slot holds a neuron.
    ///
    /// Upstream: `pocket.zig:491  pub fn empty`.
    pub fn empty(&self) -> bool {
        self.used.iter().all(|u| *u == 0)
    }

    /// Whether every held-out answer came back, as the last check found.
    ///
    /// Upstream: `pocket.zig:505  pub fn recalled`.
    pub fn recalled(&self) -> bool {
        !self.held.is_empty() && self.back == self.held.len()
    }

    /// Where the open fact's lesson stands.
    ///
    /// Upstream: `pocket.zig:522  pub fn progress`.
    pub fn progress(&self) -> Progress {
        match self.phase {
            Phase::Read => Progress {
                phase: Phase::Read,
                at: self.at,
                of: self.reads(),
                loss: 0.0,
            },
            Phase::Fit => {
                let answers = crate::pocket_locate::answers(self);
                Progress {
                    phase: Phase::Fit,
                    at: self.locate.example * (self.slots() + 1)
                        + self.locate.slot
                        + self.locate.baseline.is_some() as usize,
                    of: if self.locate.enabled && !self.locate.done {
                        crate::pocket_locate::QUESTIONS.min(answers.len()) * (self.slots() + 1)
                    } else {
                        0
                    },
                    loss: 0.0,
                }
            }
            Phase::Values => Progress {
                phase: Phase::Values,
                at: self.values.round,
                of: 0,
                loss: self.values.running,
            },
            Phase::Check => Progress {
                phase: Phase::Check,
                at: self.at,
                of: self.held.len(),
                loss: 0.0,
            },
            other => Progress {
                phase: other,
                at: 0,
                of: 0,
                loss: 0.0,
            },
        }
    }

    /// The examples the read phase goes through: the fact's own, then every
    /// prompt its neurons stay silent on.
    pub fn reads(&self) -> usize {
        let mut n = self.answered.len() + self.prompts.len() + self.held.len();
        for xs in &self.steady {
            n += xs.len();
        }
        n
    }

    /// The open fact's neurons as placed, into `out` (the first of them when
    /// it is short); the ones written.
    ///
    /// Upstream: `pocket.zig:535  pub fn placed`.
    pub fn placed<'a>(&self, out: &'a mut [Placed]) -> &'a [Placed] {
        let n = out.len().min(self.taken.len());
        for i in 0..n {
            let x = self.taken[i];
            out[i] = Placed {
                layer: self.moe[x.slot],
                neuron: x.neuron,
                key: x.key,
            };
        }
        &out[..n]
    }

    /// Moves to `phase`, rewinding the read cursor and restarting the
    /// values round.
    ///
    /// Upstream: `pocket.zig:318  pub fn next`.
    pub fn next(&mut self, phase: Phase) {
        self.phase = phase;
        self.at = 0;
        self.values.restart();
    }

    /// The i-th read example, in the order the lesson lists them: its own
    /// answers, more wordings, held-out answers, then steady prompts.
    ///
    /// Upstream: `pocket.zig:399  pub fn pickRead`.
    pub fn pick_read(&self, i: usize) -> Option<Read<'_>> {
        let mut at = i;
        for (xs, kind) in [
            (&self.answered, Kind::Fact),
            (&self.prompts, Kind::Fact),
            (&self.held, Kind::Held),
        ]
        .into_iter()
        {
            if at < xs.len() {
                return Some(Read {
                    ex: xs[at].as_example(),
                    kind,
                });
            }
            at -= xs.len();
        }
        for xs in &self.steady {
            if at < xs.len() {
                return Some(Read {
                    ex: xs[at].as_example(),
                    kind: Kind::Steady,
                });
            }
            at -= xs.len();
        }
        None
    }

    /// Whether the fact's neurons fire on `ex`: at its reply, its subject if
    /// named, or before its value if said.
    ///
    /// Upstream: `pocket.zig:203  pub fn fires`.
    pub fn fires(&self, ex: &Example<'_>) -> bool {
        self.split[0] > 0
            || (self.split[1] > 0 && subject_row(ex).is_some())
            || (self.split[2] > 0 && value_row(ex).is_some())
    }

    /// The slots the pocket learns at.
    ///
    /// Upstream: `pocket.zig:207  pub fn slots`.
    pub fn slots(&self) -> usize {
        self.moe.len()
    }

    /// Whether layer `l` may hold a `key` neuron: the placement's choice when
    /// it is enabled, else the legacy band.
    ///
    /// Upstream: `pocket.zig:211  pub fn candidate`.
    pub fn candidate(&self, slot: usize, l: usize, key: Key) -> bool {
        if self.locate.enabled {
            self.locate.chosen[slot]
        } else {
            legacy_candidate(l, self.layers, key)
        }
    }

    /// Logs each key's first neuron's firing share by source: answers, short
    /// and long wordings, held-out answers.
    ///
    /// Upstream: `pocket.zig:423  pub fn logSources`.
    pub fn log_sources(&self, d: usize, m: usize, kinds: &[Kind]) {
        let n = self.slots();
        for x in &self.taken {
            if x.neuron + 1 != self.used[x.slot] {
                continue;
            }
            let k = x.key as usize;
            let mut on = [0usize; 5];
            let mut all = [0usize; 5];
            // the highest it reads on another prompt in a conversation
            let mut quiet_most: f32 = f32::NEG_INFINITY;
            let u = self.up_at(x.slot, x.neuron);
            for (l, i) in self.labels.iter().zip(0..) {
                let kind = kinds[k * m + i];
                let ex = self.pick_read(l.ex as usize).expect("a labelled read").ex;
                let at = (i * n + x.slot) * d;
                if kind == Kind::Steady && ex.context > 0 {
                    quiet_most = quiet_most.max(crate::pocket_fit::dot_bf16(u, &self.rows[at..][..d]));
                }
                if kind != Kind::Fact && kind != Kind::Held {
                    continue;
                }
                let src: usize = if ex.context > 0 {
                    4
                } else if (l.ex as usize) < self.answered.len() {
                    0
                } else if (l.ex as usize) < self.answered.len() + self.prompts.len() {
                    if ex.ids.len() > 60 { 2 } else { 1 }
                } else {
                    3
                };
                all[src] += 1;
                on[src] += (crate::pocket_fit::dot_bf16(u, &self.rows[at..][..d]) >= 0.5) as usize;
            }
            eprintln!(
                "slide pocket: layer {} at the {:?} fires on answers {}/{}, short wordings {}/{}, long ones {}/{}, held-out {}/{}, in a conversation {}/{} (other prompts there at most {:.2})",
                self.moe[x.slot], x.key, on[0], all[0], on[1], all[1], on[2], all[2], on[3], all[3], on[4], all[4], quiet_most
            );
        }
    }

    /// Takes neuron `k` of slot `j` for `key` with input weights `u`, the
    /// fit summary, and the row kinds.
    ///
    /// Upstream: `pocket.zig:446  pub fn take`.
    ///
    /// # Errors
    /// A slot with no free neuron.
    pub fn take(
        &mut self,
        j: usize,
        key: Key,
        input: FitInput<'_>,
    ) -> Result<(), crate::pocket_vacancy::VacancyError> {
        let FitInput {
            u,
            f,
            kinds,
            d,
            family,
        } = input;
        let n = self.slots();
        let k = crate::pocket_vacancy::next(self, j)
            .ok_or(crate::pocket_vacancy::VacancyError::PocketFull)?;
        self.used[j] = self.used[j].max(k + 1);
        self.taken.push(Taken {
            slot: j,
            neuron: k,
            key,
        });
        self.up_at_mut(j, k).copy_from_slice(u);
        self.gate_from(j, k, family);
        self.down_at_mut(j, k).fill(0.0);
        eprintln!(
            "slide pocket: layer {}, neuron {k}, at the {key:?}: on for {:.0}% of the fact's questions (least {:.2}), held-out {:.0}% (mean {:.2}); other prompts at most {:.2}, other rows {:.2}, {} above zero",
            self.moe[j],
            100.0 * f.fact_on,
            f.fact_least,
            100.0 * f.held_on,
            f.held_mean,
            f.steady_most,
            f.other_most,
            f.fires
        );
        let start = self.pos.len() / d;
        for (i, kind) in kinds.iter().enumerate() {
            if *kind == crate::pocket_fit::Kind::Fact {
                let at = (i * n + j) * d;
                let row = self.rows[at..][..d].to_vec();
                self.pos.extend_from_slice(&row);
            }
        }
        let subject: u32 = if key == Key::Subject && !self.subjects.is_empty() {
            self.subjects[0]
        } else {
            0
        };
        self.learned.push(Learned {
            slot: j,
            neuron: k,
            key,
            start,
            count: self.pos.len() / d - start,
            subject,
            lesson: self.lesson,
        });
        Ok(())
    }

    /// Other answers where the fact's subject neurons fire, each at its
    /// strongest row: these stay as they were.
    ///
    /// Upstream: `pocket.zig:462  pub fn findKeeps`.
    pub fn find_keeps(&mut self, d: usize, family: &crate::family::Family) {
        if self.split[1] == 0 || !self.keeping {
            return;
        }
        let n = self.slots();
        let own = self.answered.len() + self.prompts.len() + self.held.len();
        let mut i = 0;
        while i < self.labels.len() {
            let which = self.labels[i].ex;
            let mut most: f32 = 0.0;
            let mut at: Option<usize> = None;
            while i < self.labels.len() && self.labels[i].ex == which {
                let l = self.labels[i];
                i += 1;
                // the fact's own mentions are free but already its answers,
                // not ones to keep
                if l.kind != crate::pocket_fit::Kind::None || (l.ex as usize) < own {
                    continue;
                }
                let mut sum: f32 = 0.0;
                for x in &self.taken {
                    if x.key == Key::Subject {
                        let row = &self.rows[(i - 1) * n * d + x.slot * d..][..d];
                        sum += self.act(x.slot, x.neuron, row, family).max(0.0);
                    }
                }
                if sum > most {
                    most = sum;
                    at = Some(l.row as usize);
                }
            }
            let Some(row) = at else {
                continue;
            };
            let ex = self.pick_read(which as usize).expect("a read example").ex;
            if ex.ids.len() > ex.start as usize + 1 {
                self.keeps.push(Keep {
                    ex: Owned::from(&ex),
                    row,
                });
            }
        }
        eprintln!(
            "slide pocket: {} other answers name the fact's subject where its neurons fire; they are to stay as they were",
            self.keeps.len()
        );
    }
}

/// Whether layer l may hold a `key` neuron: a fifth to seven eighths in; a
/// subject's to five eighths, where facts sit.
fn legacy_candidate(l: usize, layers: usize, key: Key) -> bool {
    let last = if key == Key::Subject {
        layers * 5 / 8
    } else {
        layers * 7 / 8
    };
    l >= layers / 5 && l <= last
}

#[cfg(test)]
mod tests {
    use super::*;


    struct NoHost;

    impl PocketHost for NoHost {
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

    #[derive(Default)]
    struct LessonFake {
        spans: Vec<crate::train_mode::Span>,
        normed: Vec<u16>,
        push: Vec<f32>,
        delta: Vec<f32>,
        probe: crate::pocket_locate::Probe,
        passes: usize,
    }

    impl crate::pocket_pack::PackedTrainer for LessonFake {
        type Error = ();

        fn packs(&self) -> bool {
            true
        }

        fn span_count(&self) -> usize {
            self.spans.len()
        }

        fn pack(&self) -> usize {
            64
        }

        fn pass(
            &mut self,
            _seqs: &[crate::train_mode::Seq<'_>],
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
            out: &mut [crate::train_mode::Result],
        ) -> Result<(), ()> {
            self.passes += 1;
            for o in out {
                *o = crate::train_mode::Result::default();
            }
            Ok(())
        }
    }

    impl crate::trainer::Trainer for LessonFake {
        fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
            &self.normed[row..row + 1]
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
            8
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }

        fn pass_spans(&self) -> &[crate::train_mode::Span] {
            &self.spans
        }

        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            _ex: &Example<'_>,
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
            &mut self.delta
        }

        fn push(&self) -> &[f32] {
            &self.push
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
            &self.normed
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

    impl crate::pocket_values::ValueTrainer for LessonFake {
        fn push_at(&self, _i: usize, _key: usize, _layer: usize) -> &[f32] {
            &self.push
        }

        fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
            &mut self.delta
        }

        fn gate_at(&self, _layer: usize, _row: usize) -> f32 {
            0.0
        }

        fn set_from(&mut self, _from: &[u32]) {}
    }

    impl LessonTrainer for LessonFake {
        fn count(&self) -> crate::pocket_clock::Count {
            crate::pocket_clock::Count {
                passes: self.passes,
                rows: 0,
            }
        }
    }

    /// The dispatcher routes one read step and stops at done.
    #[test]
    fn a_lesson_step_dispatches_by_phase() {
        let ids = [0u32, 1, 2, 3];
        let ex = Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            ..Example::default()
        };
        let mut p = Buffers::new(1, 1, 1);
        p.moe.push(0);
        p.layers = 1;
        p.answered.push(Owned::from(&ex));
        p.split = [1, 0, 0];
        p.phase = Phase::Read;
        let mut t = LessonFake {
            spans: vec![crate::train_mode::Span::default()],
            normed: vec![0x3f80; 8],
            push: vec![1.0],
            delta: vec![0.0],
            ..LessonFake::default()
        };
        let mut host = NoHost;
        assert!(!p
            .step(&mut t, &mut host, &crate::families::NEMOTRON_H)
            .expect("a step"));
        assert_eq!(t.passes, 1);
        assert_eq!(p.phase, Phase::Read);
        p.phase = Phase::Done;
        assert!(p
            .step(&mut t, &mut host, &crate::families::NEMOTRON_H)
            .expect("done"));
    }

    /// Upstream: `pocket_key_test.zig:8  test "a fact keys as many neurons on
    /// its subject as the share of its questions that name it, at least
    /// half, else none"`.
    #[test]
    fn a_fact_keys_by_the_share_of_questions_naming_its_subject() {
        let ids = [1u32, 2, 7, 3, 4, 5];
        let named = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            ..Example::default()
        };
        let plain = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            ..Example::default()
        };
        let mut p = Buffers::new(1, 64, 1);
        assert_eq!(p.pick_split(&[&[named, plain], &[]], &[]), [5, 5, 0]);
        assert_eq!(p.pick_split(&[&[named, named], &[named]], &[]), [0, 10, 0]);
        assert_eq!(p.pick_split(&[&[named, named, plain]], &[]), [3, 7, 0]);
        assert_eq!(p.pick_split(&[&[named, plain, plain]], &[]), [10, 0, 0]);
        assert_eq!(p.pick_split(&[&[]], &[]), [10, 0, 0]);
        // answers whose value comes after row 4: none there unless asked,
        // then four, the rest shared as before
        let valued = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            value: 4,
            ..Example::default()
        };
        assert_eq!(
            p.pick_split(&[&[valued, valued]], &[valued, valued]),
            [0, 10, 0]
        );
        p.valuing = true;
        assert_eq!(
            p.pick_split(&[&[valued, valued]], &[valued, valued]),
            [0, 6, 4]
        );
        p.mode = Mode::Subject;
        assert_eq!(p.pick_split(&[&[named, plain, plain]], &[]), [0, 10, 0]);
        p.mode = Mode::Reply;
        assert_eq!(p.pick_split(&[&[named, named]], &[]), [10, 0, 0]);
    }

    /// A read row is keyed by its own key, else steady or other.
    #[test]
    fn the_read_kinds_follow_the_key() {
        let l = Label {
            kind: crate::pocket_fit::Kind::Held,
            key: Some(Key::Subject),
            ex: 0,
            row: 0,
        };
        assert_eq!(kind_for(l, Key::Subject), crate::pocket_fit::Kind::Held);
        assert_eq!(kind_for(l, Key::Reply), crate::pocket_fit::Kind::Other);
        let st = Label {
            kind: crate::pocket_fit::Kind::Steady,
            key: None,
            ex: 0,
            row: 0,
        };
        assert_eq!(kind_for(st, Key::Reply), crate::pocket_fit::Kind::Steady);
        // Upstream: `pocket_key_test.zig:30`'s other cases
        let fact = Label {
            kind: crate::pocket_fit::Kind::Fact,
            key: Some(Key::Subject),
            ex: 0,
            row: 2,
        };
        assert_eq!(kind_for(fact, Key::Subject), crate::pocket_fit::Kind::Fact);
        assert_eq!(kind_for(fact, Key::Reply), crate::pocket_fit::Kind::Other);
        let held = Label {
            kind: crate::pocket_fit::Kind::Held,
            key: Some(Key::Reply),
            ex: 3,
            row: 7,
        };
        assert_eq!(kind_for(held, Key::Reply), crate::pocket_fit::Kind::Held);
        let steady = Label {
            kind: crate::pocket_fit::Kind::Steady,
            key: Some(Key::Reply),
            ex: 1,
            row: 9,
        };
        assert_eq!(kind_for(steady, Key::Subject), crate::pocket_fit::Kind::Steady);
        let none = Label {
            kind: crate::pocket_fit::Kind::None,
            key: Some(Key::Subject),
            ex: 1,
            row: 4,
        };
        assert_eq!(kind_for(none, Key::Subject), crate::pocket_fit::Kind::None);
        assert_eq!(kind_for(none, Key::Reply), crate::pocket_fit::Kind::Other);
        let other = Label {
            kind: crate::pocket_fit::Kind::Other,
            key: None,
            ex: 1,
            row: 5,
        };
        assert_eq!(kind_for(other, Key::Subject), crate::pocket_fit::Kind::Other);
    }

    /// Taking a neuron records it and its fit's fact rows.
    #[test]
    fn taking_a_neuron_records_it() {
        let mut b = Buffers::new(1, 2, 1);
        b.moe.push(3);
        b.lesson = 9;
        b.subjects.push(77);
        b.rows.push(0x3f80);
        b.take(
            0,
            Key::Subject,
            FitInput {
                u: &[0.5],
                f: crate::pocket_fit::Fit::default(),
                kinds: &[crate::pocket_fit::Kind::Fact],
                d: 1,
                family: &crate::families::NEMOTRON_H,
            },
        )
        .expect("taken");
        assert_eq!(b.used[0], 1);
        assert_eq!(b.taken[0].slot, 0);
        assert_eq!(b.taken[0].neuron, 0);
        assert_eq!(b.up_at(0, 0), [0.5]);
        assert_eq!(b.learned[0].lesson, 9);
        assert_eq!(b.learned[0].subject, 77);
        assert_eq!(b.learned[0].count, 1);
    }

    /// Other answers are kept where the subject neurons fire.
    #[test]
    fn keeps_are_found_where_subject_neurons_fire() {
        let ids = [0u32, 1, 2];
        let ex = Example {
            ids: &ids,
            start: 1,
            decide: 0,
            ..Example::default()
        };
        let mut b = Buffers::new(1, 1, 1);
        b.split = [0, 1, 0];
        b.taken.push(Taken {
            slot: 0,
            neuron: 0,
            key: Key::Subject,
        });
        b.up[0] = 1.0;
        b.rows.push(0x3f80);
        b.answered.push(Owned::from(&ex));
        b.steady.push(vec![Owned::from(&ex)]);
        b.labels.push(Label {
            kind: crate::pocket_fit::Kind::None,
            key: None,
            ex: 1,
            row: 1,
        });
        b.find_keeps(1, &crate::families::NEMOTRON_H);
        b.log_sources(1, b.labels.len(), &[crate::pocket_fit::Kind::Fact, crate::pocket_fit::Kind::None]);
        assert_eq!(b.keeps.len(), 1);
        assert_eq!(b.keeps[0].row, 1);
        assert_eq!(b.keeps[0].ex.ids, ids);
    }

    /// The progress and placement follow the phases.
    #[test]
    fn the_progress_and_placement_follow_the_phases() {
        let mut b = Buffers::new(1, 2, 1);
        b.moe.push(4);
        b.taken.push(Taken {
            slot: 0,
            neuron: 1,
            key: Key::Subject,
        });
        let mut out = [Placed {
            layer: 0,
            neuron: 0,
            key: Key::Reply,
        }; 2];
        assert_eq!(
            b.placed(&mut out),
            [Placed {
                layer: 4,
                neuron: 1,
                key: Key::Subject
            }]
        );
        assert!(b.empty());
        b.used[0] = 1;
        assert!(!b.empty());
        b.held.push(Owned::default());
        b.back = 1;
        assert!(b.recalled());
        b.phase = Phase::Read;
        b.at = 2;
        b.answered.push(Owned::default());
        assert_eq!(b.progress().of, b.reads());
        b.phase = Phase::Values;
        b.values.round = 3;
        b.values.running = 0.5;
        assert_eq!(
            b.progress(),
            Progress {
                phase: Phase::Values,
                at: 3,
                of: 0,
                loss: 0.5
            }
        );
        b.more();
        assert_eq!(b.phase, Phase::Values);
        assert_eq!(b.progress().at, 0);
    }

    /// The read examples come in the lesson's order across the four lists.
    #[test]
    fn the_read_examples_follow_the_lessons_order() {
        let ids = [1u32, 2, 3];
        let ex = Example {
            ids: &ids,
            start: 2,
            decide: 1,
            ..Example::default()
        };
        let mut b = Buffers::new(2, 3, 1);
        b.answered.push(Owned::from(&ex));
        b.prompts.push(Owned::from(&ex));
        b.held.push(Owned::from(&ex));
        b.steady.push(vec![Owned::from(&ex)]);
        b.steady.push(vec![]);
        b.steady.push(vec![Owned::from(&ex)]);
        let kinds: Vec<Kind> = (0..5)
            .map(|i| b.pick_read(i).expect("a read").kind)
            .collect();
        assert_eq!(
            kinds,
            [
                Kind::Fact,
                Kind::Fact,
                Kind::Held,
                Kind::Steady,
                Kind::Steady
            ]
        );
        assert_eq!(b.pick_read(0).unwrap().ex.ids, ids);
        assert!(b.pick_read(5).is_none());
    }

    /// Upstream has no walk for these helpers; this one pins each key's row
    /// and the absent cases.
    #[test]
    fn the_key_rows_follow_the_example() {
        let ids = [0u32; 20];
        let ex = Example {
            ids: &ids,
            start: 10,
            decide: 8,
            subject: 4,
            value: 12,
            ..Example::default()
        };
        assert_eq!(subject_row(&ex), Some(4));
        assert_eq!(value_row(&ex), Some(12));
        assert_eq!(key_row(&ex, Key::Reply), Some(8));
        assert_eq!(key_row(&ex, Key::Subject), Some(4));
        assert_eq!(key_row(&ex, Key::Value), Some(12));
        let none = Example {
            ids: &ids,
            start: 2,
            decide: 1,
            ..Example::default()
        };
        assert_eq!(subject_row(&none), None);
        assert_eq!(value_row(&none), None);
        assert_eq!(key_row(&none, Key::Subject), None);
        let learned = Learned {
            slot: 1,
            neuron: 2,
            key: Key::Subject,
            start: 3,
            count: 4,
            subject: 5,
            lesson: 6,
        };
        assert_eq!(learned.key, Key::Subject);
        assert_eq!(Mode::Both, Mode::Both);
        let mut rows = [0f32; 4 * 3 * 2];
        for (i, v) in rows.iter_mut().enumerate() {
            *v = i as f32;
        }
        neuron(&mut rows, 3, 1, 2, 2).copy_from_slice(&[7.0, 8.0]);
        assert_eq!(rows[(3 + 2) * 2..][..2], [7.0, 8.0]);
        assert_eq!(rows[(3 + 1) * 2..][..2], [8.0, 9.0]);
        let mut buffers = Buffers::new(2, 3, 2);
        buffers.up_row(1);
        assert_eq!(buffers.up_row(1).len(), 6);
        assert_eq!(buffers.down_row(0).len(), 6);
        assert_eq!(buffers.gate_row(1).len(), 6);
        assert_eq!(buffers.used, [0, 0]);
        assert!(buffers.taken.is_empty());
        let taken = Taken {
            slot: 0,
            neuron: 1,
            key: Key::Reply,
        };
        buffers.taken.push(taken);
        assert_eq!(buffers.taken[0].key, Key::Reply);

        #[derive(Default)]
        struct Recorder {
            calls: Vec<(u32, Vec<f32>, Vec<f32>, usize)>,
        }
        impl PocketHost for Recorder {
            type Error = ();
            fn pocket(
                &mut self,
                layer: u32,
                up: &[f32],
                down: &[f32],
                used: usize,
            ) -> Result<(), ()> {
                self.calls.push((layer, up.to_vec(), down.to_vec(), used));
                Ok(())
            }
            fn pocket_swiglu(
                &mut self,
                layer: u32,
                gate: &[f32],
                up: &[f32],
                down: &[f32],
                used: usize,
            ) -> Result<(), ()> {
                assert_eq!(gate.len(), up.len());
                self.calls.push((layer, up.to_vec(), down.to_vec(), used));
                Ok(())
            }
        }
        let mut buffers = Buffers::new(2, 3, 1);
        buffers.up[..6].fill(8.0);
        buffers.used[0] = 2;
        let mut host = Recorder::default();
        buffers
            .upload(&mut host, 7, 0, false, 16.0)
            .expect("uploaded");
        assert_eq!(host.calls[0].0, 7);
        assert_eq!(host.calls[0].1, [8.0; 6]);
        assert_eq!(host.calls[0].3, 2);
        buffers
            .upload(&mut host, 8, 0, true, 16.0)
            .expect("uploaded");
        assert_eq!(host.calls[1].1, [0.5; 6]);
        assert_eq!(buffers.scratch[..6], [0.5; 6]);
    }
}
