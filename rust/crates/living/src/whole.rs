//! Whole-mode lessons: pocket neurons (default), a weight edit or a probe.
//!
//! Partial port of `zig/src/living/whole.zig` (322 lines): the method the
//! environment picks and the pocket's heal path. The rest of the lesson
//! flow follows with the `Learner` state.

use std::fmt;

use crate::family::Family;
use crate::host::Host;
use crate::learner::Learner;
use crate::pocket::PocketHost;
use crate::pocket_forget as forgetting;
use crate::pocket_load::LoadError;
use crate::pocket_mark::RestoreError;
use crate::trainer::Trainer;

/// How a whole lesson changes the model.
///
/// Upstream: `whole.zig:9  pub const Method`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    #[default]
    Pocket,
    Edit,
    Probe,
}

/// The method the environment picks for whole lessons (`TF_SLIDE_PROBE`,
/// `TF_SLIDE_EDIT`).
///
/// Upstream: `whole.zig:12  pub fn method`.
pub fn method() -> Method {
    if std::env::var_os("TF_SLIDE_PROBE").is_some() {
        return Method::Probe;
    }
    if std::env::var_os("TF_SLIDE_EDIT").is_some() {
        return Method::Edit;
    }
    Method::Pocket
}

/// Why healing failed.
///
/// Upstream: `whole.zig`'s error set.
#[derive(Debug)]
pub enum HealError<E> {
    /// The last save wrote different values.
    SavedDifferently,
    /// The last save's outcome is unknown.
    SaveUncertain,
    /// The pocket load's refusal.
    Load(LoadError<E>),
    /// The checkpoint restore's refusal.
    Restore(RestoreError<E>),
    /// The delete's put-back refused.
    Forget(forgetting::ForgetError<E>),
}

impl<E: fmt::Display> fmt::Display for HealError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HealError::SavedDifferently => f.write_str("pocket saved differently"),
            HealError::SaveUncertain => f.write_str("pocket save uncertain"),
            HealError::Load(e) => write!(f, "{e}"),
            HealError::Restore(e) => write!(f, "{e}"),
            HealError::Forget(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for HealError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HealError::Load(e) => Some(e),
            HealError::Restore(e) => Some(e),
            HealError::Forget(e) => Some(e),
            HealError::SavedDifferently | HealError::SaveUncertain => None,
        }
    }
}

/// The earlier lessons' questions a new lesson stays silent on, but those of
/// facts a newer one replaced.
///
/// Upstream: `whole.zig:127  fn liveReplay`. The lists are filled in place.
fn live_replay<T: Trainer>(l: &mut Learner<T>) {
    l.live.clear();
    l.live_of.clear();
    let gone = l.pockets.retired_lessons.clone();
    for (ex, of) in l.replay.iter().zip(&l.replay_of) {
        if !gone.contains(of) {
            l.live.push(ex.clone());
            l.live_of.push(*of);
        }
    }
}

/// Why a lesson cannot continue.
///
/// Upstream: `whole.zig`'s `error.NothingToContinue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoreError {
    NothingToContinue,
}

impl fmt::Display for MoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("nothing to continue")
    }
}

impl std::error::Error for MoreError {}

/// A further round of the open lesson: more of its neurons' outputs (an edit
/// is solved once, so it only reports).
///
/// Upstream: `whole.zig:145  pub fn more`.
///
/// # Errors
/// Nothing is open.
pub fn more<T: Trainer>(l: &mut Learner<T>) -> Result<(), MoreError> {
    match l.method {
        Method::Pocket => {
            if !l.pocketed {
                return Err(MoreError::NothingToContinue);
            }
            l.pockets.more();
            l.phase = crate::learner::Phase::Pocket;
        }
        _ => {
            if !l.opened {
                return Err(MoreError::NothingToContinue);
            }
            l.phase = crate::learner::Phase::Again;
        }
    }
    Ok(())
}

/// The open pocket lesson taken back: its neurons zero and free; false when
/// the open lesson is not a pocket's.
///
/// Upstream: `whole.zig:190  pub fn undo`.
///
/// # Errors
/// The host's refusal.
pub fn undo<T, H>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<bool, RestoreError<<H as PocketHost>::Error>>
where
    T: Trainer,
    H: PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    if l.method != Method::Pocket {
        return Ok(false);
    }
    if l.pocketed {
        l.pockets.undo(host, family)?;
    }
    l.pocketed = false;
    l.kept_rounds = 0;
    Ok(true)
}

/// The open lesson's neurons started: the stay lists, the pocket's lesson
/// fields, then its begin.
///
/// Upstream: `whole.zig:149  fn startPocket`.
///
/// # Errors
/// The pocket load's refusal.
pub fn start_pocket<T: Trainer, H: Host<Trainer = T>>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<(), LoadError<<H as PocketHost>::Error>> {
    live_replay(l);
    l.stay[0] = l.owned.keep.clone();
    l.stay[1] = l.owned.near.clone();
    l.stay[2] = l.live.clone();
    l.stay[3] = l.owned.unasked.clone();
    l.stay[4] = l.extra.clone();
    l.pockets.lesson = l.last_lesson;
    l.pockets.against = l.owned.against.clone();
    l.pockets.reuse_deleted = l.owned.reuse_deleted;
    l.pockets.replay_lessons = l.live_of.clone();
    let answers: Vec<crate::lesson_examples::Example<'_>> =
        l.answers.iter().map(crate::lesson_examples::Owned::as_example).collect();
    let prompts: Vec<crate::lesson_examples::Example<'_>> =
        l.owned.asked.iter().map(crate::lesson_examples::Owned::as_example).collect();
    let held: Vec<crate::lesson_examples::Example<'_>> =
        l.owned.held.iter().map(crate::lesson_examples::Owned::as_example).collect();
    let stays: Vec<Vec<crate::lesson_examples::Example<'_>>> = l
        .stay
        .iter()
        .map(|xs| xs.iter().map(crate::lesson_examples::Owned::as_example).collect())
        .collect();
    let steady: Vec<&[crate::lesson_examples::Example<'_>]> =
        stays.iter().map(|v| v.as_slice()).collect();
    l.pockets.begin(
        host,
        family,
        crate::pocket::Lesson {
            answered: &answers,
            prompts: &prompts,
            held: &held,
            steady: &steady,
            causal: true,
        },
    )?;
    l.pocketed = true;
    l.edited = false;
    l.phase = crate::learner::Phase::Pocket;
    Ok(())
}

/// One unit of the edit; at its end, whether the held questions come back
/// (a lesson that does not is never kept).
///
/// Upstream: `whole.zig:285  pub fn editOnce`.
///
/// # Errors
/// The trainer's refusal.
pub fn edit_once<T: Trainer>(l: &mut Learner<T>, t: &mut T) -> Result<crate::learner::Step, T::Error> {
    let mut acting = l.kept_lessons(t);
    acting.set(t.sites_first() / crate::learn_shape::BLOCK);
    let done = l.edits.step(t, acting)?;
    if !done {
        return Ok(crate::learner::Step {
            done: false,
            changed: true,
            ..Default::default()
        });
    }
    l.phase = crate::learner::Phase::Idle;
    l.edited = l.recalled(t, true)?;
    l.kept_rounds = l.edited as u32;
    Ok(crate::learner::Step {
        done: true,
        changed: true,
        report: Some(crate::learner::Report::Learned {
            recalled: l.edited,
            steps: 1,
            loss: l.edits.last_loss,
            candidate: false,
        }),
        stale: false,
    })
}

/// The probe's unit; at its end nothing was learned, only measured.
///
/// Upstream: `whole.zig:172  pub fn probeOnce`.
///
/// # Errors
/// The trainer's refusal.
pub fn probe_once<T: Trainer>(l: &mut Learner<T>, t: &mut T) -> Result<crate::learner::Step, T::Error> {
    let acting = l.kept_lessons(t);
    let done = l.probe.step(t, acting)?;
    if !done {
        return Ok(crate::learner::Step {
            done: false,
            ..Default::default()
        });
    }
    l.phase = crate::learner::Phase::Idle;
    Ok(crate::learner::Step {
        done: true,
        report: Some(crate::learner::Report::Failed(
            "a probe: nothing was learned".to_string(),
        )),
        ..Default::default()
    })
}

/// The server owns the verdict; unsupported hosts and comparison placement
/// never stage a removal.
///
/// Upstream: `whole.zig:315  pub fn shrink`.
///
/// # Errors
/// A shrink step out of order, or the host's refusal.
pub fn shrink<T: Trainer, H: Host<Trainer = T>>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<crate::learner::Step, <H as PocketHost>::Error>
where
    <H as PocketHost>::Error: From<crate::pocket_shrink::Error>,
{
    let mut staged = false;
    if l.pocketed && l.trainer.is_some() {
        let mut shrink = std::mem::take(&mut l.pockets.shrink);
        let mut learned = std::mem::take(&mut l.pockets.learned);
        let layers: Vec<u32> = l.pockets.moe.iter().map(|x| *x as u32).collect();
        let before = l.pockets.learned_before;
        let enabled = l.pockets.locate.enabled;
        let action = match l.lesson.shrink {
            crate::lesson_examples::Shrink::None => crate::pocket_shrink::Action::None,
            crate::lesson_examples::Shrink::Next => crate::pocket_shrink::Action::Next,
            crate::lesson_examples::Shrink::Keep => crate::pocket_shrink::Action::Keep,
            crate::lesson_examples::Shrink::Restore => crate::pocket_shrink::Action::Restore,
        };
        let result = shrink.act(
            &mut l.pockets,
            &mut learned,
            before,
            &layers,
            enabled,
            action,
            host,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        );
        l.pockets.shrink = shrink;
        l.pockets.learned = learned;
        staged = result?;
    }
    let changed = l.pocketed
        && l.pockets.locate.enabled
        && (staged || l.lesson.shrink == crate::lesson_examples::Shrink::Restore);
    Ok(crate::learner::Step {
        done: true,
        changed,
        report: Some(crate::learner::Report::Learned {
            recalled: l.edited,
            steps: 0,
            loss: 0.0,
            candidate: staged,
        }),
        stale: false,
    })
}

/// One unit of the pocket's lesson; at its end, whether its held-out answers
/// come back with its neurons in the forward.
///
/// Upstream: `whole.zig:162  pub fn pocketOnce`.
///
/// # Errors
/// The lesson step's refusal.
pub fn pocket_once<T, H>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<crate::learner::Step, crate::pocket::StepError<<T as crate::pocket_pack::PackedTrainer>::Error>>
where
    T: crate::pocket::LessonTrainer,
    H: Host<Trainer = T>
        + PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    let done = {
        let t = l.trainer.as_mut().expect("the trainer is ready");
        l.pockets.step(t, host, family)?
    };
    if !done {
        return Ok(crate::learner::Step {
            done: false,
            changed: true,
            ..Default::default()
        });
    }
    l.phase = crate::learner::Phase::Idle;
    l.edited = l.pockets.recalled();
    // the server keeps it or takes it back by what the model says when asked
    l.kept_rounds += 1;
    Ok(crate::learner::Step {
        done: true,
        changed: true,
        report: Some(crate::learner::Report::Learned {
            recalled: l.edited,
            steps: 1,
            loss: 0.0,
            candidate: false,
        }),
        stale: false,
    })
}

/// Why a retire failed.
///
/// Upstream: `whole.zig:197  retire`'s error set.
#[derive(Debug)]
pub enum RetireError<E> {
    /// The pocket load's refusal.
    Load(LoadError<E>),
    /// The delete's refusal.
    Forget(forgetting::ForgetError<E>),
}

impl<E: fmt::Display> fmt::Display for RetireError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RetireError::Load(e) => write!(f, "{e}"),
            RetireError::Forget(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for RetireError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RetireError::Load(e) => Some(e),
            RetireError::Forget(e) => Some(e),
        }
    }
}

/// A replaced fact's neurons zeroed or put back, or a deleted one's; the
/// next save writes them. None when the lesson is not a pocket's.
///
/// Upstream: `whole.zig:197  pub fn retire`.
///
/// # Errors
/// The pocket load's or the delete's refusal.
pub fn retire<T: Trainer, H: Host<Trainer = T>>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
    lesson: &crate::lesson_examples::OwnedLesson,
) -> Result<Option<crate::learner::Step>, RetireError<<H as PocketHost>::Error>>
where
    <H as PocketHost>::Error: fmt::Display,
{
    if l.method != Method::Pocket {
        return Ok(None);
    }
    if !lesson.forget.is_empty() || lesson.unforget {
        let n = if lesson.unforget {
            forgetting::unforget(&mut l.pockets, host, family).map_err(RetireError::Forget)?
        } else {
            forgetting::forget(&mut l.pockets, host, family, &lesson.forget)
                .map_err(RetireError::Forget)?
        };
        return Ok(Some(crate::learner::Step {
            done: true,
            changed: n > 0,
            report: Some(crate::learner::Report::Learned {
                recalled: n > 0,
                steps: n as u32,
                loss: 0.0,
                candidate: false,
            }),
            stale: false,
        }));
    }
    if lesson.unretire {
        l.pockets.unretire(host, family).map_err(RetireError::Load)?;
    } else {
        l.pockets.retire(host, family, &lesson.retire).map_err(RetireError::Load)?;
    }
    Ok(Some(crate::learner::Step {
        done: true,
        changed: true,
        ..Default::default()
    }))
}

/// Why a whole save failed.
///
/// Upstream: `whole.zig:231  save`'s error set.
#[derive(Debug)]
pub enum WholeSaveError<E> {
    /// The pocket's restore first.
    Restore(RestoreError<E>),
    /// The pocket save.
    Save(crate::pocket_save::SaveError<E>),
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for WholeSaveError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WholeSaveError::Restore(e) => write!(f, "{e}"),
            WholeSaveError::Save(e) => write!(f, "{e}"),
            WholeSaveError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for WholeSaveError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WholeSaveError::Restore(e) => Some(e),
            WholeSaveError::Save(e) => Some(e),
            WholeSaveError::Trainer(e) => Some(e),
        }
    }
}

/// The pocket into the shards (an unrecalled lesson out first), held-out
/// answers asked again; false if not a pocket.
///
/// Upstream: `whole.zig:231  pub fn save`.
///
/// # Errors
/// The pocket's restore or save, or the trainer's refusal.
pub fn save<T, H>(
    l: &mut Learner<T>,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<bool, WholeSaveError<<H as PocketHost>::Error>>
where
    T: Trainer,
    H: Host<Trainer = T> + PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    if l.method != Method::Pocket {
        return Ok(false);
    }
    if l.pocketed && l.kept_rounds == 0 {
        l.pockets
            .undo(host, family)
            .map_err(WholeSaveError::Restore)?;
        l.pocketed = false;
    }
    // a pocket a delete emptied still writes: the shards hold the deleted
    // fact until it does
    let forgot = forgetting::pending(&l.pockets);
    if l.pockets.empty() && !forgot && !l.pockets.save_pending {
        return Ok(true);
    }
    let bytes = l
        .pockets
        .save(host, family)
        .map_err(WholeSaveError::Save)?;
    forgetting::settle(&mut l.pockets);
    if forgot {
        eprintln!("slide pocket: the learned neurons are in the model's shards ({bytes} bytes), a deleted fact's at zero");
        return Ok(true);
    }
    let held = l.owned.held.clone();
    let back = l.recalls(t, &held, false).map_err(WholeSaveError::Trainer)?;
    eprintln!(
        "slide pocket: the learned neurons are in the model's shards ({bytes} bytes); the last fact's held-out answers {} with them as written",
        if back {
            "come back"
        } else {
            "do not all come back"
        }
    );
    Ok(true)
}

/// Why settling failed.
///
/// Upstream: `whole.zig:261  settle`'s error set.
#[derive(Debug)]
pub enum SettleError<E> {
    /// The pocket's restore.
    Restore(RestoreError<E>),
    /// The edit's fold.
    Fold(FoldError<E>),
}

impl<E: fmt::Display> fmt::Display for SettleError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SettleError::Restore(e) => write!(f, "{e}"),
            SettleError::Fold(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SettleError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SettleError::Restore(e) => Some(e),
            SettleError::Fold(e) => Some(e),
        }
    }
}

/// When the next lesson begins: a kept edit folded into the codes, a pocket
/// lesson that never came back taken out.
///
/// Upstream: `whole.zig:261  pub fn settle`.
///
/// # Errors
/// The pocket's restore, the edit's fold, or the trainer's refusal.
pub fn settle<T, H>(
    l: &mut Learner<T>,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<(), SettleError<<H as PocketHost>::Error>>
where
    T: Trainer,
    H: Host<Trainer = T> + PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    if l.method == Method::Pocket {
        if l.pocketed && l.kept_rounds == 0 {
            l.pockets
                .undo(host, family)
                .map_err(SettleError::Restore)?;
        }
        l.pocketed = false;
        return Ok(());
    }
    fold_open(l, t, host).map_err(SettleError::Fold)
}

/// Why folding an edit open failed.
///
/// Upstream: `whole.zig:297  foldOpen`'s error set.
#[derive(Debug)]
pub enum FoldError<E> {
    /// The round's refusal.
    Round(crate::pocket_round::RoundError<E>),
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for FoldError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FoldError::Round(e) => write!(f, "{e}"),
            FoldError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for FoldError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FoldError::Round(e) => Some(e),
            FoldError::Trainer(e) => Some(e),
        }
    }
}

/// A kept edit into the model's 4-bit codes, live and in its shards, keys
/// kept for later edits; then its block closes.
///
/// Upstream: `whole.zig:297  pub fn foldOpen`.
///
/// # Errors
/// The fold's round, or the trainer's refusal.
pub fn fold_open<T, H>(
    l: &mut Learner<T>,
    t: &mut T,
    host: &mut H,
) -> Result<(), FoldError<<H as PocketHost>::Error>>
where
    T: Trainer,
    H: Host<Trainer = T> + PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    if !(l.opened && l.kept_rounds > 0) || l.method != Method::Edit {
        return Ok(());
    }
    l.edits.settle();
    l.edits.fold(t, host).map_err(FoldError::Trainer)?;
    t.sites_close();
    t.attach();
    l.opened = false;
    l.can_undo = false;
    let held = l.owned.held.clone();
    let back = l.recalls(t, &held, false).map_err(FoldError::Trainer)?;
    eprintln!(
        "slide: the edit is in the model's own codes, live and in its shards; its held questions {} with no block",
        if back { "come back" } else { "do not come back" }
    );
    Ok(())
}

/// Why starting an edit failed.
///
/// Upstream: `whole.zig`'s `error.NoSubjectInQuestions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditError {
    NoSubjectInQuestions,
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no subject in questions")
    }
}

impl std::error::Error for EditError {}

/// Why a reroute failed.
///
/// Upstream: `whole.zig:181  reroute`'s error set.
#[derive(Debug)]
pub enum RerouteError<E> {
    /// The pocket's undo.
    Restore(RestoreError<E>),
    /// The pocket's load.
    Load(LoadError<E>),
    /// The edit's start.
    Edit(EditError),
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for RerouteError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RerouteError::Restore(e) => write!(f, "{e}"),
            RerouteError::Load(e) => write!(f, "{e}"),
            RerouteError::Edit(e) => write!(f, "{e}"),
            RerouteError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for RerouteError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RerouteError::Restore(e) => Some(e),
            RerouteError::Load(e) => Some(e),
            RerouteError::Edit(e) => Some(e),
            RerouteError::Trainer(e) => Some(e),
        }
    }
}

/// A new block, zero everywhere, for an edit to be written into; its state as
/// now is what an undo comes back to.
///
/// Upstream: `whole.zig:284  fn openEmpty`.
pub fn open_empty<T: Trainer>(l: &mut Learner<T>, t: &mut T) -> Result<(), T::Error> {
    let c = l.choice.as_mut().expect("a choice");
    c.coef.fill(0.0);
    t.sites_open(&c.coef)?;
    l.opened = true;
    let first = t.sites_first();
    t.set_site_need(first / crate::learn_shape::BLOCK, 0.0);
    t.attach();
    t.sites_keep();
    l.can_undo = true;
    Ok(())
}

/// The edit begun from the lesson's examples and what it keeps.
fn start_edit<T: Trainer>(l: &mut Learner<T>) -> Result<(), EditError> {
    let stay_src: [Vec<crate::lesson_examples::Owned>; 5] = [
        l.lesson.keep.clone(),
        l.lesson.near.clone(),
        l.replay.clone(),
        l.lesson.unasked.clone(),
        l.extra.clone(),
    ];
    let stay_views: Vec<Vec<crate::lesson_examples::Example<'_>>> = stay_src
        .iter()
        .map(|xs| xs.iter().map(crate::lesson_examples::Owned::as_example).collect())
        .collect();
    let stay: Vec<&[crate::lesson_examples::Example<'_>]> =
        stay_views.iter().map(|v| v.as_slice()).collect();
    let train: Vec<crate::lesson_examples::Example<'_>> =
        l.lesson.train.iter().map(crate::lesson_examples::Owned::as_example).collect();
    let think: Vec<crate::lesson_examples::Example<'_>> =
        l.lesson.think.iter().map(crate::lesson_examples::Owned::as_example).collect();
    let held: Vec<crate::lesson_examples::Example<'_>> =
        l.lesson.held.iter().map(crate::lesson_examples::Owned::as_example).collect();
    let asked: Vec<crate::lesson_examples::Example<'_>> =
        l.lesson.asked.iter().map(crate::lesson_examples::Owned::as_example).collect();
    if !l.edits.begin(&[&train, &think], &[&held, &asked], &stay) {
        return Err(EditError::NoSubjectInQuestions);
    }
    l.edited = false;
    l.phase = crate::learner::Phase::Edit;
    Ok(())
}

/// An answer the checks found moved: the lesson again from its own copy,
/// that answer among what it keeps.
///
/// Upstream: `whole.zig:181  pub fn reroute`.
///
/// # Errors
/// The pocket's undo or load, the edit's start, or the trainer's refusal.
pub fn reroute<T, H>(
    l: &mut Learner<T>,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<crate::learner::Step, RerouteError<<H as PocketHost>::Error>>
where
    T: Trainer,
    H: Host<Trainer = T> + PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    for ex in &l.lesson.kept {
        l.extra.push(ex.clone());
    }
    // the reroute's request holds only the moved answer
    l.lesson = l.owned.clone();
    match l.method {
        Method::Pocket => {
            l.pockets
                .undo(host, family)
                .map_err(RerouteError::Restore)?;
            start_pocket(l, host, family).map_err(RerouteError::Load)?;
        }
        _ => {
            t.sites_restore();
            t.attach();
            start_edit(l).map_err(RerouteError::Edit)?;
        }
    }
    Ok(crate::learner::Step {
        done: false,
        ..Default::default()
    })
}

/// Why beginning a whole lesson failed.
///
/// Upstream: `whole.zig:101  begin`'s error set.
#[derive(Debug)]
pub enum WholeBeginError<E> {
    /// The pocket load's refusal.
    Load(LoadError<E>),
    /// The trainer's refusal.
    Trainer(E),
    /// The edit's start.
    Edit(EditError),
}

impl<E: fmt::Display> fmt::Display for WholeBeginError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WholeBeginError::Load(e) => write!(f, "{e}"),
            WholeBeginError::Trainer(e) => write!(f, "{e}"),
            WholeBeginError::Edit(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for WholeBeginError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WholeBeginError::Load(e) => Some(e),
            WholeBeginError::Trainer(e) => Some(e),
            WholeBeginError::Edit(e) => Some(e),
        }
    }
}

/// A new whole lesson begun, from a copy of its own.
///
/// Upstream: `whole.zig:101  pub fn begin`.
///
/// # Errors
/// The pocket's load, the trainer's refusal, or the edit's start.
pub fn begin<T, H>(
    l: &mut Learner<T>,
    lesson: &crate::lesson_examples::OwnedLesson,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<(), WholeBeginError<<H as PocketHost>::Error>>
where
    T: crate::pocket::LessonTrainer,
    H: Host<Trainer = T> + PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
{
    l.extra.clear();
    l.owned = lesson.clone();
    l.answers.clear();
    l.answers.extend_from_slice(&l.owned.train);
    l.answers.extend_from_slice(&l.owned.think);
    match l.method {
        Method::Probe => {
            let answers: Vec<crate::lesson_examples::Example<'_>> =
                l.answers.iter().map(crate::lesson_examples::Owned::as_example).collect();
            let held: Vec<crate::lesson_examples::Example<'_>> = l
                .owned
                .held
                .iter()
                .map(crate::lesson_examples::Owned::as_example)
                .collect();
            l.probe.begin(t, &answers, &held);
            l.phase = crate::learner::Phase::Probe;
        }
        Method::Pocket => start_pocket(l, host, family).map_err(WholeBeginError::Load)?,
        Method::Edit => {
            open_empty(l, t).map_err(WholeBeginError::Trainer)?;
            start_edit(l).map_err(WholeBeginError::Edit)?;
        }
    }
    Ok(())
}

/// Whether the device lacks a put-back the pocket holds: replies are
/// refused until [`heal`] lands it.
///
/// Upstream: `whole.zig:226  pub fn stale`.
pub fn stale<T: Trainer>(l: &Learner<T>) -> bool {
    l.method == Method::Pocket
        && (l.pockets.save_pending
            || l.pockets.saved_mismatch
            || l.pockets.retire_pending
            || l.pockets.restore_pending
            || forgetting::stale(&l.pockets))
}

/// An unresolved whole-checkpoint save refuses reopening.
///
/// Upstream: `whole.zig:209  pub fn heal`.
///
/// # Errors
/// An uncertain previous save, or the put-back's failure.
pub fn heal<T: Trainer, H: crate::pocket_forget::ForgetHost>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<(), HealError<<H as PocketHost>::Error>> {
    if l.method != Method::Pocket {
        return Ok(());
    }
    if l.pockets.saved_mismatch {
        return Err(HealError::SavedDifferently);
    }
    if l.pockets.save_pending {
        return Err(HealError::SaveUncertain);
    }
    heal_live(l, host, family)
}

/// Explicit save retries may reconcile disk uncertainty; device restoration
/// must still complete first.
///
/// Upstream: `whole.zig:217  pub fn healLive`.
///
/// # Errors
/// The put-back's failure.
pub fn heal_live<T: Trainer, H: crate::pocket_forget::ForgetHost>(
    l: &mut Learner<T>,
    host: &mut H,
    family: &Family,
) -> Result<(), HealError<<H as PocketHost>::Error>> {
    if l.method != Method::Pocket {
        return Ok(());
    }
    if l.pockets.retire_pending {
        l.pockets.unretire(host, family).map_err(HealError::Load)?;
    }
    if l.pockets.restore_pending {
        l.pockets.undo(host, family).map_err(HealError::Restore)?;
    }
    if !forgetting::stale(&l.pockets) {
        return Ok(());
    }
    forgetting::unforget(&mut l.pockets, host, family).map_err(HealError::Forget)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the default and the environment.
    #[test]
    fn the_method_follows_the_environment() {
        assert_eq!(Method::default(), Method::Pocket);
        // The process environment is shared with other tests, so only the
        // unset case is asserted here: the two variables are read in order.
        if std::env::var_os("TF_SLIDE_PROBE").is_none()
            && std::env::var_os("TF_SLIDE_EDIT").is_none()
        {
            assert_eq!(method(), Method::Pocket);
        }
    }

    /// The stale flags gate a lesson, and heal refuses an uncertain save.
    #[test]
    fn stale_and_heal_read_the_pocket_flags() {
        struct Never {
            probe: crate::pocket_locate::Probe,
        }
        impl crate::pocket_pack::PackedTrainer for Never {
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
                _: &[crate::train_mode::Seq<'_>],
                _: crate::train_mode::Mode,
                _: crate::lesson_route::Turn,
                _: &mut [crate::train_mode::Result],
            ) -> Result<(), ()> {
                Ok(())
            }
        }
        impl Trainer for Never {
            fn normed(&mut self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn pass_spans(&self) -> &[crate::train_mode::Span] {
                &[]
            }
            fn prefixes_most(&self) -> usize {
                0
            }
            fn prefix_slots(&mut self, _: u32) -> Result<(), ()> {
                Ok(())
            }
            fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
                &mut self.probe
            }
            fn causal_logit(
                &mut self,
                _: &crate::lesson_examples::Example<'_>,
                _: Option<usize>,
                _: usize,
            ) -> Result<f32, ()> {
                Ok(0.0)
            }
            fn config(&self) -> crate::trainer::Config {
                crate::trainer::Config::default()
            }
            fn set_nudge(&mut self, _: crate::train_mode::Nudge) {}
            fn delta(&mut self) -> &mut [f32] {
                &mut []
            }
            fn push(&self) -> &[f32] {
                &[]
            }
            fn step(
                &mut self,
                _: &[u32],
                _: u32,
                _: crate::train_mode::Mode,
                _: crate::lesson_route::Turn,
            ) -> Result<crate::train_mode::Result, ()> {
                Ok(crate::train_mode::Result::default())
            }
            fn residual(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn key(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn sites_first(&self) -> usize {
                0
            }
            fn sites_cap(&self) -> usize {
                0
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

            fn set_site_need(&mut self, _block: usize, _value: f32) {}
            fn sites_close(&mut self) {}
            fn tap_rows(
                &mut self,
                _: &[u32],
                _: usize,
                _: &[u32],
                _: &[usize],
                _: &mut [u16],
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
        let mut l: Learner<Never> = Learner::new();
        assert!(!stale(&l));
        l.pockets.save_pending = true;
        assert!(stale(&l));
        struct H;
        impl crate::pocket::PocketHost for H {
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
        impl crate::pocket_load::PocketLoadHost for H {
            type Error = ();
            fn layout(&self) -> crate::family::Layout {
                crate::family::Layout::default()
            }
            fn pocket_read(
                &mut self,
                _: usize,
                _: &mut [f32],
                _: &mut [f32],
            ) -> Result<usize, ()> {
                Ok(0)
            }
            fn pocket_read_swiglu(
                &mut self,
                _: usize,
                _: &mut [f32],
                _: &mut [f32],
                _: &mut [f32],
            ) -> Result<usize, ()> {
                Ok(0)
            }
        }
        let mut host = H;
        assert!(matches!(
            heal(&mut l, &mut host, &crate::families::QWEN4_EXP),
            Err(HealError::SaveUncertain)
        ));
        l.pockets.save_pending = false;
        l.pockets.saved_mismatch = true;
        assert!(matches!(
            heal(&mut l, &mut host, &crate::families::QWEN4_EXP),
            Err(HealError::SavedDifferently)
        ));
        l.pockets.saved_mismatch = false;
        heal_live(&mut l, &mut host, &crate::families::QWEN4_EXP).expect("nothing to heal");

        assert_eq!(more(&mut l), Err(MoreError::NothingToContinue));
        l.pocketed = true;
        more(&mut l).expect("an open pocket");
        assert_eq!(l.phase, crate::learner::Phase::Pocket);
        assert!(undo(&mut l, &mut host, &crate::families::QWEN4_EXP).expect("undone"));
        assert!(!l.pocketed);

        // the probe measures and reports nothing learned
        l.trainer = Some(Never {
            probe: crate::pocket_locate::Probe::default(),
        });
        let mut t = l.trainer.take().expect("the trainer is ready");
        let step = probe_once(&mut l, &mut t).expect("probed");
        assert!(step.done);
        assert!(matches!(step.report, Some(crate::learner::Report::Failed(_))));
        assert_eq!(l.phase, crate::learner::Phase::Idle);

        // no held answer comes back through a trainer that never recalls
        assert!(!l.recalls(&mut t, &[], false).expect("nothing held"));
        let ids = [1u32, 2, 3];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            ..Default::default()
        };
        assert!(!l
            .recalls(&mut t, &[crate::lesson_examples::Owned::from(&ex)], false)
            .expect("not recalled"));

        // an edit with no held answers finishes unrecalled
        let step = edit_once(&mut l, &mut t).expect("edit");
        assert!(step.done);
        assert!(!l.edited);
        assert_eq!(l.kept_rounds, 0);
        l.trainer = Some(t);
    }
}
