//! A lesson's examples, the lists they come in, how a round deals them, and
//! the copies a learner keeps of them.
//!
//! Port of `zig/src/living/lesson_examples.zig` (194 lines). The manual
//! own/disown copies become ordinary `Vec` ownership: an example's ids are
//! borrowed, so copies share them.

use tensorfold_core::wyhash::Wyhash;

/// The most steps a lesson runs by default.
///
/// Upstream: `lesson_examples.zig:4  pub const max_steps`.
pub const MAX_STEPS: u32 = 400;

/// One example: token ids, the answer from `start`; `decide`: the reply's
/// first row; `subject`, `value`: key rows (0: none).
///
/// Upstream: `lesson_examples.zig:7  pub const Example`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Example<'i> {
    pub ids: &'i [u32],
    pub start: u32,
    pub decide: u32,
    pub subject: u32,
    pub value: u32,
    /// Rows of a conversation before its own turn, which other examples
    /// share (0: none).
    pub context: u32,
}

/// A provisional neuron removal, resolved by the server checks.
///
/// Upstream: `lesson_examples.zig:27  shrink`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shrink {
    #[default]
    None,
    Next,
    Keep,
    Restore,
}

/// One fact's examples; `more` another round, `undo` one back, `save` writes
/// every kept lesson.
///
/// Upstream: `lesson_examples.zig:10  pub const Lesson`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lesson<'l> {
    pub train: Vec<Example<'l>>,
    /// Opt-in capacity policy may reuse silent, unowned interior neurons.
    pub reuse_deleted: bool,
    /// A correction's old answers, cancelled by new subject neurons only.
    pub against: Vec<Example<'l>>,
    /// The facts' answers with thinking on, one learned beside each plain
    /// one.
    pub think: Vec<Example<'l>>,
    pub held: Vec<Example<'l>>,
    pub near: Vec<Example<'l>>,
    pub keep: Vec<Example<'l>>,
    /// More wordings of the fact's questions, read only at their decision
    /// rows.
    pub asked: Vec<Example<'l>>,
    /// Questions it must not answer, read only at their decision rows.
    pub unasked: Vec<Example<'l>>,
    pub undo: bool,
    pub steps: u32,
    pub more: bool,
    /// Questions the open lesson took, each with its answer as it was (a
    /// reroute's).
    pub kept: Vec<Example<'l>>,
    /// The open lesson's router fitted again with `unasked` among what it
    /// must not take.
    pub reroute: bool,
    /// The open lesson taken out whole.
    pub drop: bool,
    pub save: bool,
    pub shrink: Shrink,
    /// (layer, neuron) of facts a newer one replaces, zeroed.
    pub retire: Vec<[u16; 2]>,
    /// The last retire's neurons put back.
    pub unretire: bool,
    /// (layer, neuron) of a fact deleted on request, their input weights
    /// zeroed.
    pub forget: Vec<[u16; 2]>,
    /// The last forget undone, bit for bit.
    pub unforget: bool,
}

impl Default for Lesson<'_> {
    fn default() -> Lesson<'static> {
        Lesson {
            train: Vec::new(),
            reuse_deleted: false,
            against: Vec::new(),
            think: Vec::new(),
            held: Vec::new(),
            near: Vec::new(),
            keep: Vec::new(),
            asked: Vec::new(),
            unasked: Vec::new(),
            undo: false,
            steps: MAX_STEPS,
            more: false,
            kept: Vec::new(),
            reroute: false,
            drop: false,
            save: false,
            shrink: Shrink::None,
            retire: Vec::new(),
            unretire: false,
            forget: Vec::new(),
            unforget: false,
        }
    }
}

/// A prompt by its rows through its decision row: what a router reads of it.
///
/// Upstream: `lesson_examples.zig:35  pub fn key`.
pub fn key(ex: &Example<'_>) -> u64 {
    let mut h = Wyhash::init(0);
    for id in &ex.ids[..=ex.decide as usize] {
        h.update(&id.to_ne_bytes());
    }
    h.final_()
}

/// Examples in all of `lists`.
///
/// Upstream: `lesson_examples.zig:40  pub fn total`.
pub fn total(lists: &[&[Example<'_>]]) -> usize {
    lists.iter().map(|xs| xs.len()).sum()
}

/// Example i of the lists in turn.
///
/// Upstream: `lesson_examples.zig:47  pub fn pick`.
pub fn pick<'l>(lists: &[&'l [Example<'l>]], i: usize) -> Example<'l> {
    let mut at = i;
    for xs in lists {
        if at < xs.len() {
            return xs[at];
        }
        at -= xs.len();
    }
    unreachable!("the index is inside the lists");
}

/// Examples dealt in shuffled passes: every one once before any comes again.
///
/// Upstream: `lesson_examples.zig:57  pub const Deck`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Deck<'d> {
    pub cards: Vec<Example<'d>>,
    pub next: usize,
}

impl<'d> Deck<'d> {
    /// A deck of every example of `parts`.
    ///
    /// Upstream: `lesson_examples.zig:61  pub fn init`.
    pub fn new(parts: &[&[Example<'d>]]) -> Deck<'d> {
        let cards: Vec<Example<'d>> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        let next = cards.len();
        Deck { cards, next }
    }

    /// The next card; a spent deck is reshuffled first.
    ///
    /// Upstream: `lesson_examples.zig:77  pub fn draw`. `std.Random`'s
    /// shuffle becomes a closure drawing a uniform index below its bound.
    pub fn draw(&mut self, below: &mut impl FnMut(usize) -> usize) -> Example<'d> {
        if self.next == self.cards.len() {
            for i in (1..self.cards.len()).rev() {
                let j = below(i + 1);
                self.cards.swap(i, j);
            }
            self.next = 0;
        }
        self.next += 1;
        self.cards[self.next - 1]
    }
}

/// Copies of `xs`. Rust shares the borrowed ids; the caller owns the vector.
///
/// Upstream: `lesson_examples.zig:88  pub fn own` (the ids copy has no
/// counterpart because they are borrowed).
pub fn own<'l>(xs: &[Example<'l>]) -> Vec<Example<'l>> {
    xs.to_vec()
}

/// A trainer that may expose its conversation taps.
///
/// Upstream: the `comptime Trainer` of `lesson_examples.zig:103`.
pub trait Trainer {
    /// Whether the trainer has `tapRows`.
    const TAP_ROWS: bool;
}

/// Whether a learner reads conversation prompts at any length: through its
/// trainer's taps, in a pocket lesson.
///
/// Upstream: `lesson_examples.zig:103  pub fn readsConversations`.
pub fn reads_conversations<T: Trainer>(pocket: bool) -> bool {
    pocket && T::TAP_ROWS
}

/// Why a lesson could not be read.
///
/// Upstream: the error of `lesson_examples.zig:108  pub fn readable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ExampleTooLong,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("example too long")
    }
}

impl std::error::Error for Error {}

/// `lesson` checked, as a learner reads it: a prompt in a conversation
/// longer than its passes' `rows` only by `taps`.
///
/// Upstream: `lesson_examples.zig:108  pub fn readable`. The caller's four
/// buffers are the returned lesson's own lists.
///
/// # Errors
/// An example's rows are out of range, or too long to read.
pub fn readable<'l>(lesson: Lesson<'l>, taps: bool, rows: usize) -> Result<Lesson<'l>, Error> {
    for xs in [
        &lesson.train,
        &lesson.against,
        &lesson.think,
        &lesson.held,
        &lesson.near,
        &lesson.keep,
        &lesson.asked,
        &lesson.unasked,
        &lesson.kept,
    ] {
        for ex in xs {
            if ex.start < 1
                || ex.start as usize >= ex.ids.len()
                || ex.decide + 1 >= ex.ids.len() as u32
            {
                return Err(Error::ExampleTooLong);
            }
            // A prompt in a conversation is read through the host's taps, at
            // any length.
            if ex.ids.len() - 1 > rows && ex.context == 0 {
                return Err(Error::ExampleTooLong);
            }
        }
    }
    let mut out = lesson;
    let mut dropped: usize = 0;
    // Answers are read by passes whole; other wordings and near misses may
    // be read through the trainer's taps.
    for (i, list) in [
        &mut out.train,
        &mut out.think,
        &mut out.asked,
        &mut out.unasked,
    ]
    .into_iter()
    .enumerate()
    {
        let kept: Vec<Example<'l>> = list
            .iter()
            .copied()
            .filter(|ex| {
                let read = ex.context == 0 || ex.ids.len() - 1 <= rows || (taps && i >= 2);
                if !read {
                    dropped += 1;
                }
                read
            })
            .collect();
        *list = kept;
    }
    if dropped > 0 {
        eprintln!(
            "slide: {dropped} prompts in a conversation are left out: longer than this learner reads"
        );
    }
    Ok(out)
}

/// Copies of the lists of `lesson` an edit reads.
///
/// Upstream: `lesson_examples.zig:127  pub fn ownLesson` (disownLesson is
/// Rust's drop).
pub fn own_lesson<'l>(lesson: &Lesson<'l>) -> Lesson<'l> {
    Lesson {
        train: lesson.train.clone(),
        against: lesson.against.clone(),
        think: lesson.think.clone(),
        held: lesson.held.clone(),
        near: lesson.near.clone(),
        keep: lesson.keep.clone(),
        asked: lesson.asked.clone(),
        unasked: lesson.unasked.clone(),
        reuse_deleted: lesson.reuse_deleted,
        ..Lesson::default()
    }
}

/// Whether a learner reads conversations: its host trainer's taps, in a
/// pocket lesson.
///
/// Upstream: `lesson_examples.zig:189  pub fn ofLearner`. The comptime
/// introspection becomes explicit facts.
pub fn of_learner<T: Trainer>(has_pockets: bool, whole: bool, is_pocket: bool) -> bool {
    reads_conversations::<T>(has_pockets && whole && is_pocket)
}

/// A lesson whose examples it owns, for an owner that outlives the request.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OwnedLesson {
    pub train: Vec<Owned>,
    pub reuse_deleted: bool,
    pub against: Vec<Owned>,
    pub think: Vec<Owned>,
    pub held: Vec<Owned>,
    pub near: Vec<Owned>,
    pub keep: Vec<Owned>,
    pub asked: Vec<Owned>,
    pub unasked: Vec<Owned>,
    pub undo: bool,
    pub steps: u32,
    pub more: bool,
    pub kept: Vec<Owned>,
    pub reroute: bool,
    pub drop: bool,
    pub save: bool,
    pub shrink: Shrink,
    pub retire: Vec<[u16; 2]>,
    pub unretire: bool,
    pub forget: Vec<[u16; 2]>,
    pub unforget: bool,
}

impl From<&Lesson<'_>> for OwnedLesson {
    fn from(l: &Lesson<'_>) -> OwnedLesson {
        let own = |xs: &[Example<'_>]| xs.iter().map(Owned::from).collect();
        OwnedLesson {
            train: own(&l.train),
            reuse_deleted: l.reuse_deleted,
            against: own(&l.against),
            think: own(&l.think),
            held: own(&l.held),
            near: own(&l.near),
            keep: own(&l.keep),
            asked: own(&l.asked),
            unasked: own(&l.unasked),
            undo: l.undo,
            steps: l.steps,
            more: l.more,
            kept: own(&l.kept),
            reroute: l.reroute,
            drop: l.drop,
            save: l.save,
            shrink: l.shrink,
            retire: l.retire.clone(),
            unretire: l.unretire,
            forget: l.forget.clone(),
            unforget: l.unforget,
        }
    }
}

impl OwnedLesson {
    /// The borrowed view.
    pub fn borrow(&self) -> Lesson<'_> {
        fn view(xs: &[Owned]) -> Vec<Example<'_>> {
            xs.iter().map(Owned::as_example).collect()
        }
        Lesson {
            train: view(&self.train),
            reuse_deleted: self.reuse_deleted,
            against: view(&self.against),
            think: view(&self.think),
            held: view(&self.held),
            near: view(&self.near),
            keep: view(&self.keep),
            asked: view(&self.asked),
            unasked: view(&self.unasked),
            undo: self.undo,
            steps: self.steps,
            more: self.more,
            kept: view(&self.kept),
            reroute: self.reroute,
            drop: self.drop,
            save: self.save,
            shrink: self.shrink,
            retire: self.retire.clone(),
            unretire: self.unretire,
            forget: self.forget.clone(),
            unforget: self.unforget,
        }
    }
}

/// An example whose token ids it owns, for an owner that outlives the
/// lesson it read them from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Owned {
    pub ids: Vec<u32>,
    pub start: u32,
    pub decide: u32,
    pub subject: u32,
    pub value: u32,
    pub context: u32,
}

impl Owned {
    /// A copy of `ex`.
    pub fn from(ex: &Example<'_>) -> Owned {
        Owned {
            ids: ex.ids.to_vec(),
            start: ex.start,
            decide: ex.decide,
            subject: ex.subject,
            value: ex.value,
            context: ex.context,
        }
    }

    /// The borrowed view.
    pub fn as_example(&self) -> Example<'_> {
        Example {
            ids: &self.ids,
            start: self.start,
            decide: self.decide,
            subject: self.subject,
            value: self.value,
            context: self.context,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Plain;
    struct Tapping;

    impl Trainer for Plain {
        const TAP_ROWS: bool = false;
    }

    impl Trainer for Tapping {
        const TAP_ROWS: bool = true;
    }

    /// Upstream: `lesson_examples.zig:149  test "a learner reads prompts in a
    /// conversation only through its trainer's taps, and only in a pocket
    /// lesson"`.
    #[test]
    fn a_learner_reads_conversations_only_through_its_taps_and_only_in_a_pocket_lesson() {
        assert!(!reads_conversations::<Plain>(true));
        assert!(reads_conversations::<Tapping>(true));
        assert!(!reads_conversations::<Tapping>(false));
        assert!(of_learner::<Tapping>(true, true, true));
        assert!(!of_learner::<Tapping>(false, true, true));
    }

    /// Upstream: `lesson_examples.zig:159  test "a learner without taps reads
    /// a prompt in a conversation only when its passes hold it"`.
    #[test]
    fn a_learner_without_taps_reads_a_conversation_only_when_its_passes_hold_it() {
        let long = [0u32; 40];
        let short = Example {
            ids: &long[..8],
            start: 7,
            decide: 6,
            context: 4,
            ..Example::default()
        };
        let far = Example {
            ids: &long,
            start: 39,
            decide: 38,
            context: 30,
            ..Example::default()
        };
        let cold = Example {
            ids: &long[..8],
            start: 7,
            decide: 6,
            ..Example::default()
        };
        let lesson = Lesson {
            train: vec![cold, far],
            asked: vec![short, far],
            unasked: vec![far],
            ..Lesson::default()
        };
        let plain = readable(lesson.clone(), false, 16).expect("readable");
        assert_eq!(plain.train.len(), 1);
        assert_eq!(plain.asked.len(), 1);
        assert_eq!(plain.unasked.len(), 0);
        let tapped = readable(lesson, true, 16).expect("readable");
        // An answer is read by passes whole.
        assert_eq!(tapped.train.len(), 1);
        assert_eq!(tapped.asked.len(), 2);
        assert_eq!(tapped.unasked.len(), 1);

        let too_long = Example {
            ids: &long[..8],
            start: 0,
            decide: 6,
            ..Example::default()
        };
        assert_eq!(
            readable(
                Lesson {
                    train: vec![too_long],
                    ..Lesson::default()
                },
                false,
                16
            ),
            Err(Error::ExampleTooLong)
        );
    }

    /// Upstream: `lesson_examples.zig:178  test "owned whole lessons preserve
    /// only the reuse flag beside their copied examples"`.
    #[test]
    fn owned_whole_lessons_preserve_only_the_reuse_flag_beside_their_examples() {
        let ids = [1u32, 2, 3];
        let train = [Example {
            ids: &ids,
            start: 2,
            decide: 1,
            ..Example::default()
        }];
        let lesson = Lesson {
            train: train.to_vec(),
            reuse_deleted: true,
            steps: 17,
            save: true,
            ..Lesson::default()
        };
        let owned = own_lesson(&lesson);
        assert!(owned.reuse_deleted);
        assert_eq!(owned.steps, MAX_STEPS);
        assert!(!owned.save);
        // The list is its own allocation; the borrowed ids are shared.
        assert!(!std::ptr::eq(owned.train.as_ptr(), train.as_ptr()));
        assert!(std::ptr::eq(
            owned.train[0].ids.as_ptr(),
            train[0].ids.as_ptr()
        ));
    }

    /// Upstream has no walk for the helpers; this one pins the counts, the
    /// turn and the Wyhash key.
    #[test]
    fn totals_picks_keys_and_the_deck() {
        let a = [Example {
            ids: &[1, 2, 3, 4],
            start: 3,
            decide: 1,
            ..Example::default()
        }];
        let b = [Example {
            ids: &[5, 6, 7],
            start: 2,
            decide: 0,
            ..Example::default()
        }];
        let lists: [&[Example<'_>]; 2] = [&a, &b];
        assert_eq!(total(&lists), 2);
        assert_eq!(pick(&lists, 0), a[0]);
        assert_eq!(pick(&lists, 1), b[0]);
        let mut h = Wyhash::init(0);
        for id in &a[0].ids[..=a[0].decide as usize] {
            h.update(&id.to_ne_bytes());
        }
        assert_eq!(key(&a[0]), h.final_());
        assert_ne!(key(&a[0]), key(&b[0]));

        let mut deck = Deck::new(&lists);
        let mut seed = 7u64;
        let mut below = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut seen: Vec<u64> = (0..2)
            .map(|_| deck.draw(&mut below).ids[0] as u64)
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, [1, 5]);
        let third = deck.draw(&mut below);
        assert!(third.ids[0] == 1 || third.ids[0] == 5);
    }

    /// The owned lesson keeps every field and gives the same view back.
    #[test]
    fn the_owned_lesson_round_trips() {
        let ids = [1u32, 2, 3];
        let ex = Example {
            ids: &ids,
            start: 2,
            decide: 1,
            ..Example::default()
        };
        let lesson = Lesson {
            train: vec![ex],
            against: vec![ex],
            think: vec![ex],
            held: vec![ex],
            near: vec![ex],
            keep: vec![ex],
            asked: vec![ex],
            unasked: vec![ex],
            kept: vec![ex],
            steps: 7,
            retire: vec![[1, 2]],
            forget: vec![[3, 4]],
            shrink: Shrink::Next,
            ..Lesson::default()
        };
        let owned = OwnedLesson::from(&lesson);
        assert_eq!(owned.train.len(), 1);
        assert_eq!(owned.steps, 7);
        assert_eq!(owned.shrink, Shrink::Next);
        let back = owned.borrow();
        assert_eq!(back.train[0].ids, &ids);
        assert_eq!(back.steps, lesson.steps);
        assert_eq!(back.retire, lesson.retire);
        assert_eq!(back.forget, lesson.forget);
        assert_eq!(back.shrink, lesson.shrink);
    }
}
