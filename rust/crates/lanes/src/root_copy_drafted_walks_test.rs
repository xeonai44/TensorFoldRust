//! Host-safe `zig/src/core/lanes/root_copy_test.zig` walks deferred from
//! unmerged ADR-574: `:38` (neural holds stop while real committed rows are
//! absorbed and resume on rejection) and `:96` (seeded, restored, plain and
//! shared external-drafter paths keep the same target tokens).
//!
//! Test-only mirror over `drafted_host_fixtures` (`drafted_test.zig`
//! `FakeDrafter` / `Strict` / `run`). Labelled adaptations: `Strict` holds its
//! fake target behind `Rc<RefCell<Fake>>` so the walk can set
//! `pattern = {14, 15, 16}` while the wrapper owns the backend; `Stale.tree`
//! is a `Drafter` wrapper; saved states come from a separate `Fake` because
//! the strict target is boxed into `Drafted` (same `Vec<u32>` snapshot bytes).

use std::cell::RefCell;
use std::rc::Rc;

use crate::Sampling;
use crate::config::{Config, Model};
use crate::drafted::Drafted;
use crate::engine::Engine;
use crate::fake::Fake;
use crate::proposer::{Params, SuffixLookup};
use crate::stream::{Spec, Stream};
use crate::{FixedClock, drafted_host_fixtures as fixtures};

fn model() -> Model<'static> {
    Model {
        exact_width: 16,
        batch_rows: 32,
        hidden_rows: true,
        context_copies: true,
        copy_match: 3,
        root_copies: true,
        ..Model::default()
    }
}

/// Mirrors `root_copy_test.zig:38` test "root copy: neural holds stop while
/// real committed rows are absorbed and resume on rejection".
#[test]
fn neural_holds_stop_while_committed_rows_are_absorbed_and_resume_on_rejection() {
    let mut prompt = [0u32; 120];
    for (i, t) in prompt.iter_mut().enumerate() {
        *t = (11 + i % 3) as u32;
    }
    let target = Rc::new(RefCell::new(Fake::new()));
    {
        let mut fake = target.borrow_mut();
        fake.probe_prompt = prompt.len();
        fake.cycle_after = Some(0);
    }
    let head = fixtures::FakeDrafter::default();
    let mut strict = fixtures::Strict::with_shared(Rc::clone(&target));
    strict.first_before_draft = true;
    let refused = Rc::clone(&strict.refused);
    let mut wrapped = Drafted::init(
        Box::new(strict),
        Box::new(fixtures::Stale {
            inner: head.clone(),
        }),
    )
    .unwrap();
    let conf = Config::new(&wrapped.facts(model()), 16, 15).unwrap();
    let mut clock = FixedClock::default();
    let mut core = Engine::init(&conf, &mut wrapped, &mut clock);
    let mut suffix = SuffixLookup::new(Params {
        min_match: 3,
        ..Params::default()
    })
    .unwrap();
    let mut stream = Stream::init(Spec {
        proposer: Some(Box::new(
            SuffixLookup::new(Params {
                min_match: 3,
                ..Params::default()
            })
            .unwrap(),
        )),
        ..Spec::new("copy", &prompt, 80)
    });
    let _ = &mut suffix;
    // SAFETY: `stream` is a live local held stable across the engine walk.
    unsafe { core.add_stream(&mut stream as *mut Stream<'_>) }.unwrap();
    assert_eq!(head.holds(), 0);
    assert_eq!(stream.next.as_ref().expect("first drafts").count, 0);
    for _ in 0..2 {
        core.step().unwrap();
    }
    assert_eq!(stream.cache_len - prompt.len() as u64, head.live_rows());
    assert!(head.live_rows() > 0);
    assert_eq!(head.holds(), 0);
    for (i, t) in stream.emitted().iter().enumerate() {
        assert_eq!(*t, (11 + i % 3) as u32);
    }
    target.borrow_mut().pattern = vec![14, 15, 16];
    let before = stream.emitted().len();
    core.step().unwrap();
    assert!(head.holds() > 0);
    assert_eq!(before + 1, stream.emitted().len());
    loop {
        if stream.finished {
            break;
        }
        core.step().unwrap();
        assert_eq!(stream.cache_len - prompt.len() as u64, head.live_rows());
    }
    for (i, t) in stream.emitted()[before..].iter().enumerate() {
        let i = before + i;
        assert_eq!(*t, (14 + i % 3) as u32);
    }
    assert_eq!(refused.get(), 0);
}

/// Mirrors `root_copy_test.zig:96` test "root copy: seeded, restored, plain
/// and shared external-drafter paths keep the same target tokens".
#[test]
fn seeded_restored_plain_and_shared_external_drafter_paths_keep_same_target_tokens() {
    let prompt = [
        1u32, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 3, 1, 4, 1,
    ];
    for sampled in [false, true] {
        let sampling = if sampled {
            Some(Sampling {
                seed: 19,
                temperature: 0.7,
                ..Sampling::default()
            })
        } else {
            None
        };
        let plain = fixtures::run(
            &[fixtures::Case {
                prompt: &prompt,
                max_new: 64,
                sampling,
                drafts: false,
                ..fixtures::Case::default()
            }],
            fixtures::Mode::Plain,
            false,
        );
        for restored in [0u32, 8] {
            for batched in [false, true] {
                let out = fixtures::run(
                    &[
                        fixtures::Case {
                            prompt: &prompt,
                            max_new: 64,
                            sampling,
                            root_copies: true,
                            restored,
                            ..fixtures::Case::default()
                        },
                        fixtures::Case {
                            prompt: &prompt,
                            max_new: 64,
                            sampling,
                            root_copies: true,
                            restored,
                            ..fixtures::Case::default()
                        },
                    ],
                    fixtures::Mode::Wrapped,
                    batched,
                );
                for ids in &out.tokens {
                    assert_eq!(&plain.tokens[0], ids);
                }
            }
        }
    }
}
