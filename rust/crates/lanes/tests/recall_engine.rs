//! Recall in the round loop on the fake target: copies and grafts from a
//! populated record change no token.
//!
//! Port of `zig/src/core/lanes/recall_engine_test.zig` (285 lines; 6 walks).
//! Labelled adaptations: upstream's `?*recall.Shared` is an
//! `Option<Arc<recall::Shared>>` locked per use; each stream's `Reader` is
//! boxed beside the boxed streams and its stable address is passed through
//! `Spec.recall`; a `Stub` proposer is a `Proposer` trait impl; the record is
//! reached through `Shared::lock`; `recall.bands.len` is `recall::BANDS.len`.

use std::sync::Arc;

use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::{Params, Proposer, SuffixLookup};
use tensorfold_lanes::recall::{self, Reader, Shared};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows;

#[derive(Clone, Copy)]
struct Case<'a> {
    prompt: &'a [u32],
    max_new: u32,
    sampling: Option<Sampling>,
    drafts: bool,
}

impl<'a> Case<'a> {
    fn new(prompt: &'a [u32]) -> Case<'a> {
        Case {
            prompt,
            max_new: 120,
            sampling: None,
            drafts: true,
        }
    }
}

#[derive(Clone, Copy)]
struct Opts {
    lone_copies: bool,
    fill_lanes: u32,
    own_copies: bool,
    copies: bool,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            lone_copies: true,
            fill_lanes: 0,
            own_copies: true,
            copies: true,
        }
    }
}

struct Out {
    emitted: Vec<Vec<u32>>,
    rounds: u64,
    proposals: u64,
    accepted: u64,
    recall_kept: u64,
}

fn model(o: Opts) -> Config {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    let mut cfg = Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            lone_copies: o.lone_copies,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    cfg.fill_lanes = o.fill_lanes;
    if !o.copies {
        cfg.max_copy = 0; // no copy windows: the head's chain every round, grafts beside it
    }
    cfg
}

/// Every case admitted together and stepped until done, each stream reading
/// `shared` when given (recall_engine_test.zig:38 run).
fn run(cases: &[Case<'_>], shared: Option<&Arc<Shared>>, o: Opts) -> Out {
    let cfg = model(o);
    let mut target = Fake::new();
    target.ranked = o.fill_lanes > 0;
    let mut clock = FixedClock::default();
    let fallback = Arc::new(Shared::new(16));
    let mut readers: Vec<Box<Reader>> = Vec::new();
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    for c in cases {
        let arc = shared
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::clone(&fallback));
        let reader = Box::new(Reader::new(arc));
        let reader_ptr = &*reader as *const Reader as *mut Reader;
        readers.push(reader);
        let mut spec = Spec::new("s", c.prompt, c.max_new);
        spec.eos = &[96];
        spec.sampling = c.sampling;
        spec.drafts = c.drafts;
        if o.own_copies {
            spec.proposer = Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            ));
        }
        if shared.is_some() {
            spec.recall = Some(reader_ptr);
        }
        streams.push(Box::new(Stream::init(spec)));
    }
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    for s in streams.iter_mut() {
        // SAFETY: boxed, unmoved streams alive until the engine releases them.
        unsafe { engine.add_stream(&mut **s) }.unwrap();
    }
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    let mut out = Out {
        emitted: Vec::new(),
        rounds: 0,
        proposals: 0,
        accepted: 0,
        recall_kept: 0,
    };
    for (i, s) in streams.iter().enumerate() {
        out.emitted.push(s.emitted().to_vec());
        out.rounds += s.rounds;
        out.proposals += readers[i].proposals;
        out.accepted += readers[i].accepted;
        out.recall_kept += s.branch_accepted;
    }
    out
}

fn prompt<const N: usize>(seed: u32) -> [u32; N] {
    let mut out = [0u32; N];
    let mut x = seed;
    for t in &mut out {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        *t = (x >> 16) % 90; // under the eos id 96
    }
    out
}

/// The record as the server writes it: the prompt, then its last 32 ids with
/// the reply (recall_engine_test.zig:100 remember).
fn remember(shared: &Arc<Shared>, p: &[u32], reply: &[u32]) {
    let mut st = shared.lock();
    st.record.add(p);
    let from = p.len().saturating_sub(32);
    let mut seg: Vec<u32> = Vec::with_capacity(p.len() - from + reply.len());
    seg.extend_from_slice(&p[from..]);
    seg.extend_from_slice(reply);
    st.record.add(&seg);
}

fn new_shared() -> Arc<Shared> {
    Arc::new(Shared::new(16))
}

/// Upstream: `recall_engine_test.zig:126  test "a repeated request copies its
/// earlier reply from the record: the same tokens, fewer rounds, greedy and
/// sampled"`.
#[test]
fn a_repeated_request_copies_its_earlier_reply_from_the_record() {
    let p = prompt::<40>(7);
    let sampled = Sampling {
        seed: 99,
        temperature: 0.8,
        ..Sampling::default()
    };
    for sampling in [None, Some(sampled)] {
        let plain = run(
            &[Case {
                sampling,
                drafts: false,
                ..Case::new(&p)
            }],
            None,
            Opts::default(),
        );
        let before = run(
            &[Case {
                sampling,
                ..Case::new(&p)
            }],
            None,
            Opts::default(),
        );
        assert_eq!(plain.emitted[0], before.emitted[0]);
        let shared = new_shared();
        remember(&shared, &p, &plain.emitted[0]);
        let with = run(
            &[Case {
                sampling,
                ..Case::new(&p)
            }],
            Some(&shared),
            Opts::default(),
        );
        assert_eq!(plain.emitted[0], with.emitted[0]);
        assert!(with.accepted > 0 && with.rounds < before.rounds);
    }
}

/// Upstream: `recall_engine_test.zig:141  test "a lone stream whose family
/// keeps context copies off still takes Recall's when they pay, exactly"`.
#[test]
fn a_lone_stream_whose_family_keeps_context_copies_off_still_takes_recalls_when_they_pay() {
    let p = prompt::<48>(3);
    let o = Opts {
        lone_copies: false,
        ..Opts::default()
    };
    let plain = run(
        &[Case {
            drafts: false,
            ..Case::new(&p)
        }],
        None,
        o,
    );
    let before = run(&[Case::new(&p)], None, o);
    let shared = new_shared();
    remember(&shared, &p, &plain.emitted[0]);
    let with = run(&[Case::new(&p)], Some(&shared), o);
    assert_eq!(plain.emitted[0], with.emitted[0]);
    assert!(with.accepted > 0 && with.rounds < before.rounds);
}

/// Upstream: `recall_engine_test.zig:156  test "concurrent streams reading one
/// record each equal their one-token reply"`.
#[test]
fn concurrent_streams_reading_one_record_each_equal_their_one_token_reply() {
    let ps = [prompt::<40>(11), prompt::<40>(12), prompt::<40>(13)];
    let shared = new_shared();
    let mut plains: Vec<Vec<u32>> = Vec::new();
    for p in &ps {
        let o = run(
            &[Case {
                drafts: false,
                ..Case::new(p)
            }],
            None,
            Opts::default(),
        );
        remember(&shared, p, &o.emitted[0]);
        plains.push(o.emitted[0].clone());
    }
    let together = run(
        &[Case::new(&ps[0]), Case::new(&ps[1]), Case::new(&ps[2])],
        Some(&shared),
        Opts::default(),
    );
    for (want, got) in plains.iter().zip(&together.emitted) {
        assert_eq!(want, got);
    }
    assert!(together.accepted > 0);
}

/// Upstream: `recall_engine_test.zig:178  test "a hostile record of near-miss
/// continuations changes no token, and its bands back off"`.
#[test]
fn a_hostile_record_of_near_miss_continuations_changes_no_token_and_its_bands_back_off() {
    let p = prompt::<40>(21);
    let plain = run(
        &[Case {
            drafts: false,
            ..Case::new(&p)
        }],
        None,
        Opts::default(),
    );
    let reply = plain.emitted[0].clone();
    let shared = new_shared();
    let mut seg: Vec<u32> = Vec::new();
    let mut j: usize = reply.len() - 12;
    while j > 0 {
        // the true text to j, a wrong id, then the truth: the newest match
        // always misses at once
        j -= 1;
        seg.clear();
        seg.extend_from_slice(&p);
        seg.extend_from_slice(&reply[..j]);
        seg.push((reply[j] + 1) % 90);
        seg.extend_from_slice(&reply[j + 1..j + 12]);
        shared.lock().record.add(&seg);
    }
    // Recall's copies only, so every one of them meets the hostile record
    let alone = Opts {
        own_copies: false,
        ..Opts::default()
    };
    let before = run(&[Case::new(&p)], None, alone);
    let with = run(&[Case::new(&p)], Some(&shared), alone);
    assert_eq!(reply, with.emitted[0]);
    assert_eq!(with.accepted, 0);
    assert!(with.proposals <= 6 && with.rounds <= before.rounds + 2); // a few misses, then priced out
    assert!(shared.lock().rates.rate(recall::BANDS.len() - 1) < 0.7); // its matches are all 64 ids long
    let again = run(&[Case::new(&p)], Some(&shared), alone); // a later request meets the backed-off band
    assert_eq!(reply, again.emitted[0]);
    assert!(again.proposals < with.proposals && again.rounds <= before.rounds + 1);
}

/// Upstream: `recall_engine_test.zig:213  test "Recall's continuations graft
/// beside the head's chain and keep the reply's tokens"`.
#[test]
fn recalls_continuations_graft_beside_the_heads_chain_and_keep_the_replys_tokens() {
    let p = prompt::<40>(31);
    let o = Opts {
        fill_lanes: 12,
        copies: false,
        ..Opts::default()
    };
    let plain = run(
        &[Case {
            drafts: false,
            ..Case::new(&p)
        }],
        None,
        o,
    );
    let before = run(&[Case::new(&p)], None, o);
    assert_eq!(plain.emitted[0], before.emitted[0]);
    let shared = new_shared();
    remember(&shared, &p, &plain.emitted[0]);
    let with = run(&[Case::new(&p)], Some(&shared), o);
    assert_eq!(plain.emitted[0], with.emitted[0]);
    assert!(with.recall_kept > before.recall_kept && with.rounds < before.rounds);
}

/// A proposer that gives `out` whatever the context, its match always 0
/// (recall_engine_test.zig:233 Stub).
struct Stub {
    out: &'static [u32],
    priced: bool,
}

impl Proposer for Stub {
    fn propose(
        &mut self,
        _context: &[u32],
        max_draft: i64,
    ) -> Result<&[u32], tensorfold_lanes::Error> {
        let n = self.out.len().min(max_draft.max(0) as usize);
        Ok(&self.out[..n])
    }
    fn last_match(&self) -> i64 {
        0
    }
    fn priced(&self) -> bool {
        self.priced
    }
    fn observe(&mut self, _proposed: i64, _accepted: i64) {}
}

/// A shared round's copy for a stream of `p` drafting with `stub`: the copied
/// tokens and whether they came from Recall (recall_engine_test.zig:248
/// copyWith).
fn copy_with(
    out: &'static [u32],
    priced: bool,
    shared: &Arc<Shared>,
    p: &[u32],
) -> (Vec<u32>, bool) {
    let cfg = model(Opts::default());
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let reader = Box::new(Reader::new(Arc::clone(shared)));
    let reader_ptr = &*reader as *const Reader as *mut Reader;
    let mut spec = Spec::new("s", p, 16);
    spec.eos = &[96];
    spec.proposer = Some(Box::new(Stub { out, priced }));
    spec.recall = Some(reader_ptr);
    let mut s = Box::new(Stream::init(spec));
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    engine.alone = false;
    let c = windows::copy_proposal(&mut engine, &mut *s).unwrap();
    (c.tokens.to_vec(), c.recalled)
}

/// Upstream: `recall_engine_test.zig:260  test "a priced proposer's copy is
/// taken as it gives it, and its none stands: no gate, no Recall in its place"`.
#[test]
fn a_priced_proposers_copy_is_taken_as_it_gives_it_and_its_none_stands() {
    let p = prompt::<40>(5);
    let plain = run(
        &[Case {
            drafts: false,
            ..Case::new(&p)
        }],
        None,
        Opts::default(),
    );
    let shared = new_shared();
    remember(&shared, &p, &plain.emitted[0]);
    let (fallback, recalled) = copy_with(&[], false, &shared, &p);
    assert!(recalled && fallback.len() >= 2); // an unpriced none: Recall's copy instead
    let (kept_none, recalled_none) = copy_with(&[], true, &shared, &p);
    assert!(!recalled_none && kept_none.is_empty());
    // one token, no match: under every gate
    let one: &'static [u32] = Box::leak(Box::new([plain.emitted[0][0]]));
    let (kept_one, recalled_one) = copy_with(one, true, &shared, &p);
    assert!(!recalled_one);
    assert_eq!(one, kept_one.as_slice());
}
