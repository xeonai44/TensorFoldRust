//! Structured output on a planned window: a tree shaped as a chain grows by the
//! grammar's own drafts as a chain does.
//!
//! Port of `zig/src/core/lanes/windows_grammar_test.zig`.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::grammar::{Constraint, Error, Rules};
use tensorfold_lanes::stream::Stream;
use tensorfold_lanes::windows::{self, Kind, Plan};
use tensorfold_lanes::{FixedClock, Spec};

/// A test grammar: the `want` tokens in order, then 96; its own drafts are what
/// is left of `want`.
///
/// Upstream: `windows_grammar_test.zig:12  const Spell`.
struct Spell {
    want: &'static [u32],
    at: usize,
    done: bool,
}

impl Spell {
    fn allows(&self, t: u32) -> bool {
        if self.done {
            return false;
        }
        if self.at == self.want.len() {
            t == 96
        } else {
            t == self.want[self.at]
        }
    }
}

/// The same grammar, shared with the walk so its rollback can be read after.
struct Shared(Rc<RefCell<Spell>>);

impl Rules for Shared {
    fn accept(&mut self, t: u32) -> Result<bool, Error> {
        let mut s = self.0.borrow_mut();
        if !s.allows(t) {
            return Ok(false);
        }
        if s.at == s.want.len() {
            s.done = true;
        } else {
            s.at += 1;
        }
        Ok(true)
    }

    fn rollback(&mut self, n: usize) -> Result<(), Error> {
        let mut s = self.0.borrow_mut();
        for _ in 0..n {
            if s.done {
                s.done = false;
            } else {
                s.at -= 1;
            }
        }
        Ok(())
    }

    fn terminated(&self) -> bool {
        self.0.borrow().done
    }

    fn fill(&mut self, words: &mut [u32]) -> Result<(), Error> {
        let s = self.0.borrow();
        words.fill(0);
        for t in 0..fake::VOCAB {
            if s.allows(t) {
                words[(t / 32) as usize] |= 1 << (t % 32);
            }
        }
        Ok(())
    }

    fn drafts(&mut self, out: &mut [u32]) -> Result<usize, Error> {
        let s = self.0.borrow();
        if s.done {
            return Ok(0);
        }
        let n = out.len().min(s.want.len() - s.at);
        out[..n].copy_from_slice(&s.want[s.at..][..n]);
        Ok(n)
    }
}

/// Upstream: `windows_grammar_test.zig:64  test "a tree shaped as a chain takes
/// the grammar's own drafts as chain rows, and its window builds"`.
#[test]
fn a_tree_shaped_as_a_chain_takes_the_grammars_own_drafts_as_chain_rows() {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost { width: w, ms: 5.0 + 0.8 * f64::from(w) })
        .collect();
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            window_costs: &costs,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    const PROMPT: &[u32] = &[3, 1, 4, 1, 5];
    // a one-node tree, then a two-node chain whose second node the grammar refuses
    const CASES: [(&[u32], &[i32]); 2] = [(&[5], &[-1]), (&[5, 4], &[-1, 0])];
    for (tokens, parents) in CASES {
        let g = Rc::new(RefCell::new(Spell { want: &[5, 7, 9, 11], at: 0, done: false }));
        let words = (fake::VOCAB as usize).div_ceil(32);
        let mut k = Constraint::init(Box::new(Shared(g.clone())), words, None);
        let mut s = Stream::init(Spec {
            eos: &[96],
            drafts: true,
            grammar: Some(&mut k),
            ..Spec::new("s", PROMPT, 8)
        });
        s.pending = Some(3);
        let mut p = Plan {
            stream: &mut s,
            position: PROMPT.len() as u64,
            kind: Kind::Fill,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens,
            forced: &[],
            parents: Some(parents),
            branch_from: 0,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[],
        };
        windows::constrain(&mut engine, &mut p).unwrap();
        assert_eq!(p.tokens, [5, 7, 9, 11]);
        assert!(p.parents.is_none());
        assert_eq!(p.masks.len(), 5 * words);
        let w = windows::build(&mut engine, &p, false).unwrap();
        assert_eq!(w.positions, &[6u64, 7, 8, 9, 10][..]);
        assert!(w.parents.is_none());
        assert_eq!(g.borrow().at, 0);
    }
}
