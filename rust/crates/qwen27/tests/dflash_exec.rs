//! Fake operators prove the forward schedule, dtype boundaries and commit
//! failure handling.
//!
//! Port of `zig/src/families/qwen27/dflash/execution_test.zig` (299
//! lines) — the execution schedule's tests over a Fake Ops adapter and the
//! toy fixtures. macOS-gated (the execution adapters are).

#![cfg(target_os = "macos")]

use tensorfold_qwen27::checkpoint::Linear;
use tensorfold_qwen27::dflash::config::{self, Config};
use tensorfold_qwen27::dflash::execution;
use tensorfold_qwen27::dflash::fixtures::{self, Store};
use tensorfold_qwen27::dflash::operators::{
    self, Attention, BlockMask, Context, Conv, Head, Lattice, Mode, Norm, Ops, Preparation, Rotary,
    View,
};
use tensorfold_qwen27::dflash::selector;
use tensorfold_qwen27::dflash::session::{Batch, Session};
use tensorfold_safetensors::{DType, Tensor};

/// The fake adapter's refusals (upstream execution_test.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)] // upstream's whole error set; this port's fixtures construct a subset
enum FakeError {
    NotFakeReference,
    FakeNormShape,
    FakeConvOrder,
    FakeAttentionOrder,
    FakeMlpShape,
    FakeAnchorShift,
    FakeProjectionShape,
    FakeAppendOrder,
    InjectedAppendFailure,
    Operator,
}

impl std::fmt::Display for FakeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fake: {self:?}")
    }
}

impl std::error::Error for FakeError {}

impl From<operators::Error> for FakeError {
    fn from(_: operators::Error) -> Self {
        FakeError::Operator
    }
}

struct Fake {
    handle: u64,
    projects: u32,
    convolutions: u32,
    attends: u32,
    commits: u32,
    stages: u32,
    aborts: u32,
    appends: u32,
    fail_append: bool,
    wrong_dtype: bool,
    ids: [u32; 16],
    positions: [u64; 16],
    mask_first: u32,
}

impl Fake {
    fn new() -> Fake {
        Fake {
            handle: 1,
            projects: 0,
            convolutions: 0,
            attends: 0,
            commits: 0,
            stages: 0,
            aborts: 0,
            appends: 0,
            fail_append: false,
            wrong_dtype: false,
            ids: [0; 16],
            positions: [0; 16],
            mask_first: 0,
        }
    }

    fn view(&mut self, rows: u32, width: u32) -> View {
        self.handle += 1;
        View {
            handle: self.handle,
            rows,
            width,
            stride: width,
            dtype: DType::BF16,
        }
    }

    fn lattice_for(&mut self, projected: View, c: &Config) -> Result<Lattice, FakeError> {
        if projected.rows == 0 || projected.rows > 15 || projected.width != c.rank {
            return Err(FakeError::FakeProjectionShape);
        }
        let count = projected.rows as usize * c.topk as usize;
        let mut candidates = Vec::with_capacity(count);
        let mut unary = Vec::with_capacity(count);
        for i in 0..count {
            candidates.push((1 + i % c.topk as usize) as u32);
            unary.push(0.0);
        }
        Ok(Lattice {
            depth: projected.rows,
            topk: c.topk,
            rank: c.rank,
            candidates,
            unary,
            projected: vec![0.0; projected.rows as usize * c.rank as usize],
        })
    }
}

impl Ops for Fake {
    fn begin(&mut self) -> Result<u64, operators::Error> {
        self.handle += 1;
        Ok(self.handle)
    }

    fn release(&mut self, _epoch: u64) {}

    fn project(
        &mut self,
        _epoch: u64,
        x: View,
        t: Tensor<'_>,
        mode: Mode,
    ) -> Result<View, operators::Error> {
        if mode != Mode::Bf16Reference {
            return Err(operators::Error::DraftPreparationUnqualified);
        }
        self.projects += 1;
        let mut y = self.view(x.rows, t.shape[0] as u32);
        if self.wrong_dtype {
            y.dtype = DType::F32;
        }
        Ok(y)
    }

    fn norm(&mut self, _epoch: u64, x: View, n: Norm<'_>) -> Result<View, operators::Error> {
        if x.width != n.heads * n.head_dim {
            return Err(operators::Error::DraftOperatorShape);
        }
        Ok(self.view(x.rows, x.width))
    }

    fn embed(
        &mut self,
        _epoch: u64,
        _w: Linear<'_>,
        ids: &[u32],
    ) -> Result<View, operators::Error> {
        self.ids[..ids.len()].copy_from_slice(ids);
        let c = fixtures::toy();
        Ok(self.view(ids.len() as u32, c.hidden))
    }

    fn conv(&mut self, _epoch: u64, x: View, a: Conv<'_>) -> Result<View, operators::Error> {
        if a.branch != self.convolutions % 2
            || a.block != x.rows
            || a.group != 16
            || (a.residual.is_some() != (a.branch == 1))
        {
            return Err(operators::Error::DraftOperatorShape);
        }
        self.convolutions += 1;
        Ok(self.view(x.rows, x.width))
    }

    fn rope(&mut self, _epoch: u64, x: View, a: Rotary<'_>) -> Result<View, operators::Error> {
        if a.positions.len() <= 16 {
            self.positions[..a.positions.len()].copy_from_slice(a.positions);
        }
        Ok(self.view(x.rows, x.width))
    }

    fn attention(&mut self, _epoch: u64, a: Attention<'_>) -> Result<View, operators::Error> {
        let c = &a.config;
        if a.mask != BlockMask::AllSlots
            || a.layer != self.attends
            || !(2..=16).contains(&a.query.rows)
            || a.query.rows != a.positions.len() as u32
            || a.positions[0] != a.context.end
        {
            return Err(operators::Error::DraftOperatorShape);
        }
        self.attends += 1;
        Ok(self.view(a.query.rows, c.q_width()))
    }

    fn swiglu(&mut self, _epoch: u64, a: View, b: View) -> Result<View, operators::Error> {
        if a.width != b.width || a.rows != b.rows {
            return Err(operators::Error::DraftOperatorShape);
        }
        Ok(self.view(a.rows, a.width))
    }

    fn mask_rows(
        &mut self,
        _epoch: u64,
        x: View,
        first: u32,
        count: u32,
    ) -> Result<View, operators::Error> {
        if first != 1 || count != x.rows - 1 {
            return Err(operators::Error::DraftOperatorShape);
        }
        self.mask_first = first;
        Ok(self.view(count, x.width))
    }

    fn head(&mut self, _epoch: u64, _w: Linear<'_>, x: View) -> Result<Head, operators::Error> {
        let c = fixtures::toy();
        Ok(Head {
            logits: self.view(x.rows, c.vocab),
            token_ids: None,
        })
    }

    fn lattice(
        &mut self,
        _epoch: u64,
        _head: Head,
        projected: View,
        c: &Config,
    ) -> Result<Lattice, operators::Error> {
        self.lattice_for(projected, c)
            .map_err(|_| operators::Error::DraftLatticeShape)
    }

    fn context_begin(&mut self, _current: Context) -> Result<u64, operators::Error> {
        Ok(1)
    }

    fn context_append(
        &mut self,
        _transaction: u64,
        _epoch: u64,
        layer: u32,
        k: View,
        v: View,
        positions: &[u64],
    ) -> Result<(), operators::Error> {
        if self.fail_append {
            return Err(operators::Error::BadDraftContext);
        }
        if layer != self.appends || k.rows != positions.len() as u32 || v.rows != k.rows {
            return Err(operators::Error::DraftOperatorShape);
        }
        self.appends += 1;
        Ok(())
    }

    fn context_commit(
        &mut self,
        _transaction: u64,
        _epoch: u64,
        _next: Context,
    ) -> Result<(), operators::Error> {
        self.commits += 1;
        Ok(())
    }

    fn context_stage(
        &mut self,
        _transaction: u64,
        _epoch: u64,
        _next: Context,
    ) -> Result<(), operators::Error> {
        self.stages += 1;
        Ok(())
    }

    fn context_abort(&mut self, _transaction: u64) {
        self.aborts += 1;
    }
}

fn batch() -> Batch<'static> {
    let c = fixtures::toy();
    Batch {
        values: View {
            handle: 99,
            rows: 2,
            width: c.tap_width(),
            stride: c.tap_width(),
            dtype: DType::BF16,
        },
        positions: &[0, 1],
        layers: config::TAP_IDS,
        target_end: 2,
    }
}

/// Actual five-layer schedule consumes anchor plus masks and only emits
/// seven mask positions (upstream execution_test.zig's first test).
#[test]
fn the_five_layer_schedule_consumes_anchor_plus_masks() {
    let store = Store::init();
    let g = store.graph();
    let mut fake = Fake::new();
    let mut state = Session::init(fixtures::toy(), 1, 0).unwrap();
    let p = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let ops = &mut fake as &mut dyn Ops;
    state.absorb(ops, &g, &p, &batch()).unwrap();
    let first = state.first_draw().unwrap();
    let options = selector::Options::default();
    let tree = state.tree(ops, &g, &p, 5, first, &options).unwrap();
    assert_eq!(15, tree.tokens.len());
    assert_eq!(&[5, 63, 63, 63, 63, 63, 63, 63], &fake.ids[..8]);
    assert_eq!(&[2, 3, 4, 5, 6, 7, 8, 9], &fake.positions[..8]);
    assert_eq!(20, fake.convolutions);
    assert_eq!(5, fake.attends);
    assert_eq!(5, fake.appends);
    assert_eq!(1, fake.commits);
    assert_eq!(1, fake.mask_first);
}

/// Taps absorbed in the block's frame give the separate path's tree, one
/// staged append and no commit (upstream execution_test.zig's second
/// test).
#[test]
fn taps_absorbed_in_the_blocks_frame_give_the_separate_paths_tree() {
    let store = Store::init();
    let g = store.graph();
    let p = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let more = Batch {
        values: batch().values,
        positions: &[2, 3],
        layers: config::TAP_IDS,
        target_end: 4,
    };
    let mut split = Fake::new();
    let mut first = Session::init(fixtures::toy(), 1, 0).unwrap();
    {
        let ops = &mut split as &mut dyn Ops;
        first
            .absorb(
                ops,
                &g,
                &p,
                &Batch {
                    values: batch().values,
                    positions: &[0, 1],
                    layers: config::TAP_IDS,
                    target_end: 2,
                },
            )
            .unwrap();
    }
    let mut merged = Fake::new();
    let mut second = Session::init(fixtures::toy(), 1, 0).unwrap();
    {
        let ops = &mut merged as &mut dyn Ops;
        second
            .absorb(
                ops,
                &g,
                &p,
                &Batch {
                    values: batch().values,
                    positions: &[0, 1],
                    layers: config::TAP_IDS,
                    target_end: 2,
                },
            )
            .unwrap();
    }
    split.appends = 0; // the fake checks layer order within one transaction
    merged.appends = 0;
    {
        let ops = &mut split as &mut dyn Ops;
        first.absorb(ops, &g, &p, &more).unwrap();
    }
    let options = selector::Options::default();
    let want = {
        let ops = &mut split as &mut dyn Ops;
        let draw = first.first_draw().unwrap();
        first.tree_block(ops, &g, &p, 5, draw, 8, &options).unwrap()
    };
    let got = {
        let ops = &mut merged as &mut dyn Ops;
        second
            .absorb_tree_block(ops, &g, &p, &more, 5, 8, &options)
            .unwrap()
    };
    assert_eq!(want.tokens, got.tokens);
    assert_eq!(want.parents, got.parents);
    assert_eq!(first.context.end, second.context.end);
    assert_eq!(1, merged.commits);
    assert_eq!(1, merged.stages);
    assert_eq!(5, merged.appends);
}

/// Context append failure aborts before session metadata or readiness
/// advances (upstream execution_test.zig's third test).
#[test]
fn context_append_failure_aborts_before_metadata_advances() {
    let store = Store::init();
    let g = store.graph();
    let mut fake = Fake::new();
    fake.fail_append = true;
    let mut state = Session::init(fixtures::toy(), 1, 0).unwrap();
    let p = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let ops = &mut fake as &mut dyn Ops;
    assert!(state.absorb(ops, &g, &p, &batch()).is_err());
    assert_eq!(0, state.context.end);
    assert!(!state.ready);
    assert_eq!(1, fake.aborts);
    assert_eq!(0, fake.commits);
}

/// Default preparation and wrong operator dtype refuse before claiming
/// native parity (upstream execution_test.zig's fourth test).
#[test]
fn default_preparation_and_wrong_dtype_refuse() {
    let store = Store::init();
    let g = store.graph();
    let mut fake = Fake::new();
    {
        let ops = &mut fake as &mut dyn Ops;
        assert!(
            execution::forward(
                ops,
                &g,
                &Preparation::default(),
                Context {
                    cache: 1,
                    begin: 0,
                    end: 1
                },
                5
            )
            .is_err()
        );
    }
    assert_eq!(0, fake.projects);
    fake.wrong_dtype = true;
    let ops = &mut fake as &mut dyn Ops;
    assert!(
        execution::forward(
            ops,
            &g,
            &Preparation {
                mode: Mode::Bf16Reference,
                ..Preparation::default()
            },
            Context {
                cache: 1,
                begin: 0,
                end: 1
            },
            5
        )
        .is_err()
    );
}

/// Selector conditions descendants on parent tokens and shifts the native
/// verify root exactly once (upstream execution_test.zig's fifth test).
#[test]
fn selector_conditions_descendants_on_parent_tokens() {
    let mut store = Store::init();
    let c = fixtures::toy();
    // the conditional codebooks' pinned rows (the shard's bytes before the
    // graph borrows them)
    for (name, row, bits) in [
        ("candidate_selector.predecessor_codebook", 3usize, 0x3f80u16),
        ("candidate_selector.predecessor_codebook", 1, 0x3f80),
        ("candidate_selector.predecessor_codebook", 2, 0xbf80),
        ("candidate_selector.successor_codebook", 1, 0x3f80),
        ("candidate_selector.successor_codebook", 2, 0x4000),
    ] {
        let offset = row * c.rank as usize * 2;
        store.patch(name, offset, &bits.to_le_bytes());
    }
    let g = store.graph();
    let mut fake = Fake::new();
    let p = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let mut lattice = {
        let ops = &mut fake as &mut dyn Ops;
        execution::forward(
            ops,
            &g,
            &p,
            Context {
                cache: 1,
                begin: 0,
                end: 1,
            },
            3,
        )
        .unwrap()
    };
    for d in 0..lattice.depth as usize {
        lattice.projected[d * lattice.rank as usize] = 1.0;
    }
    let options = selector::Options {
        nodes: 15,
        children: 1,
        edge: 1.0,
        tau: 1.0,
        ..selector::Options::default()
    };
    let tree = selector::propose(&g, &lattice, 3, 2, &options).unwrap();
    assert_eq!(&[2, 1, 2, 1, 2, 1, 2], &tree.tokens[..]);
    assert_eq!(&[-1, 0, 1, 2, 3, 4, 5], &tree.parents[..]);
    let parents = tree.verify_parents().unwrap();
    assert_eq!(&[-1, 0, 1, 2, 3, 4, 5, 6], &parents[..]);
}

/// Forward sink retains the complete checked schedule without host lattice
/// readback (upstream execution_test.zig's sixth test).
#[test]
fn forward_sink_retains_the_complete_schedule() {
    let store = Store::init();
    let graph = store.graph();
    let mut fake = Fake::new();
    let called = std::cell::Cell::new(false);
    {
        let ops = &mut fake as &mut dyn Ops;
        let mut sink = |frame: u64, output: execution::Output, c: &Config| {
            assert!(frame != 0);
            output
                .head
                .logits
                .check(c.depth(), c.vocab, DType::BF16)
                .unwrap();
            output
                .projected
                .check(c.depth(), c.rank, DType::BF16)
                .unwrap();
            called.set(true);
            Ok(())
        };
        execution::forward_to(
            ops,
            &graph,
            &Preparation {
                mode: Mode::Bf16Reference,
                ..Preparation::default()
            },
            Context {
                cache: 1,
                begin: 0,
                end: 2,
            },
            5,
            &mut sink,
        )
        .unwrap();
    }
    assert!(called.get());
    assert_eq!(20, fake.convolutions);
    assert_eq!(5, fake.attends);
}

/// Normalized sibling ties preserve candidate order before heap token
/// tie-breaking (upstream execution_test.zig's seventh test).
#[test]
fn normalized_sibling_ties_preserve_candidate_order() {
    let store = Store::init();
    let graph = store.graph();
    let mut fake = Fake::new();
    let c = fixtures::toy();
    let mut lattice = fake
        .lattice_for(
            View {
                handle: 1,
                rows: 7,
                width: c.rank,
                stride: c.rank,
                dtype: DType::BF16,
            },
            &c,
        )
        .unwrap();
    for (i, id) in lattice.candidates.iter_mut().enumerate() {
        *id = (lattice.topk as usize - i % lattice.topk as usize) as u32;
    }
    let options = selector::Options {
        nodes: 1,
        children: 1,
        edge: 0.0,
        ..selector::Options::default()
    };
    let tree = selector::propose(&graph, &lattice, 3, 2, &options).unwrap();
    assert_eq!(lattice.topk, tree.tokens[0]);
}

/// Runtime blocks 2..=16 preserve checkpoint block 8 and uninterrupted
/// convolution geometry (upstream execution_test.zig's eighth test).
#[test]
fn runtime_blocks_preserve_checkpoint_block() {
    let store = Store::init();
    let graph = store.graph();
    for block in 2..17u32 {
        let mut fake = Fake::new();
        let lattice = {
            let ops = &mut fake as &mut dyn Ops;
            execution::forward_block(
                ops,
                &graph,
                &Preparation {
                    mode: Mode::Bf16Reference,
                    ..Preparation::default()
                },
                Context {
                    cache: 1,
                    begin: 0,
                    end: 2,
                },
                5,
                block,
            )
            .unwrap()
        };
        assert_eq!(block - 1, lattice.depth);
        assert_eq!(8, graph.config.block);
        assert_eq!(20, fake.convolutions);
        for i in 0..block as usize {
            assert_eq!(if i == 0 { 5 } else { 63 }, fake.ids[i]);
            assert_eq!(i as u64 + 2, fake.positions[i]);
        }
    }
    for block in [0u32, 1, 17] {
        let mut fake = Fake::new();
        let ops = &mut fake as &mut dyn Ops;
        assert!(
            execution::forward_block(
                ops,
                &graph,
                &Preparation {
                    mode: Mode::Bf16Reference,
                    ..Preparation::default()
                },
                Context {
                    cache: 1,
                    begin: 0,
                    end: 2
                },
                5,
                block,
            )
            .is_err()
        );
        assert_eq!(0, fake.projects);
    }
}

/// Tiny conditional score differences collapse before sibling selection
/// (upstream execution_test.zig's ninth test).
#[test]
fn tiny_conditional_score_differences_collapse() {
    let mut store = Store::init();
    let c = fixtures::toy();
    // the collapsed conditional scores (upstream's post-load writes)
    store.patch(
        "candidate_selector.predecessor_codebook",
        3 * c.rank as usize * 2,
        &0x3f80u16.to_le_bytes(),
    );
    for id in 0..16usize {
        let value = id as f32;
        let bits = (value.to_bits() >> 16) as u16;
        store.patch(
            "candidate_selector.successor_codebook",
            id * c.rank as usize * 2,
            &bits.to_le_bytes(),
        );
    }
    let mut graph = store.graph();
    graph.config.topk = 16;
    let mut fake = Fake::new();
    let mut lattice = fake
        .lattice_for(
            View {
                handle: 1,
                rows: 1,
                width: graph.config.rank,
                stride: graph.config.rank,
                dtype: DType::BF16,
            },
            &graph.config,
        )
        .unwrap();
    for (i, id) in lattice.candidates.iter_mut().enumerate() {
        *id = i as u32;
    }
    lattice.projected[0] = f32::from_bits((127 - 60) << 23); // 2^-60
    let options = selector::Options {
        nodes: 4,
        children: 4,
        ..selector::Options::default()
    };
    let tree = selector::propose(&graph, &lattice, 3, 2, &options).unwrap();
    assert_eq!(&[0, 1, 2, 3], &tree.tokens[..]);
    assert_eq!(&[-1, -1, -1, -1], &tree.parents[..]);
}

/// Window: 31 selected nodes fit a 32-row verify from the existing drafter
/// lattice (upstream execution_test.zig:307).
#[test]
fn window_31_selected_nodes_fit_a_32_row_verify() {
    let store = Store::init();
    let graph = store.graph();
    let mut fake = Fake::new();
    let p = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let lattice = {
        let ops = &mut fake as &mut dyn Ops;
        execution::forward(
            ops,
            &graph,
            &p,
            Context {
                cache: 1,
                begin: 0,
                end: 1,
            },
            3,
        )
        .unwrap()
    };
    let options = selector::Options {
        nodes: 31,
        children: 2,
        ..selector::Options::default()
    };
    let tree = selector::propose(&graph, &lattice, 3, 2, &options).unwrap();
    assert_eq!(31, tree.tokens.len());
    let parents = tree.verify_parents().unwrap();
    assert_eq!(32, parents.len());
    for (offset, &parent) in parents[1..].iter().enumerate() {
        let i = (offset + 1) as i32;
        assert!(parent >= 0 && parent < i);
    }
}

/// Window: 63-node tree includes all sixteen likely siblings from the same
/// masked block (upstream execution_test.zig:325).
#[test]
fn window_63_node_tree_includes_sixteen_siblings() {
    let store = Store::init();
    let mut graph = store.graph();
    graph.config.topk = 16;
    let mut fake = Fake::new();
    let p = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let lattice = {
        let ops = &mut fake as &mut dyn Ops;
        execution::forward(
            ops,
            &graph,
            &p,
            Context {
                cache: 1,
                begin: 0,
                end: 1,
            },
            3,
        )
        .unwrap()
    };
    let options = selector::Options {
        nodes: 63,
        children: 16,
        ..selector::Options::default()
    };
    let tree = selector::propose(&graph, &lattice, 3, 2, &options).unwrap();
    assert_eq!(63, tree.tokens.len());
    let roots = tree.parents.iter().filter(|&&parent| parent == -1).count();
    assert_eq!(16, roots);
    let parents = tree.verify_parents().unwrap();
    assert_eq!(64, parents.len());
    for (offset, &parent) in parents[1..].iter().enumerate() {
        let i = (offset + 1) as i32;
        assert!(parent >= 0 && parent < i);
    }
    assert_eq!(7, lattice.depth);
}

/// Window: priced siblings match exhaustive expected accepted tokens per
/// measured ms (upstream execution_test.zig:348).
#[test]
fn window_priced_siblings_match_exhaustive_expected_tokens() {
    let store = Store::init();
    let graph = store.graph();
    let mut fake = Fake::new();
    let mut lattice = fake
        .lattice_for(
            View {
                handle: 1,
                rows: 2,
                width: graph.config.rank,
                stride: graph.config.rank,
                dtype: DType::BF16,
            },
            &graph.config,
        )
        .unwrap();
    for row in 0..2usize {
        lattice.unary[row * 2] = (0.6f64).ln() as f32;
        lattice.unary[row * 2 + 1] = (0.4f64).ln() as f32;
    }
    let costs = [1.0f64, 1.01, 1.02, 1.1, 2.5, 4.0, 5.0];
    let options = selector::Options {
        nodes: 6,
        children: 2,
        edge: 0.0,
        tau: 1.0,
        costs: &costs,
        ..selector::Options::default()
    };
    let tree = selector::propose(&graph, &lattice, 3, 2, &options).unwrap();
    let x = f64::from(lattice.unary[0]).exp();
    let y = f64::from(lattice.unary[1]).exp();
    let p0 = x / (x + y);
    let p1 = y / (x + y);
    let mass = [p0, p1, p0 * p0, p0 * p1, p1 * p0, p1 * p1];
    let parents = [-1i32, -1, 0, 0, 1, 1];
    let mut best = 0.0f64;
    let mut best_count = 0usize;
    for subset in 0..64usize {
        let mut expected = 1.0f64;
        let mut count = 0usize;
        let mut closed = true;
        for (i, (parent, probability)) in parents.iter().zip(mass.iter()).enumerate() {
            if subset & (1usize << i) == 0 {
                continue;
            }
            if *parent >= 0 && subset & (1usize << *parent as usize) == 0 {
                closed = false;
            }
            expected += *probability;
            count += 1;
        }
        if closed && expected / costs[count] > best {
            best = expected / costs[count];
            best_count = count;
        }
    }
    assert_eq!(3, best_count);
    assert_eq!(best_count, tree.tokens.len());
    let mut expected = 1.0f64;
    for &score in &tree.scores {
        expected += score.exp();
    }
    assert!((best - expected / costs[tree.tokens.len()]).abs() < 1e-12);
    let short = &costs[..6];
    assert!(matches!(
        selector::propose(
            &graph,
            &lattice,
            3,
            2,
            &selector::Options {
                nodes: 6,
                costs: short,
                ..selector::Options::default()
            }
        ),
        Err(selector::Error::BadDraftCosts)
    ));
    let mut invalid = costs;
    invalid[2] = f64::NAN;
    assert!(matches!(
        selector::propose(
            &graph,
            &lattice,
            3,
            2,
            &selector::Options {
                nodes: 6,
                costs: &invalid,
                ..selector::Options::default()
            }
        ),
        Err(selector::Error::BadDraftCosts)
    ));
    invalid[2] = 0.0;
    assert!(matches!(
        selector::propose(
            &graph,
            &lattice,
            3,
            2,
            &selector::Options {
                nodes: 6,
                costs: &invalid,
                ..selector::Options::default()
            }
        ),
        Err(selector::Error::BadDraftCosts)
    ));
}

struct Favour {
    token: u32,
    seen: std::cell::Cell<u64>,
}

impl selector::Noise for Favour {
    fn draw(&self, position: u64, token: u32) -> Result<f64, selector::Error> {
        self.seen.set(self.seen.get() + 1);
        Ok(if position == 2 && token == self.token {
            64.0
        } else {
            0.0
        })
    }
}

/// Window: a sampled proposal's selection ranks its roots with the draw's
/// noise (upstream execution_test.zig:410).
#[test]
fn window_sampled_proposal_ranks_roots_with_draw_noise() {
    let store = Store::init();
    let mut graph = store.graph();
    graph.config.topk = 16;
    let mut fake = Fake::new();
    let lattice = fake
        .lattice_for(
            View {
                handle: 1,
                rows: 2,
                width: graph.config.rank,
                stride: graph.config.rank,
                dtype: DType::BF16,
            },
            &graph.config,
        )
        .unwrap();
    let prices = [1.0f64; 16];
    let plain = selector::propose(
        &graph,
        &lattice,
        3,
        2,
        &selector::selection(&selector::Proposal {
            pending: 3,
            nodes: 15,
            costs: &prices,
            ..selector::Proposal::default()
        }),
    )
    .unwrap();
    let mut last = plain.tokens[0];
    for (&token, &parent) in plain.tokens.iter().zip(plain.parents.iter()) {
        if parent == -1 {
            last = token;
        }
    }
    assert!(last != plain.tokens[0]);
    let favour = Favour {
        token: last,
        seen: std::cell::Cell::new(0),
    };
    let sampled = selector::selection(&selector::Proposal {
        pending: 3,
        nodes: 15,
        costs: &prices,
        noise: Some(&favour),
        temperature: 0.5,
        ..selector::Proposal::default()
    });
    assert_eq!(0.5, sampled.temperature);
    let tree = selector::propose(&graph, &lattice, 3, 2, &sampled).unwrap();
    assert!(favour.seen.get() > 0);
    assert_eq!(last, tree.tokens[0]);
    assert_eq!(-1, tree.parents[0]);
}

/// Window: lone callback retains the lane's wide sibling candidates
/// (upstream execution_test.zig:440).
#[test]
fn window_lone_callback_retains_wide_siblings() {
    let store = Store::init();
    let mut graph = store.graph();
    graph.config.topk = 16;
    let mut fake = Fake::new();
    let lattice = fake
        .lattice_for(
            View {
                handle: 1,
                rows: 2,
                width: graph.config.rank,
                stride: graph.config.rank,
                dtype: DType::BF16,
            },
            &graph.config,
        )
        .unwrap();
    let prices = [1.0f64; 16];
    let serial = selector::propose(&graph, &lattice, 3, 2, &selector::lone_selection(15)).unwrap();
    let lane = selector::propose(
        &graph,
        &lattice,
        3,
        2,
        &selector::selection(&selector::Proposal {
            pending: 3,
            nodes: 15,
            costs: &prices,
            ..selector::Proposal::default()
        }),
    )
    .unwrap();
    let legacy = selector::propose(
        &graph,
        &lattice,
        3,
        2,
        &selector::Options {
            nodes: 15,
            ..selector::Options::default()
        },
    )
    .unwrap();
    assert_eq!(lane.tokens, serial.tokens);
    assert_eq!(lane.parents, serial.parents);
    assert_eq!(lane.scores, serial.scores);
    let roots = serial
        .parents
        .iter()
        .filter(|&&parent| parent == -1)
        .count();
    let old_roots = legacy
        .parents
        .iter()
        .filter(|&&parent| parent == -1)
        .count();
    assert_eq!(15, roots);
    assert_eq!(4, old_roots);
}

/// Window: common-core proposals retain candidates for calibrated window
/// pricing (upstream execution_test.zig:470).
#[test]
fn window_common_core_proposals_retain_candidates() {
    let store = Store::init();
    let graph = store.graph();
    let mut fake = Fake::new();
    let lattice = fake
        .lattice_for(
            View {
                handle: 1,
                rows: 2,
                width: graph.config.rank,
                stride: graph.config.rank,
                dtype: DType::BF16,
            },
            &graph.config,
        )
        .unwrap();
    let prices = [1.0f64, 1.7, 3.0, 4.0, 4.0, 4.0, 4.0];
    let options = selector::selection(&selector::Proposal {
        pending: 3,
        nodes: 6,
        costs: &prices,
        ..selector::Proposal::default()
    });
    let tree = selector::propose(&graph, &lattice, 3, 2, &options).unwrap();
    let calibrated = [0.99f64, 0.01, 0.495, 0.495, 0.005, 0.005];
    let mut expected = 1.0f64;
    let mut rate = 1.0f64;
    let mut best = 0usize;
    for (i, &chance) in calibrated[..tree.tokens.len()].iter().enumerate() {
        expected += chance;
        if expected / prices[i + 1] > rate {
            rate = expected / prices[i + 1];
            best = i + 1;
        }
    }
    assert_eq!(1, best);
    assert_eq!(6, tree.tokens.len());
    let parents = tree.verify_parents().unwrap();
    assert_eq!(7, parents.len());
    let standalone = selector::selection(&selector::Proposal {
        pending: 3,
        nodes: 6,
        costs: &prices,
        defer_price: false,
        ..selector::Proposal::default()
    });
    let local = selector::propose(&graph, &lattice, 3, 2, &standalone).unwrap();
    assert_eq!(0, local.tokens.len());
}
