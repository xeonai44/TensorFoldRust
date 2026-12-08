//! Recording the shared graph proves layer ownership and pre-write refusal,
//! not GPU arithmetic.
//!
//! Port of `zig/src/families/qwen4/graph_test.zig` (148 lines): a fake
//! backend records every operation the graph sequences, and a planted
//! failure proves the state's poisoning.

use tensorfold_qwen4::config::Config;
use tensorfold_qwen4::fields::Problem;
use tensorfold_flashnext::forward_graph::{
    self, Boundary, Geometry, Layer, Projection, State,
};
use tensorfold_qwen4::graph;

fn tiny() -> Config {
    let bytes = include_str!("fixtures/tiny-dense.json");
    let mut p = Problem::new();
    tensorfold_qwen4::config::parse(bytes.as_bytes(), &mut p).expect("the fixture admits")
}

/// The test state (upstream graph_test.zig:7 State): two layers, a position
/// and a capacity, poisoned after a refused write.
#[derive(Default)]
struct TestState {
    n: usize,
    pos: usize,
    cap: usize,
    poisoned: bool,
}

impl TestState {
    fn new() -> TestState {
        TestState {
            n: 2,
            pos: 0,
            cap: 64,
            poisoned: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StateError {
    Poisoned,
    ContextFull,
}

impl State for TestState {
    type Error = StateError;

    fn layers(&self) -> usize {
        self.n
    }

    fn admit(&mut self, rows: usize) -> Result<(), StateError> {
        if self.poisoned {
            return Err(StateError::Poisoned);
        }
        if rows > self.cap - self.pos {
            return Err(StateError::ContextFull);
        }
        Ok(())
    }

    fn advanced(&mut self, tokens: &[u32]) {
        self.pos += tokens.len();
    }

    fn poison(&mut self) {
        self.poisoned = true;
    }
}

/// The one error the fake joins (upstream's anyerror): the graph's, the
/// state's, and a planted device failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TestError {
    Graph(forward_graph::GraphError),
    State(StateError),
    PlantedDeviceFailure,
}

impl From<forward_graph::GraphError> for TestError {
    fn from(e: forward_graph::GraphError) -> Self {
        TestError::Graph(e)
    }
}

impl From<StateError> for TestError {
    fn from(e: StateError) -> Self {
        TestError::State(e)
    }
}

/// The recorded operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Embed,
    Ple,
    HcNorm,
    HcDown,
    HcActivate,
    HcUp,
    HcMix,
    HcInject,
    HcGates,
    Delta,
    Indexed,
    Writeback,
    Gate,
    Value,
    Swiglu,
    Output,
    Head,
    Routed,
}

/// The recording backend (upstream graph_test.zig:27 Ops).
struct TestOps {
    events: Vec<Event>,
    fail: Option<Event>,
}

impl TestOps {
    fn new() -> TestOps {
        TestOps {
            events: Vec::new(),
            fail: None,
        }
    }

    fn event(&mut self, e: Event) -> Result<usize, TestError> {
        if self.fail == Some(e) {
            return Err(TestError::PlantedDeviceFailure);
        }
        self.events.push(e);
        Ok(self.events.len())
    }

    fn count(&self, e: Event) -> usize {
        self.events.iter().filter(|x| **x == e).count()
    }
}

impl forward_graph::Ops for TestOps {
    type Tensor = usize;
    type Error = TestError;
    type State = TestState;

    fn embed(&mut self, _t: &[u32], _h: usize, _s: usize) -> Result<usize, TestError> {
        self.event(Event::Embed)
    }
    fn ple(&mut self, i: usize, _s: &mut TestState, _t: &[u32], _h: usize) -> Result<usize, TestError> {
        assert_eq!(i, 0, "the fixture's PLE layer is the first");
        self.event(Event::Ple)
    }
    fn hc_norm(&mut self, _l: usize, _b: Boundary, _h: usize, _hidden: usize, _eps: f32) -> Result<usize, TestError> {
        self.event(Event::HcNorm)
    }
    fn hc_project(&mut self, _l: usize, _b: Boundary, p: Projection, _x: usize) -> Result<usize, TestError> {
        self.event(match p {
            Projection::Down => Event::HcDown,
            Projection::Up => Event::HcUp,
            Projection::Inject => Event::HcInject,
            _ => unreachable!("the hyper walk asks down/up/inject only"),
        })
    }
    fn hc_activate(&mut self, _d: usize, _s: usize) -> Result<usize, TestError> {
        self.event(Event::HcActivate)
    }
    fn hc_mix(&mut self, _u: usize, _n: usize, _s: usize) -> Result<usize, TestError> {
        self.event(Event::HcMix)
    }
    fn hc_injection(&mut self, _p: usize, _s: usize) -> Result<usize, TestError> {
        self.event(Event::HcGates)
    }
    fn delta(&mut self, i: usize, _s: &mut TestState, _m: usize) -> Result<usize, TestError> {
        assert_eq!(i, 0);
        self.event(Event::Delta)
    }
    fn indexed(&mut self, i: usize, _s: &mut TestState, _m: usize) -> Result<usize, TestError> {
        assert_eq!(i, 1);
        self.event(Event::Indexed)
    }
    fn writeback(&mut self, _h: usize, _b: usize, _i: usize) -> Result<usize, TestError> {
        self.event(Event::Writeback)
    }
    fn dense_project(&mut self, _l: usize, p: Projection, _x: usize) -> Result<usize, TestError> {
        self.event(match p {
            Projection::Gate => Event::Gate,
            Projection::Value => Event::Value,
            Projection::Output => Event::Output,
            _ => unreachable!("the dense walk asks gate/value/output only"),
        })
    }
    fn swiglu(&mut self, _g: usize, _u: usize) -> Result<usize, TestError> {
        self.event(Event::Swiglu)
    }
    fn head(&mut self, _r: usize) -> Result<usize, TestError> {
        self.event(Event::Head)
    }
    fn routed(&mut self, _l: usize, _m: usize) -> Result<usize, TestError> {
        self.event(Event::Routed)
    }
}

#[test]
fn same_shared_layer_ordering_dense_mlp_replaces_only_routed_boundary() {
    // upstream graph_test.zig:94's test
    let c = tiny();
    let mut storage = [Layer {
        kind: forward_graph::Kind::LinearAttention,
        ple: false,
        feed_forward: forward_graph::FeedForward::Dense,
    }; 2];
    let mut state = TestState::new();
    let mut o = TestOps::new();
    // the geometry borrows the storage for its walk; it ends before the
    // routed relayout below (upstream's pointer aliases under no checker)
    {
        let ls = graph::layers(&c, &mut storage).unwrap();
        let g = graph::geometry(&c, ls).unwrap();
        let _ = graph::forward(&mut o, g, &mut state, &[3, 5, 8]).unwrap();
    }
    assert_eq!(state.pos, 3);
    assert!(!state.poisoned);
    assert_eq!(o.events[0], Event::Embed);
    assert_eq!(o.events[1], Event::Ple);
    assert_eq!(*o.events.last().unwrap(), Event::Head);
    for e in [Event::Delta, Event::Indexed, Event::Ple, Event::Head] {
        assert_eq!(o.count(e), 1, "{e:?}");
    }
    for e in [Event::Gate, Event::Value, Event::Swiglu, Event::Output] {
        assert_eq!(o.count(e), 2, "{e:?}");
    }
    assert_eq!(o.count(Event::Routed), 0);
    assert_eq!(o.count(Event::Writeback), 4);
    assert_eq!(o.count(Event::HcNorm), 5);
    // the routed layout drives the routed boundary, and the adapter
    // refuses a layout its config does not declare
    storage[0].feed_forward = forward_graph::FeedForward::Routed;
    storage[1].feed_forward = forward_graph::FeedForward::Routed;
    let mut routed_ops = TestOps::new();
    let mut routed_state = TestState::new();
    let routed_graph = {
        Geometry {
            hidden: c.hidden,
            streams: c.streams,
            lowrank: c.lowrank,
            vocab: c.vocab,
            intermediate: c.intermediate,
            eps: c.eps,
            layers: &storage,
        }
    };
    let _ = forward_graph::forward(&mut routed_ops, routed_graph, &mut routed_state, &[3, 5, 8])
        .unwrap();
    assert_eq!(routed_ops.count(Event::Routed), 2);
    assert_eq!(
        graph::geometry(&c, &storage).err(),
        Some(graph::LayoutError::RoutedQwen4Layer)
    );
}

#[test]
fn malformed_state_is_refused_before_operations_and_queued_failures_poison_it() {
    // upstream graph_test.zig:125's test
    let c = tiny();
    let mut storage = [Layer {
        kind: forward_graph::Kind::LinearAttention,
        ple: false,
        feed_forward: forward_graph::FeedForward::Dense,
    }; 2];
    let g = graph::geometry(&c, graph::layers(&c, &mut storage).unwrap()).unwrap();
    let mut o = TestOps::new();
    let mut state = TestState {
        cap: 2,
        ..TestState::new()
    };
    assert_eq!(
        graph::forward(&mut o, g, &mut state, &[3, 5, 8]).err(),
        Some(TestError::State(StateError::ContextFull))
    );
    assert_eq!(o.events.len(), 0);
    assert_eq!(
        graph::forward(&mut o, g, &mut state, &[32]).err(),
        Some(TestError::Graph(forward_graph::GraphError::TokenOutOfRange))
    );
    assert_eq!(o.events.len(), 0);
    state.n = 1;
    assert_eq!(
        graph::forward(&mut o, g, &mut state, &[3]).err(),
        Some(TestError::Graph(forward_graph::GraphError::WrongStateLayout))
    );
    assert_eq!(o.events.len(), 0);
    state = TestState::new();
    o.fail = Some(Event::Swiglu);
    assert_eq!(
        graph::forward(&mut o, g, &mut state, &[3]).err(),
        Some(TestError::PlantedDeviceFailure)
    );
    assert!(state.poisoned);
    assert_eq!(state.pos, 0);
    let n = o.events.len();
    assert_eq!(
        graph::forward(&mut o, g, &mut state, &[3]).err(),
        Some(TestError::State(StateError::Poisoned))
    );
    assert_eq!(o.events.len(), n);
}
