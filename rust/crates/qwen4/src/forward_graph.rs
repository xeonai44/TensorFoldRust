//! A shared HC/GDN/QSA/PLE layer graph; dense and routed feed-forwards
//! differ at one owned boundary.
//!
//! Port of `zig/src/families/flashnext/forward_graph.zig` (70 lines) over the
//! [`Ops`] and [`State`] traits (upstream's two `anytype` values; the
//! backend owns tensors, queued work and per-stream state, and the graph
//! never synchronizes or schedules).

/// A layer's attention kind (upstream forward_graph.zig:3 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    LinearAttention,
    IndexedAttention,
}

/// A layer's feed-forward shape (upstream forward_graph.zig:4
/// FeedForward).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedForward {
    Dense,
    Routed,
}

/// One layer of the graph (upstream forward_graph.zig:5 Layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub kind: Kind,
    pub ple: bool,
    pub feed_forward: FeedForward,
}

/// The graph's admitted geometry (upstream forward_graph.zig:6 Geometry).
#[derive(Clone, Copy, Debug)]
pub struct Geometry<'a> {
    pub hidden: usize,
    pub streams: usize,
    pub lowrank: usize,
    pub vocab: usize,
    pub intermediate: usize,
    pub eps: f32,
    pub layers: &'a [Layer],
}

/// The graph's own refusals (upstream's error set; the backend's ride the
/// [`Ops::Error`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphError {
    EmptyForward,
    InvalidGraph,
    WrongStateLayout,
    TokenOutOfRange,
    InvalidDenseWidth,
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GraphError::EmptyForward => "EmptyForward",
            GraphError::InvalidGraph => "InvalidGraph",
            GraphError::WrongStateLayout => "WrongStateLayout",
            GraphError::TokenOutOfRange => "TokenOutOfRange",
            GraphError::InvalidDenseWidth => "InvalidDenseWidth",
        })
    }
}

impl std::error::Error for GraphError {}

/// The per-stream state the graph admits against and advances (upstream's
/// `state: anytype` and its four calls).
pub trait State {
    type Error;
    /// The layout's layer count.
    fn layers(&self) -> usize;
    /// Room for `rows` more positions, or the refusal.
    fn admit(&mut self, rows: usize) -> Result<(), Self::Error>;
    /// The tokens committed.
    fn advanced(&mut self, tokens: &[u32]);
    /// A write may be queued: the state's later uses are invalid.
    fn poison(&mut self);
}

/// The overlapping boundary a hyper-connection serves (upstream
/// forward_graph.zig:48 Boundary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    Attention,
    Mlp,
    Readout,
}

/// A hyper-connection or dense projection (upstream forward_graph.zig:49
/// Projection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Down,
    Up,
    Inject,
    Gate,
    Value,
    Output,
}

/// The backend's operations the graph sequences (upstream's `o: anytype`
/// and every call it makes).
pub trait Ops {
    type Tensor: Copy;
    type Error: From<GraphError>;
    type State: State;

    fn embed(
        &mut self,
        tokens: &[u32],
        hidden: usize,
        streams: usize,
    ) -> Result<Self::Tensor, Self::Error>;
    fn ple(
        &mut self,
        layer: usize,
        state: &mut Self::State,
        tokens: &[u32],
        h: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn hc_norm(
        &mut self,
        layer: usize,
        boundary: Boundary,
        h: Self::Tensor,
        hidden: usize,
        eps: f32,
    ) -> Result<Self::Tensor, Self::Error>;
    fn hc_project(
        &mut self,
        layer: usize,
        boundary: Boundary,
        projection: Projection,
        x: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn hc_activate(
        &mut self,
        down: Self::Tensor,
        streams: usize,
    ) -> Result<Self::Tensor, Self::Error>;
    fn hc_mix(
        &mut self,
        up: Self::Tensor,
        normed: Self::Tensor,
        streams: usize,
    ) -> Result<Self::Tensor, Self::Error>;
    fn hc_injection(
        &mut self,
        projected: Self::Tensor,
        streams: usize,
    ) -> Result<Self::Tensor, Self::Error>;
    fn delta(
        &mut self,
        layer: usize,
        state: &mut Self::State,
        mixed: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn indexed(
        &mut self,
        layer: usize,
        state: &mut Self::State,
        mixed: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn writeback(
        &mut self,
        h: Self::Tensor,
        branch: Self::Tensor,
        injection: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn routed(
        &mut self,
        layer: usize,
        mixed: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn dense_project(
        &mut self,
        layer: usize,
        projection: Projection,
        x: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn swiglu(
        &mut self,
        gate: Self::Tensor,
        up: Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;
    fn head(&mut self, readout: Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// The optional per-layer tail (upstream's `@hasDecl(.., "finishLayer")`).
    fn finish_layer(&mut self, _h: Self::Tensor) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// One boundary's mixed value and its injection (upstream
/// forward_graph.zig:50 Mixed).
struct Mixed<T> {
    mixed: T,
    injection: Option<T>,
}

/// Run `tokens` through every layer and the head (upstream
/// forward_graph.zig:17 forward). Admission is complete before the first
/// operation can queue a write; a failure after it poisons the state.
pub fn forward<O: Ops>(
    o: &mut O,
    g: Geometry<'_>,
    state: &mut O::State,
    tokens: &[u32],
) -> Result<O::Tensor, O::Error>
where
    O::Error: From<<O::State as State>::Error>,
{
    if tokens.is_empty() {
        return Err(GraphError::EmptyForward.into());
    }
    if g.hidden == 0 || g.streams < 2 || g.lowrank == 0 || g.layers.is_empty() {
        return Err(GraphError::InvalidGraph.into());
    }
    if state.layers() != g.layers.len() {
        return Err(GraphError::WrongStateLayout.into());
    }
    for token in tokens {
        if *token as usize >= g.vocab {
            return Err(GraphError::TokenOutOfRange.into());
        }
    }
    // Admission is complete before the first operation can queue a write.
    state.admit(tokens.len()).map_err(O::Error::from)?;
    let outcome = walk(o, &g, state, tokens);
    if outcome.is_err() {
        // the errdefer state.poison()
        state.poison();
    }
    outcome
}

/// The admitted body of [`forward`].
fn walk<O: Ops>(
    o: &mut O,
    g: &Geometry<'_>,
    state: &mut O::State,
    tokens: &[u32],
) -> Result<O::Tensor, O::Error> {
    let mut h = o.embed(tokens, g.hidden, g.streams)?;
    for (i, layer) in g.layers.iter().enumerate() {
        if layer.ple {
            h = o.ple(i, state, tokens, h)?;
        }
        let attention = hyper(o, g, i, Boundary::Attention, h, true)?;
        let branch = match layer.kind {
            Kind::LinearAttention => o.delta(i, state, attention.mixed)?,
            Kind::IndexedAttention => o.indexed(i, state, attention.mixed)?,
        };
        h = o.writeback(h, branch, attention.injection.expect("injected"))?;
        let mlp = hyper(o, g, i, Boundary::Mlp, h, true)?;
        let y = match layer.feed_forward {
            FeedForward::Dense => dense(o, g, i, mlp.mixed)?,
            FeedForward::Routed => o.routed(i, mlp.mixed)?,
        };
        h = o.writeback(h, y, mlp.injection.expect("injected"))?;
        o.finish_layer(h)?;
    }
    let readout = hyper(o, g, 0, Boundary::Readout, h, false)?;
    let logits = o.head(readout.mixed)?;
    state.advanced(tokens);
    Ok(logits)
}

/// One boundary's hyper-connection walk (upstream forward_graph.zig:53
/// hyper).
fn hyper<O: Ops>(
    o: &mut O,
    g: &Geometry<'_>,
    layer: usize,
    boundary: Boundary,
    h: O::Tensor,
    inject: bool,
) -> Result<Mixed<O::Tensor>, O::Error> {
    let normed = o.hc_norm(layer, boundary, h, g.hidden, g.eps)?;
    let down = o.hc_project(layer, boundary, Projection::Down, normed)?;
    let low = o.hc_activate(down, g.streams)?;
    let up = o.hc_project(layer, boundary, Projection::Up, low)?;
    let mixed = o.hc_mix(up, normed, g.streams)?;
    let injection = if inject {
        let projected = o.hc_project(layer, boundary, Projection::Inject, normed)?;
        Some(o.hc_injection(projected, g.streams)?)
    } else {
        None
    };
    Ok(Mixed { mixed, injection })
}

/// Every dense target/draft row uses the same projections and BF16
/// activation seam at every prompt cut (upstream forward_graph.zig:64
/// dense).
pub fn dense<O: Ops>(
    o: &mut O,
    g: &Geometry<'_>,
    layer: usize,
    x: O::Tensor,
) -> Result<O::Tensor, O::Error> {
    if g.intermediate == 0 {
        return Err(GraphError::InvalidDenseWidth.into());
    }
    let gate = o.dense_project(layer, Projection::Gate, x)?;
    let up = o.dense_project(layer, Projection::Value, x)?;
    let act = o.swiglu(gate, up)?;
    o.dense_project(layer, Projection::Output, act)
}
