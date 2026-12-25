//! f64 Mini reference: f32 sums/combine ascend (A12), bf16 experts/acts
//! (A1/A2), f32 F/G (A7), postdot scale (A14); casts round.
//!
//! Port of `zig/src/families/inkling2/loop_model.zig` (464 lines) and its
//! walk `loop_model_test.zig` (214 lines).

use crate::bf16_round;

pub const HIDDEN_SIZE: usize = 2304;
pub const GATE_RANK: usize = 64;
pub const PHYSICAL_LAYERS: usize = 24;
pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const CORE_LAYERS: usize = CORE_END - CORE_START;
pub const NUM_PASSES: usize = 3;
pub const VISIT_COUNT: usize = 48;
pub const MESSAGE_ROLES: usize = 4;
pub const RMS_EPS: f64 = 1e-6;

/// The shape refusals (upstream's `error.BadShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeError {
    BadShape,
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadShape")
    }
}

impl std::error::Error for ShapeError {}

/// The visit refusals (upstream's `error.BadVisit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisitError {
    BadVisit,
}

impl std::fmt::Display for VisitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadVisit")
    }
}

impl std::error::Error for VisitError {}

/// The driver refusals (upstream's `error` set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverError {
    BadShape,
    BadVisit,
    BadDriverState,
    BadSequence,
}

impl std::fmt::Display for DriverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DriverError::BadShape => "BadShape",
            DriverError::BadVisit => "BadVisit",
            DriverError::BadDriverState => "BadDriverState",
            DriverError::BadSequence => "BadSequence",
        })
    }
}

impl std::error::Error for DriverError {}

impl From<ShapeError> for DriverError {
    fn from(_: ShapeError) -> Self {
        DriverError::BadShape
    }
}

impl From<VisitError> for DriverError {
    fn from(_: VisitError) -> Self {
        DriverError::BadVisit
    }
}

fn narrow32(v: f64) -> f32 {
    v as f32
}

fn widen32(v: f32) -> f64 {
    f64::from(v)
}

/// One round to nearest-even bf16; the returned f64 is exactly that bf16 value.
///
/// Upstream: `loop_model.zig:29  pub fn bf16`.
pub fn bf16(v: f64) -> f64 {
    bf16_round::bf16(v)
}

/// rho(x), with an f32 ordered sum of squares and the specified f32
/// mean/rsqrt/multiply.
///
/// Upstream: `loop_model.zig:34  pub fn rms`.
///
/// # Errors
/// [`ShapeError::BadShape`] on a mismatched or non-finite shape.
pub fn rms(x: &[f64], eps: f64, out: &mut [f64]) -> Result<(), ShapeError> {
    if x.is_empty() || out.len() != x.len() || !eps.is_finite() || eps < 0.0 {
        return Err(ShapeError::BadShape);
    }
    let mut squares: f32 = 0.0;
    for v in x {
        let a = narrow32(*v);
        squares += a * a;
    }
    let mean = squares / (x.len() as f32);
    let inverse: f32 = 1.0 / (mean + narrow32(eps)).sqrt();
    for (v, o) in x.iter().zip(out.iter_mut()) {
        *o = widen32(narrow32(*v) * inverse);
    }
    Ok(())
}

/// N_w(x): no bf16 rounding between rho and the weight product, one bf16
/// rounding at the end.
///
/// Upstream: `loop_model.zig:47  pub fn weightedRms`.
///
/// # Errors
/// [`ShapeError::BadShape`] on a mismatched shape.
pub fn weighted_rms(
    x: &[f64],
    weight: &[f64],
    eps: f64,
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), ShapeError> {
    if weight.len() != x.len() || scratch.len() != x.len() {
        return Err(ShapeError::BadShape);
    }
    rms(x, eps, scratch)?;
    for ((v, w), o) in scratch.iter().zip(weight).zip(out.iter_mut()) {
        *o = bf16(widen32(narrow32(*w) * narrow32(*v)));
    }
    Ok(())
}

/// binary32(1/sqrt(H)); in particular Mini's value is binary32(1/48), not a
/// double scale.
///
/// Upstream: `loop_model.zig:54  pub fn residualScale`.
///
/// # Errors
/// [`ShapeError::BadShape`] for zero hidden width.
pub fn residual_scale(hidden: usize) -> Result<f32, ShapeError> {
    if hidden == 0 {
        return Err(ShapeError::BadShape);
    }
    Ok(narrow32(1.0 / (hidden as f64).sqrt()))
}

fn normalize_sources(
    states: &[f64],
    partial: &[f64],
    eps: f64,
    normalized: &mut [f64],
) -> Result<usize, ShapeError> {
    if partial.is_empty() || states.len() % partial.len() != 0 {
        return Err(ShapeError::BadShape);
    }
    let h = partial.len();
    let count = states.len() / h + 1;
    if normalized.len() != count * h {
        return Err(ShapeError::BadShape);
    }
    for i in 0..count - 1 {
        rms(&states[i * h..][..h], eps, &mut normalized[i * h..][..h])?;
    }
    rms(partial, eps, &mut normalized[(count - 1) * h..][..h])?;
    Ok(count)
}

fn retrieve(
    normalized: &[f64],
    query: &[f64],
    out: &mut [f64],
    weights: &mut [f64],
) -> Result<(), ShapeError> {
    if query.is_empty() || out.len() != query.len() || normalized.len() % query.len() != 0 {
        return Err(ShapeError::BadShape);
    }
    let h = query.len();
    let count = normalized.len() / h;
    if count == 0 || weights.len() != count {
        return Err(ShapeError::BadShape);
    }
    let scale = residual_scale(h)?;
    let mut top: f32 = f32::NEG_INFINITY;
    for i in 0..count {
        let mut dot: f32 = 0.0;
        for (q, v) in query.iter().zip(&normalized[i * h..][..h]) {
            dot += narrow32(*q) * narrow32(*v);
        }
        let logit = dot * scale;
        weights[i] = widen32(logit);
        top = top.max(logit);
    }
    let mut denominator: f32 = 0.0;
    for w in weights.iter_mut() {
        let d = narrow32(*w - widen32(top));
        let e = d.exp();
        *w = widen32(e);
        denominator += e;
    }
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for i in 0..count {
        let weight = narrow32(weights[i]) / denominator;
        for (o, v) in out.iter_mut().zip(&normalized[i * h..][..h]) {
            let a = narrow32(*o);
            *o = widen32(a + weight * narrow32(*v));
        }
    }
    Ok(())
}

/// AR_Q(S,p): states[S][H], queries/out[Q][H] row-major; empty S okay,
/// partial last, normalize before attention.
///
/// Upstream: `loop_model.zig:101  pub fn attentionResidual`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched or empty shapes.
pub fn attention_residual(
    states: &[f64],
    partial: &[f64],
    queries: &[f64],
    query_rows: usize,
    eps: f64,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    if partial.is_empty() || query_rows == 0 || states.len() % partial.len() != 0 {
        return Err(ShapeError::BadShape);
    }
    let h = partial.len();
    if queries.len() != query_rows * h || out.len() != queries.len() {
        return Err(ShapeError::BadShape);
    }
    let count = states.len() / h + 1;
    let mut normalized = vec![0f64; count * h];
    let mut weights = vec![0f64; count];
    normalize_sources(states, partial, eps, &mut normalized)?;
    for q in 0..query_rows {
        retrieve(
            &normalized,
            &queries[q * h..][..h],
            &mut out[q * h..][..h],
            &mut weights,
        )?;
    }
    Ok(())
}

/// Upstream: `loop_model.zig:114  pub const MessageRole`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageRole {
    Q = 0,
    K = 1,
    V = 2,
    Mlp = 3,
}

/// The previous pass's B_12 and P_18. No embedding, prelude, or current-pass
/// state is included.
///
/// Upstream: `loop_model.zig:117  pub const MessageBank`.
#[derive(Clone, Copy, Debug)]
pub struct MessageBank<'a> {
    pub block: &'a [f64],
    pub partial: &'a [f64],
}

/// Both checkpoint tensors in their stored row-major layouts: 24 rows by H.
///
/// Upstream: `loop_model.zig:123  pub const MessageQueries`.
#[derive(Clone, Copy, Debug)]
pub struct MessageQueries<'a> {
    pub q_mlp: &'a [f64],
    pub kv: &'a [f64],
}

/// The role enum's upstream spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Q,
    K,
    V,
    Mlp,
}

impl<'a> MessageQueries<'a> {
    /// Core j uses row 2j for q/k and row 2j+1 for mlp/v, in their
    /// respective tensors.
    ///
    /// Upstream: `loop_model.zig:128  pub fn row`.
    ///
    /// # Errors
    /// [`ShapeError::BadShape`] on a mismatched shape or core index.
    pub fn row(&self, core: usize, role: Role, hidden: usize) -> Result<&'a [f64], ShapeError> {
        if core >= CORE_LAYERS
            || hidden == 0
            || self.q_mlp.len() != 2 * CORE_LAYERS * hidden
            || self.kv.len() != 2 * CORE_LAYERS * hidden
        {
            return Err(ShapeError::BadShape);
        }
        let odd = usize::from(matches!(role, Role::Mlp | Role::V));
        let row_index = 2 * core + odd;
        let source = if matches!(role, Role::Q | Role::Mlp) {
            self.q_mlp
        } else {
            self.kv
        };
        Ok(&source[row_index * hidden..][..hidden])
    }

    /// The message role spelling of [`MessageQueries::row`].
    pub fn row_for(
        &self,
        core: usize,
        role: MessageRole,
        hidden: usize,
    ) -> Result<&'a [f64], ShapeError> {
        let role = match role {
            MessageRole::Q => Role::Q,
            MessageRole::K => Role::K,
            MessageRole::V => Role::V,
            MessageRole::Mlp => Role::Mlp,
        };
        self.row(core, role, hidden)
    }
}

fn bank_normalized(bank: MessageBank<'_>, eps: f64) -> Result<Vec<f64>, ShapeError> {
    if bank.block.is_empty() || bank.partial.len() != bank.block.len() {
        return Err(ShapeError::BadShape);
    }
    let mut normalized = vec![0f64; 2 * bank.block.len()];
    let n = bank.block.len();
    rms(bank.block, eps, &mut normalized[..n])?;
    rms(bank.partial, eps, &mut normalized[n..])?;
    Ok(normalized)
}

/// One of the 48 cross-pass messages. Its bank values and output are binary32
/// values held in f64.
///
/// Upstream: `loop_model.zig:147  pub fn crossPassMessage`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes.
pub fn cross_pass_message(
    bank: MessageBank<'_>,
    query: &[f64],
    eps: f64,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    if query.len() != bank.block.len() || out.len() != query.len() {
        return Err(ShapeError::BadShape);
    }
    let normalized = bank_normalized(bank, eps)?;
    let mut weights = [0f64; 2];
    retrieve(&normalized, query, out, &mut weights)
}

/// All messages in [core layer][q,k,v,mlp][H] order. Queries are shared by
/// passes two and three.
///
/// Upstream: `loop_model.zig:156  pub fn crossPassMessages`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes.
pub fn cross_pass_messages(
    bank: MessageBank<'_>,
    queries: MessageQueries<'_>,
    eps: f64,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    let h = bank.block.len();
    if h == 0 || bank.partial.len() != h || out.len() != CORE_LAYERS * MESSAGE_ROLES * h {
        return Err(ShapeError::BadShape);
    }
    let normalized = bank_normalized(bank, eps)?;
    let mut weights = [0f64; 2];
    let roles = [Role::Q, Role::K, Role::V, Role::Mlp];
    for j in 0..CORE_LAYERS {
        for (r, role) in roles.iter().enumerate() {
            let query = queries.row(j, *role, h)?;
            let at = (j * MESSAGE_ROLES + r) * h;
            retrieve(
                &normalized,
                query,
                &mut out[at..][..h],
                &mut weights,
            )?;
        }
    }
    Ok(())
}

/// Mini's rank-64 controller, represented with smaller ranks too for
/// inexpensive host probes.
///
/// Upstream: `loop_model.zig:171  pub const GateWeights`.
#[derive(Clone, Copy, Debug)]
pub struct GateWeights<'a> {
    /// [rank][2H], with the h half before the message half.
    pub down: &'a [f64],
    /// [H][rank]
    pub forget: &'a [f64],
    /// [H][rank]
    pub gain: &'a [f64],
    pub rank: usize,
}

fn gate_dot(row: &[f64], values: &[f64]) -> f32 {
    let mut sum: f32 = 0.0;
    for (w, v) in row.iter().zip(values) {
        sum += narrow32(*w) * narrow32(*v);
    }
    sum
}

/// G(h,m) = (1-f)*h + g*m. The joined norm and bottleneck are bf16; F/G stay
/// f32 (A7).
///
/// Upstream: `loop_model.zig:185  pub fn messageGate`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes.
pub fn message_gate(
    h: &[f64],
    m: &[f64],
    w: GateWeights<'_>,
    eps: f64,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    let width = h.len();
    if width == 0 || m.len() != width || out.len() != width || w.rank == 0 {
        return Err(ShapeError::BadShape);
    }
    if w.down.len() != w.rank * 2 * width
        || w.forget.len() != width * w.rank
        || w.gain.len() != width * w.rank
    {
        return Err(ShapeError::BadShape);
    }
    let mut joined = vec![0f64; 2 * width];
    let mut zeta = vec![0f64; w.rank];
    rms(h, eps, &mut joined[..width])?;
    rms(m, eps, &mut joined[width..])?;
    for v in &mut joined {
        *v = bf16(*v);
    }
    for (r, z) in zeta.iter_mut().enumerate() {
        *z = bf16(widen32(gate_dot(
            &w.down[r * 2 * width..][..2 * width],
            &joined,
        )));
    }
    for i in 0..width {
        let forget = gate_dot(&w.forget[i * w.rank..][..w.rank], &zeta).tanh();
        let gain = gate_dot(&w.gain[i * w.rank..][..w.rank], &zeta).tanh();
        let keep: f32 = 1.0 - forget;
        let left = keep * narrow32(h[i]);
        let right = gain * narrow32(m[i]);
        out[i] = widen32(left + right);
    }
    Ok(())
}

/// Upstream: `loop_model.zig:207  pub const AttentionKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    Sliding,
    Global,
}

/// One row of the fixed 48-visit schedule. `cache_slot` is visit numbering;
/// `reference_slot` is HF's.
///
/// Upstream: `loop_model.zig:210  pub const Visit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub index: u8,
    pub layer: u8,
    /// zero outside the core, one-based inside it
    pub pass: u8,
    pub cache_slot: u8,
    pub reference_slot: u8,
    pub kind: AttentionKind,
    pub boundary: bool,
    pub has_messages: bool,
    pub ar_queries: u8,
    pub attention_sources: u8,
    pub mlp_sources: u8,
}

/// Upstream: `loop_model.zig:224  pub fn visit`.
///
/// # Errors
/// [`VisitError::BadVisit`] past the 48 visits.
pub fn visit(index: usize) -> Result<Visit, VisitError> {
    if index >= VISIT_COUNT {
        return Err(VisitError::BadVisit);
    }
    let layer: u8 = if index < CORE_START {
        index as u8
    } else if index < 42 {
        (CORE_START + (index - CORE_START) % CORE_LAYERS) as u8
    } else {
        (index - 24) as u8
    };
    let pass: u8 = if (18..42).contains(&index) {
        (1 + (index - CORE_START) / CORE_LAYERS) as u8
    } else if (CORE_START..18).contains(&index) {
        1
    } else {
        0
    };
    let reference: u8 = if pass >= 2 {
        (24 + (usize::from(pass) - 2) * CORE_LAYERS + usize::from(layer) - CORE_START) as u8
    } else {
        layer
    };
    let global = (usize::from(layer) + 1) % 6 == 0;
    let boundary = layer % 6 == 0;
    let blocks: u8 = layer.div_ceil(6);
    Ok(Visit {
        index: index as u8,
        layer,
        pass,
        cache_slot: index as u8,
        reference_slot: reference,
        kind: if global {
            AttentionKind::Global
        } else {
            AttentionKind::Sliding
        },
        boundary,
        has_messages: pass >= 2,
        ar_queries: if layer == 0 {
            0
        } else if global {
            3
        } else {
            1
        },
        attention_sources: if layer == 0 { 0 } else { blocks + 1 },
        mlp_sources: blocks + 1 + u8::from(boundary),
    })
}

/// Upstream: `loop_model.zig:252  pub const Sources`.
#[derive(Clone, Copy, Debug)]
pub struct Sources<'a> {
    /// [completed block][H]
    pub blocks: &'a [f64],
    /// p before attention, or unrounded t before the MLP
    pub partial: &'a [f64],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Ready,
    Attention,
    Mlp,
}

/// Residual/block only; caller attention/conv/MoE. Visit:
/// begin->attentionSources->afterAttention->mlpSources->finish.
///
/// Upstream: `loop_model.zig:258  pub const Driver`.
#[derive(Clone, Debug)]
pub struct Driver {
    hidden: usize,
    /// blocks[4H], prelude snapshot[2H], bank[2H], p[H], t[H]
    storage: Vec<f64>,
    block_count: usize,
    next: usize,
    phase: Phase,
    active: Option<Visit>,
    have_snapshot: bool,
}

impl Driver {
    /// Upstream: `loop_model.zig:268  pub fn init`.
    ///
    /// # Errors
    /// [`DriverError::BadShape`] for an empty embedding.
    pub fn init(embedding: &[f64]) -> Result<Driver, DriverError> {
        if embedding.is_empty() {
            return Err(DriverError::BadShape);
        }
        let h = embedding.len();
        let mut storage = vec![0f64; 10 * h];
        for (v, p) in embedding.iter().zip(&mut storage[8 * h..9 * h]) {
            *p = bf16(*v);
        }
        Ok(Driver {
            hidden: h,
            storage,
            block_count: 0,
            next: 0,
            phase: Phase::Ready,
            active: None,
            have_snapshot: false,
        })
    }

    fn blocks(&self) -> &[f64] {
        &self.storage[..self.block_count * self.hidden]
    }

    fn partial(&self) -> &[f64] {
        &self.storage[8 * self.hidden..9 * self.hidden]
    }

    fn work(&self) -> &[f64] {
        &self.storage[9 * self.hidden..10 * self.hidden]
    }

    /// Applies the pass reset before visits 18 and 30, after saving that
    /// previous pass's two bank states.
    ///
    /// Upstream: `loop_model.zig:295  pub fn begin`.
    ///
    /// # Errors
    /// [`DriverError::BadVisit`] or [`DriverError::BadSequence`].
    pub fn begin(&mut self, index: usize) -> Result<Visit, DriverError> {
        if index >= VISIT_COUNT {
            return Err(DriverError::BadVisit);
        }
        if self.phase != Phase::Ready || self.next != index {
            return Err(DriverError::BadSequence);
        }
        let h = self.hidden;
        if index == CORE_START {
            if self.block_count != 1 {
                return Err(DriverError::BadDriverState);
            }
            let p = self.storage[8 * h..9 * h].to_vec();
            self.storage[4 * h..5 * h].copy_from_slice(&p);
            let b = self.storage[..h].to_vec();
            self.storage[5 * h..6 * h].copy_from_slice(&b);
            self.have_snapshot = true;
        }
        if index == 18 || index == 30 {
            if !self.have_snapshot || self.block_count != 3 {
                return Err(DriverError::BadDriverState);
            }
            self.storage.copy_within(2 * h..3 * h, 6 * h);
            self.storage.copy_within(8 * h..9 * h, 7 * h);
            self.storage.copy_within(4 * h..5 * h, 8 * h);
            self.storage.copy_within(5 * h..6 * h, 0);
            self.block_count = 1;
        }
        let active = visit(index)?;
        self.active = Some(active);
        self.phase = Phase::Attention;
        Ok(active)
    }

    /// Upstream: `loop_model.zig:317  pub fn attentionSources`.
    ///
    /// # Errors
    /// [`DriverError::BadSequence`] outside the attention phase.
    pub fn attention_sources(&self) -> Result<Sources<'_>, DriverError> {
        if self.phase != Phase::Attention {
            return Err(DriverError::BadSequence);
        }
        Ok(Sources {
            blocks: self.blocks(),
            partial: self.partial(),
        })
    }

    /// Saves p as a completed boundary block, then forms f32 t without
    /// rounding it to bf16.
    ///
    /// Upstream: `loop_model.zig:323  pub fn afterAttention`.
    ///
    /// # Errors
    /// [`DriverError::BadSequence`] or [`DriverError::BadShape`].
    pub fn after_attention(&mut self, attention: &[f64]) -> Result<(), DriverError> {
        if self.phase != Phase::Attention {
            return Err(DriverError::BadSequence);
        }
        if attention.len() != self.hidden {
            return Err(DriverError::BadShape);
        }
        let h = self.hidden;
        let boundary = self.active.map(|a| a.boundary).unwrap_or(false);
        if boundary {
            if self.block_count == 4 {
                return Err(DriverError::BadDriverState);
            }
            let p = self.storage[8 * h..9 * h].to_vec();
            let at = self.block_count * h;
            self.storage[at..at + h].copy_from_slice(&p);
            self.block_count += 1;
            for (t, a) in self.storage[9 * h..10 * h].iter_mut().zip(attention) {
                *t = widen32(narrow32(*a));
            }
        } else {
            let (rest, tail) = self.storage.split_at_mut(9 * h);
            let p = &rest[8 * h..9 * h];
            let t = &mut tail[..h];
            for ((t, p), a) in t.iter_mut().zip(p).zip(attention) {
                *t = widen32(narrow32(*p) + narrow32(*a));
            }
        }
        self.phase = Phase::Mlp;
        Ok(())
    }

    /// AR's second call sees the extended block list and t, not bf16(t).
    ///
    /// Upstream: `loop_model.zig:338  pub fn mlpSources`.
    ///
    /// # Errors
    /// [`DriverError::BadSequence`] outside the MLP phase.
    pub fn mlp_sources(&self) -> Result<Sources<'_>, DriverError> {
        if self.phase != Phase::Mlp {
            return Err(DriverError::BadSequence);
        }
        Ok(Sources {
            blocks: self.blocks(),
            partial: self.work(),
        })
    }

    /// p_out = bf16(t + f32(post-MLP-convolution output)); the residual itself
    /// is never gated.
    ///
    /// Upstream: `loop_model.zig:344  pub fn finish`.
    ///
    /// # Errors
    /// [`DriverError::BadSequence`] or [`DriverError::BadShape`].
    pub fn finish(&mut self, mlp: &[f64]) -> Result<(), DriverError> {
        if self.phase != Phase::Mlp {
            return Err(DriverError::BadSequence);
        }
        if mlp.len() != self.hidden {
            return Err(DriverError::BadShape);
        }
        let h = self.hidden;
        let (rest, tail) = self.storage.split_at_mut(9 * h);
        let p = &mut rest[8 * h..9 * h];
        let t = &tail[..h];
        for ((p, t), o) in p.iter_mut().zip(t).zip(mlp) {
            *p = bf16(widen32(narrow32(*t) + narrow32(*o)));
        }
        self.phase = Phase::Ready;
        self.next += 1;
        Ok(())
    }

    /// Raw B_12 and P_18 of the immediately previous pass; valid until the
    /// next pass reset.
    ///
    /// Upstream: `loop_model.zig:353  pub fn messageBank`.
    ///
    /// # Errors
    /// [`DriverError::BadDriverState`] outside a pass with messages.
    pub fn message_bank(&self) -> Result<MessageBank<'_>, DriverError> {
        let active = self.active.ok_or(DriverError::BadDriverState)?;
        if self.phase == Phase::Ready || !active.has_messages {
            return Err(DriverError::BadDriverState);
        }
        let h = self.hidden;
        Ok(MessageBank {
            block: &self.storage[6 * h..7 * h],
            partial: &self.storage[7 * h..8 * h],
        })
    }

    /// The five final AR sources after visit 47: four completed blocks and
    /// P_24.
    ///
    /// Upstream: `loop_model.zig:359  pub fn finalSources`.
    ///
    /// # Errors
    /// [`DriverError::BadDriverState`] before the last visit.
    pub fn final_sources(&self) -> Result<Sources<'_>, DriverError> {
        if self.phase != Phase::Ready || self.next != VISIT_COUNT || self.block_count != 4 {
            return Err(DriverError::BadDriverState);
        }
        Ok(Sources {
            blocks: self.blocks(),
            partial: self.partial(),
        })
    }
}

/// Upstream: `loop_model.zig:365  pub fn e2m1`.
pub fn e2m1(code: u8) -> f64 {
    let table: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = table[(code & 7) as usize];
    magnitude.copysign(if code & 8 != 0 { -1.0 } else { 1.0 })
}

/// OCP E4M3FN, including its subnormals and sole NaN encodings.
///
/// Upstream: `loop_model.zig:372  pub fn e4m3`.
pub fn e4m3(code: u8) -> f64 {
    let negative = code & 0x80 != 0;
    let exponent: u8 = (code >> 3) & 0xf;
    let mantissa: u8 = code & 7;
    if exponent == 15 && mantissa == 7 {
        return f64::NAN;
    }
    let magnitude = if exponent == 0 {
        f64::from(mantissa) * 2f64.powi(-9)
    } else {
        (1.0 + f64::from(mantissa) / 8.0) * 2f64.powi(i32::from(exponent) - 7)
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// A2(a): both source f32 scalars are cast to bf16 before one binary32
/// division.
///
/// Upstream: `loop_model.zig:385  pub fn nvfp4OuterFactor`.
pub fn nvfp4_outer_factor(amax: f64, denominator: f64) -> f64 {
    let a = narrow32(bf16(amax));
    let d = narrow32(bf16(denominator));
    widen32(a / d)
}

fn nv_weight(code: u8, scale: u8, factor: f32) -> f64 {
    let inner = narrow32(e2m1(code) * e4m3(scale));
    bf16(widen32(inner * factor))
}

/// Upstream: `loop_model.zig:396  pub fn nvfp4ReferenceWeight`.
pub fn nvfp4_reference_weight(code: u8, scale: u8, amax: f64, denominator: f64) -> f64 {
    nv_weight(code, scale, narrow32(nvfp4_outer_factor(amax, denominator)))
}

/// Decode one packed NVFP4 row: low nibble is the even input, one E4M3 scale
/// per 16 inputs.
///
/// Upstream: `loop_model.zig:401  pub fn nvfp4ReferenceRow`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes.
pub fn nvfp4_reference_row(
    codes: &[u8],
    scales: &[u8],
    amax: f64,
    denominator: f64,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    if out.is_empty() || out.len() % 16 != 0 || codes.len() != out.len() / 2 || scales.len() != out.len() / 16
    {
        return Err(ShapeError::BadShape);
    }
    let factor = narrow32(nvfp4_outer_factor(amax, denominator));
    for (c, v) in out.iter_mut().enumerate() {
        let packed_byte = codes[c / 2];
        let code = if c % 2 == 0 {
            packed_byte & 0xf
        } else {
            packed_byte >> 4
        };
        *v = nv_weight(code, scales[c / 16], factor);
    }
    Ok(())
}

/// Upstream: `loop_model.zig:411  pub fn mxfp8Scale`.
pub fn mxfp8_scale(scale: u8) -> f64 {
    2f64.powi(i32::from(scale) - 127)
}

/// Upstream: `loop_model.zig:415  pub fn mxfp8ReferenceWeight`.
pub fn mxfp8_reference_weight(code: u8, scale: u8) -> f64 {
    bf16(e4m3(code) * mxfp8_scale(scale))
}

/// Decode one MXFP8 row using the stored per-row exponent for each group of
/// 32 input columns (A4).
///
/// Upstream: `loop_model.zig:420  pub fn mxfp8ReferenceRow`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes.
pub fn mxfp8_reference_row(
    codes: &[u8],
    scales: &[u8],
    out: &mut [f64],
) -> Result<(), ShapeError> {
    if out.is_empty() || out.len() % 32 != 0 || codes.len() != out.len() || scales.len() != out.len() / 32
    {
        return Err(ShapeError::BadShape);
    }
    for (c, (v, code)) in out.iter_mut().zip(codes).enumerate() {
        *v = mxfp8_reference_weight(*code, scales[c / 32]);
    }
    Ok(())
}

/// A bf16 reference GEMM output, with ascending f32 accumulation and no
/// activation quantization.
///
/// Upstream: `loop_model.zig:426  pub fn expertProjection`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes.
pub fn expert_projection(
    weights: &[f64],
    x: &[f64],
    rows: usize,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    if rows == 0 || x.is_empty() || out.len() != rows || weights.len() != rows * x.len() {
        return Err(ShapeError::BadShape);
    }
    for (r, o) in out.iter_mut().enumerate().take(rows) {
        let mut sum: f32 = 0.0;
        for (w, v) in weights[r * x.len()..][..x.len()].iter().zip(x) {
            sum += narrow32(*w) * narrow32(*v);
        }
        *o = bf16(widen32(sum));
    }
    Ok(())
}

fn softcap32(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// bf16(softcap4(g) * sigmoid(g) * softcap25(u)), evaluated left to right in
/// f32.
///
/// Upstream: `loop_model.zig:440  pub fn expertActivation`.
pub fn expert_activation(gate: f64, up: f64) -> f64 {
    let g = narrow32(gate);
    let sigmoid: f32 = 1.0 / (1.0 + (-g).exp());
    let act = softcap32(g, 4.0) * sigmoid * softcap32(narrow32(up), 25.0);
    bf16(widen32(act))
}

/// Combine f32 from zero by ascending id, not route order (A12);
/// expert_outputs [route][H], ids/route_weights [route].
///
/// Upstream: `loop_model.zig:448  pub fn combineExperts`.
///
/// # Errors
/// [`ShapeError::BadShape`] on mismatched shapes or bad ids.
pub fn combine_experts(
    expert_count: usize,
    ids: &[u32],
    route_weights: &[f64],
    expert_outputs: &[f64],
    hidden: usize,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    if expert_count == 0
        || hidden == 0
        || ids.len() != route_weights.len()
        || expert_outputs.len() != ids.len() * hidden
        || out.len() != hidden
    {
        return Err(ShapeError::BadShape);
    }
    for v in out.iter_mut() {
        *v = 0.0;
    }
    for e in 0..expert_count {
        let mut found = false;
        for (r, id) in ids.iter().enumerate() {
            if *id == e as u32 {
                if found {
                    return Err(ShapeError::BadShape);
                }
                found = true;
                let weight = narrow32(route_weights[r]);
                for (sum, value) in out.iter_mut().zip(&expert_outputs[r * hidden..][..hidden]) {
                    let term = weight * narrow32(*value);
                    *sum = widen32(narrow32(*sum) + term);
                }
            } else if *id as usize >= expert_count {
                return Err(ShapeError::BadShape);
            }
        }
    }
    for v in out.iter_mut() {
        *v = bf16(*v);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (expected - actual).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    /// Upstream's walk `loop_model_test.zig:39`.
    #[test]
    fn norm_scale_and_weighted_rms_sole_final_bf16_rounding() {
        let x = [3.0, 4.0, 0.0, 0.0];
        let mut out = [0f64; 4];
        let mut scratch = [0f64; 4];
        rms(&x, 0.0, &mut out).unwrap();
        assert_eq!(widen32(1.2f32), out[0]);
        assert_eq!(widen32(1.6f32), out[1]);
        weighted_rms(&x, &[2.0, 0.5, 1.0, 1.0], 0.0, &mut out, &mut scratch).unwrap();
        assert_eq!(&[2.40625, 0.80078125, 0.0, 0.0], &out[..]);
    }

    #[test]
    fn attention_residual_normalizes_values_and_applies_binary32_inverse_root_h() {
        let state = [3.0, 4.0, 0.0, 0.0];
        let partial = [0.0, 10.0, 0.0, 0.0];
        let query = [1.0, 0.0, 0.0, 0.0];
        let mut out = [0f64; 4];
        attention_residual(&state, &partial, &query, 1, 0.0, &mut out).unwrap();
        let w0 = 1.0 / (1.0 + (-0.6f64).exp());
        expect_close(out[0], 1.2 * w0, 2e-7);
        expect_close(out[1], 1.6 * w0 + 2.0 * (1.0 - w0), 2e-7);
        assert_eq!(0x3caaaaab, residual_scale(HIDDEN_SIZE).unwrap().to_bits());
    }

    #[test]
    fn message_bank_normalizes_exactly_its_two_states_and_queries_are_role_interleaved() {
        let a = [3.0, 4.0, 0.0, 0.0];
        let p = [0.0, 10.0, 0.0, 0.0];
        let mut out = [0f64; 4];
        cross_pass_message(
            MessageBank {
                block: &a,
                partial: &p,
            },
            &[1.0, 0.0, 0.0, 0.0],
            0.0,
            &mut out,
        )
        .unwrap();
        let w0 = 1.0 / (1.0 + (-0.6f64).exp());
        expect_close(out[0], 1.2 * w0, 2e-7);
        expect_close(out[1], 1.6 * w0 + 2.0 * (1.0 - w0), 2e-7);

        let mut q_rows = [0f64; 24];
        let mut kv_rows = [0f64; 24];
        for (i, v) in q_rows.iter_mut().enumerate() {
            *v = i as f64;
        }
        for (i, v) in kv_rows.iter_mut().enumerate() {
            *v = 100.0 + i as f64;
        }
        let queries = MessageQueries {
            q_mlp: &q_rows,
            kv: &kv_rows,
        };
        assert_eq!(4.0, queries.row(2, Role::Q, 1).unwrap()[0]);
        assert_eq!(5.0, queries.row(2, Role::Mlp, 1).unwrap()[0]);
        assert_eq!(104.0, queries.row(2, Role::K, 1).unwrap()[0]);
        assert_eq!(105.0, queries.row(2, Role::V, 1).unwrap()[0]);

        let mut messages = [0f64; VISIT_COUNT];
        let one_bank = MessageBank {
            block: &[3.0],
            partial: &[4.0],
        };
        cross_pass_messages(one_bank, queries, 0.0, &mut messages).unwrap();
        for message in messages {
            assert_eq!(1.0, message);
        }
    }

    #[test]
    fn rank_gate_rounds_both_joined_norms_and_its_down_projection_before_f32_forget_and_gain() {
        let h = [3.0, 4.0, 0.0, 0.0];
        let m = [0.0, 10.0, 0.0, 0.0];
        let weights = GateWeights {
            down: &[0.5, 1.5, 0.0, 0.0, 0.5, 1.0078125, 0.0, 0.0],
            forget: &[1.0, 0.0, 0.0, 0.0],
            gain: &[0.0, 1.0, 0.0, 0.0],
            rank: 1,
        };
        let mut out = [0f64; 4];
        message_gate(&h, &m, weights, 0.0, &mut out).unwrap();
        let z: f32 = 5.03125;
        let a: f32 = z.tanh();
        let expected0: f32 = (1.0 - a) * 3.0;
        let expected1: f32 = 4.0 + a * 10.0;
        assert_eq!(widen32(expected0), out[0]);
        assert_eq!(widen32(expected1), out[1]);
        assert_eq!(&[0.0, 0.0], &out[2..4]);
    }

    #[test]
    fn visits_reset_from_the_prelude_and_bank_b12_plus_final_partial_of_only_the_previous_pass() {
        let mut driver = Driver::init(&[7.0]).unwrap();
        let zero = [0f64; 1];
        for v in 0..VISIT_COUNT {
            let _ = driver.begin(v).unwrap();
            if v == 6 || v == 18 || v == 30 {
                let src = driver.attention_sources().unwrap();
                assert_eq!(1, src.blocks.len());
                assert_eq!(7.0, src.blocks[0]);
                assert_eq!(21.0, src.partial[0]);
            }
            if v == 18 {
                let bank = driver.message_bank().unwrap();
                assert_eq!(57.0, bank.block[0]);
                assert_eq!(93.0, bank.partial[0]);
            } else if v == 30 {
                let bank = driver.message_bank().unwrap();
                assert_eq!(129.0, bank.block[0]);
                assert_eq!(165.0, bank.partial[0]);
            }
            let delta = [(v + 1) as f64];
            driver.after_attention(&delta).unwrap();
            driver.finish(&zero).unwrap();
        }
        let final_src = driver.final_sources().unwrap();
        assert_eq!(&[7.0, 21.0, 201.0, 237.0], final_src.blocks);
        assert_eq!(272.0, final_src.partial[0]);
    }

    #[test]
    fn visit_table_preserves_layer_kinds_ar_counts_private_visit_slots_and_reference_slots() {
        let expected = [
            (0usize, 0u8, 0u8, 0u8, false, 0u8, 0u8, 2u8),
            (5, 5, 0, 5, false, 3, 2, 2),
            (6, 6, 1, 6, false, 1, 2, 3),
            (17, 17, 1, 17, false, 3, 4, 4),
            (18, 6, 2, 24, true, 1, 2, 3),
            (29, 17, 2, 35, true, 3, 4, 4),
            (30, 6, 3, 36, true, 1, 2, 3),
            (41, 17, 3, 47, true, 3, 4, 4),
            (42, 18, 0, 18, false, 1, 4, 5),
            (47, 23, 0, 23, false, 3, 5, 5),
        ];
        for (index, layer, pass, reference, messages, ar, attn, mlp) in expected {
            let v = visit(index).unwrap();
            assert_eq!(layer, v.layer);
            assert_eq!(pass, v.pass);
            assert_eq!(reference, v.reference_slot);
            assert_eq!(index as u8, v.cache_slot);
            assert_eq!(messages, v.has_messages);
            assert_eq!(ar, v.ar_queries);
            assert_eq!(attn, v.attention_sources);
            assert_eq!(mlp, v.mlp_sources);
        }
        assert_eq!(visit(48).unwrap_err(), VisitError::BadVisit);
    }

    #[test]
    fn nvfp4_uses_bf16_amax_and_denominator_and_low_nibble_before_high_nibble() {
        assert_eq!(1.0, nvfp4_outer_factor(2689.0, 2688.0));
        assert_eq!(1.5, nvfp4_reference_weight(3, 0x38, 2689.0, 2688.0));
        let mut row = [0f64; 16];
        let mut codes = [0u8; 8];
        codes[0] = 0xb3;
        let scales = [0x38u8];
        nvfp4_reference_row(&codes, &scales, 2689.0, 2688.0, &mut row).unwrap();
        assert_eq!(1.5, row[0]);
        assert_eq!(-1.5, row[1]);
        assert_eq!(2f64.powi(-9), e4m3(1));
        assert_eq!(-0.0, e2m1(8));
        assert!(e2m1(8).is_sign_negative());
    }

    #[test]
    fn mxfp8_exponent_is_ue8m0_and_each_stored_scale_covers_one_rows_32_inputs() {
        assert_eq!(8.0, mxfp8_scale(130));
        assert_eq!(12.0, mxfp8_reference_weight(0x3c, 130));
        let mut codes = [0u8; 64];
        codes[0] = 0x38;
        codes[31] = 0x3c;
        codes[32] = 0x3c;
        let mut out = [0f64; 64];
        mxfp8_reference_row(&codes, &[130, 129], &mut out).unwrap();
        assert_eq!(8.0, out[0]);
        assert_eq!(12.0, out[31]);
        assert_eq!(6.0, out[32]);
    }

    #[test]
    fn expert_projection_and_softcapped_swiglu_have_no_activation_quantization() {
        let mut projected = [0f64; 2];
        expert_projection(&[1.0, 2.0, -1.0, 0.5], &[3.0, 4.0], 2, &mut projected).unwrap();
        assert_eq!(&[11.0, -1.0], &projected);
        let g: f32 = 1.0;
        let expected: f32 =
            4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * (25.0 * (g / 25.0).tanh());
        assert_eq!(bf16(widen32(expected)), expert_activation(1.0, 1.0));
    }

    #[test]
    fn expert_sum_is_ascending_id_even_when_route_order_association_differs() {
        let ids = [2u32, 1, 0];
        let weights = [1.0, 1.0, 1.0];
        let outputs = [-1.0, 2f64.powi(-24), 1.0];
        let mut out = [0f64; 1];
        combine_experts(3, &ids, &weights, &outputs, 1, &mut out).unwrap();
        assert_eq!(0.0, out[0]);
    }
}
