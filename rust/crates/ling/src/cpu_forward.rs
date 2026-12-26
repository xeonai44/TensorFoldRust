//! Exact CPU Ling forward over a weight source, with persistent KDA/MLA state
//! and F32 arithmetic; no GPU.
//!
//! Port of `zig/src/families/ling/cpu_forward.zig` (346 lines), including its
//! synthetic-source host tests (`cpu_forward_test.zig`, 7 tests).

use std::marker::PhantomData;

use crate::config::{Config, Kind};
use crate::cpu_mla;
use crate::cpu_rows::{self as op};
use crate::cpu_state::{Layer as StateLayer, State};
use crate::kda;
use crate::route;

/// The CPU path's refusals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    CpuRows,
    CpuThreadCount,
    NonfiniteCpuLogits,
    CpuRoute,
    InvalidToken,
    CpuContextCapacity,
    CpuPoisonedState,
    CpuBatchMismatch,
    UnsupportedCpuDType,
    CpuTensorShape,
    CpuRowShape,
    SyntheticShape,
    KdaWidthTooWide,
    KdaHistoryShape,
    CpuShape,
    Route(route::Error),
    Gguf(crate::cpu_gguf_rows::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Route(e) => e.fmt(f),
            Error::Gguf(e) => e.fmt(f),
            _ => f.write_str(match self {
                Error::CpuRows => "CpuRows",
                Error::CpuThreadCount => "CpuThreadCount",
                Error::NonfiniteCpuLogits => "NonfiniteCpuLogits",
                Error::CpuRoute => "CpuRoute",
                Error::InvalidToken => "InvalidToken",
                Error::CpuContextCapacity => "CpuContextCapacity",
                Error::CpuPoisonedState => "CpuPoisonedState",
                Error::CpuBatchMismatch => "CpuBatchMismatch",
                Error::UnsupportedCpuDType => "UnsupportedCpuDType",
                Error::CpuTensorShape => "CpuTensorShape",
                Error::CpuRowShape => "CpuRowShape",
                Error::SyntheticShape => "SyntheticShape",
                Error::KdaWidthTooWide => "KdaWidthTooWide",
                Error::KdaHistoryShape => "KdaHistoryShape",
                Error::CpuShape => "CpuShape",
                Error::Route(_) => "Route",
                Error::Gguf(_) => "Gguf",
            }),
        }
    }
}

impl From<crate::cpu_gguf_rows::Error> for Error {
    fn from(e: crate::cpu_gguf_rows::Error) -> Error {
        Error::Gguf(e)
    }
}

impl std::error::Error for Error {}

impl From<op::Error> for Error {
    fn from(e: op::Error) -> Error {
        match e {
            op::Error::UnsupportedCpuDType => Error::UnsupportedCpuDType,
            op::Error::CpuTensorShape => Error::CpuTensorShape,
            op::Error::CpuRowShape => Error::CpuRowShape,
            op::Error::CpuThreadCount => Error::CpuThreadCount,
        }
    }
}

impl From<cpu_mla::Error> for Error {
    fn from(e: cpu_mla::Error) -> Error {
        match e {
            cpu_mla::Error::CpuContextCapacity => Error::CpuContextCapacity,
            cpu_mla::Error::CpuShape => Error::CpuShape,
        }
    }
}

/// A weight source: `values`, `project`, `embed`; KDA rates are stored as
/// `exp(A_log)`.
pub trait Source {
    /// One tensor's values by dotted name and shape.
    ///
    /// # Errors
    /// The source's shape refusal.
    fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error>;

    /// `y[rows][outputs] = x[rows][width] . W[outputs][width]^T`.
    ///
    /// # Errors
    /// The source's projection refusal.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        name: &str,
        x: &[f32],
        y: &mut [f32],
        rows: usize,
        width: usize,
        outputs: usize,
        rounded: bool,
        threads: usize,
    ) -> Result<(), Error>;

    /// Copies each token id's embedding row into `out`.
    ///
    /// # Errors
    /// The source's refusal.
    fn embed(&self, ids: &[u32], out: &mut [f32]) -> Result<(), Error>;
}

/// Owned outputs of [`Forward::run`].
#[derive(Clone, Debug, Default)]
pub struct CpuResult {
    pub logits: Vec<f32>,
    pub picks: Vec<u32>,
}

impl CpuResult {
    pub fn deinit(&mut self) {
        self.logits.clear();
        self.picks.clear();
    }
}

/// Borrowed output slices owned by a [`Session`] and valid until the next
/// step, reset, or deinit.
pub struct StepView<'a> {
    pub logits: &'a [f32],
    pub picks: &'a [u32],
}

fn name(p: &str, n: &str) -> String {
    format!("{p}{n}")
}

fn values(
    source: &impl Source,
    p: &str,
    n: &str,
    shape: &[usize],
) -> Result<Vec<f32>, Error> {
    source.values(&name(p, n), shape)
}

#[allow(clippy::too_many_arguments)]
fn linear_into(
    source: &impl Source,
    p: &str,
    n: &str,
    x: &[f32],
    y: &mut [f32],
    count: usize,
    width: usize,
    outputs: usize,
    rounded: bool,
    threads: usize,
) -> Result<(), Error> {
    source.project(&name(p, n), x, y, count, width, outputs, rounded, threads)
}

#[allow(clippy::too_many_arguments)]
fn linear(
    source: &impl Source,
    p: &str,
    n: &str,
    x: &[f32],
    count: usize,
    width: usize,
    outputs: usize,
    rounded: bool,
    threads: usize,
) -> Result<Vec<f32>, Error> {
    let mut y = vec![0f32; count * outputs];
    linear_into(
        source, p, n, x, &mut y, count, width, outputs, rounded, threads,
    )?;
    Ok(y)
}

fn norm(
    source: &impl Source,
    x: &[f32],
    p: &str,
    n: &str,
    width: usize,
    count: usize,
    eps: f32,
) -> Result<Vec<f32>, Error> {
    let w = values(source, p, n, &[width])?;
    let mut y = vec![0f32; count * width];
    op::norm(x, &w, &mut y, count, width, eps)?;
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
fn mlp(
    source: &impl Source,
    x: &[f32],
    p: &str,
    hidden: usize,
    inter: usize,
    limit: f32,
    count: usize,
    threads: usize,
) -> Result<Vec<f32>, Error> {
    let mut g = linear(
        source,
        p,
        "gate_proj.weight",
        x,
        count,
        hidden,
        inter,
        true,
        threads,
    )?;
    let mut u = linear(
        source,
        p,
        "up_proj.weight",
        x,
        count,
        hidden,
        inter,
        true,
        threads,
    )?;
    for (v, up) in g.iter_mut().zip(u.iter_mut()) {
        let mut silu = op::round(*v * op::sigmoid(*v));
        if limit > 0.0 {
            silu = silu.min(limit);
            *up = up.clamp(-limit, limit);
        }
        *v = op::round(silu * *up);
    }
    linear(
        source,
        p,
        "down_proj.weight",
        &g,
        count,
        inter,
        hidden,
        true,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn kda_forward(
    source: &impl Source,
    c: &Config,
    p: &str,
    layer: usize,
    x: &[f32],
    count: usize,
    threads: usize,
    state: &mut State,
) -> Result<Vec<f32>, Error> {
    let w = c.kda_heads as usize * 128;
    let q = linear(source, p, "q_proj.weight", x, count, c.hidden as usize, w, true, threads)?;
    let k = linear(source, p, "k_proj.weight", x, count, c.hidden as usize, w, true, threads)?;
    let v = linear(source, p, "v_proj.weight", x, count, c.hidden as usize, w, true, threads)?;
    let mut proj = vec![0f32; count * 3 * w];
    for t in 0..count {
        proj[t * 3 * w..][..w].copy_from_slice(&q[t * w..][..w]);
        proj[t * 3 * w + w..][..w].copy_from_slice(&k[t * w..][..w]);
        proj[t * 3 * w + 2 * w..][..w].copy_from_slice(&v[t * w..][..w]);
    }
    let f = linear(
        source,
        p,
        "f_proj.weight",
        x,
        count,
        c.hidden as usize,
        w,
        true,
        threads,
    )?;
    let heads = c.kda_heads as usize;
    let b = linear(
        source,
        p,
        "b_proj.weight",
        x,
        count,
        c.hidden as usize,
        heads,
        true,
        threads,
    )?;
    let g = linear(
        source,
        p,
        "g_proj.weight",
        x,
        count,
        c.hidden as usize,
        w,
        true,
        threads,
    )?;
    let cq = values(source, p, "q_conv1d.weight", &[w, 1, 4])?;
    let ck = values(source, p, "k_conv1d.weight", &[w, 1, 4])?;
    let cv = values(source, p, "v_conv1d.weight", &[w, 1, 4])?;
    let rate = values(source, p, "A_log", &[heads])?;
    let dt = values(source, p, "dt_bias", &[w])?;
    let on = values(source, p, "o_norm.weight", &[128])?;
    let mut y = vec![0f32; count * w];
    let shape = kda::Shape {
        heads: c.kda_heads,
        lower_bound: c.lower_bound,
        eps: c.eps,
        stored_rate: true,
    };
    let StateLayer::Kda(kv) = &mut state.layers[layer] else {
        return Err(Error::CpuShape);
    };
    kda::mix_state(
        &mut y,
        &mut kv.matrix,
        &proj,
        &f,
        &b,
        &g,
        &cq,
        &ck,
        &cv,
        &rate,
        &dt,
        &on,
        shape,
        count as u32,
        &mut kv.history,
    )
    .map_err(|e| match e {
        kda::Error::KdaWidthTooWide => Error::KdaWidthTooWide,
        kda::Error::KdaHistoryShape => Error::KdaHistoryShape,
    })?;
    linear(
        source,
        p,
        "o_proj.weight",
        &y,
        count,
        w,
        c.hidden as usize,
        true,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn mla_forward(
    source: &impl Source,
    c: &Config,
    p: &str,
    layer: usize,
    x: &[f32],
    count: usize,
    threads: usize,
    state: &mut State,
) -> Result<Vec<f32>, Error> {
    let heads = c.mla_heads as usize;
    let qa = linear(
        source,
        p,
        "q_a_proj.weight",
        x,
        count,
        c.hidden as usize,
        c.q_lora as usize,
        true,
        threads,
    )?;
    let qn = norm(
        source,
        &qa,
        p,
        "q_a_layernorm.weight",
        c.q_lora as usize,
        count,
        c.eps,
    )?;
    let q = linear(
        source,
        p,
        "q_b_proj.weight",
        &qn,
        count,
        c.q_lora as usize,
        heads * 192,
        true,
        threads,
    )?;
    let kv = linear(
        source,
        p,
        "kv_a_proj_with_mqa.weight",
        x,
        count,
        c.hidden as usize,
        576,
        true,
        threads,
    )?;
    let g = linear(
        source,
        p,
        "g_proj.weight",
        x,
        count,
        c.hidden as usize,
        heads,
        true,
        threads,
    )?;
    let w = values(source, p, "kv_a_layernorm.weight", &[512])?;
    let b = values(source, p, "kv_b_proj.weight", &[heads * 256, 512])?;
    let mut y = vec![0f32; count * heads * 128];
    let shape = cpu_mla::Shape {
        heads: c.mla_heads,
        eps: c.eps,
        theta: c.rope_theta,
    };
    let StateLayer::Mla(cache) = &mut state.layers[layer] else {
        return Err(Error::CpuShape);
    };
    cpu_mla::append(
        &mut y,
        &q,
        &kv,
        &w,
        &b,
        &g,
        shape,
        count as u32,
        cache,
    )?;
    linear(
        source,
        p,
        "dense.weight",
        &y,
        count,
        heads * 128,
        c.hidden as usize,
        true,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn moe(
    source: &impl Source,
    c: &Config,
    p: &str,
    layer: usize,
    x: &[f32],
    picks: &mut [u32],
    count: usize,
    threads: usize,
) -> Result<Vec<f32>, Error> {
    let hidden = c.hidden as usize;
    let experts = c.experts as usize;
    let topk = c.topk as usize;
    let scores = linear(
        source,
        p,
        "gate.weight",
        x,
        count,
        hidden,
        experts,
        false,
        threads,
    )?;
    let bias = values(source, p, "gate.expert_bias", &[experts])?;
    let shape = route::Shape {
        experts: c.experts,
        topk: c.topk,
        n_group: c.n_group,
        topk_group: c.topk_group,
        scale: c.routed_scale,
    };
    route::check_bias(&bias, shape).map_err(Error::Route)?;
    let mut out = vec![0f32; count * hidden];
    for t in 0..count {
        let mut selected = [route::EMPTY; 31];
        let n = route::select_f32(
            &scores[t * experts..][..experts],
            &bias,
            &mut selected[..topk],
            shape,
        ) as usize;
        if n != topk {
            return Err(Error::CpuRoute);
        }
        for (j, pick) in selected[..n].iter().enumerate() {
            picks[t * topk + j] = pick.id;
        }
        for pick in &selected[..n] {
            let prefix = format!("{p}experts.{}.", pick.id);
            let y = mlp(
                source,
                &x[t * hidden..][..hidden],
                &prefix,
                hidden,
                c.moe_inter as usize,
                c.expert_limit[layer],
                1,
                1,
            )?;
            for (o, v) in out[t * hidden..][..hidden].iter_mut().zip(y.iter()) {
                *o += *v * pick.wt;
            }
        }
    }
    let shared = mlp(
        source,
        x,
        &name(p, "shared_experts."),
        hidden,
        c.shared_inter as usize,
        c.shared_limit[layer],
        count,
        threads,
    )?;
    for (o, v) in out.iter_mut().zip(shared.iter()) {
        *o = op::round(op::round(*o) + *v);
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    All,
    Last,
    None,
}

#[allow(clippy::too_many_arguments)]
fn run_rows(
    source: &impl Source,
    c: &Config,
    ids: &[u32],
    threads: usize,
    state: &mut State,
    mode: LogitsMode,
    logits: &mut [f32],
    picks: &mut [u32],
) -> Result<(), Error> {
    let hidden = c.hidden as usize;
    let count = ids.len();
    let mut x = vec![0f32; count * hidden];
    source.embed(ids, &mut x)?;
    for i in 0..c.layers as usize {
        let p = format!("model.layers.{i}.");
        let h = norm(
            source,
            &x,
            &p,
            "input_layernorm.weight",
            hidden,
            count,
            c.eps,
        )?;
        let att = name(&p, "attention.");
        let d = if c.kind(i as u32) == Kind::Kda {
            kda_forward(source, c, &att, i, &h, count, threads, state)?
        } else {
            mla_forward(source, c, &att, i, &h, count, threads, state)?
        };
        for (v, z) in x.iter_mut().zip(d.iter()) {
            *v = op::round(*v + *z);
        }
        let n = norm(
            source,
            &x,
            &p,
            "post_attention_layernorm.weight",
            hidden,
            count,
            c.eps,
        )?;
        let m = name(&p, "mlp.");
        let y = if (i as u32) < c.dense_layers {
            mlp(
                source,
                &n,
                &m,
                hidden,
                c.dense_inter as usize,
                0.0,
                count,
                threads,
            )?
        } else {
            let moe_layer = i - c.dense_layers as usize;
            moe(
                source,
                c,
                &m,
                i,
                &n,
                &mut picks[moe_layer * count * c.topk as usize..][..count * c.topk as usize],
                count,
                threads,
            )?
        };
        for (v, z) in x.iter_mut().zip(y.iter()) {
            *v = op::round(*v + *z);
        }
    }
    match mode {
        LogitsMode::None => {}
        LogitsMode::All => {
            let final_n = norm(source, &x, "model.", "norm.weight", hidden, count, c.eps)?;
            linear_into(
                source,
                "",
                "lm_head.weight",
                &final_n,
                logits,
                count,
                hidden,
                c.vocab as usize,
                false,
                threads,
            )?;
            if logits.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonfiniteCpuLogits);
            }
        }
        LogitsMode::Last => {
            let last_x = &x[(count - 1) * hidden..][..hidden];
            let final_n = norm(source, last_x, "model.", "norm.weight", hidden, 1, c.eps)?;
            linear_into(
                source,
                "",
                "lm_head.weight",
                &final_n,
                logits,
                1,
                hidden,
                c.vocab as usize,
                false,
                threads,
            )?;
            if logits.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonfiniteCpuLogits);
            }
        }
    }
    Ok(())
}

/// The CPU forward over a source `S`.
pub struct Forward<S: Source> {
    _marker: PhantomData<S>,
}

impl<S: Source> Forward<S> {
    /// One to eight rows through every layer; without a state each call starts
    /// from position 0.
    ///
    /// Upstream: `cpu_forward.zig:237  pub fn run`.
    ///
    /// # Errors
    /// The row/thread bounds and the source/forward refusals.
    pub fn run(
        source: &S,
        c: &Config,
        ids: &[u32],
        threads: usize,
        state: Option<&mut State>,
    ) -> Result<CpuResult, Error> {
        if ids.is_empty() || ids.len() > 8 {
            return Err(Error::CpuRows);
        }
        if threads == 0 || threads > 8 {
            return Err(Error::CpuThreadCount);
        }
        let mut temp;
        let st = match state {
            Some(s) => s,
            None => {
                temp = State::init(c, ids.len() as u32)
                    .map_err(|_| Error::CpuContextCapacity)?;
                &mut temp
            }
        };
        let up = (ids.len() * c.topk as usize).checked_mul(
            c.layers as usize - c.dense_layers as usize,
        );
        let mut picks = vec![0u32; up.ok_or(Error::CpuRows)?];
        let mut logits = vec![0f32; ids.len() * c.vocab as usize];
        run_rows(
            source,
            c,
            ids,
            threads,
            st,
            LogitsMode::All,
            &mut logits,
            &mut picks,
        )?;
        Ok(CpuResult { logits, picks })
    }
}

/// A serialized stream; a failed layer poisons its partial state until reset
/// rather than reusing it silently.
pub struct Session<'a, S: Source> {
    pub source: &'a S,
    pub config: Config,
    pub state: State,
    pub logits_buf: Vec<f32>,
    pub picks_buf: Vec<u32>,
    pub threads: usize,
}

impl<'a, S: Source> Session<'a, S> {
    /// A session over `source` with a state of `capacity` positions.
    ///
    /// Upstream: `cpu_forward.zig:265  pub fn init`.
    ///
    /// # Errors
    /// [`Error::CpuThreadCount`] or the state's capacity refusal.
    pub fn init(
        source: &'a S,
        config: Config,
        capacity: u32,
        threads: usize,
    ) -> Result<Session<'a, S>, Error> {
        if threads == 0 || threads > 8 {
            return Err(Error::CpuThreadCount);
        }
        let state =
            State::init(&config, capacity).map_err(|_| Error::CpuContextCapacity)?;
        Ok(Session {
            source,
            config,
            state,
            logits_buf: Vec::new(),
            picks_buf: Vec::new(),
            threads,
        })
    }

    /// Runs one prompt chunk and returns owned outputs.
    ///
    /// Upstream: `cpu_forward.zig:273  pub fn run`.
    ///
    /// # Errors
    /// State/row/token/forward refusals; a failure poisons the state.
    pub fn run(&mut self, ids: &[u32]) -> Result<CpuResult, Error> {
        if self.state.poisoned {
            return Err(Error::CpuPoisonedState);
        }
        if ids.is_empty() || ids.len() > 8 {
            return Err(Error::CpuRows);
        }
        if ids.len() > (self.state.capacity - self.state.position) as usize {
            return Err(Error::CpuContextCapacity);
        }
        for &id in ids {
            if id >= self.config.vocab {
                return Err(Error::InvalidToken);
            }
        }
        let result = Forward::run(
            self.source,
            &self.config,
            ids,
            self.threads,
            Some(&mut self.state),
        );
        match result {
            Ok(r) => {
                self.state.position += ids.len() as u32;
                Ok(r)
            }
            Err(e) => {
                self.state.poisoned = true;
                Err(e)
            }
        }
    }

    fn step_mode(
        &mut self,
        ids: &[u32],
        mode: LogitsMode,
    ) -> Result<StepView<'_>, Error> {
        if self.state.poisoned {
            return Err(Error::CpuPoisonedState);
        }
        if ids.is_empty() || ids.len() > 8 {
            return Err(Error::CpuRows);
        }
        if ids.len() > (self.state.capacity - self.state.position) as usize {
            return Err(Error::CpuContextCapacity);
        }
        for &id in ids {
            if id >= self.config.vocab {
                return Err(Error::InvalidToken);
            }
        }
        let vocab = self.config.vocab as usize;
        let need_logits = match mode {
            LogitsMode::None => 0,
            LogitsMode::Last => vocab,
            LogitsMode::All => ids.len() * vocab,
        };
        if self.logits_buf.len() < need_logits {
            self.logits_buf = vec![0f32; need_logits];
        }
        let moe_layers =
            self.config.layers as usize - self.config.dense_layers as usize;
        let need_picks = moe_layers * ids.len() * self.config.topk as usize;
        if self.picks_buf.len() < need_picks {
            self.picks_buf = vec![0u32; need_picks];
        }
        let logits = if need_logits > 0 {
            &mut self.logits_buf[..need_logits]
        } else {
            &mut []
        };
        let picks = &mut self.picks_buf[..need_picks];
        let result = run_rows(
            self.source,
            &self.config,
            ids,
            self.threads,
            &mut self.state,
            mode,
            logits,
            picks,
        );
        match result {
            Ok(()) => {
                self.state.position += ids.len() as u32;
                Ok(StepView {
                    logits: &self.logits_buf[..need_logits],
                    picks: &self.picks_buf[..need_picks],
                })
            }
            Err(e) => {
                self.state.poisoned = true;
                Err(e)
            }
        }
    }

    /// Runs a step into session-owned output buffers reused across tokens
    /// without per-step allocation.
    ///
    /// Upstream: `cpu_forward.zig:327  pub fn step`.
    ///
    /// # Errors
    /// State/row/token/forward refusals; a failure poisons the state.
    pub fn step(&mut self, ids: &[u32]) -> Result<StepView<'_>, Error> {
        self.step_mode(ids, LogitsMode::All)
    }

    /// Advances state over a prompt chunk, skipping discarded `lm_head`
    /// projections on non-final prompt rows.
    ///
    /// Upstream: `cpu_forward.zig:333  pub fn prefillChunk`.
    ///
    /// # Errors
    /// State/row/token/forward refusals; a failure poisons the state.
    pub fn prefill_chunk(
        &mut self,
        ids: &[u32],
        want_last_logits: bool,
    ) -> Result<StepView<'_>, Error> {
        self.step_mode(
            ids,
            if want_last_logits {
                LogitsMode::Last
            } else {
                LogitsMode::None
            },
        )
    }

    /// One token per session in one pass; row `t` equals each session's own
    /// step byte for byte.
    ///
    /// Upstream: `cpu_forward.zig:339  pub fn stepBatch`.
    ///
    /// # Errors
    /// [`Error::CpuBatchMismatch`], [`Error::CpuRows`], state poisoning or
    /// capacity, invalid token, or a forward refusal; validation happens
    /// before any state advances.
    pub fn step_batch(
        sessions: &mut [&mut Session<'a, S>],
        ids: &[u32],
        logits: &mut [f32],
        picks: &mut [u32],
    ) -> Result<(), Error> {
        let ptrs: Vec<*mut Session<'a, S>> = sessions
            .iter_mut()
            .map(|s| std::ptr::from_mut(*s))
            .collect();
        batch_impl(&ptrs, ids, logits, picks)
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    pub fn deinit(&mut self) {
        self.state.deinit();
        self.logits_buf.clear();
        self.picks_buf.clear();
    }
}

fn batch_impl<'a, S: Source>(
    sessions: &[*mut Session<'a, S>],
    ids: &[u32],
    logits: &mut [f32],
    picks: &mut [u32],
) -> Result<(), Error> {
    if sessions.is_empty() || sessions.len() > 8 || ids.len() != sessions.len() {
        return Err(Error::CpuRows);
    }
    // SAFETY: pointers come from unique `&mut Session` references in
    // `step_batch`; validation below rejects duplicate pointers before any
    // pointer is dereferenced again.
    let lead = unsafe { &*sessions[0] };
    let c = lead.config.clone();
    if logits.len() != ids.len() * c.vocab as usize {
        return Err(Error::CpuRows);
    }
    let moe_layers = c.layers as usize - c.dense_layers as usize;
    let topk = c.topk as usize;
    if picks.len() != moe_layers * ids.len() * topk {
        return Err(Error::CpuRows);
    }
    let lead_source: *const S = lead.source;
    let lead_threads = lead.threads;
    for t in 0..sessions.len() {
        // SAFETY: each pointer was a live unique reference for the call.
        let s = unsafe { &*sessions[t] };
        if !std::ptr::eq(s.source, lead_source)
            || s.threads != lead_threads
            || s.config != c
        {
            return Err(Error::CpuBatchMismatch);
        }
        for o in &sessions[..t] {
            if sessions[t].cast::<()>() == (*o).cast::<()>() {
                return Err(Error::CpuBatchMismatch);
            }
        }
        if s.state.poisoned {
            return Err(Error::CpuPoisonedState);
        }
        if s.state.position >= s.state.capacity {
            return Err(Error::CpuContextCapacity);
        }
        if ids[t] >= c.vocab {
            return Err(Error::InvalidToken);
        }
    }
    let n = sessions.len();
    let mut err = None;
    for t in 0..n {
        // SAFETY: pointers are distinct (checked) and live for the call.
        let s = unsafe { &mut *sessions[t] };
        match s.step(&ids[t..t + 1]) {
            Ok(view) => {
                logits[t * c.vocab as usize..][..c.vocab as usize]
                    .copy_from_slice(view.logits);
                for l in 0..moe_layers {
                    picks[(l * n + t) * topk..][..topk]
                        .copy_from_slice(&view.picks[l * topk..][..topk]);
                }
            }
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    if let Some(e) = err {
        for p in sessions {
            // SAFETY: distinct live pointers for the call.
            unsafe { &mut **p }.state.poisoned = true;
        }
        return Err(e);
    }
    Ok(())
}

/// The synthetic F32 source's cached tensors, shared by the host tests.
#[cfg(test)]
pub(crate) struct Synthetic {
    made: std::cell::RefCell<std::collections::HashMap<String, Vec<f32>>>,
    pub hidden: usize,
}

#[cfg(test)]
impl Synthetic {
    pub(crate) fn new(hidden: usize) -> Synthetic {
        Synthetic {
            made: std::cell::RefCell::new(std::collections::HashMap::new()),
            hidden,
        }
    }

    fn tensor(&self, name: &str, n: usize) -> Result<Vec<f32>, Error> {
        let mut made = self.made.borrow_mut();
        if let Some(v) = made.get(name) {
            if v.len() != n {
                return Err(Error::SyntheticShape);
            }
            return Ok(v.clone());
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &b in name.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        let mut state = hash.max(1);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32) / ((1u64 << 53) as f32)
        };
        let norm = name.ends_with("norm.weight");
        let rate = name.ends_with("A_log");
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let u = next() * 2.0 - 1.0;
            v.push(if norm {
                1.0 + u / 8.0
            } else if rate {
                0.5 + (u + 1.0) / 2.0
            } else {
                u / 8.0
            });
        }
        made.insert(name.to_owned(), v.clone());
        Ok(v)
    }

    fn matrix(&self, name: &str, width: usize, n: usize) -> Result<Vec<f32>, Error> {
        self.tensor(name, n * width)
    }
}

#[cfg(test)]
impl Source for Synthetic {
    fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        let mut n = 1usize;
        for d in shape {
            n *= *d;
        }
        self.tensor(name, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        name: &str,
        x: &[f32],
        y: &mut [f32],
        rows: usize,
        width: usize,
        outputs: usize,
        rounded: bool,
        threads: usize,
    ) -> Result<(), Error> {
        let w = self.matrix(name, width, outputs)?;
        if threads > 1 {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dense = crate::cpu_rows::Tensor {
                dtype: crate::cpu_rows::DType::F32,
                rank: 2,
                shape: [outputs, width, 1, 1, 1],
                bytes: &bytes,
            };
            return op::project_on(&dense, x, y, rows, width, outputs, rounded, threads)
                .map_err(Error::from);
        }
        for r in 0..rows {
            for out in 0..outputs {
                let mut acc = 0f32;
                for i in 0..width {
                    acc += x[r * width + i] * w[out * width + i];
                }
                y[r * outputs + out] = if rounded {
                    op::round(acc)
                } else {
                    acc
                };
            }
        }
        Ok(())
    }

    fn embed(&self, ids: &[u32], out: &mut [f32]) -> Result<(), Error> {
        let vocab = 48usize;
        let table = self.tensor("model.word_embeddings.weight", vocab * self.hidden)?;
        for (row, &id) in ids.iter().enumerate() {
            out[row * self.hidden..][..self.hidden]
                .copy_from_slice(&table[id as usize * self.hidden..][..self.hidden]);
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::cpu_step_hash;
    use crate::kda::round_bf16;

    fn tiny() -> Config {
        let mut c = Config::default();
        c.hidden = 64;
        c.layers = 4;
        c.vocab = 48;
        c.eps = 0.000001;
        c.rope_theta = 6_000_000.0;
        c.rope_dim = 64;
        c.rope_style = crate::config::RopeStyle::Gptj;
        c.group = 4;
        c.dense_layers = 1;
        c.dense_inter = 32;
        c.kda_heads = 1;
        c.kda_dim = 128;
        c.conv = 4;
        c.lower_bound = -5.0;
        c.mla_heads = 2;
        c.q_lora = 32;
        c.kv_lora = 512;
        c.nope = 128;
        c.v_dim = 128;
        c.head_gate = true;
        c.experts = 8;
        c.topk = 2;
        c.n_group = 4;
        c.topk_group = 2;
        c.routed_scale = 2.5;
        c.norm_topk = true;
        c.expert_bias = true;
        c.moe_inter = 16;
        c.shared_inter = 16;
        c.eos_n = 1;
        c
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn last_bits(r: &CpuResult, vocab: usize) -> Vec<u32> {
        bits(&r.logits[r.logits.len() - vocab..])
    }

    /// Mirrors `cpu_forward_test.zig:129  test "whole, chunked and one-row prompts give the same bytes at 1, 2, 3, 4 and 8 threads, and reset replays them"`.
    #[test]
    fn whole_chunked_and_one_row_prompts_give_the_same_bytes_at_threads_and_reset_replays() {
        let source = Synthetic::new(64);
        let c = tiny();
        let ids = [3u32, 17, 5, 40, 9, 22];
        let mut whole =
            Session::<Synthetic>::init(&source, c.clone(), 16, 1).unwrap();
        let want = whole.run(&ids).unwrap();
        for &p in &want.picks {
            assert!(p < c.experts);
        }
        let stateless =
            Forward::<Synthetic>::run(&source, &c, &ids, 1, None).unwrap();
        assert_eq!(bits(&want.logits), bits(&stateless.logits));
        for threads in [1usize, 2, 3, 4, 8] {
            for chunk in [1usize, 2, 4] {
                let mut s =
                    Session::<Synthetic>::init(&source, c.clone(), 16, threads)
                        .unwrap();
                for _ in 0..2 {
                    let mut at = 0usize;
                    while at < ids.len() {
                        let end = (at + chunk).min(ids.len());
                        let got = s.run(&ids[at..end]).unwrap();
                        at = end;
                        if at == ids.len() {
                            assert_eq!(
                                last_bits(&want, c.vocab as usize),
                                last_bits(&got, c.vocab as usize)
                            );
                        }
                    }
                    s.reset();
                }
            }
        }
    }

    /// Mirrors `cpu_forward_test.zig:160  test "a session refuses tokens past the vocabulary and past its capacity without advancing"`.
    #[test]
    fn a_session_refuses_tokens_past_vocabulary_and_capacity_without_advancing() {
        let source = Synthetic::new(64);
        let mut s =
            Session::<Synthetic>::init(&source, tiny(), 2, 1).unwrap();
        assert_eq!(Err(Error::InvalidToken), s.run(&[48]).map(|mut r| r.deinit()));
        assert_eq!(
            Err(Error::CpuContextCapacity),
            s.run(&[1, 2, 3]).map(|mut r| r.deinit())
        );
        assert_eq!(0, s.state.position);
        let mut r = s.run(&[1, 2]).unwrap();
        r.deinit();
        assert_eq!(2, s.state.position);
    }

    /// Mirrors `cpu_forward_test.zig:174  test "session step reuses its output buffers and matches run byte for byte"`.
    #[test]
    fn session_step_reuses_its_output_buffers_and_matches_run_byte_for_byte() {
        let source = Synthetic::new(64);
        let c = tiny();
        let mut reference =
            Session::<Synthetic>::init(&source, c, 16, 1).unwrap();
        let mut reuse =
            Session::<Synthetic>::init(&source, tiny(), 16, 1).unwrap();
        let chunks: [&[u32]; 4] = [&[3, 17, 5], &[40], &[9], &[22]];
        let mut first_logits_ptr: Option<*const f32> = None;
        let mut first_picks_ptr: Option<*const u32> = None;
        for chunk in chunks {
            let want = reference.run(chunk).unwrap();
            let got = reuse.step(chunk).unwrap();
            assert_eq!(bits(&want.logits), bits(got.logits));
            assert_eq!(want.picks, got.picks);
            let lp = got.logits.as_ptr();
            let pp = got.picks.as_ptr();
            if let Some(p) = first_logits_ptr {
                assert_eq!(p, lp);
            } else {
                first_logits_ptr = Some(lp);
            }
            if let Some(p) = first_picks_ptr {
                assert_eq!(p, pp);
            } else {
                first_picks_ptr = Some(pp);
            }
        }
    }

    /// Mirrors `cpu_forward_test.zig:197  test "session prefillChunk skips non-final logits while matching run state and final logits byte for byte"`.
    #[test]
    fn session_prefill_chunk_skips_non_final_logits_while_matching_run_state() {
        let source = Synthetic::new(64);
        let c = tiny();
        let mut reference =
            Session::<Synthetic>::init(&source, c.clone(), 16, 1).unwrap();
        let mut fast =
            Session::<Synthetic>::init(&source, c.clone(), 16, 1).unwrap();
        let mut r1 = reference.run(&[3, 17, 5]).unwrap();
        r1.deinit();
        let r2 = reference.run(&[40, 9, 22]).unwrap();
        let p1 = fast.prefill_chunk(&[3, 17, 5], false).unwrap();
        assert_eq!(0, p1.logits.len());
        let p2 = fast.prefill_chunk(&[40, 9, 22], true).unwrap();
        assert_eq!(last_bits(&r2, c.vocab as usize), bits(p2.logits));
        let d_ref = reference.run(&[11]).unwrap();
        let d_fast = fast.step(&[11]).unwrap();
        assert_eq!(bits(&d_ref.logits), bits(d_fast.logits));
    }

    /// Mirrors `cpu_forward_test.zig:223  test "per-step logits hashes match at 1, 2, 4 and 8 threads on identical token history"`.
    #[test]
    fn per_step_logits_hashes_match_at_threads_on_identical_token_history() {
        let source = Synthetic::new(64);
        let ids = [3u32, 17, 5, 40, 9, 22];
        let mut expected = [[0u8; 32]; 6];
        for threads in [1usize, 2, 4, 8] {
            let mut session =
                Session::<Synthetic>::init(&source, tiny(), 16, threads)
                    .unwrap();
            let mut actual = [[0u8; 32]; 6];
            for (i, &id) in ids.iter().enumerate() {
                let result = session.step(&[id]).unwrap();
                actual[i] = cpu_step_hash::logits(result.logits);
            }
            if threads == 1 {
                expected = actual;
            } else {
                assert_eq!(expected, actual);
                assert_eq!(
                    cpu_step_hash::sequence(&expected),
                    cpu_step_hash::sequence(&actual)
                );
            }
        }
    }

    /// Mirrors `cpu_forward_test.zig:244  test "stepBatch over 1 to 4 streams at different positions matches each stream's own step byte for byte at 1, 2 and 4 threads"`.
    #[test]
    fn step_batch_over_1_to_4_streams_matches_each_streams_own_step() {
        let source = Synthetic::new(64);
        let c = tiny();
        let prompts: [&[u32]; 4] = [&[3, 17, 5], &[40], &[9, 22, 11, 2, 31], &[7, 7]];
        let next: [&[u32; 4]; 3] = [
            &[12, 4, 33, 1],
            &[0, 46, 8, 19],
            &[25, 13, 6, 44],
        ];
        for threads in [1usize, 2, 4] {
            let mut serial: Vec<_> = (0..4)
                .map(|_| {
                    Session::<Synthetic>::init(&source, c.clone(), 16, threads)
                        .unwrap()
                })
                .collect();
            let mut batched: Vec<_> = (0..4)
                .map(|_| {
                    Session::<Synthetic>::init(&source, c.clone(), 16, threads)
                        .unwrap()
                })
                .collect();
            for s in 0..4 {
                let _ = serial[s].prefill_chunk(prompts[s], false).unwrap();
                let _ = batched[s].prefill_chunk(prompts[s], false).unwrap();
            }
            let moe_layers = (c.layers - c.dense_layers) as usize;
            let mut logits = vec![0f32; 4 * c.vocab as usize];
            let mut picks = vec![0u32; moe_layers * 4 * c.topk as usize];
            for (ids, n) in next.iter().zip([4usize, 3, 1]) {
                let mut group: Vec<&mut Session<'_, Synthetic>> =
                    batched.iter_mut().take(n).collect();
                Session::<Synthetic>::step_batch(
                    &mut group,
                    &ids[..n],
                    &mut logits[..n * c.vocab as usize],
                    &mut picks[..moe_layers * n * c.topk as usize],
                )
                .unwrap();
                for s in 0..n {
                    let want = serial[s].step(&[ids[s]]).unwrap();
                    assert_eq!(
                        bits(want.logits),
                        bits(&logits[s * c.vocab as usize..][..c.vocab as usize])
                    );
                    for l in 0..moe_layers {
                        assert_eq!(
                            &want.picks[l * c.topk as usize..][..c.topk as usize],
                            &picks[(l * n + s) * c.topk as usize..][..c.topk as usize]
                        );
                    }
                    assert_eq!(serial[s].state.position, batched[s].state.position);
                }
            }
        }
    }

    /// Mirrors `cpu_forward_test.zig:286  test "stepBatch refuses a repeated session, a poisoned one and a full one without advancing any"`.
    #[test]
    fn step_batch_refuses_repeated_poisoned_and_full_sessions_without_advancing() {
        let source = Synthetic::new(64);
        let c = tiny();
        let mut s0 =
            Session::<Synthetic>::init(&source, c.clone(), 4, 1).unwrap();
        let mut s1 =
            Session::<Synthetic>::init(&source, c.clone(), 1, 1).unwrap();
        let moe_layers = (c.layers - c.dense_layers) as usize;
        let mut logits = [0f32; 2 * 48];
        let mut picks = [0u32; 64];
        assert!(c.vocab == 48 && moe_layers * 2 * c.topk as usize <= picks.len());
        {
            let p0 = std::ptr::from_mut(&mut s0);
            assert_eq!(
                Err(Error::CpuBatchMismatch),
                batch_impl(
                    &[p0, p0],
                    &[1, 2],
                    &mut logits,
                    &mut picks[..moe_layers * 2 * c.topk as usize]
                )
            );
        }
        {
            let _ = s1.step(&[3]).unwrap();
        }
        {
            let mut both = [&mut s0, &mut s1];
            assert_eq!(
                Err(Error::CpuContextCapacity),
                Session::<Synthetic>::step_batch(
                    &mut both,
                    &[1, 2],
                    &mut logits,
                    &mut picks[..moe_layers * 2 * c.topk as usize]
                )
            );
        }
        {
            let mut one = [&mut s0];
            assert_eq!(
                Err(Error::InvalidToken),
                Session::<Synthetic>::step_batch(
                    &mut one,
                    &[48],
                    &mut logits[..48],
                    &mut picks[..moe_layers * c.topk as usize]
                )
            );
        }
        assert_eq!(0, s0.state.position);
        s1.state.poisoned = true;
        {
            let mut both = [&mut s0, &mut s1];
            assert_eq!(
                Err(Error::CpuPoisonedState),
                Session::<Synthetic>::step_batch(
                    &mut both,
                    &[1, 2],
                    &mut logits,
                    &mut picks[..moe_layers * 2 * c.topk as usize]
                )
            );
        }
        assert!(!s0.state.poisoned);
        let _ = round_bf16(0.0);
    }
}
