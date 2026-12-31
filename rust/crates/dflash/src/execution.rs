//! The draft dataflow is encoded through typed operator callbacks, never
//! through a copied model binding.
//!
//! Port of `zig/src/families/dflash/execution.zig` (276 lines). The Zig
//! `ops: op.Ops` value (an opaque pointer plus vtable) becomes a `&mut dyn
//! Ops` trait object; errors carry the upstream names, and the optional
//! `add` vtable entry becomes `Ops::add` returning `Option`.

use tensorfold_core::dflash_checkpoint::DType;

use crate::absorb_batch::Span;
use crate::config::{self, Config, Variant};
use crate::operators::{
    self, Attention, BlockMask, Context, Conv, Head, Lattice, Mode, Norm, Ops, Preparation, Rotary,
    View,
};
use crate::weights::{Graph, TensorRef};

/// Why a draft dataflow call was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Config(config::Error),
    Operators(operators::Error),
    BadDraftContext,
    BadCommittedTaps,
    BadRuntimeBlock,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => e.fmt(f),
            Error::Operators(e) => e.fmt(f),
            Error::BadDraftContext => f.write_str("BadDraftContext"),
            Error::BadCommittedTaps => f.write_str("BadCommittedTaps"),
            Error::BadRuntimeBlock => f.write_str("BadRuntimeBlock"),
            Error::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<operators::Error> for Error {
    fn from(e: operators::Error) -> Self {
        Error::Operators(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// The projected check (upstream `execution.zig:7  project`).
fn project(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    weight: TensorRef<'_>,
    mode: Mode,
) -> Result<View> {
    if weight.shape.len() != 2
        || weight.dtype != DType::BF16
        || x.dtype != DType::BF16
        || x.width != weight.shape[1] as u32
    {
        return Err(operators::Error::DraftOperatorShape.into());
    }
    let width = weight.shape[0] as u32;
    let y = ops.project(frame, x, weight, mode)?;
    y.check(x.rows, width, DType::BF16)?;
    Ok(y)
}

/// The norm check (upstream `execution.zig:14  norm`).
fn norm(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    weight: TensorRef<'_>,
    eps: f32,
    heads: u32,
    dim: u32,
) -> Result<View> {
    if weight.shape.len() != 1 || weight.shape[0] != dim as usize || x.width != heads * dim {
        return Err(operators::Error::DraftOperatorShape.into());
    }
    let y = ops.norm(
        frame,
        x,
        Norm {
            weight,
            eps,
            heads,
            head_dim: dim,
        },
    )?;
    y.check(x.rows, x.width, DType::BF16)?;
    Ok(y)
}

/// The rope check (upstream `execution.zig:21  rotate`).
fn rotate(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    positions: &[u64],
    heads: u32,
    c: &Config,
) -> Result<View> {
    let y = ops.rope(
        frame,
        x,
        Rotary {
            positions,
            heads,
            dim: c.head_dim,
            theta: c.theta,
        },
    )?;
    y.check(x.rows, x.width, DType::BF16)?;
    Ok(y)
}

/// `x + y` over the optional residual operator (upstream `execution.zig:26  add`).
fn add(ops: &mut dyn Ops, frame: u64, x: View, y: View) -> Result<View> {
    let Some(sum) = ops.add(frame, x, y) else {
        return Err(operators::Error::DraftOperatorShape.into());
    };
    y.check(x.rows, x.width, DType::BF16)?;
    let z = sum?;
    z.check(x.rows, x.width, DType::BF16)?;
    Ok(z)
}

/// `block`: rows a conv window spans; a batched pass stacks several streams'
/// blocks (upstream `execution.zig:35  convolve`).
#[allow(clippy::too_many_arguments)]
fn convolve(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    dynamic: View,
    weights: &crate::weights::Conv<'_>,
    branch: u32,
    residual: Option<View>,
    c: &Config,
    block: u32,
) -> Result<View> {
    dynamic.check(x.rows, c.dynamic_width(), DType::BF16)?;
    if let Some(r) = residual {
        r.check(x.rows, x.width, DType::BF16)?;
    }
    let y = ops.conv(
        frame,
        x,
        Conv {
            dynamic,
            base: weights.base.clone(),
            branch,
            group: c.group,
            block,
            residual,
        },
    )?;
    y.check(x.rows, c.hidden, DType::BF16)?;
    Ok(y)
}

/// The committed taps' append (upstream `execution.zig:43  append`).
#[allow(clippy::too_many_arguments)]
pub fn append(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    taps: View,
    positions: &[u64],
    next: Context,
) -> Result<()> {
    check_append(g, preparation, context, taps, positions, next)?;
    let frame = ops.begin()?;
    let result = (|| -> Result<()> {
        let transaction = ops.context_begin(context)?;
        let inner = (|| -> Result<()> {
            encode_append(ops, g, preparation, taps, positions, frame, transaction)?;
            ops.context_commit(transaction, frame, next)?;
            Ok(())
        })();
        if inner.is_err() {
            ops.context_abort(transaction);
        }
        inner
    })();
    ops.release(frame);
    result
}

/// The append's checks (upstream `execution.zig:56  checkAppend`).
fn check_append(
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    taps: View,
    positions: &[u64],
    next: Context,
) -> Result<()> {
    preparation.check()?;
    let c = &g.config;
    c.check()?;
    let expected_end = context
        .end
        .checked_add(positions.len() as u64)
        .ok_or(Error::BadDraftContext)?;
    if context.cache == 0
        || context.begin > context.end
        || next.cache != context.cache
        || positions.is_empty()
        || next.end != expected_end
        || next.begin
            != context
                .begin
                .max(next.end.saturating_sub(c.span() as u64 - 1))
    {
        return Err(Error::BadDraftContext);
    }
    for (i, &p) in positions.iter().enumerate() {
        if p != context.end + i as u64 || p >= next.end {
            return Err(Error::BadCommittedTaps);
        }
    }
    taps.check(positions.len() as u32, c.ring_width(), DType::BF16)?;
    Ok(())
}

/// Where appended keys and values go: a transaction's context, or a batched
/// pass's stream (upstream `execution.zig:68  Sink`).
enum Sink {
    Transaction(u64),
    Stream(u32),
}

/// The append's encode into a transaction (upstream `execution.zig:70  encodeAppend`).
fn encode_append(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    taps: View,
    positions: &[u64],
    frame: u64,
    transaction: u64,
) -> Result<()> {
    encode_append_to(
        ops,
        g,
        preparation,
        taps,
        positions,
        frame,
        Sink::Transaction(transaction),
    )
}

/// The append's encode (upstream `execution.zig:72  encodeAppendTo`).
#[allow(clippy::too_many_arguments)]
fn encode_append_to(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    taps: View,
    positions: &[u64],
    frame: u64,
    sink: Sink,
) -> Result<()> {
    let c = &g.config;
    // a v1 ring holds rows already fused and normed (the target's taps pass ran fc and hidden_norm)
    let hidden = if c.variant == Variant::V1 {
        taps
    } else {
        let fused = project(ops, frame, taps, g.fusion.clone(), preparation.mode)?;
        norm(ops, frame, fused, g.hidden_norm.clone(), c.eps, 1, c.hidden)?
    };
    for (i, layer) in g.layers.iter().enumerate() {
        let raw_keys = project(
            ops,
            frame,
            hidden,
            layer.attention.k.clone(),
            preparation.mode,
        )?;
        let keys = norm(
            ops,
            frame,
            raw_keys,
            layer.attention.k_norm.clone(),
            c.eps,
            c.kv_heads,
            c.head_dim,
        )?;
        let keys = rotate(ops, frame, keys, positions, c.kv_heads, c)?;
        let values = project(
            ops,
            frame,
            hidden,
            layer.attention.v.clone(),
            preparation.mode,
        )?;
        match sink {
            Sink::Transaction(t) => {
                ops.context_append(frame, t, i as u32, keys, values, positions)?;
            }
            Sink::Stream(k) => {
                ops.stream_append(frame, k, i as u32, keys, values, positions)?;
            }
        }
    }
    Ok(())
}

/// append then forwardBlock in one frame: one commit and one wait for the
/// committed taps and the block that reads them
/// (upstream `execution.zig:88  appendBlock`).
#[allow(clippy::too_many_arguments)]
pub fn append_block(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    taps: View,
    positions: &[u64],
    next: Context,
    anchor: u32,
    block: u32,
) -> Result<Lattice> {
    if !(2..=16).contains(&block) {
        return Err(Error::BadRuntimeBlock);
    }
    check_append(g, preparation, context, taps, positions, next)?;
    if anchor >= g.config.vocab || next.end - next.begin > g.config.span() as u64 - 1 {
        return Err(Error::BadDraftContext);
    }
    let frame = ops.begin()?;
    let result = (|| -> Result<Lattice> {
        let transaction = ops.context_begin(context)?;
        let inner = (|| -> Result<Lattice> {
            encode_append_to(
                ops,
                g,
                preparation,
                taps,
                positions,
                frame,
                Sink::Transaction(transaction),
            )?;
            ops.context_stage(transaction, frame, next)?;
            let output = encode(ops, g, preparation, next, anchor, frame, block, &[])?;
            let lattice = ops.lattice(frame, output.head, output.projected, &g.config)?;
            lattice.check(&g.config)?;
            Ok(lattice)
        })();
        ops.context_abort(transaction); // completed: clears the stage mark
        inner
    })();
    ops.release(frame);
    result
}

/// A finished draft call's views (upstream `execution.zig:106  Output`).
pub struct Output {
    pub head: Head,
    pub projected: View,
}

/// The walk's start checks (upstream `execution.zig:110  start`).
fn start(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
) -> Result<u64> {
    preparation.check()?;
    g.config.check()?;
    if anchor >= g.config.vocab
        || context.cache == 0
        || context.begin > context.end
        || context.end - context.begin > g.config.span() as u64 - 1
    {
        return Err(Error::BadDraftContext);
    }
    ops.begin().map_err(Error::from)
}

/// One stream of a block pass (upstream `execution.zig:118  encode`).
#[allow(clippy::too_many_arguments)]
fn encode(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    frame: u64,
    block: u32,
    given: &[u32],
) -> Result<Output> {
    encode_streams(
        ops,
        g,
        preparation,
        &[Stream { context, anchor }],
        frame,
        block,
        given,
    )
}

/// A stream of a batched block pass: its context and anchor (its caches are
/// the backend's batch, in stream order) (upstream `execution.zig:121  Stream`).
pub struct Stream {
    pub context: Context,
    pub anchor: u32,
}

/// Every stream's block stacked in one pass, weights read once; each stream
/// attends to its own context (upstream `execution.zig:124  encodeStreams`).
#[allow(clippy::too_many_arguments)]
pub fn encode_streams(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    streams: &[Stream],
    frame: u64,
    block: u32,
    given: &[u32],
) -> Result<Output> {
    let c = &g.config;
    let n = streams.len() as u32;
    let rows = n * block;
    if n == 0 || rows > 128 || (n > 1 && !given.is_empty()) {
        return Err(Error::BadRuntimeBlock);
    }
    let mut ids = [c.mask; 128];
    let mut positions = [0u64; 128];
    let mut contexts = [Context::default(); 8];
    if n > contexts.len() as u32 {
        return Err(Error::BadRuntimeBlock);
    }
    for (k, s) in streams.iter().enumerate() {
        contexts[k] = s.context;
        ids[k * block as usize] = s.anchor;
        for (i, p) in positions[k * block as usize..][..block as usize]
            .iter_mut()
            .enumerate()
        {
            *p = s.context.end.checked_add(i as u64).ok_or(Error::Overflow)?;
        }
    }
    for (i, &t) in given.iter().enumerate() {
        ids[i + 1] = t;
    }
    let rows = rows as usize;
    let streams_ctx: &[Context] = if n > 1 { &contexts[..n as usize] } else { &[] };
    let mut hidden = ops.embed(frame, g.embed.clone(), &ids[..rows])?;
    hidden.check(rows as u32, c.hidden, DType::BF16)?;
    if c.variant == Variant::V1 {
        hidden = layers_v1(
            ops,
            g,
            preparation,
            frame,
            hidden,
            &positions[..rows],
            streams[0].context,
            streams_ctx,
            block,
        )?;
    } else {
        for (i, layer) in g.layers.iter().enumerate() {
            let residual = hidden;
            let xn = norm(
                ops,
                frame,
                hidden,
                layer.input_norm.clone(),
                c.eps,
                1,
                c.hidden,
            )?;
            let dynamic = project(
                ops,
                frame,
                xn,
                layer.attention_conv.projection.clone(),
                preparation.mode,
            )?;
            let input = convolve(
                ops,
                frame,
                xn,
                dynamic,
                &layer.attention_conv,
                0,
                None,
                c,
                block,
            )?;
            let q_raw = project(
                ops,
                frame,
                input,
                layer.attention.q.clone(),
                preparation.mode,
            )?;
            let query = norm(
                ops,
                frame,
                q_raw,
                layer.attention.q_norm.clone(),
                c.eps,
                c.heads,
                c.head_dim,
            )?;
            let query = rotate(ops, frame, query, &positions[..rows], c.heads, c)?;
            let k_raw = project(
                ops,
                frame,
                input,
                layer.attention.k.clone(),
                preparation.mode,
            )?;
            let keys = norm(
                ops,
                frame,
                k_raw,
                layer.attention.k_norm.clone(),
                c.eps,
                c.kv_heads,
                c.head_dim,
            )?;
            let keys = rotate(ops, frame, keys, &positions[..rows], c.kv_heads, c)?;
            let values = project(
                ops,
                frame,
                input,
                layer.attention.v.clone(),
                preparation.mode,
            )?;
            let attended = ops.attention(
                frame,
                Attention {
                    context: streams[0].context,
                    config: *c,
                    layer: i as u32,
                    query,
                    keys,
                    values,
                    positions: &positions[..rows],
                    mask: BlockMask::AllSlots,
                    streams: streams_ctx,
                    block,
                },
            )?;
            attended.check(rows as u32, c.q_width(), DType::BF16)?;
            let o_raw = project(
                ops,
                frame,
                attended,
                layer.attention.o.clone(),
                preparation.mode,
            )?;
            hidden = convolve(
                ops,
                frame,
                o_raw,
                dynamic,
                &layer.attention_conv,
                1,
                Some(residual),
                c,
                block,
            )?;
            let residual = hidden;
            let post = norm(
                ops,
                frame,
                hidden,
                layer.post_norm.clone(),
                c.eps,
                1,
                c.hidden,
            )?;
            let dyn_mlp = project(
                ops,
                frame,
                post,
                layer.mlp_conv.projection.clone(),
                preparation.mode,
            )?;
            let mlp_input = convolve(
                ops,
                frame,
                post,
                dyn_mlp,
                &layer.mlp_conv,
                0,
                None,
                c,
                block,
            )?;
            let gate = project(
                ops,
                frame,
                mlp_input,
                layer.mlp.gate.clone(),
                preparation.mode,
            )?;
            let up = project(
                ops,
                frame,
                mlp_input,
                layer.mlp.up.clone(),
                preparation.mode,
            )?;
            let activated = ops.swiglu(frame, gate, up)?;
            activated.check(rows as u32, c.intermediate, DType::BF16)?;
            let d_raw = project(
                ops,
                frame,
                activated,
                layer.mlp.down.clone(),
                preparation.mode,
            )?;
            hidden = convolve(
                ops,
                frame,
                d_raw,
                dyn_mlp,
                &layer.mlp_conv,
                1,
                Some(residual),
                c,
                block,
            )?;
        }
    }
    // one stream heads only its mask rows; a batch heads every row and each stream's lattice skips its anchor
    let masks = if n == 1 {
        ops.mask_rows(frame, hidden, 1, block - 1)?
    } else {
        hidden
    };
    let headed = if n == 1 { block - 1 } else { rows as u32 };
    masks.check(headed, c.hidden, DType::BF16)?;
    let last = norm(ops, frame, masks, g.norm.clone(), c.eps, 1, c.hidden)?;
    let head = ops.head(frame, last)?;
    if head.logits.handle == 0
        || head.logits.rows != headed
        || head.logits.dtype != DType::BF16
        || head.logits.width == 0
        || head.logits.width > c.vocab
        || head.logits.stride < head.logits.width
    {
        return Err(operators::Error::DraftOperatorShape.into());
    }
    match head.token_ids {
        Some(mapping) => mapping.check(1, head.logits.width, DType::U32)?,
        None => {
            if head.logits.width != c.vocab {
                return Err(operators::Error::DraftCandidateId.into());
            }
        }
    }
    // a v1 draft has no selector projection: its lattice reads none (rank 0), so the final rows stand in
    let projected = if c.variant == Variant::V1 {
        last
    } else {
        project(
            ops,
            frame,
            last,
            g.hidden_projection.clone(),
            preparation.mode,
        )?
    };
    Ok(Output { head, projected })
}

/// A DFlash v1 body: attention and a SwiGLU MLP a layer, each added to its
/// residual (no conv kernels) (upstream `execution.zig:169  layersV1`).
#[allow(clippy::too_many_arguments)]
fn layers_v1(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    frame: u64,
    embedded: View,
    positions: &[u64],
    context: Context,
    contexts: &[Context],
    block: u32,
) -> Result<View> {
    let c = &g.config;
    let rows = embedded.rows;
    let mut hidden = embedded;
    for (i, layer) in g.layers.iter().enumerate() {
        let xn = norm(
            ops,
            frame,
            hidden,
            layer.input_norm.clone(),
            c.eps,
            1,
            c.hidden,
        )?;
        let q_raw = project(ops, frame, xn, layer.attention.q.clone(), preparation.mode)?;
        let query = norm(
            ops,
            frame,
            q_raw,
            layer.attention.q_norm.clone(),
            c.eps,
            c.heads,
            c.head_dim,
        )?;
        let query = rotate(ops, frame, query, positions, c.heads, c)?;
        let k_raw = project(ops, frame, xn, layer.attention.k.clone(), preparation.mode)?;
        let keys = norm(
            ops,
            frame,
            k_raw,
            layer.attention.k_norm.clone(),
            c.eps,
            c.kv_heads,
            c.head_dim,
        )?;
        let keys = rotate(ops, frame, keys, positions, c.kv_heads, c)?;
        let values = project(ops, frame, xn, layer.attention.v.clone(), preparation.mode)?;
        let attended = ops.attention(
            frame,
            Attention {
                context,
                config: *c,
                layer: i as u32,
                query,
                keys,
                values,
                positions,
                mask: BlockMask::AllSlots,
                streams: contexts,
                block,
            },
        )?;
        attended.check(rows, c.q_width(), DType::BF16)?;
        let o = project(
            ops,
            frame,
            attended,
            layer.attention.o.clone(),
            preparation.mode,
        )?;
        hidden = add(ops, frame, hidden, o)?;
        let post = norm(
            ops,
            frame,
            hidden,
            layer.post_norm.clone(),
            c.eps,
            1,
            c.hidden,
        )?;
        let gate = project(ops, frame, post, layer.mlp.gate.clone(), preparation.mode)?;
        let up = project(ops, frame, post, layer.mlp.up.clone(), preparation.mode)?;
        let activated = ops.swiglu(frame, gate, up)?;
        activated.check(rows, c.intermediate, DType::BF16)?;
        let down = project(
            ops,
            frame,
            activated,
            layer.mlp.down.clone(),
            preparation.mode,
        )?;
        hidden = add(ops, frame, hidden, down)?;
    }
    Ok(hidden)
}

/// A stream's new taps for a batched pass: absorbed into its caches before
/// its block reads them (upstream `execution.zig:190  Absorb`).
pub struct Absorb<'a> {
    pub taps: View,
    pub positions: &'a [u64],
}

/// Several streams' new taps stacked in one pass; each span's keys and values
/// go to that stream's caches (upstream `execution.zig:193  Stacked`).
pub struct Stacked<'a> {
    pub taps: View,
    pub positions: &'a [u64],
    pub spans: &'a [Span],
}

/// One read of each absorb weight for every stacked row, each row's position
/// its own stream's (upstream `execution.zig:196  encodeStacked`).
pub fn encode_stacked(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    frame: u64,
    s: &Stacked<'_>,
) -> Result<()> {
    let c = &g.config;
    s.taps
        .check(s.positions.len() as u32, c.ring_width(), DType::BF16)?;
    let mut next: u32 = 0;
    for span in s.spans {
        if span.rows == 0 || span.first != next {
            return Err(Error::BadCommittedTaps);
        }
        next = next.checked_add(span.rows).ok_or(Error::Overflow)?;
    }
    if next != s.positions.len() as u32 {
        return Err(Error::BadCommittedTaps);
    }
    let hidden = if c.variant == Variant::V1 {
        s.taps
    } else {
        let fused = project(ops, frame, s.taps, g.fusion.clone(), preparation.mode)?;
        norm(ops, frame, fused, g.hidden_norm.clone(), c.eps, 1, c.hidden)?
    };
    for (i, layer) in g.layers.iter().enumerate() {
        let raw_keys = project(
            ops,
            frame,
            hidden,
            layer.attention.k.clone(),
            preparation.mode,
        )?;
        let keys = norm(
            ops,
            frame,
            raw_keys,
            layer.attention.k_norm.clone(),
            c.eps,
            c.kv_heads,
            c.head_dim,
        )?;
        let keys = rotate(ops, frame, keys, s.positions, c.kv_heads, c)?;
        let values = project(
            ops,
            frame,
            hidden,
            layer.attention.v.clone(),
            preparation.mode,
        )?;
        for span in s.spans {
            let k = ops.mask_rows(frame, keys, span.first, span.rows)?;
            let v = ops.mask_rows(frame, values, span.first, span.rows)?;
            ops.stream_append(
                frame,
                span.stream,
                i as u32,
                k,
                v,
                &s.positions[span.first as usize..][..span.rows as usize],
            )?;
        }
    }
    Ok(())
}

/// Each stream's new taps through its own absorb pass, in stream order
/// (upstream `execution.zig:221  encodeAbsorbs`).
pub fn encode_absorbs(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    frame: u64,
    absorbs: &[Option<Absorb<'_>>],
) -> Result<()> {
    for (k, absorb) in absorbs.iter().enumerate() {
        if let Some(a) = absorb {
            a.taps
                .check(a.positions.len() as u32, g.config.ring_width(), DType::BF16)?;
            encode_append_to(
                ops,
                g,
                preparation,
                a.taps,
                a.positions,
                frame,
                Sink::Stream(k as u32),
            )?;
        }
    }
    Ok(())
}

/// In one frame, absorb taps (stacked, or per stream), draft 2-8 blocks and
/// build each lattice without its anchor row
/// (upstream `execution.zig:228  absorbBlocks`).
#[allow(clippy::too_many_arguments)]
pub fn absorb_blocks(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    frame: u64,
    absorbs: &[Option<Absorb<'_>>],
    stacked: Option<&Stacked<'_>>,
    streams: &[Stream],
    block: u32,
    out: &mut [Lattice],
) -> Result<()> {
    preparation.check()?;
    g.config.check()?;
    if !(2..=16).contains(&block)
        || streams.len() < 2
        || streams.len() * block as usize > 128
        || out.len() != streams.len()
        || absorbs.len() != streams.len()
    {
        return Err(Error::BadRuntimeBlock);
    }
    for s in streams {
        if s.anchor >= g.config.vocab
            || s.context.cache == 0
            || s.context.begin > s.context.end
            || s.context.end - s.context.begin > g.config.span() as u64 - 1
        {
            return Err(Error::BadDraftContext);
        }
    }
    if let Some(s) = stacked {
        encode_stacked(ops, g, preparation, frame, s)?;
    } else {
        encode_absorbs(ops, g, preparation, frame, absorbs)?;
    }
    let output = encode_streams(ops, g, preparation, streams, frame, block, &[])?;
    ops.lattices(frame, output.head, output.projected, &g.config, block, out)?;
    for l in out.iter() {
        l.check(&g.config)?;
    }
    Ok(())
}

/// The finished call to a consumer (upstream `execution.zig:240  forwardToBlock`).
#[allow(clippy::too_many_arguments)]
pub fn forward_to_block(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    block: u32,
    consumer: &mut dyn FnMut(u64, Output, &Config) -> Result<()>,
) -> Result<()> {
    if !(2..=16).contains(&block) {
        return Err(Error::BadRuntimeBlock);
    }
    let frame = start(ops, g, preparation, context, anchor)?;
    let result = (|| -> Result<()> {
        let output = encode(ops, g, preparation, context, anchor, frame, block, &[])?;
        consumer(frame, output, &g.config)
    })();
    ops.release(frame);
    result
}

/// The config's default block (upstream `execution.zig:247  forwardTo`).
pub fn forward_to(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    consumer: &mut dyn FnMut(u64, Output, &Config) -> Result<()>,
) -> Result<()> {
    forward_to_block(
        ops,
        g,
        preparation,
        context,
        anchor,
        g.config.block,
        consumer,
    )
}

/// The block's lattice (upstream `execution.zig:250  forwardBlock`).
pub fn forward_block(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    block: u32,
) -> Result<Lattice> {
    if !(2..=16).contains(&block) {
        return Err(Error::BadRuntimeBlock);
    }
    let frame = start(ops, g, preparation, context, anchor)?;
    let result = (|| -> Result<Lattice> {
        let output = encode(ops, g, preparation, context, anchor, frame, block, &[])?;
        let lattice = ops.lattice(frame, output.head, output.projected, &g.config)?;
        lattice.check(&g.config)?;
        Ok(lattice)
    })();
    ops.release(frame);
    result
}

/// A block whose first positions after the anchor hold given tokens, not
/// masks (later positions see them) (upstream `execution.zig:263  forwardGiven`).
#[allow(clippy::too_many_arguments)]
pub fn forward_given(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    given: &[u32],
    block: u32,
) -> Result<Lattice> {
    if !(2..=16).contains(&block) || given.len() + 1 >= block as usize {
        return Err(Error::BadRuntimeBlock);
    }
    let frame = start(ops, g, preparation, context, anchor)?;
    let result = (|| -> Result<Lattice> {
        let output = encode(ops, g, preparation, context, anchor, frame, block, given)?;
        let lattice = ops.lattice(frame, output.head, output.projected, &g.config)?;
        lattice.check(&g.config)?;
        Ok(lattice)
    })();
    ops.release(frame);
    result
}

/// The config's default block (upstream `execution.zig:274  forward`).
pub fn forward(
    ops: &mut dyn Ops,
    g: &Graph<'_>,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
) -> Result<Lattice> {
    forward_block(ops, g, preparation, context, anchor, g.config.block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{Store, TOY_V1};
    use crate::selector::Options;
    use crate::session::{Batch, Session};
    use crate::weights;
    use tensorfold_core::dflash_checkpoint::{DType, Linear, Tensor};

    /// Fake operators prove the DFlash v1 schedule: a plain qwen3 body, two
    /// residual adds a layer, no conv, no selector
    /// (upstream `execution_v1_test.zig:8  const Fake`).
    #[derive(Default)]
    struct Fake {
        handle: u64,
        projects: u32,
        adds: u32,
        attends: u32,
        appends: u32,
        commits: u32,
        ids: [u32; 16],
        positions: [u64; 16],
        headed: u32,
        no_add: bool,
    }

    impl Fake {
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
    }

    impl Ops for Fake {
        fn begin(&mut self) -> operators::Result<u64> {
            self.handle += 1;
            Ok(self.handle)
        }

        fn release(&mut self, _frame: u64) {}

        fn project(
            &mut self,
            _frame: u64,
            x: View,
            weight: Tensor<'_>,
            _mode: Mode,
        ) -> operators::Result<View> {
            if weight.data.is_empty() {
                return Err(operators::Error::DraftOperatorShape);
            }
            self.projects += 1;
            let width = weight.shape[0] as u32;
            Ok(self.view(x.rows, width))
        }

        fn norm(&mut self, _frame: u64, x: View, n: Norm<'_>) -> operators::Result<View> {
            if x.width != n.heads * n.head_dim {
                return Err(operators::Error::DraftOperatorShape);
            }
            let (rows, width) = (x.rows, x.width);
            Ok(self.view(rows, width))
        }

        fn embed(
            &mut self,
            _frame: u64,
            _weight: Linear<'_>,
            ids: &[u32],
        ) -> operators::Result<View> {
            self.ids[..ids.len()].copy_from_slice(ids);
            let rows = ids.len() as u32;
            Ok(self.view(rows, TOY_V1.hidden))
        }

        fn conv(&mut self, _frame: u64, _x: View, _p: Conv<'_>) -> operators::Result<View> {
            Err(operators::Error::DraftOperatorShape)
        }

        fn rope(&mut self, _frame: u64, x: View, a: Rotary<'_>) -> operators::Result<View> {
            if a.positions.len() <= 16 {
                self.positions[..a.positions.len()].copy_from_slice(a.positions);
            }
            let (rows, width) = (x.rows, x.width);
            Ok(self.view(rows, width))
        }

        fn attention(&mut self, _frame: u64, a: Attention<'_>) -> operators::Result<View> {
            if a.mask != BlockMask::AllSlots
                || a.layer != self.attends
                || a.query.rows != a.positions.len() as u32
                || a.positions.first().copied() != Some(a.context.end)
            {
                return Err(operators::Error::DraftOperatorShape);
            }
            self.attends += 1;
            let (rows, width) = (a.query.rows, a.config.q_width());
            Ok(self.view(rows, width))
        }

        fn swiglu(&mut self, _frame: u64, gate: View, up: View) -> operators::Result<View> {
            if gate.width != up.width || gate.rows != up.rows {
                return Err(operators::Error::DraftOperatorShape);
            }
            let (rows, width) = (gate.rows, gate.width);
            Ok(self.view(rows, width))
        }

        fn mask_rows(
            &mut self,
            _frame: u64,
            x: View,
            first: u32,
            count: u32,
        ) -> operators::Result<View> {
            if first != 1 || count != x.rows - 1 {
                return Err(operators::Error::DraftOperatorShape);
            }
            let width = x.width;
            Ok(self.view(count, width))
        }

        fn head(&mut self, _frame: u64, x: View) -> operators::Result<Head> {
            self.headed = x.rows;
            let rows = x.rows;
            let logits = self.view(rows, TOY_V1.vocab);
            Ok(Head {
                logits,
                token_ids: None,
            })
        }

        fn lattice(
            &mut self,
            _frame: u64,
            head: Head,
            _projected: View,
            c: &Config,
        ) -> operators::Result<Lattice> {
            let rows = head.logits.rows as usize;
            let topk = c.topk as usize;
            let mut candidates = vec![0u32; rows * topk];
            let mut unary = vec![0.0f32; rows * topk];
            for d in 0..rows {
                candidates[d * topk] = (10 + d) as u32;
                unary[d * topk] = 0.0;
                candidates[d * topk + 1] = (40 + d) as u32;
                unary[d * topk + 1] = -20.0;
            }
            Ok(Lattice {
                depth: head.logits.rows,
                topk: c.topk,
                rank: c.rank,
                candidates,
                unary,
                projected: vec![0.0; rows * c.rank as usize],
            })
        }

        fn lattices(
            &mut self,
            _frame: u64,
            _head: Head,
            _projected: View,
            _c: &Config,
            _block: u32,
            _out: &mut [Lattice],
        ) -> operators::Result<()> {
            Err(operators::Error::DraftOperatorShape)
        }

        fn context_begin(&mut self, _p: Context) -> operators::Result<u64> {
            Ok(1)
        }

        fn context_append(
            &mut self,
            _frame: u64,
            _transaction: u64,
            layer: u32,
            keys: View,
            values: View,
            positions: &[u64],
        ) -> operators::Result<()> {
            if layer != self.appends
                || keys.rows != positions.len() as u32
                || values.rows != keys.rows
            {
                return Err(operators::Error::DraftOperatorShape);
            }
            self.appends += 1;
            Ok(())
        }

        fn context_commit(
            &mut self,
            _transaction: u64,
            _frame: u64,
            _next: Context,
        ) -> operators::Result<()> {
            self.commits += 1;
            Ok(())
        }

        fn context_stage(
            &mut self,
            _transaction: u64,
            _frame: u64,
            _next: Context,
        ) -> operators::Result<()> {
            Ok(())
        }

        fn context_abort(&mut self, _transaction: u64) {}

        fn stream_append(
            &mut self,
            _frame: u64,
            _stream: u32,
            _layer: u32,
            _keys: View,
            _values: View,
            _positions: &[u64],
        ) -> operators::Result<()> {
            Err(operators::Error::DraftOperatorShape)
        }

        fn add(&mut self, _frame: u64, x: View, y: View) -> Option<operators::Result<View>> {
            if self.no_add {
                return None;
            }
            if x.rows != y.rows || x.width != y.width || x.width != TOY_V1.hidden {
                return Some(Err(operators::Error::DraftOperatorShape));
            }
            self.adds += 1;
            let (rows, width) = (x.rows, x.width);
            Some(Ok(self.view(rows, width)))
        }
    }

    fn taps() -> Batch<'static> {
        static POSITIONS: [u64; 2] = [0, 1];
        Batch {
            values: View {
                handle: 99,
                rows: 2,
                width: TOY_V1.ring_width(),
                stride: TOY_V1.ring_width(),
                dtype: DType::BF16,
            },
            positions: &POSITIONS,
            layers: TOY_V1.taps,
            target_end: 2,
        }
    }

    /// Mirrors `execution_v1_test.zig:131  test "a v1 block runs attention and an MLP a layer, two residual adds each, and heads its fifteen mask rows"`.
    #[test]
    fn a_v1_block_runs_attention_and_an_mlp_a_layer_two_residual_adds_each_and_heads_its_fifteen_mask_rows()
     {
        let store = Store::init_config(TOY_V1);
        let g = store.graph().unwrap();
        let mut fake = Fake::default();
        let mut state = Session::init(TOY_V1, 1, 0).unwrap();
        let p = Preparation {
            mode: Mode::Bf16Reference,
            ..Preparation::default()
        };
        state.absorb(&mut fake, &g, &p, &taps()).unwrap();
        assert_eq!(3, fake.appends);
        // the context append from fused ring rows: k and v a layer, no fc (the target's taps pass ran it)
        assert_eq!(2 * 3, fake.projects);
        fake.projects = 0;
        let first = state.first_draw().unwrap();
        let tree = state
            .tree_block(
                &mut fake,
                &g,
                &p,
                5,
                first,
                16,
                Options {
                    nodes: 15,
                    ..Options::default()
                },
            )
            .unwrap();
        assert_eq!(
            &fake.ids,
            &[
                5, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62
            ]
        );
        assert_eq!(
            &fake.positions,
            &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(3, fake.attends);
        assert_eq!(6, fake.adds);
        // q, k, v, o, gate, up and down a layer, and no selector projection
        assert_eq!(7 * 3, fake.projects);
        assert_eq!(15, fake.headed);
        // with no selector, a confident lattice is a chain of each depth's best
        assert_eq!(15, tree.tokens.len());
        for (d, (&token, &parent)) in tree.tokens.iter().zip(tree.parents.iter()).enumerate() {
            assert_eq!(10 + d as u32, token);
            assert_eq!(d as i32 - 1, parent);
        }
    }

    /// Mirrors `execution_v1_test.zig:154  test "a v1 graph holds no conv or selector tensor"`.
    #[test]
    fn a_v1_graph_holds_no_conv_or_selector_tensor() {
        let store = Store::init_config(TOY_V1);
        let g = store.graph().unwrap();
        assert_eq!(11 * 3 + 3, weights::names(&TOY_V1).len());
        assert_eq!(0, g.hidden_projection.data.len());
        assert_eq!(0, g.predecessor.data.len());
        assert_eq!(0, g.successor.data.len());
        for l in &g.layers {
            assert_eq!(
                0,
                l.attention_conv.projection.data.len() + l.mlp_conv.base.data.len()
            );
        }
        assert!(g.native_bytes().unwrap() > 0);
    }

    /// Mirrors `execution_v1_test.zig:167  test "a v1 block without an add operator is refused, not run without its residuals"`.
    #[test]
    fn a_v1_block_without_an_add_operator_is_refused_not_run_without_its_residuals() {
        let store = Store::init_config(TOY_V1);
        let g = store.graph().unwrap();
        let mut fake = Fake {
            no_add: true,
            ..Fake::default()
        };
        let p = Preparation {
            mode: Mode::Bf16Reference,
            ..Preparation::default()
        };
        let result = forward_block(
            &mut fake,
            &g,
            &p,
            Context {
                cache: 1,
                begin: 0,
                end: 2,
            },
            5,
            16,
        );
        assert_eq!(
            Err(Error::Operators(operators::Error::DraftOperatorShape)),
            result.map(|_| ())
        );
    }

    /// Mirrors `execution_v1_test.zig:175  test "a v1 drafter's context keeps its whole span, not just the sliding window"`.
    #[test]
    fn a_v1_drafters_context_keeps_its_whole_span_not_just_the_sliding_window() {
        let c = Config {
            history: 64,
            ..TOY_V1
        };
        let s = Session::init(c, 1, 0).unwrap();
        let positions: [u64; 40] = std::array::from_fn(|i| i as u64);
        let values = View {
            handle: 2,
            rows: 40,
            width: c.ring_width(),
            stride: c.ring_width(),
            dtype: DType::BF16,
        };
        let next = s
            .admit(&Batch {
                values,
                positions: &positions,
                layers: c.taps,
                target_end: 40,
            })
            .unwrap();
        assert_eq!(0, next.begin);
        let windowed = Session::init(TOY_V1, 1, 0).unwrap();
        let cropped = windowed
            .admit(&Batch {
                values: View {
                    width: TOY_V1.ring_width(),
                    stride: TOY_V1.ring_width(),
                    ..values
                },
                positions: &positions,
                layers: TOY_V1.taps,
                target_end: 40,
            })
            .unwrap();
        assert_eq!(40 - 31, cropped.begin);
    }
}
