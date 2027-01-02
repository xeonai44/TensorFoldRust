//! The five-layer draft dataflow is encoded through typed native
//! callbacks, never through a copied model binding.
//!
//! Port of `zig/src/families/qwen27/dflash/execution.zig` (167 lines) —
//! the draft dataflow over the Ops protocol. macOS-gated (the adapters
//! are).

#![cfg(target_os = "macos")]

use tensorfold_safetensors::{DType, Tensor};

use crate::dflash::config::Config;
use crate::dflash::operators::{self, Context, Error, Head, Lattice, Mode, Ops, Preparation, View};
use crate::dflash::weights::{Conv as DraftConv, Graph};

fn map(e: Error) -> Error {
    e
}

/// The projected check (upstream execution.zig:7  project).
fn project(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    weight: &Tensor<'_>,
    mode: Mode,
) -> Result<View, Error> {
    if weight.rank() != 2
        || weight.dtype != DType::BF16
        || x.dtype != DType::BF16
        || x.width != weight.shape[1] as u32
    {
        return Err(Error::DraftOperatorShape);
    }
    let y = ops.project(frame, x, weight.clone(), mode)?;
    y.check(x.rows, weight.shape[0] as u32, DType::BF16)?;
    Ok(y)
}

/// The norm check (upstream execution.zig:14  norm).
fn norm(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    weight: &Tensor<'_>,
    eps: f32,
    heads: u32,
    dim: u32,
) -> Result<View, Error> {
    if weight.rank() != 1 || weight.shape[0] != dim as usize || x.width != heads * dim {
        return Err(Error::DraftOperatorShape);
    }
    let y = ops.norm(
        frame,
        x,
        operators::Norm {
            weight: weight.clone(),
            eps,
            heads,
            head_dim: dim,
        },
    )?;
    y.check(x.rows, x.width, DType::BF16)?;
    Ok(y)
}

/// The rope check (upstream execution.zig:21  rotate).
fn rotate(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    positions: &[u64],
    heads: u32,
    c: &Config,
) -> Result<View, Error> {
    let y = ops.rope(
        frame,
        x,
        operators::Rotary {
            positions,
            heads,
            dim: c.head_dim,
            theta: c.theta,
        },
    )?;
    y.check(x.rows, x.width, DType::BF16)?;
    Ok(y)
}

/// The conv check (upstream execution.zig:27  convolve).
#[allow(clippy::too_many_arguments)]
fn convolve(
    ops: &mut dyn Ops,
    frame: u64,
    x: View,
    dynamic: View,
    weights: &DraftConv,
    branch: u32,
    residual: Option<View>,
    c: &Config,
) -> Result<View, Error> {
    dynamic
        .check(x.rows, c.dynamic_width(), DType::BF16)
        .map_err(|_| Error::DraftOperatorShape)?;
    if let Some(r) = residual {
        r.check(x.rows, x.width, DType::BF16)?;
    }
    let y = ops.conv(
        frame,
        x,
        operators::Conv {
            dynamic,
            base: weights.base.clone(),
            branch,
            group: c.group,
            block: x.rows,
            residual,
        },
    )?;
    y.check(x.rows, c.hidden, DType::BF16)?;
    Ok(y)
}

/// The committed taps' append (upstream execution.zig:34  append).
pub fn append(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    taps: View,
    positions: &[u64],
    next: Context,
) -> Result<(), Error> {
    check_append(g, preparation, context, taps, positions, next)?;
    let frame = ops.begin().map_err(map)?;
    let transaction = ops.context_begin(context).map_err(map)?;
    let result = (|| -> Result<(), Error> {
        encode_append(ops, g, preparation, taps, positions, frame, transaction)?;
        ops.context_commit(transaction, frame, next)
    })();
    if result.is_err() {
        ops.context_abort(transaction);
        ops.release(frame);
        return result;
    }
    ops.release(frame);
    Ok(())
}

/// The append's checks (upstream execution.zig:47  checkAppend).
fn check_append(
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    taps: View,
    positions: &[u64],
    next: Context,
) -> Result<(), Error> {
    preparation.check()?;
    let c = &g.config;
    c.check().map_err(|_| Error::BadDraftContext)?;
    if context.cache == 0
        || context.begin > context.end
        || next.cache != context.cache
        || positions.is_empty()
        || next.end != context.end + positions.len() as u64
        || next.begin != context.begin.max(next.end.saturating_sub(c.window as u64 - 1))
    {
        return Err(Error::BadDraftContext);
    }
    for (i, &p) in positions.iter().enumerate() {
        if p != context.end + i as u64 || p >= next.end {
            return Err(Error::BadCommittedTaps);
        }
    }
    taps.check(positions.len() as u32, c.tap_width(), DType::BF16)?;
    Ok(())
}

/// The append's encode (upstream execution.zig:59  encodeAppend).
fn encode_append(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    taps: View,
    positions: &[u64],
    frame: u64,
    transaction: u64,
) -> Result<(), Error> {
    let c = &g.config;
    let fusion = project(ops, frame, taps, &g.fusion, preparation.mode)?;
    let hidden = norm(ops, frame, fusion, &g.hidden_norm, c.eps, 1, c.hidden)?;
    for (i, layer) in g.layers.iter().enumerate() {
        let raw_keys = project(ops, frame, hidden, &layer.attention.k, preparation.mode)?;
        let keys = norm(
            ops,
            frame,
            raw_keys,
            &layer.attention.k_norm,
            c.eps,
            c.kv_heads,
            c.head_dim,
        )?;
        let keys = rotate(ops, frame, keys, positions, c.kv_heads, c)?;
        let values = project(ops, frame, hidden, &layer.attention.v, preparation.mode)?;
        ops.context_append(transaction, frame, i as u32, keys, values, positions)?;
    }
    Ok(())
}

/// append then forwardBlock in one frame (upstream execution.zig:71
/// appendBlock).
#[allow(clippy::too_many_arguments)]
pub fn append_block(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    taps: View,
    positions: &[u64],
    next: Context,
    anchor: u32,
    block: u32,
) -> Result<Lattice, Error> {
    if !(2..=16).contains(&block) {
        return Err(Error::BadDraftSelector);
    }
    check_append(g, preparation, context, taps, positions, next)?;
    if anchor >= g.config.vocab || next.end - next.begin > g.config.window as u64 - 1 {
        return Err(Error::BadDraftContext);
    }
    let frame = ops.begin().map_err(map)?;
    let transaction = ops.context_begin(context).map_err(map)?;
    let result = (|| -> Result<Lattice, Error> {
        encode_append(ops, g, preparation, taps, positions, frame, transaction)?;
        ops.context_stage(transaction, frame, next)?;
        let output = encode(ops, g, preparation, next, anchor, frame, block, &[])?;
        let lattice = ops.lattice(frame, output.head, output.projected, &g.config)?;
        lattice.check(&g.config)?;
        ops.context_abort(transaction); // completed: clears the stage mark
        Ok(lattice)
    })();
    if result.is_err() {
        ops.context_abort(transaction);
        ops.release(frame);
        return result;
    }
    ops.release(frame);
    result
}

/// A finished draft call's views (upstream execution.zig:92  Output).
pub struct Output {
    pub head: Head,
    pub projected: View,
}

/// The walk's start checks (upstream execution.zig:96  start).
fn start(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
) -> Result<u64, Error> {
    preparation.check()?;
    g.config.check().map_err(|_| Error::BadDraftContext)?;
    if anchor >= g.config.vocab
        || context.cache == 0
        || context.begin > context.end
        || context.end - context.begin > g.config.window as u64 - 1
    {
        return Err(Error::BadDraftContext);
    }
    ops.begin().map_err(map)
}

/// The five-layer dataflow (upstream execution.zig:104  encode).
#[allow(clippy::too_many_arguments)] // upstream encode's own shape
fn encode(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    frame: u64,
    block: u32,
    given: &[u32],
) -> Result<Output, Error> {
    let c = &g.config;
    let mut ids = [c.mask; 16];
    ids[0] = anchor;
    for (i, &t) in given.iter().enumerate() {
        ids[i + 1] = t;
    }
    let mut positions = [0u64; 16];
    for (i, p) in positions.iter_mut().enumerate().take(block as usize) {
        *p = context.end + i as u64;
    }
    let mut hidden = ops.embed(frame, g.embed.clone(), &ids[..block as usize])?;
    hidden.check(block, c.hidden, DType::BF16)?;
    for (i, layer) in g.layers.iter().enumerate() {
        let residual = hidden;
        let xn = norm(ops, frame, hidden, &layer.input_norm, c.eps, 1, c.hidden)?;
        let dynamic = project(
            ops,
            frame,
            xn,
            &layer.attention_conv.projection,
            preparation.mode,
        )?;
        let input = convolve(ops, frame, xn, dynamic, &layer.attention_conv, 0, None, c)?;
        let q_raw = project(ops, frame, input, &layer.attention.q, preparation.mode)?;
        let query = norm(ops, frame, q_raw, &layer.attention.q_norm, c.eps, c.heads, c.head_dim)?;
        let query = rotate(ops, frame, query, &positions[..block as usize], c.heads, c)?;
        let k_raw = project(ops, frame, input, &layer.attention.k, preparation.mode)?;
        let keys = norm(ops, frame, k_raw, &layer.attention.k_norm, c.eps, c.kv_heads, c.head_dim)?;
        let keys = rotate(ops, frame, keys, &positions[..block as usize], c.kv_heads, c)?;
        let values = project(ops, frame, input, &layer.attention.v, preparation.mode)?;
        let attended = ops.attention(
            frame,
            operators::Attention {
                context,
                config: *c,
                layer: i as u32,
                query,
                keys,
                values,
                positions: &positions[..block as usize],
                mask: operators::BlockMask::AllSlots,
                streams: &[],
                block: 0,
            },
        )?;
        attended.check(block, c.q_width(), DType::BF16)?;
        let o_raw = project(ops, frame, attended, &layer.attention.o, preparation.mode)?;
        hidden = convolve(ops, frame, o_raw, dynamic, &layer.attention_conv, 1, Some(residual), c)?;
        let residual = hidden;
        let post = norm(ops, frame, hidden, &layer.post_norm, c.eps, 1, c.hidden)?;
        let dyn_mlp = project(ops, frame, post, &layer.mlp_conv.projection, preparation.mode)?;
        let mlp_input = convolve(ops, frame, post, dyn_mlp, &layer.mlp_conv, 0, None, c)?;
        let gate = project(ops, frame, mlp_input, &layer.mlp.gate, preparation.mode)?;
        let up = project(ops, frame, mlp_input, &layer.mlp.up, preparation.mode)?;
        let activated = ops.swiglu(frame, gate, up)?;
        activated.check(block, c.intermediate, DType::BF16)?;
        let d_raw = project(ops, frame, activated, &layer.mlp.down, preparation.mode)?;
        hidden = convolve(ops, frame, d_raw, dyn_mlp, &layer.mlp_conv, 1, Some(residual), c)?;
    }
    let masks = ops.mask_rows(frame, hidden, 1, block - 1)?;
    masks.check(block - 1, c.hidden, DType::BF16)?;
    let last = norm(ops, frame, masks, &g.norm, c.eps, 1, c.hidden)?;
    let head = ops.head(frame, g.head.clone(), last)?;
    if head.logits.handle == 0
        || head.logits.rows != block - 1
        || head.logits.dtype != DType::BF16
        || head.logits.width == 0
        || head.logits.width > c.vocab
        || head.logits.stride < head.logits.width
    {
        return Err(Error::DraftOperatorShape);
    }
    match head.token_ids {
        Some(mapping) => mapping.check(1, head.logits.width, DType::U32)?,
        None => {
            if head.logits.width != c.vocab {
                return Err(Error::DraftCandidateId);
            }
        }
    }
    let projected = project(ops, frame, last, &g.hidden_projection, preparation.mode)?;
    Ok(Output { head, projected })
}

/// The finished call to a consumer (upstream execution.zig:151
/// forwardToBlock).
pub fn forward_to_block(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    block: u32,
    consumer: &mut dyn FnMut(u64, Output, &Config) -> Result<(), Error>,
) -> Result<(), Error> {
    if !(2..=16).contains(&block) {
        return Err(Error::BadDraftSelector);
    }
    let frame = start(ops, g, preparation, context, anchor)?;
    let result = (|| {
        let output = encode(ops, g, preparation, context, anchor, frame, block, &[])?;
        consumer(frame, output, &g.config)
    })();
    ops.release(frame);
    result
}

/// The config's default block (upstream execution.zig:158  forwardTo).
pub fn forward_to(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    consumer: &mut dyn FnMut(u64, Output, &Config) -> Result<(), Error>,
) -> Result<(), Error> {
    forward_to_block(ops, g, preparation, context, anchor, g.config.block, consumer)
}

/// The block's lattice (upstream execution.zig:163  forwardBlock).
pub fn forward_block(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    block: u32,
) -> Result<Lattice, Error> {
    if !(2..=16).contains(&block) {
        return Err(Error::BadDraftSelector);
    }
    let frame = start(ops, g, preparation, context, anchor)?;
    let result = (|| {
        let output = encode(ops, g, preparation, context, anchor, frame, block, &[])?;
        let lattice = ops.lattice(frame, output.head, output.projected, &g.config)?;
        lattice.check(&g.config)?;
        Ok(lattice)
    })();
    ops.release(frame);
    result
}

/// A block whose first positions after the anchor hold given tokens, not
/// masks (upstream execution.zig:175  forwardGiven).
#[allow(clippy::too_many_arguments)]
pub fn forward_given(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
    given: &[u32],
    block: u32,
) -> Result<Lattice, Error> {
    if !(2..=16).contains(&block) || given.len() + 1 >= block as usize {
        return Err(Error::BadDraftSelector);
    }
    let frame = start(ops, g, preparation, context, anchor)?;
    let result = (|| {
        let output = encode(ops, g, preparation, context, anchor, frame, block, given)?;
        let lattice = ops.lattice(frame, output.head, output.projected, &g.config)?;
        lattice.check(&g.config)?;
        Ok(lattice)
    })();
    ops.release(frame);
    result
}

/// The config's default block (upstream execution.zig:187  forward).
pub fn forward(
    ops: &mut dyn Ops,
    g: &Graph,
    preparation: &Preparation,
    context: Context,
    anchor: u32,
) -> Result<Lattice, Error> {
    forward_block(ops, g, preparation, context, anchor, g.config.block)
}
