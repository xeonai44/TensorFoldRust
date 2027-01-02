//! Only completed committed-tap transactions advance the drafter's
//! absolute rolling context.
//!
//! Port of `zig/src/families/qwen27/dflash/runtime_context.zig` (132
//! lines) — the context machine and the merged-context attention over the
//! backend. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_core::shared_attention;
use tensorfold_metal::Encoder;
use tensorfold_safetensors::DType;

use crate::dflash::operators::{self, BlockMask, Context, Error, View};
use crate::dflash::runtime_backend::{Backend, BackendError, Ref};
use crate::dflash::runtime_frame::FrameError;

fn map(e: BackendError) -> Error {
    e.into_op()
}

fn map_frame(e: FrameError) -> Error {
    match e {
        FrameError::StaleDraftView => Error::StaleDraftView,
        FrameError::DraftFrameNotActive => Error::DraftFrameNotActive,
        FrameError::DraftFrameBusy => Error::DraftFrameBusy,
        FrameError::DraftGpuFailure => Error::DraftGpuFailure,
        FrameError::DraftOperatorShape => Error::DraftOperatorShape,
        _ => Error::BadFrame,
    }
}

/// The transaction's open (upstream runtime_context.zig:9  begin).
pub fn begin(b: &mut Backend, current: Context) -> Result<u64, Error> {
    if b.failed || b.transaction.is_some() || current != b.context {
        return Err(Error::BadDraftContext);
    }
    b.frame.require(b.frame.epoch()).map_err(map_frame)?;
    let epoch = b.frame.epoch();
    b.transaction = Some(epoch);
    b.appended = 0;
    b.appended_rows = 0;
    Ok(epoch)
}

/// A layer's committed taps into its rolling cache (upstream
/// runtime_context.zig:19  append).
#[allow(clippy::too_many_arguments)]
pub fn append(
    b: &mut Backend,
    transaction: u64,
    epoch: u64,
    layer: u32,
    keys: View,
    values: View,
    positions: &[u64],
) -> Result<(), Error> {
    b.encoder(epoch).map_err(map)?;
    if b.transaction != Some(transaction)
        || transaction != epoch
        || layer >= b.config.layers
        || b.appended & (1u32 << layer) != 0
        || positions.is_empty()
    {
        return Err(Error::BadDraftContext);
    }
    keys.check(positions.len() as u32, b.config.kv_width(), DType::BF16)
        .map_err(|_| Error::DraftOperatorShape)?;
    values
        .check(keys.rows, keys.width, DType::BF16)
        .map_err(|_| Error::DraftOperatorShape)?;
    if b.appended != 0 && b.appended_rows != positions.len() as u32 {
        return Err(Error::BadCommittedTaps);
    }
    for (i, &position) in positions.iter().enumerate() {
        if position != b.context.end + i as u64 {
            return Err(Error::BadCommittedTaps);
        }
    }
    let k = b.frame.ref_(&keys).map_err(map_frame)?;
    let v = b.frame.ref_(&values).map_err(map_frame)?;
    let cache = &b.caches[layer as usize];
    let mut first = 0usize;
    while first < positions.len() {
        let count = (positions.len() - first).min(16);
        let mut slots = [0u32; 16];
        for (i, slot) in slots.iter_mut().enumerate().take(count) {
            *slot = (positions[first + i] % b.config.window as u64) as u32;
        }
        let off = first * b.config.kv_width() as usize * 2;
        let frame = &b.frame;
        let e = frame.encoder();
        b.attention
            .append_kv(
                &e,
                &slots[..count],
                &shared_attention::Ref {
                    buf: k.buf.clone(),
                    off: k.off + off,
                },
                &shared_attention::Ref {
                    buf: v.buf.clone(),
                    off: v.off + off,
                },
                &shared_attention::Ref::whole(cache.keys.clone()),
                &shared_attention::Ref::whole(cache.values.clone()),
            )
            .map_err(|_| Error::BadDraftContext)?;
        let frame = &b.frame;
        let e = frame.encoder();
        e.barrier();
        first += count;
    }
    b.appended |= 1u32 << layer;
    b.appended_rows = positions.len() as u32;
    Ok(())
}

/// The commit's readiness (upstream runtime_context.zig:45  ready).
fn ready(b: &Backend, transaction: u64, epoch: u64, next: Context) -> Result<(), Error> {
    if b.transaction != Some(transaction)
        || transaction != epoch
        || b.appended != (1u32 << b.config.layers) - 1
        || next.cache != b.context.cache
        || next.end != b.context.end + b.appended_rows as u64
        || next.begin
            != b.context
                .begin
                .max(next.end.saturating_sub(b.config.window as u64 - 1))
    {
        return Err(Error::BadDraftContext);
    }
    Ok(())
}

/// The transaction's commit (upstream runtime_context.zig:52  commit).
pub fn commit(b: &mut Backend, transaction: u64, epoch: u64, next: Context) -> Result<(), Error> {
    ready(b, transaction, epoch, next)?;
    if b.frame.finish().is_err() {
        b.failed = true;
        return Err(Error::DraftGpuFailure);
    }
    b.context = next;
    b.transaction = None;
    Ok(())
}

/// The context advances now and the frame stays open; if the frame then
/// never completes, abort fails the backend (upstream runtime_context.zig
/// :61  stage).
pub fn stage(b: &mut Backend, transaction: u64, epoch: u64, next: Context) -> Result<(), Error> {
    ready(b, transaction, epoch, next)?;
    b.context = next;
    b.transaction = None;
    b.staged = Some(transaction);
    Ok(())
}

/// The transaction's abort (upstream runtime_context.zig:69  abort).
pub fn abort(b: &mut Backend, transaction: u64) {
    if b.transaction == Some(transaction) {
        if b.frame.completed() {
            b.failed = true;
        }
        b.transaction = None;
    }
    if b.staged == Some(transaction) {
        if !b.frame.completed() {
            b.failed = true;
        }
        b.staged = None;
    }
}

/// A rolling cache's visible window into an output (upstream
/// runtime_context.zig:79  gather).
fn gather(
    b: &Backend,
    e: &Encoder<'_>,
    cache: &tensorfold_metal::Buffer,
    out: &Ref,
) -> Result<(), Error> {
    let rows = (b.context.end - b.context.begin) as u32;
    if rows == 0 {
        return Ok(());
    }
    let at = (b.context.begin % b.config.window as u64) as u32;
    let first = rows.min(b.config.window - at);
    let width = b.config.kv_width();
    b.copy(
        e,
        &Ref {
            buf: cache.clone(),
            off: at as usize * width as usize * 2,
        },
        out,
        first,
        width,
    )
    .map_err(map)?;
    if first < rows {
        b.copy(
            e,
            &Ref::whole(cache.clone()),
            &Ref {
                buf: out.buf.clone(),
                off: out.off + first as usize * width as usize * 2,
            },
            rows - first,
            width,
        )
        .map_err(map)?;
    }
    Ok(())
}

/// The merged-context attention (upstream runtime_context.zig:89
/// attention).
pub fn attention(b: &mut Backend, epoch: u64, p: &operators::Attention<'_>) -> Result<View, Error> {
    b.encoder(epoch).map_err(map)?;
    if b.transaction.is_some()
        || p.layer >= b.config.layers
        || p.context != b.context
        || p.mask != BlockMask::AllSlots
    {
        return Err(Error::BadDraftContext);
    }
    let context_rows = (b.context.end - b.context.begin) as u32;
    let keys = context_rows + p.query.rows;
    let merged_k = b
        .frame
        .alloc(keys, b.config.kv_width(), DType::BF16)
        .map_err(map_frame)?;
    let merged_v = b
        .frame
        .alloc(keys, b.config.kv_width(), DType::BF16)
        .map_err(map_frame)?;
    let k = b.frame.ref_(&merged_k).map_err(map_frame)?;
    let v = b.frame.ref_(&merged_v).map_err(map_frame)?;
    let cache = &b.caches[p.layer as usize];
    {
        let frame = &b.frame;
        let e = frame.encoder();
        gather(b, &e, &cache.keys, &k)?;
        gather(b, &e, &cache.values, &v)?;
    }
    let off = context_rows as usize * b.config.kv_width() as usize * 2;
    {
        let frame = &b.frame;
        let e = frame.encoder();
        let pk = b.frame.ref_(&p.keys).map_err(map_frame)?;
        let pv = b.frame.ref_(&p.values).map_err(map_frame)?;
        b.copy(
            &e,
            &pk,
            &Ref {
                buf: k.buf.clone(),
                off: k.off + off,
            },
            p.keys.rows,
            p.keys.width,
        )
        .map_err(map)?;
        b.copy(
            &e,
            &pv,
            &Ref {
                buf: v.buf.clone(),
                off: v.off + off,
            },
            p.values.rows,
            p.values.width,
        )
        .map_err(map)?;
    }
    let mask = b
        .frame
        .alloc(p.query.rows, keys, DType::U8)
        .map_err(map_frame)?;
    let mask_ref = b.frame.ref_(&mask).map_err(map_frame)?;
    let mut mask_buf = mask_ref.buf.clone();
    fill_mask(
        &mut mask_buf.bytes_mut()[mask_ref.off..][..p.query.rows as usize * keys as usize],
        context_rows,
        p.query.rows,
        b.config.window,
        b.config.block,
    )
    .map_err(|_| Error::BadDraftContext)?;
    let result = b
        .frame
        .alloc(p.query.rows, b.config.q_width(), DType::BF16)
        .map_err(map_frame)?;
    let q = b.frame.ref_(&p.query).map_err(map_frame)?;
    let y = b.frame.ref_(&result).map_err(map_frame)?;
    let frame = &b.frame;
    let e = frame.encoder();
    b.attention
        .encode(
            &e,
            p.query.rows as usize,
            keys as usize,
            keys as usize,
            1.0 / (b.config.head_dim as f32).sqrt(),
            &shared_attention::Ref {
                buf: q.buf.clone(),
                off: q.off,
            },
            &shared_attention::Ref {
                buf: k.buf.clone(),
                off: k.off,
            },
            &shared_attention::Ref {
                buf: v.buf.clone(),
                off: v.off,
            },
            &shared_attention::Ref {
                buf: mask_ref.buf.clone(),
                off: mask_ref.off,
            },
            &shared_attention::Ref {
                buf: y.buf.clone(),
                off: y.off,
            },
        )
        .map_err(|_| Error::BadDraftContext)?;
    let frame = &b.frame;
    let e = frame.encoder();
    e.barrier();
    Ok(result)
}

/// The rows a layer of window `window` attends: the kept context's last
/// `window` - 1 (all of it for a full layer) (upstream runtime_context.zig:151
/// layerContext).
pub fn layer_context(kept: Context, window: u32) -> Context {
    Context {
        cache: kept.cache,
        begin: kept.begin.max(kept.end.saturating_sub(window as u64 - 1)),
        end: kept.end,
    }
}

/// The sliding window's byte mask (upstream runtime_context.zig:161
/// fillMask). Slots before `trained` cannot see later slots, retaining their
/// trained-block mask.
pub fn fill_mask(
    out: &mut [u8],
    context_rows: u32,
    queries: u32,
    window: u32,
    trained: u32,
) -> Result<(), Error> {
    if queries == 0 || window == 0 || context_rows >= window || trained == 0 {
        return Err(Error::BadDraftContext);
    }
    let keys = context_rows
        .checked_add(queries)
        .ok_or(Error::BadDraftContext)?;
    if out.len() != queries as usize * keys as usize {
        return Err(Error::BadDraftContext);
    }
    out.fill(1);
    for query in 0..queries as usize {
        let hidden = (context_rows as usize)
            .min((context_rows as usize + query + 1).saturating_sub(window as usize));
        out[query * keys as usize..][..hidden].fill(0);
        if query < trained as usize && queries > trained {
            let start = query * keys as usize + context_rows as usize + trained as usize;
            out[start..][..(queries - trained) as usize].fill(0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sliding layer attends its own window of a longer kept context, a
    /// full layer all of it (upstream runtime_context.zig:154).
    #[test]
    fn a_sliding_layer_attends_its_own_window_and_a_full_layer_all_of_it() {
        let kept = Context {
            cache: 1,
            begin: 0,
            end: 10000,
        };
        assert_eq!(10000 - 4095, layer_context(kept, 4096).begin);
        assert_eq!(0, layer_context(kept, 32768).begin);
        assert_eq!(
            7,
            layer_context(
                Context {
                    cache: 1,
                    begin: 7,
                    end: 100
                },
                4096
            )
            .begin
        );
    }

    /// Sliding context advances per query; trained slots see no later slot,
    /// later slots see every slot (upstream runtime_context.zig:172).
    #[test]
    fn trained_slots_see_no_later_slot_and_later_slots_see_every_slot() {
        for context in [0u32, 1, 63, 2047] {
            let window: u32 = if context == 2047 { 2048 } else { 64 };
            for queries in [8u32, 16] {
                let keys = context + queries;
                let mut mask = vec![0u8; keys as usize * queries as usize];
                fill_mask(&mut mask, context, queries, window, 8).unwrap();
                for query in 0..queries as usize {
                    for key in 0..keys as usize {
                        let late = key >= context as usize + 8 && query < 8;
                        let visible = (key >= context as usize
                            || context as usize + query < key + window as usize)
                            && !late;
                        assert_eq!(
                            visible as u8,
                            mask[query * keys as usize + key],
                            "context {context} queries {queries} at ({query}, {key})"
                        );
                    }
                }
            }
        }
    }

    /// Sliding context advances per query while every proposal slot remains
    /// visible (upstream runtime_context.zig:190).
    #[test]
    fn sliding_context_advances_per_query_while_every_proposal_slot_remains_visible() {
        for context in [0u32, 1, 63, 2047] {
            let window: u32 = if context == 2047 { 2048 } else { 64 };
            for queries in [8u32, 16] {
                let keys = context + queries;
                let mut mask = vec![0u8; keys as usize * queries as usize];
                fill_mask(&mut mask, context, queries, window, queries).unwrap();
                for query in 0..queries as usize {
                    for key in 0..keys as usize {
                        let visible = key >= context as usize
                            || context as usize + query < key + window as usize;
                        assert_eq!(
                            visible as u8,
                            mask[query * keys as usize + key],
                            "context {context} queries {queries} at ({query}, {key})"
                        );
                    }
                }
            }
        }
    }
}
