//! Host planning for the DFlash merged-context attention.
//!
//! Port of the pure-host half of `zig/src/families/qwen27/dflash/
//! runtime_context.zig`: `attention` :94 validation and present-or-batched
//! stream loop, `attendRows` :111 per-block context/in-place/split/mask
//! decisions, `layerContext` :151 and `fillMask` :161. The Metal encoding
//! stays in `runtime_context.rs`.

use crate::dflash::config::Config;
use crate::dflash::operators::{Attention, BlockMask, Context, Error};

/// One query block's planned attention: the rows `[first, first + rows)`
/// against `context`'s per-layer window (`attendRows`, runtime_context.zig
/// :111).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttendBlock {
    pub first: u32,
    pub rows: u32,
    /// The kept context clipped to the layer's window (`layerContext`).
    pub context: Context,
    pub context_rows: u32,
    pub keys: u32,
    /// Ring offset of `context.begin` (`context.begin % window`).
    pub at: u32,
    /// The caches can be read in place and the query rows go behind them
    /// (runtime_context.zig:118).
    pub in_place: bool,
    /// Long contexts take the shared split chunk kernel (`keys > 1024`,
    /// runtime_context.zig:147).
    pub split: bool,
    /// The `rows * keys` byte mask filled by `fill_mask` with the config's
    /// trained block.
    pub mask: Vec<u8>,
}

/// The rows a layer of window `window` attends: the kept context's last
/// `window` - 1 (all of it for a full layer)
/// (upstream runtime_context.zig:151  layerContext).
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

/// Plan one query block of `rows` starting at `first` against `kept` for
/// `layer`, clipping the context to the layer's window and filling the mask
/// (upstream runtime_context.zig:111  attendRows).
///
/// # Errors
/// [`Error::BadDraftContext`] for an invalid layer/window/span or a mask that
/// `fill_mask` refuses.
pub fn attend_block(
    config: &Config,
    layer: u32,
    kept: Context,
    first: u32,
    rows: u32,
) -> Result<AttendBlock, Error> {
    if layer >= config.layers {
        return Err(Error::BadDraftContext);
    }
    let window = config.layer_window(layer as usize);
    if window == 0 {
        return Err(Error::BadDraftContext);
    }
    let context = layer_context(kept, window);
    let context_rows64 = context
        .end
        .checked_sub(context.begin)
        .ok_or(Error::BadDraftContext)?;
    let context_rows = u32::try_from(context_rows64).map_err(|_| Error::BadDraftContext)?;
    let keys = context_rows
        .checked_add(rows)
        .ok_or(Error::BadDraftContext)?;
    let at = u32::try_from(context.begin % window as u64).map_err(|_| Error::BadDraftContext)?;
    // An unwrapped context is contiguous in the cache: the query rows go behind it and attention reads in place.
    let in_place = at as u64 + context_rows as u64 <= window as u64
        && at as u64 + keys as u64 <= window as u64 + 16;
    let mask_len = (rows as usize)
        .checked_mul(keys as usize)
        .ok_or(Error::BadDraftContext)?;
    let mut mask = vec![0u8; mask_len];
    fill_mask(&mut mask, context_rows, rows, window, config.block)?;
    Ok(AttendBlock {
        first,
        rows,
        context,
        context_rows,
        keys,
        at,
        in_place,
        split: keys > 1024,
        mask,
    })
}

/// Plan the attention's present-or-batched host loop
/// (upstream runtime_context.zig:94  attention):
/// - an empty `streams` requires `p.context == current` and plans one block of
///   `p.query.rows` at `first = 0`;
/// - a batched pass requires `streams.len <= batch_len`, `p.block != 0` and
///   `p.query.rows == streams.len * p.block`, and plans stream `k`'s block of
///   `p.block` rows at `first = k * p.block`.
///
/// # Errors
/// [`Error::BadDraftContext`] for a wrong layer/mask, a context mismatch, an
/// invalid stream/block/row relation, or a refused block.
pub fn attention_blocks(
    p: &Attention<'_>,
    current: Context,
    batch_len: usize,
) -> Result<Vec<AttendBlock>, Error> {
    if p.layer >= p.config.layers || p.mask != BlockMask::AllSlots {
        return Err(Error::BadDraftContext);
    }
    if p.streams.is_empty() {
        if p.context != current {
            return Err(Error::BadDraftContext);
        }
        return Ok(vec![attend_block(
            &p.config,
            p.layer,
            p.context,
            0,
            p.query.rows,
        )?]);
    }
    if p.streams.len() > batch_len
        || p.block == 0
        || p.streams.len() as u64 * p.block as u64 != p.query.rows as u64
    {
        return Err(Error::BadDraftContext);
    }
    let mut blocks = Vec::with_capacity(p.streams.len());
    for (k, &context) in p.streams.iter().enumerate() {
        let first = (k as u32)
            .checked_mul(p.block)
            .ok_or(Error::BadDraftContext)?;
        blocks.push(attend_block(&p.config, p.layer, context, first, p.block)?);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::config::Variant;
    use crate::dflash::selector::View;
    use tensorfold_safetensors::DType;

    fn view(rows: u32) -> View {
        View {
            handle: 1,
            rows,
            width: 5120,
            stride: 5120,
            dtype: DType::BF16,
        }
    }

    fn attention<'a>(
        c: &Config,
        context: Context,
        streams: &'a [Context],
        block: u32,
        rows: u32,
    ) -> Attention<'a> {
        Attention {
            context,
            config: *c,
            layer: 0,
            query: view(rows),
            keys: view(rows),
            values: view(rows),
            positions: &[],
            mask: BlockMask::AllSlots,
            streams,
            block,
        }
    }

    /// Port-added: a stream-less attention reads its own kept context clipped
    /// to the layer's window, wraps its ring offset, and chooses the split
    /// kernel past 1024 keys (runtime_context.zig:111/:118/:147).
    #[test]
    fn port_added_single_context_plan_clips_window_and_marks_wrap_and_split() {
        let c = Config::default();
        let kept = Context {
            cache: 1,
            begin: 0,
            end: 10000,
        };
        let p = attention(&c, kept, &[], 0, 8);
        let blocks = attention_blocks(&p, kept, 0).unwrap();
        assert_eq!(1, blocks.len());
        let b = &blocks[0];
        assert_eq!(0, b.first);
        assert_eq!(8, b.rows);
        // window 2048 -> last 2047 rows kept; begin % 2048 = 7953 % 2048 = 1809
        assert_eq!(10000 - 2047, b.context.begin);
        assert_eq!(10000, b.context.end);
        assert_eq!(2047, b.context_rows);
        assert_eq!(2055, b.keys);
        assert_eq!(1809, b.at);
        assert!(!b.in_place);
        assert!(b.split);
        assert_eq!(8 * 2055, b.mask.len());
        let mut expected = vec![0u8; 8 * 2055];
        fill_mask(&mut expected, 2047, 8, 2048, c.block).unwrap();
        assert_eq!(expected, b.mask);

        // A context shorter than the window keeps its begin and wraps only past it.
        let short = Context {
            cache: 1,
            begin: 3,
            end: 40,
        };
        let b = attend_block(&c, 0, short, 0, 8).unwrap();
        assert_eq!(3, b.context.begin);
        assert_eq!(37, b.context_rows);
        assert_eq!(3, b.at);
        assert_eq!(45, b.keys);
        assert!(b.in_place);
        assert!(!b.split);
    }

    /// Port-added: in-place requires both the unwrapped context and the
    /// 16-row spare beyond the window (runtime_context.zig:118).
    #[test]
    fn port_added_in_place_requires_context_and_query_to_fit_the_ring() {
        let c = Config {
            window: 64,
            ..Config::default()
        };
        // at = 1, context_rows = 63: at + context_rows = 64 <= 64 and
        // at + keys (63 + 8) = 72 <= 80.
        let b = attend_block(
            &c,
            0,
            Context {
                cache: 1,
                begin: 0,
                end: 100,
            },
            0,
            8,
        )
        .unwrap();
        assert_eq!(37, b.at);
        assert_eq!(63, b.context_rows);
        assert!(!b.in_place);

        // at = 0, context_rows = 63, query 32: at + keys = 95 > 64 + 16.
        let long = attend_block(
            &c,
            0,
            Context {
                cache: 1,
                begin: 0,
                end: 63,
            },
            0,
            32,
        )
        .unwrap();
        assert_eq!(0, long.at);
        assert_eq!(63, long.context_rows);
        assert_eq!(95, long.keys);
        assert!(!long.in_place);

        // at = 0, context_rows = 63, query 8: 71 <= 80 and 63 <= 64.
        let fits = attend_block(
            &c,
            0,
            Context {
                cache: 1,
                begin: 0,
                end: 63,
            },
            0,
            8,
        )
        .unwrap();
        assert_eq!(0, fits.at);
        assert!(fits.in_place);
    }

    /// Port-added: a full layer attends its whole span rather than the
    /// sliding window (runtime_context.zig:112/:151).
    #[test]
    fn port_added_full_layer_plans_its_span_while_sliding_layer_keeps_its_window() {
        let mut c = Config {
            variant: Variant::V1,
            history: 32768,
            ..Config::default()
        };
        c.full[0] = true;
        let kept = Context {
            cache: 1,
            begin: 0,
            end: 10000,
        };
        let full = attend_block(&c, 0, kept, 0, 8).unwrap();
        assert_eq!(0, full.context.begin);
        assert_eq!(10000, full.context_rows);
        assert_eq!(10008, full.keys);
        assert_eq!(0, full.at);
        assert!(full.in_place);
        assert!(full.split);
        let sliding = attend_block(&c, 1, kept, 0, 8).unwrap();
        assert_eq!(10000 - 2047, sliding.context.begin);
        assert_eq!(2047, sliding.context_rows);
        assert!(!sliding.in_place);
    }

    /// Port-added: the stream/batch loop validates the matching context,
    /// layer, block and row count and assigns each stream its block offset
    /// (runtime_context.zig:99-104).
    #[test]
    fn port_added_batched_stream_loop_validates_and_offsets_each_stream() {
        let c = Config::default();
        let current = Context {
            cache: 1,
            begin: 0,
            end: 100,
        };
        let streams = [
            Context {
                cache: 1,
                begin: 0,
                end: 100,
            },
            Context {
                cache: 1,
                begin: 10,
                end: 250,
            },
        ];
        let p = attention(&c, current, &streams, 8, 16);
        // No parked batch on the host: a batched pass refuses.
        assert_eq!(
            Err(Error::BadDraftContext),
            attention_blocks(&p, current, 0)
        );
        let blocks = attention_blocks(&p, current, 2).unwrap();
        assert_eq!(2, blocks.len());
        assert_eq!(
            (0, 8, 100),
            (blocks[0].first, blocks[0].rows, blocks[0].context_rows)
        );
        assert_eq!(
            (8, 8, 240),
            (blocks[1].first, blocks[1].rows, blocks[1].context_rows)
        );

        // query rows must equal streams.len * block
        let wrong_rows = attention(&c, current, &streams, 8, 15);
        assert_eq!(
            Err(Error::BadDraftContext),
            attention_blocks(&wrong_rows, current, 2)
        );
        // block 0 refuses a batched pass
        let no_block = attention(&c, current, &streams, 0, 0);
        assert_eq!(
            Err(Error::BadDraftContext),
            attention_blocks(&no_block, current, 2)
        );
        // more streams than the batch refuses
        let p = attention(&c, current, &streams, 8, 16);
        assert_eq!(
            Err(Error::BadDraftContext),
            attention_blocks(&p, current, 1)
        );
        // a stream-less pass requires the current context
        let mismatch = attention(&c, streams[1], &[], 0, 8);
        assert_eq!(
            Err(Error::BadDraftContext),
            attention_blocks(&mismatch, current, 0)
        );
        // layer past the config refuses
        let mut bad_layer = attention(&c, current, &[], 0, 8);
        bad_layer.layer = c.layers;
        assert_eq!(
            Err(Error::BadDraftContext),
            attention_blocks(&bad_layer, current, 0)
        );
    }
}
