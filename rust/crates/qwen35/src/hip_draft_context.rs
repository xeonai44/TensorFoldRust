//! A stream's drafter context on the host: its ring's span, its held chain,
//! and the scalars a frame or absorb uploads.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/draft/context.zig` (190
//! lines) and its six tests. The frame's HIP launches stay device-bound.

use tensorfold_lanes::drafter::Hold;

/// A frame's segment for one stream (`hip/launches/draft.zig:27  Segment`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Segment {
    pub ring: u64,
    pub begin: i64,
    pub position: i64,
}

/// Drafts a stream holds at most: a block of 16, the ring's padded block
/// (`config.ringRows`), but its pending row (`context.zig:9  most_held`).
pub const MOST_HELD: usize = 15;

/// Why a frame or absorb was refused (`context.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PositionTooFar,
    BadDraftFrame,
    DraftContextBehind,
    TreesUnsupported,
    OverlappingDraftContexts,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PositionTooFar => "PositionTooFar",
            Error::BadDraftFrame => "BadDraftFrame",
            Error::DraftContextBehind => "DraftContextBehind",
            Error::TreesUnsupported => "TreesUnsupported",
            Error::OverlappingDraftContexts => "OverlappingDraftContexts",
        })
    }
}

impl std::error::Error for Error {}

/// A stream's context: its layers' key and value ring (device address) over
/// `[begin, end)`, and the chain it holds (`context.zig:12  Ctx`).
#[derive(Clone, Debug)]
pub struct Ctx {
    pub ring: u64,
    pub begin: u64,
    pub end: u64,
    pub held: [u32; MOST_HELD],
    pub held_n: usize,
}

impl Ctx {
    /// The context emptied, its ring kept (`context.zig:21  clear`).
    pub fn clear(&mut self) {
        *self = Ctx::new(self.ring);
    }

    /// A fresh context over `ring`.
    #[must_use]
    pub fn new(ring: u64) -> Ctx {
        Ctx {
            ring,
            begin: 0,
            end: 0,
            held: [0; MOST_HELD],
            held_n: 0,
        }
    }
}

/// The rows an absorb runs: target rows `[start, start + n)`
/// (`context.zig:26  Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u64,
    pub n: usize,
}

/// Where an absorb of rows `[start, start + n)` lands: a rewind or a gap
/// moves the context, past `window` rows dropped (`context.zig:29  open`).
pub fn open(ctx: &mut Ctx, start: u64, n: usize, window: usize) -> Span {
    let mut start = start;
    let mut n = n;
    if start < ctx.end {
        ctx.end = start;
    }
    // a gap (a prompt restored from a cache) or a rewind below the begin: the context starts here
    if start > ctx.end || start < ctx.begin {
        ctx.begin = start;
    }
    if n > window {
        start += (n - window) as u64;
        n = window;
        ctx.begin = start;
    }
    ctx.end = start;
    Span { start, n }
}

/// The span absorbed: the context ends after it, at most `window` rows behind
/// its end (`context.zig:44  close`).
pub fn close(ctx: &mut Ctx, s: Span, window: usize) {
    ctx.end = s.start + s.n as u64;
    if ctx.end > window as u64 && ctx.begin < ctx.end - window as u64 {
        ctx.begin = ctx.end - window as u64;
    }
}

/// Each absorbed row's rope position (`start + i`), as qkRope reads them
/// (`context.zig:52  absorbPositions`).
///
/// # Errors
/// [`Error::PositionTooFar`] when a position would pass an i32.
pub fn absorb_positions(start: u64, pos: &mut [i32]) -> Result<(), Error> {
    if start + pos.len() as u64 > i32::MAX as u64 {
        return Err(Error::PositionTooFar);
    }
    for (i, p) in pos.iter_mut().enumerate() {
        *p = (start + i as u64) as i32;
    }
    Ok(())
}

/// A frame's rows a stream: its deepest hold's drafts and the pending row,
/// within `block` (`context.zig:62  frameBlock`).
#[must_use]
pub fn frame_block(items: &[Hold<'_, '_>], block: usize) -> usize {
    let mut deepest: usize = 1;
    for it in items {
        deepest = deepest.max(it.depth as usize);
    }
    block.min(deepest + 1)
}

/// What a frame needs of the config (`context.zig:72  Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub block: usize,
    pub vocab: usize,
    pub mask: u32,
}

/// A frame's ids (pending, then masks), rope positions (the context's end +
/// `m % block`) and segments, checked (`context.zig:77  stage`).
///
/// # Errors
/// [`Error::BadDraftFrame`], [`Error::DraftContextBehind`],
/// [`Error::PositionTooFar`], [`Error::TreesUnsupported`] or
/// [`Error::OverlappingDraftContexts`].
pub fn stage(
    s: Shape,
    items: &[Hold<'_, '_>],
    contexts: &[&Ctx],
    ids: &mut [u32],
    pos: &mut [i32],
    segs: &mut [Segment],
) -> Result<(), Error> {
    let rows = items.len() * s.block;
    if items.is_empty()
        || contexts.len() != items.len()
        || ids.len() < rows
        || pos.len() < rows
        || segs.len() < items.len()
    {
        return Err(Error::BadDraftFrame);
    }
    for (index, (it, ctx)) in items.iter().zip(contexts.iter().copied()).enumerate() {
        if it.position == 0 || ctx.end != it.position - 1 || ctx.begin > ctx.end {
            return Err(Error::DraftContextBehind);
        }
        if it.position + s.block as u64 > i32::MAX as u64 {
            return Err(Error::PositionTooFar);
        }
        // a tree's mask has to keep each row's own key first: a row that sees no key comes out of the merge as NaN
        if it.lanes.is_some() {
            return Err(Error::TreesUnsupported);
        }
        if it.pending >= s.vocab as u32 || it.depth as usize > s.block - 1 {
            return Err(Error::BadDraftFrame);
        }
        for prior in &contexts[..index] {
            if std::ptr::eq(ctx, *prior) || ctx.ring == prior.ring {
                return Err(Error::OverlappingDraftContexts);
            }
        }
    }
    for (i, (it, ctx)) in items.iter().zip(contexts.iter().copied()).enumerate() {
        ids[i * s.block] = it.pending;
        ids[i * s.block + 1..][..s.block - 1].fill(s.mask);
        for (m, p) in pos[i * s.block..][..s.block].iter_mut().enumerate() {
            *p = (ctx.end + m as u64) as i32;
        }
        segs[i] = Segment {
            ring: ctx.ring,
            begin: ctx.begin as i64,
            position: ctx.end as i64,
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::shape::Shape as LanesShape;

    fn hold(pending: u32, position: u64, depth: u32) -> Hold<'static, 'static> {
        Hold::new(std::ptr::null_mut(), pending, position, depth)
    }

    /// Mirrors `context.zig:101` test "an absorb past the window keeps its last rows; a rewind and a gap move the context".
    #[test]
    fn draft_context_absorb_rewind_and_gap() {
        let mut ctx = Ctx::new(1);
        let s = open(&mut ctx, 0, 100, 64);
        assert_eq!(Span { start: 36, n: 64 }, s);
        close(&mut ctx, s, 64);
        assert_eq!(36, ctx.begin);
        assert_eq!(100, ctx.end);
        // one more row slides the window's start
        let s = open(&mut ctx, 100, 1, 64);
        close(&mut ctx, s, 64);
        assert_eq!(37, ctx.begin);
        assert_eq!(101, ctx.end);
        // a rewind (rejected drafts' rows) ends the context at the absorb's start
        let s = open(&mut ctx, 98, 2, 64);
        close(&mut ctx, s, 64);
        assert_eq!(100, ctx.end);
        assert_eq!(37, ctx.begin);
        // a gap starts the context over
        let s = open(&mut ctx, 500, 3, 64);
        close(&mut ctx, s, 64);
        assert_eq!(500, ctx.begin);
        assert_eq!(503, ctx.end);
    }

    /// Mirrors `context.zig:122` test "a rewind below the context's begin starts the context at the absorb".
    #[test]
    fn draft_context_rewind_below_begin() {
        let mut ctx = Ctx::new(1);
        let s = open(&mut ctx, 0, 100, 64);
        close(&mut ctx, s, 64);
        assert_eq!(36, ctx.begin);
        // rows from 20 replace everything after them, and the ring holds nothing before them
        let s = open(&mut ctx, 20, 3, 64);
        close(&mut ctx, s, 64);
        assert_eq!(20, ctx.begin);
        assert_eq!(23, ctx.end);
        let mut ids = [0u32; 4];
        let mut pos = [0i32; 4];
        let mut segs = [Segment::default(); 1];
        let shape = Shape {
            block: 4,
            vocab: 100,
            mask: 99,
        };
        let item = [hold(7, 24, 3)];
        stage(shape, &item, &[&ctx], &mut ids, &mut pos, &mut segs).unwrap();
        assert_eq!(
            Segment {
                ring: 1,
                begin: 20,
                position: 23
            },
            segs[0]
        );
    }

    /// Mirrors `context.zig:143` test "a frame stages each stream's pending token, its masks, positions from its end and its segment".
    #[test]
    fn draft_context_stages_frame() {
        let a = Ctx {
            ring: 1000,
            begin: 2,
            end: 10,
            held: [0; MOST_HELD],
            held_n: 0,
        };
        let b = Ctx {
            ring: 2000,
            begin: 0,
            end: 4,
            held: [0; MOST_HELD],
            held_n: 0,
        };
        let shape = Shape {
            block: 4,
            vocab: 100,
            mask: 99,
        };
        let mut ids = [0u32; 8];
        let mut pos = [0i32; 8];
        let mut segs = [Segment::default(); 2];
        let items = [hold(7, 11, 3), hold(8, 5, 2)];
        stage(shape, &items, &[&a, &b], &mut ids, &mut pos, &mut segs).unwrap();
        assert_eq!([7, 99, 99, 99, 8, 99, 99, 99], ids);
        assert_eq!([10, 11, 12, 13, 4, 5, 6, 7], pos);
        assert_eq!(
            Segment {
                ring: 1000,
                begin: 2,
                position: 10
            },
            segs[0]
        );
        assert_eq!(
            Segment {
                ring: 2000,
                begin: 0,
                position: 4
            },
            segs[1]
        );
    }

    /// Mirrors `context.zig:167` test "a frame refuses a context behind its hold, a shared ring, a tree, and too deep a chain".
    #[test]
    fn draft_context_refusals() {
        let a = Ctx {
            ring: 1000,
            begin: 0,
            end: 10,
            held: [0; MOST_HELD],
            held_n: 0,
        };
        let b = Ctx {
            ring: 1000,
            begin: 0,
            end: 4,
            held: [0; MOST_HELD],
            held_n: 0,
        };
        let shape = Shape {
            block: 4,
            vocab: 100,
            mask: 99,
        };
        let mut ids = [0u32; 8];
        let mut pos = [0i32; 8];
        let mut segs = [Segment::default(); 2];
        let behind = [hold(7, 12, 3)];
        assert_eq!(
            Err(Error::DraftContextBehind),
            stage(shape, &behind, &[&a], &mut ids, &mut pos, &mut segs)
        );
        let deep = [hold(7, 11, 4)];
        assert_eq!(
            Err(Error::BadDraftFrame),
            stage(shape, &deep, &[&a], &mut ids, &mut pos, &mut segs)
        );
        let two = [hold(7, 11, 3), hold(7, 5, 3)];
        assert_eq!(
            Err(Error::OverlappingDraftContexts),
            stage(shape, &two, &[&a, &b], &mut ids, &mut pos, &mut segs)
        );
        let shape_tree = LanesShape {
            parents: vec![-1],
            depths: vec![0],
            ranks: vec![0],
            expected: 1.0,
        };
        let mut tree_item = hold(7, 11, 1);
        tree_item.lanes = Some(&shape_tree as *const LanesShape);
        let tree = [tree_item];
        assert_eq!(
            Err(Error::TreesUnsupported),
            stage(shape, &tree, &[&a], &mut ids, &mut pos, &mut segs)
        );
    }

    /// Mirrors `context.zig:196` test "a frame runs its deepest hold's drafts and the pending row, at least one draft, at most the block".
    #[test]
    fn draft_context_frame_block() {
        let one = [hold(7, 11, 3)];
        assert_eq!(4, frame_block(&one, 16));
        let mixed = [hold(7, 11, 1), hold(8, 5, 6)];
        assert_eq!(7, frame_block(&mixed, 16));
        let none = [hold(7, 11, 0)];
        assert_eq!(2, frame_block(&none, 16));
        let deep = [hold(7, 11, 15)];
        assert_eq!(16, frame_block(&deep, 16));
        assert_eq!(8, frame_block(&deep, 8));
    }

    /// Mirrors `context.zig:211` test "absorbed rows take their own positions".
    #[test]
    fn draft_context_absorb_positions() {
        let mut pos = [0i32; 3];
        absorb_positions(40, &mut pos).unwrap();
        assert_eq!([40, 41, 42], pos);
        assert_eq!(
            Err(Error::PositionTooFar),
            absorb_positions(i32::MAX as u64, &mut pos)
        );
    }
}
