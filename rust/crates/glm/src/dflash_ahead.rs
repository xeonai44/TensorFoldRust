//! A window's rows absorbed into a stream's drafter context before its
//! acceptance is known, then settled at it.
//!
//! Port of the host window rules of
//! `zig/src/families/glm/metal_dflash_ahead.zig` (122 lines): [`MAX_ROWS`],
//! [`ready`], [`settle`] and the inline walk at `:106`. The device tap copy
//! and projection (`absorb`, `absorbNow`) ride the unported Metal drafter
//! model and stay documented gaps.
//!
//! Labelled adaptation: upstream's `Context` (`metal_dflash_model.zig:364`)
//! also holds the device tap ring and cache buffers; the host [`Context`]
//! carries only the fields [`ready`] and [`settle`] read (`session`,
//! `context`, `committed_end`).

use tensorfold_dflash::config::Config;
use tensorfold_dflash::operators::Context as OpContext;
use tensorfold_dflash::session::Session;

/// The most rows a stream's window absorbs ahead: what its K/V ring holds
/// past a full context.
///
/// Upstream: `metal_dflash_ahead.zig:13  pub const max_rows`.
pub const MAX_ROWS: u32 = 16;

/// The host half of a stream's parked drafter context: its settled session,
/// current op context and committed end.
#[derive(Clone, Debug, PartialEq)]
pub struct Context {
    pub committed_end: u64,
    pub session: Session,
    pub context: OpContext,
}

/// Whether `x` takes its window's rows ahead: it has absorbed every row
/// before the window and holds none past it.
///
/// Upstream: `metal_dflash_ahead.zig:16  pub fn ready`.
#[must_use]
pub fn ready(c: Config, x: &Context, first: u64, rows: u32) -> bool {
    x.session.ready
        && x.session.context.end == first
        && rows > 0
        && rows <= MAX_ROWS
        && rows <= c.window
}

/// The context's end after its window kept `kept` drafts: the window's first
/// row and the kept ones are its rows.
///
/// Upstream: `metal_dflash_ahead.zig:21  pub fn settle`.
pub fn settle(c: Config, x: &mut Context, first: u64, kept: u32) {
    let end = first + u64::from(kept) + 1;
    let next = OpContext {
        cache: x.session.context.cache,
        begin: x
            .session
            .context
            .begin
            .max(end.saturating_sub(u64::from(c.window).saturating_sub(1))),
        end,
    };
    x.session.context = next;
    x.context = next;
    x.committed_end = end;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal_dflash_ahead.zig:106` test "a settled window keeps its
    /// first row and its kept drafts, the context's start sliding with its end".
    #[test]
    fn a_settled_window_keeps_its_first_row_and_its_kept_drafts_the_contexts_start_sliding_with_its_end()
     {
        let c = Config {
            window: 8,
            ..Config::default()
        };
        let mut x = Context {
            committed_end: 0,
            session: Session::init(c, 1, 0).unwrap(),
            context: OpContext::default(),
        };
        x.session.context = OpContext {
            cache: 1,
            begin: 0,
            end: 4,
        };
        x.session.ready = true;
        assert!(ready(c, &x, 4, 5));
        assert!(!ready(c, &x, 3, 5)); // a row before the window is absorbed already
        assert!(!ready(c, &x, 6, 5)); // a row before the window is missing
        assert!(!ready(c, &x, 4, MAX_ROWS + 1));
        settle(c, &mut x, 4, 2);
        assert_eq!(
            OpContext {
                cache: 1,
                begin: 0,
                end: 7,
            },
            x.session.context
        );
        assert_eq!(7, x.committed_end);
        settle(c, &mut x, 7, 4);
        assert_eq!(
            OpContext {
                cache: 1,
                begin: 5,
                end: 12,
            },
            x.session.context
        );
        assert_eq!(x.session.context, x.context);
    }
}
