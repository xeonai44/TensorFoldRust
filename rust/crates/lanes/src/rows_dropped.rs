//! States the rows store drops as it opens, counted by cause and said one
//! line a cause, then the blocks it removes.
//!
//! Port of `zig/src/core/rows_dropped.zig` (40 lines).

use crate::rows_write::note;

use crate::rows_store::Error;

/// The cause of a state that names a block no file holds.
///
/// Upstream: `rows_dropped.zig:5  pub const missing`.
pub const MISSING: Error = Error::RowsBlockMissing;

const UNNAMED: &str = " (a state's file is gone, or a write was cut short)";

/// The states a store drops as it opens, counted by cause, then the blocks
/// it removes.
///
/// Upstream: `rows_dropped.zig:9  pub const Dropped`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dropped {
    causes: [Option<Error>; 8],
    counts: [u32; 8],
    /// Blocks no kept state names, removed as the store opens.
    pub blocks: usize,
}

impl Dropped {
    /// One state dropped for `err`; past eight causes, a new one is said at
    /// once.
    ///
    /// Upstream: `rows_dropped.zig:14  pub fn add`.
    pub fn add(&mut self, err: Error) {
        for (i, n) in self.counts.iter_mut().enumerate() {
            if *n == 0 || self.causes[i].as_ref() == Some(&err) {
                self.causes[i] = Some(err);
                *n += 1;
                return;
            }
        }
        say(&err, 1);
    }

    /// Each cause's line, in `rows_read.bad`'s voice, then the blocks'; then
    /// the counts start again.
    ///
    /// Upstream: `rows_dropped.zig:26  pub fn flush`.
    pub fn flush(&mut self) {
        for (i, n) in self.counts.iter().enumerate() {
            if *n > 0 {
                let err = self.causes[i].clone().unwrap_or(Error::RowsRead);
                say(&err, *n);
            }
        }
        if self.blocks == 1 {
            note(format_args!(
                "imprint: a disk block no kept state names is removed{UNNAMED}"
            ));
        }
        if self.blocks > 1 {
            note(format_args!(
                "imprint: {} disk blocks no kept state names are removed{UNNAMED}",
                self.blocks
            ));
        }
        self.counts = [0; 8];
        self.blocks = 0;
    }
}

fn say(err: &Error, n: u32) {
    if *err == MISSING {
        if n == 1 {
            note(format_args!(
                "imprint: a disk state is missing one of its blocks; it is forgotten"
            ));
        } else {
            note(format_args!(
                "imprint: {n} disk states are missing one of their blocks; they are forgotten"
            ));
        }
    } else if n == 1 {
        note(format_args!(
            "imprint: a disk state failed its check ({}); it is forgotten",
            err.name()
        ));
    } else {
        note(format_args!(
            "imprint: {n} disk states failed their check ({}); they are forgotten",
            err.name()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// The port-added walk pins the ring of causes, the immediate line past
    /// eight and the flush's reset (upstream's walks need the store).
    #[test]
    fn a_cause_past_eight_is_said_and_a_flush_counts_each_once() {
        use tensorfold_core::prompt_cache_note::{Heard, SINK};
        let sink = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(sink.clone()));
        let mut d = Dropped::default();
        for e in [
            Error::RowsRead,
            Error::RowsLayout,
            Error::RowsHash,
            Error::RowsStage,
            Error::RowsWrite,
            Error::RowsDir,
            Error::OverCap,
            Error::PooledRing,
            Error::TooManyGroups,
            Error::RowsRead,
        ] {
            d.add(e);
        }
        // the ninth distinct cause was said at once
        assert_eq!(sink.borrow().text().lines().count(), 1);
        assert!(sink.borrow().text().contains("TooManyGroups"));
        d.blocks = 2;
        d.flush();
        let first = sink.borrow().text().to_string();
        assert_eq!(first.lines().count(), 1 + 8 + 1);
        assert!(first.contains("2 disk states failed their check (RowsRead)"));
        assert!(first.contains("2 disk blocks no kept state names are removed"));
        d.flush();
        assert_eq!(sink.borrow().text(), first);
        SINK.with(|s| *s.borrow_mut() = None);
    }
}
