//! One counted restore failure, with its classification captured before
//! releasing the final borrow.
//!
//! Port of `zig/src/core/prompt_cache_restore.zig` (15 lines).

use core::ffi::c_void;

use tensorfold_core::prompt_cache_note::note;

use crate::prompt_cache::StoreError;

/// A restore failure's facts (prompt_cache_restore.zig:2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Details {
    pub kept: u32,
    pub prompt: usize,
    pub expired: bool,
    pub err: StoreError,
}

/// Where a restore failure goes (prompt_cache_restore.zig:3).
#[derive(Clone, Copy)]
pub struct Log {
    pub ctx: *mut c_void,
    /// The plain report: kept tokens and the error.
    pub write: fn(*mut c_void, u32, &StoreError),
    /// The detailed report, when the sink takes one.
    pub details: Option<fn(*mut c_void, &Details)>,
}

/// A safe store sink for restore failures: `details` takes the whole
/// record, its default falling back to the plain kept-count and error report
/// (upstream `Log`'s optional details callback as one object).
pub trait RestoreSink: Send {
    /// The plain report: kept tokens and the error.
    fn write(&mut self, kept: u32, err: &StoreError);
    /// The detailed report, when the sink takes one.
    fn details(&mut self, detail: &Details) {
        self.write(detail.kept, &detail.err);
    }
}

/// Report one failure through a safe sink when given, else the cache's log
/// (prompt_cache_restore.zig:8).
pub fn report_sink(log: Option<&mut (dyn RestoreSink + 'static)>, detail: &Details) {
    if let Some(sink) = log {
        sink.details(detail);
        return;
    }
    report(None, detail);
}

/// Report one failure: the sink when given, else the cache's log
/// (prompt_cache_restore.zig:8).
pub fn report(log: Option<Log>, detail: &Details) {
    if let Some(sink) = log {
        if let Some(write) = sink.details {
            write(sink.ctx, detail);
        } else {
            (sink.write)(sink.ctx, detail.kept, &detail.err);
        }
        return;
    }
    let why = if detail.expired {
        "state already expired"
    } else {
        "backend refused the restore"
    };
    note(format_args!(
        "restore of the kept {}-token state failed for a {}-token prompt ({why}, {}); discarding the refused state",
        detail.kept, detail.prompt, detail.err
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Heard {
        plain: Vec<(u32, StoreError)>,
        detailed: Vec<Details>,
    }

    fn write(ctx: *mut c_void, kept: u32, err: &StoreError) {
        // SAFETY: the log's ctx is the live Heard the walk holds.
        let h = unsafe { &mut *(ctx as *mut Heard) };
        h.plain.push((kept, *err));
    }

    fn details(ctx: *mut c_void, detail: &Details) {
        // SAFETY: the log's ctx is the live Heard the walk holds.
        let h = unsafe { &mut *(ctx as *mut Heard) };
        h.detailed.push(detail.clone());
    }

    /// The details sink takes the whole record, the plain one its kept count
    /// and error, and no sink writes the cache's line.
    #[test]
    fn the_sink_takes_the_details_or_the_plain_report() {
        let heard = Rc::new(RefCell::new(Heard::default()));
        let ctx = heard.as_ptr() as *mut c_void;
        let detail = Details {
            kept: 12,
            prompt: 40,
            expired: true,
            err: StoreError::NotAtMark,
        };
        report(
            Some(Log {
                ctx,
                write,
                details: Some(details),
            }),
            &detail,
        );
        report(
            Some(Log {
                ctx,
                write,
                details: None,
            }),
            &detail,
        );
        // no sink: the cache's own line (heard by core's walks, not here)
        report(None, &detail);
        let h = heard.borrow();
        assert_eq!(h.detailed.as_slice(), std::slice::from_ref(&detail));
        assert_eq!(h.plain, [(12, StoreError::NotAtMark)]);
    }
}
