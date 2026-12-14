//! A test's ear on the prompt cache's log: under test `note` hands each line
//! to this thread's sink, if one is set.
//!
//! Port of `zig/src/core/prompt_cache_note.zig` (31 lines). The fixed 4 KiB
//! buffer is a growable `String`, and the sink is a shared `Rc<RefCell<_>>`
//! rather than Zig's raw pointer.

use std::cell::RefCell;
use std::fmt::{self, Write};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The lines a test heard, back to back, each ending in a newline.
///
/// Upstream: `prompt_cache_note.zig:5  pub const Heard`.
#[derive(Debug, Default)]
pub struct Heard {
    pub bytes: String,
    pub signal: Option<Rc<AtomicBool>>,
    pub signal_text: String,
}

impl Heard {
    /// What was heard.
    ///
    /// Upstream: `prompt_cache_note.zig:12  pub fn text`.
    pub fn text(&self) -> &str {
        &self.bytes
    }

    fn hear(&mut self, args: fmt::Arguments<'_>) {
        let _ = writeln!(self.bytes, "{args}");
        if let Some(flag) = &self.signal {
            if !self.signal_text.is_empty() && self.bytes.contains(&self.signal_text) {
                flag.store(true, Ordering::Release);
            }
        }
    }
}

thread_local! {
    /// The current thread's sink (none: lines go nowhere, as before).
    ///
    /// Upstream: `prompt_cache_note.zig:18  pub threadlocal var sink`.
    pub static SINK: RefCell<Option<Rc<RefCell<Heard>>>> = const { RefCell::new(None) };
}

/// A line on the engine's log; tests stay quiet, a sink may hear.
///
/// Upstream: `prompt_cache_note.zig:21  pub fn note`. No logging framework is
/// in this crate, so the non-test branch writes to stderr.
pub fn note(args: fmt::Arguments<'_>) {
    if cfg!(test) {
        hear(args);
    } else {
        eprintln!("prompt cache: {args}");
    }
}

/// Hands a line to this thread's sink, if one is set.
///
/// Upstream: `prompt_cache_note.zig:26  pub fn hear`.
pub fn hear(args: fmt::Arguments<'_>) {
    let sink = SINK.with(|s| s.borrow().clone());
    if let Some(h) = sink {
        h.borrow_mut().hear(args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// Upstream has no walk; this one pins the line format, the signal and
    /// the empty sink.
    #[test]
    fn a_sink_hears_lines_and_raises_its_signal() {
        hear(format_args!("nobody hears this"));
        let flag = Rc::new(AtomicBool::new(false));
        let heard = Rc::new(RefCell::new(Heard {
            signal: Some(flag.clone()),
            signal_text: "ready".to_string(),
            ..Heard::default()
        }));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        hear(format_args!("one {}", 1));
        assert!(!flag.load(Ordering::Acquire));
        note(format_args!("ready now"));
        let h = heard.borrow();
        assert_eq!(h.text(), "one 1\nready now\n");
        assert!(flag.load(Ordering::Acquire));
        drop(h);
        SINK.with(|s| *s.borrow_mut() = None);
        hear(format_args!("nobody again"));
    }
}
