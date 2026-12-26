//! Saves and restores the engine views while a shared session owns its
//! encoder.
//!
//! Port of `zig/src/families/flashnext/session_binding.zig:1-69`'s host
//! selection: the active shape's selector slot choice, the saved-view record
//! and its restore, and the inline `has_mtp = false` test. The full
//! `Model`/`Engine`/`Session` GPU-state swap waits for the session backend
//! (the port has no `session.zig` yet); the host view types here carry the
//! same fields as ids.

use crate::shape::Shape;

/// Why a session bind refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionError {
    BadSessionShape,
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadSessionShape")
    }
}

impl std::error::Error for SessionError {}

/// A session's selector slot stand-in: the selector's identity (upstream
/// `fz.Select`'s scores/pool/select variants plus buffers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selector {
    pub scores_id: usize,
}

/// The engine view fields `bind` swaps (session_binding.zig:7 Binding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub model: u32,
    pub host: u32,
    pub cins: u32,
    pub selector: Option<Selector>,
    pub passed: Option<u32>,
    pub shape: u32,
}

/// The saved view a binding restores (session_binding.zig:7 Binding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub model: u32,
    pub host: u32,
    pub cins: u32,
    pub selector: Option<Selector>,
    pub shape: u32,
    pub passed: Option<u32>,
}

impl Binding {
    /// Put the saved fields back (session_binding.zig:13 restore).
    pub fn restore(self, e: &mut View) {
        e.model = self.model;
        e.host = self.host;
        e.cins = self.cins;
        e.selector = self.selector;
        e.shape = self.shape;
        e.passed = self.passed;
    }
}

/// The active shape's selector slot `bind` picks:
/// `shape.attention_layer_count(has_mtp) - 1` (session_binding.zig:31).
///
/// # Errors
/// [`SessionError::BadSessionShape`] when the shape has no selector slots.
pub fn select_slot(shape: Shape, has_mtp: bool) -> Result<usize, SessionError> {
    let count = shape.attention_layer_count(has_mtp);
    count.checked_sub(1).ok_or(SessionError::BadSessionShape)
}

/// The host-level bind: save the engine view, then hand the encoder the
/// session's model, host, cin, last selector slot and cleared passed mark
/// (session_binding.zig:24 bind).
///
/// # Errors
/// [`SessionError::BadSessionShape`] when the session has too few selector
/// slots for the active shape.
pub fn bind(
    e: &mut View,
    shape: Shape,
    has_mtp: bool,
    model: u32,
    host: u32,
    cin: u32,
    selectors: &[Selector],
) -> Result<Binding, SessionError> {
    let slot = select_slot(shape, has_mtp)?;
    let selector = selectors.get(slot).copied().ok_or(SessionError::BadSessionShape)?;
    let old = Binding {
        model: e.model,
        host: e.host,
        cins: e.cins,
        selector: e.selector,
        shape: e.shape,
        passed: e.passed,
    };
    e.shape = slot as u32;
    e.model = model;
    e.host = host;
    e.cins = cin;
    e.selector = Some(selector);
    e.passed = None;
    Ok(old)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::QWEN4_35B;

    /// Mirrors session_binding.zig:36 (port-added host view stand-in for the
    /// shared session bind).
    #[test]
    fn flash_next_memory_bind_selects_the_active_shapes_last_selector_slot_when_has_mtp_is_false() {
        let shape = QWEN4_35B;
        let catch_n = shape.attention_layer_count(false);
        assert_eq!(10, catch_n);
        let selectors: Vec<Selector> = (0..catch_n)
            .map(|i| Selector { scores_id: 100 + i })
            .collect();
        let mut e = View {
            model: 1,
            host: 2,
            cins: 3,
            selector: Some(Selector { scores_id: 999 }),
            passed: Some(7),
            shape: 0,
        };
        let old = bind(&mut e, shape, false, 11, 12, 13, &selectors).unwrap();
        assert!(e.selector.is_some());
        assert_eq!(Some(&Selector { scores_id: 109 }), e.selector.as_ref());
        assert_eq!(None, e.passed);
        old.restore(&mut e);
        assert_eq!(Some(Selector { scores_id: 999 }), e.selector);
        assert_eq!(Some(7), e.passed);
    }
}
