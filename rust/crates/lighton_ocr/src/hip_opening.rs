//! Host opening gate of LightOnOCR's HIP lane adapter:
//! `zig/src/families/lighton_ocr/backend/hip/backend.zig:131`-`:140`
//! (`cancellation`, `opening`) and its walk at `:33`.
//!
//! The slot reservation, feature buffers and HIP work after the window check
//! stay device gaps; this module keeps the cancellation-before-opening order.

use tensorfold_lanes::serve_cancel::{CancelError, poll};
use tensorfold_lanes::stream::{CancelCheck, Stream};

/// Refusals before a HIP lane is opened (`backend.zig:135`-`:140` errors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpeningError {
    Cancelled,
    Sync(String),
    EmptyPrompt,
    PastContext,
}

impl std::fmt::Display for OpeningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpeningError::Cancelled => f.write_str("Cancelled"),
            OpeningError::Sync(e) => f.write_str(e),
            OpeningError::EmptyPrompt => f.write_str("EmptyPrompt"),
            OpeningError::PastContext => f.write_str("PastContext"),
        }
    }
}

impl std::error::Error for OpeningError {}

impl From<CancelError> for OpeningError {
    fn from(e: CancelError) -> OpeningError {
        match e {
            CancelError::Cancelled => OpeningError::Cancelled,
            CancelError::Stream(s) => OpeningError::Sync(s),
        }
    }
}

/// The stream's cancellation hook (`backend.zig:131  fn cancellation`).
pub fn cancellation<'a>(s: &'a mut Stream<'_>) -> Option<&'a mut dyn CancelCheck> {
    s.cancel_check
        .as_mut()
        .map(|h| &mut **h as &mut dyn CancelCheck)
}

/// Poll cancellation, then refuse an empty or past-window prompt before
/// touching any lane slot or feature buffer (`backend.zig:135  fn opening`).
///
/// # Errors
/// [`OpeningError::Cancelled`] / [`OpeningError::Sync`] from the request's
/// hook, [`OpeningError::EmptyPrompt`] for an empty prompt, and
/// [`OpeningError::PastContext`] when the prompt or reply leaves the window.
pub fn opening_gate(window: usize, s: &mut Stream<'_>) -> Result<(), OpeningError> {
    poll(cancellation(s))?;
    let prompt_len = s.prompt().len();
    if prompt_len == 0 {
        return Err(OpeningError::EmptyPrompt);
    }
    if prompt_len > window || s.max_new as usize > window - prompt_len {
        return Err(OpeningError::PastContext);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    use tensorfold_lanes::stream::Spec;

    struct Flag(Rc<Cell<bool>>);

    impl CancelCheck for Flag {
        fn is_cancelled(&mut self) -> bool {
            self.0.get()
        }
    }

    /// Mirrors `backend.zig:33` test "LightOnOCR HIP opening adapts request
    /// cancellation before touching a slot or feature buffer".
    #[test]
    fn opening_adapts_request_cancellation_before_touching_a_slot_or_feature_buffer() {
        let cancelled = Rc::new(Cell::new(true));
        let prompt = [1u32];
        let mut s = {
            let mut spec = Spec::new("cancelled-before-opening", &prompt, 1);
            spec.cancel_check = Some(Box::new(Flag(cancelled.clone())));
            Stream::init(spec)
        };
        assert_eq!(Err(OpeningError::Cancelled), opening_gate(16, &mut s));
        cancelled.set(false);
        assert_eq!(Ok(()), poll(cancellation(&mut s)));
        s.cancel_check = None;
        assert!(cancellation(&mut s).is_none());
    }

    /// Port-added: cancellation is polled before the empty-prompt and window
    /// refusals, prompt and reply bounds match upstream's comparisons, and a
    /// missing hook admits the stream.
    #[test]
    fn cancellation_precedes_prompt_and_window_checks() {
        let cancelled = Rc::new(Cell::new(true));
        let empty: [u32; 0] = [];
        let mut s = {
            let mut spec = Spec::new("empty", &empty, 1);
            spec.cancel_check = Some(Box::new(Flag(cancelled.clone())));
            Stream::init(spec)
        };
        assert_eq!(Err(OpeningError::Cancelled), opening_gate(16, &mut s));
        s.cancel_check = None;
        assert_eq!(Err(OpeningError::EmptyPrompt), opening_gate(16, &mut s));

        let prompt = [1u32; 16];
        let mut full = Stream::init(Spec::new("full", &prompt, 0));
        assert_eq!(Ok(()), opening_gate(16, &mut full));
        let mut over = Stream::init(Spec::new("over", &prompt, 1));
        assert_eq!(Err(OpeningError::PastContext), opening_gate(16, &mut over));
        let prompt17 = [1u32; 17];
        let mut long = Stream::init(Spec::new("long", &prompt17, 0));
        assert_eq!(Err(OpeningError::PastContext), opening_gate(16, &mut long));
        let mut small = Stream::init(Spec::new("small", &prompt[..4], 12));
        assert_eq!(Ok(()), opening_gate(16, &mut small));
        let mut tight = Stream::init(Spec::new("tight", &prompt[..4], 13));
        assert_eq!(Err(OpeningError::PastContext), opening_gate(16, &mut tight));
    }
}
