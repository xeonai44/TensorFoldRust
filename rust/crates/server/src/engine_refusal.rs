//! The engine's own words for a request it cannot serve, asked once in
//! `chat.prepare` before anything is submitted.
//!
//! Port of `zig/src/server/engine_refusal.zig` (14 lines). Upstream writes
//! into a caller buffer; this port has the engine return owned words and cuts
//! them here to `REFUSAL_BYTES` on a UTF-8 boundary.

use tensorfold_engine::{Engine, Request, REFUSAL_BYTES};

/// The engine's refusal of a whole request, cut at `REFUSAL_BYTES` and a
/// UTF-8 boundary.
///
/// Upstream: `engine_refusal.zig:7  pub fn of`.
#[must_use]
pub fn of(engine: &dyn Engine, request: &Request<'_>) -> Option<String> {
    let mut out = [0u8; REFUSAL_BYTES];
    let message = engine.refusal(request, &mut out)?;
    let bytes = message.as_bytes();
    let mut end = bytes.len().min(REFUSAL_BYTES);
    while end > 0 && std::str::from_utf8(&bytes[..end]).is_err() {
        end -= 1;
    }
    if end == 0 {
        return Some("this engine refused the request without a reason".to_string());
    }
    Some(String::from_utf8_lossy(&bytes[..end]).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `engine_refusal_test.zig:169  test "engine refusal: no entry keeps today's path"` / literal / empty helpers at the pure layer.
    struct Refuser(Option<String>);

    impl Engine for Refuser {
        fn info(&self) -> tensorfold_engine::Info {
            tensorfold_engine::Info::default()
        }
        fn submit(
            &self,
            _id: tensorfold_engine::Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn tensorfold_engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::SubmitError> {
            Ok(())
        }
        fn cancel(&self, _id: tensorfold_engine::Id) {}
        fn status(&self, _tokens: &mut [u32]) -> tensorfold_engine::Status {
            tensorfold_engine::Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::Memory> {
            None
        }
        fn refusal(&self, _request: &Request<'_>, _out: &mut [u8]) -> Option<String> {
            self.0.clone()
        }
    }

    #[test]
    fn engine_refusal_no_refusal_returns_none() {
        let e = Refuser(None);
        assert_eq!(of(&e, &Request::default()), None);
    }

    #[test]
    fn engine_refusal_cuts_a_long_message_at_256_bytes_on_a_utf8_boundary() {
        // 86 three-byte characters (258 bytes): cut into 256, the tail lands inside the last character.
        let pattern: String = std::iter::repeat_n("\u{65e5}", 86).collect();
        assert_eq!(pattern.len(), 258);
        let e = Refuser(Some(pattern));
        let got = of(&e, &Request::default()).unwrap();
        assert!(std::str::from_utf8(got.as_bytes()).is_ok());
        assert_eq!(got.len(), 255);
    }

    #[test]
    fn engine_refusal_a_literal_message_reaches_the_client() {
        let e = Refuser(Some("a literal the engine never wrote into the buffer".into()));
        assert_eq!(
            of(&e, &Request::default()).as_deref(),
            Some("a literal the engine never wrote into the buffer")
        );
    }

    #[test]
    fn engine_refusal_an_empty_message_still_refuses() {
        let e = Refuser(Some(String::new()));
        assert_eq!(
            of(&e, &Request::default()).as_deref(),
            Some("this engine refused the request without a reason")
        );
    }
}
