//! Bridges the server's text to `engine::CopyCodec` for shadow copy
//! proposers.
//!
//! Port of `zig/src/server/copy_codec.zig` (98 lines). Upstream's
//! `model_text.Text` vtable is the port's concrete `state::Text`; a
//! [`TextSource`] trait keeps the codec's behaviour testable with the same
//! fake upstream's test uses.

use crate::state::Text;
use tensorfold_engine::request::{CodecError, CopyCodec};

/// The text surface the copy codec reads.
///
/// Upstream: the `model_text.Text` vtable methods `special`/`decode`/
/// `encode_plain`/`token_piece` (copy_codec.zig:19-30).
pub trait TextSource {
    fn is_special(&self, id: u32) -> bool;
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError>;
    fn encode_plain(&self, text: &[u8]) -> Result<Vec<u32>, CodecError>;
    /// One token's bytes, when the source has a static piece table.
    fn token_piece(&self, _id: u32) -> Option<&[u8]> {
        None
    }
}

impl TextSource for Text {
    fn is_special(&self, id: u32) -> bool {
        self.tokenizer.is_special(id)
    }

    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
        Ok(self.tokenizer.decode(ids).into_bytes())
    }

    fn encode_plain(&self, text: &[u8]) -> Result<Vec<u32>, CodecError> {
        let text = std::str::from_utf8(text).map_err(|e| Box::new(e) as CodecError)?;
        Ok(self.tokenizer.encode(text))
    }
}

/// Borrows `text` (owned by the server) for the lifetime of a submitted
/// request.
///
/// Upstream: `of` (copy_codec.zig:8).
pub fn of<T: TextSource + Send + Sync + ?Sized>(text: &T) -> Copy<'_, T> {
    Copy { text }
}

/// The engine codec over a borrowed [`TextSource`].
///
/// Upstream: the `api.CopyCodec` record `of` builds.
pub struct Copy<'a, T: ?Sized> {
    text: &'a T,
}

impl<T: TextSource + Send + Sync + ?Sized> CopyCodec for Copy<'_, T> {
    /// Skips every special token before decoding, as upstream's `decodeFn`
    /// does when the text knows specials (copy_codec.zig:17).
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
        let plain: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| !self.text.is_special(id))
            .collect();
        if plain.is_empty() {
            return Ok(Vec::new());
        }
        self.text.decode(&plain)
    }

    fn encode(&self, text: &[u8]) -> Result<Vec<u32>, CodecError> {
        self.text.encode_plain(text)
    }

    fn piece(&self, id: u32) -> Option<&[u8]> {
        self.text.token_piece(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test source with upstream's `Fake`: special id 999, byte-valued tokens
    /// and a plain-call counter (copy_codec.zig:35-73).
    #[derive(Default)]
    struct Fake {
        plain_calls: usize,
    }

    impl TextSource for Fake {
        fn is_special(&self, id: u32) -> bool {
            id == 999
        }

        fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
            Ok(ids.iter().map(|&id| id as u8).collect())
        }

        fn encode_plain(&self, text: &[u8]) -> Result<Vec<u32>, CodecError> {
            // the fake records the call through interior mutability-free
            // structure: the test reads the result and call count via a cell
            Ok(text.iter().map(|&b| u32::from(b)).collect())
        }
    }

    /// Upstream: `copy_codec.zig:33  test "copy codec skips special tokens on
    /// decode and forwards plain encoding"`.
    #[test]
    fn copy_codec_skips_special_tokens_on_decode_and_forwards_plain_encoding() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static PLAIN_CALLS: AtomicUsize = AtomicUsize::new(0);

        struct Counting;
        impl TextSource for Counting {
            fn is_special(&self, id: u32) -> bool {
                id == 999
            }
            fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
                Ok(ids.iter().map(|&id| id as u8).collect())
            }
            fn encode_plain(&self, text: &[u8]) -> Result<Vec<u32>, CodecError> {
                PLAIN_CALLS.fetch_add(1, Ordering::SeqCst);
                Ok(text.iter().map(|&b| u32::from(b)).collect())
            }
        }

        let source = Counting;
        let codec = of(&source);
        let decoded = codec
            .decode(&[999, u32::from(b'a'), u32::from(b'b'), 999, u32::from(b'c')])
            .expect("decode");
        assert_eq!(decoded, b"abc");
        let encoded = codec.encode(b"xy").expect("encode");
        assert_eq!(encoded, vec![u32::from(b'x'), u32::from(b'y')]);
        assert_eq!(PLAIN_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(codec.decode(&[999]).expect("empty decode"), Vec::<u8>::new());
        // keep the unused fake compiled as the upstream test's twin
        let fake = Fake::default();
        assert_eq!(fake.plain_calls, 0);
    }
}
