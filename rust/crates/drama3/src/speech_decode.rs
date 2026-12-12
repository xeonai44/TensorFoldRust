//! Decode scheduling for native speech; publication remains a separate stream
//! flag.
//!
//! Port of `zig/src/families/drama3/speech_decode.zig` (30 lines).

/// A decoder that flushes a row range to a sink.
pub trait Flush<S> {
    /// The decoder's refusal.
    type Error;
    fn flush(&mut self, from: usize, to: usize, sink: &mut S) -> Result<(), Self::Error>;
}

/// Decode scheduling: a streamed reply flushes each range as it comes, a whole
/// one only at the end (or the limit).
///
/// Upstream: `speech_decode.zig:3  pub fn flush`.
///
/// # Errors
/// The decoder's own.
pub fn flush<T, S>(
    t: &mut T,
    stream: bool,
    from: usize,
    to: usize,
    done: bool,
    sink: &mut S,
) -> Result<(), T::Error>
where
    T: Flush<S>,
{
    if stream {
        if to > from {
            t.flush(from, to, sink)?;
        }
    } else if done && to > 0 {
        t.flush(0, to, sink)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[derive(Default)]
    struct Fake {
        out: Vec<usize>,
    }

    impl Flush<()> for Fake {
        type Error = Infallible;
        fn flush(&mut self, from: usize, to: usize, _: &mut ()) -> Result<(), Infallible> {
            for i in from..to {
                self.out.push(i + 10);
            }
            Ok(())
        }
    }

    /// Mirrors speech_decode.zig:8: whole speech defers codec work until EOS or
    /// the limit and matches streamed PCM.
    #[test]
    fn whole_speech_defers_and_matches_streamed() {
        let mut whole = Fake::default();
        let mut streamed = Fake::default();
        for i in 0..3 {
            flush(&mut whole, false, i, i + 1, false, &mut ()).expect("flush");
            flush(&mut streamed, true, i, i + 1, false, &mut ()).expect("flush");
            assert_eq!(whole.out.len(), 0);
        }
        flush(&mut whole, false, 3, 3, true, &mut ()).expect("flush");
        flush(&mut streamed, true, 3, 3, true, &mut ()).expect("flush");
        assert_eq!(streamed.out, whole.out);
        assert_eq!(whole.out.len(), 3);
    }
}
