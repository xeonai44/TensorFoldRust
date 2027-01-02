//! Secondary slots gather target taps in bounded drafter-sized pieces.
//!
//! Port of `zig/src/native/qwen27_prompt_taps.zig` (9 lines).

/// The most rows one gather takes (upstream's inline bound).
const CHUNK_ROWS: usize = 128;

/// The context a tap gather runs over: upstream takes it as `anytype` and
/// calls `gather` on it, so the trait is the port's spelling of that duck type.
pub trait Gather {
    /// The error a gather reports.
    type Error;

    /// Gathers `count` rows starting at `first`.
    ///
    /// # Errors
    /// Whatever the context's own gather fails with.
    fn gather(&mut self, first: usize, count: usize) -> Result<(), Self::Error>;
}

/// Absorbs `rows` rows into the context in pieces of at most `[`CHUNK_ROWS`]`.
///
/// Upstream: `qwen27_prompt_taps.zig:2  pub fn absorb`.
///
/// # Errors
/// The first gather's error; the remaining pieces are not gathered.
pub fn absorb<C: Gather>(context: &mut C, rows: usize) -> Result<(), C::Error> {
    let mut first = 0;
    while first < rows {
        let count = CHUNK_ROWS.min(rows - first);
        context.gather(first, count)?;
        first += count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recorder {
        calls: Vec<(usize, usize)>,
        fail_at: Option<usize>,
    }

    impl Gather for Recorder {
        type Error = &'static str;

        fn gather(&mut self, first: usize, count: usize) -> Result<(), Self::Error> {
            if self.fail_at == Some(self.calls.len()) {
                return Err("gather");
            }
            self.calls.push((first, count));
            Ok(())
        }
    }

    /// Upstream has no walk; the port pins the 128-row pieces, the empty
    /// case, and the error stopping the remaining pieces.
    #[test]
    fn rows_are_gathered_in_bounded_pieces() {
        let mut context = Recorder::default();
        absorb(&mut context, 300).expect("gather");
        assert_eq!(context.calls, [(0, 128), (128, 128), (256, 44)]);

        let mut empty = Recorder::default();
        absorb(&mut empty, 0).expect("nothing");
        assert!(empty.calls.is_empty());

        let mut exact = Recorder::default();
        absorb(&mut exact, 128).expect("gather");
        assert_eq!(exact.calls, [(0, 128)]);

        let mut failing = Recorder {
            fail_at: Some(1),
            ..Recorder::default()
        };
        assert_eq!(absorb(&mut failing, 300), Err("gather"));
        assert_eq!(failing.calls, [(0, 128)]);
    }

    struct TapGather {
        end: usize,
        seen: usize,
        scratch: [u32; 130],
        ring: [u32; 257],
    }

    impl TapGather {
        fn new(end: usize) -> TapGather {
            TapGather {
                end,
                seen: 0,
                scratch: [0xfeed; 130],
                ring: [0; 257],
            }
        }
    }

    impl super::Gather for TapGather {
        type Error = ();

        fn gather(&mut self, first: usize, rows: usize) -> Result<(), ()> {
            if rows > 128 {
                return Err(());
            }
            for i in 0..rows {
                self.scratch[i + 1] = (first + i) as u32;
            }
            for i in 0..rows {
                let row = self.scratch[i + 1];
                assert_eq!(self.seen as u32, row);
                let slot = self.end % self.ring.len();
                self.ring[slot] = row;
                self.end += 1;
                self.seen += 1;
            }
            assert_eq!(self.scratch[0], 0xfeed);
            assert_eq!(self.scratch[129], 0xfeed);
            Ok(())
        }
    }

    /// Mirrors `qwen27_speed_test.zig:21`: secondary tap chunks preserve
    /// source indices, guards, tails and restored rings.
    #[test]
    fn secondary_tap_chunks_preserve_source_indices_guards_tails_and_restored_rings() {
        for rows in [1usize, 127, 128, 129, 256, 511, 512, 513, 2048] {
            for restored in [0usize, 19, 256, 2041] {
                let mut g = TapGather::new(restored);
                absorb(&mut g, rows).unwrap();
                assert_eq!(g.seen, rows);
                assert_eq!(g.end, restored + rows);
                for i in rows - rows.min(g.ring.len())..rows {
                    assert_eq!(i as u32, g.ring[(restored + i) % g.ring.len()]);
                }
            }
        }
    }
}
