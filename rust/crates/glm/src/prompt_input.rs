//! Settle pending decode windows before reusing projections; prompt IDs have
//! their own shared input buffer.
//!
//! Port of `zig/src/families/glm/prompt_input.zig` (8 lines).

/// The input buffer a prompt chunk is staged on (upstream's `io`).
pub trait Input {
    fn settle(&mut self);
    fn flush(&mut self) -> Result<(), Box<dyn std::error::Error>>;
    fn stage(&mut self, at: u32, ids: &[u32]);
}

/// Why a chunk is refused: its range is past the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkOutOfStep;

impl std::fmt::Display for ChunkOutOfStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ChunkOutOfStep")
    }
}

impl std::error::Error for ChunkOutOfStep {}

/// The prepare's refusals: the chunk's or the io's flush.
#[derive(Debug)]
pub enum Error {
    ChunkOutOfStep,
    Io(Box<dyn std::error::Error>),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ChunkOutOfStep => ChunkOutOfStep.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

/// Settle the pending decode windows, then stage `at .. at + n` of the prompt
/// with one lookahead row, except after its last row
/// (prompt_input.zig:3).
///
/// # Errors
/// [`Error::ChunkOutOfStep`] for an empty or out-of-range chunk, or the io's
/// flush.
pub fn prepare(io: &mut impl Input, prompt: &[u32], at: u32, n: u32) -> Result<(), Error> {
    if n == 0 || at as usize > prompt.len() || n as usize > prompt.len() - at as usize {
        return Err(Error::ChunkOutOfStep);
    }
    io.settle();
    io.flush().map_err(Error::Io)?;
    // the MTP lookahead, except after the last prompt row
    let take = (n as usize + 1).min(prompt.len() - at as usize);
    io.stage(at, &prompt[at as usize..][..take]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recorder {
        calls: Vec<String>,
        staged: Vec<(u32, Vec<u32>)>,
        fail: bool,
    }

    impl Input for Recorder {
        fn settle(&mut self) {
            self.calls.push("settle".into());
        }
        fn flush(&mut self) -> Result<(), Box<dyn std::error::Error>> {
            self.calls.push("flush".into());
            if self.fail {
                return Err("flush failed".into());
            }
            Ok(())
        }
        fn stage(&mut self, at: u32, ids: &[u32]) {
            self.calls.push("stage".into());
            self.staged.push((at, ids.to_vec()));
        }
    }

    /// The chunk settles and flushes before staging, taking one lookahead
    /// row (but not past the prompt), and a bad range refuses
    /// (prompt_input.zig:3).
    #[test]
    fn the_chunk_settles_flushes_and_stages_with_lookahead() {
        let prompt = [10u32, 20, 30, 40];
        let mut io = Recorder::default();
        prepare(&mut io, &prompt, 1, 2).unwrap();
        assert_eq!(io.calls, ["settle", "flush", "stage"]);
        // two rows plus the lookahead
        assert_eq!(io.staged, [(1, vec![20, 30, 40])]);
        let mut io = Recorder::default();
        prepare(&mut io, &prompt, 3, 1).unwrap();
        // after the last row no lookahead
        assert_eq!(io.staged, [(3, vec![40])]);
        let mut io = Recorder::default();
        assert!(matches!(
            prepare(&mut io, &prompt, 0, 0),
            Err(Error::ChunkOutOfStep)
        ));
        assert!(matches!(
            prepare(&mut io, &prompt, 5, 1),
            Err(Error::ChunkOutOfStep)
        ));
        assert!(matches!(
            prepare(&mut io, &prompt, 2, 3),
            Err(Error::ChunkOutOfStep)
        ));
        // the io's flush refuses
        let mut io = Recorder {
            fail: true,
            ..Recorder::default()
        };
        assert!(matches!(prepare(&mut io, &prompt, 0, 1), Err(Error::Io(_))));
        assert!(io.staged.is_empty());
    }
}
