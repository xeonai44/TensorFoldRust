//! One owned GLM prompt pass, yielding after one bounded chunk to the shared
//! lane scheduler.
//!
//! Port of `zig/src/families/glm/prefill.zig` (35 lines): `decode_rows`,
//! `State`, the chunk-end planner and the `step` driver with abort-on-error,
//! chunk-cut marks, widths and decode-row bounding. The backend seam
//! (`beginPrompt`/`chunkPrompt`/`finishPrompt`/`abortPrompt`/`promptRows`/
//! `decoding`) is a safe Rust trait; the Metal `Backend` methods and the
//! `LaneHost`/fake-engine integration of `prefill_test.zig` stay runtime
//! gaps (the host `prefill_widths`, `prompt_input` and `prompt_images` halves
//! are already ported in their own modules).

use std::collections::HashMap;

/// Keep decode latency bounded when a prompt shares the GPU; solo passes
/// retain the engine's normal chunk size.
///
/// Upstream: `prefill.zig:7  pub const decode_rows`.
pub const DECODE_ROWS: u32 = 256;

/// One filling stream's pass position.
///
/// Upstream: `prefill.zig:8  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub slot: u32,
    pub at: u32,
    pub next: usize,
}

/// The prompt-side fields the driver reads from a lane stream (safe owned
/// shape for upstream's `lanes.Stream`).
#[derive(Default)]
pub struct Stream<'a> {
    pub id: u32,
    pub prompt_len: usize,
    /// Where prefill chunks start after 0 (`lanes.Stream.chunks`).
    pub chunks: &'a [u32],
    /// Prefix lengths the backend keeps: the hook fires when a pass ends on
    /// one (`lanes.Stream.reuse.marks`).
    pub marks: &'a [u32],
    pub fill_at: u32,
    pub cancelled: bool,
    /// Completed target prompt pass widths (`prefill_widths.completed`).
    pub widths: Vec<u32>,
    pub hook: Option<Box<dyn FnMut(u32) + 'a>>,
}

/// Why a prompt step or its backend refused.
pub trait PrefillError: Sized {
    fn cancelled() -> Self;
    fn chunk_out_of_step() -> Self;
}

/// The backend seam `step` drives (upstream's `anytype b`).
pub trait Engine {
    type Error: PrefillError;

    /// Allocate/resume the stream's pass slot and its start state.
    ///
    /// # Errors
    /// The backend's allocation/context failure.
    fn begin_prompt(&mut self, s: &mut Stream<'_>) -> Result<State, Self::Error>;
    /// Compute one chunk's rows at `at`.
    ///
    /// # Errors
    /// The backend's launch/compute failure.
    fn chunk_prompt(
        &mut self,
        s: &mut Stream<'_>,
        slot: u32,
        at: u32,
        rows: u32,
    ) -> Result<(), Self::Error>;
    /// Complete the pass and publish the first token.
    ///
    /// # Errors
    /// The backend's completion failure.
    fn finish_prompt(&mut self, s: &mut Stream<'_>) -> Result<(), Self::Error>;
    /// Release a failed or cancelled pass.
    fn abort_prompt(&mut self, s: &mut Stream<'_>);
    /// The rows this chunk plans to compute for `[at, end)`.
    fn prompt_rows(&self, at: u32, end: u32) -> u32;
    /// Whether a decoder shares the GPU (so the pass is capped at
    /// [`DECODE_ROWS`] a step).
    fn decoding(&self) -> bool;
}

/// The end of the next chunk from `at`: the next planned cut or prompt end,
/// bounded by [`DECODE_ROWS`] while a decoder is live.
///
/// Upstream: `prefill.zig:20-22`.
fn chunk_end(
    at: u32,
    prompt_len: usize,
    chunks: &[u32],
    next: &mut usize,
    decoding: bool,
) -> u32 {
    while *next < chunks.len() && chunks[*next] <= at {
        *next += 1;
    }
    let cut = if *next < chunks.len() {
        chunks[*next]
    } else {
        prompt_len as u32
    };
    let mut end = cut.min(prompt_len as u32);
    if decoding {
        let left = (prompt_len as u32).saturating_sub(at);
        end = end.min(at.saturating_add(DECODE_ROWS.min(left)));
    }
    end
}

/// One stepped prompt pass: returns `true` when the prompt is finished.
///
/// `filling` is the backend's per-stream state map (`b.filling` upstream).
/// Any error aborts the pass and removes its filling entry.
///
/// Upstream: `prefill.zig:11  pub fn step`.
///
/// # Errors
/// The backend's refusal, [`PrefillError::cancelled`] for a cancelled stream,
/// or [`PrefillError::chunk_out_of_step`] for a bad row count.
pub fn step<E: Engine>(
    b: &mut E,
    filling: &mut HashMap<u32, State>,
    s: &mut Stream<'_>,
) -> Result<bool, E::Error> {
    let outcome = step_inner(b, filling, s);
    if outcome.is_err() {
        filling.remove(&s.id);
        b.abort_prompt(s);
    }
    outcome
}

fn step_inner<E: Engine>(
    b: &mut E,
    filling: &mut HashMap<u32, State>,
    s: &mut Stream<'_>,
) -> Result<bool, E::Error> {
    if s.cancelled {
        return Err(E::Error::cancelled());
    }
    if let std::collections::hash_map::Entry::Vacant(slot) = filling.entry(s.id) {
        let begun = b.begin_prompt(s)?;
        slot.insert(begun);
    }
    let prompt_len = s.prompt_len;
    let done = {
        let p = filling.get_mut(&s.id).expect("filling entry just inserted");
        if (p.at as usize) < prompt_len {
            let end = chunk_end(p.at, prompt_len, s.chunks, &mut p.next, b.decoding());
            let n = b.prompt_rows(p.at, end);
            if n == 0 || n > end - p.at {
                return Err(E::Error::chunk_out_of_step());
            }
            b.chunk_prompt(s, p.slot, p.at, n)?;
            s.widths.push(n);
            p.at += n;
            s.fill_at = p.at;
        }
        (p.at as usize) >= prompt_len
    };
    if !done {
        if s.marks.contains(&s.fill_at) {
            if let Some(h) = s.hook.as_mut() {
                h(s.fill_at);
            }
        }
        return Ok(false);
    }
    b.finish_prompt(s)?;
    filling.remove(&s.id);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    enum FakeError {
        #[default]
        None,
        GpuFailed,
        Cancelled,
        ChunkOutOfStep,
    }

    impl PrefillError for FakeError {
        fn cancelled() -> FakeError {
            FakeError::Cancelled
        }
        fn chunk_out_of_step() -> FakeError {
            FakeError::ChunkOutOfStep
        }
    }

    #[derive(Default)]
    struct Fake {
        starts: Vec<u32>,
        widths: Vec<u32>,
        begins: usize,
        ends: usize,
        aborts: usize,
        fail_chunk: bool,
        decoding: bool,
        bad_rows: bool,
        restored_at: Option<u32>,
    }

    impl Engine for Fake {
        type Error = FakeError;

        fn begin_prompt(&mut self, _s: &mut Stream<'_>) -> Result<State, FakeError> {
            self.begins += 1;
            Ok(State {
                slot: 0,
                at: self.restored_at.take().unwrap_or(0),
                next: 0,
            })
        }
        fn chunk_prompt(
            &mut self,
            _s: &mut Stream<'_>,
            _slot: u32,
            at: u32,
            rows: u32,
        ) -> Result<(), FakeError> {
            if self.fail_chunk {
                return Err(FakeError::GpuFailed);
            }
            self.starts.push(at);
            self.widths.push(rows);
            Ok(())
        }
        fn finish_prompt(&mut self, _s: &mut Stream<'_>) -> Result<(), FakeError> {
            self.ends += 1;
            Ok(())
        }
        fn abort_prompt(&mut self, _s: &mut Stream<'_>) {
            self.aborts += 1;
        }
        fn prompt_rows(&self, at: u32, end: u32) -> u32 {
            if self.bad_rows {
                0
            } else {
                end - at
            }
        }
        fn decoding(&self) -> bool {
            self.decoding
        }
    }

    #[test]
    fn glm_prefill_marks_fire_as_the_pass_ends_on_each_cut_and_the_filling_map_empties() {
        // upstream prefill_test.zig:114 (marks/yields, host driver half)
        let mut f = Fake::default();
        let mut filling = HashMap::new();
        let mut marks = Vec::new();
        let prompt: Vec<u32> = vec![7; 6000];
        let chunks = [512u32, 2048, 4096];
        let keep = [2048u32, 4096];
        let mut s = Stream {
            id: 1,
            prompt_len: prompt.len(),
            chunks: &chunks,
            marks: &keep,
            ..Stream::default()
        };
        s.hook = Some(Box::new(|at| marks.push(at)));
        assert_eq!(Ok(false), step(&mut f, &mut filling, &mut s));
        assert_eq!(512, s.fill_at);
        assert_eq!(Ok(false), step(&mut f, &mut filling, &mut s));
        assert_eq!(2048, s.fill_at);
        assert_eq!(1, filling.len());
        assert_eq!(Ok(false), step(&mut f, &mut filling, &mut s));
        assert_eq!(4096, s.fill_at);
        assert_eq!(Ok(true), step(&mut f, &mut filling, &mut s));
        drop(s);
        assert_eq!(vec![2048, 4096], marks);
        assert_eq!(0, filling.len());
        assert_eq!(1, f.ends);
    }

    #[test]
    fn glm_prefill_a_failed_chunk_cancellation_or_bad_row_count_releases_only_that_owner() {
        // upstream prefill_test.zig:136 (host filling/abort half)
        let mut f = Fake::default();
        let mut filling = HashMap::new();
        let survivor_chunks = [2u32];
        let mut survivor = Stream {
            id: 2,
            prompt_len: 4,
            chunks: &survivor_chunks,
            ..Stream::default()
        };
        assert_eq!(Ok(false), step(&mut f, &mut filling, &mut survivor));
        assert_eq!(2, filling.get(&2).unwrap().at);
        let chunks = [2u32];
        let mut s = Stream {
            id: 1,
            prompt_len: 4,
            chunks: &chunks,
            ..Stream::default()
        };
        f.fail_chunk = true;
        assert_eq!(
            Err(FakeError::GpuFailed),
            step(&mut f, &mut filling, &mut s)
        );
        assert_eq!(1, filling.len());
        assert_eq!(1, f.aborts);
        f.fail_chunk = false;
        f.bad_rows = true;
        assert_eq!(
            Err(FakeError::ChunkOutOfStep),
            step(&mut f, &mut filling, &mut s)
        );
        assert_eq!(1, filling.len());
        f.bad_rows = false;
        assert_eq!(Ok(false), step(&mut f, &mut filling, &mut s));
        s.cancelled = true;
        assert_eq!(Err(FakeError::Cancelled), step(&mut f, &mut filling, &mut s));
        assert_eq!(1, filling.len()); // the survivor is still filling
        assert!(filling.contains_key(&2));
    }

    #[test]
    fn glm_prefill_widths_report_actual_planned_cuts_and_a_single_pass() {
        // upstream prefill_test.zig:466
        for chunked in [false, true] {
            let mut f = Fake::default();
            let mut filling = HashMap::new();
            let tokens = [7u32; 23];
            let chunks: &[u32] = if chunked { &[5, 18] } else { &[] };
            let mut s = Stream {
                id: 1,
                prompt_len: tokens.len(),
                chunks,
                ..Stream::default()
            };
            while !step(&mut f, &mut filling, &mut s).unwrap() {}
            let expected: &[u32] = if chunked { &[5, 13, 5] } else { &[23] };
            assert_eq!(expected, s.widths.as_slice());
            assert_eq!(1, f.ends);
        }
    }

    #[test]
    fn glm_prefill_widths_exclude_a_restored_prefix_and_failed_target_chunks() {
        // upstream prefill_test.zig:483
        let mut f = Fake {
            restored_at: Some(3),
            ..Fake::default()
        };
        let mut filling = HashMap::new();
        let tokens = [7u32; 23];
        let chunks = [5u32, 18];
        let mut s = Stream {
            id: 1,
            prompt_len: tokens.len(),
            chunks: &chunks,
            ..Stream::default()
        };
        assert_eq!(Ok(false), step(&mut f, &mut filling, &mut s));
        assert_eq!(&[2u32], s.widths.as_slice());
        f.fail_chunk = true;
        assert_eq!(
            Err(FakeError::GpuFailed),
            step(&mut f, &mut filling, &mut s)
        );
        assert_eq!(&[2u32], s.widths.as_slice());
        assert_eq!(0, filling.len());
    }

    #[test]
    fn glm_prefill_a_decoding_stream_caps_each_pass_at_decode_rows() {
        // upstream prefill_test.zig:66 (decode row bound; the LaneHost round
        // rate test is a runtime gap)
        let mut f = Fake {
            decoding: true,
            ..Fake::default()
        };
        let mut filling = HashMap::new();
        let tokens = [7u32; 1000];
        let chunks = [800u32];
        let mut s = Stream {
            id: 1,
            prompt_len: tokens.len(),
            chunks: &chunks,
            ..Stream::default()
        };
        let mut steps = 0;
        while !step(&mut f, &mut filling, &mut s).unwrap() {
            steps += 1;
            assert!(f.widths.last().copied().unwrap() <= DECODE_ROWS);
        }
        assert_eq!(4, steps);
        assert_eq!(&[256, 256, 256, 32, 200], f.widths.as_slice());
    }

    #[test]
    fn glm_prefill_each_chunk_starts_on_the_planned_cut_grid() {
        // upstream prefill_test.zig:410 (the 2048-grid cuts; flag share is a
        // LaneHost runtime gap)
        let mut f = Fake::default();
        let mut filling = HashMap::new();
        let tokens = vec![7u32; 5000];
        let chunks = [2048u32, 4096];
        let mut s = Stream {
            id: 1,
            prompt_len: tokens.len(),
            chunks: &chunks,
            ..Stream::default()
        };
        while !step(&mut f, &mut filling, &mut s).unwrap() {}
        assert_eq!(&[0u32, 2048, 4096], f.starts.as_slice());
    }
}
