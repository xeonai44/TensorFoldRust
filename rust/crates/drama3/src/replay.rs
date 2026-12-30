//! Merged-family replay controls: whole/chunk audio, scratch poison, reset
//! and interleaved fork checks.
//!
//! Host port of `zig/src/families/drama3/replay.zig` (129 lines) and its six
//! inline/walk tests in `replay_test.zig` (`:77`, `:86`, `:92`, `:97`,
//! `:103`, `:108`), all mirrored 6/6 over a safe fake engine/codec pair.
//!
//! Labelled adaptations: upstream's comptime `d3` type and `anytype` audio
//! sink become the [`Engine`] and [`Tts`] traits with the safe [`Audio`]
//! buffer sink; `fork` returns an owned value and `destroy` is `Drop`; the
//! forty-four-byte frame download becomes [`Engine::download_frame`].
//! Device/engine generation and codec flush stay backend calls through the
//! traits.

pub const FRAME_WIDTH: usize = 11;
pub type Frame = [i32; FRAME_WIDTH];
pub const SAMPLES_PER_FRAME: usize = 2048;
pub const MAX_CHUNK_CALLS: usize = 17;
/// Exact PCM bound: one 16-bit sample (`replay.zig:121`).
pub const PCM_BOUND: f64 = 1.0 / 32768.0;

/// The replay control's named refusals (`replay.zig`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    AudioOverflow,
    NonFiniteAudio,
    BadCodecChunk,
    ReplayMismatch,
    AudioShort,
    ReplayCodecCapacity,
    ShortReplayFixture,
    ReplayPcmOnly,
    ReplayPcmBound,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::AudioOverflow => "AudioOverflow",
            Error::NonFiniteAudio => "NonFiniteAudio",
            Error::BadCodecChunk => "BadCodecChunk",
            Error::ReplayMismatch => "ReplayMismatch",
            Error::AudioShort => "AudioShort",
            Error::ReplayCodecCapacity => "ReplayCodecCapacity",
            Error::ShortReplayFixture => "ShortReplayFixture",
            Error::ReplayPcmOnly => "ReplayPcmOnly",
            Error::ReplayPcmBound => "ReplayPcmBound",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The engine seam (`d3.Engine` methods `generate`, `poison`, `fork`,
/// `prefill`, `frameStep`, `download`, `c.eos`).
pub trait Engine {
    type Sampling;

    fn eos(&self) -> i32;
    fn generate(
        &mut self,
        rows: &[Frame],
        sampling: &Self::Sampling,
        limit: usize,
        replay: bool,
        repeat: usize,
    ) -> Result<Vec<Frame>, Error>;
    fn poison(&mut self) -> Result<(), Error>;
    fn fork(&mut self) -> Result<Self, Error>
    where
        Self: Sized;
    fn prefill(&mut self, rows: &[Frame]) -> Result<(), Error>;
    fn frame_step(&mut self, sampling: &Self::Sampling) -> Result<(), Error>;
    /// Reads the frame at the engine's output offset for frame index `i`
    /// (`download(frames_out + i * 44, ...)`).
    fn download_frame(&mut self, i: usize) -> Result<Frame, Error>;
}

/// The TTS/codec seam (`d3.tts.Tts` `max_chunk`, `flush`, `fork`,
/// `c.poison`, `reset`).
pub trait Tts<E: Engine> {
    fn max_chunk(&self) -> usize;
    fn poison(&mut self) -> Result<(), Error>;
    fn reset(&mut self) -> Result<(), Error>;
    fn flush(&mut self, from: usize, to: usize, sink: &mut Audio<'_>) -> Result<(), Error>;
    fn fork(&mut self, engine: &mut E) -> Result<Self, Error>
    where
        Self: Sized;
}

/// The audio sink (`replay.zig:7  Audio`): owned output, bounded chunks and
/// the requested sizes, accepting whole 2,048-sample codec frames.
pub struct Audio<'a> {
    pub out: &'a mut [f32],
    pub at: usize,
    pub sizes: [usize; MAX_CHUNK_CALLS],
    pub calls: usize,
}

impl<'a> Audio<'a> {
    #[must_use]
    pub fn new(out: &'a mut [f32]) -> Audio<'a> {
        Audio {
            out,
            at: 0,
            sizes: [0; MAX_CHUNK_CALLS],
            calls: 0,
        }
    }

    /// Accepts one flushed chunk (`replay.zig:12  Audio.accept`).
    ///
    /// # Errors
    /// [`Error::AudioOverflow`], [`Error::NonFiniteAudio`] or
    /// [`Error::BadCodecChunk`].
    pub fn accept(&mut self, samples: &[f32]) -> Result<(), Error> {
        if self.at > self.out.len() || samples.len() > self.out.len() - self.at {
            return Err(Error::AudioOverflow);
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::NonFiniteAudio);
        }
        if samples.len() % SAMPLES_PER_FRAME != 0 || self.calls == self.sizes.len() {
            return Err(Error::BadCodecChunk);
        }
        self.sizes[self.calls] = samples.len() / SAMPLES_PER_FRAME;
        self.calls += 1;
        self.out[self.at..self.at + samples.len()].copy_from_slice(samples);
        self.at += samples.len();
        Ok(())
    }
}

fn equal_frames(a: &[Frame], b: &[Frame]) -> Result<(), Error> {
    if a == b {
        Ok(())
    } else {
        Err(Error::ReplayMismatch)
    }
}

fn equal_pcm(a: &[f32], b: &[f32]) -> Result<(), Error> {
    if a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) {
        Ok(())
    } else {
        Err(Error::ReplayMismatch)
    }
}

/// A codec chunk's PCM against chunk 1's, kept while the exact checks run on
/// (`replay.zig:33  const PcmDiff`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcmDiff {
    pub chunk: usize,
    pub max_abs: f64,
    pub rms: f64,
}

/// None when the PCM is bit-identical to `want` (`replay.zig:35  pcmDiff`).
#[must_use]
pub fn pcm_diff(chunk: usize, want: &[f32], got: &[f32]) -> Option<PcmDiff> {
    if want.len() == got.len()
        && want
            .iter()
            .zip(got)
            .all(|(w, g)| w.to_bits() == g.to_bits())
    {
        return None;
    }
    let mut max_abs: f64 = 0.0;
    let mut sum: f64 = 0.0;
    for (w, g) in want.iter().zip(got) {
        let d = f64::from(w - g);
        max_abs = max_abs.max(d.abs());
        sum += d * d;
    }
    let rms = if want.is_empty() {
        0.0
    } else {
        (sum / want.len() as f64).sqrt()
    };
    Some(PcmDiff {
        chunk,
        max_abs,
        rms,
    })
}

fn audio<E: Engine, T: Tts<E>>(
    t: &mut T,
    out: &mut [f32],
    n: usize,
    chunk: usize,
    report: bool,
) -> Result<(), Error> {
    t.reset()?;
    let mut sink = Audio::new(out);
    let mut from: usize = 0;
    while from < n {
        let to = n.min(from + chunk);
        t.flush(from, to, &mut sink)?;
        from = to;
    }
    if sink.at != sink.out.len() {
        return Err(Error::AudioShort);
    }
    let mut at: usize = 0;
    let mut calls: usize = 0;
    while at < n {
        let want = chunk.min(n - at);
        if calls >= sink.calls || sink.sizes[calls] != want {
            return Err(Error::BadCodecChunk);
        }
        at += want;
        calls += 1;
    }
    if sink.calls != calls {
        return Err(Error::BadCodecChunk);
    }
    if report {
        eprintln!(
            "codec requested {chunk}, actual sizes {:?}",
            &sink.sizes[..sink.calls]
        );
    }
    Ok(())
}

/// Exact checks fail first; a chunk 4/16 PCM difference alone is
/// [`Error::ReplayPcmOnly`]. `report`: the CLI receipt (`replay.zig:70
/// Replay.verify`).
///
/// # Errors
/// The first failing replay check by name.
pub fn verify<E: Engine, T: Tts<E>>(
    e: &mut E,
    t: &mut T,
    rows: &[Frame],
    smp: &E::Sampling,
    report: bool,
) -> Result<(), Error> {
    if t.max_chunk() < 16 {
        return Err(Error::ReplayCodecCapacity);
    }
    let baseline = e.generate(rows, smp, 17, false, 1)?;
    if baseline.len() != 17 {
        return Err(Error::ShortReplayFixture);
    }
    let eos = e.eos();
    for frame in &baseline {
        if frame[0] == eos {
            return Err(Error::ShortReplayFixture);
        }
    }
    let mut pcm = vec![0f32; baseline.len() * SAMPLES_PER_FRAME];
    let mut other = vec![0f32; pcm.len()];
    audio(t, &mut pcm, baseline.len(), 1, report)?;
    e.poison()?;
    t.poison()?;
    let replay = e.generate(rows, smp, 17, true, 1)?;
    equal_frames(&baseline, &replay)?;
    audio(t, &mut other, replay.len(), 1, report)?;
    equal_pcm(&pcm, &other)?;
    let mut diffs: [Option<PcmDiff>; 2] = [None; 2];
    for (chunk, diff) in [4usize, 16].into_iter().zip(diffs.iter_mut()) {
        audio(t, &mut other, replay.len(), chunk, report)?;
        *diff = pcm_diff(chunk, &pcm, &other);
    }
    let mut second = e.fork()?;
    let mut second_tts = t.fork(&mut second)?;
    e.prefill(rows)?;
    second.prefill(rows)?;
    for (i, expected) in baseline.iter().enumerate() {
        for lane in [&mut *e, &mut second] {
            lane.frame_step(smp)?;
            let frame = lane.download_frame(i)?;
            if &frame != expected {
                return Err(Error::ReplayMismatch);
            }
        }
    }
    audio(&mut second_tts, &mut other, baseline.len(), 1, report)?;
    equal_pcm(&pcm, &other)?;
    let mut pcm_only = false;
    for diff in diffs.into_iter().flatten() {
        pcm_only = true;
        if report {
            eprintln!(
                "Drama replay PCM only: codec chunk {} against 1, max abs {:.3}, RMS {:.3}; every exact check passed",
                diff.chunk, diff.max_abs, diff.rms
            );
        }
        if diff.max_abs > PCM_BOUND {
            return Err(Error::ReplayPcmBound);
        }
    }
    if pcm_only {
        return Err(Error::ReplayPcmOnly);
    }
    if report {
        eprintln!(
            "Drama replay passed: eager/graphs, poison/reset, codec chunks and interleaved state"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeSampling;

    #[derive(Clone)]
    struct FakeEngine {
        forced: usize,
        frame: i32,
        fork_frame: i32,
        eos: i32,
    }

    impl Default for FakeEngine {
        fn default() -> Self {
            FakeEngine {
                forced: 17,
                frame: 1,
                fork_frame: 1,
                eos: -1,
            }
        }
    }

    impl Engine for FakeEngine {
        type Sampling = FakeSampling;

        fn eos(&self) -> i32 {
            self.eos
        }

        fn generate(
            &mut self,
            _rows: &[Frame],
            _sampling: &Self::Sampling,
            limit: usize,
            _replay: bool,
            _repeat: usize,
        ) -> Result<Vec<Frame>, Error> {
            let n = limit.min(self.forced);
            Ok(vec![[1; FRAME_WIDTH]; n])
        }

        fn poison(&mut self) -> Result<(), Error> {
            Ok(())
        }

        fn fork(&mut self) -> Result<Self, Error> {
            let mut f = self.clone();
            f.frame = self.fork_frame;
            Ok(f)
        }

        fn prefill(&mut self, _rows: &[Frame]) -> Result<(), Error> {
            Ok(())
        }

        fn frame_step(&mut self, _sampling: &Self::Sampling) -> Result<(), Error> {
            Ok(())
        }

        fn download_frame(&mut self, _i: usize) -> Result<Frame, Error> {
            Ok([self.frame; FRAME_WIDTH])
        }
    }

    #[derive(Clone)]
    struct FakeTts {
        max_chunk: usize,
        saw16: bool,
        saw_tail: bool,
        /// A four- or sixteen-frame decode's sample; chunk 1 decodes write 0.
        pcm4: f32,
        pcm16: f32,
    }

    impl Default for FakeTts {
        fn default() -> Self {
            FakeTts {
                max_chunk: 16,
                saw16: false,
                saw_tail: false,
                pcm4: 0.0,
                pcm16: 0.0,
            }
        }
    }

    impl Tts<FakeEngine> for FakeTts {
        fn max_chunk(&self) -> usize {
            self.max_chunk
        }

        fn poison(&mut self) -> Result<(), Error> {
            Ok(())
        }

        fn reset(&mut self) -> Result<(), Error> {
            Ok(())
        }

        fn flush(&mut self, from: usize, to: usize, sink: &mut Audio<'_>) -> Result<(), Error> {
            let mut at = from;
            while at < to {
                let n = self.max_chunk.min(to - at);
                self.saw16 = self.saw16 || n == 16;
                self.saw_tail = self.saw_tail || (from == 16 && n == 1);
                let sample = if n == 16 {
                    self.pcm16
                } else if n == 4 {
                    self.pcm4
                } else {
                    0.0
                };
                let pcm = [sample; 16 * SAMPLES_PER_FRAME];
                sink.accept(&pcm[..n * SAMPLES_PER_FRAME])?;
                at += n;
            }
            Ok(())
        }

        fn fork(&mut self, _engine: &mut FakeEngine) -> Result<Self, Error> {
            Ok(self.clone())
        }
    }

    fn run(e: &mut FakeEngine, t: &mut FakeTts) -> Result<(), Error> {
        verify(e, t, &[], &FakeSampling, false)
    }

    /// Mirrors `replay_test.zig:77`: refuses short fixtures and insufficient
    /// codec capacity.
    #[test]
    fn refuses_short_fixtures_and_insufficient_codec_capacity() {
        let mut e = FakeEngine {
            forced: 4,
            ..FakeEngine::default()
        };
        let mut t = FakeTts::default();
        assert_eq!(Err(Error::ShortReplayFixture), run(&mut e, &mut t));
        e.forced = 17;
        t.max_chunk = 1;
        assert_eq!(Err(Error::ReplayCodecCapacity), run(&mut e, &mut t));
    }

    /// Mirrors `replay_test.zig:86`: actually decodes a sixteen-frame chunk
    /// and its one-frame tail.
    #[test]
    fn decodes_a_sixteen_frame_chunk_and_its_one_frame_tail() {
        let mut e = FakeEngine::default();
        let mut t = FakeTts::default();
        assert_eq!(Ok(()), run(&mut e, &mut t));
        assert!(t.saw16 && t.saw_tail);
    }

    /// Mirrors `replay_test.zig:92`: a codec chunk 16 PCM difference is
    /// PCM-only once every exact check passed.
    #[test]
    fn codec_chunk_16_pcm_difference_is_pcm_only() {
        let mut e = FakeEngine::default();
        let mut t = FakeTts {
            pcm16: PCM_BOUND as f32,
            ..FakeTts::default()
        };
        assert_eq!(Err(Error::ReplayPcmOnly), run(&mut e, &mut t));
    }

    /// Mirrors `replay_test.zig:97`: an over-limit chunk 4 PCM difference
    /// fails despite in-bound chunk 16.
    #[test]
    fn over_limit_chunk_4_pcm_difference_fails_despite_in_bound_chunk_16() {
        let mut e = FakeEngine::default();
        let mut t = FakeTts {
            pcm4: 0.25,
            pcm16: PCM_BOUND as f32,
            ..FakeTts::default()
        };
        assert_eq!(Err(Error::ReplayPcmBound), run(&mut e, &mut t));
    }

    /// Mirrors `replay_test.zig:103`: an over-limit chunk 16 PCM difference
    /// fails.
    #[test]
    fn over_limit_chunk_16_pcm_difference_fails() {
        let mut e = FakeEngine::default();
        let mut t = FakeTts {
            pcm16: 0.25,
            ..FakeTts::default()
        };
        assert_eq!(Err(Error::ReplayPcmBound), run(&mut e, &mut t));
    }

    /// Mirrors `replay_test.zig:108`: a forked frame mismatch fails behind a
    /// codec chunk 16 PCM difference.
    #[test]
    fn forked_frame_mismatch_fails_behind_codec_chunk_16_pcm_difference() {
        let mut e = FakeEngine {
            fork_frame: 2,
            ..FakeEngine::default()
        };
        let mut t = FakeTts {
            pcm16: 0.25,
            ..FakeTts::default()
        };
        assert_eq!(Err(Error::ReplayMismatch), run(&mut e, &mut t));
    }
}
