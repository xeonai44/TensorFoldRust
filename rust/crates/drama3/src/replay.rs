//! Merged-family controls adapted from #927's whole/chunk, scratch poison and
//! reset/replay checks.
//!
//! Port of `zig/src/families/drama3/replay.zig` (128 lines) and its six-test
//! host walk in `replay_test.zig` (112 lines). Upstream's comptime
//! `Replay(d3)` over `d3.Engine`/`d3.tts.Tts` becomes two host traits plus a
//! generic `verify`, with the frame/audio stand-ins living in the tests. No
//! device runtime or unsafe is involved.

use crate::common::Sampling;
use crate::model::Frame;

/// Samples one codec frame carries (replay.zig:31's literal 2048).
pub const FRAME_SAMPLES: usize = 2048;
/// Frames the baseline pass asks for (replay.zig:81's literal 17).
pub const BASELINE_FRAMES: usize = 17;
/// Bytes a frame occupies (`[i32; FRAME_WIDTH]`, 44 bytes).
pub const FRAME_BYTES: usize = std::mem::size_of::<Frame>();
/// Frames a fork advances (`replay.zig:110`'s literal 44).
pub const FORK_STRIDE: u64 = 44;
/// Chunk 16's PCM tolerance (replay.zig:118's `1.0 / 32768.0`).
pub const PCM_TOLERANCE: f64 = 1.0 / 32768.0;

/// The replay control's refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    AudioOverflow,
    NonFiniteAudio,
    BadCodecChunk,
    ReplayCodecCapacity,
    ShortReplayFixture,
    ReplayMismatch,
    AudioShort,
    ReplayPcmBound,
    ReplayPcmOnly,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::AudioOverflow => "AudioOverflow",
            Error::NonFiniteAudio => "NonFiniteAudio",
            Error::BadCodecChunk => "BadCodecChunk",
            Error::ReplayCodecCapacity => "ReplayCodecCapacity",
            Error::ShortReplayFixture => "ShortReplayFixture",
            Error::ReplayMismatch => "ReplayMismatch",
            Error::AudioShort => "AudioShort",
            Error::ReplayPcmBound => "ReplayPcmBound",
            Error::ReplayPcmOnly => "ReplayPcmOnly",
        })
    }
}

impl std::error::Error for Error {}

/// The engine seam `verify` drives (upstream `d3.Engine`): generation,
/// poison, fork/prefill/frameStep/download and the EOS/frames_out fields.
pub trait Engine: Sized {
    fn generate(
        &mut self,
        rows: &[Frame],
        smp: &Sampling,
        limit: usize,
        graphs: bool,
        sync_every: usize,
    ) -> Result<Vec<Frame>, Error>;
    fn poison(&mut self) -> Result<(), Error>;
    fn fork(&mut self) -> Result<Box<Self>, Error>;
    fn prefill(&mut self, rows: &[Frame]) -> Result<(), Error>;
    fn frame_step(&mut self, smp: &Sampling, graphs: bool) -> Result<(), Error>;
    fn download(&mut self, offset: u64, out: &mut [u8]) -> Result<(), Error>;
    fn eos(&self) -> i32;
    fn frames_out(&self) -> u64;
}

/// The TTS/codec seam `verify` drives (upstream `d3.tts.Tts`). The
/// associated engine is the type `fork` receives; upstream passes
/// `*d3.Engine` directly.
pub trait Tts: Sized {
    type Engine;
    fn max_chunk(&self) -> usize;
    fn reset(&mut self) -> Result<(), Error>;
    fn poison(&mut self) -> Result<(), Error>;
    fn flush(
        &mut self,
        from: usize,
        to: usize,
        sink: &mut dyn FnMut(&[f32]) -> Result<(), Error>,
    ) -> Result<(), Error>;
    fn fork(&self, engine: &Self::Engine) -> Result<Box<Self>, Error>;
}

/// The audio sink's accumulated chunks: at most 17 chunk sizes.
struct Audio<'a> {
    out: &'a mut [f32],
    at: usize,
    sizes: [usize; 17],
    calls: usize,
}

impl Audio<'_> {
    fn accept(&mut self, samples: &[f32]) -> Result<(), Error> {
        if samples.len() > self.out.len() - self.at {
            return Err(Error::AudioOverflow);
        }
        for &s in samples {
            if !s.is_finite() {
                return Err(Error::NonFiniteAudio);
            }
        }
        if samples.len() % FRAME_SAMPLES != 0 || self.calls == self.sizes.len() {
            return Err(Error::BadCodecChunk);
        }
        self.sizes[self.calls] = samples.len() / FRAME_SAMPLES;
        self.calls += 1;
        self.out[self.at..][..samples.len()].copy_from_slice(samples);
        self.at += samples.len();
        Ok(())
    }
}

fn equal<T: PartialEq>(a: &[T], b: &[T]) -> Result<(), Error> {
    if a != b {
        return Err(Error::ReplayMismatch);
    }
    Ok(())
}

fn equal_f32_bits(a: &[f32], b: &[f32]) -> Result<(), Error> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
        return Err(Error::ReplayMismatch);
    }
    Ok(())
}

/// A codec chunk's PCM against chunk 1's, kept while the exact checks run on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PcmDiff {
    chunk: usize,
    max_abs: f64,
    rms: f64,
}

fn pcm_diff(chunk: usize, want: &[f32], got: &[f32]) -> Option<PcmDiff> {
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
    for (&w, &g) in want.iter().zip(got) {
        let d = f64::from(w) - f64::from(g);
        max_abs = max_abs.max(d.abs());
        sum += d * d;
    }
    Some(PcmDiff {
        chunk,
        max_abs,
        rms: (sum / want.len() as f64).sqrt(),
    })
}

fn audio<T: Tts>(
    t: &mut T,
    out: &mut [f32],
    n: usize,
    chunk: usize,
    report: bool,
) -> Result<(), Error> {
    t.reset()?;
    let mut sink = Audio {
        out,
        at: 0,
        sizes: [0; 17],
        calls: 0,
    };
    let mut from = 0usize;
    while from < n {
        let to = n.min(from + chunk);
        t.flush(from, to, &mut |samples| sink.accept(samples))?;
        from = to;
    }
    if sink.at != sink.out.len() {
        return Err(Error::AudioShort);
    }
    let mut at = 0usize;
    let mut calls = 0usize;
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
            "codec requested {}, actual sizes {:?}",
            chunk,
            &sink.sizes[..sink.calls]
        );
    }
    Ok(())
}

/// Exact checks fail first; a chunk 4/16 PCM difference alone is
/// `ReplayPcmOnly`. `report`: the CLI receipt.
///
/// Upstream: `replay.zig:77  pub fn verify`.
pub fn verify<E: Engine, T: Tts<Engine = E>>(
    e: &mut E,
    t: &mut T,
    rows: &[Frame],
    smp: &Sampling,
    report: bool,
) -> Result<(), Error> {
    if t.max_chunk() < 16 {
        return Err(Error::ReplayCodecCapacity);
    }
    let baseline = e.generate(rows, smp, BASELINE_FRAMES, false, 1)?;
    if baseline.len() != BASELINE_FRAMES {
        return Err(Error::ShortReplayFixture);
    }
    for frame in &baseline {
        if frame[0] == e.eos() {
            return Err(Error::ShortReplayFixture);
        }
    }
    let mut pcm = vec![0f32; baseline.len() * FRAME_SAMPLES];
    let mut other = vec![0f32; pcm.len()];
    audio(t, &mut pcm, baseline.len(), 1, report)?;
    e.poison()?;
    t.poison()?;
    let replay = e.generate(rows, smp, BASELINE_FRAMES, true, 1)?;
    equal(&baseline, &replay)?;
    audio(t, &mut other, replay.len(), 1, report)?;
    equal_f32_bits(&pcm, &other)?;
    let mut diffs: [Option<PcmDiff>; 2] = [None, None];
    for (chunk, diff) in [4usize, 16].into_iter().zip(diffs.iter_mut()) {
        audio(t, &mut other, replay.len(), chunk, report)?;
        *diff = pcm_diff(chunk, &pcm, &other);
    }
    let mut second = e.fork()?;
    let mut second_tts = t.fork(&second)?;
    e.prefill(rows)?;
    second.prefill(rows)?;
    for (i, expected) in baseline.iter().enumerate() {
        for lane in [&mut *e, &mut *second] {
            lane.frame_step(smp, false)?;
            let mut frame = [0i32; crate::config::FRAME_WIDTH];
            let offset = lane.frames_out() + i as u64 * FORK_STRIDE;
            let mut bytes = [0u8; FRAME_BYTES];
            lane.download(offset, &mut bytes)?;
            // The downloaded bytes are the frame's little-endian i32 words.
            for (word, chunk) in bytes.chunks_exact(4).enumerate() {
                frame[word] = i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            equal(&expected[..], &frame[..])?;
        }
    }
    audio(&mut *second_tts, &mut other, baseline.len(), 1, report)?;
    equal_f32_bits(&pcm, &other)?;
    let mut pcm_only = false;
    for d in diffs.into_iter().flatten() {
        pcm_only = true;
        if report {
            eprintln!(
                "Drama replay PCM only: codec chunk {} against 1, max abs {:.3}, RMS {:.3}; every exact check passed",
                d.chunk, d.max_abs, d.rms
            );
        }
        if d.max_abs > PCM_TOLERANCE || d.max_abs.is_nan() {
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
    use crate::config;

    const CODE: [i32; config::FRAME_WIDTH] = [1; config::FRAME_WIDTH];

    /// Upstream `replay_test.zig`'s `Fake.Engine` recording stand-in.
    struct FakeEngine {
        forced: usize,
        frame: i32,
        fork_frame: i32,
        frames_out: u64,
        eos: i32,
    }

    impl FakeEngine {
        fn new() -> Self {
            FakeEngine {
                forced: 17,
                frame: 1,
                fork_frame: 1,
                frames_out: 0,
                eos: -1,
            }
        }
    }

    impl Engine for FakeEngine {
        fn generate(
            &mut self,
            _rows: &[Frame],
            _smp: &Sampling,
            limit: usize,
            _graphs: bool,
            _sync_every: usize,
        ) -> Result<Vec<Frame>, Error> {
            Ok(vec![CODE; limit.min(self.forced)])
        }
        fn poison(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn fork(&mut self) -> Result<Box<Self>, Error> {
            Ok(Box::new(FakeEngine {
                forced: self.forced,
                frame: self.fork_frame,
                fork_frame: self.fork_frame,
                frames_out: self.frames_out,
                eos: self.eos,
            }))
        }
        fn prefill(&mut self, _rows: &[Frame]) -> Result<(), Error> {
            Ok(())
        }
        fn frame_step(&mut self, _smp: &Sampling, _graphs: bool) -> Result<(), Error> {
            Ok(())
        }
        fn download(&mut self, _offset: u64, out: &mut [u8]) -> Result<(), Error> {
            let f = [self.frame; config::FRAME_WIDTH];
            let mut at = 0;
            for word in f {
                out[at..at + 4].copy_from_slice(&word.to_ne_bytes());
                at += 4;
            }
            Ok(())
        }
        fn eos(&self) -> i32 {
            self.eos
        }
        fn frames_out(&self) -> u64 {
            self.frames_out
        }
    }

    /// Upstream `replay_test.zig`'s `Fake.tts.Tts` recording stand-in.
    struct FakeTts {
        max_chunk: usize,
        saw16: bool,
        saw_tail: bool,
        pcm4: f32,
        pcm16: f32,
    }

    impl FakeTts {
        fn new() -> Self {
            FakeTts {
                max_chunk: 16,
                saw16: false,
                saw_tail: false,
                pcm4: 0.0,
                pcm16: 0.0,
            }
        }
    }

    impl Tts for FakeTts {
        type Engine = FakeEngine;
        fn max_chunk(&self) -> usize {
            self.max_chunk
        }
        fn reset(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn poison(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn flush(
            &mut self,
            from: usize,
            to: usize,
            sink: &mut dyn FnMut(&[f32]) -> Result<(), Error>,
        ) -> Result<(), Error> {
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
                let pcm = vec![sample; 16 * FRAME_SAMPLES];
                sink(&pcm[..n * FRAME_SAMPLES])?;
                at += n;
            }
            Ok(())
        }
        fn fork(&self, _engine: &FakeEngine) -> Result<Box<Self>, Error> {
            Ok(Box::new(FakeTts {
                max_chunk: self.max_chunk,
                saw16: self.saw16,
                saw_tail: self.saw_tail,
                pcm4: self.pcm4,
                pcm16: self.pcm16,
            }))
        }
    }

    /// Mirrors `replay_test.zig:77`: refuses short fixtures and insufficient
    /// codec capacity.
    #[test]
    fn drama_replay_refuses_short_fixtures_and_insufficient_codec_capacity() {
        let mut e = FakeEngine::new();
        e.forced = 4;
        let mut t = FakeTts::new();
        assert_eq!(
            verify(&mut e, &mut t, &[], &Sampling::default(), false),
            Err(Error::ShortReplayFixture)
        );
        e.forced = 17;
        t.max_chunk = 1;
        assert_eq!(
            verify(&mut e, &mut t, &[], &Sampling::default(), false),
            Err(Error::ReplayCodecCapacity)
        );
    }

    /// Mirrors `replay_test.zig:86`: actually decodes a sixteen-frame chunk
    /// and its one-frame tail.
    #[test]
    fn drama_replay_actually_decodes_a_sixteen_frame_chunk_and_its_one_frame_tail() {
        let mut e = FakeEngine::new();
        let mut t = FakeTts::new();
        verify(&mut e, &mut t, &[], &Sampling::default(), false).unwrap();
        assert!(t.saw16 && t.saw_tail);
    }

    /// Mirrors `replay_test.zig:92`: a codec chunk 16 PCM difference is
    /// PCM-only once every exact check passed.
    #[test]
    fn drama_replay_a_codec_chunk_16_pcm_difference_is_pcm_only() {
        let mut e = FakeEngine::new();
        let mut t = FakeTts::new();
        t.pcm16 = 1.0 / 32768.0;
        assert_eq!(
            verify(&mut e, &mut t, &[], &Sampling::default(), false),
            Err(Error::ReplayPcmOnly)
        );
    }

    /// Mirrors `replay_test.zig:97`: an over-limit chunk 4 PCM difference
    /// fails despite in-bound chunk 16.
    #[test]
    fn drama_replay_an_over_limit_chunk_4_pcm_difference_fails() {
        let mut e = FakeEngine::new();
        let mut t = FakeTts::new();
        t.pcm4 = 0.25;
        t.pcm16 = 1.0 / 32768.0;
        assert_eq!(
            verify(&mut e, &mut t, &[], &Sampling::default(), false),
            Err(Error::ReplayPcmBound)
        );
    }

    /// Mirrors `replay_test.zig:103`: an over-limit chunk 16 PCM difference
    /// fails.
    #[test]
    fn drama_replay_an_over_limit_chunk_16_pcm_difference_fails() {
        let mut e = FakeEngine::new();
        let mut t = FakeTts::new();
        t.pcm16 = 0.25;
        assert_eq!(
            verify(&mut e, &mut t, &[], &Sampling::default(), false),
            Err(Error::ReplayPcmBound)
        );
    }

    /// Mirrors `replay_test.zig:108`: a forked frame mismatch fails behind a
    /// codec chunk 16 PCM difference.
    #[test]
    fn drama_replay_a_forked_frame_mismatch_fails_behind_a_codec_chunk_16_pcm_difference() {
        let mut e = FakeEngine::new();
        e.fork_frame = 2;
        let mut t = FakeTts::new();
        t.pcm16 = 0.25;
        assert_eq!(
            verify(&mut e, &mut t, &[], &Sampling::default(), false),
            Err(Error::ReplayMismatch)
        );
    }
}
