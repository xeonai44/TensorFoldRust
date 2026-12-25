//! Native speech from one ZONOS3 Mini family on CUDA: host budgets, prompt layout and chunk policy.
//!
//! Port of `zig/src/native/zonos_host.zig`'s host-visible pure surface
//! (lines 8-140, 408-470): `need`, `codecOptions`, `budget`, `plan`,
//! `Layout`, `chunkFrames`, options and refusal record. The live CUDA Host
//! worker, clip encoder and speech submission loop are a documented device
//! gap.

use crate::codec;
use crate::config::{CODEBOOKS, FRAME_WIDTH, MAX_SEQLEN};
use crate::engine;
use crate::prompt;

/// The release's frame budget, 133 s of audio.
///
/// Upstream: `zonos_host.zig:11  pub const default_frames`.
pub const DEFAULT_FRAMES: u32 = 2000;

/// The host's options before a load touches the device.
///
/// Upstream: `zonos_host.zig:13  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: u32,
    pub device: u32,
    pub max_frames: Option<u32>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            context: 4096,
            device: 0,
            max_frames: None,
        }
    }
}

/// A refused load's sizes, in bytes.
///
/// Upstream: `zonos_host.zig:25  pub const Refusal`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Refusal {
    pub need: u64,
    pub room: u64,
}

/// The pinned release's weights as the device holds them: the backbone's bf16 and the keep2_plain decoder's fp32.
///
/// Upstream: `zonos_host.zig:28  pub const weight_bytes`.
pub const WEIGHT_BYTES: u64 = 2_531_483_136;
/// The clip encoder's weights, state and workspaces: the acoustic encoder, the SSL teacher and the quantizers.
///
/// Upstream: `zonos_host.zig:30  pub const clip_bytes`.
pub const CLIP_BYTES: u64 = 5_643_510_688;

/// Device bytes a load takes at a context and frame budget: the weights, then each part's own count of its state.
///
/// Upstream: `zonos_host.zig:33  pub fn need`.
#[must_use]
pub fn need(context: u32, frames: u32) -> u64 {
    WEIGHT_BYTES
        + engine::Options {
            max_ctx: context as usize,
            ..engine::Options::default()
        }
        .state_bytes() as u64
        + codec_options(frames).state_bytes() as u64
}

/// The codec at a frame budget: its usual pass, or the whole budget when that is shorter.
///
/// Upstream: `zonos_host.zig:38  pub fn codecOptions`.
#[must_use]
pub fn codec_options(frames: u32) -> codec::Options {
    codec::Options {
        max_frames: frames as usize,
        pass_frames: (frames as usize).min(codec::Options::default().pass_frames),
    }
}

/// The host's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadZonosContext,
    BadZonosFrames,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadZonosContext => "BadZonosContext",
            Error::BadZonosFrames => "BadZonosFrames",
        })
    }
}

impl std::error::Error for Error {}

/// The frame budget and the prompt rows a context leaves.
///
/// Upstream: `zonos_host.zig:57  pub fn budget`.
///
/// # Errors
/// [`Error::BadZonosContext`] or [`Error::BadZonosFrames`].
pub fn budget(context: u32, max_frames: Option<u32>) -> Result<(u32, u32), Error> {
    if !(1025..=MAX_SEQLEN as u32).contains(&context) {
        return Err(Error::BadZonosContext);
    }
    let frames = max_frames.unwrap_or_else(|| DEFAULT_FRAMES.min(context / 2));
    if frames < CODEBOOKS as u32 + 2 || frames >= context {
        return Err(Error::BadZonosFrames);
    }
    if codec_options(frames).validate().is_err() {
        return Err(Error::BadZonosFrames);
    }
    Ok((frames, context - frames))
}

/// What a load opens with, before it touches the device: the budget, the codec's options and the bytes it admits.
///
/// Upstream: `zonos_host.zig:66  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub frames: u32,
    pub prompt: u32,
    pub codec: codec::Options,
    pub need: u64,
}

/// Upstream: `zonos_host.zig:68  pub fn plan`.
///
/// # Errors
/// [`Error::BadZonosContext`] or [`Error::BadZonosFrames`].
pub fn plan(o: Options) -> Result<Plan, Error> {
    let (frames, prompt_rows) = budget(o.context, o.max_frames)?;
    Ok(Plan {
        frames,
        prompt: prompt_rows,
        codec: codec_options(frames),
        need: need(o.context, frames),
    })
}

/// A row's layout refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    BadPromptLayout,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadPromptLayout")
    }
}

impl std::error::Error for LayoutError {}

/// What a request's prompt rows name: [reference prefix | speaker row] conditions, the text from BOS to EOS, silence.
///
/// Upstream: `zonos_host.zig:74  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub condition_row: usize,
    pub prefill: usize,
}

impl Layout {
    /// Upstream: `zonos_host.zig:78  pub fn of`.
    ///
    /// # Errors
    /// [`LayoutError::BadPromptLayout`] without BOS/EOS or with the condition rows misplaced.
    pub fn of(rows: &[[i32; FRAME_WIDTH]]) -> Result<Layout, LayoutError> {
        let mut first: Option<usize> = None;
        let mut last: Option<usize> = None;
        for (i, row) in rows.iter().enumerate() {
            if row[CODEBOOKS] == prompt::BOS && first.is_none() {
                first = Some(i);
            }
            if row[CODEBOOKS] == prompt::EOS {
                last = Some(i);
            }
        }
        let b = first.ok_or(LayoutError::BadPromptLayout)?;
        let e = last.ok_or(LayoutError::BadPromptLayout)?;
        if b < crate::config::CONDITIONS || e <= b {
            return Err(LayoutError::BadPromptLayout);
        }
        Ok(Layout {
            condition_row: b - crate::config::CONDITIONS,
            prefill: rows.len() - 1 - e,
        })
    }
}

/// Frames a streamed chunk waits for after `spoken` generated frames went out: 1, 2, 4, 8, then 15 (a second).
///
/// Upstream: `zonos_host.zig:112  pub fn chunkFrames`.
#[must_use]
pub fn chunk_frames(spoken: usize) -> usize {
    15.min(1 + spoken)
}

/// A load's room gate (upstream `Admit` + `Door.check`): `Some(Error::InsufficientDeviceMemory)` with `refusal` filled.
#[must_use]
pub fn door_check(need: u64, room: u64, refusal: &mut Refusal) -> bool {
    if need <= room {
        return true;
    }
    *refusal = Refusal { need, room };
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AUDIO_PAD_ID, CODEBOOKS, CONDITIONS, FRAME_WIDTH, KV_WIDTH};
    use crate::prompt::{Speaker, build};

    /// Upstream: `zonos_host.zig` "need: the weights, then state that grows with the context and with the frame budget".
    #[test]
    fn need_the_weights_then_state_that_grows_with_the_context_and_with_the_frame_budget() {
        let base = need(4096, 2000);
        assert_eq!(base, 3_828_406_528);
        assert!(need(8192, 2000) > base && need(4096, 1000) < base);
        // two attention layers keep a key row and a value row a position
        assert_eq!(
            need(8192, 2000) - base,
            2 * 2 * 4096 * KV_WIDTH as u64 * 4
        );
    }

    /// Upstream: `zonos_host.zig` "budget: the release's frame budget where the context holds it, the rest for the prompt".
    #[test]
    fn budget_the_releases_frame_budget_where_the_context_holds_it_the_rest_for_the_prompt() {
        assert_eq!(budget(4096, None), Ok((2000, 2096)));
        assert_eq!(budget(1025, None), Ok((512, 513)));
        assert_eq!(budget(1024, None), Err(Error::BadZonosContext));
        assert_eq!(budget(32769, None), Err(Error::BadZonosContext));
        assert_eq!(budget(4096, Some(4096)), Err(Error::BadZonosFrames));
        assert_eq!(budget(4096, Some(5)), Err(Error::BadZonosFrames));
        assert_eq!(budget(32768, Some(8192)), Ok((8192, 24576)));
        assert_eq!(budget(32768, Some(8193)), Err(Error::BadZonosFrames));
    }

    /// Upstream: `zonos_host.zig` "plan: every frame budget a load admits is one the codec opens with, its pass no longer than the budget".
    #[test]
    fn plan_every_frame_budget_a_load_admits_is_one_the_codec_opens_with_its_pass_no_longer_than_the_budget() {
        for n in [12u32, 16, 31, 32] {
            let p = plan(Options { max_frames: Some(n), ..Options::default() }).unwrap();
            assert_eq!(p.frames, n);
            p.codec.validate().unwrap();
            assert_eq!(p.codec.max_frames, n as usize);
            assert_eq!(p.codec.pass_frames, (n as usize).min(32));
            assert_eq!(p.need, need(4096, n));
        }
        assert_eq!(plan(Options { max_frames: Some(11), ..Options::default() }), Err(Error::BadZonosFrames));
        let d = plan(Options::default()).unwrap();
        assert_eq!(d.codec.pass_frames, 32);
        assert_eq!(d.need, 3_828_406_528);
    }

    /// Upstream: `zonos_host.zig` "chunkFrames: a streamed reply's chunks double to a second".
    #[test]
    fn chunk_frames_a_streamed_replys_chunks_double_to_a_second() {
        let mut spoken = 0usize;
        for want in [1usize, 2, 4, 8, 15, 15] {
            assert_eq!(chunk_frames(spoken), want);
            spoken += want;
        }
    }

    /// Upstream: `zonos_host.zig` "Layout: the condition rows sit before the text and the silence rows after it".
    #[test]
    fn layout_the_condition_rows_sit_before_the_text_and_the_silence_rows_after_it() {
        let p = build(&[9, 8], Speaker::Embedding, [1; CODEBOOKS], 3).unwrap();
        let l = Layout::of(&p.rows).unwrap();
        assert_eq!(l.condition_row, p.condition_row);
        assert_eq!(l.prefill, 3);
        assert_eq!(Layout::of(&p.rows[..3]), Err(LayoutError::BadPromptLayout));
        // silence rows carry the text pad id; conditions sit before BOS
        assert_eq!(p.rows[p.rows.len() - 1][CODEBOOKS], 8196, "text pad {}", AUDIO_PAD_ID);
        assert_eq!(CONDITIONS, 3);
        assert_eq!(FRAME_WIDTH, 11);
    }
}
