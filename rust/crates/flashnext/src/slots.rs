//! Sized shared sessions (FLASHNEXT_SLOT_CONTEXTS): the list, which session a
//! stream takes, and when it must grow.
//!
//! Port of `zig/src/families/flashnext/slots.zig` (168 lines). The paused
//! streams are owned values here; Zig's pointer list and `anytype` mover are a
//! `Vec<Stream>` and the safe [`Mover`] trait.

use crate::replay::MAXR;
use tensorfold_lanes::{Reason, Stream};

/// Rows a window past a stream's last committed token can take.
pub const WINDOW: usize = MAXR + 1;

/// Why the session list was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSlotContexts,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadSlotContexts")
    }
}

impl std::error::Error for Error {}

/// Parses up to `most` extra sessions; CONTEXTxN repeats a size, each capped at
/// capacity.
///
/// Upstream: `slots.zig:10  pub fn parse`.
///
/// # Errors
/// [`Error::BadSlotContexts`] for an empty, malformed, overflowing, too-small
/// or too-numerous list.
pub fn parse(
    text: &str,
    capacity: usize,
    margin: usize,
    most: usize,
) -> Result<Vec<usize>, Error> {
    let mut caps = Vec::new();
    for entry in text.split(',') {
        let e = entry.trim_matches([' ', '\t']);
        let (tokens_text, count_text) = match e.find('x') {
            Some(i) => (&e[..i], Some(&e[i + 1..])),
            None => (e, None),
        };
        let tokens: usize = tokens_text.parse().map_err(|_| Error::BadSlotContexts)?;
        let n: usize = match count_text {
            Some(t) => t.parse().map_err(|_| Error::BadSlotContexts)?,
            None => 1,
        };
        if tokens < 1024 || n == 0 || n > most.saturating_sub(caps.len()) {
            return Err(Error::BadSlotContexts);
        }
        let rows = tokens.checked_add(margin).ok_or(Error::BadSlotContexts)?;
        caps.extend(std::iter::repeat_n(capacity.min(rows), n));
    }
    if caps.is_empty() {
        return Err(Error::BadSlotContexts);
    }
    Ok(caps)
}

/// Chooses first-free when unsized, else the smallest free session holding the
/// prompt and grow tokens.
///
/// Upstream: `slots.zig:29  pub fn pick`.
#[must_use]
pub fn pick(
    caps: &[usize],
    used: &[bool],
    sized: bool,
    prompt: usize,
    max_new: usize,
    grow: usize,
) -> Option<usize> {
    let need = prompt + max_new.min(grow) + WINDOW;
    let mut best: Option<usize> = None;
    for (j, (&c, &u)) in caps.iter().zip(used).enumerate() {
        if u {
            continue;
        }
        if !sized {
            return Some(j);
        }
        if c >= need && best.is_none_or(|b| c < caps[b]) {
            best = Some(j);
        }
    }
    best
}

/// What a stream needs from its session before a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Room {
    Ok,
    Move,
    Pause,
    Full,
}

/// Checks the next window and reply end against this session, the largest
/// session and free larger slots.
///
/// Upstream: `slots.zig:45  pub fn room`.
#[must_use]
pub fn room(cap: usize, pos: usize, rows: usize, end: usize, most: usize, larger: bool) -> Room {
    if end <= cap {
        return Room::Ok; // the reply ends inside this session: it never grows
    }
    if end > most {
        return Room::Full; // no session holds it: never wait for one
    }
    if pos + rows + 2 * WINDOW <= cap {
        return Room::Ok; // the next round fits after this one
    }
    if larger {
        return Room::Move;
    }
    if pos + rows + WINDOW <= cap {
        return Room::Pause; // this round fits; then wait for a larger session to free
    }
    Room::Full
}

/// Ends a paused stream whose move failed, with an error the host reports as a
/// failed request.
///
/// Upstream: `slots.zig:58  pub fn endPaused`.
pub fn end_paused(stream: &mut Stream<'_>) {
    stream.paused = false;
    stream.finished = true;
    stream.reason = Reason::Error;
    stream.problem = "the reply outgrew its session and could not move to a larger one";
}

/// The move failure the scheduler distinguishes: `LaneMemory` keeps waiting;
/// any other failure ends the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveError {
    LaneMemory,
    GpuFailed,
}

/// The host's move/failed callbacks for [`resume_paused`] (upstream's
/// `anytype` context).
pub trait Mover {
    fn move_out(&mut self, stream: &mut Stream<'_>) -> Result<(), MoveError>;
    fn failed(&mut self, stream: &mut Stream<'_>, err: MoveError);
}

/// Resumes oldest first; LaneMemory waits, other moveOut errors call failed.
///
/// Upstream: `slots.zig:66  pub fn resumePaused`.
pub fn resume_paused<M: Mover>(paused: &mut Vec<Stream<'_>>, ctx: &mut M) {
    let mut k: usize = 0;
    while k < paused.len() {
        match ctx.move_out(&mut paused[k]) {
            Ok(()) => {
                paused[k].paused = false;
                paused.remove(k);
            }
            Err(MoveError::LaneMemory) => {
                k += 1;
            }
            Err(err) => {
                ctx.failed(&mut paused[k], err);
                paused.remove(k);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::Spec;

    /// Mirrors slots.zig:79.
    #[test]
    fn the_list_parses_counts_and_repeats_caps_each_at_the_window_and_refuses_overflow_and_too_many_sessions()
     {
        let caps = parse("131072, 4096x2", 65536, 32, 15).unwrap();
        assert_eq!(&[65536, 4128, 4128], caps.as_slice());
        for bad in [
            "",
            "512",
            "4096x0",
            "4096xa",
            "18446744073709551615",
            "4096x16",
            "4096x8,4096x8",
            "1024x18446744073709551615",
        ] {
            assert_eq!(parse(bad, 65536, 32, 15), Err(Error::BadSlotContexts));
        }
        let most = parse("4096x15", 65536, 32, 15).unwrap();
        assert_eq!(15, most.len());
    }

    /// Mirrors slots.zig:91.
    #[test]
    fn unsized_sessions_go_first_free_as_before_sized_sessions_sized_take_the_smallest_that_holds_the_first_grow()
     {
        let caps = [262144usize, 65536, 16384];
        let free = [false, false, false];
        assert_eq!(Some(0), pick(&caps, &free, false, 1000, 4000, 8192));
        assert_eq!(Some(2), pick(&caps, &free, true, 1000, 4000, 8192));
        assert_eq!(Some(1), pick(&caps, &free, true, 10_000, 100_000, 8192));
        let busy = [true, false, false];
        assert_eq!(Some(1), pick(&caps, &busy, false, 1000, 4000, 8192));
        assert_eq!(Some(1), pick(&caps, &busy, false, 1000, 100_000, 8192)); // unsized: first free, its fit checked by the caller
        let all = [true, true, true];
        assert_eq!(None, pick(&caps, &all, false, 1000, 4000, 8192));
        assert_eq!(None, pick(&caps, &busy, true, 100_000, 300_000, 8192)); // sized: busy is the only one that holds it
    }

    /// Rounds of `rows`-row windows landing `landed` tokens each to the reply's
    /// end: the first room that is not ok.
    #[allow(clippy::too_many_arguments)]
    fn run(
        cap: usize,
        pos0: usize,
        rows: usize,
        landed: usize,
        prompt: usize,
        max_new: usize,
        most: usize,
        larger: bool,
    ) -> Room {
        let end = prompt + max_new + WINDOW;
        let mut pos = pos0;
        while pos < prompt + max_new {
            let r = room(cap, pos, rows, end, most, larger);
            if r != Room::Ok {
                return r;
            }
            if pos + rows > cap {
                return Room::Full; // a round the session cannot take
            }
            pos += landed;
        }
        Room::Ok
    }

    /// Mirrors slots.zig:117.
    #[test]
    fn near_the_windows_end_with_drafts_rejected_a_stream_in_a_session_that_holds_its_reply_never_pauses()
    {
        // the largest session, reply ending at its last rows: every window offers MAXR rows and one lands
        let cap = 1024 + 4096 + WINDOW;
        assert_eq!(
            Room::Ok,
            run(cap, 1024, MAXR, 1, 1024, 4096, cap, false)
        );
        assert_eq!(
            Room::Ok,
            run(cap, 1024, MAXR, MAXR, 1024, 4096, cap, false)
        );
    }

    /// Mirrors slots.zig:124.
    #[test]
    fn a_stream_that_outgrows_its_session_moves_while_a_larger_one_is_free_else_pauses_on_a_round_that_still_fits()
     {
        let small = 4096;
        let big = 1024 + 8192 + WINDOW;
        assert_eq!(
            Room::Move,
            run(small, 1024, MAXR, 1, 1024, 8192, big, true)
        );
        assert_eq!(
            Room::Pause,
            run(small, 1024, MAXR, 1, 1024, 8192, big, false)
        );
        assert_eq!(
            Room::Pause,
            run(small, 1024, MAXR, MAXR, 1024, 8192, big, false)
        );
        assert_eq!(
            Room::Full,
            room(small, 1024, MAXR, 1024 + 8192 + WINDOW, small, false)
        ); // no larger session
    }

    /// Mirrors slots.zig:133.
    #[test]
    fn the_last_larger_session_frees_and_a_paused_streams_move_fails_it_ends_with_an_error_lane_memory_keeps_waiting()
     {
        let pa = [1u32];
        let pb = [1u32];
        let pc = [1u32];
        let mut a = Stream::init(Spec::new("a", &pa, 8));
        let mut b = Stream::init(Spec::new("b", &pb, 8));
        let mut c = Stream::init(Spec::new("c", &pc, 8));
        a.paused = true;
        b.paused = true;
        c.paused = true;
        let mut paused = vec![a, b, c];

        struct MoverImpl {
            ended: Option<MoveError>,
        }
        impl Mover for MoverImpl {
            fn move_out(&mut self, s: &mut Stream<'_>) -> Result<(), MoveError> {
                if s.id == "a" {
                    return Err(MoveError::GpuFailed);
                }
                if s.id == "b" {
                    return Err(MoveError::LaneMemory);
                }
                Ok(())
            }
            fn failed(&mut self, s: &mut Stream<'_>, err: MoveError) {
                self.ended = Some(err);
                end_paused(s);
            }
        }
        let mut mover = MoverImpl { ended: None };
        resume_paused(&mut paused, &mut mover);
        assert_eq!(Some(MoveError::GpuFailed), mover.ended);
        assert_eq!(1, paused.len());
        assert_eq!("b", paused[0].id);
        assert!(paused[0].paused && !paused[0].finished);

        // a's state was ended by the failed callback before it was removed
        let mut a = Stream::init(Spec::new("a", &pa, 8));
        end_paused(&mut a);
        assert!(a.finished && !a.paused && a.reason == Reason::Error && !a.problem.is_empty());
    }
}
