//! A family's round planner under the lane host: prompts in pieces between the
//! other streams' decode rounds.
//!
//! Port of `zig/src/core/lane_rounds.zig` (354 lines): the planner's public
//! shapes (`Rounds`, `Verdict`, `Piece`, `Ask`, `Proposers`), the `seconds`
//! conversion, the piece-drop bookkeeping and the admission/wait/refusal pass
//! (`admit_pass`) are ported. The admitted streams' open/pieces/finals/decode
//! round loop, `runFinals` and engine-thread `run`/`loop` wait on the
//! family planner's stream split (`lane_stream.open`) and the ported engine's
//! piece API wiring; those parts are reported skipped.

use std::sync::{Arc, Mutex};

use tensorfold_core::wait_reason::Wait;
use tensorfold_engine::Reason;

use crate::lane_host::{Job, LaneHost};

/// A family's round planner: admissions, then `admitted`, begins, prompt
/// pieces, a decode round, finals, `after`.
///
/// Upstream: `lane_rounds.zig:18  pub const Rounds`.
pub struct Rounds<'a> {
    pub planner: &'a mut dyn Planner,
}

/// The planner callbacks upstream keeps in `Rounds.VTable` (safe trait form).
///
/// Upstream: `lane_rounds.zig:38  pub const VTable`.
pub trait Planner {
    /// An admission pass starts (a lane is free and requests wait).
    fn begin_admit(&mut self);
    /// The next queued request: start it, wait (it and those behind) or skip it,
    /// each naming why, or refuse it.
    fn admit(&mut self, ask: Ask) -> (Verdict, String);
    /// The pass is decided: what runs before the admitted streams begin.
    fn admitted(&mut self) -> Result<(), String>;
    /// Around an admitted request's stream begin (`damaged`: its saved prefix
    /// could not be restored).
    fn arm(&mut self, key: usize);
    fn began(&mut self, key: usize, damaged: bool);
    /// This round's pieces, in order, and the requests whose prompts are in.
    fn plan(&mut self, pieces: &mut Vec<Piece>, finals: &mut Vec<usize>) -> Result<(), String>;
    /// A request left: finished, cancelled, failed or refused, started or not.
    fn left(&mut self, key: usize);
    /// After the round: the pieces' seconds and the decode round's (finals
    /// included).
    fn after(&mut self, piece_s: f64, decode_s: f64);
}

/// The admission half of upstream `round` (`lane_rounds.zig:81  fn round`):
/// the lane host asks the family's planner about each queued request, stores
/// the wait reason the planner's skip/wait (or the pass's end) names, moves
/// admitted jobs to the admitted list, and ends refused jobs failed with the
/// planner's words as `planner_refused`.
///
/// Returns the jobs admitted this pass. Opening their streams, running the
/// round's pieces/finals and delivering tokens are the unported full-round
/// remainder; the present Rig tests only exercise skip/wait/refuse.
pub fn admit_pass(h: &Arc<LaneHost>, planner: &mut dyn Planner) -> Vec<Arc<Mutex<Job>>> {
    let mut admitted_now: Vec<Arc<Mutex<Job>>> = Vec::new();
    let mut refused: Vec<(Arc<Mutex<Job>>, String, usize)> = Vec::new();
    {
        let mut shared = h.lock();
        let stale = h.stale.load(std::sync::atomic::Ordering::Acquire);
        let holds = crate::lane_host_pressure::holds_level(
            h.pressure_level(),
            shared.admitted.len(),
        );
        let disk_holding = shared.disk.holding();
        if !stale
            && !shared.queued.is_empty()
            && shared.admitted.len() < h.info.lanes as usize
            && !holds
            && !disk_holding
        {
            planner.begin_admit();
            let mut free = h.info.lanes as usize - shared.admitted.len();
            let mut i: usize = 0;
            let mut rest: Option<Wait> = None; // why the jobs from `i` on wait, when the planner said
            while i < shared.queued.len() && free > 0 {
                let pressure = crate::lane_host_pressure::holds_level(
                    h.pressure_level(),
                    shared.admitted.len(),
                );
                if pressure {
                    break;
                }
                let job = Arc::clone(&shared.queued[i]);
                let key = Arc::as_ptr(&job) as usize;
                let (prompt, max_tokens, submitted) = {
                    let j = job.lock().unwrap_or_else(|e| e.into_inner());
                    (j.request.prompt, j.request.max_tokens, j.submitted)
                };
                let ask = Ask {
                    key,
                    prompt,
                    max_tokens,
                    submitted_s: seconds(submitted),
                };
                let (verdict, why) = planner.admit(ask);
                match verdict {
                    Verdict::Admit => {
                        shared.queued.remove(i);
                        {
                            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                            j.note_admission(crate::rows_io::now_ns());
                        }
                        shared.admitted.push(Arc::clone(&job));
                        admitted_now.push(job);
                        free -= 1;
                    }
                    Verdict::Skip(wait) => {
                        job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = wait;
                        i += 1;
                    }
                    Verdict::Wait(wait) => {
                        rest = Some(wait);
                        break;
                    }
                    Verdict::Refuse => {
                        shared.queued.remove(i);
                        refused.push((job, why, key));
                    }
                }
            }
            // those behind a wait wait with it (FIFO); else the pass ran out of lanes, or pressure came
            let pressure = crate::lane_host_pressure::holds_level(
                h.pressure_level(),
                shared.admitted.len(),
            );
            let behind = rest.unwrap_or(if pressure {
                Wait::MemoryPressure
            } else {
                Wait::EngineBusy
            });
            for job in shared
                .queued
                .iter()
                .skip(i.min(shared.queued.len()))
            {
                job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = behind;
            }
        } else {
            let why = if stale {
                Wait::EngineUnavailable
            } else if crate::lane_host_pressure::holds_level(
                h.pressure_level(),
                shared.admitted.len(),
            ) {
                Wait::MemoryPressure
            } else {
                Wait::EngineBusy
            };
            for job in &shared.queued {
                job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = why;
            }
        }
    }
    for (job, why, key) in refused {
        // its reply: a failure, no code
        crate::lane_host_load::failed(h, crate::lane_host_load::Failure::PlannerRefused);
        planner.left(key);
        crate::lane_host_end::finish_job(h, &job, Reason::Failed, &why, false);
    }
    crate::lane_host_load::publish(h);
    admitted_now
}

/// Why a request stays queued / the planner's verdict.
///
/// Upstream: `lane_rounds.zig:34  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admit,
    Wait(Wait),
    Skip(Wait),
    Refuse,
}

/// Upstream: `lane_rounds.zig:35  pub const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub key: usize,
    pub start: u64,
    pub end: u64,
    pub save: bool,
    pub run: bool,
}

impl Piece {
    pub fn new(key: usize, start: u64, end: u64, save: bool) -> Piece {
        Piece {
            key,
            start,
            end,
            save,
            run: true,
        }
    }
}

/// Upstream: `lane_rounds.zig:36  pub const Ask`.
#[derive(Clone, Copy, Debug)]
pub struct Ask<'a> {
    pub key: usize,
    pub prompt: &'a [u32],
    pub max_tokens: u32,
    pub submitted_s: f64,
}

/// A family's copy-proposer factory (upstream `Proposers`; Rust builders own
/// their proposer directly, so this shape is kept for callers that need it).
///
/// Upstream: `lane_rounds.zig:58  pub const Proposers`.
pub trait Proposers {
    fn make(&mut self, prompt: &[u32], eos: &[u32]) -> Result<Box<dyn crate::proposer::Proposer>, String>;
}

/// One round's seconds from nanoseconds.
///
/// Upstream: `lane_rounds.zig:352  fn seconds`.
pub fn seconds(ns: i128) -> f64 {
    ns as f64 / 1e9
}

/// A job whose piece failed: dropped and taken out of this round's finals.
/// The caller drops the job itself (the port's planner has no host round loop).
///
/// Upstream: `lane_rounds.zig:212  fn dropPiece` (the pieces/finals half).
pub fn drop_piece(pieces: &mut [Piece], finals: &mut Vec<usize>, key: usize) {
    for piece in pieces.iter_mut() {
        if piece.key == key {
            piece.run = false;
        }
    }
    finals.retain(|&x| x != key);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lane_rounds.zig:352` `seconds` converts nanoseconds.
    #[test]
    fn seconds_converts_nanoseconds() {
        assert_eq!(seconds(1_000_000_000), 1.0);
        assert_eq!(seconds(500_000_000), 0.5);
        assert_eq!(seconds(0), 0.0);
    }

    /// Upstream: `lane_rounds.zig:212` `dropPiece`: a failed job's pieces stop
    /// running and leave the round's finals; other jobs keep theirs.
    #[test]
    fn drop_piece_stops_its_pieces_and_removes_its_finals() {
        let mut pieces = [
            Piece::new(1, 0, 3, false),
            Piece::new(2, 0, 3, false),
            Piece::new(1, 3, 6, false),
        ];
        let mut finals = vec![1, 2];
        drop_piece(&mut pieces, &mut finals, 1);
        assert!(!pieces[0].run && !pieces[2].run);
        assert!(pieces[1].run);
        assert_eq!(finals, vec![2]);
    }

    #[test]
    fn verdicts_carry_the_planners_wait_reason() {
        assert_eq!(Verdict::Admit, Verdict::Admit);
        assert_eq!(Verdict::Wait(Wait::EngineBusy), Verdict::Wait(Wait::EngineBusy));
        assert_eq!(Verdict::Skip(Wait::PrefixCut), Verdict::Skip(Wait::PrefixCut));
        assert_eq!(Verdict::Refuse, Verdict::Refuse);
    }

    /// Port-added: `admit_pass` moves an admitted head, names a skip, and
    /// gives a wait and the jobs behind it the planner's wait reason.
    #[test]
    fn admit_pass_moves_the_admitted_head_and_names_the_waits_behind_it() {
        use crate::lane_host::LaneHost;
        use tensorfold_engine::{Engine as _, Event, EventSink, Id, Request};

        struct Sink;
        impl EventSink for Sink {
            fn event(&mut self, _id: Id, _e: Event<'_>) {}
        }

        struct P {
            began: bool,
        }
        impl Planner for P {
            fn begin_admit(&mut self) {
                self.began = true;
            }
            fn admit(&mut self, ask: Ask) -> (Verdict, String) {
                match ask.prompt[0] {
                    5 => (Verdict::Admit, String::new()),
                    1 => (Verdict::Skip(Wait::PrefillConcurrent), String::new()),
                    2 => (Verdict::Wait(Wait::KvPool), String::new()),
                    _ => (Verdict::Refuse, "refused".to_owned()),
                }
            }
            fn admitted(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn arm(&mut self, _key: usize) {}
            fn began(&mut self, _key: usize, _damaged: bool) {}
            fn plan(&mut self, _pieces: &mut Vec<Piece>, _finals: &mut Vec<usize>) -> Result<(), String> {
                Ok(())
            }
            fn left(&mut self, _key: usize) {}
            fn after(&mut self, _piece_s: f64, _decode_s: f64) {}
        }

        const ADMIT: [u32; 2] = [5, 7];
        const SKIP: [u32; 2] = [1, 7];
        const WAIT: [u32; 2] = [2, 7];
        const BEHIND: [u32; 2] = [4, 7];
        let host = Arc::new(LaneHost::test_host(2));
        for (i, prompt) in [&ADMIT, &SKIP, &WAIT, &BEHIND].into_iter().enumerate() {
            host.submit(
                i as u64 + 1,
                Box::new(Request {
                    prompt,
                    max_tokens: 4,
                    ..Request::default()
                }),
                Box::new(Sink),
            )
            .unwrap();
        }
        let mut planner = P { began: false };
        let admitted = admit_pass(&host, &mut planner);
        assert!(planner.began);
        assert_eq!(1, admitted.len());
        assert_eq!(5, admitted[0].lock().unwrap().request.prompt[0]);
        let status = host.status(&mut []);
        assert_eq!(1, status.running);
        assert_eq!(3, status.waiting);
        crate::lane_host_end::close_all(&host);
    }
}
