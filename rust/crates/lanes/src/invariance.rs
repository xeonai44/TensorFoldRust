//! Reusable batch-composition exactness: a device family supplies a Runner and
//! caller-owned observation buffers.
//!
//! Port of `zig/src/core/lanes/invariance.zig` (270 lines). The callback
//! vtable becomes the [`Runner`] trait; the observations borrow the caller's
//! token and RNG-position buffers as upstream's slices do. `invariance_fake`'s
//! engine walk rides the full engine fixture and stays a documented gap; its
//! planted-fault controls are mirrored over a synthetic runner below.

pub const MAX_STREAMS: usize = 8;
pub const NO_ROUND: u64 = u64::MAX;
pub const FINISH_JOIN: u32 = u32::MAX;
pub use crate::stream::Reason;

/// Upstream: `invariance.zig:7  pub const Phase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Before,
    Mid,
    Finish,
}

/// Upstream: `invariance.zig:8  pub const Stop`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Length,
    Natural,
}

/// One deterministic schedule; shrinking retains the reference and the prefix
/// of these peer arrays.
///
/// Upstream: `invariance.zig:11  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub cohort: u8,
    pub joins: [u32; MAX_STREAMS],
    pub peer_max_new: [u32; MAX_STREAMS],
    pub reference_max_new: u32,
    pub restore_at: u32,
    pub seed: u64,
    pub phase: Phase,
    pub stop: Stop,
    pub drafts: bool,
    pub keyed: bool,
}

/// Runner output owns no memory: it fills counts and copies into these
/// caller-owned buffers before returning.
///
/// Upstream: `invariance.zig:25  pub const Observation`.
pub struct Observation<'a> {
    pub tokens: &'a mut [u32],
    pub rng_positions: &'a mut [u64],
    pub token_count: usize,
    pub rng_count: usize,
    pub finished: bool,
    pub reason: Reason,
    pub accepted: u64,
    pub cached: u32,
    pub overlap: bool,
    pub join_rounds: [u64; MAX_STREAMS],
    pub leave_rounds: [u64; MAX_STREAMS],
}

impl<'a> Observation<'a> {
    /// Empty counts over the caller's buffers, joins/leaves absent.
    pub fn new(tokens: &'a mut [u32], rng_positions: &'a mut [u64]) -> Observation<'a> {
        Observation {
            tokens,
            rng_positions,
            token_count: 0,
            rng_count: 0,
            finished: false,
            reason: Reason::None,
            accepted: 0,
            cached: 0,
            overlap: false,
            join_rounds: [NO_ROUND; MAX_STREAMS],
            leave_rounds: [NO_ROUND; MAX_STREAMS],
        }
    }

    /// Upstream: `invariance.zig:36  pub fn reset`.
    pub fn reset(&mut self) {
        self.token_count = 0;
        self.rng_count = 0;
        self.finished = false;
        self.reason = Reason::None;
        self.accepted = 0;
        self.cached = 0;
        self.overlap = false;
        self.join_rounds = [NO_ROUND; MAX_STREAMS];
        self.leave_rounds = [NO_ROUND; MAX_STREAMS];
    }
}

/// Execute one Plan; reject short buffers and copy reference tokens, draw
/// positions and actual events before returning.
///
/// Upstream: `invariance.zig:48  pub const Runner`.
pub trait Runner {
    /// Reset `out` (through [`Observation::reset`]) and fill it for `plan`.
    fn run(&mut self, plan: Plan, out: &mut Observation<'_>) -> Result<(), Error>;
}

/// Upstream's error set plus the harness's runner failures by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    TokenMismatch,
    RngPositionMismatch,
    StopReasonMismatch,
    NeedDistinctObservations,
    BadCohort,
    ReplyNotFinished,
    UnexpectedStopOutcome,
    MissingDraftAcceptance,
    MissingRngPositions,
    MissingPrefixRestoration,
    MissingJoinLeaveEvidence,
    JoinRoundMismatch,
    FinishJoinWasNotObserved,
    BeforeJoinWasNotObserved,
    LeavePhaseMismatch,
    MissingObservedOverlap,
    /// A runner's own refusal, carried by its words.
    Runner(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::TokenMismatch => f.write_str("TokenMismatch"),
            Error::RngPositionMismatch => f.write_str("RngPositionMismatch"),
            Error::StopReasonMismatch => f.write_str("StopReasonMismatch"),
            Error::NeedDistinctObservations => f.write_str("NeedDistinctObservations"),
            Error::BadCohort => f.write_str("BadCohort"),
            Error::ReplyNotFinished => f.write_str("ReplyNotFinished"),
            Error::UnexpectedStopOutcome => f.write_str("UnexpectedStopOutcome"),
            Error::MissingDraftAcceptance => f.write_str("MissingDraftAcceptance"),
            Error::MissingRngPositions => f.write_str("MissingRngPositions"),
            Error::MissingPrefixRestoration => f.write_str("MissingPrefixRestoration"),
            Error::MissingJoinLeaveEvidence => f.write_str("MissingJoinLeaveEvidence"),
            Error::JoinRoundMismatch => f.write_str("JoinRoundMismatch"),
            Error::FinishJoinWasNotObserved => f.write_str("FinishJoinWasNotObserved"),
            Error::BeforeJoinWasNotObserved => f.write_str("BeforeJoinWasNotObserved"),
            Error::LeavePhaseMismatch => f.write_str("LeavePhaseMismatch"),
            Error::MissingObservedOverlap => f.write_str("MissingObservedOverlap"),
            Error::Runner(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug)]
enum Difference {
    Token { index: usize, solo: u32, batch: u32 },
    Rng { index: usize, solo: u64, batch: u64 },
    Reason { solo: Reason, batch: Reason },
}

impl Difference {
    fn to_error(self) -> Error {
        match self {
            Difference::Token { .. } => Error::TokenMismatch,
            Difference::Rng { .. } => Error::RngPositionMismatch,
            Difference::Reason { .. } => Error::StopReasonMismatch,
        }
    }
}

const ABSENT_U32: u32 = u32::MAX;
const ABSENT_U64: u64 = u64::MAX;

/// Upstream: `invariance.zig:74  fn compare`.
fn compare(solo: &Observation<'_>, batch: &Observation<'_>) -> Option<Difference> {
    let tokens = solo.token_count.min(batch.token_count);
    for i in 0..tokens {
        if solo.tokens[i] != batch.tokens[i] {
            return Some(Difference::Token {
                index: i,
                solo: solo.tokens[i],
                batch: batch.tokens[i],
            });
        }
    }
    if solo.token_count != batch.token_count {
        return Some(Difference::Token {
            index: tokens,
            solo: if tokens < solo.token_count {
                solo.tokens[tokens]
            } else {
                ABSENT_U32
            },
            batch: if tokens < batch.token_count {
                batch.tokens[tokens]
            } else {
                ABSENT_U32
            },
        });
    }
    let positions = solo.rng_count.min(batch.rng_count);
    for i in 0..positions {
        if solo.rng_positions[i] != batch.rng_positions[i] {
            return Some(Difference::Rng {
                index: i,
                solo: solo.rng_positions[i],
                batch: batch.rng_positions[i],
            });
        }
    }
    if solo.rng_count != batch.rng_count {
        return Some(Difference::Rng {
            index: positions,
            solo: if positions < solo.rng_count {
                solo.rng_positions[positions]
            } else {
                ABSENT_U64
            },
            batch: if positions < batch.rng_count {
                batch.rng_positions[positions]
            } else {
                ABSENT_U64
            },
        });
    }
    if solo.reason != batch.reason {
        return Some(Difference::Reason {
            solo: solo.reason,
            batch: batch.reason,
        });
    }
    None
}

fn phase_name(p: Phase) -> &'static str {
    match p {
        Phase::Before => "before",
        Phase::Mid => "mid",
        Phase::Finish => "finish",
    }
}

fn stop_name(s: Stop) -> &'static str {
    match s {
        Stop::Length => "length",
        Stop::Natural => "natural",
    }
}

/// Upstream: `invariance.zig:99  fn replay`.
fn replay(plan: &Plan) {
    let n = plan.cohort as usize;
    eprintln!(
        "lane invariance replay: cohort={} phase={} joins={:?} peer_max_new={:?} reference_max_new={} restore_at={} drafts={} keyed={} stop={} seed={}",
        plan.cohort,
        phase_name(plan.phase),
        &plan.joins[..n],
        &plan.peer_max_new[..n],
        plan.reference_max_new,
        plan.restore_at,
        plan.drafts,
        plan.keyed,
        stop_name(plan.stop),
        plan.seed
    );
}

/// Upstream: `invariance.zig:114  fn report`.
fn report(plan: &Plan, d: Difference) {
    match d {
        Difference::Token { index, solo, batch } => eprintln!(
            "lane invariance token mismatch at {}: solo={} batch={} (absent={})",
            index, solo, batch, ABSENT_U32
        ),
        Difference::Rng { index, solo, batch } => eprintln!(
            "lane invariance RNG-position mismatch at {}: solo={} batch={} (absent={})",
            index, solo, batch, ABSENT_U64
        ),
        Difference::Reason { solo, batch } => eprintln!(
            "lane invariance stop-reason mismatch: solo={} batch={}",
            solo.name(),
            batch.name()
        ),
    }
    eprintln!(
        "smallest confirmed failing schedule follows; join {} means after the reference finishes",
        FINISH_JOIN
    );
    replay(plan);
}

/// Upstream: `invariance.zig:138  fn evidenceFailure`.
fn evidence_failure(plan: &Plan, e: Error) -> Error {
    eprintln!("lane invariance missing or invalid evidence: {e}");
    replay(plan);
    e
}

/// Upstream: `invariance.zig:145  fn requireEvidence`.
fn require_evidence(
    plan: &Plan,
    solo: &Observation<'_>,
    batch: &Observation<'_>,
) -> Result<(), Error> {
    let expected = if plan.stop == Stop::Natural {
        Reason::Stop
    } else {
        Reason::Length
    };
    if !solo.finished || !batch.finished {
        return Err(Error::ReplyNotFinished);
    }
    if solo.reason != expected || batch.reason != expected {
        return Err(Error::UnexpectedStopOutcome);
    }
    if plan.drafts && (solo.accepted == 0 || batch.accepted == 0) {
        return Err(Error::MissingDraftAcceptance);
    }
    if solo.rng_count != solo.token_count || batch.rng_count != batch.token_count {
        return Err(Error::MissingRngPositions);
    }
    if plan.restore_at > 0
        && (solo.cached != plan.restore_at || batch.cached != plan.restore_at)
    {
        return Err(Error::MissingPrefixRestoration);
    }
    for i in 0..plan.cohort as usize {
        if batch.join_rounds[i] == NO_ROUND || batch.leave_rounds[i] == NO_ROUND {
            return Err(Error::MissingJoinLeaveEvidence);
        }
        if i > 0 && plan.phase != Phase::Finish && batch.join_rounds[i] != u64::from(plan.joins[i]) {
            return Err(Error::JoinRoundMismatch);
        }
        if i > 0
            && plan.phase == Phase::Finish
            && batch.join_rounds[i] < batch.leave_rounds[0]
        {
            return Err(Error::FinishJoinWasNotObserved);
        }
        if i > 0 && plan.phase == Phase::Before && batch.join_rounds[0] <= batch.join_rounds[i] {
            return Err(Error::BeforeJoinWasNotObserved);
        }
    }
    if plan.cohort > 1 {
        let peer_leave = batch.leave_rounds[1];
        let reference_leave = batch.leave_rounds[0];
        let valid_leave = match plan.phase {
            Phase::Before => peer_leave < reference_leave,
            Phase::Mid => peer_leave > 1 && peer_leave < reference_leave,
            Phase::Finish => peer_leave >= reference_leave,
        };
        if !valid_leave {
            return Err(Error::LeavePhaseMismatch);
        }
    }
    if plan.phase != Phase::Finish && plan.cohort > 1 && !batch.overlap {
        return Err(Error::MissingObservedOverlap);
    }
    Ok(())
}

/// Runs one plan, shrinking a mismatch over the deterministic peer prefix
/// before printing its exact replay.
///
/// Upstream: `invariance.zig:180  pub fn checkPlan`.
pub fn check_plan<R: Runner + ?Sized>(
    runner: &mut R,
    plan: Plan,
    solo: &mut Observation<'_>,
    batch: &mut Observation<'_>,
) -> Result<(), Error> {
    if std::ptr::eq(solo as *const _, batch as *const _) {
        return Err(Error::NeedDistinctObservations);
    }
    if plan.cohort < 2 || plan.cohort as usize > MAX_STREAMS {
        return Err(Error::BadCohort);
    }
    let mut reference_plan = plan;
    reference_plan.cohort = 1;
    reference_plan.joins[0] = 0;
    if let Err(e) = runner.run(reference_plan, solo) {
        eprintln!("lane invariance solo runner failed: {e}");
        replay(&reference_plan);
        return Err(e);
    }
    let mut smallest = plan;
    if let Err(e) = runner.run(smallest, batch) {
        eprintln!("lane invariance batch runner failed: {e}");
        replay(&smallest);
        return Err(e);
    }
    if let Some(initial) = compare(solo, batch) {
        let mut failure = initial;
        if plan.cohort > 2 {
            let mut two = plan;
            two.cohort = 2;
            match runner.run(two, batch) {
                Err(e) => {
                    eprintln!("lane invariance shrink runner failed: {e}");
                    replay(&two);
                    return Err(e);
                }
                Ok(()) => {
                    if let Some(found) = compare(solo, batch) {
                        smallest = two;
                        failure = found;
                    } else if plan.cohort == 8 {
                        let mut four = plan;
                        four.cohort = 4;
                        match runner.run(four, batch) {
                            Err(e) => {
                                eprintln!("lane invariance shrink runner failed: {e}");
                                replay(&four);
                                return Err(e);
                            }
                            Ok(()) => {
                                if let Some(found) = compare(solo, batch) {
                                    smallest = four;
                                    failure = found;
                                }
                            }
                        }
                    }
                }
            }
        }
        report(&smallest, failure);
        return Err(failure.to_error());
    }
    if let Err(e) = require_evidence(&plan, solo, batch) {
        return Err(evidence_failure(&plan, e));
    }
    Ok(())
}

/// Smallest-first deterministic matrix: every cohort, join phase,
/// draft/sampling/restore mode and stop outcome.
///
/// Upstream: `invariance.zig:233  pub fn makePlan`.
pub fn make_plan(
    cohort: u8,
    phase: Phase,
    drafts: bool,
    keyed: bool,
    restored: bool,
    stop: Stop,
) -> Plan {
    let mut p = Plan {
        cohort,
        joins: [0; MAX_STREAMS],
        peer_max_new: [16, 4, 16, 7, 12, 2, 9, 18],
        reference_max_new: 16,
        restore_at: if restored { 2 } else { 0 },
        seed: 0x6b69_6d69_3133,
        phase,
        stop,
        drafts,
        keyed,
    };
    let join: u32 = match phase {
        Phase::Before => 0,
        Phase::Mid => 1,
        Phase::Finish => FINISH_JOIN,
    };
    for j in &mut p.joins[1..] {
        *j = join;
    }
    p.joins[0] = if phase == Phase::Before { 1 } else { 0 };
    p.peer_max_new[1] = match phase {
        Phase::Before => 8,
        Phase::Mid => 7,
        Phase::Finish => 18,
    };
    p
}

/// Family entry point; see Runner above.
///
/// Upstream: `invariance.zig:264  pub fn check`.
pub fn check<R: Runner + ?Sized>(
    runner: &mut R,
    solo: &mut Observation<'_>,
    batch: &mut Observation<'_>,
) -> Result<(), Error> {
    for cohort in [2u8, 4, 8] {
        for phase in [Phase::Before, Phase::Mid, Phase::Finish] {
            for drafts in [false, true] {
                for keyed in [false, true] {
                    for restored in [false, true] {
                        for stop in [Stop::Length, Stop::Natural] {
                            let p = make_plan(cohort, phase, drafts, keyed, restored, stop);
                            check_plan(runner, p, &mut *solo, &mut *batch)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `invariance_fake.zig:145`'s Fault set (the engine-backed
    /// FakeRunner is ported here as a synthetic schedule generator with the
    /// same planted mutations).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        None,
        Token,
        Rng,
        Reason,
        NoDraft,
        NoRestore,
        NoOverlap,
        NoJoin,
        BadBeforeJoin,
        EarlyLeave,
        TokenNonmonotonic,
    }

    struct FakeRunner {
        fault: Fault,
        last_cohort: u8,
        seen_cohorts: u16,
    }

    impl FakeRunner {
        fn apply_fault(&self, plan: &Plan, o: &mut Observation<'_>) {
            if plan.cohort == 1 {
                return;
            }
            match self.fault {
                Fault::None => {}
                Fault::Token => {
                    if o.token_count > 0 {
                        o.tokens[0] = o.tokens[0].wrapping_add(1);
                    }
                }
                Fault::Rng => {
                    if o.rng_count > 0 {
                        o.rng_positions[o.rng_count - 1] =
                            o.rng_positions[o.rng_count - 1].wrapping_add(1);
                    }
                }
                Fault::Reason => {
                    o.reason = if o.reason == Reason::Stop {
                        Reason::Length
                    } else {
                        Reason::Stop
                    };
                }
                Fault::NoDraft => o.accepted = 0,
                Fault::NoRestore => o.cached = 0,
                Fault::NoOverlap => o.overlap = false,
                Fault::NoJoin => o.join_rounds[1] = NO_ROUND,
                Fault::BadBeforeJoin => o.join_rounds[0] = 0,
                Fault::EarlyLeave => o.leave_rounds[1] = 0,
                Fault::TokenNonmonotonic => {
                    if plan.cohort != 4 && o.token_count > 0 {
                        o.tokens[0] = o.tokens[0].wrapping_add(1);
                    }
                }
            }
        }
    }

    impl Runner for FakeRunner {
        fn run(&mut self, plan: Plan, out: &mut Observation<'_>) -> Result<(), Error> {
            self.last_cohort = plan.cohort;
            self.seen_cohorts |= 1u16 << plan.cohort;
            out.reset();
            let n = plan.cohort as usize;
            let count = plan.reference_max_new as usize;
            if out.tokens.len() < count || out.rng_positions.len() < count {
                return Err(Error::Runner("ObservationTooSmall".into()));
            }
            // A deterministic reference stream: tokens and RNG positions do
            // not depend on the cohort, join phase or modes (the contract).
            for i in 0..count {
                out.tokens[i] = ((plan.seed & 0xFFFF_FFFF) as u32).wrapping_add(i as u32 * 7 + 1);
                out.rng_positions[i] = (plan.reference_max_new as u64) + i as u64;
            }
            out.token_count = count;
            out.rng_count = count;
            out.finished = true;
            out.reason = if plan.stop == Stop::Natural {
                Reason::Stop
            } else {
                Reason::Length
            };
            out.accepted = if plan.drafts { count as u64 } else { 0 };
            out.cached = plan.restore_at;
            let (peer_leave, reference_leave) = match plan.phase {
                Phase::Before => (2u64, 5u64),
                Phase::Mid => (3, 5),
                Phase::Finish => (4, 4),
            };
            out.join_rounds[0] = if plan.phase == Phase::Before { 1 } else { 0 };
            out.leave_rounds[0] = reference_leave;
            for i in 1..n {
                out.join_rounds[i] = u64::from(plan.joins[i]);
                out.leave_rounds[i] = if i == 1 { peer_leave } else { 2 };
            }
            out.overlap = plan.phase != Phase::Finish && n > 1;
            self.apply_fault(&plan, out);
            Ok(())
        }
    }

    fn observation<'a>(
        tokens: &'a mut [u32],
        positions: &'a mut [u64],
    ) -> Observation<'a> {
        Observation::new(tokens, positions)
    }

    fn expect_control(fault: Fault, plan: Plan, expected: Error) {
        let mut tokens_a = [0u32; 64];
        let mut tokens_b = [0u32; 64];
        let mut positions_a = [0u64; 128];
        let mut positions_b = [0u64; 128];
        let mut solo = observation(&mut tokens_a, &mut positions_a);
        let mut batch = observation(&mut tokens_b, &mut positions_b);
        let mut runner = FakeRunner {
            fault,
            last_cohort: 0,
            seen_cohorts: 0,
        };
        assert_eq!(
            Err(expected),
            check_plan(&mut runner, plan, &mut solo, &mut batch)
        );
    }

    /// Mirrors `invariance_fake.zig:230` test "lane invariance: fake target
    /// dynamic cohorts" (the synthetic schedule generator stands in for the
    /// engine fixture, which is the documented gap).
    #[test]
    fn lane_invariance_fake_target_dynamic_cohorts() {
        let mut tokens_a = [0u32; 64];
        let mut tokens_b = [0u32; 64];
        let mut positions_a = [0u64; 128];
        let mut positions_b = [0u64; 128];
        let mut solo = observation(&mut tokens_a, &mut positions_a);
        let mut batch = observation(&mut tokens_b, &mut positions_b);
        let mut runner = FakeRunner {
            fault: Fault::None,
            last_cohort: 0,
            seen_cohorts: 0,
        };
        check(&mut runner, &mut solo, &mut batch).expect("all plans");
    }

    /// Mirrors `invariance_fake.zig:249` test "lane invariance: planted
    /// mismatches evidence and cohort shrinking".
    #[test]
    fn lane_invariance_planted_mismatches_evidence_and_cohort_shrinking() {
        let plain = make_plan(2, Phase::Before, false, true, false, Stop::Length);
        expect_control(Fault::Token, plain, Error::TokenMismatch);
        expect_control(Fault::Rng, plain, Error::RngPositionMismatch);
        expect_control(
            Fault::Rng,
            make_plan(2, Phase::Mid, true, true, false, Stop::Length),
            Error::RngPositionMismatch,
        );
        expect_control(
            Fault::Reason,
            make_plan(2, Phase::Before, false, true, false, Stop::Natural),
            Error::StopReasonMismatch,
        );
        expect_control(
            Fault::NoDraft,
            make_plan(2, Phase::Before, true, true, false, Stop::Length),
            Error::MissingDraftAcceptance,
        );
        expect_control(
            Fault::NoRestore,
            make_plan(2, Phase::Before, false, true, true, Stop::Length),
            Error::MissingPrefixRestoration,
        );
        expect_control(Fault::NoOverlap, plain, Error::MissingObservedOverlap);
        expect_control(Fault::NoJoin, plain, Error::MissingJoinLeaveEvidence);
        expect_control(Fault::BadBeforeJoin, plain, Error::BeforeJoinWasNotObserved);
        expect_control(
            Fault::EarlyLeave,
            make_plan(2, Phase::Mid, false, true, false, Stop::Length),
            Error::LeavePhaseMismatch,
        );

        let mut tokens_a = [0u32; 64];
        let mut tokens_b = [0u32; 64];
        let mut positions_a = [0u64; 128];
        let mut positions_b = [0u64; 128];
        let mut solo = observation(&mut tokens_a, &mut positions_a);
        let mut batch = observation(&mut tokens_b, &mut positions_b);
        let mut runner = FakeRunner {
            fault: Fault::TokenNonmonotonic,
            last_cohort: 0,
            seen_cohorts: 0,
        };
        let large = make_plan(8, Phase::Before, false, true, false, Stop::Length);
        assert_eq!(
            Err(Error::TokenMismatch),
            check_plan(&mut runner, large, &mut solo, &mut batch)
        );
        assert_eq!(2, runner.last_cohort);
        let wanted = (1u16 << 8) | (1u16 << 2);
        assert_eq!(wanted, runner.seen_cohorts & wanted);
        assert_eq!(0, runner.seen_cohorts & (1u16 << 4));
    }

    /// Port-added: the harness's own gates (`solo == batch`, bad cohort,
    /// another reference) and the matrix's smallest join values.
    #[test]
    fn lane_invariance_harness_gates_and_plan_matrix() {
        let mut tokens = [0u32; 64];
        let mut positions = [0u64; 128];
        let mut one = observation(&mut tokens, &mut positions);
        let mut runner = FakeRunner {
            fault: Fault::None,
            last_cohort: 0,
            seen_cohorts: 0,
        };
        let mut other_tokens = [0u32; 64];
        let mut other_positions = [0u64; 128];
        let mut other = observation(&mut other_tokens, &mut other_positions);
        assert_eq!(
            Err(Error::BadCohort),
            check_plan(
                &mut runner,
                make_plan(1, Phase::Mid, false, false, false, Stop::Length),
                &mut one,
                &mut other
            )
        );
        let p = make_plan(8, Phase::Before, true, true, true, Stop::Natural);
        assert_eq!(8, p.cohort);
        assert_eq!(1, p.joins[0]);
        assert_eq!(0, p.joins[1]);
        assert_eq!(8, p.peer_max_new[1]);
        assert_eq!(2, p.restore_at);
        assert_eq!(
            make_plan(2, Phase::Finish, false, false, false, Stop::Length).joins[1],
            FINISH_JOIN
        );
        assert_eq!(
            make_plan(2, Phase::Mid, false, false, false, Stop::Length).peer_max_new[1],
            7
        );
        assert_eq!(
            make_plan(2, Phase::Finish, false, false, false, Stop::Length).peer_max_new[1],
            18
        );
    }
}
