//! Looped Qwen3.8-27B execution order: layers 0-23 once, 24-39 per pass,
//! 40-63 once, one state slot per execution.
//!
//! Port of `zig/src/families/qwen3_5/looped_schedule.zig` (67 lines).

use crate::loop_config;
use crate::loop_schedule as loop_;
use crate::looped_config;

/// Which part of the model a step belongs to.
///
/// Upstream: `looped_schedule.zig:7  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Prelude,
    Core,
    Coda,
}

/// Which `pass_delta` / `rem_delta` row feeds an extra pass's gates
/// (`1 + pass_delta[pass] + rem_delta[rem]`).
///
/// Upstream: `looped_schedule.zig:10  pub const Rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub pass: usize,
    pub rem: usize,
}

/// One step of the looped schedule.
///
/// Upstream: `looped_schedule.zig:13  pub const Step`.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// Physical weights and the state slot (`delta` or `attention` index)
    /// this execution owns.
    pub exec: loop_::Step,
    pub role: Role,
    /// The core pass (0 is plain Qwen); 0 for prelude and coda.
    pub pass: usize,
    /// `core_steps.N`: the cross-pass mixer and pass-gated LoRA that belong
    /// to this core layer, in extra passes only.
    pub core: Option<usize>,
    /// `coda.N`: the coda LoRA on this layer; only when more than one pass
    /// runs.
    pub coda: Option<usize>,
    /// The workspace entry runs before this step: the first core layer of an
    /// extra pass.
    pub entry: bool,
    /// Gate rows for this step's pass; none in pass 0 and outside the core.
    pub rows: Option<Rows>,
}

impl Default for Step {
    fn default() -> Self {
        Step {
            exec: loop_::Step::default(),
            role: Role::Prelude,
            pass: 0,
            core: None,
            coda: None,
            entry: false,
            rows: None,
        }
    }
}

/// The schedule's refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedAdapterLayout,
    BadLoopCount,
    BadLoopConfig,
    ScheduleTooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedAdapterLayout => "UnsupportedAdapterLayout",
            Error::BadLoopCount => "BadLoopCount",
            Error::BadLoopConfig => "BadLoopConfig",
            Error::ScheduleTooLarge => "ScheduleTooLarge",
        })
    }
}

impl std::error::Error for Error {}

impl From<loop_::Error> for Error {
    fn from(e: loop_::Error) -> Self {
        match e {
            loop_::Error::BadLoopConfig => Error::BadLoopConfig,
            loop_::Error::ScheduleTooLarge => Error::ScheduleTooLarge,
            _ => Error::BadLoopConfig,
        }
    }
}

impl From<looped_config::Error> for Error {
    fn from(e: looped_config::Error) -> Self {
        match e {
            looped_config::Error::BadLoopCount => Error::BadLoopCount,
            _ => Error::UnsupportedAdapterLayout,
        }
    }
}

/// The looped schedule.
///
/// Upstream: `looped_schedule.zig:32  pub const Schedule`.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    steps: [Step; loop_::MAX_STEPS],
    len: usize,
    pub passes: usize,
    pub deltas: usize,
    pub attentions: usize,
}

impl Default for Schedule {
    fn default() -> Self {
        Schedule {
            steps: [Step::default(); loop_::MAX_STEPS],
            len: 0,
            passes: 0,
            deltas: 0,
            attentions: 0,
        }
    }
}

impl Schedule {
    /// The schedule's steps.
    ///
    /// Upstream: `looped_schedule.zig:41  pub fn slice`.
    #[must_use]
    pub fn slice(&self) -> &[Step] {
        &self.steps[..self.len]
    }
}

/// The schedule for `passes` loops of the adapter's core; one pass is the
/// plain 64-layer order.
///
/// Upstream: `looped_schedule.zig:47  pub fn build`.
///
/// # Errors
/// [`Error::UnsupportedAdapterLayout`], [`Error::BadLoopCount`],
/// [`Error::BadLoopConfig`] or [`Error::ScheduleTooLarge`].
pub fn build(
    a: looped_config::Adapter,
    linear: &[bool],
    passes: usize,
) -> Result<Schedule, Error> {
    if linear.len() != looped_config::BASE_LAYERS {
        return Err(Error::UnsupportedAdapterLayout);
    }
    let n = looped_config::passes(a, passes)?;
    let cfg = loop_config::Config {
        start: a.core_start,
        end: a.core_end,
        count: n,
        mhc: None,
    };
    let order = loop_::build(linear, Some(cfg))?;
    let mut s = Schedule {
        passes: n,
        deltas: order.deltas,
        attentions: order.attentions,
        ..Schedule::default()
    };
    let core_len = a.core_len();
    for (i, exec) in order.slice().iter().enumerate() {
        let layer = exec.layer;
        let mut step = Step {
            exec: *exec,
            ..Step::default()
        };
        if layer >= a.core_end {
            step.role = Role::Coda;
            if n > 1 && layer - a.core_end < a.coda_lora_layers {
                step.coda = Some(layer - a.core_end);
            }
        } else if layer >= a.core_start {
            step.role = Role::Core;
            step.pass = (i - a.core_start) / core_len;
            if step.pass > 0 {
                step.core = Some(layer - a.core_start);
                step.entry = layer == a.core_start;
                step.rows = Some(Rows {
                    pass: step.pass - 1,
                    rem: n - 1 - step.pass,
                });
            }
        }
        s.steps[s.len] = step;
        s.len += 1;
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADAPTER: looped_config::Adapter = looped_config::Adapter {
        core_start: 24,
        core_end: 40,
        mixer_rank: 128,
        entry_rank: 128,
        lora_rank: 16,
        lora_alpha: 32.0,
        coda_lora_rank: 16,
        coda_lora_layers: 12,
        t_max: 4,
    };

    fn kinds() -> [bool; 64] {
        let mut linear = [true; 64];
        for (i, v) in linear.iter_mut().enumerate() {
            if i % 4 == 3 {
                *v = false;
            }
        }
        linear
    }

    /// Mirrors `looped_schedule_test.zig:26  test "looped schedule: one pass is the plain 64-layer order with no adapter part"`.
    #[test]
    fn one_pass_is_the_plain_64_layer_order_with_no_adapter_part() {
        let linear = kinds();
        let s = build(ADAPTER, &linear, 1).expect("schedule");
        assert_eq!(64, s.slice().len());
        assert_eq!(48, s.deltas);
        assert_eq!(16, s.attentions);
        for (i, step) in s.slice().iter().enumerate() {
            assert_eq!(i, step.exec.layer);
            assert_eq!(0, step.pass);
            assert_eq!(None, step.core);
            assert_eq!(None, step.coda);
            assert!(!step.entry && step.rows.is_none());
            let want = if i < 24 {
                Role::Prelude
            } else if i < 40 {
                Role::Core
            } else {
                Role::Coda
            };
            assert_eq!(want, step.role);
        }
    }

    /// Mirrors `looped_schedule_test.zig:44  test "looped schedule: the logical layer count and state slots follow the loop count"`.
    #[test]
    fn the_logical_layer_count_and_state_slots_follow_the_loop_count() {
        let linear = kinds();
        // 64, 80, 96, 112 executions; the core adds 12 linear and 4 attention
        // slots per extra pass.
        for (n, want) in [64usize, 80, 96, 112].into_iter().enumerate().map(|(i, w)| (i + 1, w)) {
            let s = build(ADAPTER, &linear, n).expect("schedule");
            assert_eq!(want, s.slice().len());
            assert_eq!(ADAPTER.logical_layers(n), s.slice().len());
            assert_eq!(48 + 12 * (n - 1), s.deltas);
            assert_eq!(16 + 4 * (n - 1), s.attentions);
            // Every execution owns exactly one slot, numbered in order with no
            // gap or reuse.
            let mut di = 0usize;
            let mut ai = 0usize;
            for step in s.slice() {
                if linear[step.exec.layer] {
                    assert_eq!(Some(di), step.exec.delta);
                    di += 1;
                } else {
                    assert_eq!(Some(ai), step.exec.attention);
                    ai += 1;
                }
            }
        }
    }

    /// Mirrors `looped_schedule_test.zig:65  test "looped schedule: three passes order, adapter rows and entries"`.
    #[test]
    fn three_passes_order_adapter_rows_and_entries() {
        let linear = kinds();
        let s = build(ADAPTER, &linear, 3).expect("schedule");
        for (i, step) in s.slice().iter().enumerate() {
            let layer = if i < 24 {
                i
            } else if i < 72 {
                24 + (i - 24) % 16
            } else {
                i - 32
            };
            assert_eq!(layer, step.exec.layer);
            if (24..72).contains(&i) {
                let pass = (i - 24) / 16;
                assert_eq!(pass, step.pass);
                assert_eq!(pass > 0 && layer == 24, step.entry);
                if pass == 0 {
                    assert!(step.core.is_none() && step.rows.is_none());
                } else {
                    assert_eq!(Some(layer - 24), step.core);
                    // T = 3: pass 1 reads rows (0, 1), pass 2 reads rows (1, 0).
                    let rows = step.rows.expect("rows");
                    assert_eq!(pass - 1, rows.pass);
                    assert_eq!(3 - 1 - pass, rows.rem);
                }
            } else {
                assert!(step.core.is_none() && !step.entry);
            }
            if i >= 72 {
                assert_eq!(Role::Coda, step.role);
                assert_eq!(
                    if layer < 52 { Some(layer - 40) } else { None },
                    step.coda
                );
            }
        }
    }

    /// Mirrors `looped_schedule_test.zig:88  test "looped schedule: rem rows depend on the loop count, pass rows do not"`.
    #[test]
    fn rem_rows_depend_on_the_loop_count_pass_rows_do_not() {
        let linear = kinds();
        for n in 2..5 {
            let s = build(ADAPTER, &linear, n).expect("schedule");
            let mut seen = [false; 4];
            for step in s.slice() {
                if step.entry {
                    let r = step.rows.expect("rows");
                    assert_eq!(step.pass - 1, r.pass);
                    assert_eq!(n - 1 - step.pass, r.rem);
                    seen[step.pass] = true;
                }
            }
            for (p, &v) in seen.iter().enumerate() {
                assert_eq!(p >= 1 && p < n, v);
            }
        }
    }

    fn quiet(_: &str) {}

    /// Mirrors `looped_schedule_test.zig:103  test "looped schedule: refusals"`.
    #[test]
    fn refusals() {
        let linear = kinds();
        let sink = looped_config::set_report(quiet);
        let out = std::panic::catch_unwind(|| {
            assert_eq!(
                Err(Error::BadLoopCount),
                build(ADAPTER, &linear, 0).map(|_| ())
            );
            assert_eq!(
                Err(Error::BadLoopCount),
                build(ADAPTER, &linear, 5).map(|_| ())
            );
            let mut low = ADAPTER;
            low.t_max = 2;
            assert_eq!(
                Err(Error::BadLoopCount),
                build(low, &linear, 3).map(|_| ())
            );
            assert_eq!(
                Err(Error::UnsupportedAdapterLayout),
                build(ADAPTER, &linear[..32], 2).map(|_| ())
            );
        });
        looped_config::set_report(sink);
        if let Err(e) = out {
            std::panic::resume_unwind(e);
        }
    }
}
