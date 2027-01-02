//! `TF_CUDA_SCHED`: how a serve's host thread waits for its GPU.
//!
//! Host-only port of `zig/src/native/cuda_schedule.zig:7-14` and the
//! `Context.Schedule` enum (`zig/src/cuda/context.zig:14`). Setting the flag
//! on the primary context (`apply`/`hold`) stays with the unported CUDA
//! driver wrapper.

use tensorfold_core::environment::Error;
use tensorfold_core::environment_read::{self, raw_text};

/// How the host waits for the device (`CU_CTX_SCHED_*`); host scheduling
/// only, no launch or value changes.
///
/// Upstream: `cuda/context.zig:14  pub const Schedule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Schedule {
    Auto = 0,
    Spin = 1,
    Yield = 2,
    Blocking = 4,
}

impl Schedule {
    /// Upstream's `@tagName`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Schedule::Auto => "auto",
            Schedule::Spin => "spin",
            Schedule::Yield => "yield",
            Schedule::Blocking => "blocking",
        }
    }
}

/// The setting's words in its registered order, each the `CU_CTX_SCHED_*`
/// flag of the same name.
///
/// Upstream: `cuda_schedule.zig:7  const schedules`.
pub const SCHEDULES: [Schedule; 4] = [
    Schedule::Auto,
    Schedule::Spin,
    Schedule::Yield,
    Schedule::Blocking,
];

/// The schedule `raw` names; `None` when unset or blank (the driver's own
/// `auto`), refused by name otherwise.
///
/// Upstream: `cuda_schedule.zig:10  pub fn parse`.
///
/// # Errors
/// [`Error`] for a value the registered `TF_CUDA_SCHED` row does not take.
pub fn parse(raw: Option<&str>) -> Result<Option<Schedule>, Error> {
    let i = environment_read::value::<Option<u64>>("TF_CUDA_SCHED", raw, None)?;
    Ok(i.map(|n| SCHEDULES[n as usize]))
}

/// `parse` over the process environment.
///
/// # Errors
/// [`Error`] for a malformed value.
pub fn parse_process() -> Result<Option<Schedule>, Error> {
    parse(raw_text("TF_CUDA_SCHED").as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::environment;

    /// Mirrors `cuda_schedule.zig:40` "TF_CUDA_SCHED: unset and blank keep the
    /// driver's schedule, each word names its flag, others are refused".
    #[test]
    fn unset_and_blank_keep_the_driver_schedule_and_each_word_names_its_flag() {
        assert_eq!(None, parse(None).expect("unset"));
        assert_eq!(None, parse(Some("")).expect("blank"));
        let words = environment::rule("TF_CUDA_SCHED").words;
        assert_eq!(words.len(), SCHEDULES.len());
        for (word, schedule) in words.iter().zip(SCHEDULES) {
            assert_eq!(*word, schedule.name());
            assert_eq!(Some(schedule), parse(Some(word)).expect("word"));
        }
        for bad in ["block", "4", "on", "blocking,spin"] {
            assert!(parse(Some(bad)).is_err(), "{bad} must refuse");
        }
    }

    /// Port-added: whitespace trimming, case sensitivity, and the enum's
    /// declared `CU_CTX_SCHED_*` values.
    #[test]
    fn whitespace_trims_and_the_enum_keeps_the_cu_ctx_sched_values() {
        assert_eq!(
            Some(Schedule::Blocking),
            parse(Some(" blocking\t")).unwrap()
        );
        assert_eq!(None, parse(Some(" ")).unwrap());
        assert!(parse(Some("SPIN")).is_err());
        assert_eq!(Schedule::Auto as u32, 0);
        assert_eq!(Schedule::Spin as u32, 1);
        assert_eq!(Schedule::Yield as u32, 2);
        assert_eq!(Schedule::Blocking as u32, 4);
    }
}
