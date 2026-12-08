//! A queued one-row flight that cannot stage its uploads takes the
//! synchronous step instead of failing the reply.
//!
//! Port of `zig/src/families/qwen27/flight_fallback.zig` (44 lines).

/// A staging error (the upload's overflow): nothing is encoded yet, so the
/// synchronous step is safe (upstream flight_fallback.zig:4 staging).
pub fn staging(err: &FlightError) -> bool {
    matches!(err, FlightError::FlightStageOverflow)
}

/// The errors a flight step can meet (upstream's `anyerror` set, the ones
/// the walk names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightError {
    FlightStageOverflow,
    RoundNotReady,
    CachePositionDiffers,
    NoSuchToken,
    OutOfMemory,
}

impl std::fmt::Display for FlightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FlightError::FlightStageOverflow => "FlightStageOverflow",
            FlightError::RoundNotReady => "RoundNotReady",
            FlightError::CachePositionDiffers => "CachePositionDiffers",
            FlightError::NoSuchToken => "NoSuchToken",
            FlightError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for FlightError {}

/// The two step the fallback chooses between (upstream's `ctx`).
pub trait Flight {
    fn queued(&mut self) -> Result<u64, FlightError>;
    fn sync(&mut self) -> Result<u64, FlightError>;
}

/// Runs `queued`; a staging error runs `sync` instead, and any other error
/// returns (upstream flight_fallback.zig:9 queueOrStep).
pub fn queue_or_step<C: Flight>(ctx: &mut C) -> Result<u64, FlightError> {
    match ctx.queued() {
        Ok(v) => Ok(v),
        Err(err) => {
            if staging(&err) {
                ctx.sync()
            } else {
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        queued_result: Result<u64, FlightError>,
        sync_calls: std::cell::Cell<usize>,
    }

    impl Flight for Fake {
        fn queued(&mut self) -> Result<u64, FlightError> {
            self.queued_result
        }
        fn sync(&mut self) -> Result<u64, FlightError> {
            self.sync_calls.set(self.sync_calls.get() + 1);
            Ok(77)
        }
    }

    #[test]
    fn a_stage_overflow_takes_the_sync_step() {
        // upstream flight_fallback.zig:33's test
        let mut f = Fake {
            queued_result: Err(FlightError::FlightStageOverflow),
            sync_calls: std::cell::Cell::new(0),
        };
        assert_eq!(queue_or_step(&mut f), Ok(77));
        assert_eq!(f.sync_calls.get(), 1);
    }

    #[test]
    fn a_queued_handle_skips_the_sync_step() {
        // upstream flight_fallback.zig:40's test
        let mut f = Fake {
            queued_result: Ok(5),
            sync_calls: std::cell::Cell::new(0),
        };
        assert_eq!(queue_or_step(&mut f), Ok(5));
        assert_eq!(f.sync_calls.get(), 0);
    }

    #[test]
    fn other_errors_still_fail_the_step() {
        // upstream flight_fallback.zig:47's test
        for e in [
            FlightError::RoundNotReady,
            FlightError::CachePositionDiffers,
            FlightError::NoSuchToken,
            FlightError::OutOfMemory,
        ] {
            let mut f = Fake {
                queued_result: Err(e),
                sync_calls: std::cell::Cell::new(0),
            };
            assert_eq!(queue_or_step(&mut f), Err(e));
            assert_eq!(f.sync_calls.get(), 0);
        }
    }
}
