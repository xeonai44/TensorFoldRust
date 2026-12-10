//! A session operation every rank runs in the leader's order, then agreed: a
//! request's error on any rank is "not done".
//!
//! Port of `families/deepseek_v41/lockstep.zig` (108 lines): the agreement and
//! the fatal classification. Zig's `anyerror` is the caller's error with its
//! name beside it, as `@errorName` reads it.

/// Faults no request recovers from: the transport, the device, memory
/// (lockstep.zig:12).
pub const FATAL: [&str; 10] = [
    "Aborted",
    "PeerFailed",
    "Timeout",
    "BackendFailed",
    "CudaFailed",
    "CudaContextLost",
    "OutOfDeviceMemory",
    "DriverUnavailable",
    "MissingSymbol",
    "OutOfMemory",
];

/// Whether an error's name is one no request recovers from
/// (lockstep.zig:13).
pub fn is_fatal(name: &str) -> bool {
    FATAL.contains(&name)
}

/// Every rank's verdict agreed: one int all-reduced (a min), every rank in
/// order (lockstep.zig:7 Agree).
pub trait Agree {
    /// This rank's verdict `ok` agreed with the others': true when all passed.
    ///
    /// # Errors
    /// The agreement's own failure (a timeout, a broken transport).
    fn all(&mut self, ok: bool) -> Result<bool, Box<dyn std::error::Error>>;
}

/// A session step's refusal: a fatal error returned as it is, or the
/// agreement's failure.
#[derive(Debug)]
pub enum AgreedError<E> {
    Fatal(E),
    Agree(Box<dyn std::error::Error>),
}

impl<E: std::fmt::Debug> std::fmt::Display for AgreedError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgreedError::Fatal(e) => write!(f, "fatal: {e:?}"),
            AgreedError::Agree(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug> std::error::Error for AgreedError<E> {}

/// One rank's outcome of a request, `name` its error's name: true when every
/// rank's went through, false when one failed softly (not done, the request
/// goes on), and a fatal error returned as it is (lockstep.zig:23).
///
/// # Errors
/// The fatal error itself, or the agreement's failure.
pub fn agreed<E>(
    agree: Option<&mut dyn Agree>,
    result: Result<(), E>,
    name: &str,
) -> Result<bool, AgreedError<E>> {
    let mut ok = true;
    if let Err(err) = result {
        if is_fatal(name) {
            return Err(AgreedError::Fatal(err));
        }
        // the rank, request and error are logged upstream
        ok = false;
    }
    match agree {
        Some(a) => a.all(ok).map_err(AgreedError::Agree),
        None => Ok(ok),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names no request recovers from (lockstep.zig:107).
    #[test]
    fn the_fatal_names() {
        assert!(is_fatal("CudaFailed"));
        assert!(!is_fatal("NotInRam"));
        assert!(!is_fatal("PoolExhausted"));
    }

    /// A rank that records its vote and ANDs the others'.
    struct Votes {
        mine: Vec<bool>,
        others: Vec<bool>,
    }

    impl Agree for Votes {
        fn all(&mut self, ok: bool) -> Result<bool, Box<dyn std::error::Error>> {
            self.mine.push(ok);
            Ok(self.others.iter().fold(ok, |every, v| every && *v))
        }
    }

    /// A soft failure is not done but agreed across the ranks; a fatal one is
    /// returned without a vote; a pass is agreed true (lockstep.zig:23).
    #[test]
    fn a_soft_failure_is_not_done_and_a_fatal_one_is_returned() {
        // no agreement: a soft failure is just not done
        assert_eq!(
            agreed::<&str>(None, Err("NotInRam"), "NotInRam").ok(),
            Some(false)
        );
        assert_eq!(agreed::<&str>(None, Ok(()), "none").ok(), Some(true));

        // a fatal error is returned as it is, and no vote is cast
        let mut votes = Votes {
            mine: Vec::new(),
            others: vec![true],
        };
        let out = agreed(Some(&mut votes), Err("PeerFailed"), "PeerFailed");
        assert!(matches!(out, Err(AgreedError::Fatal("PeerFailed"))));
        assert!(votes.mine.is_empty());

        // a soft failure votes false, so one rank's failure is not done on all
        let mut votes = Votes {
            mine: Vec::new(),
            others: vec![true, true],
        };
        assert_eq!(
            agreed(Some(&mut votes), Err("NotInRam"), "NotInRam").ok(),
            Some(false)
        );
        assert_eq!(votes.mine, [false]);
        // a pass is done when the others passed
        let mut votes = Votes {
            mine: Vec::new(),
            others: vec![true, false],
        };
        assert_eq!(
            agreed::<&str>(Some(&mut votes), Ok(()), "none").ok(),
            Some(false)
        );
        assert_eq!(votes.mine, [true]);
    }
}
