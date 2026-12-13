//! A command-line gate must not free stack-owned drivers after a failed
//! completion wait.
//!
//! Port of `zig/src/families/deepseek_v41/close_or_exit.zig` (9 lines). Zig's
//! `anytype` owner becomes the [`Close`] trait; exiting the process without
//! running destructors is the same guarantee `std.process.exit` gives upstream.

/// An owner that releases its driver resources with `close`.
pub trait Close {
    /// Why the close failed.
    type Error: std::fmt::Display;

    /// Releases the owner's resources.
    fn close(&mut self) -> Result<(), Self::Error>;
}

/// The line a failed close logs before the process exits.
pub fn refusal(err: &impl std::fmt::Display) -> String {
    format!("CUDA close failed ({err}); retaining owners until process exit")
}

/// Closes `owner`; on failure it is retained (no destructor runs) and the
/// process exits with status 1.
///
/// Upstream: `close_or_exit.zig:3  pub fn finish`.
pub fn finish<O: Close>(owner: &mut O) {
    if let Err(err) = owner.close() {
        eprintln!("{}", refusal(&err));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Owner {
        closes: usize,
        fail: bool,
    }

    impl Close for Owner {
        type Error = &'static str;

        fn close(&mut self) -> Result<(), Self::Error> {
            self.closes += 1;
            if self.fail {
                Err("driver busy")
            } else {
                Ok(())
            }
        }
    }

    /// Upstream has no walk; this one pins the close call and the refusal
    /// text (the exit itself would end the test process).
    #[test]
    fn a_successful_close_runs_once() {
        let mut owner = Owner {
            closes: 0,
            fail: false,
        };
        finish(&mut owner);
        assert_eq!(owner.closes, 1);
        assert_eq!(
            refusal(&"driver busy"),
            "CUDA close failed (driver busy); retaining owners until process exit"
        );
    }
}
