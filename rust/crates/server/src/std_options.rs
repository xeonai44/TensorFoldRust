//! A server binary's options: its backend's own when it declares them, else
//! the defaults, with the server's log.
//!
//! Port of `zig/src/server/std_options.zig` (18 lines). Rust has no
//! `std.Options`; the port keeps upstream's pass-through rule over a small
//! server options record carrying the signal-stack setting and the log sink
//! selection.

/// Where a binary's log lines go.
///
/// Upstream: `o.logFn = @import("log.zig").stdLog` (std_options.zig:7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogSink {
    #[default]
    Default,
    Server,
}

/// The signal stack setting.
///
/// Upstream's `std.Options.signal_stack_size`: `Default` is the platform
/// default; `Disabled` is an explicit `null`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SignalStackSize {
    #[default]
    Default,
    Disabled,
    Bytes(usize),
}

/// A server binary's std options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub signal_stack_size: SignalStackSize,
    pub log: LogSink,
}

impl Options {
    /// The server's options: `self` with the server's log installed.
    #[must_use]
    pub fn with_server_log(self) -> Options {
        Options {
            log: LogSink::Server,
            ..self
        }
    }
}

/// A backend that may declare its own std options.
///
/// Upstream: `@hasDecl(Backend, "std_options")` (std_options.zig:6).
pub trait Backend {
    const STD_OPTIONS: Option<Options> = None;
}

/// A backend without its own std options.
pub struct Plain;

impl Backend for Plain {}

/// A backend that declares std options with the signal stack disabled.
pub struct Rccl;

impl Backend for Rccl {
    const STD_OPTIONS: Option<Options> = Some(Options {
        signal_stack_size: SignalStackSize::Disabled,
        log: LogSink::Default,
    });
}

/// The server binary's options for `B`: the backend's own when it declares
/// them, else the defaults, with the server's log.
///
/// Upstream: `of` (std_options.zig:5).
#[must_use]
pub fn of<B: Backend>() -> Options {
    B::STD_OPTIONS.unwrap_or_default().with_server_log()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `std_options.zig:11  test "a backend's std options pass
    /// through, and a backend without them keeps the defaults"`.
    #[test]
    fn a_backends_std_options_pass_through_and_a_backend_without_them_keeps_the_defaults() {
        assert_eq!(
            of::<Plain>().signal_stack_size,
            Options::default().signal_stack_size
        );
        assert_eq!(of::<Rccl>().signal_stack_size, SignalStackSize::Disabled);
        assert_eq!(of::<Plain>().log, LogSink::Server);
        assert_eq!(of::<Rccl>().log, LogSink::Server);
    }
}
