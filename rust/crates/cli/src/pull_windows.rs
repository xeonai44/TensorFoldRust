//! Windows sockets for pull: native asynchronous AFD handles, compatible with
//! std.Io's HTTP and TLS streams.
//!
//! Port of the pure status helpers of `zig/src/cli/pull_windows.zig` (115
//! lines). The AFD open/wait machinery is Windows-only and is skipped; the
//! NTSTATUS-to-connect-error and readable-event decisions below are pure and
//! exercised on every host, as upstream's `pull_windows_test.zig` does.

/// The poll event mask for normal reads.
///
/// Upstream: `pull_windows.zig:65  const read_events`.
pub const READ_EVENTS: u32 = 0x39;

/// The NTSTATUS values `result` and `readable` distinguish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NtStatus {
    Success,
    Pending,
    ConnectionRefused,
    ConnectionReset,
    ConnectionAborted,
    RemoteDisconnect,
    LocalDisconnect,
    Timeout,
    IoTimeout,
    NetworkUnreachable,
    HostUnreachable,
    NetworkBusy,
    AccessDenied,
    InsufficientResources,
    NoMemory,
    InvalidAddress,
    InvalidAddressComponent,
    Other,
}

/// Why readability refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadabilityError {
    Unexpected,
}

impl std::fmt::Display for ReadabilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unexpected")
    }
}

/// Upstream: `pull_windows.zig:90  pub fn readable`.
///
/// # Errors
/// [`ReadabilityError::Unexpected`] for a status the stream reader does not name.
pub fn readable(
    status: NtStatus,
    count: u32,
    events: u32,
    handle_status: NtStatus,
) -> Result<bool, ReadabilityError> {
    match status {
        NtStatus::Success => Ok(count != 0
            && ((events & READ_EVENTS) != 0 || handle_status != NtStatus::Success)),
        NtStatus::Timeout | NtStatus::IoTimeout => Ok(false),
        NtStatus::ConnectionReset
        | NtStatus::ConnectionAborted
        | NtStatus::RemoteDisconnect
        | NtStatus::LocalDisconnect => Ok(true),
        _ => Err(ReadabilityError::Unexpected),
    }
}

/// The posix connect-error name a completed AFD status maps to.
///
/// Upstream: `pull_windows.zig:101  pub fn result`.
#[must_use]
pub fn result(status: NtStatus) -> &'static str {
    match status {
        NtStatus::Success => "SUCCESS",
        NtStatus::Pending => "INPROGRESS",
        NtStatus::ConnectionRefused => "CONNREFUSED",
        NtStatus::ConnectionReset
        | NtStatus::ConnectionAborted
        | NtStatus::RemoteDisconnect
        | NtStatus::LocalDisconnect => "CONNRESET",
        NtStatus::Timeout | NtStatus::IoTimeout => "TIMEDOUT",
        NtStatus::NetworkUnreachable => "NETUNREACH",
        NtStatus::HostUnreachable => "HOSTUNREACH",
        NtStatus::NetworkBusy => "NETDOWN",
        NtStatus::AccessDenied => "ACCES",
        NtStatus::InsufficientResources | NtStatus::NoMemory => "NOBUFS",
        NtStatus::InvalidAddress | NtStatus::InvalidAddressComponent => "ADDRNOTAVAIL",
        NtStatus::Other => "IO",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pull_windows_test.zig:84  test "pull Windows: immediate refusal and asynchronous refusal retain the same connect error"` (the pure `result` half).
    #[test]
    fn pull_windows_immediate_refusal_and_asynchronous_refusal_retain_the_same_connect_error() {
        assert_eq!(result(NtStatus::ConnectionRefused), "CONNREFUSED");
        assert_eq!(result(NtStatus::IoTimeout), "TIMEDOUT");
        assert_eq!(result(NtStatus::AccessDenied), "ACCES");
        assert_eq!(result(NtStatus::NetworkUnreachable), "NETUNREACH");
    }

    /// Upstream: `pull_windows_test.zig:100  test "pull Windows: readability distinguishes a stall from data, disconnect and native failure"`.
    #[test]
    fn pull_windows_readability_distinguishes_a_stall_from_data_disconnect_and_native_failure() {
        assert_eq!(
            readable(NtStatus::Success, 1, 1, NtStatus::Success),
            Ok(true)
        );
        assert_eq!(
            readable(NtStatus::Success, 1, 0x10, NtStatus::Success),
            Ok(true)
        );
        assert_eq!(
            readable(NtStatus::Success, 1, 0, NtStatus::ConnectionReset),
            Ok(true)
        );
        assert_eq!(
            readable(NtStatus::ConnectionReset, 0, 0, NtStatus::Success),
            Ok(true)
        );
        assert_eq!(
            readable(NtStatus::IoTimeout, 0, 0, NtStatus::Success),
            Ok(false)
        );
        assert_eq!(
            readable(NtStatus::Timeout, 0, 0, NtStatus::Success),
            Ok(false)
        );
        assert_eq!(
            readable(NtStatus::Success, 0, 0, NtStatus::Success),
            Ok(false)
        );
        assert_eq!(
            readable(NtStatus::Success, 1, 2, NtStatus::Success),
            Ok(false)
        );
        assert_eq!(
            readable(NtStatus::Other, 0, 0, NtStatus::Success),
            Err(ReadabilityError::Unexpected)
        );
    }
}
