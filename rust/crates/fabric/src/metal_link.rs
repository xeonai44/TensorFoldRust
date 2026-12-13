//! What a two-Mac link that failed to connect asks of whoever starts the
//! servers.
//!
//! Port of `zig/src/native/metal_link.zig` (13 lines). Zig's `anyerror`
//! becomes the fabric link's own error type.

use crate::mcdma::McdmaError;

/// The advice for a link that never connected; None for any other error.
///
/// Upstream: `metal_link.zig:5  pub fn problem`.
pub fn problem(e: McdmaError) -> Option<&'static str> {
    if e == McdmaError::ConnectFailed {
        Some(
            "the other Mac never answered on the link (ConnectFailed). Start both ranks with their own settings file, each link's via naming the other Mac's address on the cable, and run both attached to a session or with Local Network access allowed in System Settings: macOS drops the packets of a server started detached, such as with nohup over SSH",
        )
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `metal_link.zig:11  test problem`.
    #[test]
    fn connect_failures_get_the_local_network_advice() {
        assert!(
            problem(McdmaError::ConnectFailed)
                .expect("advice")
                .contains("Local Network")
        );
        assert!(problem(McdmaError::UnsupportedLink).is_none());
    }
}
