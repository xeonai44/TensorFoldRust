//! The connection flags: the open-connection limit, one address's share under
//! pressure, the trusted proxies.
//!
//! Port of `zig/src/server/connection_cli.zig` (44 lines).

use crate::cli_args::{Usage, UsageError, fail};
use crate::cli_flag::{Flag, Kind};
use std::net::IpAddr;

/// Upstream: `connection_cli.zig:6  pub const flags`.
pub const FLAGS: [Flag<'static>; 3] = [
    Flag { name: "--max-connections", kind: Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
    Flag { name: "--max-connections-per-address", kind: Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
    Flag { name: "--trusted-proxy", kind: Kind::Append, choices: &[], native: true, advertised: true, native_values: None, path: false },
];

/// At most this many --trusted-proxy addresses, each compared on every accept.
///
/// Upstream: `connection_cli.zig:12  pub const max_trusted`.
pub const MAX_TRUSTED: usize = 64;

/// Upstream: `http_admission.zig  default_limit`.
pub const DEFAULT_LIMIT: u32 = 128;
/// Upstream: `http_admission.zig  Peers.capacity`.
pub const PEERS_CAPACITY: u32 = 1024;

/// One address's share under pressure, peers counted as local.
///
/// Upstream: `http_admission.zig  Peering`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Peering {
    pub per_address: Option<u32>,
    pub trusted: Vec<IpAddr>,
}

impl Peering {
    /// Upstream: `http_admission.zig  Peering.trusts`.
    #[must_use]
    pub fn trusts(&self, peer: IpAddr) -> bool {
        peer.is_loopback() || self.trusted.contains(&peer)
    }
}

/// --max-connections and the per-address rule, as the serve parser reads them.
///
/// Upstream: `connection_cli.zig:18  pub const Args`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub max: u32,
    pub peering: Peering,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            max: DEFAULT_LIMIT,
            peering: Peering::default(),
        }
    }
}

/// True when `name` is a connection flag and `value` valid for it; false for
/// any other flag.
///
/// Upstream: `connection_cli.zig:21  pub fn apply`.
///
/// # Errors
/// [`UsageError::Usage`] for an out-of-range limit or malformed proxy address.
pub fn apply(
    out: &mut Args,
    name: &str,
    value: &str,
    usage: &mut Usage,
) -> Result<bool, UsageError> {
    let limit = name == "--max-connections";
    let share = name == "--max-connections-per-address";
    if limit || share {
        let least: u32 = if limit { 1 } else { 0 };
        let parsed = value.parse::<u32>().unwrap_or(PEERS_CAPACITY + 1);
        if parsed < least || parsed > PEERS_CAPACITY {
            return fail(
                usage,
                format!(
                    "argument {name}: expected {least} through {PEERS_CAPACITY}: '{value}'"
                ),
            );
        }
        if limit {
            out.max = parsed;
        } else {
            out.peering.per_address = Some(parsed);
        }
        return Ok(true);
    }
    if name != "--trusted-proxy" {
        return Ok(false);
    }
    let Ok(ip) = value.parse::<IpAddr>() else {
        return fail(
            usage,
            format!(
                "argument --trusted-proxy: expected an IPv4 or IPv6 address without a port: '{value}'"
            ),
        );
    };
    if out.peering.trusted.len() >= MAX_TRUSTED {
        return fail(
            usage,
            format!("at most {MAX_TRUSTED} --trusted-proxy entries are allowed"),
        );
    }
    out.peering.trusted.push(ip);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `connection_cli.zig:45  test "connection CLI: the limit, the per-address share and trusted proxies parse, bounded, and are advertised"`.
    #[test]
    fn connection_cli_the_limit_the_per_address_share_and_trusted_proxies_parse_bounded_and_are_advertised() {
        let mut u = Usage::default();
        let defaults = Args::default();
        assert_eq!(defaults.max, 128);
        assert_eq!(defaults.peering.per_address, None);
        assert_eq!(defaults.peering.trusted.len(), 0);
        let mut args = Args::default();
        for (name, value) in [
            ("--max-connections", "512"),
            ("--max-connections-per-address", "0"),
            ("--trusted-proxy", "172.17.0.1"),
            ("--trusted-proxy", "fd00::1"),
        ] {
            assert_eq!(apply(&mut args, name, value, &mut u), Ok(true));
        }
        assert_eq!(args.max, 512);
        assert_eq!(args.peering.per_address, Some(0));
        assert_eq!(args.peering.trusted.len(), 2);
        assert!(args.peering.trusts("172.17.0.1".parse().unwrap()));
        assert!(args.peering.trusts("127.0.0.1".parse().unwrap()));
        for v in ["0", "1025", "-1", "nan", ""] {
            let mut a = Args::default();
            assert_eq!(apply(&mut a, "--max-connections", v, &mut u), Err(UsageError::Usage));
        }
        for v in ["1025", "-1", "1.5"] {
            let mut a = Args::default();
            assert_eq!(
                apply(&mut a, "--max-connections-per-address", v, &mut u),
                Err(UsageError::Usage)
            );
        }
        for v in ["proxy.local", "10.0.0.1:80", ""] {
            let mut a = Args::default();
            assert_eq!(apply(&mut a, "--trusted-proxy", v, &mut u), Err(UsageError::Usage));
        }
        for flag in &FLAGS {
            assert!(flag.native);
        }
    }
}
