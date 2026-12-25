//! `tf-startup-states` deterministic pieces: the store names, fixed identity
//! and cap, options and unit/format helpers.
//!
//! Core helpers and constants from `zig/src/core/rows_startup_timing.zig`
//! (324 lines). The process driver (`main`, seeding, timed opens, directory
//! phrase walks, macOS `proc_pid_rusage` footprint and cleanup) is tooling
//! over the ported store and is not reproduced here; its deterministic
//! option/name surface is.

use crate::rows_store;

/// The CLI usage line (`rows_startup_timing.zig:10`).
pub const USAGE: &str =
    "usage: tf-startup-states rows|imprint|ops seed|open|phases|summary|clean COUNT\n";

/// The fixed family identity the tool seeds and opens with
/// (`rows_startup_timing.zig:15`).
pub const IDENTITY: u64 = 0x27b;
/// The fixed cap the tool seeds and opens with (`rows_startup_timing.zig:16`).
pub const CAP: u64 = 1 << 50;

/// The three stores the tool exercises
/// (`rows_startup_timing.zig:11  Store`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Rows,
    Imprint,
    /// `ops`: Imprint's per-request calls, timed on its own seeded store.
    Ops,
}

impl Store {
    /// Parses upstream's lowercase store name
    /// (`std.meta.stringToEnum(Store, args[1])`).
    pub fn parse(text: &str) -> Option<Store> {
        match text {
            "rows" => Some(Store::Rows),
            "imprint" => Some(Store::Imprint),
            "ops" => Some(Store::Ops),
            _ => None,
        }
    }

    /// The upstream tag spelling.
    pub fn label(self) -> &'static str {
        match self {
            Store::Rows => "rows",
            Store::Imprint => "imprint",
            Store::Ops => "ops",
        }
    }
}

/// The rows store options the tool seeds and opens with
/// (`rows_startup_timing.zig:67  rowsOptions`).
pub fn rows_options(root: &str) -> rows_store::Options {
    rows_store::Options {
        root: root.to_owned(),
        identity: IDENTITY,
        cap: CAP,
        floor: 0,
        daily: CAP,
        ..rows_store::Options::default()
    }
}

/// Bytes as MiB (`rows_startup_timing.zig:76  mib`).
pub fn mib(n: u64) -> f64 {
    n as f64 / (1u64 << 20) as f64
}

/// Nanoseconds as milliseconds
/// (`rows_startup_timing.zig:80  ms`).
pub fn ms(ns: i128) -> f64 {
    ns as f64 / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: store names, fixed options and byte/time conversions pin
    /// the deterministic tool surface.
    #[test]
    fn store_names_options_and_conversions_match_the_tool() {
        assert_eq!(USAGE, "usage: tf-startup-states rows|imprint|ops seed|open|phases|summary|clean COUNT\n");
        assert_eq!(Store::parse("rows"), Some(Store::Rows));
        assert_eq!(Store::parse("imprint"), Some(Store::Imprint));
        assert_eq!(Store::parse("ops"), Some(Store::Ops));
        assert_eq!(Store::parse("other"), None);
        assert_eq!(Store::Ops.label(), "ops");
        let o = rows_options("/tmp/states");
        assert_eq!(o.root, "/tmp/states");
        assert_eq!(o.identity, IDENTITY);
        assert_eq!(o.cap, CAP);
        assert_eq!(o.floor, 0);
        assert_eq!(o.daily, CAP);
        assert_eq!(o.spill, rows_store::Spill::Off);
        assert_eq!(mib(1 << 20), 1.0);
        assert_eq!(ms(1_500_000), 1.5);
    }
}
