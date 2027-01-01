//! Inkling 2 config parsing without an MTP head.
//!
//! Port of the host walk in `zig/src/families/inkling2/fp8_dense_test.zig:272`
//! (`config.parse succeeds when mtp_config is absent`). The fixture is the
//! existing byte-identical `tests/fixtures/mini_config.json`; no production
//! config code changed, only the additive test module.

use crate::config::{Why, parse};

const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");

/// Upstream `fp8_dense_test.zig:272`: renaming the `mtp_config` key leaves a
/// headless config that still parses, with `mtp == null`.
#[test]
fn config_parse_succeeds_when_mtp_config_is_absent() {
    let raw = std::str::from_utf8(MINI).expect("mini_config.json is UTF-8");
    let headless = raw.replace("\"mtp_config\"", "\"mtp_config_unused\"");
    let mut why = Why::default();
    let c = parse(headless.as_bytes(), &mut why).expect("headless config parses");
    assert!(c.mtp.is_none());
}
