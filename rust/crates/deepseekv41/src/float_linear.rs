//! `TF_DSV41_FLOAT_LINEAR`: a projection a pack keeps as a float matrix alone,
//! planned and run as that matrix.
//!
//! Port of the host pure half of `zig/src/families/deepseek_v41/float_linear.zig`
//! (93 lines): [`PROJECTIONS`], [`float_widths`], [`tables`] and
//! [`PLAIN_BK`]. [`plain`]'s emitter launch (`float_linear.zig:15`) needs the
//! Triton emitter, which is not ported.

use crate::block::Widths;
use crate::config::Config;
use crate::serve_knobs;

/// The width table's names, under a block, of the projections `names.plainOf`
/// covers (`float_linear.zig:8`).
pub const PROJECTIONS: [&str; 5] = ["wq_a", "comp_wkv", "comp_wgate", "ix_wk", "ix_wq_b"];

/// `plain_fp64.BK`: the K step `_plain` accumulates in (`float_linear.zig:11`).
pub const PLAIN_BK: i64 = 256;

/// The module's refusals reached by the ported half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unsupported,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Unsupported => "Unsupported",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

impl From<serve_knobs::Error> for Error {
    fn from(_: serve_knobs::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// `w` with every projection a backbone block may keep float at width 0,
/// which `block.Widths.plain` reads (`float_linear.zig:35  pub fn floatWidths`).
#[must_use]
pub fn float_widths(cfg: &Config, w: &Widths) -> Widths {
    let mut out = Widths {
        dense: w.dense.clone(),
        experts: w.experts.clone(),
        gm: w.gm.clone(),
    };
    for layer in 0..cfg.layers {
        for proj in PROJECTIONS {
            let name = format!("L{layer}.attn.{proj}");
            if let Some(k2) = out.dense.get_mut(&name) {
                *k2 = 0;
            }
        }
    }
    out
}

/// `aot-needs`: the width tables its programs are enumerated over, the
/// second the setting's float projections (`float_linear.zig:48  pub fn tables`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed `TF_DSV41_FLOAT_LINEAR`.
pub fn tables(
    cfg: &Config,
    w: &Widths,
    get: &serve_knobs::Get<'_>,
    log: &mut String,
) -> Result<Vec<Widths>, Error> {
    if !serve_knobs::float_linear(get)? {
        return Ok(vec![w.clone()]);
    }
    log.push_str(
        "aot-needs: TF_DSV41_FLOAT_LINEAR, a second pass with every projection a pack may keep float\n",
    );
    Ok(vec![w.clone(), float_widths(cfg, w)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Upstream: float_linear.zig:51 "the float width table takes a backbone
    /// block's five projections to width 0, and nothing else".
    #[test]
    fn float_width_table_takes_five_projections_to_width_zero() {
        let cfg = Config::default();
        let mut w = Widths::default();
        for proj in PROJECTIONS {
            w.dense.insert(format!("L2.attn.{proj}"), 10);
            w.dense
                .insert(format!("L{}.attn.{proj}", cfg.layers), 10);
        }
        w.dense.insert("L2.attn.wkv".to_owned(), 10);
        let f = float_widths(&cfg, &w);
        for proj in PROJECTIONS {
            assert!(f.plain(&format!("L2.attn.{proj}")));
            assert!(!f.plain(&format!("L{}.attn.{proj}", cfg.layers)));
            assert!(!w.plain(&format!("L2.attn.{proj}")));
        }
        assert!(!f.plain("L2.attn.wkv") && !f.plain("L2.attn.wq_b"));
    }

    /// Upstream: float_linear.zig:72 "aot-needs enumerates the float width
    /// table only when TF_DSV41_FLOAT_LINEAR is set".
    #[test]
    fn aot_needs_enumerates_float_table_only_when_enabled() {
        let cfg = Config::default();
        let mut w = Widths::default();
        w.dense.insert("L2.attn.wq_a".to_owned(), 10);
        let table = |value: Option<&'static str>| -> HashMap<String, String> {
            let mut m = HashMap::new();
            if let Some(v) = value {
                m.insert("TF_DSV41_FLOAT_LINEAR".to_owned(), v.to_owned());
            }
            m
        };
        for (value, count) in [(None, 1usize), (Some("0"), 1), (Some("1"), 2)] {
            let env = table(value);
            let get = |name: &str| env.get(name).cloned();
            let mut log = String::new();
            let ts = tables(&cfg, &w, &get, &mut log).unwrap();
            assert_eq!(ts.len(), count);
            assert!(!ts[0].plain("L2.attn.wq_a"));
            if count == 2 {
                assert!(ts[1].plain("L2.attn.wq_a"));
                assert!(log.contains("TF_DSV41_FLOAT_LINEAR"));
            }
        }
    }

    /// Port-added: a malformed switch is refused by its shared knob error.
    #[test]
    fn port_added_bad_float_linear_switch_refused() {
        let cfg = Config::default();
        let w = Widths::default();
        let get = |name: &str| (name == "TF_DSV41_FLOAT_LINEAR").then(|| "maybe".to_owned());
        let mut log = String::new();
        assert_eq!(
            tables(&cfg, &w, &get, &mut log),
            Err(Error::InvalidEnvironment)
        );
    }
}
