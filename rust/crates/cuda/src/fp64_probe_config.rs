//! FP64 probe row selectors; probe tooling may be split into a separate PR.
//!
//! Port of `zig/src/xpu/fp64_probe_config.zig` (43 lines), in the GPU
//! runtime crate under ADR-044's fold-into-the-owner principle.

/// A selector list that does not parse: empty, a non-number, or an index
/// past 63.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadFp64Selector;

impl std::fmt::Display for BadFp64Selector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bad fp64 selector")
    }
}

impl std::error::Error for BadFp64Selector {}

/// The list's selected rows: comma-separated indices under 64, or `default`
/// when unset.
fn parse_list(
    v: Option<&str>,
    default: &[usize],
    out: &mut [bool; 64],
) -> Result<(), BadFp64Selector> {
    *out = [false; 64];
    match v {
        Some(text) => {
            if text.is_empty() {
                return Err(BadFp64Selector);
            }
            for word in text.split(',') {
                let trimmed = word.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n'));
                if trimmed.is_empty() {
                    return Err(BadFp64Selector);
                }
                let n: usize = trimmed.parse().map_err(|_| BadFp64Selector)?;
                if n >= 64 {
                    return Err(BadFp64Selector);
                }
                out[n] = true;
            }
        }
        None => {
            for &n in default {
                out[n] = true;
            }
        }
    }
    Ok(())
}

/// Whether a GEMM layer runs the FP64 probe (defaults: layers 0, 1, 31, 63).
///
/// Upstream: `fp64_probe_config.zig:20  pub fn gemmLayer`.
///
/// # Errors
/// [`BadFp64Selector`] when `XPU_FP64_LAYERS` does not parse.
pub fn gemm_layer(layer: usize) -> Result<bool, BadFp64Selector> {
    let mut on = [false; 64];
    parse_list(
        std::env::var("XPU_FP64_LAYERS").ok().as_deref(),
        &[0, 1, 31, 63],
        &mut on,
    )?;
    Ok(layer < 64 && on[layer])
}

/// Whether a GDN layer runs the FP64 probe (defaults: layers 0, 1, 30, 62).
///
/// Upstream: `fp64_probe_config.zig:26  pub fn gdnLayer`.
///
/// # Errors
/// [`BadFp64Selector`] when `XPU_FP64_GDN_LAYERS` does not parse.
pub fn gdn_layer(layer: usize) -> Result<bool, BadFp64Selector> {
    let mut on = [false; 64];
    parse_list(
        std::env::var("XPU_FP64_GDN_LAYERS").ok().as_deref(),
        &[0, 1, 30, 62],
        &mut on,
    )?;
    Ok(layer < 64 && on[layer])
}

/// Whether the head runs the FP64 probe: on unless `XPU_FP64_HEAD` is
/// `"0"`, `"false"` or `"no"`.
///
/// Upstream: `fp64_probe_config.zig:32  pub fn head`.
pub fn head() -> bool {
    let Some(v) = std::env::var("XPU_FP64_HEAD").ok() else {
        return true;
    };
    !(v == "0" || v == "false" || v == "no")
}

/// The probe's thread count: the fallback when unset, otherwise the
/// variable's nonzero value capped at 64.
///
/// Upstream: `fp64_probe_config.zig:38  pub fn threads`.
///
/// # Errors
/// [`BadFp64Selector`] when the variable is not a positive number.
pub fn threads(fallback: usize) -> Result<usize, BadFp64Selector> {
    let Some(v) = std::env::var("XPU_FP64_THREADS").ok() else {
        return Ok(fallback);
    };
    let n: usize = v.parse().map_err(|_| BadFp64Selector)?;
    if n == 0 {
        return Err(BadFp64Selector);
    }
    Ok(n.min(64))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the selector parser (the getenv
    /// wrappers are thin).
    #[test]
    fn the_selector_list_is_a_bit_set_or_the_defaults() {
        let mut on = [false; 64];
        parse_list(None, &[0, 1, 31, 63], &mut on).expect("defaults");
        assert!(on[0] && on[1] && on[31] && on[63]);
        assert_eq!(on.iter().filter(|&&b| b).count(), 4);

        parse_list(Some("3, 5"), &[], &mut on).expect("list");
        assert!(on[3] && on[5]);
        assert_eq!(on.iter().filter(|&&b| b).count(), 2);

        parse_list(Some(" 7 , 9 "), &[], &mut on).expect("trimmed");
        assert!(on[7] && on[9]);

        for bad in ["", "1,", "64", "x", "1,x"] {
            assert_eq!(
                parse_list(Some(bad), &[], &mut on),
                Err(BadFp64Selector),
                "{bad:?}"
            );
        }
    }
}
