//! Host-check arithmetic for the E4B's per-layer-input check on the card:
//! bf16 tensor decoding and the comparison statistics.
//!
//! Port of `zig/src/families/gemma4/xpu_ple_check.zig` (146 lines) — the host
//! checks. The XPU Runner, device captures and launches stay device-bound
//! gaps.

use tensorfold_core::bf16_round as bfr;

use crate::xpu_dev::Tensor;

/// Why the check could not read its linears or run (xpu_ple_check.zig:40,78).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NeedsBf16PerLayerLinears,
    Usage,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NeedsBf16PerLayerLinears => "NeedsBf16PerLayerLinears",
            Error::Usage => "Usage",
        })
    }
}

impl std::error::Error for Error {}

/// A BF16 tensor's little-endian values as f32; another dtype is refused
/// (xpu_ple_check.zig:40 `floats`).
///
/// # Errors
/// [`Error::NeedsBf16PerLayerLinears`] for any dtype but `"BF16"`.
pub fn floats(t: &Tensor<'_>) -> Result<Vec<f32>, Error> {
    if t.dtype != "BF16" {
        return Err(Error::NeedsBf16PerLayerLinears);
    }
    Ok(t.bytes
        .chunks_exact(2)
        .map(|b| bfr::value(u16::from_le_bytes([b[0], b[1]])))
        .collect())
}

/// The check's comparison statistics (xpu_ple_check.zig:47 `Stat`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stat {
    pub n: usize,
    pub differing: usize,
    pub max_steps: f64,
    pub max_abs: f64,
    pub max_mag: f64,
}

impl Stat {
    /// `|a - b|` in bf16 steps of the larger magnitude (a step is 2^-7 of the
    /// leading power of two) (xpu_ple_check.zig:55 `steps`).
    #[must_use]
    pub fn steps(a: f64, b: f64) -> f64 {
        let m = a.abs().max(b.abs());
        if m == 0.0 {
            return 0.0;
        }
        (a - b).abs() / step_size(m)
    }

    /// Adds one card/host comparison: a differing card value counts once and
    /// updates the worst step and absolute distances (xpu_ple_check.zig:61
    /// `add`).
    pub fn add(&mut self, card: u16, host: f32) {
        self.n += 1;
        let card_value = f64::from(bfr::value(card));
        self.max_mag = self.max_mag.max(card_value.abs());
        if bfr::bits(host) == card {
            return;
        }
        self.differing += 1;
        self.max_steps = self.max_steps.max(Self::steps(card_value, f64::from(host)));
        self.max_abs = self.max_abs.max((card_value - f64::from(host)).abs());
    }

    /// The check's report line (xpu_ple_check.zig:70 `line`).
    #[must_use]
    pub fn line(&self, label: &str) -> String {
        let pct = self.differing as f64 * 100.0 / self.n.max(1) as f64;
        format!(
            "{label:<22} values {:>8}  differing {:>7} ({:.3} %)  max {:.1} bf16 step(s)  max abs {:.5} (largest value {:.3})",
            self.n, self.differing, pct, self.max_steps, self.max_abs, self.max_mag
        )
    }
}

/// `ldexp(1, frexp(m).exponent - 8)`: 2^-7 of the leading power of two.
fn step_size(m: f64) -> f64 {
    let bits = m.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    // for a normal m the leading power is 2^exponent; subnormals use -1022
    let top = if exponent == -1023 { -1022 } else { exponent + 1 };
    if top - 8 >= -1022 {
        f64::from_bits(((top - 8 + 1023) as u64) << 52)
    } else {
        // subnormal power of two
        2f64.powi(top - 8)
    }
}

/// Rows a check run accepts (xpu_ple_check.zig:78): 1..=ROWS.
#[must_use]
pub fn rows_allowed(t: usize, max_rows: usize) -> bool {
    t > 0 && t <= max_rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf_bits(v: f32) -> u16 {
        bfr::bits(v)
    }

    /// Port-added: bf16 tensor bytes decode little-endian by bf16_round,
    /// while another dtype is refused (xpu_ple_check.zig:40).
    #[test]
    fn port_added_floats_decode_bf16_little_endian_and_refuse_other_dtypes() {
        let values = [1.0f32, -2.5, 0.125, 0.0];
        let mut bytes = Vec::new();
        for v in values {
            bytes.extend_from_slice(&bf_bits(v).to_le_bytes());
        }
        let t = Tensor {
            name: "w".to_string(),
            dtype: "BF16".to_string(),
            shape: [4, 0, 0, 0, 0, 0, 0, 0],
            rank: 1,
            bytes: &bytes,
        };
        assert_eq!(floats(&t).unwrap(), values);
        let bad = Tensor {
            dtype: "F32".to_string(),
            ..t
        };
        assert_eq!(floats(&bad), Err(Error::NeedsBf16PerLayerLinears));
        assert!(rows_allowed(1, 16) && rows_allowed(16, 16));
        assert!(!rows_allowed(0, 16) && !rows_allowed(17, 16));
    }

    /// Port-added: the comparison counts differing values and measures their
    /// bf16 step distance around the larger magnitude (xpu_ple_check.zig:47).
    #[test]
    fn port_added_stat_counts_differing_values_and_measures_bf16_steps() {
        let a = 1.0f32;
        let one = bf_bits(a);
        let next = one + 1; // one bf16 step above 1.0 (2^-7)
        let mut s = Stat::default();
        s.add(one, a);
        assert_eq!(s.n, 1);
        assert_eq!(s.differing, 0);
        assert_eq!(s.max_mag, 1.0);
        s.add(next, a);
        assert_eq!(s.n, 2);
        assert_eq!(s.differing, 1);
        assert!((s.max_steps - 1.0).abs() < 1e-12, "{}", s.max_steps);
        assert!(s.max_abs > 0.0);
        assert!((Stat::steps(0.0, 0.0)).abs() < 1e-12);
        // half a step is refused/rounded to the same bf16 bits
        let mid = a + 2f32.powi(-8);
        assert_eq!(bf_bits(mid), one);
        let line = Stat {
            n: 2,
            differing: 1,
            max_steps: 1.0,
            max_abs: 0.0078125,
            max_mag: 1.0,
        }
        .line("inputs()");
        assert!(line.starts_with("inputs()"));
        assert!(line.contains("values        2"));
        assert!(line.contains("differing       1 (50.000 %)"));
    }
}
