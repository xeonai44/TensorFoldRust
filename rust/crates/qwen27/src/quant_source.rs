//! Qwen27 helper kernel keys and runtime source specialization.
//!
//! Port of `zig/src/families/qwen27/quant_source.zig` (57 lines). Upstream's
//! `bind` needs a Metal compute encoder; the host half (key record, source
//! specialization, row padding) is here.

use crate::runtime_sources as sources;

/// Upstream: `quant_source.zig:6  pub const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Kind {
    #[default]
    Projection,
    Xsum,
    Norm,
    InputNorm,
    Mlp,
    MlpRows,
    AneInput,
    MlpAne,
    AddAne,
}

/// The quantized helper specialization's key (upstream
/// `quant_source.zig:5  pub const Key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub kind: Kind,
    pub n: u32,
    pub k: u32,
    pub slices: u32,
    pub tile: u32,
    pub tmr: u32,
    pub edge: bool,
    pub skip: u32,
    pub cut: [u32; 2],
    pub bits: u8,
    pub group: u32,
    pub long: bool,
    pub xs: bool,
    pub xs_group: u16,
    pub shift: bool,
    pub cooperative: bool,
}

impl Default for Key {
    fn default() -> Key {
        Key {
            kind: Kind::Projection,
            n: 0,
            k: 0,
            slices: 0,
            tile: 0,
            tmr: 0,
            edge: false,
            skip: 0,
            cut: [0, 0],
            bits: 4,
            group: 64,
            long: false,
            xs: true,
            xs_group: 64,
            shift: false,
            cooperative: false,
        }
    }
}

/// Upstream: `quant_source.zig:10  pub const Error`'s `BadKernelSource`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadKernelSource,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the kernel source has no specialization mark")
    }
}

impl std::error::Error for Error {}

/// The quantized helper specialization compiled by `get`.
///
/// Upstream: `quant_source.zig:12  pub fn specializedSource`.
///
/// # Errors
/// [`Error::BadKernelSource`] for a projection key (not a helper source) or a
/// template without the `Q27_SPECIALIZE` mark.
pub fn specialized_source(key: &Key) -> Result<String, Error> {
    let template = match key.kind {
        Kind::Projection => return Err(Error::BadKernelSource),
        Kind::Xsum => sources::XSUM,
        Kind::Norm => sources::NORM_XS,
        Kind::InputNorm => sources::NORM_INPUT,
        Kind::Mlp | Kind::MlpRows => sources::MLP_XS,
        Kind::AneInput | Kind::MlpAne | Kind::AddAne => sources::MLP_ANE,
    };
    let mark = template.find("Q27_SPECIALIZE").ok_or(Error::BadKernelSource)?;
    let definitions = match key.kind {
        Kind::Projection => return Err(Error::BadKernelSource),
        Kind::Xsum => format!("constexpr int K={}, GS=64;", key.k),
        Kind::Norm | Kind::InputNorm => format!(
            "constexpr int K={};{}",
            key.k,
            if key.shift { "\n#define Q27_SHIFT 1" } else { "" }
        ),
        Kind::Mlp | Kind::MlpRows => format!("constexpr int N={};", key.n),
        Kind::AneInput | Kind::MlpAne | Kind::AddAne => format!(
            "constant constexpr int H={}, N={}, A={};",
            key.k, key.n, key.tile
        ),
    };
    let eff_xs: u16 = if !key.xs { 0 } else { key.xs_group };
    let xs_define = match eff_xs {
        0 => "#define Q27_XS 0\n",
        128 => "#define Q27_XS 128\n",
        _ => "#define Q27_XS 64\n",
    };
    Ok(format!(
        "{xs_define}{}{definitions}{}",
        &template[..mark],
        &template[mark + "Q27_SPECIALIZE".len()..]
    ))
}

/// Upstream: `quant_source.zig:55  pub fn padded`.
#[must_use]
pub fn padded(rows: u32) -> u32 {
    16 * rows.div_ceil(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors quant_source.zig:36: specialized source selects zero, 64, and
    /// 128 group sums.
    #[test]
    fn specialized_source_selects_zero_64_and_128_group_sums() {
        for (xs, xg, want) in [
            (false, 64u16, "#define Q27_XS 0\n"),
            (true, 64, "#define Q27_XS 64\n"),
            (true, 128, "#define Q27_XS 128\n"),
        ] {
            for kind in [Kind::Norm, Kind::InputNorm, Kind::Mlp] {
                let key = Key {
                    kind,
                    k: 4096,
                    n: 12288,
                    xs,
                    xs_group: xg,
                    ..Default::default()
                };
                let src = specialized_source(&key).unwrap();
                assert!(
                    src.starts_with(want),
                    "{kind:?}: {:?} does not start with {want:?}",
                    &src[..src.len().min(32)]
                );
                assert!(!src.contains("Q27_SPECIALIZE"));
            }
        }
    }

    /// Port-added: shift defines, xsum/mlp/ANE definitions, the projection
    /// refusal and padded's 16-row rounding.
    #[test]
    fn port_added_definitions_errors_and_padding() {
        let norm = Key {
            kind: Kind::Norm,
            k: 5120,
            shift: true,
            ..Default::default()
        };
        let src = specialized_source(&norm).unwrap();
        assert!(src.starts_with("#define Q27_XS 64\n"));
        assert!(src.contains("constexpr int K=5120;\n#define Q27_SHIFT 1"));
        let xsum = Key {
            kind: Kind::Xsum,
            k: 1024,
            ..Default::default()
        };
        assert!(specialized_source(&xsum)
            .unwrap()
            .contains("constexpr int K=1024, GS=64;"));
        let mlp = Key {
            kind: Kind::MlpRows,
            n: 2048,
            ..Default::default()
        };
        assert!(specialized_source(&mlp)
            .unwrap()
            .contains("constexpr int N=2048;"));
        let ane = Key {
            kind: Kind::MlpAne,
            k: 64,
            n: 128,
            tile: 32,
            ..Default::default()
        };
        assert!(specialized_source(&ane)
            .unwrap()
            .contains("constant constexpr int H=64, N=128, A=32;"));
        assert_eq!(
            Err(Error::BadKernelSource),
            specialized_source(&Key::default())
        );
        assert_eq!(16, padded(1));
        assert_eq!(16, padded(16));
        assert_eq!(32, padded(17));
        assert_eq!(0, padded(0));
    }
}
