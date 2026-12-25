//! TF_DSV41_LIN2 (lin2.cu): the dense linears' one-pass 17-32-row variants,
//! their symbols, mode readers and functions.
//!
//! Port of `zig/src/cuda/exl3_block_lin2.zig` (82 lines): the pure host half —
//! mode/flag readers, cluster split selection, two-tile range and instance
//! tables. The loaded `Lin2` module and launches stay with the recorded
//! device walks.

use crate::exl3_block_dense::LinTable;

/// Why a LIN2 environment value is refused.
///
/// Upstream: `platform/environment.zig:7  error.InvalidEnvironment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid environment value")
    }
}

impl std::error::Error for Error {}

/// lin2's (WK, MINB, T) instances in lin2.cu's order: a 4-warp and an 8-warp
/// CTA at T 1 and at T 2.
///
/// Upstream: `exl3_block_lin2.zig:19  pub const lanesc_cfgs`.
pub const LANESC_CFGS: [[u32; 3]; 4] = [[4, 3, 1], [8, 1, 1], [4, 2, 2], [8, 1, 2]];

/// TF_DSV41_LIN2[_PF|_WK|_CLUSTER]: lin2.cu's one-pass 17-32-row variants of
/// the dense linears; bad values refused.
///
/// Upstream: `exl3_block_lin2.zig:25  pub const Lin2Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lin2Mode {
    pub lanes: bool,
    pub linear: bool,
    pub pf: bool,
    pub wk4: bool,
    pub wk8: bool,
    pub cluster: bool,
}

impl Default for Lin2Mode {
    fn default() -> Lin2Mode {
        Lin2Mode {
            lanes: false,
            linear: false,
            pf: true,
            wk4: true,
            wk8: true,
            cluster: false,
        }
    }
}

fn trim(text: &str) -> &str {
    text.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\r' | '\n'))
}

fn parse_flag(name: &str, raw: Option<&str>, default: bool) -> Result<bool, Error> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let text = trim(raw);
    if text.is_empty() {
        return Ok(default);
    }
    match text {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => {
            let _ = name;
            Err(Error::InvalidEnvironment)
        }
    }
}

/// TF_DSV41_LIN2_CLUSTER's value: unset / empty / 0 off, 1 on, anything else
/// refused.
///
/// Upstream: `exl3_block_lin2.zig:28  pub fn lin2Cluster`.
pub fn lin2_cluster(v: Option<&str>) -> Result<bool, Error> {
    parse_flag("TF_DSV41_LIN2_CLUSTER", v, false)
}

/// The split count (2-8) shared by every segment of a dense3 launch of at
/// most 32 rows, else null.
///
/// Upstream: `exl3_block_lin2.zig:33  pub fn clusterSplits`.
pub fn cluster_splits(tab: &LinTable, m: usize) -> Option<u32> {
    if !(1..=32).contains(&m) || tab.n < 1 {
        return None;
    }
    let n = tab.n as usize;
    let sk = tab.s[0].SK;
    if !(2..=8).contains(&sk) {
        return None;
    }
    for x in &tab.s[..n] {
        if x.SK != sk || x.p0.rem_euclid(sk) != 0 {
            return None;
        }
    }
    Some(sk as u32)
}

/// Upstream: `exl3_block_lin2.zig:41  pub fn lin2Mode`.
pub fn lin2_mode(v: Option<&str>, pf: Option<&str>) -> Result<Lin2Mode, Error> {
    lin2_mode_wk(v, pf, None)
}

/// Upstream: `exl3_block_lin2.zig:45  pub fn lin2ModeWk`.
pub fn lin2_mode_wk(
    v: Option<&str>,
    pf: Option<&str>,
    wk: Option<&str>,
) -> Result<Lin2Mode, Error> {
    let mode: u8 = match v {
        None => 0,
        Some(raw) => {
            let text = trim(raw);
            if text.is_empty() {
                0
            } else {
                match text.to_ascii_lowercase().as_str() {
                    "0" | "off" => 0,
                    "1" | "on" => 1,
                    "lanes" => 2,
                    "linear" => 3,
                    _ => return Err(Error::InvalidEnvironment),
                }
            }
        }
    };
    let warps: Option<u32> = match wk {
        None => None,
        Some(raw) => {
            let text = trim(raw);
            if text.is_empty() {
                None
            } else {
                let n: u32 = text.parse().map_err(|_| Error::InvalidEnvironment)?;
                if n != 4 && n != 8 {
                    return Err(Error::InvalidEnvironment);
                }
                Some(n)
            }
        }
    };
    Ok(Lin2Mode {
        lanes: mode == 1 || mode == 2,
        linear: mode == 1 || mode == 3,
        pf: parse_flag("TF_DSV41_LIN2_PF", pf, true)?,
        wk4: warps.is_none() || warps == Some(4),
        wk8: warps.is_none() || warps == Some(8),
        cluster: false,
    })
}

/// A launch of `m` rows the two-tile variant takes: the original's two passes
/// (rows 17-32).
///
/// Upstream: `exl3_block_lin2.zig:58  pub fn twoTile`.
pub fn two_tile(m: usize) -> bool {
    m > 16 && m <= 32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exl3_block_dense.zig:508: TF_DSV41_LIN2 reader: unset / 0 /
    /// off none, 1 both, lanes / linear one, _PF 1 / 0, anything else
    /// refused.
    #[test]
    fn lin2_reader_unset_0_off_none_1_both_lanes_linear_one_pf_1_0_anything_else_refused() {
        for v in [None, Some(""), Some("0"), Some("off")] {
            let m = lin2_mode(v, None).expect("mode");
            assert!(!m.lanes && !m.linear && m.pf);
        }
        assert_eq!(
            lin2_mode(Some("1"), None).expect("mode"),
            Lin2Mode {
                lanes: true,
                linear: true,
                ..Lin2Mode::default()
            }
        );
        assert_eq!(
            lin2_mode(Some(" lanes "), Some("1")).expect("mode"),
            Lin2Mode {
                lanes: true,
                ..Lin2Mode::default()
            }
        );
        assert_eq!(
            lin2_mode(Some("linear"), Some("0")).expect("mode"),
            Lin2Mode {
                linear: true,
                pf: false,
                ..Lin2Mode::default()
            }
        );
        for v in ["2", "head", "lanes,linear"] {
            assert_eq!(
                lin2_mode(Some(v), None),
                Err(Error::InvalidEnvironment),
                "{v}"
            );
        }
        assert_eq!(
            lin2_mode(Some("1"), Some("on")),
            Err(Error::InvalidEnvironment)
        );
        let four = lin2_mode_wk(Some("lanes"), None, Some("4")).expect("mode");
        assert!(four.lanes && four.wk4 && !four.wk8);
        let eight = lin2_mode_wk(Some("1"), Some("0"), Some(" 8 ")).expect("mode");
        assert!(eight.lanes && eight.linear && !eight.pf && !eight.wk4 && eight.wk8);
        let both = lin2_mode_wk(Some("1"), None, None).expect("mode");
        assert!(both.wk4 && both.wk8);
        for w in ["2", "48", "all"] {
            assert_eq!(
                lin2_mode_wk(Some("1"), None, Some(w)),
                Err(Error::InvalidEnvironment),
                "{w}"
            );
        }
    }

    /// Mirrors exl3_block_dense.zig:529: only the original's two-pass launches
    /// (17-32 rows) take the variant.
    #[test]
    fn lin2_only_the_originals_two_pass_launches_17_32_rows_take_the_variant() {
        for m in 1..17 {
            assert!(!two_tile(m));
        }
        for m in 17..33 {
            assert!(two_tile(m));
        }
        for m in 33..129 {
            assert!(!two_tile(m));
        }
    }

    /// Mirrors exl3_block_dense.zig:536: the cluster reader (the launch
    /// geometry part is covered by `cluster_splits`).
    #[test]
    fn lin2_cluster_reader_and_split_selection() {
        for v in [None, Some(""), Some("0")] {
            assert!(!lin2_cluster(v).expect("flag"));
        }
        assert!(lin2_cluster(Some(" 1 ")).expect("flag"));
        for v in ["on", "2", "yes"] {
            assert_eq!(lin2_cluster(Some(v)), Err(Error::InvalidEnvironment));
        }
        let mut tab = LinTable {
            n: 2,
            ..LinTable::default()
        };
        tab.s[0] = crate::exl3_block_dense::LinSeg {
            K: 4096,
            N: 512,
            SK: 4,
            wk: 4,
            p0: 0,
            ld: 512,
            ..Default::default()
        };
        tab.s[1] = tab.s[0];
        tab.s[1].p0 = 16;
        assert_eq!(cluster_splits(&tab, 1), Some(4));
        assert_eq!(cluster_splits(&tab, 32), Some(4));
        assert_eq!(cluster_splits(&tab, 33), None);
        tab.s[1].SK = 2;
        assert_eq!(cluster_splits(&tab, 8), None);
        tab.s[1].SK = 4;
        tab.s[1].p0 = 18;
        assert_eq!(cluster_splits(&tab, 8), None);
        tab.s[1].p0 = 16;
        tab.s[0].SK = 1;
        tab.s[1].SK = 1;
        assert_eq!(cluster_splits(&tab, 8), None);
        for x in &mut tab.s {
            x.SK = 16;
        }
        assert_eq!(cluster_splits(&tab, 8), None);
        assert_eq!(LANESC_CFGS[0], [4, 3, 1]);
    }
}
