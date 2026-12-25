//! TF_GLM_L2PF: a decode window's next weights read into L2 on a side
//! stream (DeepSeek V4.1's l2pf and l2pace kernels).
//!
//! Port of `zig/src/families/glm/cuda_l2pf.zig` (the host options, the
//! budget split and the site table's ordering; the device stream/event and
//! launch half waits for the CUDA runtime tranche).

/// Why an L2PF setting is malformed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadSetting;

impl std::fmt::Display for BadSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadSetting")
    }
}

impl std::error::Error for BadSetting {}

/// TF_GLM_L2PF and its knobs at DeepSeek V4.1's defaults (TF_DSV41_L2PF's):
/// on unless 0, the knobs read unless 0 (cuda_l2pf.zig:7 Options).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub on: bool,
    pub named: bool,
    pub mb: u32,
    pub ctas: u32,
    pub pace_gbps: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            on: true,
            named: false,
            mb: 12,
            ctas: 2,
            pace_gbps: 150,
        }
    }
}

impl Options {
    /// `read` from a lookup (cuda_l2pf.zig:16 read).
    pub fn read<G: Fn(&str) -> Option<String>>(
        get: &G,
        problem: &mut String,
    ) -> Result<Options, BadSetting> {
        let mut o = Options::default();
        if let Some(v) = get("TF_GLM_L2PF") {
            if v == "0" {
                return Ok(Options {
                    on: false,
                    ..Options::default()
                });
            }
            if v != "1" {
                problem.clear();
                problem.push_str("TF_GLM_L2PF: 0 or 1");
                return Err(BadSetting);
            }
            o.named = true;
        }
        let knobs: [(&str, &str, u32, &str); 3] = [
            (
                "TF_GLM_L2PF_MB",
                "mb",
                1,
                "TF_GLM_L2PF_MB: a site's budget in MiB, 1 or more",
            ),
            ("TF_GLM_L2PF_CTAS", "ctas", 1, "TF_GLM_L2PF_CTAS: 1 or more"),
            (
                "TF_GLM_L2PF_PACE_GBPS",
                "pace_gbps",
                0,
                "TF_GLM_L2PF_PACE_GBPS: GB/s, or 0 for unpaced",
            ),
        ];
        for (name, field, min, message) in knobs {
            if let Some(x) = get(name) {
                let parsed = x.parse::<u32>().ok();
                let Some(n) = parsed.filter(|n| *n >= min) else {
                    problem.clear();
                    problem.push_str(message);
                    return Err(BadSetting);
                };
                match field {
                    "mb" => o.mb = n,
                    "ctas" => o.ctas = n,
                    _ => o.pace_gbps = n,
                }
            }
        }
        Ok(o)
    }

    /// What the ranks agree on: zeros when off, so knobs nobody reads never
    /// differ (cuda_l2pf.zig:35 words).
    pub fn words(self) -> [u32; 4] {
        if self.on {
            [1, self.mb, self.ctas, self.pace_gbps]
        } else {
            [0, 0, 0, 0]
        }
    }

    /// Whether `cap` prefetches at `world` ranks: named on any GPU, unset on
    /// a GB10 (sm_121) at two ranks or more (cuda_l2pf.zig:40 want).
    pub fn want(self, cap: usize, world: usize) -> bool {
        self.on && (self.named || (cap == 121 && world >= 2))
    }
}

/// A layer's sites: n before gather_b (the next mixer's input), f before
/// gather_a (the ffn's head), o (KDA's chain) (cuda_l2pf.zig:47 Site).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    N = 0,
    F = 1,
    O = 2,
}

/// One site's rows of the table and their bytes (cuda_l2pf.zig:50 Span).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub rows: u32,
    pub bytes: u64,
}

/// l2pf.take: the bytes of each of `sizes` in order within `budget`,
/// 16-byte multiples, the last one's head, 0 past it (cuda_l2pf.zig:150 take).
pub fn take(sizes: &[u64], budget: u64, out: &mut [u64]) {
    let mut left = budget;
    for (s, n) in sizes.iter().zip(out.iter_mut()) {
        *n = if left < 16 { 0 } else { left.min(*s) / 16 * 16 };
        left -= *n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    /// Upstream cuda_l2pf.zig:219's test.
    #[test]
    fn tf_glm_l2pf_is_on_unless_0_unset_on_a_gb10_at_two_ranks_or_more_deepseeks_knobs_by_default_refusals_naming_a_bad_value()
    {
        let mut problem = String::new();
        let unset = Options::read(&env(&[]), &mut problem).unwrap();
        assert_eq!(unset.words(), [1, 12, 2, 150]);
        assert!(unset.want(121, 2) && unset.want(121, 3) && !unset.want(121, 1));
        assert!(!unset.want(120, 2) && !unset.want(90, 2));
        let off = Options::read(
            &env(&[("TF_GLM_L2PF", "0"), ("TF_GLM_L2PF_MB", "0")]),
            &mut problem,
        )
        .unwrap();
        assert_eq!(off.words(), [0, 0, 0, 0]);
        assert!(!off.want(121, 2) && !off.want(121, 1));
        let named = Options::read(&env(&[("TF_GLM_L2PF", "1")]), &mut problem).unwrap();
        assert_eq!(named.words(), [1, 12, 2, 150]);
        assert!(named.want(121, 1) && named.want(121, 2) && named.want(120, 1) && named.want(90, 2));
        let set = env(&[
            ("TF_GLM_L2PF", "1"),
            ("TF_GLM_L2PF_MB", "4"),
            ("TF_GLM_L2PF_CTAS", "4"),
            ("TF_GLM_L2PF_PACE_GBPS", "0"),
        ]);
        assert_eq!(Options::read(&set, &mut problem).unwrap().words(), [1, 4, 4, 0]);
        let bad: Vec<(Vec<(&str, &str)>, &str)> = vec![
            (
                vec![("TF_GLM_L2PF", "yes")],
                "TF_GLM_L2PF: 0 or 1",
            ),
            (
                vec![("TF_GLM_L2PF_MB", "0")],
                "TF_GLM_L2PF_MB: a site's budget in MiB, 1 or more",
            ),
            (
                vec![("TF_GLM_L2PF", "1"), ("TF_GLM_L2PF_MB", "0")],
                "TF_GLM_L2PF_MB: a site's budget in MiB, 1 or more",
            ),
            (
                vec![("TF_GLM_L2PF", "1"), ("TF_GLM_L2PF_CTAS", "x")],
                "TF_GLM_L2PF_CTAS: 1 or more",
            ),
            (
                vec![("TF_GLM_L2PF", "1"), ("TF_GLM_L2PF_PACE_GBPS", "-1")],
                "TF_GLM_L2PF_PACE_GBPS: GB/s, or 0 for unpaced",
            ),
        ];
        for (pairs, message) in bad {
            assert_eq!(Options::read(&env(&pairs), &mut problem), Err(BadSetting));
            assert_eq!(problem, message);
        }
    }

    /// Upstream cuda_l2pf.zig:250's test.
    #[test]
    fn take_gives_each_size_in_order_within_the_budget_in_16_byte_multiples_the_last_ones_head_and_nothing_past_it()
    {
        let mut out = [0u64; 3];
        take(&[1 << 20, 34 << 20, 2 << 20], 12 << 20, &mut out);
        assert_eq!(out, [1 << 20, 11 << 20, 0]);
        take(&[1000, 50, 7], 4096, &mut out);
        assert_eq!(out, [992, 48, 0]);
        take(&[5 << 20, 1 << 20, 1 << 20], (4 << 20) + 8, &mut out);
        assert_eq!(out, [4 << 20, 0, 0]);
    }
}
