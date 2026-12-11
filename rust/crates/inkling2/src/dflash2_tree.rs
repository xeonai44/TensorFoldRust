//! Fixed-budget calibrated best-first DFlash2 draft tree and target
//! tree-verify geometry/ABI.
//!
//! Port of `zig/src/families/inkling2/dflash2_tree.zig` (541 lines), the
//! sampling and calibration half so far: the environment controls, the keyed
//! Gumbel race draws and the online logistic calibration. The ABI records and
//! the tree builders follow.

pub const ENV_ENABLE: &str = "TF_INK_DF2_TREE";
pub const ENV_BUDGET: &str = "TF_INK_DF2_TREE_BUDGET";
pub const ENV_SLOPE: &str = "TF_INK_DF2_TREE_SLOPE";
pub const ENV_GUMBEL_COUPLE: &str = "TF_INK_DF2_GUMBEL_COUPLE";
pub const ENV_GUMBEL_ALPHA: &str = "TF_INK_DF2_GUMBEL_ALPHA";

pub const MAX_WIDTH: usize = 16;
pub const DEFAULT_BUDGET: u32 = 8;
pub const DEFAULT_SHARED_BUDGET: u32 = 6;
pub const DEFAULT_SLOPE: f32 = 0.85;
pub const DEFAULT_GUMBEL_COUPLE: bool = true;
pub const DEFAULT_GUMBEL_ALPHA: f32 = 0.85;
/// Slack added to top-p over the renormalized top-k draft subset
/// (dflash2_tree.zig:17).
pub const COUPLED_TOP_P_SLACK: f64 = 0.03;
/// Minimum marginal expected acceptance for extra coupled tree nodes
/// (dflash2_tree.zig:19).
pub const MIN_COUPLED_BRANCH_SCORE: f64 = 0.10;
pub const MAX_SLOTS: usize = 7;
pub const MAX_K: usize = 16;
pub const MAX_CHILDREN: usize = 6;
pub const MAX_VISITS: usize = 72;
pub const MIN_BRANCH_SCORE: f64 = 0.04;
pub const DEFAULT_SPINE_FLOOR: f64 = 0.5;

fn env_bool(name: &str, default: bool) -> Result<bool, std::num::ParseIntError> {
    match std::env::var(name) {
        Ok(text) => match text.trim() {
            "1" | "true" => Ok(true),
            "0" | "false" => Ok(false),
            other => other.parse::<u32>().map(|v| v != 0),
        },
        Err(_) => Ok(default),
    }
}

fn env_value<T: std::str::FromStr>(name: &str, default: T) -> Result<T, T::Err> {
    match std::env::var(name) {
        Ok(text) => text.parse(),
        Err(_) => Ok(default),
    }
}

/// Whether the tree drafting is on (dflash2_tree.zig:27 enabled).
pub fn enabled() -> Result<bool, std::num::ParseIntError> {
    env_bool(ENV_ENABLE, false)
}

/// The draft budget (dflash2_tree.zig:31 budget).
pub fn budget() -> Result<u32, std::num::ParseIntError> {
    env_value(ENV_BUDGET, DEFAULT_BUDGET)
}

/// The calibration slope (dflash2_tree.zig:35 initSlope).
pub fn init_slope() -> Result<f32, std::num::ParseFloatError> {
    env_value(ENV_SLOPE, DEFAULT_SLOPE)
}

/// A raw shared budget resolved: 0 stays off, 1 is the default, else capped
/// at the width (dflash2_tree.zig:39 resolveSharedBudget).
pub fn resolve_shared_budget(raw: u32) -> u32 {
    if raw == 0 {
        0
    } else if raw == 1 {
        DEFAULT_SHARED_BUDGET
    } else {
        raw.min(MAX_WIDTH as u32)
    }
}

/// The Gumbel coupling switch (dflash2_tree.zig:43 gumbelCouple).
pub fn gumbel_couple() -> Result<bool, std::num::ParseIntError> {
    env_bool(ENV_GUMBEL_COUPLE, DEFAULT_GUMBEL_COUPLE)
}

/// The Gumbel coupling strength (dflash2_tree.zig:47 gumbelAlpha).
pub fn gumbel_alpha() -> Result<f32, std::num::ParseFloatError> {
    env_value(ENV_GUMBEL_ALPHA, DEFAULT_GUMBEL_ALPHA)
}

/// The largest race uniform, just below one (dflash2_tree.zig:51).
const GUMBEL_BELOW_ONE: f32 = f32::from_bits(0x3f7f_ffff);

/// SplitMix64 matching core `lanes.gpu_full` (dflash2_tree.zig:54).
pub fn splitmix64(v: u64) -> u64 {
    let mut x = v;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The position key base (dflash2_tree.zig:64).
pub fn key_base(seed: u64, pos: u32) -> u64 {
    splitmix64(
        splitmix64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
            ^ (u64::from(pos).wrapping_mul(0xd1b5_4a32_d192_ed03)),
    )
}

/// A 24-bit uniform (dflash2_tree.zig:69).
pub fn race_uniform(kb: u64, id: u32) -> f32 {
    let x = splitmix64(kb ^ u64::from(id));
    let top = (x >> 40) as u32;
    let u = (top as f32 + 0.5) * (1.0 / 16_777_216.0);
    u.min(GUMBEL_BELOW_ONE)
}

/// A Gumbel draw from the race uniform (dflash2_tree.zig:76).
pub fn gumbel_noise(kb: u64, id: u32) -> f64 {
    let u = f64::from(race_uniform(kb, id));
    -(-u.ln()).ln()
}

/// Stream sampling parameters for keyed Gumbel-coupled drafting
/// (dflash2_tree.zig:82 GumbelCtx).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GumbelCtx {
    pub seed: u64,
    pub pos0: u32,
    pub inv_t: f64,
    pub top_p: f64,
    pub min_log: f64,
    pub top_k: u32,
    pub alpha: f64,
}

impl Default for GumbelCtx {
    fn default() -> Self {
        GumbelCtx {
            seed: 0,
            pos0: 0,
            inv_t: 1.0,
            top_p: 1.0,
            min_log: f64::NEG_INFINITY,
            top_k: 0,
            alpha: f64::from(DEFAULT_GUMBEL_ALPHA),
        }
    }
}

/// Per-stream online logistic calibration:
/// `logit(p) = slope * logit(q) + intercepts[pos]`
/// (dflash2_tree.zig:216 Calib).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calib {
    pub slope: f32,
    pub intercepts: [f32; MAX_SLOTS],
}

impl Default for Calib {
    fn default() -> Self {
        Calib {
            slope: DEFAULT_SLOPE,
            intercepts: [0.0, -0.15, -0.30, -0.40, -0.45, -0.50, -0.50],
        }
    }
}

impl Calib {
    /// A calibration at `slope`, clamped to 0.25..4.
    pub fn init(slope: f32) -> Calib {
        Calib {
            slope: slope.clamp(0.25, 4.0),
            ..Calib::default()
        }
    }

    /// The calibrated probability of `q` at position `pos`
    /// (dflash2_tree.zig:224 estProb).
    pub fn est_prob(&self, q: f32, pos: usize) -> f32 {
        let qc = q.clamp(1e-6, 1.0 - 1e-6);
        let lq = (qc / (1.0 - qc)).ln();
        let inter = self.intercepts[pos.min(MAX_SLOTS - 1)];
        let z = self.slope * lq + inter;
        1.0 / (1.0 + (-z).exp())
    }

    /// One online step on an offered node (dflash2_tree.zig:232 observe).
    pub fn observe(&mut self, pos: usize, q: f32, accepted: bool) {
        if pos >= MAX_SLOTS || q.is_nan() || q <= 0.0 || q >= 1.0 {
            return;
        }
        let qc = q.clamp(1e-6, 1.0 - 1e-6);
        let lq = (qc / (1.0 - qc)).ln();
        let p = 1.0 / (1.0 + (-(self.slope * lq + self.intercepts[pos])).exp());
        let err = if accepted { 1.0f32 } else { 0.0 } - p;
        let lr: f32 = 0.05;
        self.intercepts[pos] = (self.intercepts[pos] + lr * err).clamp(-3.5, 2.5);
        self.slope = (self.slope + (lr * 0.25) * err * lq).clamp(0.25, 4.0);
    }

    /// Update on every offered node whose parent row landed in `kept_rows`
    /// (dflash2_tree.zig:244 observeRound).
    pub fn observe_round(
        &mut self,
        parents: &[i32],
        depths: &[u8],
        probs: &[f32],
        offered: usize,
        kept_rows: &[u32],
    ) {
        let n = offered
            .min(parents.len())
            .min(depths.len())
            .min(probs.len());
        for i in 0..n {
            let parent_row: u32 = if parents[i] < 0 {
                0
            } else {
                (parents[i] + 1) as u32
            };
            if !kept_rows.contains(&parent_row) {
                continue;
            }
            let hit = kept_rows.contains(&((i + 1) as u32));
            self.observe(depths[i] as usize, probs[i], hit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's calibration walk (dflash2_tree_test.zig:45): hits and
    /// misses move it the right way and an unreachable parent is ignored.
    #[test]
    fn the_calibration_responds_to_hits_misses_and_reachable_parents() {
        let mut cal = Calib::init(0.85);
        let p_hi = cal.est_prob(0.9, 0);
        let p_lo = cal.est_prob(0.2, 0);
        assert!(p_hi > p_lo);
        assert!(cal.est_prob(0.6, 0) > cal.est_prob(0.6, 4));

        let before_miss = cal.est_prob(0.7, 1);
        for _ in 0..8 {
            cal.observe(1, 0.7, false);
        }
        assert!(cal.est_prob(0.7, 1) < before_miss);

        let before_hit = cal.est_prob(0.7, 2);
        for _ in 0..8 {
            cal.observe(2, 0.7, true);
        }
        assert!(cal.est_prob(0.7, 2) > before_hit);

        // observeRound ignores nodes whose parent row was not kept
        let mut c2 = Calib::init(1.0);
        let i2_before = c2.intercepts[2];
        let parents = [-1i32, 0, -1, 2];
        let depths = [0u8, 1, 0, 1];
        let qs = [0.5f32; 4];
        // Root (row 0) and draft 2 (row 3, parent -1) kept; draft 0 (row 1)
        // missed so draft 1 (row 2) is skipped.
        c2.observe_round(&parents, &depths, &qs, 4, &[0, 3]);
        assert_eq!(i2_before, c2.intercepts[2]);
        assert!(c2.intercepts[1] < Calib::init(1.0).intercepts[1]);
    }

    /// The shared budget resolves off/default/capped
    /// (dflash2_tree.zig:39).
    #[test]
    fn the_shared_budget_resolves() {
        assert_eq!(resolve_shared_budget(0), 0);
        assert_eq!(resolve_shared_budget(1), DEFAULT_SHARED_BUDGET);
        assert_eq!(resolve_shared_budget(4), 4);
        assert_eq!(resolve_shared_budget(99), MAX_WIDTH as u32);
    }

    /// The keyed race draws are deterministic, positional and bounded
    /// (dflash2_tree.zig:54-79; upstream pins them through the shader tests).
    #[test]
    fn the_gumbel_race_draws_are_keyed_and_bounded() {
        assert_eq!(splitmix64(0), 0);
        let kb = key_base(7, 3);
        assert_eq!(kb, key_base(7, 3));
        assert_ne!(kb, key_base(7, 4));
        let u = race_uniform(kb, 5);
        assert!((0.0..=1.0).contains(&u));
        assert_eq!(u, race_uniform(kb, 5));
        assert!(gumbel_noise(kb, 5).is_finite());
    }
}
