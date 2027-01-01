//! Group-limited expert routing: keep_groups then top-k, as glue.select and
//! ling_forward.py take it.
//!
//! Port of `zig/src/families/ling/route.zig` (485 lines).

pub const MAX_EXPERTS: usize = 512;
pub const MAX_GROUPS: u32 = 32;
pub const MAX_TOPK: u32 = 31;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Bounds,
    GroupOfOne,
    OnePick,
    InfiniteBiasPair,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Bounds => "Bounds",
            Error::GroupOfOne => "GroupOfOne",
            Error::OnePick => "OnePick",
            Error::InfiniteBiasPair => "InfiniteBiasPair",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `route.zig:8  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub experts: u32,
    pub topk: u32,
    pub n_group: u32,
    pub topk_group: u32,
    pub scale: f32,
}

impl Shape {
    /// The model's routing.
    ///
    /// Upstream: `route.zig:17  pub fn of`.
    #[must_use]
    pub fn of(c: &crate::config::Config) -> Shape {
        Shape {
            experts: c.experts,
            topk: c.topk,
            n_group: c.n_group,
            topk_group: c.topk_group,
            scale: c.routed_scale,
        }
    }

    #[must_use]
    pub fn with_scale(experts: u32, topk: u32, n_group: u32, topk_group: u32) -> Self {
        Shape {
            experts,
            topk,
            n_group,
            topk_group,
            scale: 1.0,
        }
    }

    /// glue.select's bounds (at most 512 experts, top-k under 32, up to 32
    /// equal groups) and HF's two group rules.
    ///
    /// Upstream: `route.zig:23  pub fn check`.
    ///
    /// # Errors
    /// [`Error::Bounds`], [`Error::GroupOfOne`] or [`Error::OnePick`].
    pub fn check(self) -> Result<(), Error> {
        let groups_ok = self.n_group >= 1
            && self.n_group <= MAX_GROUPS
            && self.experts % self.n_group == 0
            && self.topk_group >= 1
            && self.topk_group <= self.n_group
            && self.topk <= self.topk_group * (self.experts / self.n_group);
        if self.experts > MAX_EXPERTS as u32
            || self.topk == 0
            || self.topk > MAX_TOPK
            || self.topk > self.experts
            || !groups_ok
        {
            return Err(Error::Bounds);
        }
        if self.experts / self.n_group < 2 {
            return Err(Error::GroupOfOne);
        }
        if self.topk == 1 {
            return Err(Error::OnePick);
        }
        Ok(())
    }

    #[must_use]
    pub fn group_size(self) -> u32 {
        self.experts / self.n_group
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub id: u32,
    pub wt: f32,
}

/// A pick once every expert left is NaN: id 0, weight 0, so a reader
/// indexing experts by id stays in range.
pub const EMPTY: Pick = Pick { id: 0, wt: 0.0 };

/// Refuses a group holding both a +inf and a -inf bias (it can score NaN);
/// call after `s.check()`, one bias per expert.
///
/// Upstream: `route.zig:42  pub fn checkBias`.
///
/// # Errors
/// [`Error::InfiniteBiasPair`] when one group carries both infinities.
pub fn check_bias(bias: &[f32], s: Shape) -> Result<(), Error> {
    if s.n_group <= 1 {
        return Ok(());
    }
    let gs = s.group_size() as usize;
    for g in 0..s.n_group as usize {
        let mut pos = false;
        let mut neg = false;
        for &b in &bias[g * gs..][..gs] {
            pos = pos || b == f32::INFINITY;
            neg = neg || b == f32::NEG_INFINITY;
        }
        if pos && neg {
            return Err(Error::InfiniteBiasPair);
        }
    }
    Ok(())
}

fn sigmoid_f32(x: f32) -> f32 {
    let a = x.abs();
    let y = 1.0 / (1.0 + a.exp());
    if x < 0.0 { y } else { 1.0 - y }
}

fn sigmoid_f64(x: f64) -> f64 {
    let a = x.abs();
    let y = 1.0 / (1.0 + a.exp());
    if x < 0.0 { y } else { 1.0 - y }
}

/// Mask every expert outside the `keep` groups of the best top-2 sums (ties
/// to the lower group).
///
/// Upstream: `route.zig:64  pub fn keepGroups`.
pub fn keep_groups(choice: &mut [f32], ne: u32, ng: u32, keep: u32) {
    let gs = ne / ng;
    let mut gscore = [f32::NEG_INFINITY; MAX_GROUPS as usize];
    for g in 0..ng as usize {
        let mut a = f32::NEG_INFINITY;
        let mut b = f32::NEG_INFINITY;
        for j in 0..gs as usize {
            let c = choice[g * gs as usize + j];
            if c > a {
                b = a;
                a = c;
            } else if c > b {
                b = c;
            }
        }
        gscore[g] = a + b;
    }
    let mut live = [true; MAX_GROUPS as usize];
    let mut kept: u32 = 0;
    for _ in 0..keep {
        let mut mx = f32::NEG_INFINITY;
        let mut id = ng;
        for g in 0..ng as usize {
            if live[g] && (gscore[g] > mx || (gscore[g] == mx && (g as u32) < id)) {
                mx = gscore[g];
                id = g as u32;
            }
        }
        if id == ng {
            break;
        }
        kept |= 1u32 << id;
        live[id as usize] = false;
    }
    for (e, c) in choice.iter_mut().enumerate().take(ne as usize) {
        if ((kept >> (e as u32 / gs)) & 1) == 0 {
            *c = f32::NEG_INFINITY;
        }
    }
}

fn keep_groups_f64(choice: &mut [f64], ne: u32, ng: u32, keep: u32) {
    let gs = ne / ng;
    let mut gscore = [f64::NEG_INFINITY; MAX_GROUPS as usize];
    for g in 0..ng as usize {
        let mut a = f64::NEG_INFINITY;
        let mut b = f64::NEG_INFINITY;
        for j in 0..gs as usize {
            let c = choice[g * gs as usize + j];
            if c > a {
                b = a;
                a = c;
            } else if c > b {
                b = c;
            }
        }
        gscore[g] = a + b;
    }
    let mut live = [true; MAX_GROUPS as usize];
    let mut kept: u32 = 0;
    for _ in 0..keep {
        let mut mx = f64::NEG_INFINITY;
        let mut id = ng;
        for g in 0..ng as usize {
            if live[g] && (gscore[g] > mx || (gscore[g] == mx && (g as u32) < id)) {
                mx = gscore[g];
                id = g as u32;
            }
        }
        if id == ng {
            break;
        }
        kept |= 1u32 << id;
        live[id as usize] = false;
    }
    for (e, c) in choice.iter_mut().enumerate().take(ne as usize) {
        if ((kept >> (e as u32 / gs)) & 1) == 0 {
            *c = f64::NEG_INFINITY;
        }
    }
}

/// One row: sigmoid + bias, keep_groups, top-k (ties to lower id),
/// renormalized; returns how many picks are real.
///
/// Upstream: `route.zig:122  pub fn selectF32`.
pub fn select_f32(logits: &[f32], bias: &[f32], out: &mut [Pick], s: Shape) -> u32 {
    let ne = s.experts as usize;
    let mut score = [0.0f32; MAX_EXPERTS];
    let mut choice = [0.0f32; MAX_EXPERTS];
    for e in 0..ne {
        score[e] = sigmoid_f32(logits[e]);
        choice[e] = score[e] + bias[e];
    }
    if s.n_group > 1 {
        keep_groups(&mut choice[..ne], s.experts, s.n_group, s.topk_group);
    }
    let mut total: f32 = 0.0;
    let mut n: u32 = 0;
    while n < s.topk {
        let mut mx = f32::NEG_INFINITY;
        let mut id = ne;
        for (e, &c) in choice[..ne].iter().enumerate() {
            if c > mx || (c == mx && e < id) {
                mx = c;
                id = e;
            }
        }
        if id == ne {
            break;
        }
        out[n as usize] = Pick {
            id: id as u32,
            wt: score[id],
        };
        total += out[n as usize].wt;
        // NaN, not -inf: a picked -inf slot would match the next -inf tie and
        // repeat the id.
        choice[id] = f32::NAN;
        n += 1;
    }
    let den = total + 1e-20;
    for p in &mut out[..n as usize] {
        p.wt = (p.wt / den) * s.scale;
    }
    for p in &mut out[n as usize..s.topk as usize] {
        *p = EMPTY;
    }
    n
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick64 {
    pub id: u32,
    pub wt: f64,
}

pub const EMPTY64: Pick64 = Pick64 { id: 0, wt: 0.0 };

/// Float64 reference of the same routing (ling_forward.py), same ties and
/// `empty` picks. Returns how many are real.
///
/// Upstream: `route.zig:157  pub fn selectF64`.
pub fn select_f64(logits: &[f32], bias: &[f32], out: &mut [Pick64], s: Shape) -> u32 {
    let ne = s.experts as usize;
    let mut score = [0.0f64; MAX_EXPERTS];
    let mut choice = [0.0f64; MAX_EXPERTS];
    for e in 0..ne {
        score[e] = sigmoid_f64(f64::from(logits[e]));
        choice[e] = score[e] + f64::from(bias[e]);
    }
    if s.n_group > 1 {
        keep_groups_f64(&mut choice[..ne], s.experts, s.n_group, s.topk_group);
    }
    let mut total: f64 = 0.0;
    let mut n: u32 = 0;
    while n < s.topk {
        let mut mx = f64::NEG_INFINITY;
        let mut id = ne;
        for (e, &c) in choice[..ne].iter().enumerate() {
            if c > mx || (c == mx && e < id) {
                mx = c;
                id = e;
            }
        }
        if id == ne {
            break;
        }
        out[n as usize] = Pick64 {
            id: id as u32,
            wt: score[id],
        };
        total += out[n as usize].wt;
        choice[id] = f64::NAN;
        n += 1;
    }
    let den = total + 1e-20;
    for p in &mut out[..n as usize] {
        p.wt = (p.wt / den) * f64::from(s.scale);
    }
    for p in &mut out[n as usize..s.topk as usize] {
        *p = EMPTY64;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(experts: u32, topk: u32, n_group: u32, topk_group: u32, scale: f32) -> Shape {
        Shape {
            experts,
            topk,
            n_group,
            topk_group,
            scale,
        }
    }

    /// Mirrors route.zig:213: tiny's 8 groups of 16 keeping 4: experts outside
    /// the kept groups never win.
    #[test]
    fn tinys_8_groups_of_16_keeping_4_experts_outside_the_kept_groups_never_win() {
        let s = shape(128, 8, 8, 4, 2.5);
        let mut logits = [0.0f32; 128];
        let bias = [0.0f32; 128];
        for (i, g) in [0u32, 2, 4, 7].into_iter().enumerate() {
            logits[(g * 16) as usize] = 8.0 - i as f32;
            logits[(g * 16 + 1) as usize] = 7.0 - i as f32;
        }
        let mut out = [EMPTY; 8];
        select_f32(&logits, &bias, &mut out, s);
        let mut seen = [false; 8];
        for p in out {
            let g = (p.id / 16) as usize;
            assert!(g == 0 || g == 2 || g == 4 || g == 7);
            seen[g] = true;
        }
        assert!(seen[0] && seen[2] && seen[4] && seen[7]);
    }

    /// Mirrors route.zig:233: ties on group scores keep the lower group.
    #[test]
    fn ties_on_group_scores_keep_the_lower_group() {
        let s = shape(8, 2, 4, 1, 1.0);
        let logits = [3.0f32, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let bias = [0.0f32; 8];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(0, out[0].id / 2);
        assert_eq!(0, out[1].id / 2);
    }

    /// Mirrors route.zig:244: ties on expert scores keep the lower id.
    #[test]
    fn ties_on_expert_scores_keep_the_lower_id() {
        let s = shape(8, 2, 1, 1, 1.0);
        let logits = [0.5f32; 8];
        let bias = [0.0f32; 8];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(0, out[0].id);
        assert_eq!(1, out[1].id);
    }

    /// Mirrors route.zig:254: n_group 1 skips keep_groups: the global top-k
    /// win.
    #[test]
    fn n_group_1_skips_keep_groups_the_global_top_k_win() {
        let s = shape(8, 2, 1, 1, 1.0);
        let logits = [0.0f32, 0.0, 0.0, 9.0, 0.0, 8.0, 0.0, 0.0];
        let bias = [0.0f32; 8];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(3, out[0].id);
        assert_eq!(5, out[1].id);
    }

    /// Mirrors route.264: flash's 8 groups of 64 (the whole-column branch)
    /// keep 4.
    #[test]
    fn flashs_8_groups_of_64_keep_4() {
        let s = shape(512, 8, 8, 4, 2.5);
        let mut logits = [0.0f32; 512];
        let bias = [0.0f32; 512];
        for g in [1u32, 3, 5, 7] {
            for j in 0..64 {
                logits[(g * 64) as usize + j] = 5.0;
            }
        }
        let mut out = [EMPTY; 8];
        select_f32(&logits, &bias, &mut out, s);
        for p in out {
            let g = p.id / 64;
            assert!(g == 1 || g == 3 || g == 5 || g == 7);
        }
    }

    /// Mirrors route.279: weights are the sigmoid scores renormalized times
    /// scale.
    #[test]
    fn weights_are_the_sigmoid_scores_renormalized_times_scale() {
        let s = shape(4, 2, 1, 1, 2.0);
        let logits = [0.0f32, 1.0, 2.0, 3.0];
        let bias = [0.0f32; 4];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(3, out[0].id);
        assert_eq!(2, out[1].id);
        let a = sigmoid_f32(3.0);
        let b = sigmoid_f32(2.0);
        let want0 = (a / (a + b + 1e-20)) * 2.0;
        let want1 = (b / (a + b + 1e-20)) * 2.0;
        assert!((out[0].wt - want0).abs() < 1e-6);
        assert!((out[1].wt - want1).abs() < 1e-6);
    }

    /// Mirrors route.295: float64 reference keeps the same picks as the fp32
    /// formula on tiny's shape.
    #[test]
    fn float64_reference_keeps_the_same_picks_as_the_fp32_formula_on_tinys_shape() {
        let s = shape(128, 8, 8, 4, 2.5);
        let mut logits = [0.0f32; 128];
        let mut bias = [0.0f32; 128];
        // Deterministic generator in place of Zig's DefaultPrng seed 1: any
        // bounded random row pins the two formulas against each other.
        let mut state: u64 = 0x9e3779b97f4a7c15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for (l, b) in logits.iter_mut().zip(bias.iter_mut()) {
            *l = next() * 4.0 - 2.0;
            *b = next() - 0.5;
        }
        let mut a = [EMPTY; 8];
        let mut b = [EMPTY64; 8];
        select_f32(&logits, &bias, &mut a, s);
        select_f64(&logits, &bias, &mut b, s);
        for (p, q) in a.into_iter().zip(b) {
            assert_eq!(p.id, q.id);
            assert!((f64::from(p.wt) - q.wt).abs() < 1e-6);
        }
    }

    /// Mirrors route.315: nonzero bias: weights are sigmoid(logit), not
    /// choice, with a hand-computed pair.
    #[test]
    fn nonzero_bias_weights_are_sigmoid_logit_not_choice() {
        let s = shape(2, 2, 1, 1, 1.0);
        let logits = [0.0f32, 1.0];
        let bias = [0.4f32, 0.0];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(0, out[0].id);
        assert_eq!(1, out[1].id);
        assert!((out[0].wt - 0.406_154_5).abs() < 1e-6);
        assert!((out[1].wt - 0.593_845_5).abs() < 1e-6);
    }

    /// Mirrors route.328: group score is the top-2 sum: top-1 ranking
    /// disagrees.
    #[test]
    fn group_score_is_the_top_2_sum_top_1_ranking_disagrees() {
        let s = shape(8, 2, 4, 1, 1.0);
        let logits = [4.0f32, -4.0, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0];
        let bias = [0.0f32; 8];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(1, out[0].id / 2);
        assert_eq!(1, out[1].id / 2);
    }

    /// Mirrors route.339: a 5th group does not win a pick when keep is 4.
    #[test]
    fn a_5th_group_does_not_win_a_pick_when_keep_is_4() {
        let s = shape(16, 4, 8, 4, 1.0);
        let mut logits = [0.0f32; 16];
        let bias = [0.0f32; 16];
        for g in 0..4usize {
            logits[g * 2] = 2.0;
            logits[g * 2 + 1] = 2.0;
        }
        logits[8] = 8.0;
        let mut out = [EMPTY; 4];
        select_f32(&logits, &bias, &mut out, s);
        for p in out {
            assert_ne!(p.id, 8);
        }
    }

    /// Mirrors route.353: negative kept choices still beat masked experts.
    #[test]
    fn negative_kept_choices_still_beat_masked_experts() {
        let s = shape(4, 2, 2, 1, 1.0);
        let logits = [2.0f32, 2.0, 0.0, 0.0];
        let bias = [-2.0f32, -2.0, -3.0, -3.0];
        let mut out = [EMPTY; 2];
        select_f32(&logits, &bias, &mut out, s);
        assert_eq!(0, out[0].id);
        assert_eq!(1, out[1].id);
    }

    fn expect_distinct(out: &[Pick]) {
        for i in 0..out.len() {
            for j in 0..i {
                assert_ne!(out[i].id, out[j].id);
            }
        }
    }

    /// Mirrors route.367: a NaN as the last expert of a winning group does not
    /// drop that group.
    #[test]
    fn a_nan_as_the_last_expert_of_a_winning_group_does_not_drop_that_group() {
        let s = shape(128, 8, 8, 4, 2.5);
        let mut logits = [0.0f32; 128];
        let bias = [0.0f32; 128];
        logits[0] = 2.0;
        logits[1] = 2.0;
        logits[15] = f32::NAN;
        let mut out = [EMPTY; 8];
        select_f32(&logits, &bias, &mut out, s);
        for (k, p) in out.iter().enumerate() {
            assert_eq!(k as u32, p.id);
        }
    }

    /// Mirrors route.379: ids in a row are distinct, including all-NaN and one
    /// finite per group.
    #[test]
    fn ids_in_a_row_are_distinct_including_all_nan_and_one_finite_per_group() {
        let s = shape(128, 8, 8, 4, 2.5);
        let bias = [0.0f32; 128];
        let mut out = [EMPTY; 8];
        let mut out64 = [EMPTY64; 8];
        let all_nan = [f32::NAN; 128];
        let n = select_f32(&all_nan, &bias, &mut out, s);
        expect_distinct(&out[..n as usize]);
        let n = select_f64(&all_nan, &bias, &mut out64, s);
        for i in 0..n as usize {
            for j in 0..i {
                assert_ne!(out64[i].id, out64[j].id);
            }
        }
        let mut one = [f32::NAN; 128];
        for g in 0..8usize {
            one[g * 16 + 3] = 1.0;
        }
        let n = select_f32(&one, &bias, &mut out, s);
        expect_distinct(&out[..n as usize]);
        let n = select_f64(&one, &bias, &mut out64, s);
        for i in 0..n as usize {
            for j in 0..i {
                assert_ne!(out64[i].id, out64[j].id);
            }
        }
        for p in &out[..4] {
            assert!(p.id % 16 == 3 && p.id / 16 < 4);
        }
    }

    /// Mirrors route.394: equal tiny scores renormalize to 0.3125; all -100
    /// stays 0.
    #[test]
    fn equal_tiny_scores_renormalize_to_03125_and_all_100_stays_0() {
        let s = shape(128, 8, 8, 4, 2.5);
        let bias = [0.0f32; 128];
        let mut out = [EMPTY; 8];
        let ten = [-10.0f32; 128];
        select_f32(&ten, &bias, &mut out, s);
        for p in out {
            assert!((p.wt - 0.3125).abs() < 1e-5);
        }
        let dead = [-100.0f32; 128];
        select_f32(&dead, &bias, &mut out, s);
        for p in out {
            assert!(p.wt.abs() < 1e-6);
        }
    }

    /// Mirrors route.406: with every group kept or one group, an all-NaN row
    /// is all empty picks in both references.
    #[test]
    fn with_every_group_kept_or_one_group_an_all_nan_row_is_all_empty_picks() {
        let bias = [0.0f32; 128];
        let all_nan = [f32::NAN; 128];
        let mut out = [EMPTY; 8];
        let mut out64 = [EMPTY64; 8];
        for s in [
            shape(128, 8, 1, 1, 2.5),
            shape(128, 8, 8, 8, 2.5),
        ] {
            assert_eq!(0, select_f32(&all_nan, &bias, &mut out, s));
            assert_eq!(0, select_f64(&all_nan, &bias, &mut out64, s));
            for p in out {
                assert_eq!(EMPTY, p);
            }
            for q in out64 {
                assert_eq!(EMPTY64, q);
            }
        }
    }

    /// Mirrors route.424: three usable experts under top-k 8: three real picks
    /// with all the weight, then five empty.
    #[test]
    fn three_usable_experts_under_top_k_8_three_real_picks_with_all_the_weight_then_five_empty() {
        let s = shape(128, 8, 1, 1, 2.5);
        let mut logits = [f32::NAN; 128];
        let bias = [0.0f32; 128];
        logits[90] = 1.0;
        logits[7] = 2.0;
        logits[64] = 0.0;
        let mut out = [EMPTY; 8];
        let mut out64 = [EMPTY64; 8];
        assert_eq!(3, select_f32(&logits, &bias, &mut out, s));
        assert_eq!(3, select_f64(&logits, &bias, &mut out64, s));
        let mut sum = 0.0f32;
        for ((p, q), id) in out[..3]
            .iter()
            .zip(&out64[..3])
            .zip([7u32, 90, 64])
        {
            assert_eq!(id, p.id);
            assert_eq!(id, q.id);
            assert!((f64::from(p.wt) - q.wt).abs() < 1e-6);
            sum += p.wt;
        }
        assert!((sum - 2.5).abs() < 1e-5);
        for p in &out[3..] {
            assert_eq!(EMPTY, *p);
        }
        for q in &out64[3..] {
            assert_eq!(EMPTY64, *q);
        }
    }

    /// Mirrors route.459: Shape.check refuses what config.parse refuses.
    #[test]
    fn shape_check_refuses_what_config_parse_refuses() {
        let ok = shape(128, 8, 8, 4, 1.0);
        ok.check().unwrap();
        let bounds = [
            shape(513, 8, 1, 1, 1.0),
            shape(128, 0, 8, 4, 1.0),
            shape(128, 32, 1, 1, 1.0),
            shape(4, 6, 1, 1, 1.0),
            shape(128, 8, 0, 1, 1.0),
            shape(132, 8, 33, 4, 1.0),
            shape(120, 8, 16, 4, 1.0),
            shape(128, 8, 8, 0, 1.0),
            shape(128, 8, 8, 9, 1.0),
            shape(128, 8, 32, 1, 1.0),
        ];
        for s in bounds {
            assert_eq!(Err(Error::Bounds), s.check());
        }
        assert_eq!(
            Err(Error::GroupOfOne),
            shape(16, 4, 16, 8, 1.0).check()
        );
        assert_eq!(
            Err(Error::OnePick),
            shape(128, 1, 8, 4, 1.0).check()
        );
    }

    /// Mirrors route.479: a +inf and a -inf bias in one group are refused;
    /// apart, or with one group, they pass.
    #[test]
    fn a_posinf_and_a_neginf_bias_in_one_group_are_refused() {
        let s = shape(8, 2, 4, 2, 1.0);
        let inf = f32::INFINITY;
        assert_eq!(
            Err(Error::InfiniteBiasPair),
            check_bias(&[0.0, 0.0, inf, -inf, 0.0, 0.0, 0.0, 0.0], s)
        );
        check_bias(&[inf, 0.0, -inf, 0.0, inf, inf, -inf, -inf], s).unwrap();
        check_bias(
            &[0.0, 0.0, inf, -inf, 0.0, 0.0, 0.0, 0.0],
            shape(8, 2, 1, 1, 1.0),
        )
        .unwrap();
    }
}
