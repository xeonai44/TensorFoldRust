//! The teacher-forced tie rule (#2648's): on the reference's history, a differing
//! top token passes only as a swap.
//!
//! Port of `zig/src/families/qwen3_asr/forced.zig` (151 lines).

use crate::case::Case;

/// The widest top-1/top-2 margin a swapped step may have, on either side, in logits.
pub const BAR: f32 = 0.25;

/// A step's two best tokens and the first one's lead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Top {
    pub first: u32,
    pub second: u32,
    pub margin: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Same,
    Swap,
    Fail,
}

/// Same top token, or the two tokens swapped with both margins at most `max`;
/// anything else (NaN too) fails.
/// Upstream: `forced.zig:14  pub fn judge`.
#[must_use]
pub fn judge(ours: Top, reference: Top, max: f32) -> Step {
    if ours.first == reference.first && !ours.margin.is_nan() {
        return Step::Same;
    }
    let swapped = ours.first == reference.second && ours.second == reference.first;
    if swapped && ours.margin <= max && reference.margin <= max {
        Step::Swap
    } else {
        Step::Fail
    }
}

/// The reference's step from its topk pair and its greedy id: topk may list an
/// exact tie (margin 0) either way round.
/// Upstream: `forced.zig:21  pub fn reference`.
///
/// # Errors
/// `TopIsNotGreedy` when neither ordering leads with the greedy id.
pub fn reference(first: u32, second: u32, margin: f32, greedy: u32) -> Result<Top, TopIsNotGreedy> {
    let mut r = Top {
        first,
        second,
        margin,
    };
    if r.first != greedy && r.second == greedy && r.margin == 0.0 {
        std::mem::swap(&mut r.first, &mut r.second);
    }
    if r.first == greedy {
        Ok(r)
    } else {
        Err(TopIsNotGreedy)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopIsNotGreedy;

impl std::fmt::Display for TopIsNotGreedy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TopIsNotGreedy")
    }
}

impl std::error::Error for TopIsNotGreedy {}

fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// The two best of bf16 logits, each the first of equal values (torch.argmax's
/// rule); a NaN makes the margin NaN.
/// Upstream: `forced.zig:32  pub fn top`.
#[must_use]
pub fn top(logits: &[u16]) -> Top {
    let mut a: u32 = 0;
    let mut b: Option<u32> = None;
    let mut nan = false;
    for (i, &bits) in logits.iter().enumerate() {
        let v = widen(bits);
        if v.is_nan() {
            nan = true;
        }
        if i == 0 {
            continue;
        }
        if v > widen(logits[a as usize]) {
            b = Some(a);
            a = i as u32;
        } else if b.is_none() || v > widen(logits[b.expect("runner-up") as usize]) {
            b = Some(i as u32);
        }
    }
    let second = b.unwrap_or(a);
    let m = widen(logits[a as usize]) - widen(logits[second as usize]);
    Top {
        first: a,
        second,
        margin: if nan { f32::NAN } else { m },
    }
}

/// The largest |a - b| over every column of every step, where it is, and the
/// mean |a - b|.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dist {
    pub worst: f64,
    pub step: usize,
    pub col: usize,
    pub sum: f64,
    pub n: usize,
}

impl Dist {
    /// Upstream: `forced.zig:58  pub fn add`.
    pub fn add(&mut self, step: usize, a: &[f64], b: &[f32]) {
        for (c, (&x, &y)) in a.iter().zip(b).enumerate() {
            let e = (x - f64::from(y)).abs();
            self.sum += e;
            self.n += 1;
            if e.is_nan() || e > self.worst {
                self.worst = e;
                self.step = step;
                self.col = c;
            }
        }
    }

    /// Upstream: `forced.zig:71  pub fn print`.
    pub fn print(&self, label: &str) {
        eprintln!(
            "DIST {label}: worst column {:.6} (step {}, id {}), mean {:.4} over {} logits",
            self.worst,
            self.step,
            self.col,
            self.sum / (self.n.max(1) as f64),
            self.n
        );
    }
}

/// A clip's steps against the reference's, each swap or fail printed as it is
/// met; then the FORCED line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub same: usize,
    pub swaps: usize,
    pub fails: usize,
}

impl Tally {
    /// Step k: our bf16 logits row against the case's top pair, margin and greedy id.
    /// Upstream: `forced.zig:83  pub fn step`.
    ///
    /// # Errors
    /// [`TopIsNotGreedy`] when the reference's greedy id is not its lead.
    #[allow(clippy::too_many_arguments)] // mirrors forced.zig:83's parameter list
    pub fn step(
        &mut self,
        clip: &str,
        k: usize,
        logits: &[u16],
        first: u32,
        second: u32,
        margin: f32,
        greedy: u32,
    ) -> Result<(), TopIsNotGreedy> {
        let ours = top(logits);
        let reference = reference(first, second, margin, greedy)?;
        match judge(ours, reference, BAR) {
            Step::Same => self.same += 1,
            Step::Swap => {
                self.swaps += 1;
                self.report("SWAP", clip, k, ours, reference);
            }
            Step::Fail => {
                self.fails += 1;
                self.report("FAIL", clip, k, ours, reference);
            }
        }
        Ok(())
    }

    fn report(&self, what: &str, clip: &str, k: usize, ours: Top, reference: Top) {
        eprintln!(
            "{what} {clip} step {k}: ours {} (margin {:.4}, runner-up {}), reference {} (margin {:.4}, runner-up {})",
            ours.first, ours.margin, ours.second, reference.first, reference.margin, reference.second
        );
    }

    /// Upstream: `forced.zig:95  pub fn print`.
    pub fn print(&self, clip: &str, steps: usize, note: &str) {
        eprintln!(
            "FORCED {clip}: {steps} steps, {} same top token, {} swaps within {BAR}, {} fail{note}",
            self.same, self.swaps, self.fails
        );
    }
}

/// With logits_fp32 and logits_bf16 in the case: ours (`steps`, bf16 rows) and
/// the package's bf16 to its fp32.
/// Upstream: `forced.zig:101  pub fn distances`.
///
/// # Errors
/// [`crate::case::Error::StageSize`] for mismatched lengths, or the case's own
/// stage errors.
pub fn distances(
    case: &Case,
    steps: &[u16],
    n: usize,
    vocab: usize,
) -> Result<(), crate::case::Error> {
    let fp32 = match case.floats("logits_fp32") {
        Ok(v) => v,
        // upstream returns at once when the package's fp32 stage is absent
        Err(crate::case::Error::NoSuchStage) => return Ok(()),
        Err(e) => return Err(e),
    };
    let bf16 = case.floats("logits_bf16")?;
    let want = n * vocab;
    if fp32.len() != want || bf16.len() != want || steps.len() < want {
        return Err(crate::case::Error::StageSize);
    }
    let mut ours = Dist::default();
    let mut pkg = Dist::default();
    let mut row = vec![0f64; vocab];
    for k in 0..n {
        let row_steps = &steps[k * vocab..][..vocab];
        for (r, &b) in row.iter_mut().zip(row_steps) {
            *r = f64::from(widen(b));
        }
        let target = &fp32[k * vocab..][..vocab];
        ours.add(k, &row, target);
        for (r, &b) in row.iter_mut().zip(&bf16[k * vocab..][..vocab]) {
            *r = f64::from(b);
        }
        pkg.add(k, &row, target);
    }
    ours.print("ours to the package's fp32");
    pkg.print("the package's bf16 to its fp32");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    /// Mirrors forced.zig:125 "top: the two best, the first of equals, the lead".
    #[test]
    fn top_gives_the_two_best_the_first_of_equals_and_the_lead() {
        let t = top(&[bf(1.0), bf(3.0), bf(2.5), bf(3.0)]);
        assert_eq!(
            t,
            Top {
                first: 1,
                second: 3,
                margin: 0.0
            }
        );
        assert_eq!(
            top(&[bf(4.0), bf(1.0), bf(3.5)]),
            Top {
                first: 0,
                second: 2,
                margin: 0.5
            }
        );
        assert!(top(&[bf(1.0), 0x7fc0]).margin.is_nan());
    }

    /// Mirrors forced.zig:132 "judge: a swap within 0.25 on both sides passes; a
    /// wider margin, a third token or a NaN fails".
    #[test]
    fn judge_accepts_a_swap_within_the_bar_and_refuses_other_cases() {
        let reference = Top {
            first: 10,
            second: 20,
            margin: 0.125,
        };
        assert_eq!(
            judge(
                Top {
                    first: 10,
                    second: 30,
                    margin: 3.0
                },
                reference,
                BAR
            ),
            Step::Same
        );
        assert_eq!(
            judge(
                Top {
                    first: 20,
                    second: 10,
                    margin: 0.25
                },
                reference,
                BAR
            ),
            Step::Swap
        );
        assert_eq!(
            judge(
                Top {
                    first: 20,
                    second: 10,
                    margin: 0.375
                },
                reference,
                BAR
            ),
            Step::Fail
        );
        assert_eq!(
            judge(
                Top {
                    first: 20,
                    second: 10,
                    margin: 0.0
                },
                Top {
                    first: 10,
                    second: 20,
                    margin: 0.5
                },
                BAR
            ),
            Step::Fail
        );
        assert_eq!(
            judge(
                Top {
                    first: 20,
                    second: 30,
                    margin: 0.0
                },
                reference,
                BAR
            ),
            Step::Fail
        );
        assert_eq!(
            judge(
                Top {
                    first: 30,
                    second: 10,
                    margin: 0.0
                },
                reference,
                BAR
            ),
            Step::Fail
        );
        assert_eq!(
            judge(
                Top {
                    first: 10,
                    second: 20,
                    margin: f32::NAN
                },
                reference,
                BAR
            ),
            Step::Fail
        );
    }

    /// Mirrors forced.zig:143 "reference: an exact tie listed the other way round is
    /// the greedy pick's; else the greedy id must lead".
    #[test]
    fn reference_resolves_an_exact_tie_and_requires_the_greedy_lead() {
        assert_eq!(
            reference(10, 20, 0.0, 20).unwrap(),
            Top {
                first: 20,
                second: 10,
                margin: 0.0
            }
        );
        assert_eq!(
            reference(10, 20, 0.0, 10).unwrap(),
            Top {
                first: 10,
                second: 20,
                margin: 0.0
            }
        );
        assert_eq!(reference(10, 20, 0.125, 20), Err(TopIsNotGreedy));
        assert_eq!(reference(10, 20, 0.0, 30), Err(TopIsNotGreedy));
        // as on 1.7B 1089-134686-0000 step 21: the tie decides a swap, not a fail
        let r = reference(323, 11, 0.0, 11).unwrap();
        assert_eq!(
            judge(
                Top {
                    first: 323,
                    second: 11,
                    margin: 0.25
                },
                r,
                BAR
            ),
            Step::Swap
        );
    }
}
