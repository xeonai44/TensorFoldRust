//! Key selection uses the same row metadata for dense and routed families.
//!
//! Port of `zig/src/living/pocket_selection.zig` (41 lines).

use crate::lesson_examples::Example;
use crate::pocket::{self, Buffers};

/// How many lists' rows name a subject, and how many answered rows name a
/// value.
fn counts(lists: &[&[Example<'_>]], answered: &[Example<'_>]) -> (usize, usize, usize) {
    let mut named = 0;
    let mut asked = 0;
    let mut valued = 0;
    for xs in lists {
        for ex in *xs {
            asked += 1;
            named += pocket::subject_row(ex).is_some() as usize;
        }
    }
    for ex in answered {
        valued += pocket::value_row(ex).is_some() as usize;
    }
    (named, asked, valued)
}

/// A line on the open fact's key selection.
///
/// Upstream: `pocket_selection.zig:7  pub fn log`. The crate has no logging
/// framework, so the line goes to stderr.
pub fn log(p: &Buffers, lists: &[&[Example<'_>]], answered: &[Example<'_>]) {
    let (named, asked, valued) = counts(lists, answered);
    eprintln!(
        "slide pocket: key mode {:?}, subject rows {named}/{asked}, value rows {valued}/{}, value neurons {}",
        p.mode,
        answered.len(),
        if p.valuing { "enabled" } else { "disabled" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;
    use crate::pocket::Mode;

    /// Upstream: `pocket_selection.zig:16  test "pocket selection: dense and
    /// routed families share valid zero and nonzero key allocations"`.
    #[test]
    fn dense_and_routed_families_share_key_allocations() {
        let ids = [1u32, 2, 3, 4, 5, 6, 7];
        let ex = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            value: 4,
            ..Example::default()
        };
        let cold = Example { subject: 0, ..ex };
        for f in [families::NEMOTRON_H, families::QWEN4_EXP, families::QWEN3_5] {
            let mut p = Buffers::new(2, f.neurons, 1);
            p.mode = Mode::Auto;
            p.valuing = false;
            assert_eq!(p.pick_split(&[&[cold]], &[ex]), [10, 0, 0]);
            assert_eq!(p.pick_split(&[&[ex, cold, cold]], &[ex]), [10, 0, 0]);
            assert_eq!(p.pick_split(&[&[ex, cold]], &[ex]), [5, 5, 0]);
            assert_eq!(p.pick_split(&[&[ex]], &[ex]), [0, 10, 0]);
            p.valuing = true;
            assert_eq!(p.pick_split(&[&[ex]], &[ex]), [0, 6, 4]);
            p.mode = Mode::Reply;
            assert_eq!(p.pick_split(&[&[ex]], &[ex]), [10, 0, 0]);
            p.mode = Mode::Both;
            assert_eq!(p.pick_split(&[&[ex]], &[ex]), [5, 5, 0]);
        }
        let p = Buffers::new(2, families::NEMOTRON_H.neurons, 1);
        log(&p, &[&[ex]], &[ex]);
    }
}
