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

    /// Upstream: `pocket_selection.zig:16  test "pocket selection: dense and
    /// routed families share valid zero and nonzero key allocations"` needs
    /// the owner's `pickSplit` (unported); this pins the row counting it
    /// reads.
    #[test]
    fn the_key_rows_are_counted() {
        let ids = [0u32; 6];
        let ex = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            value: 4,
            ..Example::default()
        };
        let cold = Example { subject: 0, ..ex };
        let answered = [ex];
        assert_eq!(counts(&[&[ex, cold]], &answered), (1, 2, 1));
        assert_eq!(counts(&[&[cold]], &answered), (0, 1, 1));
    }
}
