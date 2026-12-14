//! A pocket lesson's read phase: its examples side by side through the
//! trainer, each row's slot inputs labelled.
//!
//! Partial port of `zig/src/living/pocket_read.zig` (232 lines): the row
//! planning and keeping. `again` and `once` follow with the trainer's taps.

use crate::lesson_examples::Example;
use crate::pocket::{Buffers, Key, Label};
use crate::pocket_fit::Kind;

/// Every third row of another prompt is one the fact's neurons stay silent
/// on.
///
/// Upstream: `pocket_read.zig:13  const stride`.
const STRIDE: usize = 3;

/// A read row: its place in its example and what it is to the fact.
///
/// Upstream: `pocket_read.zig:121  const Row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub row: u32,
    pub l: Label,
}

/// The trainer surface a read phase uses.
pub trait ReadTrainer {
    /// The rows staged for `layer` at read row `row`, as the forward
    /// normalized them.
    fn normed(&self, layer: usize, row: usize) -> &[u16];
}

/// Plans one example's read rows: its reply, subject and value rows, then
/// the rows to stay silent on, appending their labels to `out`.
///
/// Upstream: `pocket_read.zig:172  fn plan`.
pub fn plan(
    p: &mut Buffers,
    ex: &Example<'_>,
    kind: Kind,
    which: u32,
    from: usize,
    every: usize,
    out: &mut Vec<Row>,
) {
    let own = kind != Kind::Steady;
    // the fact's own subjects and the tokens before them: another prompt
    // naming the same is where its neurons may fire
    let subject = if own && p.split[1] > 0 {
        crate::pocket::subject_row(ex)
    } else {
        None
    };
    if let Some(r) = subject {
        if !p.subjects.contains(&ex.ids[r]) {
            p.subjects.push(ex.ids[r]);
        }
        if r > 0 && !p.leads.contains(&ex.ids[r - 1]) {
            p.leads.push(ex.ids[r - 1]);
        }
    }
    // its value row: the fact's own where the value comes, another answer's
    // (an earlier fact's) one to stay silent on
    let value = if p.split[2] > 0 {
        crate::pocket::value_row(ex)
    } else {
        None
    };
    out.push(Row {
        row: ex.decide,
        l: Label {
            kind,
            key: Some(Key::Reply),
            ex: which,
            row: ex.decide,
        },
    });
    if let Some(r) = subject {
        out.push(Row {
            row: r as u32,
            l: Label {
                kind,
                key: Some(Key::Subject),
                ex: which,
                row: r as u32,
            },
        });
    }
    if let Some(r) = value {
        out.push(Row {
            row: r as u32,
            l: if own {
                Label {
                    kind,
                    key: Some(Key::Value),
                    ex: which,
                    row: r as u32,
                }
            } else {
                Label {
                    kind: Kind::Other,
                    key: None,
                    ex: which,
                    row: r as u32,
                }
            },
        });
    }
    // rows to stay silent on: all of its own examples', every third of
    // others' (every `every`-th of a conversation)
    let mut r = if every > 0 { 0 } else { from };
    while r < ex.ids.len() - 1 {
        if r == ex.decide as usize || subject == Some(r) || value == Some(r) {
            r += 1;
            continue;
        }
        let named = p.split[1] > 0 && p.subjects.contains(&ex.ids[r]);
        // a conversation's row, read only every `every`-th
        let before = r < from;
        if named
            && (own
                || !p.strict
                || (!p.silencing && r > 0 && p.leads.contains(&ex.ids[r - 1])))
        {
            // the fact's own subject (in its examples, or after the token its
            // questions put first): left free
            out.push(Row {
                row: r as u32,
                l: Label {
                    kind: Kind::None,
                    key: Some(Key::Subject),
                    ex: which,
                    row: r as u32,
                },
            });
        } else if if before {
            named || r % every == 0
        } else {
            own || named || r % STRIDE == 0
        } {
            out.push(Row {
                row: r as u32,
                l: Label {
                    kind: Kind::Other,
                    key: None,
                    ex: which,
                    row: r as u32,
                },
            });
        }
        r += 1;
    }
}

/// Stages one labelled row: every learned layer's normalized inputs, then
/// the label.
///
/// Upstream: `pocket_read.zig:200  fn keep`.
pub fn keep<T: ReadTrainer>(p: &mut Buffers, t: &T, r: usize, l: Label) {
    for i in 0..p.moe.len() {
        let layer = p.moe[i];
        p.rows.extend_from_slice(t.normed(layer, r));
    }
    p.labels.push(l);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Taps {
        normed: Vec<u16>,
    }

    impl ReadTrainer for Taps {
        fn normed(&self, _layer: usize, row: usize) -> &[u16] {
            &self.normed[row..row + 1]
        }
    }

    /// Upstream's read walk needs the full owner; this one pins the planned
    /// rows and the kept labels.
    #[test]
    fn the_rows_are_planned_and_kept() {
        let ids = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let ex = Example {
            ids: &ids,
            start: 6,
            decide: 5,
            subject: 2,
            value: 5,
            ..Example::default()
        };
        let mut p = Buffers::new(1, 1, 1);
        p.moe.push(0);
        p.split = [6, 2, 4];
        let mut rows = Vec::new();
        plan(&mut p, &ex, Kind::Fact, 0, 0, 0, &mut rows);
        // the reply, the subject and the value, then each other row once
        assert_eq!(
            rows.iter().map(|r| (r.row, r.l.kind, r.l.key)).collect::<Vec<_>>(),
            [
                (5, Kind::Fact, Some(Key::Reply)),
                (2, Kind::Fact, Some(Key::Subject)),
                (5, Kind::Fact, Some(Key::Value)),
                (0, Kind::Other, None),
                (1, Kind::Other, None),
                (3, Kind::Other, None),
                (4, Kind::Other, None),
                (6, Kind::Other, None),
            ]
        );
        assert_eq!(p.subjects, [2]);
        assert_eq!(p.leads, [1]);
        let t = Taps {
            normed: vec![7u16; 8],
        };
        keep(&mut p, &t, 0, rows[0].l);
        assert_eq!(p.labels.len(), 1);
        assert_eq!(p.rows, [7u16]);
    }
}
