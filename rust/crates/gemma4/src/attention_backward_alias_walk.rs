//! Input-alias finite-difference walk of the host Gemma attention adjoint.
//!
//! Mirrors `zig/src/families/gemma4/attention_backward_test.zig:142`
//! test "Gemma backward: input aliases keep distinct K V adjoints and
//! combine by the chain rule", which the earlier port skipped with the
//! output-alias checks: safe Rust permits two immutable `&[T]` inputs to
//! share one slice (only `&mut` output aliasing stays impossible), so the
//! k == v input-alias walk ports directly over distinct `dk`/`dv` outputs.

use crate::attention_backward::{Row, Shape, backward};
use crate::attention_backward_reference as r;

const SMALL: Shape = Shape {
    rows: 3,
    heads: 4,
    kv: 2,
    width: 4,
    capacity: 8,
    first: 0,
    ring: false,
};

const LINEAR_ROWS: [Row; 3] = [
    Row { begin: 0, end: 2 },
    Row { begin: 2, end: 6 },
    Row { begin: 4, end: 7 },
];

/// Upstream `Grad(f64)` over a `Point`: f64 copies of the point's inputs
/// and zeroed adjoints (`attention_backward_test.zig:6-30`).
struct Grad {
    q: Vec<f64>,
    k: Vec<f64>,
    dy: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
}

impl Grad {
    fn new(p: &r::Point) -> Grad {
        Grad {
            q: p.q.clone(),
            k: p.k.clone(),
            dy: p.dy.clone(),
            dq: vec![0.0; p.q.len()],
            dk: vec![0.0; p.k.len()],
            dv: vec![0.0; p.v.len()],
        }
    }
}

/// Mirrors `attention_backward_test.zig:142` test "Gemma backward: input
/// aliases keep distinct K V adjoints and combine by the chain rule".
#[test]
fn input_aliases_keep_distinct_k_v_adjoints_and_combine_by_the_chain_rule() {
    let mut p = r::Point::init(SMALL, &LINEAR_ROWS).unwrap();
    // upstream: @memcpy(p.v, p.k)
    p.v.clone_from(&p.k);
    let mut g = Grad::new(&p);
    // upstream: backward(f64, allocator, small, p.rows, g.q, g.k, g.k, g.dy, g.dq, g.dk, g.dv)
    backward(
        SMALL, &p.rows, &g.q, &g.k, &g.k, &g.dy, &mut g.dq, &mut g.dk, &mut g.dv,
    )
    .unwrap();
    for i in 0..p.k.len() {
        let saved = p.k[i];
        // upstream: 0x1p-15
        let step = 1.0 / 32768.0;
        // both k and v move together: the finite difference is d/dk + d/dv
        p.k[i] = saved + step;
        p.v[i] = saved + step;
        let plus = p.loss().unwrap();
        p.k[i] = saved - step;
        p.v[i] = saved - step;
        let slope = (plus - p.loss().unwrap()) / (2.0 * step);
        p.k[i] = saved;
        p.v[i] = saved;
        let mut check = r::Check::default();
        check.check::<f64>(slope, g.dk[i] + g.dv[i]).unwrap();
    }
}
