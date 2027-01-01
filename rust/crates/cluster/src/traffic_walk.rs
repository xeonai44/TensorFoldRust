//! The `traffic.zig` round-collective walk over the ported planner and traffic
//! model.
//!
//! Mirrors `zig/src/cluster/traffic.zig:107`, which was the one unmirrored
//! host walk in an otherwise ported module (`crates/cluster/src/traffic.rs`
//! carries no test module). Test-only: no production behaviour changes.

use crate::model;
use crate::node;
use crate::plan::{self, MlaSplit, Options};
use crate::traffic::{self, Shape};

/// Mirrors `traffic.zig:107` "K3 at 32 rows: reduce-scatter and all-gather
/// win with polled hand-offs, one-shot with event wakes".
#[test]
fn k3_at_32_rows_reduce_scatter_and_all_gather_win_with_polled_hand_offs_one_shot_with_event_wakes()
{
    let c = plan::testing::k3();
    let s = model::k3();
    let nodes = plan::testing::four(512 * node::GIB, [0; 4]);
    let p = plan::plan(&c, &s, &nodes, Options::default()).expect("default plan");
    let polled = traffic::round(
        &p,
        &s,
        Shape {
            rows: 32,
            prompt: 0,
            residual: 2,
        },
        traffic::TB5_POLLED,
    );
    let evented = traffic::round(
        &p,
        &s,
        Shape {
            rows: 32,
            prompt: 0,
            residual: 2,
        },
        traffic::TB5_EVENT,
    );
    assert_eq!(polled.reduce_scatters, 93 * 2);
    assert_eq!(evented.reduce_scatters, 0);
    assert_eq!(polled.steps, 93 * 4 + 92 * 2 + 2);
    assert!(polled.ms < 20.0 && evented.ms > 50.0 && polled.sent < evented.sent);
    let one = traffic::round(
        &p,
        &s,
        Shape {
            rows: 1,
            prompt: 0,
            residual: 2,
        },
        traffic::TB5_POLLED,
    );
    assert_eq!(one.reduce_scatters, 0);
    let chunk = traffic::round(
        &p,
        &s,
        Shape {
            rows: 32,
            prompt: 512,
            residual: 2,
        },
        traffic::TB5_POLLED,
    );
    assert!(chunk.largest <= traffic::MAX_WRITE && chunk.ms > polled.ms);
    let wide = traffic::round(
        &p,
        &s,
        Shape {
            rows: 128,
            prompt: 0,
            residual: 2,
        },
        traffic::TB5_POLLED,
    );
    assert_eq!(wide.largest, traffic::MAX_WRITE);
    let streams = plan::plan(
        &c,
        &s,
        &nodes,
        Options {
            mla: MlaSplit::Streams,
            ..Options::default()
        },
    )
    .expect("streams plan");
    let dp = traffic::round(
        &streams,
        &s,
        Shape {
            rows: 32,
            prompt: 0,
            residual: 2,
        },
        traffic::TB5_POLLED,
    );
    assert!(dp.sent < polled.sent && dp.steps < polled.steps);
}
