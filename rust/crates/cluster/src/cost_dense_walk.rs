//! Host walk for a dense round's cost.
//!
//! Mirrors `zig/src/cluster/cost_test.zig:99` test "a dense round reads
//! weights and caches without expert cost" over a one-tensor dense
//! checkpoint.

use crate::budget;
use crate::checkpoint::{Checkpoint, DType, File, Tensor};
use crate::cost::{self, Round};
use crate::model;
use crate::node;
use crate::plan;
use crate::roles;
use crate::traffic;

#[test]
fn a_dense_round_reads_weights_and_caches_without_expert_cost() {
    let s = model::Shape {
        hidden: 128,
        layers: 1,
        heads: 8,
        kv_heads: 8,
        head_dim: 16,
        inter: 256,
        ..model::Shape::default()
    };
    let nodes = [plan::testing::studio(0, 128 * node::GIB, 0)];
    let tensors = [Tensor {
        name: "model.layers.0.mlp.down_proj.weight".to_string(),
        file: 0,
        start: 0,
        bytes: 128 * 256 * 2,
        dtype: DType::Bf16,
        rank: 2,
        shape: [128, 256, 0, 0],
        class: roles::Class {
            role: roles::Role::DenseRow,
            layer: Some(0),
            expert: None,
        },
    }];
    let files = [File {
        name: "model.safetensors".to_string(),
        size: 128 * 256 * 2,
        sha256: None,
    }];
    let ck = Checkpoint {
        files: files.to_vec(),
        tensors: tensors.to_vec(),
    };
    let p = plan::plan(
        &ck,
        &s,
        &nodes,
        plan::Options {
            context: 2048,
            ..plan::Options::default()
        },
    )
    .expect("the dense plan");
    let ns = budget::needs(&p, &ck, &s);
    for r in [
        Round {
            rows: 1,
            ..Round::default()
        },
        Round {
            rows: 32,
            streams: 32,
            prompt: 512,
            ..Round::default()
        },
    ] {
        let c = cost::round(
            &p,
            &ns,
            &s,
            r,
            traffic::TB5_POLLED,
            cost::Efficiency::default(),
        );
        assert_eq!(128 * 256 * 2, c.dense_bytes);
        assert_eq!(0, c.expert_bytes);
        assert_eq!(0.0, c.distinct);
        assert_eq!(0.0, c.expert_ms);
        assert!(c.cache_bytes > 0 && c.flops > 0.0);
        assert!(c.total_ms.is_finite() && c.total_ms > 0.0);
        assert!(c.tokens_per_second(1.0).is_finite() && c.tokens_per_second(1.0) > 0.0);
    }
}
