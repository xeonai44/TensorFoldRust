//! The prompt-path oracle (prompt_reference.zig) on exactly-representable
//! cases and tiny composite runs.
//!
//! Upstream has no walk for this file; the port adds these, pinning the
//! bf16 rounding and both sum precisions.

use tensorfold_core::bf16_round;
use tensorfold_h3::picture_prompt as rules;
use tensorfold_h3::prompt_reference as pr;

const H: usize = 128;
const D: usize = rules::HEAD_DIM;

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn tiny_text() -> rules::Text {
    rules::Text {
        hidden: H,
        heads: 1,
        kv_heads: 1,
        ffn: H,
        vocab: 4,
        layers: 1,
        eps: 1e-6,
        theta: 5e6,
        sections: [1, 1, 1],
    }
}

/// A one-layer text model whose tensors are all ones.
struct Tiny {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    embed: Vec<f32>,
}

impl Tiny {
    fn new() -> Tiny {
        Tiny {
            norm1: ones(H),
            norm2: ones(H),
            q: ones(H * H),
            k: ones(H * H),
            v: ones(H * H),
            o: ones(H * H),
            q_norm: ones(D),
            k_norm: ones(D),
            gate: ones(H * H),
            up: ones(H * H),
            down: ones(H * H),
            embed: ones(4 * H),
        }
    }

    fn layer(&self) -> pr::Layer<'_> {
        rules::Layer {
            norm1: &self.norm1,
            norm2: &self.norm2,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            o: &self.o,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            gate: &self.gate,
            up: &self.up,
            down: &self.down,
        }
    }
}

/// A gemm of integers is exact in both sum precisions, with and without a
/// bias (prompt_reference.zig:21).
#[test]
fn gemm_of_integers_is_exact_in_both_precisions() {
    let x = [1f32, 2.0, 3.0, 4.0];
    let w = [1f32, 1.0, 1.0, 1.0];
    for bias in [None, Some(&[0.5f32, -0.5][..])] {
        let mut a = [0f32; 4];
        pr::gemm::<f64>(&x, &w, bias, &mut a, 2, 2, 2);
        let mut b = [0f32; 4];
        pr::gemm::<f32>(&x, &w, bias, &mut b, 2, 2, 2);
        assert_eq!(a, b);
        assert_eq!(
            a,
            match bias {
                Some(_) => [3.5, 2.5, 7.5, 6.5],
                None => [3.0, 3.0, 7.0, 7.0],
            }
        );
    }
}

/// A norm of equal values by one weights is one, in both modes
/// (prompt_reference.zig:43).
#[test]
fn norm_of_equal_values_by_one_weights_is_one() {
    let x = [2f32, 2.0];
    let w = [1f32, 1.0];
    for mode in [pr::Mode::Qwen, pr::Mode::H3] {
        let mut y = [0f32; 2];
        pr::norm::<f64>(&x, &w, &mut y, 2, 0.0, mode);
        assert_eq!(y, [1.0, 1.0]);
    }
    let mut y = [0f32; 2];
    pr::norm::<f64>(&[1.0, 1.0], &[0.5, 0.5], &mut y, 2, 0.0, pr::Mode::H3);
    assert_eq!(y, [0.5, 0.5]);
}

/// One attention row over one key is the value itself when the values are
/// bf16-exact; a causal second row sees both (prompt_reference.zig:72).
#[test]
fn attention_one_row_is_the_value_and_a_causal_second_row_sees_both() {
    let q = [1f32; 2 * D];
    let k = [1f32; 2 * D];
    let v: Vec<f32> = (0..2 * D).map(|i| (i % 100) as f32).collect();
    let h = pr::Heads {
        count: 1,
        row: D,
        head: D,
    };
    let mut o = [0f32; 2 * D];
    pr::attention::<f64>(&q, h, &k, &v, h, &mut o, 2, true);
    // row 0: one key, so softmax is one: the value
    assert_eq!(o[..D], v[..D]);
    // row 1: two equal keys, so the mean, rounded once
    for c in 0..D {
        let mean = (f64::from(v[c]) + f64::from(v[D + c])) / 2.0;
        assert_eq!(o[D + c], bf16_round::round32(mean as f32));
    }
}

/// The activation rounds as its mode does (prompt_reference.zig:101).
#[test]
fn glu_rounds_as_its_mode_does() {
    let g = [0f32, 0.0];
    let v = [2f32, 3.0];
    let mut o = [0f32; 2];
    pr::glu::<f64>(&g, &v, &mut o, 1, 2, 2, 2, pr::Mode::Qwen);
    assert_eq!(o, [0.0, 0.0]);
    pr::glu::<f64>(&g, &v, &mut o, 1, 2, 2, 2, pr::Mode::H3);
    assert_eq!(o, [0.0, 0.0]);
}

/// The residual add rounds once in f64 (prompt_reference.zig:113).
#[test]
fn add_rounds_once() {
    let mut x = [1f32, 2.0];
    pr::add(&mut x, &[1.0, 1.0]);
    assert_eq!(x, [2.0, 3.0]);
    let mut y = [0.1f32];
    pr::add(&mut y, &[0.2]);
    assert_eq!(y[0], bf16_round::round32(0.1f32 + 0.2));
}

/// The tiny text model encodes one row, and a vision block is added after
/// layer 0 (prompt_reference.zig:140).
#[test]
fn the_tiny_text_model_encodes_one_row_and_a_vision_block_is_added() {
    let t = Tiny::new();
    let layer = t.layer();
    let g = tiny_text();
    let w = pr::Text {
        embed: &t.embed,
        layers: &[layer],
    };
    let cos = vec![0f32; 64];
    let sin = vec![0f32; 64];
    let mut plain = vec![0f32; H];
    pr::encode::<f64>(g, &w, &[0], &cos, &sin, None, &mut plain);
    assert!(plain.iter().all(|v| v.is_finite()));
    let pads = [0u32];
    // the same rows and zero deepstack rows change nothing
    let same_rows = ones(H);
    let zeros = vec![0f32; H];
    let noop = pr::Vision {
        pads: &pads,
        rows: &same_rows,
        deepstack: [&zeros, &zeros, &zeros],
    };
    let mut same = vec![0f32; H];
    pr::encode::<f64>(g, &w, &[0], &cos, &sin, Some(&noop), &mut same);
    assert_eq!(plain, same);
    // a huge DeepStack row is added after layer 0, so the rows move
    let rows = vec![2.0f32; H];
    let deep = vec![1e7f32; H];
    let vision = pr::Vision {
        pads: &pads,
        rows: &rows,
        deepstack: [&deep, &deep, &deep],
    };
    let mut seen = vec![0f32; H];
    pr::encode::<f64>(g, &w, &[0], &cos, &sin, Some(&vision), &mut seen);
    assert!(seen.iter().all(|v| v.is_finite()));
    assert_ne!(plain, seen);
}

/// The refiner runs a block and its final norm, its output the hidden width
/// (prompt_reference.zig:179).
#[test]
fn the_refiner_runs_a_block_and_its_final_norm() {
    let cond_w = ones(H * H);
    let cond_b = ones(H);
    let final_norm = ones(H);
    let norm = ones(H);
    let qkv = ones(3 * H * H);
    let q_norm = ones(D);
    let k_norm = ones(D);
    let out_w = ones(H * H);
    let fc1 = ones(2 * H * H);
    let fc2 = ones(H * H);
    let blocks: [rules::Block<&[f32]>; 1] = [rules::Block {
        norm1: &norm,
        norm2: &norm,
        qkv: &qkv,
        q_norm: &q_norm,
        k_norm: &k_norm,
        out: &out_w,
        fc1: &fc1,
        fc2: &fc2,
    }];
    let g = rules::Refiner {
        text: H,
        hidden: H,
        heads: 1,
        mlp: H,
        blocks: 1,
        eps: 1e-5,
        qk_eps: 1e-5,
        final_eps: 1e-5,
    };
    let w = pr::Refiner {
        cond_w: &cond_w,
        cond_b: &cond_b,
        final_norm: &final_norm,
        blocks: &blocks,
    };
    let rows = ones(H);
    let mut out = vec![0f32; H];
    pr::refine::<f64>(g, &w, &rows, &mut out);
    assert!(out.iter().all(|v| v.is_finite()));
}
