//! The image decoder's host reference (image_decoder_reference.zig) on exact
//! and zero cases.
//!
//! Upstream has no walk for this file; the port adds these, pinning the
//! rounding and the tile plumbing.

use tensorfold_core::bf16_round;
use tensorfold_h3::image_decoder::{self as host, Head, Plan};
use tensorfold_h3::image_decoder_reference as r;
use tensorfold_h3::picture_vae as vae;

fn bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| bf16_round::bits(*v)).collect()
}

/// A linear's every output is one bf16 rounding of its f64 dot plus bias,
/// for a width below the vector chunk and for an exactly-summable one
/// (image_decoder_reference.zig:58).
#[test]
fn linear_rounds_each_output_once() {
    let x = [1.0f32, 2.0, 3.0, 4.0, 0.5, -1.0, 2.0, 0.0];
    let w = bits(&[1.0, 0.5, -2.0, 1.0, 0.25, 1.0, 1.0, -0.5]);
    let b = bits(&[0.5, -1.0]);
    let mut y = [0f32; 4];
    r::linear(&x, &w, &b, 2, 2, 4, &mut y).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let mut s = 0f64;
            for k in 0..4 {
                s += f64::from(x[i * 4 + k]) * f64::from(bf16_round::value(w[j * 4 + k]));
            }
            assert_eq!(
                y[i * 2 + j],
                bf16_round::bf16(s + f64::from(bf16_round::value(b[j]))) as f32
            );
        }
    }
    // 16 values of 0.5 times 1: 8 exactly, whatever the lane order
    let x = [0.5f32; 16];
    let w = bits(&[1.0; 16]);
    let b = bits(&[0.0]);
    let mut y = [0f32; 1];
    r::linear_in(&x, &w, &b, 1, 1, 16, 1, &mut y).unwrap();
    assert_eq!(y, [8.0]);
}

/// The RMS norm of a constant row by one gains is the inverse RMS, bf16.
#[test]
fn rms_of_a_constant_row_is_the_inverse_rms() {
    let x = [1f32; 1024];
    let g = bits(&[1.0; 1024]);
    let mut y = [0f32; 1024];
    r::rms(&x, &g, &mut y);
    let inv = (1.0f64 / (1.0 + f64::from(vae::EPS)).sqrt()) as f32;
    for v in y {
        assert_eq!(v, bf16_round::round32(inv));
    }
}

/// The embedder fills the cells, the registers from their table and the zero
/// token with zeros.
#[test]
fn embed_fills_cells_registers_and_zero() {
    let plan = Plan::init(1).unwrap();
    let mut weights = vec![0u16; plan.total()];
    let reg = plan.head(Head::Registers);
    weights[reg..][..vae::REGISTERS * host::WIDTH].fill(bf16_round::bits(2.0));
    let m = r::Model { w: &weights, plan };
    let latent = [0f32; host::CHANNELS];
    let n = host::tokens(1, 1).unwrap();
    let mut x = vec![0f32; n * host::WIDTH];
    r::embed(&m, &latent, 1, 1, &mut x).unwrap();
    assert_eq!(x[0], 0.0);
    for t in 1..5 {
        assert!(
            x[t * host::WIDTH..][..host::WIDTH]
                .iter()
                .all(|v| *v == 2.0)
        );
    }
    assert!(x[5 * host::WIDTH..].iter().all(|v| *v == 0.0));
    assert_eq!(
        r::embed(&m, &latent[1..], 1, 1, &mut x)
            .err()
            .map(|e| e.to_string()),
        Some("H3BadLatentLength".to_owned())
    );
}

/// The turn rotates the first 32 dims over the table and copies the rest.
#[test]
fn turn_rotates_the_first_32_dims_and_copies_the_rest() {
    let src = [1f32; vae::HEAD_DIM];
    let cos = bits(&[1.0; 32]);
    let sin = bits(&[0.0; 32]);
    let mut out = [0f32; vae::HEAD_DIM];
    r::turn(&src, &cos, &sin, &mut out);
    let inv = (1.0f64 / (1.0 + f64::from(vae::EPS)).sqrt()) as f32;
    let n = bf16_round::round32(inv);
    assert_eq!(out[0], n);
    assert_eq!(out[16], n);
    for v in &out[32..vae::HEAD_DIM] {
        assert_eq!(*v, n);
    }
}

/// The residual rounds the scaled product, then the sum.
#[test]
fn residual_rounds_twice() {
    let mut x = [1f32, 2.0];
    let y = [2f32, 4.0];
    let s = bits(&[0.5, 0.5]);
    r::residual(&mut x, &y, &s);
    assert_eq!(x, [2.0, 4.0]);
}

/// A crop takes the tile's window channel by channel.
#[test]
fn crop_takes_the_tiles_window() {
    let latent: Vec<f32> = (0..24 * 3 * 5).map(|i| i as f32).collect();
    let mut out = [0f32; 24 * 2 * 3];
    r::crop(&latent, 3, 5, 1, 2, 2, 3, &mut out);
    for c in 0..24 {
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(
                    out[(c * 2 + y) * 3 + x],
                    latent[(c * 3 + 1 + y) * 5 + 2 + x]
                );
            }
        }
    }
}

/// With zero weights a block leaves its input unchanged, and the final
/// projection is zero.
#[test]
fn a_zero_block_leaves_its_input_and_the_final_is_zero() {
    let plan = Plan::init(1).unwrap();
    let weights = vec![0u16; plan.total()];
    let m = r::Model { w: &weights, plan };
    let n = host::tokens(1, 1).unwrap();
    let cos = vec![0u16; n * vae::ROTATED];
    let sin = vec![0u16; n * vae::ROTATED];
    let mut s = r::Scratch::init(n);
    let mut x = vec![1f32; n * host::WIDTH];
    r::layer(&m, &mut s, 0, &mut x, n, &cos, &sin).unwrap();
    assert!(x.iter().all(|v| *v == 1.0));
    let mut out = vec![7f32; 768];
    r::final_(&m, &mut s, &x, 1, &mut out).unwrap();
    assert!(out.iter().all(|v| *v == 0.0));
    assert_eq!(
        r::final_(&m, &mut s, &x, 1, &mut out[1..])
            .err()
            .map(|e| e.to_string()),
        Some("H3BadLatentLength".to_owned())
    );
}
