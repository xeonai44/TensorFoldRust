//! The audio tower in float64, stage by stage: convs, positions, windowed
//! layers, final norm, two projections.
//!
//! Port of `zig/src/families/qwen3_asr/tower_ref.zig` (268 lines). The Zig
//! source/sink bindings (`ctx` + function pointer) are safe traits here; the
//! schedule test's host memory and reference recorder implement them. The
//! operators are the already-ported `ref_ops` float64 math.

#![allow(clippy::too_many_arguments)]

use crate::chunks::{Attention, Plan};
use crate::config::{Audio, CONV_TAPS};
use crate::mel::Features;
use crate::names;
use crate::ref_ops::{self, Points};
use crate::tower::Error;

/// The tower's bf16 tensors by name (a mapped checkpoint), widened on use.
/// Upstream: `tower_ref.zig:11  pub const Source`.
pub trait Source {
    /// A stored bf16 tensor's bytes, or none when absent.
    fn get(&mut self, name: &str) -> Option<Vec<u8>>;
}

fn take(src: &mut dyn Source, name: &str) -> Result<Vec<f64>, Error> {
    let bytes = src.get(name).ok_or(Error::MissingTensor)?;
    Ok(ref_ops::values(&bytes))
}

/// Where each stage goes: `values` are the stage's elements from `offset` on,
/// in the package's layout.
/// Upstream: `tower_ref.zig:23  pub const Sink`.
pub trait Sink {
    /// Record a stage's values.
    ///
    /// # Errors
    /// The sink's refusal.
    fn put(&mut self, stage: &str, offset: usize, values: &[f64]) -> Result<(), Error>;
}

fn floor_half(n: usize) -> usize {
    (n - 1) / 2 + 1
}

/// A conv over one chunk: x [fi][ti][ci] channels last, to y [fo][to][co]
/// with its bias, rounded (GELU follows).
fn conv(
    p: Points,
    w: &[f64],
    b: &[f64],
    x: &[f64],
    fi: usize,
    ti: usize,
    ci: usize,
    co: usize,
) -> Vec<f64> {
    let fo = floor_half(fi);
    let to = floor_half(ti);
    let k = ci * CONV_TAPS * CONV_TAPS;
    let mut cols = vec![0f64; fo * to * k];
    for f in 0..fo {
        for t in 0..to {
            let row = &mut cols[(f * to + t) * k..][..k];
            for c in 0..ci {
                for kh in 0..CONV_TAPS {
                    for kw in 0..CONV_TAPS {
                        let sf = (2 * f + kh) as isize - 1;
                        let st = (2 * t + kw) as isize - 1;
                        let inside = sf >= 0 && st >= 0 && (sf as usize) < fi && (st as usize) < ti;
                        row[c * 9 + kh * 3 + kw] = if inside {
                            x[((sf as usize) * ti + st as usize) * ci + c]
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }
    let mut y = vec![0f64; fo * to * co];
    ref_ops::linear(&mut y, &cols, w, Some(b), fo * to, co, k);
    ref_ops::round_all(p, &mut y);
    y
}

fn gelu_all(p: Points, y: &mut [f64]) {
    for v in y.iter_mut() {
        *v = ref_ops::round(p, ref_ops::gelu(*v));
    }
}

/// A channels-last chunk [f][t][c] in the export's [c][f][t] order.
fn channels_first(x: &[f64], f: usize, t: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0f64; x.len()];
    for i in 0..f {
        for j in 0..t {
            for k in 0..c {
                out[(k * f + i) * t + j] = x[(i * t + j) * c + k];
            }
        }
    }
    out
}

/// A conv's output to the sink (the package's hook sees it before the GELU),
/// then the GELU in place.
fn tap(
    sink: &mut dyn Sink,
    name: &str,
    n: usize,
    y: &mut [f64],
    s: [usize; 2],
    co: usize,
    p: Points,
) -> Result<(), Error> {
    let cfirst = channels_first(y, s[0], s[1], co);
    sink.put(name, n * cfirst.len(), &cfirst)?;
    gelu_all(p, y);
    Ok(())
}

/// The sinusoid table's first `rows` rows [rows][d]: sin on the first half,
/// cos on the second, as the package has it.
/// Upstream: `tower_ref.zig:77  pub fn positions`.
pub fn positions(p: Points, rows: usize, d: usize) -> Vec<f64> {
    let mut out = vec![0f64; rows * d];
    let half = d / 2;
    let inc = 10_000f64.ln() / (half - 1) as f64;
    for r in 0..rows {
        for i in 0..half {
            let scaled: f64 = if p == Points::Torch {
                let inv: f32 = (-inc * i as f64).exp() as f32;
                f64::from(r as f32 * inv)
            } else {
                r as f64 * (-inc * i as f64).exp()
            };
            let (s, c): (f64, f64) = if p == Points::Torch {
                (f64::from((scaled as f32).sin()), f64::from((scaled as f32).cos()))
            } else {
                (scaled.sin(), scaled.cos())
            };
            out[r * d + i] = ref_ops::round(p, s);
            out[r * d + half + i] = ref_ops::round(p, c);
        }
    }
    out
}

/// The convolutions and conv_out over every chunk: the tower's input rows
/// [plan.rows][d], positions added.
fn front(
    a: Audio,
    p: Points,
    src: &mut dyn Source,
    feats: &Features,
    plan: Plan,
    sink: &mut dyn Sink,
) -> Result<Vec<f64>, Error> {
    let t = names::TOWER;
    let w1 = take(src, &format!("{t}conv2d1.weight"))?;
    let b1 = take(src, &format!("{t}conv2d1.bias"))?;
    let w2 = take(src, &format!("{t}conv2d2.weight"))?;
    let b2 = take(src, &format!("{t}conv2d2.bias"))?;
    let w3 = take(src, &format!("{t}conv2d3.weight"))?;
    let b3 = take(src, &format!("{t}conv2d3.bias"))?;
    let wo = take(src, &format!("{t}conv_out.weight"))?;
    let cf = plan.chunk_frames; // the package pads every chunk to the longest one
    let bins = a.conv_bins();
    let crow = plan.chunk_rows;
    let pos = positions(p, crow, a.d);
    let mut out = vec![0f64; plan.rows * a.d];
    let mut input = vec![0f64; a.mels * cf];
    let mut flat = vec![0f64; crow * a.conv * bins];
    let mut emb = vec![0f64; crow * a.d];
    let mut row: usize = 0;
    for n in 0..plan.chunks {
        for m in 0..a.mels {
            for j in 0..cf {
                let fr = n * cf + j;
                input[m * cf + j] = if fr < feats.frames {
                    ref_ops::round(p, f64::from(feats.at(m, fr)))
                } else {
                    0.0
                };
            }
        }
        let s1 = [a.mels, cf, 1usize];
        let y1 = conv(p, &w1, &b1, &input, s1[0], s1[1], s1[2], a.conv);
        let s2 = [floor_half(s1[0]), floor_half(s1[1])];
        let mut y1 = y1;
        tap(sink, "conv1", n, &mut y1, s2, a.conv, p)?;
        let mut y2 = conv(p, &w2, &b2, &y1, s2[0], s2[1], a.conv, a.conv);
        let s3 = [floor_half(s2[0]), floor_half(s2[1])];
        tap(sink, "conv2", n, &mut y2, s3, a.conv, p)?;
        let mut y3 = conv(p, &w3, &b3, &y2, s3[0], s3[1], a.conv, a.conv);
        let s4 = [floor_half(s3[0]), floor_half(s3[1])];
        tap(sink, "conv3", n, &mut y3, s4, a.conv, p)?;
        if s4[0] != bins || s4[1] != crow {
            return Err(Error::TowerShape);
        }
        for tt in 0..crow {
            for c in 0..a.conv {
                for f in 0..bins {
                    flat[tt * a.conv * bins + c * bins + f] = y3[(f * crow + tt) * a.conv + c];
                }
            }
        }
        ref_ops::linear(&mut emb, &flat, &wo, None, crow, a.d, a.conv * bins);
        ref_ops::round_all(p, &mut emb);
        sink.put("conv_out", n * emb.len(), &emb)?;
        for (v, &pv) in emb.iter_mut().zip(pos.iter()) {
            *v = ref_ops::round(p, *v + pv);
        }
        let keep = plan.rows_of(n);
        out[row * a.d..][..keep * a.d].copy_from_slice(&emb[..keep * a.d]);
        row += keep;
    }
    Ok(out)
}

/// One encoder layer over the rows x [rows][d], in place, attention within the
/// plan's windows.
fn layer(
    a: Audio,
    p: Points,
    src: &mut dyn Source,
    i: usize,
    x: &mut [f64],
    plan: Plan,
) -> Result<(), Error> {
    let t = names::TOWER;
    let get = |src: &mut dyn Source, n: &str| take(src, &format!("{t}layers.{i}.{n}"));
    let rows = plan.rows;
    let d = a.d;
    let mut h = vec![0f64; rows * d];
    let mut qkv = vec![0f64; rows * 3 * d];
    let mut att = vec![0f64; rows * d];
    let mut wide = vec![0f64; rows * a.ffn];
    {
        let ln_w = get(src, "self_attn_layer_norm.weight")?;
        let ln_b = get(src, "self_attn_layer_norm.bias")?;
        h.copy_from_slice(x);
        ref_ops::layer_norm(&mut h, &ln_w, &ln_b, d);
        ref_ops::round_all(p, &mut h);
    }
    let mut proj = vec![0f64; rows * d];
    for (part, n) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
        let w = get(src, &format!("self_attn.{n}.weight"))?;
        let b = get(src, &format!("self_attn.{n}.bias"))?;
        ref_ops::linear(&mut proj, &h, &w, Some(&b), rows, d, d);
        for r in 0..rows {
            for c in 0..d {
                qkv[r * 3 * d + part * d + c] = ref_ops::round(p, proj[r * d + c]);
            }
        }
    }
    for wi in 0..plan.windows() {
        let (start, len) = plan.window(wi);
        ref_ops::attention(&mut att, &qkv, start, len, a.heads, a.head_dim())
            .map_err(|_| Error::AttentionWindow)?;
    }
    ref_ops::round_all(p, &mut att);
    let w = get(src, "self_attn.out_proj.weight")?;
    let b = get(src, "self_attn.out_proj.bias")?;
    add_linear(p, &w, &b, x, &att, rows, d, d);
    {
        let ln_w = get(src, "final_layer_norm.weight")?;
        let ln_b = get(src, "final_layer_norm.bias")?;
        h.copy_from_slice(x);
        ref_ops::layer_norm(&mut h, &ln_w, &ln_b, d);
        ref_ops::round_all(p, &mut h);
    }
    {
        let w = get(src, "fc1.weight")?;
        let b = get(src, "fc1.bias")?;
        ref_ops::linear(&mut wide, &h, &w, Some(&b), rows, a.ffn, d);
        for v in wide.iter_mut() {
            *v = ref_ops::round(p, ref_ops::gelu(ref_ops::round(p, *v)));
        }
    }
    let w = get(src, "fc2.weight")?;
    let b = get(src, "fc2.bias")?;
    add_linear(p, &w, &b, x, &wide, rows, d, a.ffn);
    Ok(())
}

/// x = round(x + round(in . w^T + b)) for layer i's Linear `name`.
fn add_linear(
    p: Points,
    w: &[f64],
    b: &[f64],
    x: &mut [f64],
    input: &[f64],
    rows: usize,
    n: usize,
    k: usize,
) {
    let mut y = vec![0f64; rows * n];
    ref_ops::linear(&mut y, input, w, Some(b), rows, n, k);
    for (v, o) in x.iter_mut().zip(y.iter()) {
        *v = ref_ops::round(p, *v + ref_ops::round(p, *o));
    }
}

/// The tower over `feats`, attending as `how` says: every stage to `sink`, the
/// audio rows [plan.rows][out] returned.
///
/// Upstream: `tower_ref.zig:224  pub fn run`.
///
/// # Errors
/// Missing tensors, a bad plan or an attention window refusal.
pub fn run(
    a: Audio,
    p: Points,
    how: Attention,
    src: &mut dyn Source,
    feats: &Features,
    sink: &mut dyn Sink,
) -> Result<Vec<f64>, Error> {
    let plan = Plan::init(a, feats.frames)
        .map_err(|_| Error::TowerShape)?
        .attending(how);
    let mut x = front(a, p, src, feats, plan, sink)?;
    sink.put("embed", 0, &x)?;
    for i in 0..a.layers {
        layer(a, p, src, i, &mut x, plan)?;
        sink.put(&format!("layer{i}"), 0, &x)?;
    }
    let t = names::TOWER;
    let lw = take(src, &format!("{t}ln_post.weight"))?;
    let lb = take(src, &format!("{t}ln_post.bias"))?;
    ref_ops::layer_norm(&mut x, &lw, &lb, a.d);
    ref_ops::round_all(p, &mut x);
    sink.put("ln_post", 0, &x)?;
    let mut h = vec![0f64; plan.rows * a.d];
    let w1 = take(src, &format!("{t}proj1.weight"))?;
    let b1 = take(src, &format!("{t}proj1.bias"))?;
    ref_ops::linear(&mut h, &x, &w1, Some(&b1), plan.rows, a.d, a.d);
    ref_ops::round_all(p, &mut h);
    sink.put("proj1", 0, &h)?;
    for v in h.iter_mut() {
        *v = ref_ops::round(p, ref_ops::gelu(*v));
    }
    let mut out = vec![0f64; plan.rows * a.out];
    let w2 = take(src, &format!("{t}proj2.weight"))?;
    let b2 = take(src, &format!("{t}proj2.bias"))?;
    ref_ops::linear(&mut out, &h, &w2, Some(&b2), plan.rows, a.out, a.d);
    ref_ops::round_all(p, &mut out);
    sink.put("audio_rows", 0, &out)?;
    Ok(out)
}
