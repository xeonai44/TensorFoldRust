//! The audio tower's weights and schedule: the host-portable reference seams
//! and the device schedule's host-testable surface.
//!
//! Port of `zig/src/families/qwen3_asr/tower.zig` (218 lines) and the host
//! tests of `schedule_test.zig` (:266, :270, :279). The device runners and
//! upload/alloc seams are safe traits here; the host test binding in
//! [`host`] implements them over encoded f64 slots.

#![allow(clippy::too_many_arguments)]

use crate::chunks::{self, Plan};
use crate::config::{Audio, CONV_TAPS};
use crate::mel::Features;
use crate::names;
use crate::ref_ops::Points;
use crate::tower_ref;

/// A GELU after a Linear, or none.
/// Upstream: `tower.zig:12  pub const Act`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    Gelu,
}

/// A host or device binding refusal. Upstream propagates `anyerror`; this is the
/// bounded set the tower, reference and LM host seams raise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyChunkGroup,
    BadAddress,
    OutOfBounds,
    MissingTensor,
    TowerShape,
    AudioTooLong,
    AttentionWindow,
    UntiedHead,
    PassRows,
    PassHeads,
    ContextFull,
}

impl Error {
    /// The upstream error tag.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::EmptyChunkGroup => "EmptyChunkGroup",
            Error::BadAddress => "BadAddress",
            Error::OutOfBounds => "OutOfBounds",
            Error::MissingTensor => "MissingTensor",
            Error::TowerShape => "TowerShape",
            Error::AudioTooLong => "AudioTooLong",
            Error::AttentionWindow => "AttentionWindow",
            Error::UntiedHead => "UntiedHead",
            Error::PassRows => "PassRows",
            Error::PassHeads => "PassHeads",
            Error::ContextFull => "ContextFull",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A result over the bounded host seam errors.
pub type Result<T> = std::result::Result<T, Error>;

/// `up.put(bytes)` and `up.taps(bytes, co, k)`: an upload seam.
/// Upstream: `tower.zig:31  up` (`put`/`taps`).
pub trait Upload {
    /// Place a tensor's bytes.
    ///
    /// # Errors
    /// The upload refusal.
    fn put(&mut self, bytes: &[u8]) -> Result<u64>;
    /// Place a conv weight's bytes (the host binding ignores the shape hints).
    ///
    /// # Errors
    /// The upload refusal.
    fn taps(&mut self, bytes: &[u8], _co: usize, _k: usize) -> Result<u64> {
        self.put(bytes)
    }
}

/// `al.alloc(bytes)`: a buffer allocator.
/// Upstream: `tower.zig:106  al`.
pub trait Alloc {
    /// Allocate `bytes` and return its address.
    ///
    /// # Errors
    /// The allocator refusal.
    fn alloc(&mut self, bytes: usize) -> Result<u64>;
}

/// The checkpoint tensor source (`src.expect(name, shape)`).
/// Upstream: `tower.zig:31  src`.
pub trait Source {
    /// A bf16 tensor's bytes.
    ///
    /// # Errors
    /// The source refusal (missing/mismatched tensor).
    fn expect(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u8>>;
}

/// One encoder layer's tensors as addresses.
/// Upstream: `tower.zig:9  pub const Layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub ln1: u64,
    pub ln1_b: u64,
    pub qkv: u64,
    pub qkv_b: u64,
    pub out: u64,
    pub out_b: u64,
    pub ln2: u64,
    pub ln2_b: u64,
    pub fc1: u64,
    pub fc1_b: u64,
    pub fc2: u64,
    pub fc2_b: u64,
}

/// The tower's tensors as device addresses, each put by the backend's `up`
/// (q, k and v as one [3 d, d] matrix).
/// Upstream: `tower.zig:15  pub const Weights`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub conv: [u64; 3],
    pub conv_b: [u64; 3],
    pub conv_out: u64,
    /// The per-chunk sinusoid rows (bf16 as the package casts them), tiled over
    /// `group` chunks.
    pub positions: u64,
    pub layers: Vec<Layer>,
    pub ln_post: u64,
    pub ln_post_b: u64,
    pub proj1: u64,
    pub proj1_b: u64,
    pub proj2: u64,
    pub proj2_b: u64,
    pub group: usize,
}

impl Weights {
    /// `src.expect(name, shape)` gives a bf16 tensor's bytes; `up.put(bytes)` and
    /// `up.taps(bytes, co, k)` place them.
    ///
    /// Upstream: `tower.zig:37  pub fn load`.
    ///
    /// # Errors
    /// [`Error::EmptyChunkGroup`] for a zero group or the source/upload refusal.
    pub fn load(
        a: Audio,
        src: &mut dyn Source,
        up: &mut dyn Upload,
        group: usize,
    ) -> Result<Weights> {
        if group == 0 {
            return Err(Error::EmptyChunkGroup); // encode steps through the chunks `group` at a time
        }
        let t = names::TOWER;
        let k = CONV_TAPS;
        let mut w = Weights {
            conv: [0; 3],
            conv_b: [0; 3],
            conv_out: 0,
            positions: 0,
            layers: Vec::new(),
            ln_post: 0,
            ln_post_b: 0,
            proj1: 0,
            proj1_b: 0,
            proj2: 0,
            proj2_b: 0,
            group,
        };
        w.conv[0] = up.taps(
            &src.expect(&format!("{t}conv2d1.weight"), &[a.conv, 1, k, k])?,
            a.conv,
            9,
        )?;
        w.conv[1] = up.taps(
            &src.expect(&format!("{t}conv2d2.weight"), &[a.conv, a.conv, k, k])?,
            a.conv,
            9 * a.conv,
        )?;
        w.conv[2] = up.taps(
            &src.expect(&format!("{t}conv2d3.weight"), &[a.conv, a.conv, k, k])?,
            a.conv,
            9 * a.conv,
        )?;
        for (i, n) in ["conv2d1.bias", "conv2d2.bias", "conv2d3.bias"]
            .iter()
            .enumerate()
        {
            w.conv_b[i] = up.put(&src.expect(&format!("{t}{n}"), &[a.conv])?)?;
        }
        w.conv_out = up.put(&src.expect(
            &format!("{t}conv_out.weight"),
            &[a.d, a.conv * a.conv_bins()],
        )?)?;
        w.positions = positions(a, up, group)?;
        w.layers = Vec::with_capacity(a.layers);
        for i in 0..a.layers {
            let p = format!("{t}layers.{i}.");
            let sq = [a.d, a.d];
            let v = [a.d];
            let mut all = Vec::new();
            for n in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"] {
                all.extend_from_slice(&src.expect(&format!("{p}{n}"), &sq)?);
            }
            let qkv = up.put(&all)?;
            let mut all_b = Vec::new();
            for n in ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"] {
                all_b.extend_from_slice(&src.expect(&format!("{p}{n}"), &v)?);
            }
            let qkv_b = up.put(&all_b)?;
            let mut l = Layer {
                ln1: 0,
                ln1_b: 0,
                qkv,
                qkv_b,
                out: 0,
                out_b: 0,
                ln2: 0,
                ln2_b: 0,
                fc1: 0,
                fc1_b: 0,
                fc2: 0,
                fc2_b: 0,
            };
            let one: [(&mut u64, &str, &[usize]); 10] = [
                (&mut l.out, "self_attn.out_proj.weight", &sq),
                (&mut l.out_b, "self_attn.out_proj.bias", &v),
                (&mut l.ln1, "self_attn_layer_norm.weight", &v),
                (&mut l.ln1_b, "self_attn_layer_norm.bias", &v),
                (&mut l.ln2, "final_layer_norm.weight", &v),
                (&mut l.ln2_b, "final_layer_norm.bias", &v),
                (&mut l.fc1, "fc1.weight", &[a.ffn, a.d]),
                (&mut l.fc1_b, "fc1.bias", &[a.ffn]),
                (&mut l.fc2, "fc2.weight", &[a.d, a.ffn]),
                (&mut l.fc2_b, "fc2.bias", &v),
            ];
            for (slot, name, shape) in one {
                *slot = up.put(&src.expect(&format!("{p}{name}"), shape)?)?;
            }
            w.layers.push(l);
        }
        w.ln_post = up.put(&src.expect(&format!("{t}ln_post.weight"), &[a.d])?)?;
        w.ln_post_b = up.put(&src.expect(&format!("{t}ln_post.bias"), &[a.d])?)?;
        w.proj1 = up.put(&src.expect(&format!("{t}proj1.weight"), &[a.d, a.d])?)?;
        w.proj1_b = up.put(&src.expect(&format!("{t}proj1.bias"), &[a.d])?)?;
        w.proj2 = up.put(&src.expect(&format!("{t}proj2.weight"), &[a.out, a.d])?)?;
        w.proj2_b = up.put(&src.expect(&format!("{t}proj2.bias"), &[a.out])?)?;
        Ok(w)
    }
}

/// Tensors put as one: their rows back to back.
/// Upstream: `tower.zig:86  pub fn joined`.
///
/// # Errors
/// The upload refusal.
pub fn joined(up: &mut dyn Upload, parts: &[Vec<u8>]) -> Result<u64> {
    let mut all = Vec::new();
    for part in parts {
        all.extend_from_slice(part);
    }
    up.put(&all)
}

/// The 13-row sinusoid table at torch's points, bf16, tiled over `group`
/// chunks.
fn positions(a: Audio, up: &mut dyn Upload, group: usize) -> Result<u64> {
    let crow = chunks::rows(a.chunk_frames());
    let table = tower_ref::positions(Points::Torch, crow, a.d);
    let mut bytes = Vec::with_capacity(group * table.len() * 2);
    for _ in 0..group {
        for &v in &table {
            let bits = ((v as f32).to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    up.put(&bytes)
}

/// f32 to bf16 bits, nearest even (torch's cast of the features to the model
/// dtype).
/// Upstream: `tower.zig:101  pub fn bf16Bits`.
#[must_use]
pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// The schedule's bf16 buffers, each from the backend's `al.alloc(bytes)`.
/// Upstream: `tower.zig:107  pub const Buffers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffers {
    pub in_: u64,
    pub c1: u64,
    pub c2: u64,
    pub x: u64,
    pub h: u64,
    pub qkv: u64,
    pub a: u64,
    pub wide: u64,
    pub max_rows: usize,
}

impl Buffers {
    /// For clips of up to `max_rows` rows, `group` chunks a convolution pass.
    ///
    /// Upstream: `tower.zig:120  pub fn alloc`.
    ///
    /// # Errors
    /// The allocator refusal.
    pub fn alloc(a: Audio, group: usize, max_rows: usize, al: &mut dyn Alloc) -> Result<Buffers> {
        let cf = a.chunk_frames();
        let p1 = group * a.mels.div_ceil(2) * cf.div_ceil(2);
        let rows = max_rows + chunks::rows(cf);
        Ok(Buffers {
            in_: al.alloc(2 * group * a.mels * cf)?,
            c1: al.alloc(2 * p1 * a.conv)?,
            c2: al.alloc(2 * (p1 / 4 + 1) * a.conv)?,
            x: al.alloc(2 * rows * a.d)?,
            h: al.alloc(2 * rows * a.d.max(a.out))?,
            qkv: al.alloc(2 * rows * 3 * a.d)?,
            a: al.alloc(2 * rows * a.d)?,
            wide: al.alloc(2 * (rows * a.ffn).max(group * chunks::rows(cf) * a.conv * a.conv_bins()))?,
            max_rows,
        })
    }
}

/// The bf16 input of chunks [first, first + n) of `feats`: [n][mels][cf], zero
/// past the clip.
fn input(a: Audio, feats: &Features, cf: usize, first: usize, n: usize, host: &mut [u16]) {
    let out = &mut host[..n * a.mels * cf];
    out.fill(0);
    for i in 0..n {
        for m in 0..a.mels {
            for j in 0..cf {
                let fr = (first + i) * cf + j;
                if fr < feats.frames {
                    out[(i * a.mels + m) * cf + j] = bf16_bits(feats.at(m, fr));
                }
            }
        }
    }
}

fn u16_bytes(xs: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// The tower's operators bound to a backend. Upstream is `r: anytype`; here it
/// is a trait so the schedule is host-testable and device runners stay outside.
/// Upstream: `tower.zig:154  r` methods.
pub trait Runner {
    /// Upload bf16 bytes to `dst`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn upload(&mut self, dst: u64, bytes: &[u8]) -> Result<()>;
    /// One 3x3 stride-2 convolution with bias, rounded to bf16.
    ///
    /// # Errors
    /// The backend's refusal.
    fn conv(
        &mut self,
        w: u64,
        b: u64,
        x: u64,
        y: u64,
        n: usize,
        fi: usize,
        ti: usize,
        c: usize,
        co: usize,
    ) -> Result<()>;
    /// Record a stage (conv dumps carry their chunk shape).
    ///
    /// # Errors
    /// The backend's refusal.
    fn dump(
        &mut self,
        stage: &str,
        ptr: u64,
        rows: usize,
        cols: usize,
        conv_shape: Option<[usize; 3]>,
    ) -> Result<()>;
    /// Whether dumps are recorded (the package's tap pass).
    fn dumping(&self) -> bool;
    /// [n][f][t][c] to [n][t][c][f].
    ///
    /// # Errors
    /// The backend's refusal.
    fn flatten(
        &mut self,
        x: u64,
        y: u64,
        n: usize,
        f: usize,
        tt: usize,
        c: usize,
    ) -> Result<()>;
    /// Linear + optional GELU + optional residual.
    ///
    /// # Errors
    /// The backend's refusal.
    fn linear(
        &mut self,
        x: u64,
        w: u64,
        b: Option<u64>,
        y: u64,
        rows: usize,
        n: usize,
        k: usize,
        act: Act,
        res: Option<u64>,
    ) -> Result<()>;
    /// LayerNorm (eps 1e-5) in place.
    ///
    /// # Errors
    /// The backend's refusal.
    fn layernorm(&mut self, x: u64, w: u64, b: u64, y: u64, rows: usize, d: usize) -> Result<()>;
    /// Bidirectional attention over a window.
    ///
    /// # Errors
    /// The backend's refusal.
    fn attention(
        &mut self,
        qkv: u64,
        out: u64,
        len: usize,
        heads: usize,
        dim: usize,
    ) -> Result<()>;
    /// GELU in place x to y.
    ///
    /// # Errors
    /// The backend's refusal.
    fn gelu(&mut self, x: u64, y: u64, count: usize) -> Result<()>;
    /// Wait for uploads before the host input is refilled.
    ///
    /// # Errors
    /// The backend's refusal.
    fn sync(&mut self) -> Result<()>;
}

/// The convolutions over a group of chunks, `cf` frames each, into rows of
/// b.x from first * 13 on, positions added.
fn front(
    r: &mut dyn Runner,
    a: Audio,
    w: &Weights,
    b: Buffers,
    feats: &Features,
    cf: usize,
    first: usize,
    n: usize,
    host: &mut [u16],
) -> Result<()> {
    input(a, feats, cf, first, n, host);
    r.upload(b.in_, &u16_bytes(host))?;
    let f1 = a.mels.div_ceil(2);
    let t1 = cf.div_ceil(2);
    let f2 = f1.div_ceil(2);
    let t2 = t1.div_ceil(2);
    let f3 = f2.div_ceil(2);
    let t3 = t2.div_ceil(2);
    // each conv: bf16(taps . w^T + b), dumped as the package's hook sees it,
    // then the GELU in place
    r.conv(w.conv[0], w.conv_b[0], b.in_, b.c1, n, a.mels, cf, 1, a.conv)?;
    r.dump("conv1", b.c1, n * f1 * t1, a.conv, Some([n, f1, t1]))?;
    r.gelu(b.c1, b.c1, n * f1 * t1 * a.conv)?;
    r.conv(w.conv[1], w.conv_b[1], b.c1, b.c2, n, f1, t1, a.conv, a.conv)?;
    r.dump("conv2", b.c2, n * f2 * t2, a.conv, Some([n, f2, t2]))?;
    r.gelu(b.c2, b.c2, n * f2 * t2 * a.conv)?;
    r.conv(w.conv[2], w.conv_b[2], b.c2, b.c1, n, f2, t2, a.conv, a.conv)?;
    r.dump("conv3", b.c1, n * f3 * t3, a.conv, Some([n, f3, t3]))?;
    r.gelu(b.c1, b.c1, n * f3 * t3 * a.conv)?;
    r.flatten(b.c1, b.wide, n, f3, t3, a.conv)?;
    let rows = b.x + (first * t3 * a.d * 2) as u64;
    if r.dumping() {
        // the package's conv_out tap is before the positions: one more pass
        // for it, only when dumping
        r.linear(b.wide, w.conv_out, None, rows, n * t3, a.d, a.conv * f3, Act::None, None)?;
        r.dump("conv_out", rows, n * t3, a.d, None)?;
    }
    r.linear(
        b.wide,
        w.conv_out,
        None,
        rows,
        n * t3,
        a.d,
        a.conv * f3,
        Act::None,
        Some(w.positions),
    )?;
    Ok(())
}

/// The tower over `feats` into `out` [rows, a.out] bf16; the plan's rows
/// returned.
///
/// Upstream: `tower.zig:176  pub fn encode`.
///
/// # Errors
/// The plan, length, runner or attention-window refusal.
pub fn encode(
    r: &mut dyn Runner,
    a: Audio,
    w: &Weights,
    b: Buffers,
    feats: &Features,
    out: u64,
) -> Result<usize> {
    let plan = Plan::init(a, feats.frames).map_err(|_| Error::TowerShape)?;
    if plan.rows > b.max_rows {
        return Err(Error::AudioTooLong);
    }
    let mut host = vec![0u16; w.group * a.mels * a.chunk_frames()];
    let mut first: usize = 0;
    while first < plan.chunks {
        front(
            r,
            a,
            w,
            b,
            feats,
            plan.chunk_frames,
            first,
            w.group.min(plan.chunks - first),
            &mut host,
        )?;
        r.sync()?; // the host input is refilled for the next group
        first += w.group;
    }
    let rows = plan.rows;
    let d = a.d;
    r.dump("embed", b.x, rows, d, None)?;
    for (i, l) in w.layers.iter().enumerate() {
        r.layernorm(b.x, l.ln1, l.ln1_b, b.h, rows, d)?;
        r.linear(b.h, l.qkv, Some(l.qkv_b), b.qkv, rows, 3 * d, d, Act::None, None)?;
        for wi in 0..plan.windows() {
            let (start, len) = plan.window(wi);
            r.attention(
                b.qkv + (start * 3 * d * 2) as u64,
                b.a + (start * d * 2) as u64,
                len,
                a.heads,
                a.head_dim(),
            )?;
        }
        r.linear(b.a, l.out, Some(l.out_b), b.x, rows, d, d, Act::None, Some(b.x))?;
        r.layernorm(b.x, l.ln2, l.ln2_b, b.h, rows, d)?;
        r.linear(b.h, l.fc1, Some(l.fc1_b), b.wide, rows, a.ffn, d, Act::Gelu, None)?;
        r.linear(b.wide, l.fc2, Some(l.fc2_b), b.x, rows, d, a.ffn, Act::None, Some(b.x))?;
        r.dump(&format!("layer{i}"), b.x, rows, d, None)?;
    }
    r.layernorm(b.x, w.ln_post, w.ln_post_b, b.h, rows, d)?;
    r.dump("ln_post", b.h, rows, d, None)?;
    r.linear(b.h, w.proj1, Some(w.proj1_b), b.a, rows, d, d, Act::None, None)?;
    r.dump("proj1", b.a, rows, d, None)?;
    r.gelu(b.a, b.h, rows * d)?;
    r.linear(b.h, w.proj2, Some(w.proj2_b), out, rows, a.out, d, Act::None, None)?;
    r.dump("audio_rows", out, rows, a.out, None)?;
    Ok(rows)
}

/// Host-test support for the tower and LM schedule walks: encoded device
/// memory, deterministic random tensors, the reference recorder and the
/// computing tower binding. Test-only, safe Rust (no raw aliasing).
#[cfg(test)]
pub(crate) mod host {
    use super::*;
    use crate::ref_ops;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Deterministic stand-in for Zig's `DefaultPrng` + `floatNorm(f32)`: the
    /// port has no bit-exact ziggurat stream, so SplitMix64 uniforms with
    /// Box-Muller normals generate the shared fixture bytes; every walk
    /// compares the port with itself over the same fixture, never fixed bytes.
    pub struct Rng {
        state: u64,
    }

    impl Rng {
        pub fn new(seed: u64) -> Rng {
            Rng { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }

        pub fn norm_f64(&mut self) -> f64 {
            let u1 = 1.0 - self.unit();
            let u2 = self.unit();
            let r = (-2.0 * u1.ln()).sqrt();
            r * (2.0 * std::f64::consts::PI * u2).cos()
        }

        pub fn norm_f32(&mut self) -> f32 {
            self.norm_f64() as f32
        }
    }

    /// Device memory on the host: an address is (allocation + 1) << 40 plus a
    /// byte offset, each value a bf16 slot widened into an f64 cell. Safe Rust
    /// copies ranges out/in instead of aliasable `[]f64` slices.
    /// Upstream: `schedule_test.zig:12  pub const Mem`.
    #[derive(Default)]
    pub struct Mem {
        list: RefCell<Vec<Vec<f64>>>,
    }

    impl Mem {
        pub fn new() -> Mem {
            Mem::default()
        }

        fn split(ptr: u64) -> Result<(usize, usize)> {
            let id = (ptr >> 40) as usize;
            let off = (ptr & ((1 << 40) - 1)) as usize;
            if id == 0 || off % 2 != 0 {
                return Err(Error::BadAddress);
            }
            Ok((id, off / 2))
        }

        fn bounds(&self, ptr: u64, n: usize) -> Result<(usize, usize)> {
            let (id, off) = Self::split(ptr)?;
            let list = self.list.borrow();
            if id > list.len() {
                return Err(Error::BadAddress);
            }
            let v = &list[id - 1];
            if off + n > v.len() {
                return Err(Error::OutOfBounds);
            }
            Ok((id - 1, off))
        }

        pub fn allocate(&self, bytes: usize) -> Result<u64> {
            let mut list = self.list.borrow_mut();
            list.push(vec![f64::NAN; bytes.div_ceil(2)]);
            Ok((list.len() as u64) << 40)
        }

        pub fn at(&self, ptr: u64, n: usize) -> Result<Vec<f64>> {
            let (i, o) = self.bounds(ptr, n)?;
            Ok(self.list.borrow()[i][o..o + n].to_vec())
        }

        pub fn set(&self, ptr: u64, values: &[f64]) -> Result<()> {
            let (i, o) = self.bounds(ptr, values.len())?;
            let mut list = self.list.borrow_mut();
            list[i][o..o + values.len()].copy_from_slice(values);
            Ok(())
        }

        pub fn put_bytes(&self, bytes: &[u8]) -> Result<u64> {
            let p = self.allocate(bytes.len())?;
            let n = bytes.len() / 2;
            let v: Vec<f64> = (0..n)
                .map(|i| ref_ops::widen(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])))
                .collect();
            self.set(p, &v)?;
            Ok(p)
        }
    }

    impl Upload for Mem {
        fn put(&mut self, bytes: &[u8]) -> Result<u64> {
            self.put_bytes(bytes)
        }

        fn taps(&mut self, bytes: &[u8], _co: usize, _k: usize) -> Result<u64> {
            self.put_bytes(bytes)
        }
    }

    impl Alloc for Mem {
        fn alloc(&mut self, bytes: usize) -> Result<u64> {
            self.allocate(bytes)
        }
    }

    /// Random bf16 tensors made on first ask, the same bytes for the schedule
    /// and the reference.
    /// Upstream: `schedule_test.zig:150  pub const Fake`.
    pub struct Fake {
        rng: Rng,
        pub map: HashMap<String, Vec<u8>>,
    }

    impl Fake {
        pub fn new() -> Fake {
            Fake {
                rng: Rng::new(0x2105),
                map: HashMap::new(),
            }
        }

        pub fn expect(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
            if let Some(b) = self.map.get(name) {
                return Ok(b.clone());
            }
            let n: usize = shape.iter().product();
            let fan: f32 = if shape.len() > 1 {
                (n / shape[0]) as f32
            } else {
                4.0
            };
            let norm = name.ends_with("layer_norm.weight") || name.ends_with("ln_post.weight");
            let mut b = vec![0u8; 2 * n];
            for i in 0..n {
                let v: f32 = if norm {
                    1.0 + 0.1 * self.rng.norm_f32()
                } else {
                    self.rng.norm_f32() / fan.sqrt()
                };
                b[2 * i..2 * i + 2].copy_from_slice(&bf16_bits(v).to_le_bytes());
            }
            self.map.insert(name.to_string(), b.clone());
            Ok(b)
        }

        pub fn set(&mut self, name: &str, bytes: Vec<u8>) {
            self.map.insert(name.to_string(), bytes);
        }
    }

    impl Source for Fake {
        fn expect(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
            Fake::expect(self, name, shape)
        }
    }

    impl tower_ref::Source for Fake {
        fn get(&mut self, name: &str) -> Option<Vec<u8>> {
            self.map.get(name).cloned()
        }
    }

    /// The reference recorder: stages by name and conv_out back to back.
    /// Upstream: `schedule_test.zig:185  const Ref`.
    #[derive(Default)]
    pub struct Ref {
        pub stages: HashMap<String, Vec<f64>>,
        pub conv_out: Vec<f64>,
    }

    impl tower_ref::Sink for Ref {
        fn put(&mut self, stage: &str, offset: usize, values: &[f64]) -> Result<()> {
            if stage == "conv_out" {
                self.conv_out.extend_from_slice(values);
                return Ok(());
            }
            if offset != 0 || stage.starts_with("conv") {
                return Ok(());
            }
            self.stages.insert(stage.to_string(), values.to_vec());
            Ok(())
        }
    }

    /// The tower's operators at torch's rounding points, the stages kept for
    /// the comparison.
    /// Upstream: `schedule_test.zig:51  const TowerHost`.
    pub struct TowerHost<'a> {
        pub m: &'a Mem,
        pub stages: HashMap<String, Vec<f64>>,
        pub conv1_frames: usize,
        pub conv_out: Vec<f64>,
    }

    impl<'a> TowerHost<'a> {
        pub fn new(m: &'a Mem) -> TowerHost<'a> {
            TowerHost {
                m,
                stages: HashMap::new(),
                conv1_frames: 0,
                conv_out: Vec::new(),
            }
        }
    }

    impl Runner for TowerHost<'_> {
        fn upload(&mut self, dst: u64, bytes: &[u8]) -> Result<()> {
            let v: Vec<f64> = (0..bytes.len() / 2)
                .map(|i| ref_ops::widen(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])))
                .collect();
            self.m.set(dst, &v)
        }

        fn conv(
            &mut self,
            w: u64,
            b: u64,
            x: u64,
            y: u64,
            n: usize,
            fi: usize,
            ti: usize,
            c: usize,
            co: usize,
        ) -> Result<()> {
            let fo = fi.div_ceil(2);
            let to = ti.div_ceil(2);
            if c == 1 {
                self.conv1_frames = ti;
            }
            let xs = self.m.at(x, n * fi * ti * c)?;
            let ws = self.m.at(w, co * c * 9)?;
            let bs = self.m.at(b, co)?;
            let mut ys = vec![0f64; n * fo * to * co];
            for s in 0..n {
                for f in 0..fo {
                    for tt in 0..to {
                        for o in 0..co {
                            let mut acc: f64 = bs[o];
                            for ci in 0..c {
                                for kh in 0..3 {
                                    for kw in 0..3 {
                                        let sf = (2 * f + kh) as isize - 1;
                                        let st = (2 * tt + kw) as isize - 1;
                                        if sf < 0 || st < 0 || sf as usize >= fi || st as usize >= ti {
                                            continue;
                                        }
                                        acc += xs[((s * fi + sf as usize) * ti + st as usize) * c + ci]
                                            * ws[(o * c + ci) * 9 + kh * 3 + kw];
                                    }
                                }
                            }
                            ys[((s * fo + f) * to + tt) * co + o] = ref_ops::bf16(acc);
                        }
                    }
                }
            }
            self.m.set(y, &ys)
        }

        fn dump(
            &mut self,
            stage: &str,
            ptr: u64,
            rows: usize,
            cols: usize,
            conv_shape: Option<[usize; 3]>,
        ) -> Result<()> {
            let v = self.m.at(ptr, rows * cols)?;
            if conv_shape.is_some() {
                return Ok(()); // the reference taps convs per chunk, channels first: extents only here
            }
            if stage == "conv_out" {
                self.conv_out.extend(v);
            } else {
                self.stages.insert(stage.to_string(), v);
            }
            Ok(())
        }

        fn dumping(&self) -> bool {
            true
        }

        fn flatten(
            &mut self,
            x: u64,
            y: u64,
            n: usize,
            f: usize,
            tt: usize,
            c: usize,
        ) -> Result<()> {
            let xs = self.m.at(x, n * f * tt * c)?;
            let mut ys = vec![0f64; n * tt * c * f];
            for s in 0..n {
                for r in 0..tt {
                    for ci in 0..c {
                        for fi in 0..f {
                            ys[(s * tt + r) * c * f + ci * f + fi] =
                                xs[((s * f + fi) * tt + r) * c + ci];
                        }
                    }
                }
            }
            self.m.set(y, &ys)
        }

        fn linear(
            &mut self,
            x: u64,
            w: u64,
            b: Option<u64>,
            y: u64,
            rows: usize,
            n: usize,
            k: usize,
            act: Act,
            res: Option<u64>,
        ) -> Result<()> {
            let xs = self.m.at(x, rows * k)?;
            let ws = self.m.at(w, n * k)?;
            let bs = match b {
                Some(p) => Some(self.m.at(p, n)?),
                None => None,
            };
            let mut tmp = vec![0f64; rows * n];
            ref_ops::linear(&mut tmp, &xs, &ws, bs.as_deref(), rows, n, k);
            let rr = match res {
                Some(p) => Some(self.m.at(p, rows * n)?),
                None => None,
            };
            let mut ys = self.m.at(y, rows * n)?;
            for (i, v0) in tmp.iter().enumerate() {
                let mut v = ref_ops::bf16(*v0);
                if act == Act::Gelu {
                    v = ref_ops::bf16(ref_ops::gelu(v));
                }
                if let Some(rr) = &rr {
                    v = ref_ops::bf16(v + rr[i]);
                }
                ys[i] = v;
            }
            self.m.set(y, &ys)
        }

        fn layernorm(&mut self, x: u64, w: u64, b: u64, y: u64, rows: usize, d: usize) -> Result<()> {
            let mut ys = self.m.at(x, rows * d)?;
            let ws = self.m.at(w, d)?;
            let bs = self.m.at(b, d)?;
            ref_ops::layer_norm(&mut ys, &ws, &bs, d);
            ref_ops::round_all(Points::Torch, &mut ys);
            self.m.set(y, &ys)
        }

        fn attention(
            &mut self,
            qkv: u64,
            out: u64,
            len: usize,
            heads: usize,
            dim: usize,
        ) -> Result<()> {
            let qs = self.m.at(qkv, len * 3 * heads * dim)?;
            let mut o = vec![0f64; len * heads * dim];
            ref_ops::attention(&mut o, &qs, 0, len, heads, dim)
                .map_err(|_| Error::AttentionWindow)?;
            ref_ops::round_all(Points::Torch, &mut o);
            self.m.set(out, &o)
        }

        fn gelu(&mut self, x: u64, y: u64, count: usize) -> Result<()> {
            let xs = self.m.at(x, count)?;
            let ys: Vec<f64> = xs.iter().map(|v| ref_ops::bf16(ref_ops::gelu(*v))).collect();
            self.m.set(y, &ys)
        }

        fn sync(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// Cosine similarity of two equal-length vectors.
    pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::host::{cosine, Fake, Mem, Ref, Rng, TowerHost};
    use super::*;
    use crate::config::Audio;
    use crate::mel::Features;

    /// Mirrors `tower.zig:215`.
    #[test]
    fn bf16_bits_nearest_even() {
        assert_eq!(0x3f80u16, bf16_bits(1.0 + 1.0 / 256.0));
        assert_eq!(0x3f82u16, bf16_bits(1.0 + 3.0 / 256.0));
    }

    const SMALL: Audio = Audio {
        d: 8,
        layers: 2,
        heads: 2,
        ffn: 16,
        mels: 16,
        conv: 4,
        out: 6,
        window: 50,
        window_infer: 200,
        positions: 1500,
        conv_chunks: 500,
    };

    /// The schedule on the host binding against the float64 reference for a clip
    /// of `frames` frames, `group` chunks a pass.
    /// Upstream: `schedule_test.zig:222  fn towerCase`.
    fn tower_case(frames: usize, group: usize, want_windows: usize) {
        let mut mem = Mem::new();
        let mut fake = Fake::new();
        let w = Weights::load(SMALL, &mut fake, &mut mem, group).expect("tower weights");
        let mut rng = Rng::new(7);
        let data: Vec<f32> = (0..SMALL.mels * frames).map(|_| rng.norm_f32()).collect();
        let feats = Features {
            data,
            mels: SMALL.mels,
            frames,
        };
        let plan = chunks::Plan::init(SMALL, frames).expect("plan");
        assert_eq!(want_windows, plan.windows());
        let b = Buffers::alloc(SMALL, group, plan.rows, &mut mem).expect("buffers");
        let out = mem.allocate(2 * plan.rows * SMALL.out).expect("out");
        let mut host = TowerHost::new(&mem);
        assert_eq!(
            plan.rows,
            encode(&mut host, SMALL, &w, b, &feats, out).expect("encode")
        );
        // a lone chunk under 100 frames is convolved at its own length (the
        // package pads only to the longest chunk)
        assert_eq!(
            if frames < SMALL.chunk_frames() {
                frames
            } else {
                SMALL.chunk_frames()
            },
            host.conv1_frames
        );
        let mut rf = Ref::default();
        let want = tower_ref::run(
            SMALL,
            Points::Torch,
            chunks::Attention::Windows,
            &mut fake,
            &feats,
            &mut rf,
        )
        .expect("reference");
        let mut seen: usize = 0;
        for (stage, want_vals) in &rf.stages {
            let Some(got) = host.stages.get(stage) else {
                continue;
            };
            seen += 1;
            assert_eq!(want_vals.len(), got.len());
            let c = cosine(got, want_vals);
            if c < 0.9999 {
                eprintln!("{frames} frames, stage {stage}: cosine {c}");
            }
            assert!(c >= 0.9999, "{frames} frames, stage {stage}: cosine {c}");
        }
        assert!(seen >= SMALL.layers + 4); // embed, each layer, ln_post, proj1, audio_rows
        // conv_out, before the positions, chunk after chunk at the plan's chunk rows
        assert_eq!(
            plan.chunks * plan.chunk_rows * SMALL.d,
            host.conv_out.len()
        );
        assert_eq!(rf.conv_out.len(), host.conv_out.len());
        assert!(cosine(&host.conv_out, &rf.conv_out) >= 0.9999);
        let _ = want;
    }

    /// Mirrors `schedule_test.zig:266`: a host binding matches the float64
    /// reference at torch's points, two windows, a short chunk.
    #[test]
    fn tower_schedule_host_binding_matches_the_reference_two_windows_short_chunk() {
        tower_case(350, 3, 2); // groups of 3 over 4 chunks: one short group, a 50-frame last chunk padded to 100
    }

    /// Mirrors `schedule_test.zig:270`: a group of no chunks is refused.
    #[test]
    fn tower_weights_a_group_of_no_chunks_is_refused() {
        let mut mem = Mem::new();
        let mut fake = Fake::new();
        let err = Weights::load(SMALL, &mut fake, &mut mem, 0).unwrap_err();
        assert_eq!(err, Error::EmptyChunkGroup);
    }

    /// Mirrors `schedule_test.zig:279`: a lone chunk of 50 or 99 frames,
    /// convolved at its own length.
    #[test]
    fn tower_schedule_a_lone_chunk_of_50_or_99_frames_uses_its_own_length() {
        tower_case(50, 3, 1);
        tower_case(99, 3, 1);
    }
}
