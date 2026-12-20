//! The image decoder on the host: the Metal kernels' bf16 rounding points and
//! float64 sums, one tile at a time.
//!
//! Port of `zig/src/families/h3/image_decoder_reference.zig` (247 lines).
//! Upstream's `@Vector(8, f64)` accumulation is emulated lane by lane with
//! LLVM's ordered left-to-right reduction, so the f64 sums match.

use tensorfold_core::bf16_round;

use crate::image_decoder as host;
use crate::picture_vae as vae;

const W: usize = host::WIDTH;
const D: usize = host::HEAD_DIM;
const F: usize = host::FFN;
const EPS: f32 = vae::EPS;
const SCALE: f64 = host::SCALE as f64;

/// The reference decoder's refusals.
#[derive(Debug)]
pub enum Error {
    H3BadLatentLength,
    /// A worker thread could not start.
    Spawn(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::H3BadLatentLength => f.write_str("H3BadLatentLength"),
            Error::Spawn(e) => write!(f, "spawn: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Spawn(e)
    }
}

/// The decoder's bf16 weights, laid out as `plan` says
/// (image_decoder_reference.zig:13).
#[derive(Clone, Copy)]
pub struct Model<'a> {
    pub w: &'a [u16],
    pub plan: host::Plan,
}

impl Model<'_> {
    fn head(&self, part: host::Head) -> &[u16] {
        &self.w[self.plan.head(part)..][..host::count(host::HEAD_PARTS[part as usize])]
    }

    fn block(&self, i: usize, part: host::Block) -> &[u16] {
        &self.w[self.plan.block(i, part)..][..host::count(host::BLOCK_PARTS[part as usize])]
    }

    fn tail(&self, part: host::Tail) -> &[u16] {
        &self.w[self.plan.tail(part)..][..host::count(host::TAIL_PARTS[part as usize])]
    }
}

/// A bf16 bit pattern as f32 (image_decoder_reference.zig:30).
fn val(b: u16) -> f32 {
    bf16_round::value(b)
}

/// f32 to bf16 and back, as a bf16 tensor op rounds its f32 result
/// (image_decoder_reference.zig:35).
fn r32(v: f32) -> f32 {
    bf16_round::round32(v)
}

/// f64 to bf16 in one rounding (image_decoder_reference.zig:40).
fn r64(v: f64) -> f32 {
    bf16_round::bf16(v) as f32
}

/// Eight f64 lanes accumulated over 8-wide chunks, then LLVM's ordered
/// left-to-right reduction from 0 (image_decoder_reference.zig:44).
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = [0f64; 8];
    let mut i: usize = 0;
    while i + 8 <= a.len() {
        for j in 0..8 {
            acc[j] += f64::from(a[i + j]) * f64::from(b[i + j]);
        }
        i += 8;
    }
    let mut s: f64 = 0.0;
    for v in acc {
        s += v;
    }
    while i < a.len() {
        s += f64::from(a[i]) * f64::from(b[i]);
        i += 1;
    }
    s
}

/// One worker's rows [first, last) of y, the slice starting at `first`
/// (image_decoder_reference.zig:61).
#[allow(clippy::too_many_arguments)]
fn run_part(
    x: &[f32],
    w: &[u16],
    b: &[u16],
    n: usize,
    k: usize,
    y: &mut [f32],
    first: usize,
    last: usize,
) {
    let mut row = [0f32; 8192];
    for j in 0..n {
        for (o, v) in row[..k].iter_mut().zip(&w[j * k..][..k]) {
            *o = val(*v);
        }
        for i in first..last {
            y[(i - first) * n + j] = r64(dot(&x[i * k..][..k], &row[..k]) + f64::from(val(b[j])));
        }
    }
}

/// y [rows, n] = bf16(x w^T + b), x [rows, k] bf16-exact, w [n, k] b [n] bf16;
/// `workers` threads (0: up to 16 cores) (image_decoder_reference.zig:58).
///
/// # Errors
/// A worker thread's start failure, or a length that panics as upstream's
/// assertion does.
#[allow(clippy::too_many_arguments)]
pub fn linear_in(
    x: &[f32],
    w: &[u16],
    b: &[u16],
    rows: usize,
    n: usize,
    k: usize,
    workers: usize,
    y: &mut [f32],
) -> Result<(), Error> {
    assert!(
        x.len() == rows * k && w.len() == n * k && b.len() == n && y.len() == rows * n && k <= 8192
    );
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let count = 16
        .min(if workers == 0 { 16 } else { workers })
        .min(cores)
        .min(n);
    if count <= 1 {
        run_part(x, w, b, n, k, y, 0, rows);
        return Ok(());
    }
    let chunk = rows.div_ceil(count).max(1);
    std::thread::scope(|scope| -> Result<(), Error> {
        for (t, part) in y.chunks_mut(chunk * n).enumerate() {
            let first = t * chunk;
            let last = (first + chunk).min(rows);
            if first >= last {
                break;
            }
            scope.spawn(move || run_part(x, w, b, n, k, part, first, last));
        }
        Ok(())
    })?;
    Ok(())
}

/// [`linear_in`] over every core: the self-test's whole-tile calls
/// (image_decoder_reference.zig:82).
///
/// # Errors
/// As [`linear_in`].
pub fn linear(
    x: &[f32],
    w: &[u16],
    b: &[u16],
    rows: usize,
    n: usize,
    k: usize,
    y: &mut [f32],
) -> Result<(), Error> {
    linear_in(x, w, b, rows, n, k, 0, y)
}

/// RMSNorm a row of 1,024: bf16((x * rsqrt(mean(x^2) + eps)) * g), the
/// products in f32 (image_decoder_reference.zig:87).
pub fn rms(x: &[f32], g: &[u16], y: &mut [f32]) {
    let mut s: f64 = 0.0;
    for v in x {
        s += f64::from(*v) * f64::from(*v);
    }
    let ms: f32 = (s / x.len() as f64) as f32;
    let inv: f32 = (1.0 / f64::from(ms + EPS).sqrt()) as f32;
    for ((o, v), gv) in y.iter_mut().zip(x).zip(g) {
        *o = r32(v * inv * val(*gv));
    }
}

/// The first `cells` rows of a tile's sequence: its raw latent [24, h, w]
/// through post_quant_conv and x_embedder
/// (image_decoder_reference.zig:96).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths, or a tile refusal.
pub fn embed(
    m: &Model<'_>,
    latent: &[f32],
    h: usize,
    w: usize,
    x: &mut [f32],
) -> Result<(), Error> {
    let cells = h * w;
    let n = host::tokens(h, w).map_err(|_| Error::H3BadLatentLength)?;
    if latent.len() != host::CHANNELS * cells || x.len() != n * W {
        return Err(Error::H3BadLatentLength);
    }
    let pw = m.head(host::Head::PostW);
    let pb = m.head(host::Head::PostB);
    let ew = m.head(host::Head::EmbedW);
    let eb = m.head(host::Head::EmbedB);
    for t in 0..n {
        let out = &mut x[t * W..][..W];
        match host::token(t, cells).map_err(|_| Error::H3BadLatentLength)? {
            host::Token::Cell(c) => {
                let mut inp = [0f32; host::CHANNELS];
                let mut tok = [0f32; host::CHANNELS];
                for (k, v) in inp.iter_mut().enumerate() {
                    *v = r32(latent[k * cells + c]);
                }
                for (o, v) in tok.iter_mut().enumerate() {
                    let mut s: f64 = 0.0;
                    for (k, iv) in inp.iter().enumerate() {
                        s += f64::from(val(pw[o * host::CHANNELS + k])) * f64::from(*iv);
                    }
                    *v = r64(s + f64::from(val(pb[o])));
                }
                for (j, v) in out.iter_mut().enumerate() {
                    let mut s: f64 = 0.0;
                    for (k, tv) in tok.iter().enumerate() {
                        s += f64::from(val(ew[j * host::CHANNELS + k])) * f64::from(*tv);
                    }
                    *v = r64(s + f64::from(val(eb[j])));
                }
            }
            host::Token::Register(r) => {
                for (v, b) in out
                    .iter_mut()
                    .zip(&m.head(host::Head::Registers)[r * W..][..W])
                {
                    *v = val(*b);
                }
            }
            host::Token::Zero => out.fill(0.0),
        }
    }
    Ok(())
}

/// q and k of one head RMS-normed to bf16 and rotated over their first 32
/// dims, as the heads kernel does (image_decoder_reference.zig:131).
pub fn turn(src: &[f32], cos: &[u16], sin: &[u16], out: &mut [f32]) {
    let mut s: f64 = 0.0;
    for v in src {
        s += f64::from(*v) * f64::from(*v);
    }
    let ms: f32 = (s / D as f64) as f32;
    let inv: f32 = (1.0 / f64::from(ms + EPS).sqrt()) as f32;
    let mut n = [0f32; D];
    for (o, v) in n.iter_mut().zip(src) {
        *o = r32(v * inv);
    }
    let half = vae::ROTATED / 2;
    for i in 0..vae::ROTATED {
        let other = if i < half { -n[i + half] } else { n[i - half] };
        out[i] = r32(r32(n[i] * val(cos[i])) + r32(other * val(sin[i])));
    }
    out[vae::ROTATED..D].copy_from_slice(&n[vae::ROTATED..D]);
}

/// Scratch for one tile's layer; `workers` threads a linear runs (0: every
/// core), for one tile a thread (image_decoder_reference.zig:148).
pub struct Scratch {
    pub xn: Vec<f32>,
    pub qkv: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub o: Vec<f32>,
    pub y: Vec<f32>,
    pub wide: Vec<f32>,
    pub act: Vec<f32>,
    pub workers: usize,
}

impl Scratch {
    /// The buffers for `n` tokens (image_decoder_reference.zig:160).
    #[must_use]
    pub fn init(n: usize) -> Scratch {
        Scratch {
            xn: vec![0.0; n * W],
            qkv: vec![0.0; n * 3 * W],
            q: vec![0.0; n * W],
            k: vec![0.0; n * W],
            v: vec![0.0; n * W],
            o: vec![0.0; n * W],
            y: vec![0.0; n * W],
            wide: vec![0.0; n * 2 * F],
            act: vec![0.0; n * F],
            workers: 0,
        }
    }
}

/// Block `layer` on a tile's sequence x [n, 1,024] in place, the rotary table
/// [n, 32] of its tokens (image_decoder_reference.zig:171).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths, or a linear's start
/// failure.
pub fn layer(
    m: &Model<'_>,
    s: &mut Scratch,
    index: usize,
    x: &mut [f32],
    n: usize,
    cos: &[u16],
    sin: &[u16],
) -> Result<(), Error> {
    if x.len() != n * W || cos.len() != n * vae::ROTATED || sin.len() != cos.len() {
        return Err(Error::H3BadLatentLength);
    }
    for t in 0..n {
        rms(
            &x[t * W..][..W],
            m.block(index, host::Block::Norm1),
            &mut s.xn[t * W..][..W],
        );
    }
    linear_in(
        &s.xn[..n * W],
        m.block(index, host::Block::QkvW),
        m.block(index, host::Block::QkvB),
        n,
        3 * W,
        W,
        s.workers,
        &mut s.qkv[..n * 3 * W],
    )?;
    // per head: q and k normed and turned, v as it is; stored [head, token, 64]
    for t in 0..n {
        for hd in 0..host::HEADS {
            let src = &s.qkv[t * 3 * W + hd * 3 * D..][..3 * D];
            let at = (hd * n + t) * D;
            let c = &cos[t * vae::ROTATED..][..vae::ROTATED];
            let sn = &sin[t * vae::ROTATED..][..vae::ROTATED];
            turn(&src[..D], c, sn, &mut s.q[at..][..D]);
            turn(&src[D..2 * D], c, sn, &mut s.k[at..][..D]);
            s.v[at..][..D].copy_from_slice(&src[2 * D..3 * D]);
        }
    }
    let mut p = [0f64; host::MOST_TOKENS];
    for hd in 0..host::HEADS {
        for t in 0..n {
            let q = &s.q[(hd * n + t) * D..][..D];
            let mut top: f64 = f64::NEG_INFINITY;
            for j in 0..n {
                p[j] = dot(q, &s.k[(hd * n + j) * D..][..D]) * SCALE;
                top = top.max(p[j]);
            }
            let mut total: f64 = 0.0;
            for e in &mut p[..n] {
                *e = (*e - top).exp();
                total += *e;
            }
            for d in 0..D {
                let mut acc: f64 = 0.0;
                for j in 0..n {
                    acc += p[j] * f64::from(s.v[(hd * n + j) * D + d]);
                }
                s.o[t * W + hd * D + d] = r64(acc / total);
            }
        }
    }
    linear_in(
        &s.o[..n * W],
        m.block(index, host::Block::OutW),
        m.block(index, host::Block::OutB),
        n,
        W,
        W,
        s.workers,
        &mut s.y[..n * W],
    )?;
    residual(x, &s.y[..n * W], m.block(index, host::Block::Scale1));
    for t in 0..n {
        rms(
            &x[t * W..][..W],
            m.block(index, host::Block::Norm2),
            &mut s.xn[t * W..][..W],
        );
    }
    linear_in(
        &s.xn[..n * W],
        m.block(index, host::Block::W1W),
        m.block(index, host::Block::W1B),
        n,
        2 * F,
        W,
        s.workers,
        &mut s.wide[..n * 2 * F],
    )?;
    for t in 0..n {
        for j in 0..F {
            let g = s.wide[t * 2 * F + j];
            let silu = r32(g / (1.0 + (-g).exp()));
            s.act[t * F + j] = r32(silu * s.wide[t * 2 * F + F + j]);
        }
    }
    linear_in(
        &s.act[..n * F],
        m.block(index, host::Block::W2W),
        m.block(index, host::Block::W2B),
        n,
        W,
        F,
        s.workers,
        &mut s.y[..n * W],
    )?;
    residual(x, &s.y[..n * W], m.block(index, host::Block::Scale2));
    Ok(())
}

/// x = bf16(x + bf16(y * s)) per channel, the LayerScale residual in bf16
/// elementwise (image_decoder_reference.zig:220).
pub fn residual(x: &mut [f32], y: &[f32], s: &[u16]) {
    for (i, (o, v)) in x.iter_mut().zip(y).enumerate() {
        *o = r32(*o + r32(v * val(s[i % W])));
    }
}

/// norm_out (f32 LayerNorm, rounded to bf16 for proj_out) and proj_out on the
/// first `cells` rows: out [cells, 768] (image_decoder_reference.zig:225).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for short buffers, or a linear's start
/// failure.
pub fn final_(
    m: &Model<'_>,
    s: &mut Scratch,
    x: &[f32],
    cells: usize,
    out: &mut [f32],
) -> Result<(), Error> {
    if x.len() < cells * W || out.len() != cells * host::PATCH {
        return Err(Error::H3BadLatentLength);
    }
    let g = m.tail(host::Tail::NormW);
    let b = m.tail(host::Tail::NormB);
    for t in 0..cells {
        let row = &x[t * W..][..W];
        let mut sum: f64 = 0.0;
        for v in row {
            sum += f64::from(*v);
        }
        let mean = sum / W as f64;
        let mut sq: f64 = 0.0;
        for v in row {
            sq += (f64::from(*v) - mean) * (f64::from(*v) - mean);
        }
        let rstd = 1.0 / (sq / W as f64 + f64::from(EPS)).sqrt();
        for (((o, v), gv), bv) in s.xn[t * W..][..W].iter_mut().zip(row).zip(g).zip(b) {
            *o = r64((f64::from(*v) - mean) * rstd * f64::from(val(*gv)) + f64::from(val(*bv)));
        }
    }
    linear_in(
        &s.xn[..cells * W],
        m.tail(host::Tail::ProjW),
        m.tail(host::Tail::ProjB),
        cells,
        host::PATCH,
        W,
        s.workers,
        out,
    )
}

/// A tile's raw latent [24, h, w] at cell (row, col) of a latent
/// [24, rows, cols] (image_decoder_reference.zig:243).
#[allow(clippy::too_many_arguments)]
pub fn crop(
    latent: &[f32],
    rows: usize,
    cols: usize,
    row: usize,
    col: usize,
    h: usize,
    w: usize,
    out: &mut [f32],
) {
    for c in 0..host::CHANNELS {
        for y in 0..h {
            out[(c * h + y) * w..][..w]
                .copy_from_slice(&latent[(c * rows + row + y) * cols + col..][..w]);
        }
    }
}
