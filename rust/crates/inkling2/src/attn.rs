//! Inkling 2's attention on the host: the formula in float64, and in fp32 at
//! Transformers' eager rounding points.
//!
//! Port of `zig/src/families/inkling2/attn.zig` (324 lines). Upstream's
//! comptime `T` becomes the two entry points [`attend_f64`] and
//! [`attend_f32`]; the arithmetic order of each is kept.

/// The widest head, the most bias states and the most keys of a row.
pub const MOST_HD: usize = 128;
pub const MOST_REL: usize = 32;
pub const MOST_KEYS: usize = 8192;

/// `rows` rows from position `pos0` over the cache's positions; `window` 0:
/// all keys (attn.zig:11 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub pos0: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub drel: usize,
    pub rext: usize,
    pub window: usize,
}

/// The bf16 inputs as f32 (attn.zig:14 Inputs).
#[derive(Clone, Copy, Debug)]
pub struct Inputs<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub rel: &'a [f32],
    pub proj: &'a [f32],
    pub sink: &'a [f32],
    pub gate: &'a [f32],
}

/// The attention's refusal (attn.zig:16 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnError {
    AttnShape,
}

impl std::fmt::Display for AttnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AttnShape")
    }
}

impl std::error::Error for AttnError {}

/// Refuses empty sizes, ungrouped heads, sizes past the limits, over 65535
/// rows and arrays of other lengths (attn.zig:19 shaped).
///
/// # Errors
/// [`AttnError::AttnShape`] for any mismatch.
pub fn shaped(s: Shape, input: &Inputs<'_>, out_len: usize) -> Result<(), AttnError> {
    shaped_within(s, input, out_len, MOST_KEYS)
}

/// [`shaped`] with `keys` as the most keys of a row (attn.zig:24).
///
/// # Errors
/// [`AttnError::AttnShape`] for any mismatch.
pub fn shaped_within(
    s: Shape,
    input: &Inputs<'_>,
    out_len: usize,
    keys: usize,
) -> Result<(), AttnError> {
    if s.heads == 0 || s.kv_heads == 0 || s.heads % s.kv_heads != 0 {
        return Err(AttnError::AttnShape);
    }
    if s.hd == 0 || s.hd > MOST_HD || s.drel == 0 || s.drel > MOST_REL || s.rext == 0 {
        return Err(AttnError::AttnShape);
    }
    if s.rows == 0 || s.rows > 65535 {
        return Err(AttnError::AttnShape);
    }
    let pos = s.pos0 + s.rows;
    if (if s.window == 0 { pos } else { s.window }) > keys {
        return Err(AttnError::AttnShape);
    }
    let out = s.rows * s.heads * s.hd;
    let cache = pos * s.kv_heads * s.hd;
    if out_len != out
        || input.q.len() != out
        || input.gate.len() != out
        || input.k.len() != cache
        || input.v.len() != cache
    {
        return Err(AttnError::AttnShape);
    }
    if input.rel.len() != s.rows * s.heads * s.drel
        || input.proj.len() != s.drel * s.rext
        || input.sink.len() != s.rows * s.heads
    {
        return Err(AttnError::AttnShape);
    }
    Ok(())
}

/// The first key a row at position `t` attends (attn.zig:37 first).
pub fn first(s: Shape, t: usize) -> usize {
    if s.window > 0 && t + 1 > s.window {
        t + 1 - s.window
    } else {
        0
    }
}

/// The reference's scale, `head_dim ^ -0.5`, at `hd` (attn.zig:42
/// scaleOf).
pub fn scale_of(hd: usize) -> f64 {
    (hd as f64).powf(-0.5)
}

fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) & 0xffff_0000)
}

fn rnd(rounded: bool, x: f32) -> f32 {
    if rounded { bf16_round(x) } else { x }
}

/// A warp's xor-tree sum of its 32 lanes: every lane ends with the same bits
/// (attn.zig:47 tree).
fn tree(lane: &mut [f32; 32]) -> f32 {
    let mut o: usize = 16;
    while o > 0 {
        let before = *lane;
        for i in 0..32 {
            lane[i] = before[i] + before[i ^ o];
        }
        o >>= 1;
    }
    lane[0]
}

/// The formula in float64 (attn.zig:61 attend with `T = f64`).
///
/// # Errors
/// [`AttnError::AttnShape`] for a bad shape or arrays.
pub fn attend_f64(s: Shape, input: &Inputs<'_>, out: &mut [f64]) -> Result<(), AttnError> {
    shaped(s, input, out.len())?;
    for row in 0..s.rows {
        for h in 0..s.heads {
            let at = (row * s.heads + h) * s.hd;
            head_f64(s, input, row, h, &mut out[at..][..s.hd]);
        }
    }
    Ok(())
}

fn head_f64(s: Shape, input: &Inputs<'_>, row: usize, h: usize, out: &mut [f64]) {
    let t = s.pos0 + row;
    let lo = first(s, t);
    let nk = t - lo + 1;
    let kh = h / (s.heads / s.kv_heads);
    let hrow = row * s.heads + h;
    let q = &input.q[hrow * s.hd..][..s.hd];
    let rel = &input.rel[hrow * s.drel..][..s.drel];
    let mut lg = vec![0f64; nk];
    for (j, l) in lg.iter_mut().enumerate() {
        let key = lo + j;
        let k = &input.k[(key * s.kv_heads + kh) * s.hd..][..s.hd];
        let mut v = scaled_dot_f64(q, k, scale_of(s.hd));
        let dist = t - key;
        if dist < s.rext {
            v = biased_f64(v, rel, input.proj, s.rext, dist);
        }
        *l = v;
    }
    let sink: f64 = f64::from(input.sink[hrow]);
    let mut m = sink;
    for l in &lg {
        m = m.max(*l);
    }
    let mut z = softmax_sum_f64(&mut lg, m);
    z += (sink - m).exp();
    for l in &mut lg {
        *l /= z;
    }
    for (d, o) in out.iter_mut().enumerate() {
        let mut acc = 0f64;
        for (j, l) in lg.iter().enumerate() {
            acc += l * f64::from(input.v[((lo + j) * s.kv_heads + kh) * s.hd + d]);
        }
        let g = f64::from(input.gate[hrow * s.hd + d]);
        *o = acc * (1.0 / (1.0 + (-g).exp()));
    }
}

/// The formula in fp32 at the eager model's rounding points (attn.zig:61
/// attend with `T = f32`); `rounded` applies Transformers' bf16 cuts.
///
/// # Errors
/// [`AttnError::AttnShape`] for a bad shape or arrays.
pub fn attend_f32(
    rounded: bool,
    s: Shape,
    input: &Inputs<'_>,
    out: &mut [f32],
) -> Result<(), AttnError> {
    shaped(s, input, out.len())?;
    for row in 0..s.rows {
        for h in 0..s.heads {
            let at = (row * s.heads + h) * s.hd;
            head_f32(rounded, s, input, row, h, &mut out[at..][..s.hd]);
        }
    }
    Ok(())
}

fn head_f32(rounded: bool, s: Shape, input: &Inputs<'_>, row: usize, h: usize, out: &mut [f32]) {
    let t = s.pos0 + row;
    let lo = first(s, t);
    let nk = t - lo + 1;
    let kh = h / (s.heads / s.kv_heads);
    let hrow = row * s.heads + h;
    let q = &input.q[hrow * s.hd..][..s.hd];
    let rel = &input.rel[hrow * s.drel..][..s.drel];
    let scale = scale_of(s.hd) as f32;
    let mut lg = vec![0f32; nk];
    for (j, l) in lg.iter_mut().enumerate() {
        let key = lo + j;
        let k = &input.k[(key * s.kv_heads + kh) * s.hd..][..s.hd];
        let mut v = scaled_dot_f32(rounded, q, k, scale);
        let dist = t - key;
        if dist < s.rext {
            v = biased_f32(rounded, v, rel, input.proj, s.rext, dist);
        }
        *l = v;
    }
    let sink = input.sink[hrow];
    let mut m = sink;
    for l in &lg {
        m = m.max(*l);
    }
    let mut z = softmax_sum_f32(&mut lg, m);
    z += (sink - m).exp();
    for l in &mut lg {
        *l = rnd(rounded, *l / z);
    }
    for (d, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for (j, l) in lg.iter().enumerate() {
            acc = l.mul_add(input.v[((lo + j) * s.kv_heads + kh) * s.hd + d], acc);
        }
        let g = input.gate[hrow * s.hd + d];
        let y = rnd(rounded, acc);
        let gated = y * (1.0 / (1.0 + (-g).exp()));
        *o = rnd(rounded, gated);
    }
}

fn scaled_dot_f64(q: &[f32], k: &[f32], scale: f64) -> f64 {
    let mut sum = 0f64;
    for (a, b) in q.iter().zip(k) {
        sum += f64::from(*a) * f64::from(*b);
    }
    sum * scale
}

fn scaled_dot_f32(rounded: bool, q: &[f32], k: &[f32], scale: f32) -> f32 {
    let mut lane = [0f32; 32];
    for (i, l) in lane.iter_mut().enumerate() {
        let mut j = i;
        while j < q.len() {
            *l = q[j].mul_add(k[j], *l);
            j += 32;
        }
    }
    rnd(rounded, rnd(rounded, tree(&mut lane)) * scale)
}

fn biased_f64(l: f64, rel: &[f32], proj: &[f32], rext: usize, dist: usize) -> f64 {
    let mut r = 0f64;
    for (j, a) in rel.iter().enumerate() {
        r += f64::from(*a) * f64::from(proj[j * rext + dist]);
    }
    l + r
}

fn biased_f32(rounded: bool, l: f32, rel: &[f32], proj: &[f32], rext: usize, dist: usize) -> f32 {
    let mut lane = [0f32; 32];
    for (j, a) in rel.iter().enumerate() {
        lane[j] = a * proj[j * rext + dist];
    }
    rnd(rounded, l + rnd(rounded, tree(&mut lane)))
}

fn softmax_sum_f64(lg: &mut [f64], m: f64) -> f64 {
    let mut sum = 0f64;
    for l in lg.iter_mut() {
        *l = (*l - m).exp();
        sum += *l;
    }
    sum
}

fn softmax_sum_f32(lg: &mut [f32], m: f32) -> f32 {
    let mut thread = [0f32; 128];
    for (j, l) in lg.iter_mut().enumerate() {
        *l = (*l - m).exp();
        thread[j % 128] += *l;
    }
    let mut warp = [0f32; 4];
    for (i, w) in warp.iter_mut().enumerate() {
        let mut lane: [f32; 32] = thread[32 * i..][..32].try_into().expect("32 lanes");
        *w = tree(&mut lane);
    }
    (warp[0] + warp[1]) + (warp[2] + warp[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Upstream's first walk (attn.zig:149): one key and no bias leave the
    /// softmax a sink and a key; the gate scales the output.
    #[test]
    fn one_key_leaves_the_softmax_a_sink_and_a_key() {
        let s = Shape {
            rows: 1,
            pos0: 0,
            heads: 1,
            kv_heads: 1,
            hd: 2,
            drel: 1,
            rext: 4,
            window: 0,
        };
        let input = Inputs {
            q: &[1.0, 2.0],
            k: &[3.0, 4.0],
            v: &[10.0, 20.0],
            rel: &[0.0],
            proj: &[0.0; 4],
            sink: &[0.0],
            gate: &[0.0, 0.0],
        };
        let mut y = [0f64; 2];
        attend_f64(s, &input, &mut y).unwrap();
        let l = 11.0 / 2.0f64.sqrt();
        let p = l.exp() / (l.exp() + 1.0);
        assert!(close(p * 10.0 / 2.0, y[0], 1e-12));
        assert!(close(p * 20.0 / 2.0, y[1], 1e-12));
    }

    /// Upstream's bias walk (attn.zig:161): the bias adds under `rext`, not
    /// at or past it.
    #[test]
    fn the_bias_adds_below_rext_only() {
        let s = Shape {
            rows: 1,
            pos0: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 1,
            window: 0,
        };
        let input = Inputs {
            q: &[0.0],
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            rel: &[1.0],
            proj: &[3.0],
            sink: &[-100.0],
            gate: &[100.0],
        };
        let mut y = [0f64; 1];
        attend_f64(s, &input, &mut y).unwrap();
        let p1 = 3.0f64.exp() / (3.0f64.exp() + 1.0);
        assert!(close((1.0 - p1) + p1 * 2.0, y[0], 1e-12));
    }

    /// Upstream's window walk (attn.zig:172): the window drops older keys.
    #[test]
    fn the_window_drops_keys_older_than_its_width() {
        let s = Shape {
            rows: 1,
            pos0: 3,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 8,
            window: 2,
        };
        let zeros = [0f32; 8];
        let input = Inputs {
            q: &[0.0],
            k: &[0.0; 4],
            v: &[10.0, 20.0, 30.0, 40.0],
            rel: &[0.0],
            proj: &zeros,
            sink: &[-100.0],
            gate: &[100.0],
        };
        let mut y = [0f64; 1];
        attend_f64(s, &input, &mut y).unwrap();
        assert!(close(35.0, y[0], 1e-9));
        let wide = Shape { window: 3, ..s };
        attend_f64(wide, &input, &mut y).unwrap();
        assert!(close(30.0, y[0], 1e-9));
    }

    /// Upstream's grouped-head walk (attn.zig:186): a head reads its
    /// group's keys.
    #[test]
    fn grouped_heads_read_their_groups_keys() {
        let s = Shape {
            rows: 1,
            pos0: 0,
            heads: 4,
            kv_heads: 2,
            hd: 1,
            drel: 1,
            rext: 1,
            window: 0,
        };
        let input = Inputs {
            q: &[0.0; 4],
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            rel: &[0.0; 4],
            proj: &[0.0],
            sink: &[-100.0; 4],
            gate: &[100.0; 4],
        };
        let mut y = [0f64; 4];
        attend_f64(s, &input, &mut y).unwrap();
        for (i, want) in [1.0, 1.0, 2.0, 2.0].into_iter().enumerate() {
            assert!(close(want, y[i], 1e-9));
        }
    }

    /// Upstream's non-finite walk (attn.zig:197): a NaN logit or sink makes
    /// the head NaN; an infinite value under a weight stays infinite.
    #[test]
    fn a_nan_logit_or_sink_is_nan_and_an_infinite_value_stays_infinite() {
        let nan = f32::NAN;
        let s = Shape {
            rows: 1,
            pos0: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 2,
            window: 0,
        };
        let base = Inputs {
            q: &[1.0],
            k: &[1.0, 1.0],
            v: &[1.0, 2.0],
            rel: &[0.0],
            proj: &[0.0, 0.0],
            sink: &[0.0],
            gate: &[0.0],
        };
        let mut y64 = [0f64; 1];
        let mut y32 = [0f32; 1];
        let sink_nan = [nan];
        let k_nan = [nan, 1.0];
        let v_inf = [f32::INFINITY, 2.0];
        let mut input = base;
        input.sink = &sink_nan;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(y64[0].is_nan() && y32[0].is_nan());
        input = base;
        input.k = &k_nan;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(y64[0].is_nan() && y32[0].is_nan());
        input = base;
        input.v = &v_inf;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(y64[0].is_infinite() && y32[0].is_infinite());
    }

    /// Upstream's infinite-sink walk (attn.zig:218): a +inf sink is NaN, the
    /// same inputs with a finite one are finite.
    #[test]
    fn a_positive_infinite_sink_is_nan() {
        let s = Shape {
            rows: 1,
            pos0: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 2,
            window: 0,
        };
        let base = Inputs {
            q: &[1.0],
            k: &[1.0, 1.0],
            v: &[1.0, 2.0],
            rel: &[0.0],
            proj: &[0.0, 0.0],
            sink: &[0.0],
            gate: &[0.0],
        };
        let mut y64 = [0f64; 1];
        let mut y32 = [0f32; 1];
        let sink_inf = [f32::INFINITY];
        let sink_zero = [0.0];
        let mut input = base;
        input.sink = &sink_inf;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(y64[0].is_nan() && y32[0].is_nan());
        input.sink = &sink_zero;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(y64[0].is_finite() && y32[0].is_finite());
    }

    /// Upstream's negative-infinite sink walk (attn.zig:233): it adds
    /// nothing to the softmax.
    #[test]
    fn a_negative_infinite_sink_adds_nothing() {
        let s = Shape {
            rows: 1,
            pos0: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 2,
            window: 0,
        };
        let base = Inputs {
            q: &[1.0],
            k: &[1.0, 1.0],
            v: &[1.0, 2.0],
            rel: &[0.0],
            proj: &[0.0, 0.0],
            sink: &[0.0],
            gate: &[0.0],
        };
        let mut y64 = [0f64; 1];
        let mut y32 = [0f32; 1];
        let sink_neg = [f32::NEG_INFINITY];
        let sink_zero = [0.0];
        let mut input = base;
        input.sink = &sink_neg;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(close(0.75, y64[0], 1e-6) && (y32[0] - 0.75).abs() < 1e-6);
        input.sink = &sink_zero;
        attend_f64(s, &input, &mut y64).unwrap();
        attend_f32(false, s, &input, &mut y32).unwrap();
        assert!(y64[0] < 0.7 && y64[0] > 0.6);
        assert!(y32[0] < 0.7 && y32[0] > 0.6);
    }

    static BIG_ZEROS: [f32; 1 << 20] = [0.0; 1 << 20];

    fn fitting(s: Shape) -> Inputs<'static> {
        let out = s.rows * s.heads * s.hd;
        let cache = (s.pos0 + s.rows) * s.kv_heads * s.hd;
        Inputs {
            q: &BIG_ZEROS[..out],
            k: &BIG_ZEROS[..cache],
            v: &BIG_ZEROS[..cache],
            rel: &BIG_ZEROS[..s.rows * s.heads * s.drel],
            proj: &BIG_ZEROS[..s.drel * s.rext],
            sink: &BIG_ZEROS[..s.rows * s.heads],
            gate: &BIG_ZEROS[..out],
        }
    }

    /// Upstream's shape walk (attn.zig:258): each bad shape refuses on its
    /// own condition, with arrays that fit the shape.
    #[test]
    fn the_shape_gate_refuses_each_condition() {
        let ok = Shape {
            rows: 1,
            pos0: 0,
            heads: 2,
            kv_heads: 1,
            hd: 2,
            drel: 1,
            rext: 2,
            window: 0,
        };
        shaped(ok, &fitting(ok), 4).unwrap();
        let bad = AttnError::AttnShape;
        let with = |edit: &dyn Fn(&mut Shape)| {
            let mut s = ok;
            edit(&mut s);
            let input = fitting(s);
            assert_eq!(shaped(s, &input, s.rows * s.heads * s.hd).err(), Some(bad));
        };
        with(&|s| s.heads = 0);
        with(&|s| s.kv_heads = 0);
        with(&|s| {
            s.heads = 3;
            s.kv_heads = 2;
        });
        with(&|s| s.hd = 0);
        with(&|s| s.hd = MOST_HD + 1);
        with(&|s| s.drel = 0);
        with(&|s| s.drel = MOST_REL + 1);
        with(&|s| s.rext = 0);
        with(&|s| s.rows = 0);
        with(&|s| {
            s.rows = 65536;
            s.window = 4;
        });
        with(&|s| s.pos0 = MOST_KEYS);
        with(&|s| s.window = MOST_KEYS + 1);
        // the lengths, each alone
        let fit = fitting(ok);
        assert_eq!(shaped(ok, &fit, 3).err(), Some(bad));
        let mut short = fit;
        short.q = &BIG_ZEROS[..3];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
        short = fit;
        short.k = &BIG_ZEROS[..1];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
        short = fit;
        short.v = &BIG_ZEROS[..1];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
        short = fit;
        short.rel = &BIG_ZEROS[..1];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
        short = fit;
        short.proj = &BIG_ZEROS[..1];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
        short = fit;
        short.sink = &BIG_ZEROS[..1];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
        short = fit;
        short.gate = &BIG_ZEROS[..3];
        assert_eq!(shaped(ok, &short, 4).err(), Some(bad));
    }
}
