//! The joint schema head on the host (Cloudflare `JointSchemaHead.forward`):
//! FP64, or rounding where BF16 torch does.
//!
//! Port of `zig/src/core/joint_schema/reference.zig` (236 lines). Upstream's
//! arena becomes owned vectors (the port takes no allocator).

use super::reference_attn as attn;
use crate::act_ref;
use crate::bf16_round;
use crate::joint_schema::tensors;
use tensorfold_safetensors::Tensor;

/// fp64: every step exact in float64 on the BF16 weights; bf16: each step's
/// output rounded to BF16 as the head's.
///
/// Upstream: `reference.zig:11  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Fp64,
    Bf16,
}

/// One record's readout: spans are [start, end) rows; options grouped by
/// question, in encoding order.
///
/// Upstream: `reference.zig:14  pub const Record`.
#[derive(Clone, Copy, Debug)]
pub struct Record<'a> {
    pub ids: &'a [u32],
    pub question_spans: &'a [[u32; 2]],
    /// noul 0, choice 1, score 2.
    pub question_types: &'a [u8],
    pub option_spans: &'a [[u32; 2]],
    /// Each option's question, non-decreasing.
    pub option_question: &'a [u32],
}

/// The output-embedding table (`lm_head.weight`): `rows` rows of hidden-size
/// BF16 values, little-endian.
///
/// Upstream: `reference.zig:23  pub const Table`.
#[derive(Clone, Copy, Debug)]
pub struct Table<'a> {
    pub bytes: &'a [u8],
    pub rows: usize,
}

/// The walk's context: the rounding mode (upstream's allocator is the port's own
/// owned vectors).
///
/// Upstream: `reference.zig:25  pub const Ctx`.
#[derive(Clone, Copy, Debug)]
pub struct Ctx {
    pub mode: Mode,
}

impl Ctx {
    /// A module output: rounded once to BF16 in bf16 mode, exact in fp64 mode.
    ///
    /// Upstream: `reference.zig:30  pub fn r`.
    pub fn r(&self, x: f64) -> f64 {
        if self.mode == Mode::Bf16 {
            bf16_round::bf16(x)
        } else {
            x
        }
    }
}

/// `F.normalize`'s epsilon.
///
/// Upstream: `reference.zig:35  pub const normalize_eps`.
pub const NORMALIZE_EPS: f64 = 1e-12;
/// `F.cosine_similarity`'s epsilon, each norm clamped on its own.
///
/// Upstream: `reference.zig:36  pub const cosine_eps`.
pub const COSINE_EPS: f64 = 1e-8;

/// A BF16 tensor's element i.
///
/// Upstream: `reference.zig:39  pub fn at`.
pub fn at(t: &Tensor<'_>, i: usize) -> f64 {
    f64::from(bf16_round::value(u16::from_le_bytes(
        t.data[2 * i..][..2].try_into().expect("2 bytes"),
    )))
}

/// `x Wᵀ + b` over `n` rows with the weight rows first..first+out (and their
/// bias entries), one rounding per output.
///
/// Upstream: `reference.zig:44  pub fn linearRows`.
pub fn linear_rows(
    c: Ctx,
    x: &[f64],
    n: usize,
    w: &Tensor<'_>,
    b: Option<&Tensor<'_>>,
    first: usize,
    out: usize,
) -> Vec<f64> {
    let r#in = w.dim(1);
    assert_eq!(x.len(), n * r#in, "the rows match the weight's input width");
    let wide: Vec<f64> = (0..out * r#in).map(|i| at(w, first * r#in + i)).collect();
    let mut y = vec![0.0; n * out];
    for row in 0..n {
        for o in 0..out {
            let mut s: f64 = b.map_or(0.0, |bias| at(bias, first + o));
            for (p, q) in x[row * r#in..][..r#in].iter().zip(&wide[o * r#in..][..r#in]) {
                s += p * q;
            }
            y[row * out + o] = c.r(s);
        }
    }
    y
}

/// Upstream: `reference.zig:59  pub fn linear`.
pub fn linear(
    c: Ctx,
    x: &[f64],
    n: usize,
    l: &tensors::Linear<'_>,
) -> Vec<f64> {
    linear_rows(c, x, n, &l.weight, l.bias.as_ref(), 0, l.weight.dim(0))
}

fn project(c: Ctx, x: &[f64], n: usize, w: &Tensor<'_>) -> Vec<f64> {
    linear_rows(c, x, n, w, None, 0, w.dim(0))
}

/// Affine LayerNorm (eps 1e-5) over each row, biased variance; one rounding per
/// output.
///
/// Upstream: `reference.zig:68  pub fn layerNorm`.
pub fn layer_norm(c: Ctx, x: &[f64], n: usize, norm: &tensors::Norm<'_>) -> Vec<f64> {
    let d = norm.weight.dim(0);
    let mut y = vec![0.0; n * d];
    for row in 0..n {
        let v = &x[row * d..][..d];
        let mut mean: f64 = 0.0;
        for e in v {
            mean += e;
        }
        mean /= d as f64;
        let mut vari: f64 = 0.0;
        for e in v {
            vari += (e - mean) * (e - mean);
        }
        let inv = 1.0 / (vari / d as f64 + 1e-5).sqrt();
        for i in 0..d {
            y[row * d + i] = c.r((v[i] - mean) * inv * at(&norm.weight, i) + at(&norm.bias, i));
        }
    }
    y
}

/// Exact (erf) GELU in place.
///
/// Upstream: `reference.zig:85  pub fn gelu`.
pub fn gelu(c: Ctx, x: &mut [f64]) {
    for v in x.iter_mut() {
        *v = c.r(0.5 * *v * (1.0 + act_ref::erf(*v / std::f64::consts::SQRT_2)));
    }
}

/// `x += y`, each sum rounded (a residual add).
///
/// Upstream: `reference.zig:90  pub fn addInto`.
pub fn add_into(c: Ctx, x: &mut [f64], y: &[f64]) {
    for (p, q) in x.iter_mut().zip(y) {
        *p = c.r(*p + q);
    }
}

/// Softmax in float64 (callers round its outputs where the head does).
///
/// Upstream: `reference.zig:95  pub fn softmax`.
pub fn softmax(x: &mut [f64]) {
    let mut m = f64::NEG_INFINITY;
    for v in x.iter() {
        m = m.max(*v);
    }
    let mut s: f64 = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut s: f64 = 0.0;
    for (p, q) in x.iter().zip(y) {
        s += p * q;
    }
    s
}

/// The mean of rows span[0]..span[1] of `x` (rows of `d`), one rounding.
fn mean_rows(c: Ctx, x: &[f64], d: usize, span: [u32; 2], out: &mut [f64]) {
    out.fill(0.0);
    for row in span[0]..span[1] {
        for (o, v) in out.iter_mut().zip(&x[row as usize * d..][..d]) {
            *o += v;
        }
    }
    let n = f64::from(span[1] - span[0]);
    for o in out.iter_mut() {
        *o = c.r(*o / n);
    }
}

/// `F.normalize(x, dim=-1)`: x / max(‖x‖, 1e-12), the norm and each quotient
/// rounded.
///
/// Upstream: `reference.zig:123  pub fn normalize`.
pub fn normalize(c: Ctx, x: &[f64], out: &mut [f64]) {
    let n = c.r(c.r(dot(x, x).sqrt()).max(NORMALIZE_EPS));
    for (o, v) in out.iter_mut().zip(x) {
        *o = c.r(v / n);
    }
}

/// `F.cosine_similarity(f, o, dim=-1)`: sum((f / max(‖f‖, eps)) ⊙ (o /
/// max(‖o‖, eps))), roundings per element.
///
/// Upstream: `reference.zig:129  pub fn cosine`.
pub fn cosine(c: Ctx, f: &[f64], o: &[f64]) -> f64 {
    let nf = c.r(c.r(dot(f, f).sqrt()).max(COSINE_EPS));
    let no = c.r(c.r(dot(o, o).sqrt()).max(COSINE_EPS));
    let mut s: f64 = 0.0;
    for (p, q) in f.iter().zip(o) {
        s += c.r(c.r(p / nf) * c.r(q / no));
    }
    c.r(s)
}

/// `exp(p.clamp(max=ln 100))` on a scalar parameter, each step rounded.
///
/// Upstream: `reference.zig:138  pub fn cappedExp`.
pub fn capped_exp(c: Ctx, p: f64) -> f64 {
    c.r(c.r(p.min(100f64.ln())).exp())
}

/// Why a readout refused.
///
/// Upstream: `error.BadToken`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadToken,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadToken")
    }
}

impl std::error::Error for Error {}

/// One logit per option, in the record's option order; `hidden` is the record's
/// final-norm rows (rows x hidden).
///
/// Upstream: `reference.zig:143  pub fn logits`.
///
/// # Errors
/// [`Error::BadToken`] when an option's id is past the table.
#[allow(clippy::too_many_lines)]
pub fn logits(
    c: Ctx,
    w: &tensors::Weights<'_>,
    hidden: &[f64],
    rec: Record<'_>,
    table: Table<'_>,
) -> Result<Vec<f64>, Error> {
    let hd = w.cfg.hidden_size as usize;
    let wd = w.cfg.width as usize;
    let l = hidden.len() / hd;
    let q = rec.question_spans.len();
    let t = rec.option_spans.len();
    assert!(
        hidden.len() == l * hd
            && l > 0
            && rec.option_question.len() == t
            && rec.question_types.len() == q
    );
    // step 1: the normed rows, the memory, the record's last row
    let h = layer_norm(c, hidden, l, &w.hidden_norm);
    let memory = project(c, &h, l, &w.memory);
    let g = &h[(l - 1) * hd..][..hd];
    // step 2: span means of the normed rows, and of the raw output-embedding
    // rows of each option's tokens
    let mut qv = vec![0.0; q * hd];
    for (k, s) in rec.question_spans.iter().enumerate() {
        mean_rows(c, &h, hd, *s, &mut qv[k * hd..][..hd]);
    }
    let mut cv = vec![0.0; t * hd];
    let mut ev = vec![0.0; t * hd];
    let mut qrep = vec![0.0; t * hd];
    for (j, (s, k)) in rec.option_spans.iter().zip(rec.option_question).enumerate() {
        mean_rows(c, &h, hd, *s, &mut cv[j * hd..][..hd]);
        let e = &mut ev[j * hd..][..hd];
        e.fill(0.0);
        for id in &rec.ids[s[0] as usize..s[1] as usize] {
            if *id as usize >= table.rows {
                return Err(Error::BadToken);
            }
            for (i, x) in e.iter_mut().enumerate() {
                *x += f64::from(bf16_round::value(u16::from_le_bytes(
                    table.bytes[(*id as usize * hd + i) * 2..][..2]
                        .try_into()
                        .expect("2 bytes"),
                )));
            }
        }
        for x in e.iter_mut() {
            *x = c.r(*x / f64::from(s[1] - s[0]));
        }
        qrep[j * hd..][..hd].copy_from_slice(&qv[*k as usize * hd..][..hd]);
    }
    // step 3: each option's query, summed in the head's order
    let mut routed = project(c, &cv, t, &w.option_context);
    add_into(c, &mut routed, &project(c, &ev, t, &w.option_lexical));
    add_into(c, &mut routed, &project(c, &qrep, t, &w.option_question));
    // step 4: the options route over the memory
    for e in &w.evidence {
        attn::evidence(c, e, &mut routed, t, &memory, l, w.cfg.heads as usize);
    }
    // step 5: each question's field from its projection, its options' weighted
    // summary, the last row and its type
    let mut fields = project(c, &qv, q, &w.question);
    let mut summary = vec![0.0; q * wd];
    let mut first: usize = 0;
    for k in 0..q {
        let mut end = first;
        while end < t && rec.option_question[end] == k as u32 {
            end += 1;
        }
        let mut wts = vec![0.0; end - first];
        for (j, x) in (first..end).zip(wts.iter_mut()) {
            *x = c.r(c.r(dot(&routed[j * wd..][..wd], &fields[k * wd..][..wd])) / (wd as f64).sqrt());
        }
        softmax(&mut wts);
        let s = &mut summary[k * wd..][..wd];
        for i in 0..wd {
            let mut acc: f64 = 0.0;
            for (j, p) in (first..end).zip(wts.iter()) {
                acc += c.r(c.r(*p) * routed[j * wd + i]);
            }
            s[i] = c.r(acc);
        }
        first = end;
    }
    add_into(c, &mut fields, &layer_norm(c, &summary, q, &w.option_summary_norm));
    let gp = project(c, g, 1, &w.global);
    for k in 0..q {
        add_into(c, &mut fields[k * wd..][..wd], &gp);
        let ty = rec.question_types[k] as usize;
        for i in 0..wd {
            fields[k * wd + i] = c.r(fields[k * wd + i] + at(&w.type_embedding, ty * wd + i));
        }
    }
    // step 6: the decoder layers over the fields, then the field norm
    for d in &w.layers {
        attn::decoder(c, d, &mut fields, q, &memory, l, w.cfg.heads as usize);
    }
    let f = layer_norm(c, &fields, q, &w.field_norm);
    // step 7: a lexical prior against the question and record, plus the gated
    // joint score
    let opts = layer_norm(c, &routed, t, &w.option_norm);
    let prior_scale = capped_exp(c, at(&w.prior_logit_scale, 0));
    let joint_scale = capped_exp(c, at(&w.joint_logit_scale, 0));
    let gate = c.r(1.0 / (1.0 + (-at(&w.residual_gate, 0)).exp()));
    let mut anchor_in = vec![0.0; hd];
    let mut anchor = vec![0.0; hd];
    let mut lex = vec![0.0; hd];
    let mut feat = vec![0.0; 4 * wd];
    let mut out = vec![0.0; t];
    for (j, k) in rec.option_question.iter().enumerate() {
        let k = *k as usize;
        for i in 0..hd {
            anchor_in[i] = c.r(qv[k * hd + i] + g[i]);
        }
        normalize(c, &anchor_in, &mut anchor);
        normalize(c, &ev[j * hd..][..hd], &mut lex);
        let prior = c.r(prior_scale * c.r(dot(&lex, &anchor)));
        let fk = &f[k * wd..][..wd];
        let oj = &opts[j * wd..][..wd];
        let cos = cosine(c, fk, oj);
        for i in 0..wd {
            feat[i] = fk[i];
            feat[wd + i] = oj[i];
            feat[2 * wd + i] = c.r(fk[i] * oj[i]);
            feat[3 * wd + i] = c.r(fk[i] - oj[i]).abs();
        }
        let mut hid = linear(c, &feat, 1, &w.scorer_up);
        gelu(c, &mut hid);
        let res = linear(c, &hid, 1, &w.scorer_down)[0];
        let joint = c.r(c.r(joint_scale * cos) + res);
        out[j] = c.r(prior + c.r(gate * joint));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint_schema::{load, tensors, tiny};
    use serde_json::Value;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const FIXTURE: &str = include_str!("fixtures/clef_tiny.json");

    fn doc() -> Value {
        serde_json::from_str(FIXTURE).unwrap()
    }

    fn num(v: &Value) -> f64 {
        v.as_f64().unwrap()
    }

    fn bits_value(v: &Value) -> f64 {
        f64::from(bf16_round::value(u16::try_from(v.as_u64().unwrap()).unwrap()))
    }

    /// The fixture's record, owned for the reference's borrowed view.
    struct Rec {
        ids: Vec<u32>,
        qspans: Vec<[u32; 2]>,
        types: Vec<u8>,
        ospans: Vec<[u32; 2]>,
        owner: Vec<u32>,
    }

    impl Rec {
        fn of(doc: &Value) -> Rec {
            let mut r = Rec { ids: tiny::ids(), qspans: Vec::new(), types: Vec::new(), ospans: Vec::new(), owner: Vec::new() };
            for (k, q) in doc["questions"].as_array().unwrap().iter().enumerate() {
                let sp = q["span"].as_array().unwrap();
                r.qspans.push([sp[0].as_u64().unwrap() as u32, sp[1].as_u64().unwrap() as u32]);
                r.types.push(q["type"].as_u64().unwrap() as u8);
                for o in q["options"].as_array().unwrap() {
                    let o = o.as_array().unwrap();
                    r.ospans.push([o[0].as_u64().unwrap() as u32, o[1].as_u64().unwrap() as u32]);
                    r.owner.push(k as u32);
                }
            }
            r
        }

        fn view(&self) -> Record<'_> {
            Record {
                ids: &self.ids,
                question_spans: &self.qspans,
                question_types: &self.types,
                option_spans: &self.ospans,
                option_question: &self.owner,
            }
        }
    }

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn scratch() -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tf-joint-ref-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The tiny head written as a checkpoint, loaded back through the loader,
    /// its logits in `mode`.
    fn run(mode: Mode, rec: &Rec) -> Vec<f64> {
        let dir = scratch();
        tiny::write(&dir, tiny::CFG, tiny::Edit::None).unwrap();
        let mut p = crate::joint_schema::config::Problem::default();
        let h = load::open(&dir, &mut p).unwrap();
        let c = Ctx { mode };
        let hidden = tiny::hidden();
        let table = tiny::table();
        let out = logits(
            c,
            &h.weights,
            &hidden,
            rec.view(),
            Table { bytes: &table, rows: tiny::VOCAB as usize },
        )
        .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        out
    }

    /// The BF16 step (one unit in the last place) at magnitude x.
    fn step(x: f64) -> f64 {
        2f64.powi(x.abs().log2().floor() as i32 + 1 - 8)
    }

    /// BF16 steps between two BF16 values.
    fn apart(x: f64, y: f64) -> usize {
        let p = bf16_round::bits(x as f32) as i32;
        let q = bf16_round::bits(y as f32) as i32;
        let sp = if p & 0x8000 != 0 { -(p & 0x7fff) } else { p };
        let sq = if q & 0x8000 != 0 { -(q & 0x7fff) } else { q };
        (sp - sq).unsigned_abs() as usize
    }

    /// Mirrors `reference_test.zig:56`: the Zig generator gives the golden
    /// tool's tensors.
    #[test]
    fn the_zig_generator_gives_the_golden_tools_tensors() {
        let doc = doc();
        assert_eq!(i64::from(tiny::CFG.hidden_size), doc["config"]["hidden_size"].as_i64().unwrap());
        let mut l = tensors::Listing::default();
        tensors::fill(tiny::CFG, &mut l).unwrap();
        let sums = doc["sums"].as_object().unwrap();
        assert_eq!(l.names.len(), sums.len());
        for (name, shape) in l.names.iter().zip(l.shapes.iter()) {
            let n: usize = shape.iter().product();
            let mut s: f64 = 0.0;
            for i in 0..n {
                s += tiny::value(name, shape, i);
            }
            assert_eq!(s, num(&sums[name]), "{name}");
        }
        for (w, got) in doc["ids"].as_array().unwrap().iter().zip(tiny::ids()) {
            assert_eq!(w.as_u64().unwrap() as u32, got);
        }
    }

    /// Mirrors `reference_test.zig:80`: FP64 logits equal torch's FP64 head,
    /// the BF16 emulation within 4 BF16 steps of torch's BF16.
    #[test]
    fn fp64_logits_equal_torchs_and_the_bf16_emulation_is_close() {
        let doc = doc();
        let rec = Rec::of(&doc);
        let want64 = doc["fp64"].as_array().unwrap();
        let want16 = doc["bf16"].as_array().unwrap();
        let got64 = run(Mode::Fp64, &rec);
        let got16 = run(Mode::Bf16, &rec);
        assert_eq!(want64.len(), got64.len());
        let (mut e64, mut e16, mut top) = (0.0f64, 0.0f64, 0.0f64);
        // worst and mean against FP64
        let mut torch_err = [0.0f64; 2];
        let mut emul_err = [0.0f64; 2];
        let n = got64.len() as f64;
        for (((w64, w16), g64), g16) in want64.iter().zip(want16).zip(&got64).zip(&got16) {
            e64 = e64.max((num(w64) - g64).abs());
            e16 = e16.max((bits_value(w16) - g16).abs());
            top = top.max(num(w64).abs());
            for (e, v) in [&mut torch_err, &mut emul_err].into_iter().zip([bits_value(w16), *g16]) {
                e[0] = e[0].max((v - num(w64)).abs());
                e[1] += (v - num(w64)).abs() / n;
            }
        }
        assert!(e64 <= 1e-9, "FP64 max error {e64}");
        // nine logits are too few for gate 3's rule: within 4 BF16 steps at
        // the largest logit's magnitude of torch's head
        assert!(e16 <= 4.0 * step(top), "BF16 emulation error {e16} vs 4 steps {}", 4.0 * step(top));
    }

    /// Mirrors `reference_test.zig:111`: both normalize forms at norms 0 to 1,
    /// and the scale clamp, match torch.
    #[test]
    fn both_normalize_forms_and_the_scale_clamp_match_torch() {
        let doc = doc();
        let cases = &doc["near_zero"];
        let w = tiny::CFG.width as usize;
        let mut x = vec![0.0; w];
        let mut out = vec![0.0; w];
        let mut ulps: usize = 0;
        for case in cases["normalize"].as_array().unwrap() {
            for (v, b) in x.iter_mut().zip(case["x"].as_array().unwrap()) {
                *v = bits_value(b);
            }
            normalize(Ctx { mode: Mode::Fp64 }, &x, &mut out);
            for (g, wv) in out.iter().zip(case["fp64"].as_array().unwrap()) {
                assert!((num(wv) - g).abs() <= 1e-15);
            }
            normalize(Ctx { mode: Mode::Bf16 }, &x, &mut out);
            for (g, wv) in out.iter().zip(case["bf16"].as_array().unwrap()) {
                ulps = ulps.max(apart(*g, bits_value(wv)));
            }
        }
        for case in cases["cosine"].as_array().unwrap() {
            for (v, b) in x.iter_mut().zip(case["f"].as_array().unwrap()) {
                *v = bits_value(b);
            }
            let mut y = vec![0.0; w];
            for (v, b) in y.iter_mut().zip(case["o"].as_array().unwrap()) {
                *v = bits_value(b);
            }
            assert!((num(&case["fp64"]) - cosine(Ctx { mode: Mode::Fp64 }, &x, &y)).abs() <= 1e-15);
            ulps = ulps.max(apart(cosine(Ctx { mode: Mode::Bf16 }, &x, &y), bits_value(&case["bf16"])));
        }
        // the scale clamp: exp(min(5, ln 100)) is 100 in FP64 and exp of BF16
        // ln 100 rounded in BF16
        let clamp = &cases["clamp"];
        assert!((num(&clamp["fp64"]) - capped_exp(Ctx { mode: Mode::Fp64 }, num(&clamp["p"]))).abs() <= 1e-12);
        assert_eq!(bits_value(&clamp["bf16"]), capped_exp(Ctx { mode: Mode::Bf16 }, num(&clamp["p"])));
        assert!(ulps <= 1, "{ulps} ulps from torch");
    }
}
