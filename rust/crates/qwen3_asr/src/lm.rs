//! The Qwen3 language model's host pieces: the audio splice over a pass, its
//! greedy pick and margin, RoPE's host tables, and the host-portable weight
//! loader/buffers/schedule seams.
//!
//! Port of `zig/src/families/qwen3_asr/lm.zig` (208 lines) plus the host walks
//! from `schedule_test.zig` (:342) and `lm_test.zig` (:196, :212). The
//! per-backend operators are a safe trait here (`Runner`), implemented by the
//! computing host binding in the tests; device buffers/caches stay device work.

#![allow(clippy::too_many_arguments)]

use crate::config::Text;
use crate::names;
use crate::tower::{Alloc, Error, Result, Source, Upload};
use crate::tower_ref;

/// A layer's tensors: q, k and v as one [(h + 2 hk) d, hidden] matrix, gate and
/// up as one [2 i, hidden].
/// Upstream: `lm.zig:8  pub const Layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub in_norm: u64,
    pub post_norm: u64,
    pub qkv: u64,
    pub o: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub gate_up: u64,
    pub down: u64,
}

/// The language model's tensors as device addresses.
/// Upstream: `lm.zig:11  pub const Weights`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    /// Also the head: the stored `lm_head` is checked bit-equal to it.
    pub embed: u64,
    pub norm: u64,
    pub layers: Vec<Layer>,
}

impl Weights {
    /// Load every tensor, checking the stored head equals the tied embedding.
    ///
    /// Upstream: `lm.zig:20  pub fn load`.
    ///
    /// # Errors
    /// [`Error::UntiedHead`] or the source/upload refusal.
    pub fn load(
        t: Text,
        src: &mut dyn Source,
        up: &mut dyn Upload,
    ) -> Result<Weights> {
        let embed = src.expect(
            &format!("{}embed_tokens.weight", names::LM),
            &[t.vocab, t.hidden],
        )?;
        if embed != src.expect(names::HEAD, &[t.vocab, t.hidden])? {
            return Err(Error::UntiedHead);
        }
        let norm = up.put(&src.expect(
            &format!("{}norm.weight", names::LM),
            &[t.hidden],
        )?)?;
        let mut w = Weights {
            embed: up.put(&embed)?,
            norm,
            layers: Vec::with_capacity(t.layers),
        };
        let qd = t.heads * t.head_dim;
        let kvd = t.kv_heads * t.head_dim;
        for i in 0..t.layers {
            let p = format!("{}layers.{i}.", names::LM);
            let mut all = Vec::new();
            for (n, rows) in [
                ("self_attn.q_proj.weight", qd),
                ("self_attn.k_proj.weight", kvd),
                ("self_attn.v_proj.weight", kvd),
            ] {
                all.extend_from_slice(&src.expect(&format!("{p}{n}"), &[rows, t.hidden])?);
            }
            let qkv = up.put(&all)?;
            let mut all_gu = Vec::new();
            for n in ["mlp.gate_proj.weight", "mlp.up_proj.weight"] {
                all_gu.extend_from_slice(
                    &src.expect(&format!("{p}{n}"), &[t.intermediate, t.hidden])?,
                );
            }
            let gate_up = up.put(&all_gu)?;
            let mut l = Layer {
                in_norm: 0,
                post_norm: 0,
                qkv,
                o: 0,
                q_norm: 0,
                k_norm: 0,
                gate_up,
                down: 0,
            };
            l.in_norm = up.put(&src.expect(
                &format!("{p}input_layernorm.weight"),
                &[t.hidden],
            )?)?;
            l.post_norm = up.put(&src.expect(
                &format!("{p}post_attention_layernorm.weight"),
                &[t.hidden],
            )?)?;
            l.o = up.put(&src.expect(
                &format!("{p}self_attn.o_proj.weight"),
                &[t.hidden, qd],
            )?)?;
            l.q_norm = up.put(&src.expect(
                &format!("{p}self_attn.q_norm.weight"),
                &[t.head_dim],
            )?)?;
            l.k_norm = up.put(&src.expect(
                &format!("{p}self_attn.k_norm.weight"),
                &[t.head_dim],
            )?)?;
            l.down = up.put(&src.expect(
                &format!("{p}mlp.down_proj.weight"),
                &[t.hidden, t.intermediate],
            )?)?;
            w.layers.push(l);
        }
        Ok(w)
    }
}

/// Audio rows spliced into a pass: `n` rows of the model's width at `ptr`,
/// standing at positions [at, at + n).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Splice {
    pub ptr: u64,
    pub at: usize,
    pub n: usize,
}

impl Splice {
    /// The rows standing in a pass over positions [pos, pos + rows): row `src`
    /// on, `len` of them, from pass row `dst`.
    /// Upstream: `lm.zig:56  pub fn within`.
    #[must_use]
    pub fn within(self, pos: usize, rows: usize) -> Option<(usize, usize, usize)> {
        let lo = self.at.max(pos);
        let hi = (self.at + self.n).min(pos + rows);
        if lo < hi {
            Some((lo - self.at, lo - pos, hi - lo))
        } else {
            None
        }
    }
}

/// A pass's bf16 rows, each from the backend's `al.alloc(bytes)`; the KV
/// caches are the binding's.
/// Upstream: `lm.zig:65  pub const Buffers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffers {
    pub e: u64,
    pub h: [u64; 2],
    pub y: u64,
    pub qkv: u64,
    pub att: u64,
    pub o: u64,
    pub gu: u64,
    pub act: u64,
    pub dn: u64,
    pub max_rows: usize,
}

impl Buffers {
    /// Upstream: `lm.zig:79  pub fn alloc`.
    ///
    /// # Errors
    /// The allocator refusal.
    pub fn alloc(t: Text, max_rows: usize, al: &mut dyn Alloc) -> Result<Buffers> {
        let r = max_rows;
        let qd = t.heads * t.head_dim;
        let kvd = t.kv_heads * t.head_dim;
        let e = al.alloc(2 * r * t.hidden)?;
        let h0 = al.alloc(2 * r * t.hidden)?;
        let h1 = al.alloc(2 * r * t.hidden)?;
        let y = al.alloc(2 * r * t.hidden)?;
        let qkv = al.alloc(2 * r * (qd + 2 * kvd))?;
        let att = al.alloc(2 * r * qd)?;
        let o = al.alloc(2 * r * t.hidden)?;
        let gu = al.alloc(2 * r * 2 * t.intermediate)?;
        let act = al.alloc(2 * r * t.intermediate)?;
        let dn = al.alloc(2 * r * t.hidden)?;
        Ok(Buffers {
            e,
            h: [h0, h1],
            y,
            qkv,
            att,
            o,
            gu,
            act,
            dn,
            max_rows,
        })
    }
}

/// The LM schedule's per-backend operators. Upstream is `r: anytype`; this is
/// the bounded safe trait.
/// Upstream: `lm.zig:96  r` methods.
pub trait Runner {
    /// Record the pass's token ids and starting position.
    ///
    /// # Errors
    /// The backend's refusal.
    fn positions(&mut self, ids: &[u32], pos: usize) -> Result<()>;
    /// Embed table rows into `out`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn embed(&mut self, table: u64, out: u64, rows: usize, hidden: usize) -> Result<()>;
    /// Copy `n` bytes.
    ///
    /// # Errors
    /// The backend's refusal.
    fn copy(&mut self, dst: u64, src: u64, n: usize) -> Result<()>;
    /// Residual add and norm.
    ///
    /// # Errors
    /// The backend's refusal.
    fn add_norm(
        &mut self,
        x: u64,
        res: Option<u64>,
        w: u64,
        h: u64,
        y: u64,
        rows: usize,
    ) -> Result<()>;
    /// Linear without bias.
    ///
    /// # Errors
    /// The backend's refusal.
    fn gemm(
        &mut self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<()>;
    /// RMS norm of q/k and RoPE; writes K/V into per-layer caches.
    ///
    /// # Errors
    /// The backend's refusal.
    fn qk_rope(
        &mut self,
        qkv: u64,
        qn: u64,
        kn: u64,
        layer: usize,
        rows: usize,
    ) -> Result<()>;
    /// Causal attention over the cached keys/values.
    ///
    /// # Errors
    /// The backend's refusal.
    fn attention(&mut self, layer: usize, out: u64, rows: usize) -> Result<()>;
    /// SwiGLU over [rows, 2i] to [rows, i].
    ///
    /// # Errors
    /// The backend's refusal.
    fn swiglu(&mut self, gu: u64, out: u64, rows: usize, i: usize) -> Result<()>;
    /// Record a stage.
    ///
    /// # Errors
    /// The backend's refusal.
    fn dump(&mut self, stage: &str, ptr: u64, rows: usize, cols: usize) -> Result<()>;
    /// Greedy pick from one row against the tied embedding table.
    ///
    /// # Errors
    /// The backend's refusal.
    fn greedy(&mut self, row: u64, embed_table: u64) -> Result<u32>;
}

/// One pass over `ids` at positions [pos, pos + ids.len), the audio rows
/// spliced in: the last row's greedy pick.
///
/// Upstream: `lm.zig:96  pub fn forward`.
///
/// # Errors
/// [`Error::PassRows`], [`Error::PassHeads`] or the runner's refusal.
pub fn forward(
    r: &mut dyn Runner,
    t: Text,
    w: &Weights,
    b: Buffers,
    ids: &[u32],
    pos: usize,
    audio: Option<Splice>,
) -> Result<u32> {
    forward_heads(r, t, w, b, ids, pos, audio, 1)
}

/// `forward` with the head over the pass's last `heads` rows, in order (a
/// prompt run in passes splits its audio rows).
///
/// Upstream: `lm.zig:102  pub fn forwardHeads`.
///
/// # Errors
/// [`Error::PassRows`], [`Error::PassHeads`] or the runner's refusal.
pub fn forward_heads(
    r: &mut dyn Runner,
    t: Text,
    w: &Weights,
    b: Buffers,
    ids: &[u32],
    pos: usize,
    audio: Option<Splice>,
    heads: usize,
) -> Result<u32> {
    let rows = ids.len();
    if rows == 0 || rows > b.max_rows {
        return Err(Error::PassRows);
    }
    if heads == 0 || heads > rows {
        return Err(Error::PassHeads);
    }
    r.positions(ids, pos)?;
    r.embed(w.embed, b.e, rows, t.hidden)?;
    if let Some(sp) = audio {
        if let Some((src, dst, len)) = sp.within(pos, rows) {
            r.copy(
                b.e + (dst * t.hidden * 2) as u64,
                sp.ptr + (src * t.hidden * 2) as u64,
                len * t.hidden * 2,
            )?;
        }
    }
    r.dump("lm_embed", b.e, rows, t.hidden)?;
    let qd = t.heads * t.head_dim;
    let kvd = t.kv_heads * t.head_dim;
    let mut x = b.e;
    let mut res: Option<u64> = None;
    let mut cur: usize = 0;
    for (i, l) in w.layers.iter().enumerate() {
        r.add_norm(x, res, l.in_norm, b.h[cur], b.y, rows)?;
        if i > 0 {
            r.dump(&layer_name(i - 1), b.h[cur], rows, t.hidden)?; // h: the layer before's output
        }
        if i == 0 {
            r.dump("lm0_norm", b.y, rows, t.hidden)?; // layer 0's steps, as the case taps them
        }
        r.gemm(b.y, l.qkv, b.qkv, rows, qd + 2 * kvd, t.hidden)?;
        r.qk_rope(b.qkv, l.q_norm, l.k_norm, i, rows)?;
        r.attention(i, b.att, rows)?;
        if i == 0 {
            r.dump("lm0_attn", b.att, rows, qd)?;
        }
        r.gemm(b.att, l.o, b.o, rows, t.hidden, qd)?;
        if i == 0 {
            r.dump("lm0_o", b.o, rows, t.hidden)?;
        }
        // with no residual the norm leaves h unwritten: x is the stream
        let stream = if res.is_none() { x } else { b.h[cur] };
        r.add_norm(b.o, Some(stream), l.post_norm, b.h[1 - cur], b.y, rows)?;
        if i == 0 {
            r.dump("lm0_post", b.y, rows, t.hidden)?;
        }
        cur = 1 - cur;
        r.gemm(b.y, l.gate_up, b.gu, rows, 2 * t.intermediate, t.hidden)?;
        r.swiglu(b.gu, b.act, rows, t.intermediate)?;
        r.gemm(b.act, l.down, b.dn, rows, t.hidden, t.intermediate)?;
        if i == 0 {
            r.dump("lm0_mlp", b.dn, rows, t.hidden)?;
        }
        x = b.dn;
        res = Some(b.h[cur]);
        cur = 1 - cur;
    }
    let last = w.layers.len() - 1;
    r.add_norm(x, res, w.norm, b.h[cur], b.y, rows)?;
    r.dump(&layer_name(last), b.h[cur], rows, t.hidden)?;
    r.dump("lm_norm", b.y, rows, t.hidden)?;
    let mut pick: u32 = 0;
    for i in rows - heads..rows {
        pick = r.greedy(b.y + (i * t.hidden * 2) as u64, w.embed)?;
    }
    Ok(pick)
}

fn layer_name(i: usize) -> String {
    format!("lm_layer{i}")
}

/// The first largest bf16 logit (torch.argmax's tie rule); a NaN logit wins,
/// as torch's max does.
/// Upstream: `lm.zig:152  pub fn argmax`.
#[must_use]
pub fn argmax(logits: &[u16]) -> u32 {
    let mut best: usize = 0;
    let mut top = f32::NEG_INFINITY;
    for (i, &bits) in logits.iter().enumerate() {
        let v = f32::from_bits(u32::from(bits) << 16);
        if v.is_nan() {
            return i as u32;
        }
        if v > top {
            top = v;
            best = i;
        }
    }
    best as u32
}

/// The pick's lead over the best other logit (a greedy difference is listed
/// with it).
/// Upstream: `lm.zig:167  pub fn margin`.
#[must_use]
pub fn margin(logits: &[u16], best: u32) -> f32 {
    let mut other = f32::NEG_INFINITY;
    for (i, &bits) in logits.iter().enumerate() {
        if i != best as usize {
            other = other.max(f32::from_bits(u32::from(bits) << 16));
        }
    }
    f32::from_bits(u32::from(logits[best as usize]) << 16) - other
}

fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// RoPE's cos and sin at positions [0, n) as transformers stores them: fp32
/// angles, the values cast to bf16.
/// Upstream: `lm.zig:176  pub fn ropeTables`.
pub fn rope_tables(t: Text, cs: &mut [f32], sn: &mut [f32], n: usize) {
    let dim = t.head_dim;
    for i in 0..dim / 2 {
        let e: f32 = (2 * i) as f32 / dim as f32;
        let inv: f32 = 1.0 / t.theta.powf(f64::from(e)) as f32;
        for p in 0..n {
            let ang: f32 = p as f32 * inv;
            for col in [i, i + dim / 2] {
                cs[p * dim + col] = f32::from_bits(u32::from(bf16_bits(ang.cos())) << 16);
                sn[p * dim + col] = f32::from_bits(u32::from(bf16_bits(ang.sin())) << 16);
            }
        }
    }
}

// Keep the reference source trait visible to the schedule host binding that
// reads the LM weights through `tower_ref::Source` (no runtime use here).
#[allow(dead_code)]
fn _reference_source(_: Option<&dyn tower_ref::Source>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ref_ops;
    use crate::tower::host::{Fake, Mem, Rng};

    /// Mirrors lm.zig:191 "argmax: the first of equal logits, a NaN first".
    #[test]
    fn argmax_gives_the_first_of_equal_logits_and_a_nan_first() {
        assert_eq!(argmax(&[0x3f80, 0x4000, 0x4000]), 1);
        assert_eq!(argmax(&[0x3f80, 0x4000, 0x7fc0]), 2);
    }

    /// Mirrors lm.zig:196 "margin: the lead over the runner-up".
    #[test]
    fn margin_gives_the_lead_over_the_runner_up() {
        assert_eq!(margin(&[0x3f80, 0x4000, 0x3f80], 1), 1.0);
    }

    /// Mirrors lm.zig:200 "ropeTables: position 0 is cos 1, sin 0; the halves repeat".
    #[test]
    fn rope_tables_position_zero_is_cos_one_sin_zero_and_halves_repeat() {
        let t = Text {
            hidden: 8,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            head_dim: 4,
            intermediate: 8,
            vocab: 4,
            eps: 1e-6,
            theta: 1e6,
            context: 8,
        };
        let mut cs = [0f32; 8];
        let mut sn = [0f32; 8];
        rope_tables(t, &mut cs, &mut sn, 2);
        assert_eq!(cs[0..4], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(sn[0], 0.0);
        assert_eq!(cs[4], cs[6]);
    }

    /// The LM's operators as extents only: every row an op touches lies inside
    /// the buffer it names.
    /// Upstream: `schedule_test.zig:285  const LmBounds`.
    struct LmBounds<'a> {
        m: &'a Mem,
        t: Text,
        calls: usize,
        pos: usize,
        rows: usize,
    }

    impl<'a> LmBounds<'a> {
        fn new(m: &'a Mem, t: Text) -> LmBounds<'a> {
            LmBounds {
                m,
                t,
                calls: 0,
                pos: 0,
                rows: 0,
            }
        }

        fn touch(&mut self, ptr: u64, values: usize) -> Result<()> {
            self.m.at(ptr, values)?;
            self.calls += 1;
            Ok(())
        }
    }

    impl Runner for LmBounds<'_> {
        fn positions(&mut self, ids: &[u32], pos: usize) -> Result<()> {
            self.pos = pos;
            self.rows = ids.len();
            Ok(())
        }

        fn embed(&mut self, table: u64, out: u64, rows: usize, hidden: usize) -> Result<()> {
            self.touch(table, self.t.vocab * hidden)?;
            self.touch(out, rows * hidden)
        }

        fn copy(&mut self, dst: u64, src: u64, n: usize) -> Result<()> {
            self.touch(dst, n / 2)?;
            self.touch(src, n / 2)
        }

        fn add_norm(
            &mut self,
            x: u64,
            res: Option<u64>,
            w: u64,
            h: u64,
            y: u64,
            rows: usize,
        ) -> Result<()> {
            for p in [x, res.unwrap_or(x), h, y] {
                self.touch(p, rows * self.t.hidden)?;
            }
            self.touch(w, self.t.hidden)
        }

        fn gemm(&mut self, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize) -> Result<()> {
            self.touch(x, rows * k)?;
            self.touch(w, n * k)?;
            self.touch(y, rows * n)
        }

        fn qk_rope(
            &mut self,
            qkv: u64,
            qn: u64,
            kn: u64,
            layer: usize,
            rows: usize,
        ) -> Result<()> {
            assert!(layer < self.t.layers && rows == self.rows);
            self.touch(qkv, rows * (self.t.heads + 2 * self.t.kv_heads) * self.t.head_dim)?;
            self.touch(qn, self.t.head_dim)?;
            self.touch(kn, self.t.head_dim)
        }

        fn attention(&mut self, layer: usize, out: u64, rows: usize) -> Result<()> {
            assert!(layer < self.t.layers && rows == self.rows);
            self.touch(out, rows * self.t.heads * self.t.head_dim)
        }

        fn swiglu(&mut self, gu: u64, out: u64, rows: usize, i: usize) -> Result<()> {
            self.touch(gu, rows * 2 * i)?;
            self.touch(out, rows * i)
        }

        fn dump(&mut self, _stage: &str, ptr: u64, rows: usize, cols: usize) -> Result<()> {
            self.touch(ptr, rows * cols)
        }

        fn greedy(&mut self, row: u64, embed_table: u64) -> Result<u32> {
            self.touch(row, self.t.hidden)?;
            self.touch(embed_table, self.t.vocab * self.t.hidden)?;
            Ok(7)
        }
    }

    /// Mirrors `schedule_test.zig:342`: every op inside its buffers, a splice cut
    /// to the pass, the head tied.
    #[test]
    fn lm_schedule_every_op_inside_its_buffers_splice_cut_to_pass_head_tied() {
        let t = Text {
            hidden: 16,
            layers: 3,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            intermediate: 24,
            vocab: 32,
            eps: 1e-6,
            theta: 1e6,
            context: 64,
        };
        let mut mem = Mem::new();
        let mut fake = Fake::new();
        let _ = fake
            .expect("thinker.lm_head.weight", &[t.vocab, t.hidden])
            .expect("head");
        assert_eq!(
            Weights::load(t, &mut fake, &mut mem).unwrap_err(),
            Error::UntiedHead
        );
        let head = fake
            .expect("thinker.model.embed_tokens.weight", &[t.vocab, t.hidden])
            .expect("embed");
        fake.set("thinker.lm_head.weight", head);
        let w = Weights::load(t, &mut fake, &mut mem).expect("lm weights");
        let b = Buffers::alloc(t, 10, &mut mem).expect("lm buffers");
        let rows = mem.allocate(2 * 4 * t.hidden).expect("audio rows");
        let mut bounds = LmBounds::new(&mem, t);
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_eq!(
            forward(
                &mut bounds,
                t,
                &w,
                b,
                &ids,
                0,
                Some(Splice {
                    ptr: rows,
                    at: 3,
                    n: 4
                })
            ),
            Ok(7)
        );
        assert_eq!(
            forward(&mut bounds, t, &w, b, &ids[..1], 10, None),
            Ok(7)
        );
        assert_eq!(
            forward(
                &mut bounds,
                t,
                &w,
                b,
                &ids,
                0,
                Some(Splice {
                    ptr: rows,
                    at: 8,
                    n: 4
                })
            ),
            Ok(7)
        );
        assert_eq!(
            forward(
                &mut bounds,
                t,
                &w,
                b,
                &ids,
                2,
                Some(Splice {
                    ptr: rows,
                    at: 0,
                    n: 5
                })
            ),
            Err(Error::OutOfBounds)
        );
        assert_eq!(
            forward_heads(&mut bounds, t, &w, b, &ids, 0, None, 11),
            Err(Error::PassHeads)
        );
        let doubled: Vec<u32> = ids.iter().chain(ids.iter()).copied().collect();
        assert_eq!(
            forward(&mut bounds, t, &w, b, &doubled, 0, None),
            Err(Error::PassRows)
        );
        let _ = bounds.calls;
    }

    const T: Text = Text {
        hidden: 16,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        intermediate: 24,
        vocab: 40,
        eps: 1e-6,
        theta: 1e6,
        context: 64,
    };
    const QD: usize = T.heads * T.head_dim;
    const KVD: usize = T.kv_heads * T.head_dim;
    const CAP: usize = 32;

    /// Each op row by row in float64 at bf16 points, so a row's values never
    /// depend on the rows beside it in a pass.
    /// Upstream: `lm_test.zig:14  const LmHost`.
    struct LmHost<'a> {
        m: &'a Mem,
        ids: [u32; CAP],
        pos: usize,
        rows: usize,
        q: Vec<f64>,
        kc: Vec<f64>,
        vc: Vec<f64>,
        cs: Vec<f32>,
        sn: Vec<f32>,
        logits: Vec<f64>,
        /// The planted fault: k and v written at the pass's row, not its
        /// position.
        plant_slot: bool,
    }

    impl<'a> LmHost<'a> {
        fn new(m: &'a Mem) -> LmHost<'a> {
            let mut cs = vec![0f32; CAP * T.head_dim];
            let mut sn = vec![0f32; CAP * T.head_dim];
            rope_tables(T, &mut cs, &mut sn, CAP);
            LmHost {
                m,
                ids: [0; CAP],
                pos: 0,
                rows: 0,
                q: vec![0f64; CAP * QD],
                kc: vec![f64::NAN; T.layers * CAP * KVD],
                vc: vec![f64::NAN; T.layers * CAP * KVD],
                cs,
                sn,
                logits: Vec::new(),
                plant_slot: false,
            }
        }

        fn rms(x: &[f64], w: &[f64], y: &mut [f64]) {
            let mut ss: f64 = 0.0;
            for &v in x {
                ss += v * v;
            }
            let inv = 1.0 / (ss / x.len() as f64 + f64::from(T.eps)).sqrt();
            for ((o, &v), &g) in y.iter_mut().zip(x.iter()).zip(w.iter()) {
                *o = ref_ops::bf16(g * ref_ops::bf16(v * inv));
            }
        }

        fn rope(&self, v: &mut [f64], p: usize) {
            let half = T.head_dim / 2;
            let mut tmp = vec![0f64; T.head_dim];
            for i in 0..T.head_dim {
                let other = if i < half { -v[i + half] } else { v[i - half] };
                tmp[i] = ref_ops::bf16(
                    v[i] * f64::from(self.cs[p * T.head_dim + i])
                        + other * f64::from(self.sn[p * T.head_dim + i]),
                );
            }
            v[..T.head_dim].copy_from_slice(&tmp);
        }
    }

    impl Runner for LmHost<'_> {
        fn positions(&mut self, ids: &[u32], pos: usize) -> Result<()> {
            if pos + ids.len() > CAP {
                return Err(Error::ContextFull);
            }
            self.ids[..ids.len()].copy_from_slice(ids);
            self.pos = pos;
            self.rows = ids.len();
            Ok(())
        }

        fn embed(&mut self, table: u64, out: u64, rows: usize, hidden: usize) -> Result<()> {
            let tab = self.m.at(table, T.vocab * hidden)?;
            let mut o = vec![0f64; rows * hidden];
            for r in 0..rows {
                o[r * hidden..(r + 1) * hidden]
                    .copy_from_slice(&tab[self.ids[r] as usize * hidden..][..hidden]);
            }
            self.m.set(out, &o)
        }

        fn copy(&mut self, dst: u64, src: u64, n: usize) -> Result<()> {
            let s = self.m.at(src, n / 2)?;
            self.m.set(dst, &s)
        }

        fn add_norm(
            &mut self,
            x: u64,
            res: Option<u64>,
            w: u64,
            hb: u64,
            y: u64,
            rows: usize,
        ) -> Result<()> {
            let xs = self.m.at(x, rows * T.hidden)?;
            let ws = self.m.at(w, T.hidden)?;
            let hs = if let Some(p) = res {
                let mut hs = self.m.at(hb, rows * T.hidden)?;
                let rs = self.m.at(p, rows * T.hidden)?;
                for ((o, &a), &b) in hs.iter_mut().zip(xs.iter()).zip(rs.iter()) {
                    *o = ref_ops::bf16(a + b);
                }
                // upstream writes the residual into `hb` through its slice
                self.m.set(hb, &hs)?;
                hs
            } else {
                xs
            };
            let mut ys = vec![0f64; rows * T.hidden];
            for r in 0..rows {
                LmHost::rms(
                    &hs[r * T.hidden..][..T.hidden],
                    &ws,
                    &mut ys[r * T.hidden..][..T.hidden],
                );
            }
            self.m.set(y, &ys)
        }

        fn gemm(&mut self, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize) -> Result<()> {
            let xs = self.m.at(x, rows * k)?;
            let ws = self.m.at(w, n * k)?;
            let mut tmp = vec![0f64; rows * n];
            ref_ops::linear(&mut tmp, &xs, &ws, None, rows, n, k);
            let ys: Vec<f64> = tmp.iter().map(|v| ref_ops::bf16(*v)).collect();
            self.m.set(y, &ys)
        }

        fn qk_rope(
            &mut self,
            qkv: u64,
            qn: u64,
            kn: u64,
            layer: usize,
            rows: usize,
        ) -> Result<()> {
            let xs = self.m.at(qkv, rows * (QD + 2 * KVD))?;
            let qw = self.m.at(qn, T.head_dim)?;
            let kw = self.m.at(kn, T.head_dim)?;
            for r in 0..rows {
                let p = self.pos + r;
                let row = &xs[r * (QD + 2 * KVD)..];
                for i in 0..T.heads {
                    let mut q = vec![0f64; T.head_dim];
                    LmHost::rms(
                        &row[i * T.head_dim..][..T.head_dim],
                        &qw,
                        &mut q,
                    );
                    self.rope(&mut q, p);
                    let off = (r * T.heads + i) * T.head_dim;
                    self.q[off..off + T.head_dim].copy_from_slice(&q);
                }
                let slot = layer * CAP + if self.plant_slot { r } else { p };
                for i in 0..T.kv_heads {
                    let mut k = vec![0f64; T.head_dim];
                    LmHost::rms(
                        &row[QD + i * T.head_dim..][..T.head_dim],
                        &kw,
                        &mut k,
                    );
                    self.rope(&mut k, p);
                    let off = slot * KVD + i * T.head_dim;
                    self.kc[off..off + T.head_dim].copy_from_slice(&k);
                }
                self.vc[slot * KVD..(slot + 1) * KVD]
                    .copy_from_slice(&row[QD + KVD..][..KVD]);
            }
            Ok(())
        }

        fn attention(&mut self, layer: usize, out: u64, rows: usize) -> Result<()> {
            let mut o = vec![0f64; rows * QD];
            let scale = 1.0 / (T.head_dim as f64).sqrt();
            let mut s = [0f64; CAP];
            for r in 0..rows {
                let p = self.pos + r;
                for i in 0..T.heads {
                    let g = i / (T.heads / T.kv_heads);
                    let q = &self.q[(r * T.heads + i) * T.head_dim..][..T.head_dim];
                    let mut top = f64::NEG_INFINITY;
                    for j in 0..=p {
                        let k = &self.kc[(layer * CAP + j) * KVD + g * T.head_dim..][..T.head_dim];
                        let mut d = 0f64;
                        for c in 0..T.head_dim {
                            d += q[c] * k[c];
                        }
                        s[j] = d * scale;
                        if s[j] > top {
                            top = s[j];
                        }
                    }
                    let mut sum = 0f64;
                    for v in &mut s[..=p] {
                        *v = (*v - top).exp();
                        sum += *v;
                    }
                    for c in 0..T.head_dim {
                        let mut acc = 0f64;
                        for j in 0..=p {
                            acc += s[j] * self.vc[(layer * CAP + j) * KVD + g * T.head_dim + c];
                        }
                        o[r * QD + i * T.head_dim + c] = ref_ops::bf16(acc / sum);
                    }
                }
            }
            self.m.set(out, &o)
        }

        fn swiglu(&mut self, gu: u64, out: u64, rows: usize, i: usize) -> Result<()> {
            let x = self.m.at(gu, rows * 2 * i)?;
            let mut o = vec![0f64; rows * i];
            for r in 0..rows {
                for c in 0..i {
                    let g = x[r * 2 * i + c];
                    o[r * i + c] = ref_ops::bf16(
                        ref_ops::bf16(g / (1.0 + (-g).exp())) * x[r * 2 * i + i + c],
                    );
                }
            }
            self.m.set(out, &o)
        }

        fn dump(&mut self, _stage: &str, _ptr: u64, _rows: usize, _cols: usize) -> Result<()> {
            Ok(())
        }

        fn greedy(&mut self, row: u64, table: u64) -> Result<u32> {
            let x = self.m.at(row, T.hidden)?;
            let tab = self.m.at(table, T.vocab * T.hidden)?;
            let mut out = vec![0f64; T.vocab];
            let mut best: usize = 0;
            for j in 0..T.vocab {
                let mut d = 0f64;
                for c in 0..T.hidden {
                    d += x[c] * tab[j * T.hidden + c];
                }
                out[j] = ref_ops::bf16(d);
                if out[j] > out[best] {
                    best = j;
                }
            }
            self.logits.extend_from_slice(&out);
            Ok(best as u32)
        }
    }

    struct Fixture {
        mem: Mem,
        w: Weights,
        b: Buffers,
        audio: Splice,
    }

    impl Fixture {
        fn new() -> Result<Fixture> {
            let mut mem = Mem::new();
            let mut fake = Fake::new();
            let head = fake.expect(
                "thinker.model.embed_tokens.weight",
                &[T.vocab, T.hidden],
            )?;
            fake.set("thinker.lm_head.weight", head);
            let w = Weights::load(T, &mut fake, &mut mem)?;
            let b = Buffers::alloc(T, 16, &mut mem)?;
            let rows = mem.allocate(2 * 4 * T.hidden)?; // four audio rows at positions [3, 7)
            let mut rng = Rng::new(11);
            let vals: Vec<f64> = (0..4 * T.hidden)
                .map(|_| ref_ops::bf16(rng.norm_f64()))
                .collect();
            mem.set(rows, &vals)?;
            Ok(Fixture {
                mem,
                w,
                b,
                audio: Splice {
                    ptr: rows,
                    at: 3,
                    n: 4,
                },
            })
        }
    }

    const PROMPT: [u32; 12] = [1, 2, 3, 9, 9, 9, 9, 4, 5, 6, 7, 8];

    /// Rows 7..11's logits by decode steps after a prompt pass over prompt[0..8],
    /// as tf-qwen3-asr runs a reply.
    fn decoded(f: &Fixture, plant: bool) -> Result<Vec<f64>> {
        let mut h = LmHost::new(&f.mem);
        h.plant_slot = plant;
        forward(&mut h, T, &f.w, f.b, &PROMPT[..8], 0, Some(f.audio))?;
        for p in 8..PROMPT.len() {
            forward(&mut h, T, &f.w, f.b, &PROMPT[p..p + 1], p, None)?;
        }
        Ok(h.logits)
    }

    /// Mirrors `lm_test.zig:196`: each decode step's logits equal the prompt
    /// pass's for the same rows.
    #[test]
    fn lm_schedule_each_decode_steps_logits_equal_the_prompt_passs_rows() {
        let f = Fixture::new().expect("fixture");
        let mut h = LmHost::new(&f.mem);
        forward_heads(&mut h, T, &f.w, f.b, &PROMPT, 0, Some(f.audio), 5).expect("prompt pass");
        let steps = decoded(&f, false).expect("decode steps");
        assert_eq!(h.logits, steps);
        // the planted fault (k and v at the pass's row) moves a decode step:
        // the comparison is not vacuous
        let planted = decoded(&f, true).expect("planted decode");
        assert_ne!(h.logits, planted);
    }

    /// Mirrors `lm_test.zig:212`: a prompt in two passes, cut inside the audio
    /// rows, leaves the one pass's caches and logits.
    #[test]
    fn lm_schedule_prompt_in_two_passes_cut_inside_audio_rows_matches_one_pass() {
        let f = Fixture::new().expect("fixture");
        let mut one = LmHost::new(&f.mem);
        forward(&mut one, T, &f.w, f.b, &PROMPT, 0, Some(f.audio)).expect("one pass");
        for cut in [5usize, 3, 7, 11] {
            let mut two = LmHost::new(&f.mem);
            forward(&mut two, T, &f.w, f.b, &PROMPT[..cut], 0, Some(f.audio)).expect("first pass");
            two.logits.clear();
            forward(&mut two, T, &f.w, f.b, &PROMPT[cut..], cut, Some(f.audio))
                .expect("second pass");
            for l in 0..T.layers {
                let at = l * CAP * KVD;
                let end = at + PROMPT.len() * KVD;
                assert_eq!(one.kc[at..end], two.kc[at..end], "layer {l} k at cut {cut}");
                assert_eq!(one.vc[at..end], two.vc[at..end], "layer {l} v at cut {cut}");
            }
            assert_eq!(one.logits, two.logits, "logits at cut {cut}");
        }
    }

}
