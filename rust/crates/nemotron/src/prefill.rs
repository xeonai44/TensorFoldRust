//! Prompt chunks over the decode kernels' 16 rows: mlx_lm's backbone
//! launch for launch (tools/zig/prefill_forward.py).
//!
//! Port of `zig/src/families/nemotron/prefill.zig` (328 lines) with its
//! mixers (prefill_mixers.zig, 200). macOS-gated.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use tensorfold_metal::{Buffer, Device, Gpu};

use crate::config::{Config, Kind, MAX_LAYERS};
use crate::encoder::Enc;
use crate::error::Error;
use crate::forward::Forward;
use crate::model::Model;
use crate::prefill_kernels as pk;
use crate::prefill_launch::Launch;
use crate::state::{options, Cache, Pool};
use crate::weights::{CkTensor, Linear, Weights};

pub use crate::layers::RoundArgs;
pub use crate::prefill_launch::At;

/// lane_qmm's rows at most: wider chunks take MLX's 4-bit matmuls on
/// the checkpoint's layout (upstream prefill.zig:18 lane_rows).
pub const LANE_ROWS: usize = 128;

/// mlx_lm's SSD step (upstream prefill.zig:21 ssd_step).
pub const SSD_STEP: usize = 256;

/// A 4-bit linear in MLX's layout: weight [N, K/8] u32, scales and
/// biases [N, K/64] bf16 (upstream prefill.zig:24 Raw).
pub type Raw = [At; 3];

/// (upstream prefill.zig:26 Mamba)
pub struct Mamba {
    pub in_proj: Raw,
    pub out_proj: Raw,
    pub conv_w: At,
    pub conv_b: At,
    pub dt_bias: At,
    pub d: At,
    pub a: At,
}

/// (upstream prefill.zig:27 Moe)
pub struct Moe {
    pub up: Raw,
    pub down: Raw,
}

/// (upstream prefill.zig:28 Attention)
pub struct Attention {
    pub q: Raw,
    pub k: Raw,
    pub v: Raw,
    pub o: Raw,
}

/// (upstream prefill.zig:29 Layer)
pub enum Layer {
    Mamba(Mamba),
    Moe(Moe),
    Attention(Attention),
}

/// A chunk's activations at `rows` rows at most (names as
/// prefill_forward.py's) (upstream prefill.zig:32 Scratch).
pub struct Scratch {
    pub h: Buffer,
    pub x: Buffer,
    pub out: Buffer,
    pub xs: Buffer,
    pub proj: Buffer,
    pub pad: Buffer,
    pub conv: Buffer,
    pub act: Buffer,
    pub dt: Buffer,
    pub dta: Buffer,
    pub dtx: Buffer,
    pub cb: Buffer,
    pub segin: Buffer,
    pub seg: Buffer,
    pub sur: Buffer,
    pub last: Buffer,
    pub y: Buffer,
    pub bh: Buffer,
    pub dd: Buffer,
    pub nxt: Buffer,
    pub ssm_a: Buffer,
    pub ssm_b: Buffer,
    pub cs: Buffer,
    pub e: Buffer,
    pub cf: Buffer,
    pub prev: Buffer,
    pub ya: Buffer,
    pub yb: Buffer,
    pub qkv: Buffer,
    pub logits: Buffer,
    pub parts: Buffer,
    pub ids: Buffer,
    pub wt: Buffer,
    pub counts: Buffer,
    pub starts: Buffer,
    pub offsets: Buffer,
    pub order: Buffer,
    pub sorted: Buffer,
    pub xids: Buffer,
    pub rowids: Buffer,
    pub inv: Buffer,
    pub xr: Buffer,
    pub y1: Buffer,
    pub y1r: Buffer,
    pub y2: Buffer,
    pub up: Buffer,
    pub upr: Buffer,
    pub sh: Buffer,
}

fn buf(device: &Device, n: usize) -> Buffer {
    device.buffer_with_options(n.max(64), options())
}

impl Scratch {
    /// (upstream prefill.zig:82 Scratch.init)
    fn init(device: &Device, c: &Config, rows: usize) -> Scratch {
        let d = c.hidden;
        let xd = c.inner();
        let cd = c.conv_dim();
        let h = c.mamba_heads;
        let pairs = rows * c.top_k;
        let sq = SSD_STEP * SSD_STEP;
        let state = h * c.mamba_head_dim * c.state * 4;
        Scratch {
            h: buf(device, rows * d * 2),
            x: buf(device, rows * d * 2),
            out: buf(device, rows * d * 2),
            xs: buf(device, xd / 64 * LANE_ROWS * 4),
            proj: buf(device, rows * c.proj_dim() * 2),
            pad: buf(device, (rows + c.conv_kernel - 1) * cd * 2),
            conv: buf(device, rows * cd * 2),
            act: buf(device, rows * cd * 2),
            dt: buf(device, rows * h * 4),
            dta: buf(device, rows * h * 4),
            dtx: buf(device, rows * xd * 4),
            cb: buf(device, c.groups * sq * 2),
            segin: buf(device, h * sq * 4),
            seg: buf(device, h * sq * 4),
            sur: buf(device, h * sq * 4),
            last: buf(device, h * SSD_STEP * 4),
            y: buf(device, h * SSD_STEP * c.mamba_head_dim * 4),
            bh: buf(device, h * c.state * SSD_STEP * 4),
            dd: buf(device, SSD_STEP * xd * 4),
            nxt: buf(device, state),
            ssm_a: buf(device, state),
            ssm_b: buf(device, state),
            cs: buf(device, SSD_STEP * h * 4),
            e: buf(device, SSD_STEP * h * 4),
            cf: buf(device, SSD_STEP * c.groups * c.state * 4),
            prev: buf(device, SSD_STEP * xd * 4),
            ya: buf(device, rows * xd * 2),
            yb: buf(device, rows * xd * 2),
            qkv: buf(device, rows * c.qkv_dim() * 2),
            logits: buf(device, rows * c.experts * 2),
            parts: buf(device, (2 * rows * c.experts * 4).max(1 << 21)),
            ids: buf(device, pairs * 4),
            wt: buf(device, pairs * 4),
            counts: buf(device, pairs.div_ceil(256) * c.experts * 4),
            starts: buf(device, pairs.div_ceil(256) * c.experts * 4),
            offsets: buf(device, c.experts * 4),
            order: buf(device, pairs * 4),
            sorted: buf(device, pairs * 4),
            xids: buf(device, pairs * 4),
            rowids: buf(device, pairs * 4),
            inv: buf(device, pairs * 4),
            xr: buf(device, pairs * d * 2),
            y1: buf(device, pairs * c.expert_width * 2),
            y1r: buf(device, pairs * c.expert_width * 2),
            y2: buf(device, pairs * d * 2),
            up: buf(device, rows * c.shared_width * 2),
            upr: buf(device, rows * c.shared_width * 2),
            sh: buf(device, rows * d * 2),
        }
    }
}

/// Where one chunk runs: its encoder, its stream's caches, the pool
/// slot its Mamba states go to (upstream prefill.zig:127 Chunk).
pub struct Chunk<'a> {
    pub p: &'a Prefill<'a>,
    /// the walk's encoder, through the upstream pointer (upstream's
    /// `e: *fwd.Enc` — a raw pointer with no lifetime; the chunk's
    /// methods reborrow it per call, its real lifetime the caller's)
    pub e: *mut Enc<'static>,
    pub f: Forward<'a>,
    pub rows: usize,
    pub cache: &'a Cache,
    pub pool: &'a Pool,
    pub fresh: u32,
}

impl<'a> Chunk<'a> {
    /// (upstream prefill.zig:136 launch — a fresh Launch per batch; the
    /// encoder reborrowed)
    pub fn launch(&mut self) -> Launch<'_> {
        // SAFETY: the chunk's own encoder, the erased pointer's read
        // (the launch's lifetime is the call's).
        let enc: &mut Enc<'static> = unsafe { &mut *self.e };
        Launch {
            k: self.p.k,
            e: enc,
        }
    }

    /// The stream's caches hold earlier rows (Python's state is not
    /// None) (upstream prefill.zig:141 carries).
    pub fn carries(&self) -> bool {
        self.cache.len > 0
    }

    /// x [rows, K] times a projection into `out`: lane_qmm up to 128
    /// rows, else MLX's 4-bit matmul (upstream prefill.zig:146
    /// linear).
    #[allow(clippy::too_many_arguments)]
    pub fn linear(&mut self, key: &str, sums: &str, lin: &Linear, raw: &Raw, x: &Buffer, out: &Buffer) {
        if self.rows <= LANE_ROWS {
            // Safety: the chunk's own encoder; the reads split the
            // fields (the walk's one encoder).
            let e: &mut Enc = unsafe { &mut *self.e };
            let (f, xs, rows) = (&self.f, &self.p.s.xs, self.rows);
            f.xsum(e, sums, lin.k, x, 0, xs, rows);
            f.coop(e, key, lin, x, 0, xs, out, rows);
        } else {
            let x_at = At::of(x.clone());
            let out_at = At::of(out.clone());
            let parts_at = At::of(self.p.s.parts.clone());
            let rows = self.rows;
            self.launch().qmm(
                &x_at,
                [&raw[0], &raw[1], &raw[2]],
                &out_at,
                &parts_at,
                rows,
                lin.n,
                lin.k,
            );
        }
    }

    /// MLX's RMS norm of `rows` rows of `width` (tf_rms_norm_bf16)
    /// (upstream prefill.zig:154 rms).
    pub fn rms(&mut self, x: &Buffer, w: &At, width: usize, rows: usize, out: &Buffer) {
        let threads = 32 * (width.div_ceil(4)).div_ceil(32);
        // Safety: the chunk's own encoder; the erased pointer's read.
        let e: &mut Enc = unsafe { &mut *self.e };
        e.pipe(self.p.k.get("tf_rms_norm_bf16"));
        e.buf(x, 0, 0);
        e.buf(&w.b, w.off, 1);
        e.bytes(&self.p.c.eps, 2);
        e.bytes(&(width as i32), 3);
        e.buf(out, 0, 4);
        e.run([threads * rows, 1, 1], [threads, 1, 1]);
    }

    /// out = a + b over `n` bf16 values (tf_add_bf16; out may be a or
    /// b) (upstream prefill.zig:167 add).
    pub fn add(&mut self, a: &Buffer, b: &Buffer, n: usize, out: &Buffer) {
        // Safety: the chunk's own encoder; the erased pointer's read.
        let e: &mut Enc = unsafe { &mut *self.e };
        e.pipe(self.p.k.get("tf_add_bf16"));
        e.buf(a, 0, 0);
        e.buf(b, 0, 1);
        e.bytes(&(n as i32), 2);
        e.buf(out, 0, 3);
        e.run([n, 1, 1], [256, 1, 1]);
    }

    /// relu(x)^2 over `n` bf16 values (tf_relu2_bf16) (upstream
    /// prefill.zig:178 relu2).
    pub fn relu2(&mut self, x: &Buffer, n: usize, out: &Buffer) {
        // Safety: the chunk's own encoder; the erased pointer's read.
        let e: &mut Enc = unsafe { &mut *self.e };
        e.pipe(self.p.k.get("tf_relu2_bf16"));
        e.buf(x, 0, 0);
        e.bytes(&(n as i32), 1);
        e.buf(out, 0, 2);
        e.run([n, 1, 1], [256, 1, 1]);
    }
}

/// The prompt chunks' kernels and the checkpoint's own weight layout
/// (upstream prefill.zig:188 Prefill).
pub struct Prefill<'m> {
    pub c: Config,
    pub k: &'m pk::Kernels,
    pub w: &'m Weights,
    pub layers: [Layer; MAX_LAYERS],
    /// a layer's index among its kind's (its state's)
    pub index: [usize; MAX_LAYERS],
    pub s: Scratch,
    pub rows: usize,
    /// f32 [Mamba layers, H]: each Mamba layer's A (mamba_a of A_log)
    pub a: Buffer,
    /// bf16 [group width]: the gated norm's weight
    pub ones: Buffer,
}

impl<'m> Prefill<'m> {
    /// Chunks of up to `rows` rows on the model's prefill kernels and
    /// its checkpoint's own weight layout (upstream prefill.zig:200
    /// init).
    pub fn init(gpu: &Arc<Gpu>, m: &'m Model, rows: usize) -> Result<Prefill<'m>, Error> {
        let device = gpu.device();
        let c = &m.config;
        let group = c.inner() / c.groups;
        let mut counts = [0usize; 3];
        let mut layers: [Layer; MAX_LAYERS] = std::array::from_fn(|_| Layer::Moe(Moe {
            up: empty_raw(device),
            down: empty_raw(device),
        }));
        let mut index = [0usize; MAX_LAYERS];
        let a = device.buffer_with_options(c.count(Kind::Mamba) * c.mamba_heads * 4, options());
        let mut ones = device.buffer_with_options(group * 2, options());
        // bf16 1.0 is 0x3f80 little endian
        for chunk in ones.bytes_mut()[..group * 2].chunks_exact_mut(2) {
            chunk.copy_from_slice(&0x3f80u16.to_le_bytes());
        }
        for i in 0..c.layers {
            index[i] = counts[kind_at(c, i)];
            counts[kind_at(c, i)] += 1;
            layers[i] = match c.kinds[i] {
                Kind::Mamba => Layer::Mamba(Mamba {
                    in_proj: raw_linear(m, "backbone.layers", "mixer.in_proj", i)?,
                    out_proj: raw_linear(m, "backbone.layers", "mixer.out_proj", i)?,
                    conv_w: tensor(m, &format!("backbone.layers.{i}.mixer.conv1d.weight"))?,
                    conv_b: tensor(m, &format!("backbone.layers.{i}.mixer.conv1d.bias"))?,
                    dt_bias: tensor(m, &format!("backbone.layers.{i}.mixer.dt_bias"))?,
                    d: tensor(m, &format!("backbone.layers.{i}.mixer.D"))?,
                    a: At::of(a.clone()).plus(index[i] * c.mamba_heads * 4),
                }),
                Kind::Moe => Layer::Moe(Moe {
                    up: raw_linear(m, "backbone.layers", "mixer.shared_experts.up_proj", i)?,
                    down: raw_linear(m, "backbone.layers", "mixer.shared_experts.down_proj", i)?,
                }),
                Kind::Attention => Layer::Attention(Attention {
                    q: raw_linear(m, "backbone.layers", "mixer.q_proj", i)?,
                    k: raw_linear(m, "backbone.layers", "mixer.k_proj", i)?,
                    v: raw_linear(m, "backbone.layers", "mixer.v_proj", i)?,
                    o: raw_linear(m, "backbone.layers", "mixer.o_proj", i)?,
                }),
            };
        }
        let mut p = Prefill {
            c: c.clone(),
            k: &m.prefill,
            w: &m.weights,
            layers,
            index,
            s: Scratch::init(device, c, rows),
            rows,
            a,
            ones,
        };
        p.mamba_a(gpu, m)?;
        Ok(p)
    }

    /// Each Mamba layer's A from its A_log, once (prefill_forward.py
    /// computes it at a layer's first chunk) (upstream prefill.zig:251
    /// mambaA).
    fn mamba_a(&mut self, gpu: &Arc<Gpu>, m: &Model) -> Result<(), Error> {
        let pass = gpu.command().compute();
        let mut e = Enc::new(pass.encoder());
        let h = self.c.mamba_heads;
        {
            let mut l = Launch {
                k: self.k,
                e: std::ptr::from_mut(&mut e).cast::<Enc<'static>>(),
            };
            for i in 0..self.c.layers {
                if self.c.kinds[i] != Kind::Mamba {
                    continue;
                }
                let a_log = tensor(m, &format!("backbone.layers.{i}.mixer.A_log"))?;
                let a = match &self.layers[i] {
                    Layer::Mamba(mm) => mm.a.clone(),
                    _ => unreachable!("a mamba layer's row"),
                };
                l.glue(
                    "mamba_a_bfloat16_t_int32_t_float",
                    &[a_log],
                    &[h],
                    &[a],
                    [h, 1, 1],
                    [h, 1, 1],
                );
            }
        }
        let cb = pass.launch();
        cb.wait();
        if let Some(text) = cb.failure() {
            eprintln!("mamba_a failed: {text}");
            return Err(Error::GpuFailed);
        }
        Ok(())
    }

    /// One prompt chunk of `rows` ids at `ids` + `ids_off`: the caches
    /// advance, the final-normed rows land in s.x (upstream
    /// prefill.zig:273 chunk).
    #[allow(clippy::too_many_arguments)]
    pub fn chunk<'a>(
        &'a self,
        e: *mut Enc<'static>,
        f: Forward<'a>,
        cache: &'a Cache,
        ids: &Buffer,
        ids_off: usize,
        rows: usize,
        fresh: u32,
    ) -> Chunk<'a> {
        let mut x = self.context(e, f, cache, rows, fresh);
        self.embed(&mut x, ids, ids_off);
        for i in 0..self.c.layers {
            self.layer(&mut x, i);
        }
        self.final_norm(&mut x);
        x
    }

    /// A chunk of `rows` rows of the stream with `cache`, its Mamba
    /// states going to pool slot `fresh` (upstream prefill.zig:281
    /// context).
    pub fn context<'a>(
        &'a self,
        e: *mut Enc<'static>,
        f: Forward<'a>,
        cache: &'a Cache,
        rows: usize,
        fresh: u32,
    ) -> Chunk<'a> {
        assert!(rows > 0 && rows <= self.rows);
        let pool = f.pool;
        Chunk {
            p: self,
            e,
            f,
            rows,
            cache,
            pool,
            fresh,
        }
    }

    /// The ids' embedding rows into s.h (upstream prefill.zig:287
    /// embed).
    pub fn embed(&self, x: &mut Chunk, ids: &Buffer, ids_off: usize) {
        let d = self.c.hidden;
        // Safety: the chunk's own encoder; the erased pointer's read.
        let e: &mut Enc = unsafe { &mut *x.e };
        e.pipe(self.k.get("tf_embed_b4_g64"));
        e.buf(ids, ids_off, 0);
        for (i, t) in self.w.embed.iter().enumerate() {
            e.buf(&t.buffer, t.offset, 1 + i);
        }
        e.bytes(&(d as i32), 4);
        e.buf(&self.s.h, 0, 5);
        e.run([d / 2, x.rows, 1], [256, 1, 1]);
    }

    /// Layer i on s.h: its input norm into s.x, its mixer into s.out,
    /// the residual add (upstream prefill.zig:299 layer).
    pub fn layer(&self, x: &mut Chunk, i: usize) {
        let s = &self.s;
        let d = self.c.hidden;
        x.rms(&s.h, &tensor_at(&self.w.norms[i]), d, x.rows, &s.x);
        match (&self.layers[i], &self.w.layers[i]) {
            (Layer::Mamba(m), crate::weights::Layer::Mamba(lin)) => {
                crate::prefill_mixers::mamba(x, m, lin, self.index[i]);
            }
            (Layer::Attention(a), crate::weights::Layer::Attention(lin)) => {
                crate::prefill_mixers::attention(x, a, lin, self.index[i]);
            }
            (Layer::Moe(m), crate::weights::Layer::Moe(lin)) => {
                crate::prefill_mixers::moe(x, m, lin);
            }
            _ => unreachable!("the layer kinds agree"),
        }
        x.add(&s.h, &s.out, x.rows * d, &s.h);
    }

    /// The final norm of s.h into s.x (upstream prefill.zig:312
    /// final).
    pub fn final_norm(&self, x: &mut Chunk) {
        x.rms(&self.s.h, &tensor_at(&self.w.norm_f), self.c.hidden, x.rows, &self.s.x);
    }
}

fn kind_at(c: &Config, i: usize) -> usize {
    match c.kinds[i] {
        Kind::Mamba => 0,
        Kind::Moe => 1,
        Kind::Attention => 2,
    }
}

fn empty_raw(device: &Device) -> Raw {
    [At::of(buf(device, 64)), At::of(buf(device, 64)), At::of(buf(device, 64))]
}

/// (upstream prefill.zig:317 tensorAt — the checkpoint tensor's At)
pub fn tensor_at(t: &CkTensor) -> At {
    At {
        b: t.buffer.clone(),
        off: t.offset,
    }
}

fn tensor(m: &Model, name: &str) -> Result<At, Error> {
    Ok(tensor_at(&m.checkpoint.get(name)?))
}

fn raw_linear(m: &Model, base: &str, leaf: &str, i: usize) -> Result<Raw, Error> {
    Ok([
        tensor(m, &format!("{base}.{i}.{leaf}.weight"))?,
        tensor(m, &format!("{base}.{i}.{leaf}.scales"))?,
        tensor(m, &format!("{base}.{i}.{leaf}.biases"))?,
    ])
}

#[cfg(test)]
mod tests {
    /// The prefill kernels' launch keys resolve (upstream's comptime
    /// names were the compile-time gate).
    #[test]
    fn the_prefill_launch_keys_resolve() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the prefill-keys test skips");
            return;
        };
        let k = crate::prefill_kernels::load(gpu.device()).expect("the prefill kernels load");
        for name in [
            "tf_rms_norm_bf16",
            "tf_add_bf16",
            "tf_relu2_bf16",
            "tf_embed_b4_g64",
            "tf_route_topk",
            "tf_moe_combine_rows",
            "tf_gather_qmv_b4_g64",
            "custom_kernel_tf_conv_pack_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_conv_act_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_conv_keep_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_mamba_dt_bfloat16_t_bfloat16_t_float_bfloat16_t_int32_t_float_float_float",
            "custom_kernel_tf_segsum_in_float_int32_t_float",
            "custom_kernel_tf_ssd_decay_float_bfloat16_t_int32_t_float_float",
            "custom_kernel_tf_ssd_b_heads_bfloat16_t_int32_t_float",
            "custom_kernel_tf_ssd_dtx_decay_float_float_int32_t_float",
            "custom_kernel_tf_exp_f32_float_int32_t_float",
            "custom_kernel_tf_ssd_c_f32_bfloat16_t_int32_t_float",
            "custom_kernel_tf_ssd_state_carry_float_float_float_int32_t_float",
            "custom_kernel_tf_ssd_y_out_float_float_float_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_mamba_skip_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_mamba_gate_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_scale_cols_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_kv_put_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            "custom_kernel_tf_mamba_a_bfloat16_t_int32_t_float",
            "custom_kernel_tf_sort_count_uint32_t_int32_t_int32_t",
            "custom_kernel_tf_sort_starts_int32_t_int32_t_int32_t_int32_t",
            "custom_kernel_tf_sort_place_uint32_t_int32_t_int32_t_uint32_t_uint32_t",
            "custom_kernel_tf_sort_inverse_uint32_t_int32_t_uint32_t",
            "custom_kernel_tf_rows_take_bfloat16_t_uint32_t_int32_t_bfloat16_t",
            "custom_kernel_tf_rows_of_uint32_t_int32_t_uint32_t",
        ] {
            let _ = k.get(name);
        }
    }
}
