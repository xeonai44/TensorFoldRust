//! The training kernels as calls: products with 4-bit weights the other
//! way round, norms, the low-rank change, Adam.
//!
//! Port of `zig/src/families/nemotron/train_ops.zig` (250 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::Buffer;

use crate::forward::Enc;
use crate::kernels::Kernels;
use crate::layers;
use crate::prefill_kernels as pk;
use crate::prefill_launch::{At, Launch};
use crate::weights::Adapter;

/// A Mamba layer's shape as the mixer kernels read it (upstream
/// train_ops.zig:16 Shape).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: u32,
    pub heads: u32,
    pub dh: u32,
    pub groups: u32,
    pub n: u32,
    pub inner: u32,
    pub conv: u32,
    pub proj: u32,
}

/// Attention's shape as its kernels read it (upstream train_ops.zig:19
/// Heads).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub scale: f32,
}

/// Scratch the products borrow: x in bf16, a weight dequantized
/// transposed, an f32 sum, the experts' partial sums (upstream
/// train_ops.zig:22 Tmp).
pub struct Tmp {
    pub xb: Buffer,
    pub wt: Buffer,
    pub acc: Buffer,
    pub part: Buffer,
}

/// Slices an expert's rows are streamed in, each its own threadgroup
/// (upstream train_ops.zig:25 slices).
pub const SLICES: usize = 8;

/// d [m, n] (row stride ldd) = a [m, k] times b [n, k]^T, bf16 on the
/// tensor units (MLX's NAX GEMM, any k) (upstream train_ops.zig:28
/// mm).
#[allow(clippy::too_many_arguments)]
pub fn mm(
    l: &mut Launch<'_>,
    a: &At,
    b: &At,
    d: &At,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldd: usize,
) {
    let whole = m % 64 == 0 && n % 128 == 0;
    let name = if whole {
        "custom_kernel_tf_gemm_nax_bf16_n_t_t_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t"
    } else {
        "custom_kernel_tf_gemm_nax_bf16_n_t_n_n_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t"
    };
    let tn = n.div_ceil(128);
    let tm = m.div_ceil(64);
    let p = [m, n, k, lda, ldb, ldd, tn, tm, 2, k / 256, 0, 0, m * n, 0, 0];
    l.go(
        name,
        &[a.clone(), b.clone()],
        &p,
        16,
        None,
        std::slice::from_ref(d),
        [(tn << 2) * 32, tm.div_ceil(4) * 4, 2],
        [32, 4, 2],
    );
}

/// The training kernels as calls (upstream train_ops.zig:37 Ops).
pub struct Ops<'a> {
    pub k: &'a Kernels,
    pub pk: &'a pk::Kernels,
    /// the walk's encoder, through the upstream pointer (upstream's
    /// `e: *Enc` — a raw pointer with no lifetime; the ops' calls
    /// reborrow it per dispatch, its real lifetime the caller's)
    pub e: *mut Enc<'static>,
    pub tmp: &'a Tmp,
}

impl<'a> Ops<'a> {
    /// The ops' encoder (upstream's `o.e` reads; the reborrow is the
    /// call's, the ops' other fields stay free through locals).
    pub fn enc(&mut self) -> &mut Enc<'static> {
        // SAFETY: the erased pointer's read, its real lifetime the
        // caller's walk (a mutable view through the raw `e: *Enc`).
        unsafe { &mut *self.e }
    }

    fn go(&mut self, name: &str) {
        let pipe = self.k.get(name);
        self.enc().pipe(pipe);
    }

    /// y [rows, k] (+)= x [rows, n] times the 4-bit [n, k] matrix w: w
    /// dequantized transposed, then the NAX product (upstream
    /// train_ops.zig:48 product).
    #[allow(clippy::too_many_arguments)]
    pub fn product(
        &mut self,
        x: &Buffer,
        w: [&At; 3],
        y: &Buffer,
        rows: usize,
        n: usize,
        k: usize,
        add: bool,
    ) {
        self.go("tf_train_narrow");
        self.enc().buf(x, 0, 0);
        let xb = self.tmp.xb.clone();
        self.enc().buf(&xb, 0, 1);
        self.enc().run([rows * n, 1, 1], [256, 1, 1]);
        self.go("tf_train_dequant_t");
        for (i, t) in w.iter().enumerate() {
            self.enc().buf(&t.b, t.off, i);
        }
        let wt = self.tmp.wt.clone();
        self.enc().buf(&wt, 0, 3);
        self.enc().run([n, k, 1], [256, 1, 1]);
        let out = if add { &self.tmp.acc } else { y };
        let tn = k.div_ceil(64);
        let tm = rows.div_ceil(64);
        let swz: usize = if tm <= 3 { 0 } else { 1 };
        let name = if rows % 64 == 0 {
            "custom_kernel_tf_gemm_splitk_nax_bf16_n_t_t_t_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float"
        } else {
            "custom_kernel_tf_gemm_splitk_nax_bf16_n_t_n_t_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float"
        };
        let p = [rows, k, n, n, n, k, tn, tm, 1, rows * k, n, swz, 0, 0];
        let tiles = (tn << swz) * ((tm + (1usize << swz) - 1) >> swz);
        {
            let (xb_at, wt_at, out_at) = (At::of(self.tmp.xb.clone()), At::of(self.tmp.wt.clone()), At::of(out.clone()));
            let mut l = Launch {
                k: self.pk,
                e: self.enc(),
            };
            l.go(
                name,
                &[xb_at, wt_at],
                &p,
                16,
                None,
                &[out_at],
                [tiles * 32, 2, 2],
                [32, 2, 2],
            );
        }
        if !add {
            return;
        }
        self.go("tf_train_add");
        let (acc, e) = (self.tmp.acc.clone(), self.enc());
        e.buf(&acc, 0, 0);
        e.buf(y, 0, 1);
        e.run([rows * k, 1, 1], [256, 1, 1]);
    }

    /// y [pairs, k] = x [pairs, n] times each pair's expert of the 4-bit
    /// w, an expert's rows streamed once, by slice (upstream
    /// train_ops.zig:74 experts).
    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        &mut self,
        x: &Buffer,
        w: [&At; 3],
        offsets: &Buffer,
        y: &Buffer,
        pairs: usize,
        n: usize,
        k: usize,
        count: usize,
    ) {
        assert!(n % (SLICES * 4) == 0 && k % 64 == 0);
        let dims = [pairs as u32, n as u32, k as u32, count as u32];
        let width = (k / 8).div_ceil(32) * 32;
        let part0 = self.tmp.part.clone();
        self.go("tf_train_experts_part");
        let e = self.enc();
        e.buf(x, 0, 0);
        for (i, t) in w.iter().enumerate() {
            e.buf(&t.b, t.off, i + 1);
        }
        e.buf(offsets, 0, 4);
        e.buf(&part0, 0, 5);
        e.bytes(&dims, 6);
        e.bytes(&(SLICES as u32), 7);
        e.run([width, SLICES * count, 1], [width, 1, 1]);
        self.go("tf_train_experts_sum");
        let part1 = self.tmp.part.clone();
        let e = self.enc();
        e.buf(&part1, 0, 0);
        e.buf(y, 0, 1);
        e.bytes(&dims, 2);
        e.bytes(&(SLICES as u32), 3);
        e.run([k, pairs, 1], [256, 1, 1]);
    }

    /// g [rows, dim] += the residual's gradient through an input RMS
    /// norm of h (bf16) with weight w, given dx (upstream
    /// train_ops.zig:95 rmsBack).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_back(
        &mut self,
        h: &At,
        w: &At,
        dx: &Buffer,
        g: &Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        self.go("tf_train_rms_back");
        self.enc().buf(&h.b, h.off, 0);
        self.enc().buf(&w.b, w.off, 1);
        self.enc().buf(dx, 0, 2);
        self.enc().buf(g, 0, 3);
        self.enc().bytes(&(dim as u32), 4);
        self.enc().bytes(&eps, 5);
        self.enc().run([256 * rows, 1, 1], [256, 1, 1]);
    }

    /// The open block's gradient (ranks from first) from its site's bf16
    /// input x and gradient gy; dx gains every block (upstream
    /// train_ops.zig:107 adapterBack).
    #[allow(clippy::too_many_arguments)]
    pub fn adapter_back(
        &mut self,
        ad: &Adapter,
        gb: &Buffer,
        first: usize,
        dxa: &Buffer,
        x: &Buffer,
        gy: &Buffer,
        dx: &Buffer,
        rows: usize,
    ) {
        let r = ad.rank as u32;
        let out_dims = [rows as u32, ad.out as u32, r, first as u32];
        layers::project(self.k, self.enc(), ad, x, rows);
        self.go("tf_train_lora_db");
        self.enc().buf(&ad.xa, 0, 0);
        self.enc().buf(gy, 0, 1);
        self.enc().buf(gb, 0, 2);
        self.enc().bytes(&out_dims, 3);
        self.enc().bytes(&ad.scale, 4);
        self.enc().run([ad.out, ad.rank - first, 1], [256, 1, 1]);
        self.go("tf_train_lora_dxa");
        self.enc().buf(gy, 0, 0);
        self.enc().buf(&ad.b, 0, 1);
        self.enc().buf(dxa, 0, 2);
        self.enc().bytes(&out_dims, 3);
        self.enc().bytes(&ad.scale, 4);
        self.enc().buf(&ad.gates, 0, 5);
        self.enc().run([32 * ad.rank, rows, 1], [256, 1, 1]);
        self.go("tf_train_lora_dx");
        self.enc().buf(dxa, 0, 0);
        self.enc().buf(&ad.a, 0, 1);
        self.enc().buf(dx, 0, 2);
        self.enc().bytes(&[rows as u32, ad.in_ as u32, r, 0], 3);
        self.enc().run([ad.in_, rows, 1], [256, 1, 1]);
    }

    /// Each row of a site's bf16 input x, made unit, along the k
    /// candidate directions f [k, in], into p [rows, k] (upstream
    /// train_ops.zig:135 project).
    pub fn project(
        &mut self,
        x: &Buffer,
        f: &Buffer,
        p: &At,
        rows: usize,
        in_w: usize,
        k: usize,
    ) {
        self.go("tf_train_project");
        self.enc().buf(x, 0, 0);
        self.enc().buf(f, 0, 1);
        self.enc().buf(&p.b, p.off, 2);
        self.enc().bytes(&[rows as u32, in_w as u32, k as u32, 0], 3);
        self.enc().run([32 * k, rows, 1], [256, 1, 1]);
    }

    /// rows rows of a site's bf16 input x added to a random sketch y
    /// [k, in] (first: the rows' place in the sketch) (upstream
    /// train_ops.zig:145 sketch).
    #[allow(clippy::too_many_arguments)]
    pub fn sketch(
        &mut self,
        x: &At,
        y: &Buffer,
        rows: usize,
        in_w: usize,
        k: usize,
        first: usize,
        seed: u32,
        w: f32,
    ) {
        self.go("tf_train_sketch");
        self.enc().buf(&x.b, x.off, 0);
        self.enc().buf(y, 0, 1);
        self.enc().bytes(&[rows as u32, in_w as u32, k as u32, first as u32], 2);
        self.enc().bytes(&seed, 3);
        self.enc().bytes(&w, 4);
        self.enc().run([in_w, k, 1], [256, 1, 1]);
    }

    /// du = da 2 relu(u) over n values (u bf16) (upstream
    /// train_ops.zig:156 relu2Back).
    pub fn relu2_back(&mut self, u: &At, da: &Buffer, du: &Buffer, n: usize) {
        self.go("tf_train_relu2_back");
        self.enc().buf(&u.b, u.off, 0);
        self.enc().buf(da, 0, 1);
        self.enc().buf(du, 0, 2);
        self.enc().run([n, 1, 1], [256, 1, 1]);
    }

    /// The routed experts' output gradients in sorted pair order:
    /// wt`[p]` g[p / top_k] at each slot of order (upstream
    /// train_ops.zig:165 pairsIn).
    #[allow(clippy::too_many_arguments)]
    pub fn pairs_in(
        &mut self,
        order: &Buffer,
        wt: &Buffer,
        g: &Buffer,
        dy: &Buffer,
        pairs: usize,
        dim: usize,
        top_k: usize,
    ) {
        self.go("tf_train_pairs_in");
        self.enc().buf(order, 0, 0);
        self.enc().buf(wt, 0, 1);
        self.enc().buf(g, 0, 2);
        self.enc().buf(dy, 0, 3);
        self.enc().bytes(&[dim as u32, top_k as u32], 4);
        self.enc().run([dim, pairs, 1], [256, 1, 1]);
    }

    /// dx [rows, dim] += each row's top_k pairs' input gradients (sorted
    /// slots through inv), in pair order (upstream train_ops.zig:176
    /// pairsOut).
    pub fn pairs_out(
        &mut self,
        inv: &Buffer,
        dxp: &Buffer,
        dx: &Buffer,
        rows: usize,
        dim: usize,
        top_k: usize,
    ) {
        self.go("tf_train_pairs_out");
        self.enc().buf(inv, 0, 0);
        self.enc().buf(dxp, 0, 1);
        self.enc().buf(dx, 0, 2);
        self.enc().bytes(&[dim as u32, top_k as u32], 3);
        self.enc().run([dim, rows, 1], [256, 1, 1]);
    }

    /// dx [rows, D] += the routing weights' gradient through their
    /// normalized sigmoid scores, into the router's input (upstream
    /// train_ops.zig:186 routeBack).
    #[allow(clippy::too_many_arguments)]
    pub fn route_back(
        &mut self,
        logits: &Buffer,
        ids: &Buffer,
        ys: &Buffer,
        g: &Buffer,
        gate: &At,
        dx: &Buffer,
        rows: usize,
        count: usize,
        top_k: usize,
        dim: usize,
        scale: f32,
    ) {
        self.go("tf_train_route_back");
        self.enc().buf(logits, 0, 0);
        self.enc().buf(ids, 0, 1);
        self.enc().buf(ys, 0, 2);
        self.enc().buf(g, 0, 3);
        self.enc().buf(&gate.b, gate.off, 4);
        self.enc().buf(dx, 0, 5);
        self.enc().bytes(
            &[rows as u32, count as u32, top_k as u32, dim as u32],
            6,
        );
        self.enc().bytes(&scale, 7);
        self.enc().run([256 * rows, 1, 1], [256, 1, 1]);
    }

    /// dx [rows, width] += g [rows, n] times a projection's bf16
    /// residual [n, width] (upstream train_ops.zig:200 restBack).
    pub fn rest_back(
        &mut self,
        g: &Buffer,
        rest: &Buffer,
        dx: &Buffer,
        rows: usize,
        n: usize,
        width: usize,
    ) {
        self.go("tf_train_rest_back");
        self.enc().buf(g, 0, 0);
        self.enc().buf(rest, 0, 1);
        self.enc().buf(dx, 0, 2);
        self.enc().bytes(&[rows as u32, n as u32, width as u32], 3);
        self.enc().run([width, rows, 1], [256, 1, 1]);
    }

    /// One Adam step on n parameters; their gradient is cleared after
    /// (upstream train_ops.zig:210 adam).
    #[allow(clippy::too_many_arguments)]
    pub fn adam(
        &mut self,
        p: &At,
        g: &Buffer,
        m: &Buffer,
        v: &Buffer,
        n: usize,
        hp: [f32; 4],
        corr: [f32; 2],
    ) {
        self.go("tf_train_adam");
        self.enc().buf(&p.b, p.off, 0);
        self.enc().buf(g, 0, 1);
        self.enc().buf(m, 0, 2);
        self.enc().buf(v, 0, 3);
        self.enc().bytes(&hp, 4);
        self.enc().bytes(&corr, 5);
        self.enc().run([n, 1, 1], [256, 1, 1]);
    }

    /// (upstream train_ops.zig:221 zero)
    pub fn zero(&mut self, x: &Buffer, n: usize) {
        self.go("tf_train_zero");
        self.enc().buf(x, 0, 0);
        self.enc().run([n, 1, 1], [256, 1, 1]);
    }

    /// (upstream train_ops.zig:227 widen)
    pub fn widen(&mut self, x: &At, out: &Buffer, n: usize) {
        self.go("tf_train_widen");
        self.enc().buf(&x.b, x.off, 0);
        self.enc().buf(out, 0, 1);
        self.enc().run([n, 1, 1], [256, 1, 1]);
    }

    /// A mixer kernel with a second constant after the first (an
    /// epsilon or a tap count) (upstream train_ops.zig:235 mixer2 —
    /// upstream's anytype constants as the port's Copy generics).
    pub fn mixer2<T: Copy, U: Copy>(
        &mut self,
        name: &str,
        bufs: &[At],
        constant: &T,
        extra: &U,
        grid: [usize; 3],
        group: [usize; 3],
    ) {
        self.go(name);
        for (i, t) in bufs.iter().enumerate() {
            self.enc().buf(&t.b, t.off, i);
        }
        self.enc().bytes(constant, bufs.len());
        self.enc().bytes(extra, bufs.len() + 1);
        self.enc().run(grid, group);
    }

    /// A mixer kernel over a grid, its buffers bound in order and its
    /// constant after them (upstream train_ops.zig:244 mixer).
    pub fn mixer<T: Copy>(
        &mut self,
        name: &str,
        bufs: &[At],
        constant: &T,
        grid: [usize; 3],
        group: [usize; 3],
    ) {
        self.go(name);
        for (i, t) in bufs.iter().enumerate() {
            self.enc().buf(&t.b, t.off, i);
        }
        self.enc().bytes(constant, bufs.len());
        self.enc().run(grid, group);
    }
}

#[cfg(test)]
mod tests {
    /// Every kernel key the ops can look up resolves against a full live
    /// load — the products, the adapter walk, the sketches, Adam and
    /// the mixers (upstream's comptime index was the compile-time gate).
    #[test]
    fn the_ops_s_kernel_keys_resolve() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the kernel-key test skips");
            return;
        };
        let k = crate::kernels::load(gpu.device()).expect("the kernels load");
        for key in [
            "tf_train_narrow",
            "tf_train_dequant_t",
            "tf_train_add",
            "tf_train_experts_part",
            "tf_train_experts_sum",
            "tf_train_rms_back",
            "tf_train_lora_db",
            "tf_train_lora_dxa",
            "tf_train_lora_dx",
            "tf_train_project",
            "tf_train_sketch",
            "tf_train_relu2_back",
            "tf_train_pairs_in",
            "tf_train_pairs_out",
            "tf_train_route_back",
            "tf_train_rest_back",
            "tf_train_adam",
            "tf_train_zero",
            "tf_train_widen",
        ] {
            let _ = k.get(key);
        }
    }
}
