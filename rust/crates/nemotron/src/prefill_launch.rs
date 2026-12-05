//! The prefill kernels' launches as tools/zig/prefill_launch.py and
//! prefill_glue.py build them: variant, params, grid.
//!
//! Port of `zig/src/families/nemotron/prefill_launch.zig` (151 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::Buffer;

use crate::encoder::Enc;
use crate::forward::bytes_of;
use crate::prefill_kernels::{self as pk};

/// A buffer and a byte offset into it (upstream prefill_launch.zig:10
/// At).
#[derive(Clone)]
pub struct At {
    pub b: Buffer,
    pub off: usize,
}

impl At {
    pub fn of(b: Buffer) -> At {
        At { b, off: 0 }
    }

    pub fn plus(&self, bytes: usize) -> At {
        At {
            b: self.b.clone(),
            off: self.off + bytes,
        }
    }
}

fn tag(flag: bool) -> &'static str {
    if flag { "t" } else { "n" }
}

/// The prefill kernels' launch form (upstream prefill_launch.zig:27
/// Launch).
pub struct Launch<'a> {
    pub k: &'a pk::Kernels,
    /// the walk's encoder, through the upstream pointer (upstream's
    /// `e: *Enc`; the launch's methods reborrow it per call, its real
    /// lifetime the caller's)
    pub e: *mut Enc<'static>,
}

impl<'a> Launch<'a> {
    /// The launch's encoder (upstream's `l.e` reads).
    pub fn enc(&mut self) -> &mut Enc<'static> {
        // SAFETY: the erased pointer's read, its real lifetime the
        // caller's walk.
        unsafe { &mut *self.e }
    }
    /// Bind `inputs`, the int32 P array (`n` entries, zero-padded),
    /// `extra` bytes, then `outputs`, and dispatch (upstream
    /// prefill_launch.zig:32 go).
    #[allow(clippy::too_many_arguments)]
    pub fn go(
        &mut self,
        name: &str,
        inputs: &[At],
        p: &[usize],
        n: usize,
        extra: Option<&[u8]>,
        outputs: &[At],
        grid: [usize; 3],
        group: [usize; 3],
    ) {
        let mut params = [0i32; 32];
        for (i, &v) in p.iter().enumerate() {
            params[i] = v as i32;
        }
        let pipe = self.k.get(name);
        self.enc().pipe(pipe);
        let mut slot = 0usize;
        for a in inputs {
            self.enc().buf(&a.b, a.off, slot);
            slot += 1;
        }
        self.enc().set_bytes(bytes_of(&params[..n]), slot);
        slot += 1;
        if let Some(extra) = extra {
            self.enc().set_bytes(extra, slot);
            slot += 1;
        }
        for a in outputs {
            self.enc().buf(&a.b, a.off, slot);
            slot += 1;
        }
        self.enc().run(grid, group);
    }

    /// A glue or sort kernel (prefill/glue.metal, sort.metal) by its
    /// entry point after `custom_kernel_tf_` (upstream
    /// prefill_launch.zig:55 glue).
    pub fn glue(
        &mut self,
        name: &str,
        inputs: &[At],
        p: &[usize],
        outputs: &[At],
        grid: [usize; 3],
        group: [usize; 3],
    ) {
        self.go(
            &format!("custom_kernel_tf_{name}"),
            inputs,
            p,
            16,
            None,
            outputs,
            grid,
            group,
        );
    }

    /// steel_gemm_fused_nax (bm64 bn128 bk256 wm2 wn4, swizzle 2): d
    /// [batch, M, N] = a x b, operands at element offsets (upstream
    /// prefill_launch.zig:60 gemm).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &mut self,
        fp32: bool,
        a: &At,
        b: &At,
        d: &At,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ta: bool,
        tb: bool,
        batch: usize,
        strides: [usize; 2],
        offsets: [usize; 2],
    ) {
        let tn = n.div_ceil(128);
        let tm = m.div_ceil(64);
        let t = if fp32 { "f32" } else { "bf16" };
        let ty = if fp32 { "float" } else { "bfloat16_t" };
        let full = format!(
            "custom_kernel_tf_gemm_nax_{t}_{ta}_{tb}_{m64}_{n128}_{k256}_64_128_256_2_4_{ty}_{ty}_{ty}_int32_t_{ty}",
            ta = tag(ta),
            tb = tag(tb),
            m64 = tag(m % 64 == 0),
            n128 = tag(n % 128 == 0),
            k256 = tag(k % 256 == 0),
        );
        let p = [
            m, n, k, lda, ldb, n, tn, tm, 2, k / 256, strides[0], strides[1], m * n, offsets[0],
            offsets[1],
        ];
        self.go(
            &full,
            &[a.clone(), b.clone()],
            &p,
            16,
            None,
            std::slice::from_ref(d),
            [(tn << 2) * 32, tm.div_ceil(4) * 4, batch * 2],
            [32, 4, 2],
        );
    }

    /// x [M, K] @ w [N, K]^T in bf16 as MLX routes it on an M5: NAX
    /// split-K and its fp32 sum while K is long (upstream
    /// prefill_launch.zig:72 matmulNt).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nt(&mut self, x: &At, w: &At, parts_buf: &At, d: &At, m: usize, n: usize, k: usize) {
        let big = m.max(n);
        if !(k >= 3 * big || (big <= 1024 && k > 2 * big)) {
            return self.gemm(false, x, w, d, m, n, k, k, k, false, true, 1, [0, 0], [0, 0]);
        }
        let size: usize = if k <= 1024 {
            k / 2
        } else if k <= 2048 {
            1024
        } else if k <= 4096 {
            2048
        } else {
            4096
        };
        let parts = k.div_ceil(size);
        let tn = n.div_ceil(64);
        let tm = m.div_ceil(64);
        let swz: usize = if tm <= 3 { 0 } else { 1 };
        let full = format!(
            "custom_kernel_tf_gemm_splitk_nax_bf16_n_t_{a}_{b}_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float",
            a = tag(m % 64 == 0),
            b = tag(n % 64 == 0),
        );
        let p = [m, n, k, k, k, n, tn, tm, parts, m * n, size, swz, 0, 0];
        let tiles = (tn << swz) * ((tm + (1usize << swz) - 1) >> swz);
        self.go(
            &full,
            &[x.clone(), w.clone()],
            &p,
            16,
            None,
            std::slice::from_ref(parts_buf),
            [tiles * parts * 32, 2, 2],
            [32, 2, 2],
        );
        self.go(
            "custom_kernel_tf_gemm_splitk_sum_bf16_float_int32_t_bfloat16_t",
            std::slice::from_ref(parts_buf),
            &[parts, m * n, n],
            16,
            None,
            std::slice::from_ref(d),
            [n, m, 1],
            [32, 8, 1],
        );
    }

    /// Causal NAX attention (bq64 bk32 d128) of L queries on kL keys;
    /// strides: (batch, head, row) of Q, K, V, O (upstream
    /// prefill_launch.zig:89 attention).
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        q: &At,
        k: &At,
        v: &At,
        o: &At,
        l: usize,
        kl: usize,
        heads: usize,
        kv_heads: usize,
        strides: [usize; 12],
        scale: f32,
    ) {
        let nq = l.div_ceil(64);
        let nk = kl.div_ceil(32);
        let full = format!(
            "custom_kernel_tf_attention_nax_bf16_{a}_{b}_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            a = tag(l % 64 == 0),
            b = tag(kl % 32 == 0),
        );
        let head = [
            1usize, heads, l, kl, heads / kv_heads, nq, nk, l / 64, kl / 32, l % 64, kl % 32,
            kl - l,
        ];
        let mut p = [0usize; 24];
        p[..12].copy_from_slice(&head);
        p[12..].copy_from_slice(&strides);
        let mut f = [0f32; 16];
        f[0] = scale;
        self.go(
            &full,
            &[q.clone(), k.clone(), v.clone()],
            &p,
            32,
            Some(bytes_of(&f)),
            std::slice::from_ref(o),
            [nq * 32, heads * 4, 1],
            [32, 4, 1],
        );
    }

    /// Inclusive fp32 cumsum along the middle axis of a contiguous
    /// [outer, axis, stride] array from `offset` (upstream
    /// prefill_launch.zig:102 scan).
    pub fn scan(&mut self, x: &At, y: &At, outer: usize, axis: usize, stride: usize, offset: usize) {
        let blocks = stride.div_ceil(32);
        self.go(
            "custom_kernel_tf_scan_sum_strided_f32_float_int32_t_float",
            std::slice::from_ref(x),
            &[axis, stride, blocks, offset],
            16,
            None,
            std::slice::from_ref(y),
            [256, outer * blocks, 1],
            [256, 1, 1],
        );
    }

    /// Depthwise conv over time of [L + taps - 1, C] padded rows with
    /// weights [C, taps, 1] (upstream prefill_launch.zig:108 conv).
    pub fn conv(&mut self, x: &At, w: &At, y: &At, l: usize, c: usize, taps: usize) {
        self.go(
            "custom_kernel_tf_conv1d_depthwise_bf16_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[x.clone(), w.clone()],
            &[(l + taps - 1) * c, c, 1, taps],
            16,
            None,
            std::slice::from_ref(y),
            [c, l, 1],
            [32, 32, 1],
        );
    }

    /// MLX's 4-bit x [M, K] @ w^T past lane_qmm's rows: affine_qmm_t_nax,
    /// or split-K and its bf16 sum (upstream prefill_launch.zig:113
    /// qmm).
    #[allow(clippy::too_many_arguments)]
    pub fn qmm(&mut self, x: &At, w: [&At; 3], y: &At, parts_buf: &At, m: usize, n: usize, k: usize) {
        let parts = splitk_parts(m, n, k);
        if parts == 1 {
            return self.go(
                "custom_kernel_tf_qmm_t_nax_bf16_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
                &[w[0].clone(), w[1].clone(), w[2].clone(), x.clone()],
                &[k, n, m],
                16,
                None,
                std::slice::from_ref(y),
                [n / 64 * 32, m.div_ceil(64) * 2, 2],
                [32, 2, 2],
            );
        }
        self.go(
            "custom_kernel_tf_qmm_splitk_part_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[w[0].clone(), w[1].clone(), w[2].clone(), x.clone()],
            &[k, n, m, k / parts, m * n],
            16,
            None,
            std::slice::from_ref(parts_buf),
            [n / 32 * 32, m.div_ceil(32) * 4, parts],
            [32, 4, 1],
        );
        self.go(
            "custom_kernel_tf_qmm_splitk_sum_bfloat16_t_int32_t_bfloat16_t",
            std::slice::from_ref(parts_buf),
            &[parts, m * n, m * n],
            16,
            None,
            std::slice::from_ref(y),
            [m * n, 1, 1],
            [256, 1, 1],
        );
    }

    /// Rows sorted by expert times their expert's 4-bit W^T
    /// (affine_gather_qmm_rhs_nax) from the experts' first rows
    /// (upstream prefill_launch.zig:123 gatherQmm).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm(
        &mut self,
        xs: &At,
        w: [&At; 3],
        offsets: &At,
        y: &At,
        n: usize,
        n_out: usize,
        k: usize,
        e: usize,
    ) {
        let bm: usize = if n / e < 64 { 32 } else { 64 };
        let full = format!(
            "custom_kernel_tf_gather_qmm_rhs_nax_bf16_{bm}_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_bfloat16_t"
        );
        self.go(
            &full,
            &[xs.clone(), w[0].clone(), w[1].clone(), w[2].clone(), offsets.clone()],
            &[n, n_out, k, e],
            16,
            None,
            std::slice::from_ref(y),
            [
                n_out.div_ceil(64) * 32,
                n.min(n.div_ceil(bm) + e - 1) * 2,
                2,
            ],
            [32, 2, 2],
        );
    }

    /// y_prev = state @ C per (row, group, head of the group): fp32
    /// [heads, head, dstate] states, C [s, groups, dstate] (upstream
    /// prefill_launch.zig:131 gemv).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(
        &mut self,
        state: &At,
        c: &At,
        y: &At,
        s: usize,
        groups: usize,
        heads: usize,
        head: usize,
        dstate: usize,
    ) {
        let rep = heads / groups;
        let p = [
            dstate, head, dstate, 3, s, groups, rep, 1, groups * dstate, dstate, 0, 0, 0,
            rep * head * dstate, head * dstate, 0,
        ];
        self.go(
            "custom_kernel_tf_gemv_rows_f32_4_4_4_float_float_int32_t_float",
            &[state.clone(), c.clone()],
            &p,
            16,
            None,
            std::slice::from_ref(y),
            [head / 16 * 32, 1, s * groups * rep * 4],
            [32, 1, 4],
        );
    }
}

/// MLX's qmm_splitk partition count: ~512 threadgroups, whole groups of
/// 64, dividing K (1: not split) (upstream prefill_launch.zig:139
/// splitkParts).
pub fn splitk_parts(m: usize, n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(32) * m.div_ceil(32);
    let mut split = (512 / tiles).max(1).min(k / 64);
    while split > 1 && k % (split * 64) != 0 {
        split -= 1;
    }
    split
}

#[cfg(test)]
mod tests {
    use super::splitk_parts;

    /// Split-K partitions follow MLX's rule (upstream
    /// prefill_launch.zig:146 — mirrored).
    #[test]
    fn split_k_partitions_follow_mlx_s_rule() {
        assert_eq!(splitk_parts(129, 256, 2688), 7);
        assert_eq!(splitk_parts(1024, 256, 2688), 2);
        assert_eq!(splitk_parts(2048, 256, 2688), 1);
        assert_eq!(splitk_parts(129, 10304, 2688), 1);
    }
}
