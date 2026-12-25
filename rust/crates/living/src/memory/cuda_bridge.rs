//! CUDA/HIP device bridge: an engine attaches Folded Memory Weights by
//! supplying launch and copy callbacks only.
//!
//! Port of `zig/src/living/memory/cuda_bridge.zig` (355 lines): the device
//! callbacks become a safe trait; token-major transposition and snapshots
//! are ported whole.

use super::quant;
use super::types::{ArchSpec, Backend, RawState, SnapHandle};
use std::sync::Arc;

/// KV layout convention of a CUDA/HIP engine's device buffers.
///
/// Upstream: `cuda_bridge.zig:8  pub const DeviceKvLayout`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceKvLayout {
    /// `[kv_heads, seq_len, head_dim]` BF16 (direct match to `RawState`).
    #[default]
    HeadMajor,
    /// `[seq_len, kv_heads, head_dim]` BF16 (transposed during HtoD/DtoH staging).
    TokenMajor,
}

/// Device-side hooks supplied by a CUDA/HIP family engine.
///
/// Upstream: `cuda_bridge.zig:16  pub const DeviceOps` (a context and five
/// callbacks; the port's safe trait).
pub trait DeviceOps: Send + Sync {
    fn kv_layout(&self) -> DeviceKvLayout {
        DeviceKvLayout::HeadMajor
    }

    /// Run layers `0..=layer_sem` on device for `ids` and copy BF16 residuals
    /// `[ids.len * hidden]` to host buffers.
    fn extract_hidden_bf16(
        &self,
        ids: &[u32],
        layer_lex: usize,
        layer_sem: usize,
        out_lex_bf16: &mut [u16],
        out_sem_bf16: &mut [u16],
    ) -> Result<(), String>;

    /// Run `ids` on a scratch slot seeded with optional `base` state;
    /// download only the new KV rows + recurrent state.
    #[allow(clippy::too_many_arguments)]
    fn compile_device_state(
        &self,
        base_len: u32,
        base_kv_k: &[Vec<u16>],
        base_kv_v: &[Vec<u16>],
        base_rec_state: &[Vec<f32>],
        base_rec_conv: &[Vec<u16>],
        ids: &[u32],
        out_kv_k: &mut [Vec<u16>],
        out_kv_v: &mut [Vec<u16>],
        out_rec_state: &mut [Vec<f32>],
        out_rec_conv: &mut [Vec<u16>],
    ) -> Result<(), String>;

    /// Upload composed KV + recurrent state to a snapshot slot, run
    /// `suffix_ids`, return an opaque device Snap handle.
    #[allow(clippy::too_many_arguments)]
    fn build_device_snap(
        &self,
        len: u32,
        kv_k: &[Vec<u16>],
        kv_v: &[Vec<u16>],
        rec_state: &[Vec<f32>],
        rec_conv: &[Vec<u16>],
        suffix_ids: &[u32],
    ) -> Result<SnapHandle, String>;

    /// Free a device snapshot previously created by `build_device_snap`.
    fn drop_device_snap(&self, snap: SnapHandle);
}

/// Upstream: `cuda_bridge.zig:56  pub const CudaBridge`.
pub struct CudaBridge {
    pub arch: ArchSpec,
    pub ops: Arc<dyn DeviceOps>,
}

impl CudaBridge {
    /// Upstream: `cuda_bridge.zig:61  pub fn init`.
    pub fn new(arch: ArchSpec, ops: Arc<dyn DeviceOps>) -> CudaBridge {
        CudaBridge { arch, ops }
    }

    pub fn backend(self) -> Box<dyn Backend> {
        Box::new(self)
    }

    fn extract_hidden(
        &mut self,
        ids: &[u32],
        layer_lex: usize,
        layer_sem: usize,
        out_lex: &mut [f32],
        out_sem: &mut [f32],
    ) -> Result<(), String> {
        let elems = ids.len() * self.arch.hidden;
        let mut lex_bf16 = vec![0u16; elems];
        let mut sem_bf16 = vec![0u16; elems];
        self.ops.extract_hidden_bf16(
            ids,
            layer_lex,
            layer_sem,
            &mut lex_bf16,
            &mut sem_bf16,
        )?;
        quant::bf16_slice_to_f32(&lex_bf16, &mut out_lex[..elems]);
        quant::bf16_slice_to_f32(&sem_bf16, &mut out_sem[..elems]);
        Ok(())
    }

    fn compile_state(
        &mut self,
        base: Option<&RawState>,
        ids: &[u32],
        out: &mut RawState,
    ) -> Result<(), String> {
        let arch = self.arch;
        let base_len: u32 = base.map_or(0, |b| b.len);
        if self.ops.kv_layout() == DeviceKvLayout::HeadMajor {
            let empty_u16: Vec<Vec<u16>> = Vec::new();
            let empty_f32: Vec<Vec<f32>> = Vec::new();
            let bk = base.map_or(&empty_u16[..], |b| &b.kv_k[..]);
            let bv = base.map_or(&empty_u16[..], |b| &b.kv_v[..]);
            let brs = base.map_or(&empty_f32[..], |b| &b.rec_state[..]);
            let brc = base.map_or(&empty_u16[..], |b| &b.rec_conv[..]);
            return self.ops.compile_device_state(
                base_len,
                bk,
                bv,
                brs,
                brc,
                ids,
                &mut out.kv_k,
                &mut out.kv_v,
                &mut out.rec_state,
                &mut out.rec_conv,
            );
        }

        // Token-major device layout: transpose base to token-major and
        // transpose downloaded output back to head-major.
        let mut base_tm_k = alloc_layer_bufs(arch.num_attn, if base.is_some() {
            arch.kv_layer_elems(base_len as usize)
        } else {
            0
        });
        let mut base_tm_v = alloc_layer_bufs(arch.num_attn, if base.is_some() {
            arch.kv_layer_elems(base_len as usize)
        } else {
            0
        });
        if let Some(b) = base {
            for l in 0..arch.num_attn {
                transpose_head_to_token(
                    &b.kv_k[l],
                    &mut base_tm_k[l],
                    arch.kv_heads,
                    base_len as usize,
                    arch.head_dim,
                );
                transpose_head_to_token(
                    &b.kv_v[l],
                    &mut base_tm_v[l],
                    arch.kv_heads,
                    base_len as usize,
                    arch.head_dim,
                );
            }
        }
        let mut out_tm_k = alloc_layer_bufs(arch.num_attn, arch.kv_layer_elems(ids.len()));
        let mut out_tm_v = alloc_layer_bufs(arch.num_attn, arch.kv_layer_elems(ids.len()));

        let empty_u16: Vec<Vec<u16>> = Vec::new();
        let empty_f32: Vec<Vec<f32>> = Vec::new();
        let bk = if base.is_some() {
            &base_tm_k[..]
        } else {
            &empty_u16[..]
        };
        let bv = if base.is_some() {
            &base_tm_v[..]
        } else {
            &empty_u16[..]
        };
        let brs = base.map_or(&empty_f32[..], |b| &b.rec_state[..]);
        let brc = base.map_or(&empty_u16[..], |b| &b.rec_conv[..]);
        self.ops.compile_device_state(
            base_len,
            bk,
            bv,
            brs,
            brc,
            ids,
            &mut out_tm_k,
            &mut out_tm_v,
            &mut out.rec_state,
            &mut out.rec_conv,
        )?;

        for l in 0..arch.num_attn {
            transpose_token_to_head(
                &out_tm_k[l],
                &mut out.kv_k[l],
                arch.kv_heads,
                ids.len(),
                arch.head_dim,
            );
            transpose_token_to_head(
                &out_tm_v[l],
                &mut out.kv_v[l],
                arch.kv_heads,
                ids.len(),
                arch.head_dim,
            );
        }
        Ok(())
    }

    fn build_snap(
        &mut self,
        composed: &RawState,
        suffix_ids: &[u32],
    ) -> Result<SnapHandle, String> {
        let arch = self.arch;
        if self.ops.kv_layout() == DeviceKvLayout::HeadMajor {
            return self.ops.build_device_snap(
                composed.len,
                &composed.kv_k,
                &composed.kv_v,
                &composed.rec_state,
                &composed.rec_conv,
                suffix_ids,
            );
        }
        let mut tm_k = alloc_layer_bufs(arch.num_attn, arch.kv_layer_elems(composed.len as usize));
        let mut tm_v = alloc_layer_bufs(arch.num_attn, arch.kv_layer_elems(composed.len as usize));
        for l in 0..arch.num_attn {
            transpose_head_to_token(
                &composed.kv_k[l],
                &mut tm_k[l],
                arch.kv_heads,
                composed.len as usize,
                arch.head_dim,
            );
            transpose_head_to_token(
                &composed.kv_v[l],
                &mut tm_v[l],
                arch.kv_heads,
                composed.len as usize,
                arch.head_dim,
            );
        }
        self.ops.build_device_snap(
            composed.len,
            &tm_k,
            &tm_v,
            &composed.rec_state,
            &composed.rec_conv,
            suffix_ids,
        )
    }

    fn drop_snap(&mut self, snap: SnapHandle) {
        self.ops.drop_device_snap(snap);
    }
}

impl Backend for CudaBridge {
    fn arch(&self) -> ArchSpec {
        self.arch
    }

    fn extract_hidden(
        &mut self,
        ids: &[u32],
        layer_lex: usize,
        layer_sem: usize,
        out_lex: &mut [f32],
        out_sem: &mut [f32],
    ) -> Result<(), String> {
        CudaBridge::extract_hidden(self, ids, layer_lex, layer_sem, out_lex, out_sem)
    }

    fn compile_state(
        &mut self,
        base: Option<&RawState>,
        ids: &[u32],
        out: &mut RawState,
    ) -> Result<(), String> {
        CudaBridge::compile_state(self, base, ids, out)
    }

    fn build_snap(
        &mut self,
        composed: &RawState,
        suffix_ids: &[u32],
    ) -> Result<SnapHandle, String> {
        CudaBridge::build_snap(self, composed, suffix_ids)
    }

    fn drop_snap(&mut self, snap: SnapHandle) {
        CudaBridge::drop_snap(self, snap);
    }
}

fn alloc_layer_bufs(n_layers: usize, elems: usize) -> Vec<Vec<u16>> {
    (0..n_layers).map(|_| vec![0u16; elems]).collect()
}

fn transpose_head_to_token(
    src: &[u16],
    dst: &mut [u16],
    kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) {
    for t in 0..seq_len {
        for h in 0..kv_heads {
            let s_off = (h * seq_len + t) * head_dim;
            let d_off = (t * kv_heads + h) * head_dim;
            dst[d_off..d_off + head_dim].copy_from_slice(&src[s_off..s_off + head_dim]);
        }
    }
}

fn transpose_token_to_head(
    src: &[u16],
    dst: &mut [u16],
    kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) {
    for t in 0..seq_len {
        for h in 0..kv_heads {
            let s_off = (t * kv_heads + h) * head_dim;
            let d_off = (h * seq_len + t) * head_dim;
            dst[d_off..d_off + head_dim].copy_from_slice(&src[s_off..s_off + head_dim]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::bank::Bank;
    use crate::memory::types::{Family, TeachChunkInput};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeCuda {
        arch: ArchSpec,
        snaps: AtomicUsize,
        layout: DeviceKvLayout,
    }

    impl DeviceOps for FakeCuda {
        fn kv_layout(&self) -> DeviceKvLayout {
            self.layout
        }

        fn extract_hidden_bf16(
            &self,
            ids: &[u32],
            _: usize,
            _: usize,
            out_lex: &mut [u16],
            out_sem: &mut [u16],
        ) -> Result<(), String> {
            let d = self.arch.hidden;
            out_lex.fill(0);
            out_sem.fill(0);
            for (t, &id) in ids.iter().enumerate() {
                out_lex[t * d] = quant::f32_to_bf16(4.0);
                out_lex[t * d + 1] = quant::f32_to_bf16(-3.0);
                out_lex[t * d + (4 + (id as usize % (d - 4)))] = quant::f32_to_bf16(5.0);
                out_sem[t * d] = quant::f32_to_bf16(3.0);
                out_sem[t * d + 2] = quant::f32_to_bf16(-2.0);
                out_sem[t * d + (4 + (id as usize % (d - 4)))] = quant::f32_to_bf16(5.0);
            }
            Ok(())
        }

        fn compile_device_state(
            &self,
            _: u32,
            _: &[Vec<u16>],
            _: &[Vec<u16>],
            _: &[Vec<f32>],
            _: &[Vec<u16>],
            ids: &[u32],
            out_kv_k: &mut [Vec<u16>],
            out_kv_v: &mut [Vec<u16>],
            _: &mut [Vec<f32>],
            _: &mut [Vec<u16>],
        ) -> Result<(), String> {
            for l in 0..self.arch.num_attn {
                for (t, &id) in ids.iter().enumerate() {
                    for h in 0..self.arch.kv_heads {
                        let off = (t * self.arch.kv_heads + h) * self.arch.head_dim;
                        for c in 0..self.arch.head_dim {
                            out_kv_k[l][off + c] =
                                quant::f32_to_bf16(((id as usize + c) % 13) as f32 * 0.1);
                            out_kv_v[l][off + c] =
                                quant::f32_to_bf16(((id as usize + c + 1) % 11) as f32 * 0.1);
                        }
                    }
                }
            }
            Ok(())
        }

        fn build_device_snap(
            &self,
            len: u32,
            _: &[Vec<u16>],
            _: &[Vec<u16>],
            _: &[Vec<f32>],
            _: &[Vec<u16>],
            suffix_ids: &[u32],
        ) -> Result<SnapHandle, String> {
            self.snaps.fetch_add(1, Ordering::AcqRel);
            Ok(SnapHandle {
                saved: std::ptr::null_mut(),
                at: len + suffix_ids.len() as u32,
            })
        }

        fn drop_device_snap(&self, _: SnapHandle) {
            self.snaps.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Upstream: `cuda_bridge.zig:228  test "cuda_bridge(v6): token-major CUDA/HIP bridge round-trips end-to-end with Bank"`.
    #[test]
    fn cuda_bridge_token_major_round_trips_with_bank() {
        let arch = ArchSpec {
            family: Family::CudaAttn,
            hidden: 64,
            num_layers: 4,
            layer_lex: 1,
            layer_sem: 2,
            num_attn: 2,
            kv_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000.0,
            num_rec: 0,
            rec_heads: 0,
            rec_rows: 0,
            rec_cols: 0,
            conv_elems: 0,
        };
        let dev = Arc::new(FakeCuda {
            arch,
            snaps: AtomicUsize::new(0),
            layout: DeviceKvLayout::TokenMajor,
        });
        let bridge = CudaBridge::new(arch, dev.clone());
        let mut b = Bank::new("/tmp/unused-tf-bridge", bridge.backend());

        let cal_a = [0u32, 1, 2, 3, 4, 5];
        let cal_b = [6u32, 7, 8, 9, 10, 11];
        let cal_ids: [&[u32]; 2] = [&cal_a, &cal_b];
        let pref_ids = [1u32, 2, 3];
        let suf_ids = [4u32, 5];
        b.ensure_calibrated(&cal_ids, &pref_ids, &suf_ids).expect("calibrate");
        let f_ids = [30u32, 31, 32, 33];
        b.teach_chunk(TeachChunkInput {
            parent_id: 1,
            body_ids: &f_ids,
            gate_ids: &f_ids,
            is_small_fact: true,
            ..TeachChunkInput::default()
        })
        .expect("teach");
        // Upstream also saves here; persistence (save/load/lesson) is still
        // the living gap.
        let snap = b
            .route_and_compose(&[30, 31, 32])
            .expect("route")
            .expect("hit");
        assert_eq!(3 + 4 + 2, snap.at);
        b.backend.drop_snap(snap);
        assert_eq!(0, dev.snaps.load(Ordering::Acquire));
    }

    // Port-added: head-major and token-major transposition round-trip.
    #[test]
    fn port_added_transpose_round_trips_tokens_and_heads() {
        let src: Vec<u16> = (0..2 * 3 * 4).map(|x| x as u16).collect();
        let mut tm = vec![0u16; src.len()];
        let mut back = vec![0u16; src.len()];
        transpose_head_to_token(&src, &mut tm, 2, 3, 4);
        transpose_token_to_head(&tm, &mut back, 2, 3, 4);
        assert_eq!(src, back);
    }
}
