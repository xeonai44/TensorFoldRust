//! Projections copied once into the slice-interleaved layout the row
//! kernels read; the checkpoint's bytes stay as they are.
//!
//! Port of `zig/src/families/kimi_k3/prepare.zig` (64 lines) — the one-time
//! interleaved copies over a round's serial command buffer. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
use tensorfold_metal::{Device, MTLResourceOptions, Queue};

use crate::kernels::Kernels;
use crate::store::{DType, Error, Tensor};
use crate::weights::{Head, Layer};

/// Buffers a prepared layer or head owns, freed together (upstream
/// prepare.zig:7  Owned).
#[derive(Default)]
pub struct Owned {
    pub bufs: Vec<tensorfold_metal::Buffer>,
    pub bytes: usize,
}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// Every projection of layer `l` (not kv_b, which the MLA kernels read as
/// stored) into its interleaved copy (upstream prepare.zig:44  layer).
pub fn layer(
    k: &Kernels,
    device: &Device,
    queue: &Queue,
    l: &mut Layer,
    owned: &mut Owned,
) -> Result<(), Error> {
    let mut list: Vec<*mut Tensor> = Vec::new();
    match &mut l.attn {
        crate::weights::Attn::Kda(a) => {
            for t in [
                &mut a.q, &mut a.k, &mut a.v, &mut a.g, &mut a.o, &mut a.fa, &mut a.fb,
                &mut a.b,
            ] {
                list.push(t);
            }
        }
        crate::weights::Attn::Mla(a) => {
            for t in [&mut a.qa, &mut a.qb, &mut a.kva, &mut a.g, &mut a.o] {
                list.push(t);
            }
        }
    }
    match &mut l.mlp {
        crate::weights::Mlp::Dense(d) => {
            for t in [&mut d.gate, &mut d.up, &mut d.down] {
                list.push(t);
            }
        }
        crate::weights::Mlp::Moe(m) => {
            for t in [
                &mut m.router,
                &mut m.down,
                &mut m.up,
                &mut m.sh_gate,
                &mut m.sh_up,
                &mut m.sh_down,
            ] {
                list.push(t);
            }
        }
    }
    run(k, device, queue, owned, &mut list)
}

/// The LM head into its interleaved copy (the embedding is read by rows, as
/// stored) (upstream prepare.zig:60  head).
pub fn head(
    k: &Kernels,
    device: &Device,
    queue: &Queue,
    h: &mut Head,
    owned: &mut Owned,
) -> Result<(), Error> {
    let mut list: Vec<*mut Tensor> = vec![&mut h.lm_head];
    run(k, device, queue, owned, &mut list)
}

fn one(
    k: &Kernels,
    device: &Device,
    e: &tensorfold_metal::Encoder<'_>,
    owned: &mut Owned,
    t: &mut Tensor,
) -> Result<(), Error> {
    if t.rank != 2 || t.dtype != DType::Bf16 || t.shape[1] % 64 != 0 {
        return Err(Error::TensorShape);
    }
    let buf = device.buffer_with_options(t.bytes(), options());
    owned.bytes += t.bytes();
    k.interleaved(
        e,
        &t.ref_,
        &crate::store::Ref { buf: buf.clone(), off: 0 },
        t.shape[0],
        t.shape[1],
    );
    owned.bufs.push(buf.clone());
    t.ref_ = crate::store::Ref { buf, off: 0 };
    Ok(())
}

fn run(
    k: &Kernels,
    device: &Device,
    queue: &Queue,
    owned: &mut Owned,
    tensors: &mut [*mut Tensor],
) -> Result<(), Error> {
    tensorfold_metal::pool(|| {
        let cb = CommandBuffer::from_queue(queue);
        let pass = OwnedPass::compute(cb.clone());
        let e = pass.encoder();
        for t in tensors {
            // Safety: the caller's layer owns each tensor through the walk.
            one(k, device, &e, owned, unsafe { &mut **t })?;
        }
        pass.end();
        cb.commit();
        cb.wait();
        if cb.failure().is_some() {
            eprintln!("interleave failed");
            return Err(Error::TensorShape);
        }
        Ok(())
    })
}
