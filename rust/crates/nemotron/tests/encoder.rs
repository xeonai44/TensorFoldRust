//! The encoder wrapper's group rule and the GPU-written threadgroup gates
//! (upstream encoder.zig's Enc, live).

#![cfg(target_os = "macos")]

use tensorfold_metal::{library::{Library, CompileOptions}, Gpu, MTLResourceOptions};
use tensorfold_nemotron::encoder::{Enc, Gate};

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = 1.0f;
}
"#;

fn probe_pipeline(device: &tensorfold_metal::Device) -> tensorfold_metal::Pipeline {
    let lib = Library::from_source(device, SRC, CompileOptions::plain()).unwrap();
    // indirect: true — the gate's dispatchThreadgroups:indirectBuffer: needs
    // the pipeline's support flag (upstream's kernels all set it)
    lib.pipeline(device, "probe", true).unwrap()
}

/// The encoder wrapper's group rule: a group that does not divide its grid
/// halves until it does, and the concurrent barrier's skip flag (upstream
/// Enc's run/alongside shape, live over a real encoder).
#[test]
fn the_encoder_runs_whole_threadgroups() {
    let Some(gpu) = Gpu::open() else {
        eprintln!("no gpu; the encoder test skips");
        return;
    };
    let device = gpu.device();
    let pipe = probe_pipeline(device);
    let queue = gpu.queue();
    let cb = tensorfold_metal::sync::CommandBuffer::from_queue(&queue);
    let pass = tensorfold_metal::sync::OwnedPass::compute(cb.clone());
    let mut enc = Enc::new(pass.encoder()).concurrent();
    let out = device.buffer_with_options(1024, MTLResourceOptions::StorageModeShared);
    // a grid whose groups do not divide: 100 threads at 32 a group
    // dispatches as 4 whole threadgroups of 25 (upstream's halving walk)
    enc.pipe(&pipe);
    enc.buf(&out, 0, 0);
    enc.run([100, 1, 1], [32, 1, 1]);
    enc.alongside();
    enc.pipe(&pipe);
    enc.buf(&out, 0, 0);
    enc.run([100, 1, 1], [32, 1, 1]);
    pass.end();
    cb.commit();
    cb.wait();
    assert!(cb.failure().is_none());
    assert_eq!(2, enc.dispatches());
    // both dispatches wrote the same 100 positions (the second is the
    // alongside one)
    let one = 1.0f32.to_bits().to_le_bytes();
    let ones = out.bytes().chunks_exact(4).filter(|b| *b == one).count();
    assert_eq!(100, ones);
}

/// The gate's indirect dispatch rides `live`'s counts (upstream Gate's
/// recording form, live: the template lands, the buffer's counts drive the
/// dispatch).
#[test]
fn the_gate_runs_indirect() {
    eprintln!("gate test: start");
    let Some(gpu) = Gpu::open() else {
        eprintln!("no gpu; the gate test skips");
        return;
    };
    eprintln!("gate test: gpu opened");
    let device = gpu.device();
    eprintln!("gate test: device ready");
    let lib = Library::from_source(device, SRC, CompileOptions::plain()).unwrap();
    eprintln!("gate test: lib compiled");
    let pipe = lib.pipeline(device, "probe", true).unwrap();

    let shared = MTLResourceOptions::StorageModeShared;
    let mut live = device.buffer_with_options(16, shared);
    // 2 threadgroups of 32: the level's counts (u32 triples a dispatch)
    for (i, v) in [2u32, 1, 1].into_iter().enumerate() {
        live.bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let out = device.buffer_with_options(4096, shared);
    let queue = gpu.queue();
    let cb = tensorfold_metal::sync::CommandBuffer::from_queue(&queue);
    let pass = tensorfold_metal::sync::OwnedPass::compute(cb.clone());
    let mut tmpl = [0u32; 3];
    eprintln!("gate test: gate next");
    let gate = Gate {
        live: &live,
        base: 0,
        tmpl: Some(&mut tmpl),
        at: 0,
    };
    eprintln!("gate test: enc next");
    let mut enc = Enc::new(pass.encoder()).with_gate(gate);
    eprintln!("gate test: pipe next");
    enc.pipe(&pipe);
    eprintln!("gate test: buf next");
    enc.buf(&out, 0, 0);
    eprintln!("gate test: run next");
    enc.run([64, 1, 1], [32, 1, 1]); // live says 2 groups of 32
    pass.end();
    cb.commit();
    cb.wait();
    assert!(cb.failure().is_none());
    assert_eq!([2u32, 1, 1], tmpl);
    // the kernel ran twice (2 groups x 32 threads), the probe's writes landed
    let one = 1.0f32.to_bits().to_le_bytes();
    let ones = out.bytes().chunks_exact(4).filter(|b| *b == one).count();
    assert_eq!(64, ones);
}
