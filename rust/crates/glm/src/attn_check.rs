//! The prompt chunk's tensor-unit sparse attention against the row kernel
//! and an fp64 host, over dense, sparse and empty key lists.
//!
//! Port of `zig/src/families/glm/attn_check.zig` (221 lines) — both
//! upstream tests whole, live on this GPU.

#[cfg(test)]
use tensorfold_core::frags;
#[cfg(test)]
use tensorfold_metal::{CompileOptions, Gpu, Library};

#[cfg(test)]
use crate::generated;

#[cfg(test)]
const H: usize = 64;
#[cfg(test)]
const RANK: usize = 512;
/// the row kernel's list width (index_topk + kpool - 1)
#[cfg(test)]
const WIDTH: usize = 2051;
#[cfg(test)]
const CAP: usize = 3000;
#[cfg(test)]
const ROWS: usize = 5;

#[cfg(test)]
fn bf16(v: f32) -> u16 {
    let u: u32 = v.to_bits();
    ((u.wrapping_add(0x7fff + ((u >> 16) & 1))) >> 16) as u16
}

#[cfg(test)]
fn f32of(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// The tests' deterministic fills (upstream seeds `std.Random.DefaultPrng`;
/// the exact stream is not a fixture — every check recomputes from the
/// drawn values).
#[cfg(test)]
struct Rnd(u64);

#[cfg(test)]
impl Rnd {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn float(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16777216.0
    }

    fn bytes(&mut self, b: &mut [u8]) {
        for x in b.iter_mut() {
            *x = (self.next() >> 33) as u8;
        }
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn shuffle(&mut self, items: &mut [i32]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

/// A host view of a shared buffer as `u16`s.
///
/// Safety: no in-flight GPU work may write it (each check waits first).
#[cfg(test)]
unsafe fn u16s(b: &tensorfold_metal::Buffer, n: usize) -> &[u16] {
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u16>(), n) }
}

/// Upstream: attn_check.zig:22  test "sparse attention on the tensor units:
/// the row kernel's values within bf16 rounding".
#[test]
#[allow(clippy::needless_range_loop)] // upstream's loop shape
fn sparse_attention_on_the_tensor_units_row_kernel_values_within_bf16_rounding() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    let device = gpu.device();
    let row_kernel = generated::ALL.iter().find(|k| k.key == "sparse_attention").expect("the generated row kernel");
    let lib_row = Library::from_source(device, row_kernel.source, CompileOptions::mlx()).unwrap();
    let row_pipe = lib_row.pipeline(device, row_kernel.functions[0], false).unwrap();
    let nax_src = frags::source(device, include_str!("../../../kernels/metal/glm_sparse_nax.metal"));
    let lib_nax = Library::from_source(device, &nax_src, CompileOptions::mlx()).unwrap();
    let nax_pipe = lib_nax.pipeline(device, "glm_sparse_nax", false).unwrap();

    let bufs: Vec<tensorfold_metal::Buffer> = [
        ROWS * H * RANK * 2,
        CAP * RANK * 2,
        ROWS * WIDTH * 4,
        ROWS * H * RANK * 2,
        ROWS * H * RANK * 2,
    ]
    .into_iter()
    .map(|n| gpu.buffer_with_len(n))
    .collect();
    let mut rnd = Rnd(11);
    // Safety: fresh buffers, nothing in flight.
    unsafe {
        let q = std::slice::from_raw_parts_mut(bufs[0].as_ptr().cast::<u16>(), ROWS * H * RANK);
        for (i, v) in q.iter_mut().enumerate() {
            let peaked = if i / (H * RANK) == 4 { 6.0 } else { 1.0 };
            *v = bf16((rnd.float() * 4.0 - 2.0) * peaked); // row 4: peaked
        }
        let keys = std::slice::from_raw_parts_mut(bufs[1].as_ptr().cast::<u16>(), CAP * RANK);
        for v in keys.iter_mut() {
            *v = bf16(rnd.float() * 2.0 - 1.0);
        }
        let lists = std::slice::from_raw_parts_mut(bufs[2].as_ptr().cast::<i32>(), ROWS * WIDTH);
        lists.fill(-1);
        for (j, slot) in lists.iter_mut().enumerate().take(1500) {
            *slot = j as i32; // row 0: a dense row's list, then nothing
        }
        let mut perm = [0i32; CAP]; // rows 1 and 4: 2,048 distinct keys, then entries that are no key
        for (i, p) in perm.iter_mut().enumerate() {
            *p = i as i32;
        }
        rnd.shuffle(&mut perm);
        for j in 0..2048 {
            lists[WIDTH + j] = perm[j];
            lists[4 * WIDTH + j] = perm[CAP - 1 - j];
        }
        lists[WIDTH + 2048] = (CAP + 5) as i32; // past the keys written
        for j in 0..10 {
            lists[2 * WIDTH + 100 + 7 * j] = (37 * j) as i32; // row 2: ten keys among gaps; row 3: none
        }
    }

    let scale: f32 = 1.0 / 16.0;
    let pass = gpu.compute_pass();
    let enc = pass.encoder();
    enc.set_pipeline(&row_pipe);
    for (i, b) in bufs[0..3].iter().enumerate() {
        enc.set_buffer(b, 0, i);
    }
    enc.set_value(&scale, 3);
    let cap = CAP as i32;
    enc.set_value(&cap, 4);
    enc.set_buffer(&bufs[3], 0, 5);
    enc.dispatch((1024, (ROWS * H) as u64, 1), (1024, 1, 1));
    enc.set_pipeline(&nax_pipe);
    for (i, b) in bufs[0..3].iter().enumerate() {
        enc.set_buffer(b, 0, i);
    }
    enc.set_value(&scale, 3);
    let dims = [WIDTH as i32, CAP as i32, 0, 0];
    enc.set_value(&dims, 4);
    enc.set_buffer(&bufs[4], 0, 5);
    enc.dispatch_groups(((H / 16) as u64, ROWS as u64, 1), (128, 1, 1));
    pass.submit().unwrap();

    // Safety: the pass above waited.
    let (q, row_out, nax_out, keys, lists) = unsafe {
        (
            u16s(&bufs[0], ROWS * H * RANK),
            u16s(&bufs[3], ROWS * H * RANK),
            u16s(&bufs[4], ROWS * H * RANK),
            u16s(&bufs[1], CAP * RANK),
            std::slice::from_raw_parts(bufs[2].as_ptr().cast::<i32>(), ROWS * WIDTH),
        )
    };
    let mut scores = vec![0f64; WIDTH];
    let mut same: usize = 0;
    let mut worst: f64 = 0.0; // the largest difference from the row kernel's output, in bf16 steps of the larger value
    let mut outs = vec![0f64; RANK];
    for r in 0..ROWS {
        for h in 0..H {
            // the host's fp64 softmax over the valid listed keys
            let qr = &q[(r * H + h) * RANK..][..RANK];
            let mut top = f64::NEG_INFINITY;
            for (k, sc) in lists[r * WIDTH..][..WIDTH].iter().zip(scores.iter_mut()) {
                *sc = f64::NEG_INFINITY;
                if *k < 0 || *k >= CAP as i32 {
                    continue;
                }
                let key = &keys[*k as usize * RANK..][..RANK];
                let mut dot: f64 = 0.0;
                for (x, y) in qr.iter().zip(key.iter()) {
                    dot += f32of(*x) as f64 * f32of(*y) as f64;
                }
                *sc = dot * scale as f64;
                top = top.max(*sc);
            }
            let mut total: f64 = 0.0;
            for sc in scores.iter_mut() {
                *sc = if *sc == f64::NEG_INFINITY { 0.0 } else { (*sc - top).exp() };
                total += *sc;
            }
            let mut big: f64 = 0.0;
            for d in 0..RANK {
                let mut o: f64 = 0.0;
                if total > 0.0 {
                    for (k, p) in lists[r * WIDTH..][..WIDTH].iter().zip(scores.iter()) {
                        if *p != 0.0 {
                            o += p * f32of(keys[*k as usize * RANK + d]) as f64;
                        }
                    }
                }
                outs[d] = if total > 0.0 { o / total } else { 0.0 };
                big = big.max(outs[d].abs());
            }
            for d in 0..RANK {
                let i = (r * H + h) * RANK + d;
                let got: f64 = f32of(nax_out[i]) as f64;
                let theirs: f64 = f32of(row_out[i]) as f64;
                // a bf16 step of the value, but no finer than fp32 sums of the head's values can tell (2^-16 of its largest)
                let floor = big / 65536.0;
                assert!(
                    (got - outs[d]).abs() <= (outs[d].abs() / 128.0).max(floor),
                    "row {r} head {h} dim {d}"
                );
                if nax_out[i] == row_out[i] {
                    same += 1;
                } else {
                    worst = worst.max((got - theirs).abs() / ((got.abs().max(theirs.abs()) / 128.0).max(floor)));
                }
            }
        }
    }
    let share = same as f64 / (ROWS * H * RANK) as f64;
    eprintln!("sparse attention on the tensor units: {:.2}% of outputs equal the row kernel's, at most {:.2} bf16 steps apart", share * 100.0, worst);
    assert!(share > 0.99 && worst <= 2.0);
}

/// Upstream: attn_check.zig:135  test "the MLA absorb on the tensor units:
/// the row kernel's values within bf16 rounding".
#[test]
#[allow(clippy::needless_range_loop)] // upstream's loop shape
fn the_mla_absorb_on_the_tensor_units_row_kernel_values_within_bf16_rounding() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    let device = gpu.device();
    const NOPE: usize = 256;
    const LATENT: usize = 512;
    const PER_HEAD: usize = 512;
    let m = 70usize; // a partial tile
    let qs = H * NOPE + 64; // the q projection's row pitch (the nope parts first)
    let glue = Library::from_source(device, include_str!("../../../kernels/metal/glm_glue.metal"), CompileOptions::mlx()).unwrap();
    let row_pipe = glue.pipeline(device, "glm_absorb", false).unwrap();
    let nax_src = frags::source(device, include_str!("../../../kernels/metal/glm_absorb_nax.metal"));
    let lib_nax = Library::from_source(device, &nax_src, CompileOptions::mlx()).unwrap();
    let nax_pipe = lib_nax.pipeline(device, "glm_absorb_nax", false).unwrap();

    let wr = H * PER_HEAD;
    let bufs: Vec<tensorfold_metal::Buffer> = [
        wr * LATENT / 2,
        wr * (LATENT / 64) * 2,
        wr * (LATENT / 64) * 2,
        m * qs * 2,
        m * H * LATENT * 2,
        m * H * LATENT * 2,
    ]
    .into_iter()
    .map(|n| gpu.buffer_with_len(n))
    .collect();
    let mut rnd = Rnd(3);
    // Safety: fresh buffers, nothing in flight.
    unsafe {
        let wb = std::slice::from_raw_parts_mut(bufs[0].as_ptr(), wr * LATENT / 2);
        rnd.bytes(wb);
        let sc = std::slice::from_raw_parts_mut(bufs[1].as_ptr().cast::<u16>(), wr * (LATENT / 64));
        let bi = std::slice::from_raw_parts_mut(bufs[2].as_ptr().cast::<u16>(), wr * (LATENT / 64));
        for (s, b) in sc.iter_mut().zip(bi.iter_mut()) {
            *s = bf16((rnd.float() + 0.5) / 32.0);
            *b = bf16(-(rnd.float() + 0.5) * 0.25);
        }
        let qp = std::slice::from_raw_parts_mut(bufs[3].as_ptr().cast::<u16>(), m * qs);
        for v in qp.iter_mut() {
            *v = bf16(rnd.float() * 4.0 - 2.0);
        }
    }
    let pass = gpu.compute_pass();
    let enc = pass.encoder();
    enc.set_pipeline(&row_pipe);
    for (i, b) in bufs[0..5].iter().enumerate() {
        enc.set_buffer(b, 0, i);
    }
    let pitch = qs as u32;
    enc.set_value(&pitch, 5);
    let heads = 64u32; // every head
    enc.set_value(&heads, 6);
    enc.dispatch_groups((1, LATENT as u64 / 64, (m * H) as u64), (64, 1, 1));
    enc.set_pipeline(&nax_pipe);
    for (i, b) in bufs[0..4].iter().enumerate() {
        enc.set_buffer(b, 0, i);
    }
    enc.set_buffer(&bufs[5], 0, 4);
    let dims = [m as i32, qs as i32];
    enc.set_value(&dims, 5);
    enc.dispatch_groups(
        (LATENT as u64 / 64, (m as u64).div_ceil(64), H as u64),
        (128, 1, 1),
    );
    pass.submit().unwrap();

    // Safety: the pass above waited.
    let (wb, sc, bi, qp, row_out, nax_out) = unsafe {
        (
            std::slice::from_raw_parts(bufs[0].as_ptr(), wr * LATENT / 2),
            u16s(&bufs[1], wr * (LATENT / 64)),
            u16s(&bufs[2], wr * (LATENT / 64)),
            u16s(&bufs[3], m * qs),
            u16s(&bufs[4], m * H * LATENT),
            u16s(&bufs[5], m * H * LATENT),
        )
    };
    let mut same: usize = 0;
    let mut worst: f64 = 0.0;
    let mut outs = [0f64; LATENT];
    for r in 0..m {
        for h in 0..H {
            let mut big: f64 = 0.0;
            for j in 0..LATENT {
                let mut o: f64 = 0.0;
                for i in 0..NOPE {
                    let wrow = h * PER_HEAD + i;
                    let qv = (wb[wrow * (LATENT / 2) + j / 2] >> (4 * (j % 2))) & 15;
                    let g = wrow * (LATENT / 64) + j / 64;
                    // the fp32 weight, then widened
                    let w: f64 = (f32of(sc[g]) * qv as f32 + f32of(bi[g])) as f64;
                    o += w * f32of(qp[r * qs + h * NOPE + i]) as f64;
                }
                outs[j] = o;
                big = big.max(o.abs());
            }
            for j in 0..LATENT {
                let i = (r * H + h) * LATENT + j;
                let got: f64 = f32of(nax_out[i]) as f64;
                let theirs: f64 = f32of(row_out[i]) as f64;
                let floor = big / 65536.0;
                assert!((got - outs[j]).abs() <= (outs[j].abs() / 128.0).max(floor), "row {r} head {h} dim {j}");
                if nax_out[i] == row_out[i] {
                    same += 1;
                } else {
                    worst = worst.max((got - theirs).abs() / ((got.abs().max(theirs.abs()) / 128.0).max(floor)));
                }
            }
        }
    }
    let share = same as f64 / (m * H * LATENT) as f64;
    eprintln!("absorb on the tensor units: {:.2}% of outputs equal the row kernel's, at most {:.2} bf16 steps apart", share * 100.0, worst);
    assert!(share > 0.99 && worst <= 2.0);
}
