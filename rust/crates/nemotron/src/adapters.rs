//! Each layer's learned change, a block of ranks a lesson: inputs fixed
//! away from what must stay, outputs learned.
//!
//! Port of `zig/src/families/nemotron/adapters.zig` (233 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device};

use crate::config::{Config, Kind};
use crate::error::Error;
use crate::prefill_launch::At;
use crate::state::options;
use crate::subspace;
use crate::train_ops::Ops;
use crate::weights::{Adapter, Weights};

/// Ranks a lesson adds at each layer (upstream adapters.zig:14 block).
pub const BLOCK: usize = 16;

/// A hundred and twenty-eight lessons' blocks, each layer's buffers grown
/// to it as lessons come (upstream adapters.zig:18 max_rank, which is
/// `living/learn_shape.zig:4` now).
pub const MAX_RANK: usize = 2048;

pub const MAX_BLOCKS: usize = MAX_RANK / BLOCK;

/// (upstream adapters.zig:17 scale)
pub const SCALE: f32 = 10.0;

/// Directions sketched from the inputs a new block must leave alone
/// (upstream adapters.zig:18 avoid_dims).
pub const AVOID_DIMS: usize = 192;

/// Directions sketched from the fact's inputs, which a new block's are
/// chosen among (upstream adapters.zig:19 candidates).
pub const CANDIDATES: usize = 64;

/// Adam's settings for a block's outputs (its gate keeps them off what
/// must stay): rate, moments' decays, epsilon (upstream adapters.zig:22
/// hyper).
pub const HYPER: [f32; 4] = [3e-4, 0.9, 0.999, 1e-8];

/// Steps a learning rate holds before it halves (upstream learn_shape.zig:25
/// settle).
pub const SETTLE: u64 = 60;

/// Adam's settings at a step: the rate halves every `SETTLE` steps, three
/// times at most (upstream learn_shape.zig:17 hyperAt).
pub fn hyper_at(step: u64) -> [f32; 4] {
    let mut h = HYPER;
    h[0] /= (1u32 << (step / SETTLE).min(3)) as f32;
    h
}

/// Each new input direction's length, as MLX's LoRA draws its down
/// factor's columns (uniform within 1 / sqrt(in)) (upstream
/// adapters.zig:25 a_norm).
const A_NORM: f32 = 0.577;

/// A block's directions' squared length: a row's cosine with one is
/// (x . a) / sqrt(unit |x|^2) (upstream adapters.zig:28 unit).
pub const UNIT: f32 = A_NORM * A_NORM;

/// A block's gate before its lesson sets one: above any cosine, so the
/// block stays shut (upstream adapters.zig:31 shut).
pub const SHUT: f32 = 2.0;

/// The buffer's first n f32s (the sites' host-side fills; shared
/// storage, the sites' own writes between command buffers).
fn f32s(b: &mut Buffer, n: usize) -> &mut [f32] {
    unsafe { std::slice::from_raw_parts_mut(b.as_ptr().cast(), n) }
}

/// One layer's change: y += scale (x a^T) b after its output
/// projection; a [max_rank, in], b [max_rank, out], f32 (upstream
/// adapters.zig:34 Site).
pub struct Site {
    pub layer: usize,
    pub in_: usize,
    pub out: usize,
    /// every block's input directions, fixed when its lesson begins
    pub a: Buffer,
    /// every block's outputs; only the open block's still learn
    pub b: Buffer,
    /// `[max_blocks]`: each block's gate, the share of a row's input it
    /// needs to act on that row
    pub tau: Buffer,
    /// [block, out]: the open block's gradient
    pub gb: Buffer,
    /// [block, out]: its Adam moments
    pub mb: Buffer,
    pub vb: Buffer,
    /// [3, block, out]: the open block's b and moments as its round began
    pub kept: Buffer,
    /// [avoid_dims, in]: a sketch of the inputs the next block must
    /// leave alone
    pub avoid: Buffer,
    /// [candidates, in]: a sketch of the fact's inputs, then the
    /// candidate directions it frames
    pub seek: Buffer,
}

impl Site {
    /// (upstream adapters.zig:48 adapter)
    pub fn adapter(&self, sites: &Sites) -> Adapter {
        Adapter {
            a: self.a.clone(),
            b: self.b.clone(),
            tau: self.tau.clone(),
            xa: sites.xa.clone(),
            xn: sites.xn.clone(),
            gates: sites.gates.clone(),
            in_: self.in_,
            out: self.out,
            rank: sites.rank,
            scale: SCALE,
            unit: UNIT,
        }
    }

    /// Block k's gate (upstream adapters.zig:53 gate) — a live f32 in
    /// the tau buffer's shared storage, as upstream's returned pointer.
    ///
    /// # Safety
    ///
    /// The caller writes it between command buffers, the sites' gate's
    /// only writer.
    pub fn gate(&self, k: usize) -> *mut f32 {
        unsafe { self.tau.as_ptr().cast::<f32>().add(k) }
    }
}

/// The sites (upstream adapters.zig:58 Sites).
pub struct Sites {
    pub list: Vec<Site>,
    /// [rows, max_rank]: the forward's scratch, used by one site at a time
    pub xa: Buffer,
    /// `[rows]`: each row's squared input length, the same way
    pub xn: Buffer,
    /// [rows, max_blocks]: which blocks are open on each row, the same way
    pub gates: Buffer,
    /// ranks in use, the open block last
    pub rank: usize,
    /// the open block's Adam steps
    pub steps: u64,
    pub kept_steps: u64,
}

impl Sites {
    /// Room for every block at every layer, none in use: the forward is
    /// unchanged until a block opens (upstream adapters.zig:69 init —
    /// the port owns the sites through a Vec).
    pub fn init(device: &Device, c: &Config, rows: usize) -> Sites {
        let mut list = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let in_w = match c.kinds[i] {
                Kind::Moe => c.shared_width,
                Kind::Mamba => c.inner(),
                Kind::Attention => c.heads * c.head_dim,
            };
            let out = c.hidden;
            let mut s = Site {
                layer: i,
                in_: in_w,
                out,
                a: device.buffer_with_options(MAX_RANK * in_w * 4, options()),
                b: device.buffer_with_options(MAX_RANK * out * 4, options()),
                tau: device.buffer_with_options(MAX_BLOCKS * 4, options()),
                gb: device.buffer_with_options(BLOCK * out * 4, options()),
                mb: device.buffer_with_options(BLOCK * out * 4, options()),
                vb: device.buffer_with_options(BLOCK * out * 4, options()),
                kept: device.buffer_with_options(3 * BLOCK * out * 4, options()),
                avoid: device.buffer_with_options(AVOID_DIMS * in_w * 4, options()),
                seek: device.buffer_with_options(CANDIDATES * in_w * 4, options()),
            };
            for (buf, n) in [
                (&mut s.a, MAX_RANK * in_w),
                (&mut s.b, MAX_RANK * out),
                (&mut s.tau, MAX_BLOCKS),
                (&mut s.gb, BLOCK * out),
                (&mut s.mb, BLOCK * out),
                (&mut s.vb, BLOCK * out),
                (&mut s.kept, 3 * BLOCK * out),
                (&mut s.avoid, AVOID_DIMS * in_w),
                (&mut s.seek, CANDIDATES * in_w),
            ] {
                f32s(buf, n).fill(0.0);
            }
            list.push(s);
        }
        Sites {
            list,
            xa: device.buffer_with_options(rows * MAX_RANK * 4, options()),
            xn: device.buffer_with_options(rows * 4, options()),
            gates: device.buffer_with_options(rows * MAX_BLOCKS * 4, options()),
            rank: 0,
            steps: 0,
            kept_steps: 0,
        }
    }

    /// Every layer's forward applies the blocks in use from here on
    /// (none: no change at all) (upstream adapters.zig:114 attach).
    pub fn attach(&self, w: &mut Weights, on: bool) {
        for site in &self.list {
            let ad = if on && self.rank > 0 {
                Some(site.adapter(self))
            } else {
                None
            };
            match &mut w.layers[site.layer] {
                crate::weights::Layer::Moe(m) => m.adapter = ad,
                crate::weights::Layer::Mamba(m) => m.adapter = ad,
                crate::weights::Layer::Attention(a) => a.adapter = ad,
            }
        }
    }

    /// The first rank of the open block (upstream adapters.zig:126
    /// first).
    pub fn first(&self) -> usize {
        self.rank - BLOCK
    }

    /// Every layer's candidate directions: the fact's sketch with what
    /// must stay taken out, made orthonormal (upstream adapters.zig:131
    /// frame). The port partitions the sites in contiguous runs where
    /// upstream strides them — each site's walk is its own, so the
    /// result is the same.
    pub fn frame(&mut self) {
        let n = 16.min(self.list.len()).max(1);
        std::thread::scope(|scope| {
            for chunk in self.list.chunks_mut(n) {
                scope.spawn(move || {
                    for site in chunk.iter_mut() {
                        frame_site(site);
                    }
                });
            }
        });
    }

    /// A new block at every layer, shut, its directions `choice`
    /// [layers, block, candidates] of the candidates; b zero (upstream
    /// adapters.zig:139 open).
    pub fn open(&mut self, choice: &[f32]) -> Result<(), Error> {
        if self.rank + BLOCK > MAX_RANK {
            return Err(Error::LearnedChangeFull);
        }
        let at = self.rank;
        for (l, site) in self.list.iter_mut().enumerate() {
            {
                let a = &mut f32s(&mut site.a, MAX_RANK * site.in_)
                    [at * site.in_..at * site.in_ + BLOCK * site.in_];
                let f = f32s(&mut site.seek, CANDIDATES * site.in_);
                a.fill(0.0);
                for q in 0..BLOCK {
                    for j in 0..CANDIDATES {
                        subspace::axpy(
                            &mut a[q * site.in_..(q + 1) * site.in_],
                            A_NORM * choice[(l * BLOCK + q) * CANDIDATES + j],
                            &f[j * site.in_..(j + 1) * site.in_],
                        );
                    }
                }
            }
            unsafe { *site.gate(at / BLOCK) = SHUT };
            f32s(&mut site.b, MAX_RANK * site.out)
                [at * site.out..at * site.out + BLOCK * site.out]
                .fill(0.0);
            for (buf, n) in [
                (&mut site.gb, BLOCK * site.out),
                (&mut site.mb, BLOCK * site.out),
                (&mut site.vb, BLOCK * site.out),
            ] {
                f32s(buf, n).fill(0.0);
            }
        }
        self.rank += BLOCK;
        self.steps = 0;
        Ok(())
    }

    /// The open block's directions rebuilt from `choice` and its gate
    /// open on every row: a plain change of the weights (upstream
    /// adapters.zig:158 plain).
    pub fn plain(&mut self, choice: &[f32]) {
        let at = self.first();
        for (l, site) in self.list.iter_mut().enumerate() {
            // upstream reads the gate first, then rebuilds, then opens it
            if unsafe { *site.gate(at / BLOCK) } >= SHUT {
                continue;
            }
            {
                let a = &mut f32s(&mut site.a, MAX_RANK * site.in_)
                    [at * site.in_..at * site.in_ + BLOCK * site.in_];
                let f = f32s(&mut site.seek, CANDIDATES * site.in_);
                a.fill(0.0);
                for q in 0..BLOCK {
                    for j in 0..CANDIDATES {
                        subspace::axpy(
                            &mut a[q * site.in_..(q + 1) * site.in_],
                            A_NORM * choice[(l * BLOCK + q) * CANDIDATES + j],
                            &f[j * site.in_..(j + 1) * site.in_],
                        );
                    }
                }
            }
            unsafe { *site.gate(at / BLOCK) = -f32::INFINITY };
        }
    }

    /// The open block taken back out, its lesson having left nothing in
    /// it (upstream adapters.zig:174 close).
    pub fn close(&mut self) {
        self.rank -= BLOCK;
        for site in &mut self.list {
            f32s(&mut site.b, MAX_RANK * site.out)
                [self.rank * site.out..self.rank * site.out + BLOCK * site.out]
                .fill(0.0);
        }
    }

    /// One Adam step on the open block's outputs (after a step's
    /// gradients are in); the gradients are cleared (upstream
    /// adapters.zig:180 adam).
    pub fn adam(&mut self, o: &mut Ops) {
        self.steps += 1;
        let t = self.steps as f32;
        let corr = [
            1.0 / (1.0 - HYPER[1].powf(t)),
            1.0 / (1.0 - HYPER[2].powf(t)),
        ];
        for site in &self.list {
            o.adam(
                &At::of(site.b.clone()).plus(self.first() * site.out * 4),
                &site.gb,
                &site.mb,
                &site.vb,
                BLOCK * site.out,
                HYPER,
                corr,
            );
        }
    }

    /// The open block's outputs and moments as they are now, for
    /// `restore` (read after every command buffer landed) (upstream
    /// adapters.zig:188 keep).
    pub fn keep(&mut self) {
        self.kept_steps = self.steps;
        let first = self.first();
        for site in &mut self.list {
            let n = BLOCK * site.out;
            f32s(&mut site.kept, 3 * n)[0..n].copy_from_slice(
                &f32s(&mut site.b, MAX_RANK * site.out)[first * site.out..first * site.out + n],
            );
            f32s(&mut site.kept, 3 * n)[n..2 * n]
                .copy_from_slice(f32s(&mut site.mb, n));
            f32s(&mut site.kept, 3 * n)[2 * n..3 * n].copy_from_slice(f32s(&mut site.vb, n));
        }
    }

    /// Back to what `keep` saw, gradients cleared (upstream
    /// adapters.zig:200 restore).
    pub fn restore(&mut self) {
        self.steps = self.kept_steps;
        let first = self.first();
        for site in &mut self.list {
            let n = BLOCK * site.out;
            let k = f32s(&mut site.kept, 3 * n);
            let (kb, krest) = k.split_at(n);
            let (km, kv) = krest.split_at(n);
            f32s(&mut site.b, MAX_RANK * site.out)[first * site.out..first * site.out + n]
                .copy_from_slice(kb);
            f32s(&mut site.mb, n).copy_from_slice(km);
            f32s(&mut site.vb, n).copy_from_slice(kv);
            f32s(&mut site.gb, n).fill(0.0);
        }
    }

    /// Gradients and both sketches back to zero, before a lesson's
    /// inputs are sketched (upstream adapters.zig:213 clear).
    pub fn clear(&mut self) {
        for site in &mut self.list {
            f32s(&mut site.gb, BLOCK * site.out).fill(0.0);
            f32s(&mut site.avoid, AVOID_DIMS * site.in_).fill(0.0);
            f32s(&mut site.seek, CANDIDATES * site.in_).fill(0.0);
        }
    }
}

/// One site's candidate directions: its sketches made orthonormal, the
/// avoid set taken out of the seek set (upstream adapters.zig:223
/// frameShare — the port walks a site at a time).
fn frame_site(site: &mut Site) {
    let in_w = site.in_;
    let avoid = f32s(&mut site.avoid, AVOID_DIMS * in_w);
    subspace::orthonormal(avoid, AVOID_DIMS, in_w);
    let seek = f32s(&mut site.seek, CANDIDATES * in_w);
    let avoid = f32s(&mut site.avoid, AVOID_DIMS * in_w);
    subspace::remove(seek, CANDIDATES, avoid, AVOID_DIMS, in_w);
    let seek = f32s(&mut site.seek, CANDIDATES * in_w);
    subspace::orthonormal(seek, CANDIDATES, in_w);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_learning_rate_halves_every_settle_steps_three_times_at_most() {
        // upstream learn_shape.zig:17's rule
        assert_eq!(hyper_at(0), HYPER);
        assert_eq!(hyper_at(SETTLE - 1), HYPER);
        assert_eq!(hyper_at(SETTLE)[0], HYPER[0] / 2.0);
        assert_eq!(hyper_at(3 * SETTLE)[0], HYPER[0] / 8.0);
        assert_eq!(hyper_at(100 * SETTLE)[0], HYPER[0] / 8.0);
        // the other settings hold
        assert_eq!(&hyper_at(200)[1..], &HYPER[1..]);
    }

    use super::{Sites, BLOCK, MAX_RANK, SCALE, SHUT};

    /// The Lightning config (crate::config's pinned shape; this test's
    /// own copy).
    const LIGHTNING_CONFIG: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64,
     "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
     "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
     "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5,
     "layer_norm_epsilon": 1e-05, "eos_token_id": [2, 11], "layers_block_type": ["mamba", "moe", "attention"],
     "quantization": {"group_size": 64, "bits": 4}}"#;

    /// The sites open a shut block at every layer, frame its
    /// directions, rebuild a lowered one plain, and refuse past the
    /// ranks (upstream adapters.zig:139 open, 131 frame, 158 plain,
    /// 174 close, 140 LearnedChangeFull).
    #[test]
    fn the_sites_open_frame_plain_and_close_a_block() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the sites test skips");
            return;
        };
        let mut why = crate::config::Why::default();
        let c = crate::config::parse(LIGHTNING_CONFIG.as_bytes(), &mut why)
            .expect("the Lightning config");
        let mut sites = Sites::init(gpu.device(), &c, 8);
        assert_eq!(sites.rank, 0);

        // a block at every layer, its gate shut
        let choice = vec![0.5f32; c.layers * BLOCK * super::CANDIDATES];
        sites.open(&choice).expect("the first block opens");
        assert_eq!(sites.rank, BLOCK);
        for site in &sites.list {
            assert_eq!(unsafe { *site.gate(0) }, SHUT);
        }

        // the trainer sketches both sets first; the port fills them with
        // a varied deterministic shape (upstream seeds its PRNG)
        for site in &mut sites.list {
            for (i, v) in super::f32s(&mut site.avoid, super::AVOID_DIMS * site.in_)
                .iter_mut()
                .enumerate()
            {
                *v = (i as f32 * 0.1).sin() * 0.5;
            }
            for (i, v) in super::f32s(&mut site.seek, super::CANDIDATES * site.in_)
                .iter_mut()
                .enumerate()
            {
                *v = (i as f32 * 0.13 + 1.0).cos() * 0.5;
            }
        }
        sites.frame();
        // framed: the first avoid row is unit, the first seek row too
        for site in &mut sites.list {
            let avoid = super::f32s(&mut site.avoid, super::AVOID_DIMS * site.in_);
            let n0: f32 = avoid[..site.in_].iter().map(|v| v * v).sum();
            assert!((n0 - 1.0).abs() < 1e-4);
            let seek = super::f32s(&mut site.seek, super::CANDIDATES * site.in_);
            let s0: f32 = seek[..site.in_].iter().map(|v| v * v).sum();
            assert!((s0 - 1.0).abs() < 1e-4);
        }

        // a lowered gate rebuilds plain and opens to -inf
        for site in &sites.list {
            unsafe { *site.gate(0) = 0.5 };
        }
        sites.plain(&choice);
        for site in &sites.list {
            assert!(unsafe { *site.gate(0) } == -f32::INFINITY);
        }

        // close takes the block back out
        sites.close();
        assert_eq!(sites.rank, 0);

        // past every rank, open refuses
        for _ in 0..MAX_RANK / BLOCK {
            sites.open(&choice).expect("each block to the cap opens");
        }
        assert_eq!(sites.rank, MAX_RANK);
        assert!(matches!(
            sites.open(&choice),
            Err(crate::error::Error::LearnedChangeFull)
        ));
        let _ = SCALE;
    }
}
