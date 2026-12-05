//! Output projections lessons changed, in the shards as bf16, loaded as
//! the kernels' 4-bit codes plus the rest.
//!
//! Port of `zig/src/families/nemotron/learned.zig` (188 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_core::affine4_host as host4;
use tensorfold_core::checkpoint_metal::{Checkpoint, Tensor};
use tensorfold_core::shard_edit::Replacement;
use tensorfold_metal::{Buffer, Device};
use tensorfold_safetensors::DType;

use crate::adapters::{Sites, MAX_RANK, SCALE};
use crate::config::{Config, Kind, MAX_LAYERS};
use crate::error::Error;
use crate::state::options;
use crate::subspace;
use crate::weights::{Layer, Weights};

/// Each layer's bf16 [out, in] residual, its weight minus its codes'
/// values: the forward adds it after the projection (upstream
/// learned.zig:14 Residuals).
pub type Residuals = [Option<Buffer>; MAX_LAYERS];

/// Layer i's output projection as the checkpoint names its module: the
/// one a lesson's change sits after (upstream learned.zig:18
/// moduleName — the port returns a String).
pub fn module_name(c: &Config, i: usize) -> String {
    let leaf = match c.kinds[i] {
        Kind::Moe => "shared_experts.down_proj",
        Kind::Mamba => "out_proj",
        Kind::Attention => "o_proj",
    };
    format!("backbone.layers.{i}.mixer.{leaf}")
}

/// Layer i's output projection's input width (upstream learned.zig:28
/// inWidth).
pub fn in_width(c: &Config, i: usize) -> usize {
    match c.kinds[i] {
        Kind::Moe => c.shared_width,
        Kind::Mamba => c.inner(),
        Kind::Attention => c.heads * c.head_dim,
    }
}

/// Every layer whose output projection is bf16 gets codes, scales and
/// biases in the checkpoint, and its residual (upstream learned.zig:37
/// split — the port's failure path drops the array, the buffers free on
/// drop as upstream's free does).
pub fn split(device: &Device, ck: &mut Checkpoint, c: &Config) -> Result<Residuals, Error> {
    let mut out: Residuals = std::array::from_fn(|_| None);
    for (i, slot) in out.iter_mut().enumerate().take(c.layers) {
        let base = module_name(c, i);
        let w = ck.get(&format!("{base}.weight"))?;
        if w.dtype != DType::BF16 {
            continue;
        }
        if w.shape.len() != 2 || w.shape[0] != c.hidden || w.shape[1] != in_width(c, i) {
            return Err(Error::UnexpectedTensor);
        }
        *slot = Some(split_one(device, ck, &base, &w)?);
    }
    Ok(out)
}

fn split_one(device: &Device, ck: &mut Checkpoint, base: &str, w: &Tensor) -> Result<Buffer, Error> {
    let n: usize = w.shape.iter().product();
    let values: Vec<f32> = w.host::<u16>().iter().map(|&b| host4::f32_of(b)).collect();
    let groups = n / host4::GROUP;
    let mut codes = device.buffer_with_options(n / 2 + 4 * groups, options());
    ck.own(codes.clone(), n / 2 + 4 * groups);
    {
        let (words, scales, biases) = code_regions(&mut codes, n, groups);
        host4::quantize(&values, words, scales, biases);
    }
    let mut rest = device.buffer_with_options(n * 2, options());
    {
        let back = {
            let (words, scales, biases) = code_regions(&mut codes, n, groups);
            let mut back = vec![0.0f32; n];
            host4::dequantize(words, scales, biases, &mut back);
            back
        };
        let r = u16s_mut(&mut rest, n);
        for i in 0..n {
            r[i] = host4::bf16_of(values[i] - back[i]);
        }
    }
    let d = w.shape[0];
    let k = w.shape[1];
    ck.set(
        &format!("{base}.weight"),
        Tensor {
            buffer: codes.clone(),
            offset: 0,
            bytes: n / 2,
            dtype: DType::U32,
            shape: vec![d, k / 8],
        },
    );
    ck.set(
        &format!("{base}.scales"),
        Tensor {
            buffer: codes.clone(),
            offset: n / 2,
            bytes: 2 * groups,
            dtype: DType::BF16,
            shape: vec![d, k / 64],
        },
    );
    ck.set(
        &format!("{base}.biases"),
        Tensor {
            buffer: codes.clone(),
            offset: n / 2 + 2 * groups,
            bytes: 2 * groups,
            dtype: DType::BF16,
            shape: vec![d, k / 64],
        },
    );
    Ok(rest)
}

/// The codes buffer's three regions: the u32 words, then the scales'
/// u16s, then the biases' (upstream's pointer arithmetic at n/2).
fn code_regions(codes: &mut Buffer, n: usize, groups: usize) -> (&mut [u32], &mut [u16], &mut [u16]) {
    let bytes = codes.bytes_mut();
    let (words_b, tail) = bytes.split_at_mut(n / 2);
    let (scales_b, biases_b) = tail.split_at_mut(2 * groups);
    // SAFETY: each region's bytes, re-typed; the offsets are 4-aligned
    // (n is a multiple of 64).
    unsafe {
        (
            std::slice::from_raw_parts_mut(words_b.as_mut_ptr().cast(), n / 8),
            std::slice::from_raw_parts_mut(scales_b.as_mut_ptr().cast(), groups),
            std::slice::from_raw_parts_mut(biases_b.as_mut_ptr().cast(), groups),
        )
    }
}

/// The buffer's first n f32s, read-only (shared storage).
fn f32s(b: &Buffer, n: usize) -> &[f32] {
    // SAFETY: the slice's own bytes, read-only.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), n) }
}

/// The buffer's first n u16s (the residuals and the folds' outputs).
fn u16s(b: &Buffer, n: usize) -> &[u16] {
    // SAFETY: the slice's own bytes, read-only.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), n) }
}

fn u16s_mut(b: &mut Buffer, n: usize) -> &mut [u16] {
    // SAFETY: the slice's own bytes.
    unsafe { std::slice::from_raw_parts_mut(b.as_ptr().cast(), n) }
}

/// The u16s' bytes (upstream's sliceAsBytes).
fn u16_bytes(v: &[u16]) -> &[u8] {
    // SAFETY: the slice's own bytes, read-only.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 2) }
}

/// The residuals into their layers, the weights owning them from here
/// (upstream learned.zig:82 attach — the port's Vec grows as upstream's
/// capacity plan does).
pub fn attach(w: &mut Weights, residuals: &Residuals) {
    for (i, r) in residuals.iter().enumerate() {
        if let Some(b) = r {
            w.owned.push(b.clone());
            match &mut w.layers[i] {
                Layer::Moe(m) => m.slide = Some(b.clone()),
                Layer::Mamba(m) => m.slide = Some(b.clone()),
                Layer::Attention(a) => a.slide = Some(b.clone()),
            }
        }
    }
}

/// Layer i's residual, if its projection was loaded from bf16 (upstream
/// learned.zig:100 residual).
pub fn residual(w: &Weights, i: usize) -> Option<Buffer> {
    match &w.layers[i] {
        Layer::Moe(m) => m.slide.clone(),
        Layer::Mamba(m) => m.slide.clone(),
        Layer::Attention(a) => a.slide.clone(),
    }
}

/// One layer's output projection with the learned change folded in, as
/// bf16 for its shard (upstream learned.zig:113 Fold — the port keeps
/// the site's index and derives its views at the run).
struct Fold {
    layer: usize,
    d: usize,
    k: usize,
    tensors: [Tensor; 3], // codes, scales, biases as loaded
    rest: Option<Buffer>, // the residual a bf16 load left, if any
    ranks: usize,
    shape: Vec<usize>,
}

impl Fold {
    /// (upstream learned.zig:123 Fold.run — the port allocates through
    /// Vec, so the run is infallible)
    fn run(&self, sites: &Sites, out: &mut [u16]) {
        let site = &sites.list[self.layer];
        let n = self.d * self.k;
        let mut values = vec![0.0f32; n];
        host4::dequantize(
            self.tensors[0].host(),
            self.tensors[1].host(),
            self.tensors[2].host(),
            &mut values,
        );
        if let Some(r) = &self.rest {
            for (v, &x) in values.iter_mut().zip(u16s(r, n)) {
                *v += host4::f32_of(x);
            }
        }
        let a = f32s(&site.a, MAX_RANK * self.k);
        let b = f32s(&site.b, MAX_RANK * self.d);
        for j in 0..self.d {
            let row = &mut values[j * self.k..(j + 1) * self.k];
            for q in 0..self.ranks {
                let c = SCALE * b[q * self.d + j];
                if c != 0.0 {
                    subspace::axpy(row, c, &a[q * self.k..(q + 1) * self.k]);
                }
            }
        }
        for (o, &v) in out.iter_mut().zip(values.iter()) {
            *o = host4::bf16_of(v);
        }
    }
}

/// Every output projection the first `ranks` of the change touch,
/// folded in and written into the model's shards (upstream
/// learned.zig:145 write — the port drops the allocator and io, hands
/// each thread a contiguous run of folds where upstream hands out
/// indexes, and returns the baked bytes).
pub fn write(
    dir: &std::path::Path,
    ck: &Checkpoint,
    w: &Weights,
    c: &Config,
    sites: &Sites,
    ranks: usize,
) -> Result<usize, Error> {
    let mut folds: Vec<Fold> = Vec::new();
    let mut outs: Vec<Vec<u16>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut drops: Vec<Vec<String>> = Vec::new();
    let mut bytes = 0usize;
    for (si, site) in sites.list.iter().enumerate() {
        let b = f32s(&site.b, MAX_RANK * site.out);
        if b[..ranks * site.out].iter().all(|&v| v == 0.0) {
            continue;
        }
        let i = site.layer;
        let base = module_name(c, i);
        let tensors = [
            ck.get(&format!("{base}.weight"))?,
            ck.get(&format!("{base}.scales"))?,
            ck.get(&format!("{base}.biases"))?,
        ];
        let d = c.hidden;
        let k = in_width(c, i);
        let out = vec![0u16; d * k];
        bytes += out.len() * 2;
        folds.push(Fold {
            layer: si,
            d,
            k,
            tensors,
            rest: residual(w, i),
            ranks,
            shape: vec![d, k],
        });
        outs.push(out);
        names.push(format!("{base}.weight"));
        drops.push(vec![format!("{base}.scales"), format!("{base}.biases")]);
    }
    if folds.is_empty() {
        return Ok(0);
    }
    let chunk = folds.len().div_ceil(12).max(1);
    std::thread::scope(|s| {
        for (fc, oc) in folds.chunks_mut(chunk).zip(outs.chunks_mut(chunk)) {
            s.spawn(move || {
                for (f, out) in fc.iter().zip(oc.iter_mut()) {
                    f.run(sites, out);
                }
            });
        }
    });
    let drop_refs: Vec<Vec<&str>> = drops
        .iter()
        .map(|v| v.iter().map(String::as_str).collect())
        .collect();
    let edits: Vec<Replacement> = folds
        .iter()
        .zip(&outs)
        .zip(&names)
        .zip(&drop_refs)
        .map(|(((f, out), name), drop)| Replacement {
            name,
            dtype: DType::BF16,
            shape: &f.shape,
            bytes: u16_bytes(out),
            drop,
        })
        .collect();
    tensorfold_core::shard_edit::bake(dir, &edits)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::{in_width, module_name};

    /// The Lightning config (crate::config's pinned shape; this test's
    /// own copy).
    const LIGHTNING_CONFIG: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64,
     "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
     "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
     "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5,
     "layer_norm_epsilon": 1e-05, "eos_token_id": [2, 11], "layers_block_type": ["mamba", "moe", "attention"],
     "quantization": {"group_size": 64, "bits": 4}}"#;

    /// Each kind names its module and its projection's input width
    /// (upstream learned.zig:18 moduleName, :28 inWidth).
    #[test]
    fn the_modules_name_by_kind() {
        let mut why = crate::config::Why::default();
        let c = crate::config::parse(LIGHTNING_CONFIG.as_bytes(), &mut why)
            .expect("the Lightning config");
        let cases: [(&str, usize); 3] = [
            ("backbone.layers.0.mixer.out_proj", c.inner()),
            (
                "backbone.layers.1.mixer.shared_experts.down_proj",
                c.shared_width,
            ),
            (
                "backbone.layers.2.mixer.o_proj",
                c.heads * c.head_dim,
            ),
        ];
        for (i, (name, width)) in cases.iter().enumerate() {
            assert_eq!(&module_name(&c, i), name);
            assert_eq!(in_width(&c, i), *width);
        }
    }
}
