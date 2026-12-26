//! Llama's checkpoint layout on the host: the projections as stored (bf16
//! `[n, k]` or an int4 triple, or TFQ5), their shape and alignment checks, and
//! the per-layer plan.
//!
//! Port of the host layout/planning half of `zig/src/families/llama/weights.zig`
//! (253 lines). The Metal buffers, checkpoint mmap and device reads stay
//! device-bound gaps.

use crate::config::{self, Config};
use crate::weights::DType::*;

/// Why the checkpoint layout refused (weights.zig:59,68).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnexpectedLlamaTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedLlamaTensor => "UnexpectedLlamaTensor",
        })
    }
}

impl std::error::Error for Error {}

/// A tensor's wire type (the host fields of `ck.DType`, weights.zig:58).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    I32,
}

impl DType {
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            DType::Bf16 => 2,
            DType::I32 => 4,
        }
    }
}

/// The host metadata of one checkpoint tensor (weights.zig:58 `ck.Tensor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub rank: usize,
    pub shape: [usize; 8],
    pub offset: usize,
    pub bytes: usize,
    /// The first host i32 values for the shape tensor, when read
    /// (`weight_shape.host(i32)`).
    pub host_i32: Vec<i32>,
}

impl TensorInfo {
    /// A tensor with `shape` at `offset`, its byte extent derived from
    /// `dtype` (weights.zig's ck.Tensor shape).
    #[must_use]
    pub fn new(dtype: DType, shape: &[usize], offset: usize) -> TensorInfo {
        let mut s = [0usize; 8];
        for (i, d) in shape.iter().enumerate() {
            s[i] = *d;
        }
        let count: usize = shape.iter().product();
        TensorInfo {
            dtype,
            rank: shape.len(),
            shape: s,
            offset,
            bytes: count * dtype.size(),
            host_i32: Vec::new(),
        }
    }

    /// A tensor with explicit `bytes` and host i32 values (a malformed header
    /// or the int4 weight_shape read).
    #[must_use]
    pub fn with_bytes(mut self, bytes: usize) -> TensorInfo {
        self.bytes = bytes;
        self
    }

    #[must_use]
    pub fn with_host_i32(mut self, values: &[i32]) -> TensorInfo {
        self.host_i32 = values.to_vec();
        self
    }
}

/// The checkpoint view `load` reads (upstream `*const ck.Checkpoint`);
/// `None` is a missing tensor.
pub trait Checkpoint {
    fn get(&self, name: &str) -> Option<TensorInfo>;
}

fn required(c: &impl Checkpoint, name: &str) -> Result<TensorInfo, Error> {
    c.get(name).ok_or(Error::MissingTensor)
}

/// `t` is bf16 with exactly `dims`, its bytes those dims' extent
/// (weights.zig:59 `require`).
///
/// # Errors
/// [`Error::UnexpectedLlamaTensor`] for a dtype, rank, shape or byte extent
/// mismatch.
pub fn require(t: &TensorInfo, dims: &[usize]) -> Result<(), Error> {
    if t.dtype != DType::Bf16 || t.rank != dims.len() || t.rank > 8 {
        return Err(Error::UnexpectedLlamaTensor);
    }
    if t.shape[..t.rank] != *dims {
        return Err(Error::UnexpectedLlamaTensor);
    }
    let mut bytes = 2usize;
    for d in dims {
        bytes = bytes
            .checked_mul(*d)
            .ok_or(Error::UnexpectedLlamaTensor)?;
    }
    if t.bytes != bytes {
        return Err(Error::UnexpectedLlamaTensor);
    }
    Ok(())
}

/// `t` is `dtype` with exactly `dims`, its bytes those dims' extent, 4-byte
/// aligned (weights.zig:68 `requireAs`).
///
/// # Errors
/// [`Error::UnexpectedLlamaTensor`] for a dtype, rank, shape, byte extent or
/// alignment mismatch.
pub fn require_as(t: &TensorInfo, dtype: DType, dims: &[usize]) -> Result<(), Error> {
    if t.dtype != dtype || t.rank != dims.len() || t.rank > 8 || t.offset % 4 != 0 {
        return Err(Error::UnexpectedLlamaTensor);
    }
    if t.shape[..t.rank] != *dims {
        return Err(Error::UnexpectedLlamaTensor);
    }
    let mut bytes = dtype.size();
    for d in dims {
        bytes = bytes
            .checked_mul(*d)
            .ok_or(Error::UnexpectedLlamaTensor)?;
    }
    if t.bytes != bytes {
        return Err(Error::UnexpectedLlamaTensor);
    }
    Ok(())
}

/// A bf16 `[n, k]` matrix in place, an int4 triple, or a TFQ5 weight
/// (weights.zig:12 `Dense`). The Metal buffer itself stays device-bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dense {
    pub off: usize,
    pub n: usize,
    pub k: usize,
    pub int4: Option<Int4>,
    pub tfq5: Option<Tfq5Weight>,
}

/// compressed-tensors' int4 `[n, k]`: codes at `Dense.off`, scales and zero
/// points as read (weights.zig:22 `Int4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Int4 {
    pub scales: TensorInfo,
    pub zeros: TensorInfo,
}

/// A TFQ5 projection's host shape (upstream `tfq5_metal.Weight`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tfq5Weight {
    pub n: usize,
    pub k: usize,
}

/// A stored TFQ5 shard store's projection lookup (upstream
/// `Tfq5MetalStore.get`).
pub trait Tfq5Store {
    fn get(&self, key: &str) -> Option<Tfq5Weight>;
}

/// Attention's projections and optional norms/biases (weights.zig:29
/// `Attention`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attention {
    pub q: Dense,
    pub k: Dense,
    pub v: Dense,
    pub o: Dense,
    pub q_norm: Option<TensorInfo>,
    pub k_norm: Option<TensorInfo>,
    pub q_bias: Option<TensorInfo>,
    pub k_bias: Option<TensorInfo>,
    pub v_bias: Option<TensorInfo>,
}

/// The SwiGLU MLP (weights.zig:40 `Mlp`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mlp {
    pub gate: Dense,
    pub up: Dense,
    pub down: Dense,
}

/// One decoded layer (weights.zig:41 `Layer`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub input_norm: TensorInfo,
    pub post_norm: TensorInfo,
    pub attn: Attention,
    pub mlp: Mlp,
}

/// The whole checkpoint plan (weights.zig:43 `Weights`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub embed: Dense,
    pub head: Dense,
    pub norm: TensorInfo,
    pub layers: Vec<Layer>,
}

fn name(a: &str, b: &str) -> String {
    format!("{a}{b}")
}

/// The pack-quantized triple of `prefix ++ suffix` (`"q_proj"`, ...) in
/// place, its `weight_shape` `[n, k]` (weights.zig:77 `int4`).
///
/// # Errors
/// [`Error::MissingTensor`] for an absent part, or
/// [`Error::UnexpectedLlamaTensor`] for a shape/alignment/`weight_shape`
/// mismatch.
pub fn int4(
    c: &impl Checkpoint,
    prefix: &str,
    suffix: &str,
    n: usize,
    k: usize,
) -> Result<Dense, Error> {
    let g = config::INT4_GROUP as usize;
    if n % 8 != 0 || k % 256 != 0 {
        return Err(Error::UnexpectedLlamaTensor);
    }
    let parts: [(&str, DType, Vec<usize>); 4] = [
        (".weight_packed", I32, vec![n, k / 8]),
        (".weight_scale", Bf16, vec![n, k / g]),
        (".weight_zero_point", I32, vec![n / 8, k / g]),
        (".weight_shape", I32, vec![2]),
    ];
    let mut got: Vec<TensorInfo> = Vec::with_capacity(4);
    for (suffix_part, dtype, dims) in &parts {
        let full = format!("{prefix}{suffix}{suffix_part}");
        let t = required(c, &full)?;
        require_as(&t, *dtype, dims)?;
        got.push(t);
    }
    let shape = &got[3];
    if shape.host_i32.len() < 2
        || shape.host_i32[0] != n as i32
        || shape.host_i32[1] != k as i32
    {
        return Err(Error::UnexpectedLlamaTensor);
    }
    Ok(Dense {
        off: got[0].offset,
        n,
        k,
        int4: Some(Int4 {
            scales: got[1].clone(),
            zeros: got[2].clone(),
        }),
        tfq5: None,
    })
}

/// A bf16 `[hidden]` norm in place (weights.zig:105 `norm`).
///
/// # Errors
/// [`Error::MissingTensor`] when absent, or [`Error::UnexpectedLlamaTensor`]
/// for another shape/type.
pub fn norm(
    c: &impl Checkpoint,
    hidden: usize,
    prefix: &str,
    suffix: &str,
) -> Result<TensorInfo, Error> {
    let n = name(prefix, suffix);
    let t = required(c, &n)?;
    require(&t, &[hidden])?;
    Ok(t)
}

/// The release's bf16 `[n, k]` matrix in place: k whole 256s for the GEMM's
/// steps, 8-byte aligned for the row kernel (weights.zig:117 `dense`).
///
/// # Errors
/// [`Error::MissingTensor`] when absent, or [`Error::UnexpectedLlamaTensor`]
/// for a shape/alignment refusal.
pub fn dense(
    c: &impl Checkpoint,
    prefix: &str,
    suffix: &str,
    n: usize,
    k: usize,
) -> Result<Dense, Error> {
    let full = name(prefix, suffix);
    let w = required(c, &full)?;
    require(&w, &[n, k])?;
    if k % 256 != 0 || w.offset % 8 != 0 {
        return Err(Error::UnexpectedLlamaTensor);
    }
    Ok(Dense {
        off: w.offset,
        n,
        k,
        int4: None,
        tfq5: None,
    })
}

/// A layer's projection as the config's weights store it (weights.zig:130
/// `Proj.get`).
fn proj_get(
    c: &impl Checkpoint,
    weights: config::Weights,
    prefix: &str,
    suffix: &str,
    n: usize,
    k: usize,
) -> Result<Dense, Error> {
    match weights {
        config::Weights::Bf16 | config::Weights::Tfq5 => {
            dense(c, prefix, &name(suffix, ".weight"), n, k)
        }
        config::Weights::Int4G32 => int4(c, prefix, suffix, n, k),
    }
}

fn tfq5_or_dense(
    c: &impl Checkpoint,
    store: &impl Tfq5Store,
    prefix: &str,
    suffix: &str,
    n: usize,
    k: usize,
) -> Result<Dense, Error> {
    let key = name(prefix, suffix);
    if let Some(w5) = store.get(&key) {
        if w5.n != n || w5.k != k {
            return Err(Error::UnexpectedLlamaTensor);
        }
        return Ok(Dense {
            off: 0,
            n,
            k,
            int4: None,
            tfq5: Some(w5),
        });
    }
    dense(c, prefix, &name(suffix, ".weight"), n, k)
}

fn opt_bias(
    c: &impl Checkpoint,
    width: usize,
    prefix: &str,
    suffix: &str,
    required: bool,
) -> Result<Option<TensorInfo>, Error> {
    let full = name(prefix, suffix);
    let Some(t) = c.get(&full) else {
        if !required {
            return Ok(None);
        }
        return Err(Error::MissingTensor);
    };
    require(&t, &[width])?;
    Ok(Some(t))
}

/// Loads a TFQ5 dense Llama/Qwen2 checkpoint: `.tffp5` projections (uniform
/// or mixed-rowblk) + BF16 residuals (weights.zig:166 `loadTfq5`).
///
/// # Errors
/// A missing or malformed tensor.
pub fn load_tfq5(
    c: &impl Checkpoint,
    store: &impl Tfq5Store,
    f: &Config,
) -> Result<Weights, Error> {
    let h = f.hidden;
    let embed = dense(c, "model.", "embed_tokens.weight", f.vocab, h)?;
    let head: Dense = {
        if let Some(w5) = store.get("lm_head") {
            if w5.n == f.vocab && w5.k == h {
                Dense {
                    off: 0,
                    n: f.vocab,
                    k: h,
                    int4: None,
                    tfq5: Some(w5),
                }
            } else if f.tie_word_embeddings {
                if c.get("lm_head.weight").is_some() {
                    dense(c, "", "lm_head.weight", f.vocab, h)?
                } else {
                    embed.clone()
                }
            } else {
                dense(c, "", "lm_head.weight", f.vocab, h)?
            }
        } else if f.tie_word_embeddings {
            if c.get("lm_head.weight").is_some() {
                dense(c, "", "lm_head.weight", f.vocab, h)?
            } else {
                embed.clone()
            }
        } else {
            dense(c, "", "lm_head.weight", f.vocab, h)?
        }
    };
    let mut layers = Vec::with_capacity(f.layers);
    for i in 0..f.layers {
        let p = format!("model.layers.{i}.");
        let a = name(&p, "self_attn.");
        let m = name(&p, "mlp.");
        let qb = opt_bias(c, f.query_width(), &a, "q_proj.bias", f.attention_bias)?;
        let kb = opt_bias(c, f.kv_width(), &a, "k_proj.bias", qb.is_some())?;
        let vb = opt_bias(c, f.kv_width(), &a, "v_proj.bias", qb.is_some())?;
        layers.push(Layer {
            input_norm: norm(c, h, &p, "input_layernorm.weight")?,
            post_norm: norm(c, h, &p, "post_attention_layernorm.weight")?,
            attn: Attention {
                q: tfq5_or_dense(c, store, &a, "q_proj", f.query_width(), h)?,
                k: tfq5_or_dense(c, store, &a, "k_proj", f.kv_width(), h)?,
                v: tfq5_or_dense(c, store, &a, "v_proj", f.kv_width(), h)?,
                o: tfq5_or_dense(c, store, &a, "o_proj", h, f.query_width())?,
                q_norm: None,
                k_norm: None,
                q_bias: qb,
                k_bias: kb,
                v_bias: vb,
            },
            mlp: Mlp {
                gate: tfq5_or_dense(c, store, &m, "gate_proj", f.intermediate, h)?,
                up: tfq5_or_dense(c, store, &m, "up_proj", f.intermediate, h)?,
                down: tfq5_or_dense(c, store, &m, "down_proj", h, f.intermediate)?,
            },
        });
    }
    Ok(Weights {
        embed,
        head,
        norm: norm(c, h, "model.", "norm.weight")?,
        layers,
    })
}

/// Loads the dense Llama checkpoint's host plan (weights.zig:219 `load`).
///
/// # Errors
/// A missing or malformed tensor.
pub fn load(c: &impl Checkpoint, f: &Config) -> Result<Weights, Error> {
    let h = f.hidden;
    let embed = dense(c, "model.", "embed_tokens.weight", f.vocab, h)?;
    let head = dense(c, "", "lm_head.weight", f.vocab, h)?;
    let norm_t = norm(c, h, "model.", "norm.weight")?;
    let mut layers = Vec::with_capacity(f.layers);
    for i in 0..f.layers {
        let p = format!("model.layers.{i}.");
        let a = name(&p, "self_attn.");
        let m = name(&p, "mlp.");
        layers.push(Layer {
            input_norm: norm(c, h, &p, "input_layernorm.weight")?,
            post_norm: norm(c, h, &p, "post_attention_layernorm.weight")?,
            attn: Attention {
                q: proj_get(c, f.weights, &a, "q_proj", f.query_width(), h)?,
                k: proj_get(c, f.weights, &a, "k_proj", f.kv_width(), h)?,
                v: proj_get(c, f.weights, &a, "v_proj", f.kv_width(), h)?,
                o: proj_get(c, f.weights, &a, "o_proj", h, f.query_width())?,
                q_norm: None,
                k_norm: None,
                q_bias: None,
                k_bias: None,
                v_bias: None,
            },
            mlp: Mlp {
                gate: proj_get(c, f.weights, &m, "gate_proj", f.intermediate, h)?,
                up: proj_get(c, f.weights, &m, "up_proj", f.intermediate, h)?,
                down: proj_get(c, f.weights, &m, "down_proj", h, f.intermediate)?,
            },
        });
    }
    Ok(Weights {
        embed,
        head,
        norm: norm_t,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Clone)]
    struct Mock {
        tensors: HashMap<String, TensorInfo>,
    }

    impl Checkpoint for Mock {
        fn get(&self, name: &str) -> Option<TensorInfo> {
            self.tensors.get(name).cloned()
        }
    }

    impl Tfq5Store for HashMap<String, Tfq5Weight> {
        fn get(&self, key: &str) -> Option<Tfq5Weight> {
            HashMap::get(self, key).copied()
        }
    }

    struct EmptyStore;

    impl Tfq5Store for EmptyStore {
        fn get(&self, _key: &str) -> Option<Tfq5Weight> {
            None
        }
    }

    fn tiny(weights: config::Weights, attention_bias: bool, tie: bool) -> Config {
        Config {
            hidden: 256,
            intermediate: 256,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            vocab: 256,
            eps: 1e-5,
            theta: 10_000.0,
            context: 16,
            weights,
            tie_word_embeddings: tie,
            attention_bias,
            llama3_rope: None,
            eos: [0; 4],
            eos_count: 0,
        }
    }

    fn add_dense(m: &mut Mock, name: &str, dims: &[usize], offset: usize) {
        m.tensors
            .insert(name.to_string(), TensorInfo::new(Bf16, dims, offset));
    }

    fn add_int4(m: &mut Mock, prefix: &str, suffix: &str, n: usize, k: usize) {
        let g = config::INT4_GROUP as usize;
        m.tensors.insert(
            format!("{prefix}{suffix}.weight_packed"),
            TensorInfo::new(I32, &[n, k / 8], 0),
        );
        m.tensors.insert(
            format!("{prefix}{suffix}.weight_scale"),
            TensorInfo::new(Bf16, &[n, k / g], 0),
        );
        m.tensors.insert(
            format!("{prefix}{suffix}.weight_zero_point"),
            TensorInfo::new(I32, &[n / 8, k / g], 0),
        );
        m.tensors.insert(
            format!("{prefix}{suffix}.weight_shape"),
            TensorInfo::new(I32, &[2], 0)
                .with_host_i32(&[n as i32, k as i32]),
        );
    }

    fn make_mock(f: &Config) -> Mock {
        let mut m = Mock {
            tensors: HashMap::new(),
        };
        let h = f.hidden;
        let q = f.query_width();
        let kv = f.kv_width();
        // prefix model., offset 8-aligned; vary offsets
        add_dense(&mut m, "model.embed_tokens.weight", &[f.vocab, h], 0);
        add_dense(&mut m, "lm_head.weight", &[f.vocab, h], 8);
        add_dense(&mut m, "model.norm.weight", &[h], 0);
        for i in 0..f.layers {
            let p = format!("model.layers.{i}.");
            add_dense(&mut m, &format!("{p}input_layernorm.weight"), &[h], 0);
            add_dense(&mut m, &format!("{p}post_attention_layernorm.weight"), &[h], 0);
            let a = format!("{p}self_attn.");
            let mlp = format!("{p}mlp.");
            match f.weights {
                config::Weights::Bf16 | config::Weights::Tfq5 => {
                    for (name, n, k) in [
                        ("q_proj", q, h),
                        ("k_proj", kv, h),
                        ("v_proj", kv, h),
                        ("o_proj", h, q),
                        ("gate_proj", f.intermediate, h),
                        ("up_proj", f.intermediate, h),
                        ("down_proj", h, f.intermediate),
                    ] {
                        let pre = if name.contains("proj") && (name.starts_with('q') || name.starts_with('k') || name.starts_with('v') || name.starts_with('o')) { &a } else { &mlp };
                        add_dense(&mut m, &format!("{pre}{name}.weight"), &[n, k], 0);
                    }
                }
                config::Weights::Int4G32 => {
                    for (name, n, k) in [
                        ("q_proj", q, h),
                        ("k_proj", kv, h),
                        ("v_proj", kv, h),
                        ("o_proj", h, q),
                    ] {
                        add_int4(&mut m, &a, name, n, k);
                    }
                    for (name, n, k) in [
                        ("gate_proj", f.intermediate, h),
                        ("up_proj", f.intermediate, h),
                        ("down_proj", h, f.intermediate),
                    ] {
                        add_int4(&mut m, &mlp, name, n, k);
                    }
                }
            }
            if f.attention_bias {
                add_dense(&mut m, &format!("{a}q_proj.bias"), &[q], 0);
                add_dense(&mut m, &format!("{a}k_proj.bias"), &[kv], 0);
                add_dense(&mut m, &format!("{a}v_proj.bias"), &[kv], 0);
            }
        }
        m
    }

    /// Port-added: dense bf16 Llama loads the right per-layer tensor shapes
    /// and names in place, with no int4 triple and no biases on the plain
    /// loader (weights.zig:219 load).
    #[test]
    fn port_added_dense_llama_loads_the_per_layer_shapes_and_names_in_place() {
        let f = tiny(config::Weights::Bf16, false, false);
        let m = make_mock(&f);
        let w = load(&m, &f).unwrap();
        assert_eq!((w.embed.n, w.embed.k), (256, 256));
        assert_eq!((w.head.n, w.head.k), (256, 256));
        assert_eq!(w.head.off, 8);
        assert_eq!(w.norm.shape[0], 256);
        assert_eq!(w.layers.len(), 1);
        let l = &w.layers[0];
        assert_eq!((l.attn.q.n, l.attn.q.k), (256, 256));
        assert_eq!((l.attn.k.n, l.attn.k.k), (128, 256));
        assert_eq!((l.attn.o.n, l.attn.o.k), (256, 256));
        assert!(l.attn.q.int4.is_none() && l.attn.q.tfq5.is_none());
        assert!(l.attn.q_bias.is_none() && l.attn.k_bias.is_none());
        assert_eq!((l.mlp.down.n, l.mlp.down.k), (256, 256));
    }

    /// Port-added: the compressed-tensors int4 plan validates the packed
    /// words, scales, zero points and weight_shape `[n, k]` (weights.zig:77
    /// int4).
    #[test]
    fn port_added_int4_llama_checks_the_triple_and_weight_shape() {
        let f = tiny(config::Weights::Int4G32, false, false);
        let m = make_mock(&f);
        let w = load(&m, &f).unwrap();
        let q = &w.layers[0].attn.q;
        let i4 = q.int4.as_ref().unwrap();
        assert_eq!(q.off, 0);
        assert!(q.tfq5.is_none());
        assert_eq!(i4.scales.dtype, Bf16);
        assert_eq!(i4.scales.shape[..2], [256, 8]);
        assert_eq!(i4.zeros.dtype, I32);
        assert_eq!(i4.zeros.shape[..2], [32, 8]);
        // wrong weight_shape values are refused by name
        let mut bad = make_mock(&f);
        bad.tensors.insert(
            "model.layers.0.self_attn.q_proj.weight_shape".to_string(),
            TensorInfo::new(I32, &[2], 0).with_host_i32(&[128, 256]),
        );
        assert_eq!(load(&bad, &f), Err(Error::UnexpectedLlamaTensor));
        // n not a multiple of 8, k not a multiple of 256
        assert_eq!(
            int4(&m, "", "x", 12, 256),
            Err(Error::UnexpectedLlamaTensor)
        );
        assert_eq!(
            int4(&m, "", "x", 8, 128),
            Err(Error::UnexpectedLlamaTensor)
        );
        // misaligned scale or short bytes
        let mut mis = make_mock(&f);
        mis.tensors.insert(
            "model.layers.0.mlp.up_proj.weight_scale".to_string(),
            TensorInfo::new(Bf16, &[256, 8], 2),
        );
        assert_eq!(load(&mis, &f), Err(Error::UnexpectedLlamaTensor));
        let mut short = make_mock(&f);
        short.tensors.insert(
            "model.layers.0.mlp.up_proj.weight_scale".to_string(),
            TensorInfo::new(Bf16, &[256, 8], 0).with_bytes(2),
        );
        assert_eq!(load(&short, &f), Err(Error::UnexpectedLlamaTensor));
    }

    /// Port-added: TFQ5 projections come from the store when present, the
    /// tied head falls back to the embedding, and attention biases are read
    /// when the config asks (weights.zig:166 loadTfq5).
    #[test]
    fn port_added_tfq5_llama_takes_store_projections_tied_head_and_optional_biases() {
        let f = tiny(config::Weights::Tfq5, true, true);
        let mut m = make_mock(&f);
        // without lm_head, the tied head is the embedding
        m.tensors.remove("lm_head.weight");
        let mut store = HashMap::new();
        store.insert(
            "model.layers.0.self_attn.q_proj".to_string(),
            Tfq5Weight { n: 256, k: 256 },
        );
        let w = load_tfq5(&m, &store, &f).unwrap();
        assert_eq!(w.head, w.embed);
        let l = &w.layers[0];
        assert_eq!(l.attn.q.tfq5, Some(Tfq5Weight { n: 256, k: 256 }));
        assert!(l.attn.k.tfq5.is_none());
        assert!(l.attn.q_bias.is_some() && l.attn.k_bias.is_some() && l.attn.v_bias.is_some());
        assert_eq!(l.attn.q_bias.as_ref().unwrap().shape[0], 256);
        // a store entry with the wrong shape is refused, not silently ignored
        let mut wrong = HashMap::new();
        wrong.insert(
            "model.layers.0.self_attn.q_proj".to_string(),
            Tfq5Weight { n: 128, k: 256 },
        );
        assert_eq!(
            load_tfq5(&m, &wrong, &f),
            Err(Error::UnexpectedLlamaTensor)
        );
        // untied, no lm_head: MissingTensor
        let untied = tiny(config::Weights::Tfq5, false, false);
        let mut m2 = make_mock(&untied);
        m2.tensors.remove("lm_head.weight");
        assert_eq!(
            load_tfq5(&m2, &EmptyStore, &untied),
            Err(Error::MissingTensor)
        );
        // missing bias when required is MissingTensor
        let mut m3 = make_mock(&f);
        m3.tensors.remove("model.layers.0.self_attn.k_proj.bias");
        assert_eq!(load_tfq5(&m3, &store, &f), Err(Error::MissingTensor));
        // k not a multiple of 256 is refused by dense
        let mut kbad = m.clone();
        kbad.tensors
            .insert("x".to_string(), TensorInfo::new(Bf16, &[8, 128], 0));
        assert_eq!(dense(&kbad, "", "x", 8, 128), Err(Error::UnexpectedLlamaTensor));
    }

    /// Port-added: dense and norm require their exact bf16 dims, byte extent
    /// and alignment (weights.zig:59,68,117).
    #[test]
    fn port_added_dense_and_norm_check_shape_dtype_bytes_and_alignment() {
        let dims = [4usize, 256];
        let good = TensorInfo::new(Bf16, &dims, 8);
        assert_eq!(require(&good, &dims), Ok(()));
        assert_eq!(require_as(&good, Bf16, &dims), Ok(()));
        assert_eq!(
            require(&TensorInfo::new(I32, &dims, 0), &dims),
            Err(Error::UnexpectedLlamaTensor)
        );
        assert_eq!(
            require(&good.with_bytes(4), &dims),
            Err(Error::UnexpectedLlamaTensor)
        );
        let misaligned = TensorInfo::new(Bf16, &dims, 2);
        assert_eq!(require(&misaligned, &dims), Ok(()));
        assert_eq!(
            require_as(&misaligned, Bf16, &dims),
            Err(Error::UnexpectedLlamaTensor)
        );
        let mut m = Mock {
            tensors: HashMap::new(),
        };
        m.tensors.insert("x".to_string(), TensorInfo::new(Bf16, &[256, 256], 4));
        assert_eq!(
            dense(&m, "", "x", 256, 256),
            Err(Error::UnexpectedLlamaTensor)
        );
        m.tensors.insert("n".to_string(), TensorInfo::new(Bf16, &[256], 0));
        assert_eq!(norm(&m, 256, "", "n").unwrap().shape[0], 256);
        assert_eq!(norm(&m, 128, "", "n"), Err(Error::UnexpectedLlamaTensor));
    }
}
