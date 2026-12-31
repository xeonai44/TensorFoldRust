//! Ripple's CUDA weight names and host checkpoint mapper: every tensor the
//! NVFP4 release names, checked by dtype and shape, with optional `input_scale`
//! taken and unread.
//!
//! Port of `zig/src/families/ricursive/cuda_weights.zig` host subset (`gate`
//! is concurrent tf-int190 scope; here `qkgWidth` `:31`, `Fp4` `:36`,
//! `LayerMap` `:38`, `Map` `:57`, `Names` `:70`, `map` `:94`, `blendOf` `:132`,
//! the fixture writer `:348`–`:380`, and the walk `:413`). Device buffers,
//! kernels and uploads need a CUDA driver and are not part of this slice.
//!
//! Labelled adaptations: `core.checkpoint.Checkpoint` over multiple shards is
//! replaced by a single-shard safe host safetensors reader (8-byte length +
//! JSON header + payload bounds), tensors carry metadata instead of mapped
//! device pointers, and the Zig `testing.tmpDir` is a unique directory under
//! `std::env::temp_dir()`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::config::{Config, HEAD_DIM, blend_of};

/// The fused projection's rows: q, then k, then g; v stays apart.
///
/// Upstream: `cuda_weights.zig:31  pub fn qkgWidth`.
#[must_use]
pub fn qkg_width(c: &Config) -> usize {
    2 * c.query_width() + c.kv_width()
}

/// An NVFP4 projection as ModelOpt stores it: nibbles `[n, k / 2]`, E4M3
/// scales `[n, k / 16]`, the fp32 global.
///
/// Upstream: `cuda_weights.zig:36  pub const Fp4`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fp4 {
    pub w: Tensor,
    pub scales: Tensor,
    pub global: f32,
    pub n: usize,
    pub k: usize,
}

/// One layer's mapped tensors.
///
/// Upstream: `cuda_weights.zig:38  pub const LayerMap`.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerMap {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub g: Tensor,
    pub o: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    /// `value_res_lambda`'s bf16 bits.
    pub lambda: u16,
    pub input_norm: Tensor,
    pub post_attn: Tensor,
    pub pre_ffn: Tensor,
    pub post_ffn: Tensor,
    pub gate: Fp4,
    pub up: Fp4,
    pub down: Fp4,
}

/// Every tensor the CUDA engine reads, checked by dtype and shape.
///
/// Upstream: `cuda_weights.zig:57  pub const Map`.
#[derive(Clone, Debug, PartialEq)]
pub struct Map {
    pub embed: Tensor,
    pub head: Tensor,
    pub norm: Tensor,
    pub layers: Vec<LayerMap>,
}

/// One tensor's header metadata: full name, dtype, shape and byte range
/// relative to the payload start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    Io,
    BadSafetensors,
    MissingTensor,
    UnexpectedTensor,
    UnusedTensors,
}

impl MapError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            MapError::Io => "Io",
            MapError::BadSafetensors => "BadSafetensors",
            MapError::MissingTensor => "MissingTensor",
            MapError::UnexpectedTensor => "UnexpectedTensor",
            MapError::UnusedTensors => "UnusedTensors",
        }
    }
}

impl std::fmt::Display for MapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for MapError {}

/// A safe host safetensors image: header metadata and payload, with the used
/// name set `unused()` checks.
///
/// Upstream: `core/checkpoint.zig  Checkpoint` (`expect`, `get`, `has`,
/// `unused`), reduced to one `model.safetensors` shard.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    bytes: Vec<u8>,
    data_start: usize,
    entries: BTreeMap<String, Tensor>,
    used: BTreeSet<String>,
}

impl Checkpoint {
    /// Opens a safetensors file's header and payload.
    ///
    /// # Errors
    /// [`MapError::Io`] or [`MapError::BadSafetensors`].
    pub fn open(path: &Path) -> Result<Checkpoint, MapError> {
        let bytes = std::fs::read(path).map_err(|_| MapError::Io)?;
        Checkpoint::from_bytes(bytes)
    }

    /// Parses one safetensors image held in memory (the fixture writer's output).
    ///
    /// # Errors
    /// [`MapError::BadSafetensors`] on a short length, malformed header or
    /// out-of-range offsets.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Checkpoint, MapError> {
        if bytes.len() < 8 {
            return Err(MapError::BadSafetensors);
        }
        let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hlen = usize::try_from(hlen).map_err(|_| MapError::BadSafetensors)?;
        if hlen > bytes.len() - 8 {
            return Err(MapError::BadSafetensors);
        }
        let header =
            std::str::from_utf8(&bytes[8..8 + hlen]).map_err(|_| MapError::BadSafetensors)?;
        let parsed: serde_json::Value =
            serde_json::from_str(header).map_err(|_| MapError::BadSafetensors)?;
        let obj = parsed.as_object().ok_or(MapError::BadSafetensors)?;
        let data_start = 8 + hlen;
        let data_len = bytes.len() - data_start;
        let mut entries = BTreeMap::new();
        for (name, v) in obj {
            if name.starts_with("__") {
                continue;
            }
            let o = v.as_object().ok_or(MapError::BadSafetensors)?;
            let dtype = o
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .ok_or(MapError::BadSafetensors)?;
            let shape = o
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or(MapError::BadSafetensors)?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or(MapError::BadSafetensors)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offsets = o
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .ok_or(MapError::BadSafetensors)?;
            if offsets.len() != 2 {
                return Err(MapError::BadSafetensors);
            }
            let start = offsets[0]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or(MapError::BadSafetensors)?;
            let end = offsets[1]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or(MapError::BadSafetensors)?;
            if end < start || end > data_len {
                return Err(MapError::BadSafetensors);
            }
            entries.insert(
                name.clone(),
                Tensor {
                    name: name.clone(),
                    dtype: dtype.to_string(),
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Checkpoint {
            bytes,
            data_start,
            entries,
            used: BTreeSet::new(),
        })
    }

    /// Whether the header holds `name` (does not mark it used).
    ///
    /// Upstream: `core/checkpoint.zig:161  pub fn has`.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Marks `name` used and returns its metadata; a missing name is
    /// [`MapError::MissingTensor`].
    ///
    /// Upstream: `core/checkpoint.zig:122  pub fn get`.
    ///
    /// # Errors
    /// [`MapError::MissingTensor`] when the header has no such tensor.
    pub fn get(&mut self, name: &str) -> Result<Tensor, MapError> {
        let t = self
            .entries
            .get(name)
            .cloned()
            .ok_or(MapError::MissingTensor)?;
        self.used.insert(name.to_string());
        Ok(t)
    }

    /// `get` with dtype and exact shape checked.
    ///
    /// Upstream: `core/checkpoint.zig:150  pub fn expect`.
    ///
    /// # Errors
    /// [`MapError::MissingTensor`] or [`MapError::UnexpectedTensor`].
    pub fn expect(&mut self, name: &str, dtype: &str, shape: &[usize]) -> Result<Tensor, MapError> {
        let t = self.get(name)?;
        if t.dtype != dtype || t.shape != shape {
            return Err(MapError::UnexpectedTensor);
        }
        Ok(t)
    }

    /// The tensor's payload bytes.
    #[must_use]
    pub fn tensor_bytes(&self, t: &Tensor) -> &[u8] {
        &self.bytes[self.data_start + t.start..self.data_start + t.end]
    }

    /// Tensors in the header that no `get`/`expect`/`has`-then-`get` read.
    ///
    /// Upstream: `core/checkpoint.zig  pub fn unused`.
    #[must_use]
    pub fn unused(&self) -> usize {
        self.entries
            .keys()
            .filter(|k| !self.used.contains(*k))
            .count()
    }
}

fn bf16(ck: &mut Checkpoint, shape: &[usize], name: &str) -> Result<Tensor, MapError> {
    ck.expect(name, "BF16", shape)
}

fn fp4(ck: &mut Checkpoint, rows: usize, k: usize, pre: &str) -> Result<Fp4, MapError> {
    let w = ck.expect(&format!("{pre}.weight"), "U8", &[rows, k / 2])?;
    let s = ck.expect(&format!("{pre}.weight_scale"), "F8_E4M3", &[rows, k / 16])?;
    let t = ck.expect(&format!("{pre}.weight_scale_2"), "F32", &[])?;
    let bytes = ck.tensor_bytes(&t);
    if bytes.len() != 4 {
        return Err(MapError::UnexpectedTensor);
    }
    let v = f32::from_le_bytes(bytes.try_into().unwrap());
    if !v.is_finite() || v <= 0.0 {
        return Err(MapError::UnexpectedTensor);
    }
    let input = format!("{pre}.input_scale");
    if ck.has(&input) {
        // The activations stay bf16 (W4A16): taken, never read.
        let _ = ck.get(&input)?;
    }
    Ok(Fp4 {
        w,
        scales: s,
        global: v,
        n: rows,
        k,
    })
}

/// The release's names: a missing, mistyped or leftover tensor refuses the
/// checkpoint.
///
/// Upstream: `cuda_weights.zig:94  pub fn map`.
///
/// # Errors
/// [`MapError`] naming the refusal (`MissingTensor`, `UnexpectedTensor`,
/// `UnusedTensors`).
pub fn map(ck: &mut Checkpoint, c: &Config) -> Result<Map, MapError> {
    let h = c.hidden;
    let q = c.query_width();
    let kv = c.kv_width();
    let f = c.intermediate;
    let embed = bf16(ck, &[c.vocab, h], "model.embed_tokens.weight")?;
    let head = bf16(ck, &[c.vocab, h], "lm_head.weight")?;
    let norm = bf16(ck, &[h], "model.norm.weight")?;
    let mut layers = Vec::with_capacity(c.layers);
    for i in 0..c.layers {
        let p = format!("model.layers.{i}.");
        let a = format!("{p}self_attn.");
        let lambda = bf16(ck, &[1], &format!("{a}value_res_lambda"))?;
        let lambda_bytes = ck.tensor_bytes(&lambda);
        if lambda_bytes.len() != 2 {
            return Err(MapError::UnexpectedTensor);
        }
        let lambda = u16::from_le_bytes([lambda_bytes[0], lambda_bytes[1]]);
        layers.push(LayerMap {
            q: bf16(ck, &[q, h], &format!("{a}q_proj.weight"))?,
            k: bf16(ck, &[kv, h], &format!("{a}k_proj.weight"))?,
            v: bf16(ck, &[kv, h], &format!("{a}v_proj.weight"))?,
            g: bf16(ck, &[q, h], &format!("{a}g_proj.weight"))?,
            o: bf16(ck, &[h, q], &format!("{a}o_proj.weight"))?,
            q_norm: bf16(ck, &[HEAD_DIM], &format!("{a}q_norm.weight"))?,
            k_norm: bf16(ck, &[HEAD_DIM], &format!("{a}k_norm.weight"))?,
            lambda,
            input_norm: bf16(ck, &[h], &format!("{p}input_layernorm.weight"))?,
            post_attn: bf16(ck, &[h], &format!("{p}post_attention_layernorm.weight"))?,
            pre_ffn: bf16(ck, &[h], &format!("{p}pre_feedforward_layernorm.weight"))?,
            post_ffn: bf16(ck, &[h], &format!("{p}post_feedforward_layernorm.weight"))?,
            gate: fp4(ck, f, h, &format!("{p}mlp.gate_proj"))?,
            up: fp4(ck, f, h, &format!("{p}mlp.up_proj"))?,
            down: fp4(ck, h, f, &format!("{p}mlp.down_proj"))?,
        });
    }
    if ck.unused() != 0 {
        return Err(MapError::UnusedTensors);
    }
    Ok(Map {
        embed,
        head,
        norm,
        layers,
    })
}

/// `value_res_lambda`'s bf16 sigmoid; re-exported for the mapping walk.
///
/// Upstream: `cuda_weights.zig:132  pub fn blendOf`.
#[must_use]
pub fn blend_of_lambda(lambda: u16) -> f32 {
    blend_of(lambda)
}

#[cfg(test)]
pub(crate) mod fixture {
    use super::*;
    use crate::config::{Config, MAX_EOS, MAX_LAYERS};

    /// A tiny Ripple: 5 layers (the fifth global), 4 query heads over 2 key heads.
    ///
    /// Upstream: `cuda_weights.zig:341  fn tiny`.
    #[must_use]
    pub(crate) fn tiny() -> Config {
        let mut global = [false; MAX_LAYERS];
        global[4] = true;
        Config {
            hidden: 128,
            intermediate: 256,
            layers: 5,
            heads: 4,
            kv_heads: 2,
            vocab: 128,
            eps: 1e-6,
            theta: 10000.0,
            window: 16,
            embed_scale: 1.0,
            clamp: 20.0,
            context: 64,
            fp4_mlp: true,
            exl3: false,
            global,
            eos: [0; MAX_EOS],
            eos_count: 0,
        }
    }

    struct Spec {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
    }

    fn dtype_size(dtype: &str) -> usize {
        if dtype.starts_with('B') {
            2
        } else if dtype == "F32" {
            4
        } else {
            1
        }
    }

    /// The safetensors bytes upstream `writeFixture` (`cuda_weights.zig:348`)
    /// writes: every tensor named, zeros, each `weight_scale_2` set to 1.0.
    #[must_use]
    pub(crate) fn fixture_bytes(c: &Config, input_scales: bool) -> Vec<u8> {
        let mut list: Vec<Spec> = Vec::new();
        let h = c.hidden;
        fn bf(list: &mut Vec<Spec>, name: String, shape: Vec<usize>) {
            list.push(Spec {
                name,
                dtype: "BF16",
                shape,
            });
        }
        fn f4(list: &mut Vec<Spec>, pre: String, n: usize, k: usize, input_scales: bool) {
            list.push(Spec {
                name: format!("{pre}.weight"),
                dtype: "U8",
                shape: vec![n, k / 2],
            });
            list.push(Spec {
                name: format!("{pre}.weight_scale"),
                dtype: "F8_E4M3",
                shape: vec![n, k / 16],
            });
            list.push(Spec {
                name: format!("{pre}.weight_scale_2"),
                dtype: "F32",
                shape: vec![],
            });
            if input_scales {
                list.push(Spec {
                    name: format!("{pre}.input_scale"),
                    dtype: "F32",
                    shape: vec![],
                });
            }
        }
        bf(
            &mut list,
            "model.embed_tokens.weight".to_string(),
            vec![c.vocab, h],
        );
        bf(&mut list, "lm_head.weight".to_string(), vec![c.vocab, h]);
        bf(&mut list, "model.norm.weight".to_string(), vec![h]);
        for i in 0..c.layers {
            let p = format!("model.layers.{i}.");
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                bf(&mut list, format!("{p}{n}.weight"), vec![h]);
            }
            for n in ["q_proj", "g_proj"] {
                bf(
                    &mut list,
                    format!("{p}self_attn.{n}.weight"),
                    vec![c.query_width(), h],
                );
            }
            for n in ["k_proj", "v_proj"] {
                bf(
                    &mut list,
                    format!("{p}self_attn.{n}.weight"),
                    vec![c.kv_width(), h],
                );
            }
            bf(
                &mut list,
                format!("{p}self_attn.o_proj.weight"),
                vec![h, c.query_width()],
            );
            for n in ["q_norm", "k_norm"] {
                bf(
                    &mut list,
                    format!("{p}self_attn.{n}.weight"),
                    vec![HEAD_DIM],
                );
            }
            bf(&mut list, format!("{p}self_attn.value_res_lambda"), vec![1]);
            for n in ["gate_proj", "up_proj"] {
                f4(
                    &mut list,
                    format!("{p}mlp.{n}"),
                    c.intermediate,
                    h,
                    input_scales,
                );
            }
            f4(
                &mut list,
                format!("{p}mlp.down_proj"),
                h,
                c.intermediate,
                input_scales,
            );
        }
        let mut header = String::from("{");
        let mut at = 0usize;
        let mut sizes = Vec::with_capacity(list.len());
        for (j, e) in list.iter().enumerate() {
            let mut n = dtype_size(e.dtype);
            for x in &e.shape {
                n *= x;
            }
            sizes.push(n);
            if j > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
                e.name, e.dtype
            ));
            for (i, x) in e.shape.iter().enumerate() {
                if i > 0 {
                    header.push(',');
                }
                header.push_str(&x.to_string());
            }
            header.push_str(&format!("],\"data_offsets\":[{at},{}]}}", at + n));
            at += n;
        }
        header.push('}');
        let hd = header.as_bytes();
        let mut file = vec![0u8; 8 + hd.len() + at];
        file[..8].copy_from_slice(&(hd.len() as u64).to_le_bytes());
        file[8..8 + hd.len()].copy_from_slice(hd);
        let mut off = 0usize;
        for (e, n) in list.iter().zip(sizes) {
            if e.name.ends_with("weight_scale_2") {
                file[8 + hd.len() + off..8 + hd.len() + off + 4]
                    .copy_from_slice(&1.0f32.to_le_bytes());
            }
            off += n;
        }
        file
    }

    /// A unique temporary directory for one fixture file, cleaned by the caller.
    pub(crate) fn temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tf_ricursive_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{fixture_bytes, temp_dir, tiny};
    use super::*;

    /// Upstream: `cuda_weights.zig:413  test "ricursive cuda names: every tensor of a tiny NVFP4 release maps, input_scale taken and unread"`.
    #[test]
    fn ricursive_cuda_names_every_tensor_of_a_tiny_nvfp4_release_maps_input_scale_taken_and_unread()
    {
        let c = tiny();
        for input in [true, false] {
            let dir = temp_dir(if input { "input" } else { "noinput" });
            let bytes = fixture_bytes(&c, input);
            std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
            let mut ck = Checkpoint::open(&dir.join("model.safetensors")).unwrap();
            let m = map(&mut ck, &c).unwrap();
            assert_eq!(m.layers.len(), 5);
            assert_eq!(m.layers[3].down.global, 1.0);
            assert_eq!(m.layers[0].gate.k, 128);
            assert_eq!(blend_of_lambda(m.layers[4].lambda), 0.5);
            assert_eq!(ck.unused(), 0);
            assert_eq!(qkg_width(&c), 2 * c.query_width() + c.kv_width());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Port-added: the release's mapping refuses a missing, mistyped, leftover
    /// or non-positive/NaN scale tensor, and `input_scale` is only used when present.
    #[test]
    fn port_added_names_mapping_refuses_bad_checkpoints_and_input_scale_is_optional() {
        let c = tiny();
        let good = fixture_bytes(&c, false);
        // Round-trip the safe writer/reader.
        let mut ck = Checkpoint::from_bytes(good.clone()).unwrap();
        assert!(ck.has("model.embed_tokens.weight"));
        assert!(!ck.has("model.layers.0.mlp.gate_proj.input_scale"));
        assert_eq!(map(&mut ck, &c).unwrap().layers.len(), 5);
        assert_eq!(ck.unused(), 0);
        // Missing tensor: rebuild a checkpoint with the `norm.weight` entry removed from the header.
        let hlen = u64::from_le_bytes(good[..8].try_into().unwrap()) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&good[8..8 + hlen]).unwrap();
        let mut obj = hdr.as_object().unwrap().clone();
        obj.remove("model.norm.weight");
        let new_hdr = serde_json::to_string(&serde_json::Value::Object(obj)).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(new_hdr.as_bytes());
        bytes.extend_from_slice(&good[8 + hlen..]);
        let mut ck = Checkpoint::from_bytes(bytes).unwrap();
        assert_eq!(map(&mut ck, &c), Err(MapError::MissingTensor));

        // Wrong dtype.
        let mut bad = good.clone();
        let pos = bad
            .windows(b"\"dtype\":\"BF16\"".len())
            .position(|w| w == b"\"dtype\":\"BF16\"")
            .unwrap();
        bad[pos + 9..pos + 13].copy_from_slice(b"F32 ");
        let mut ck = Checkpoint::from_bytes(bad).unwrap();
        assert_eq!(map(&mut ck, &c), Err(MapError::UnexpectedTensor));

        // Leftover tensor in the header -> UnusedTensors.
        let hdr: serde_json::Value = serde_json::from_slice(&good[8..8 + hlen]).unwrap();
        let mut obj = hdr.as_object().unwrap().clone();
        obj.insert(
            "extra.weight".to_string(),
            serde_json::json!({"dtype":"BF16","shape":[1],"data_offsets":[0,0]}),
        );
        let new_hdr = serde_json::to_string(&serde_json::Value::Object(obj)).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(new_hdr.as_bytes());
        bytes.extend_from_slice(&good[8 + hlen..]);
        let mut ck = Checkpoint::from_bytes(bytes).unwrap();
        assert_eq!(map(&mut ck, &c), Err(MapError::UnusedTensors));

        // weight_scale_2 must be positive and finite.
        let mut ck = Checkpoint::from_bytes(good.clone()).unwrap();
        let t = ck
            .get("model.layers.0.mlp.gate_proj.weight_scale_2")
            .unwrap();
        let start = ck.data_start + t.start;
        ck.bytes[start..start + 4].copy_from_slice(&0.0f32.to_le_bytes());
        assert_eq!(map(&mut ck, &c), Err(MapError::UnexpectedTensor));

        // input_scales true: input_scale is marked used and unread (still zero bytes).
        let with_input = fixture_bytes(&c, true);
        let mut ck = Checkpoint::from_bytes(with_input).unwrap();
        assert_eq!(map(&mut ck, &c).unwrap().layers.len(), 5);
        assert_eq!(ck.unused(), 0);
    }
}
