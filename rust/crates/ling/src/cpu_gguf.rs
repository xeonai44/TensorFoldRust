//! Checked borrowed GGUF source views for Ling-3.0-tiny on CPU; not a
//! serving admission path.
//!
//! Port of `zig/src/families/ling/cpu_gguf.zig` (192 lines), plus its refusal
//! tests (`cpu_gguf_refusal_test.zig`, 305 lines).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use tensorfold_core::gguf as g;
use tensorfold_core::gguf::{MetadataKind, TensorKind, Value};

use crate::config::Config;
use crate::cpu_gguf_config;
use crate::cpu_gguf_pool::{Expert, Pool};
use crate::cpu_gguf_rows::{self as gguf_rows, Error};
use crate::cpu_gguf_values;
use crate::cpu_gguf_views::{self as views, View};
use crate::gguf_names as names;

/// Upstream: `cpu_gguf.zig:11  fn integer`.
fn integer(d: &g::Document<'_>, key: &str, expected: u64) -> Result<(), Error> {
    let full = format!("bailingmoe3.{key}");
    let v = d
        .get(full.as_bytes())
        .ok_or(Error::MissingLingGgufMetadata)?;
    let n: u64 = match v {
        Value::Uint32(x) => u64::from(x),
        Value::Uint64(x) => x,
        _ => return Err(Error::BadLingGgufMetadata),
    };
    if n != expected {
        return Err(Error::UnsupportedLingGgufGeometry);
    }
    Ok(())
}

/// Upstream: `cpu_gguf.zig:21  pub fn validateMetadata`.
///
/// # Errors
/// The named metadata, architecture, geometry, clamp and tokenizer refusals.
pub fn validate_metadata(d: &g::Document<'_>) -> Result<(), Error> {
    let arch = d
        .get(b"general.architecture")
        .ok_or(Error::MissingLingGgufMetadata)?;
    if !matches!(arch, Value::String(s) if s == b"bailingmoe3") {
        return Err(Error::UnsupportedLingGgufArchitecture);
    }
    let checks: [(&str, u64); 18] = [
        ("block_count", 24),
        ("embedding_length", 1536),
        ("feed_forward_length", 4608),
        ("attention.head_count", 16),
        ("expert_count", 128),
        ("expert_used_count", 8),
        ("expert_group_count", 8),
        ("expert_group_used_count", 4),
        ("expert_gating_func", 2),
        ("vocab_size", 157184),
        ("ssm.conv_kernel", 4),
        ("kda.head_dim", 128),
        ("attention.q_lora_rank", 256),
        ("attention.kv_lora_rank", 512),
        ("rope.dimension_count", 64),
        ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 512),
        ("leading_dense_block_count", 1),
        ];
    for (key, value) in checks {
        integer(d, key, value)?;
    }
    integer(d, "context_length", 131072)?;
    integer(d, "attention.key_length_mla", 192)?;
    integer(d, "attention.value_length_mla", 128)?;
    integer(d, "expert_shared_count", 1)?;
    let floats: [(&str, f32); 4] = [
        ("rope.freq_base", 6_000_000.0),
        ("attention.layer_norm_rms_epsilon", 0.000_001),
        ("kda.gate_lower_bound", -5.0),
        ("expert_weights_scale", 2.5),
    ];
    for (key, expected) in floats {
        let full = format!("bailingmoe3.{key}");
        let value = d
            .get(full.as_bytes())
            .ok_or(Error::MissingLingGgufMetadata)?;
        let actual = value.float().map_err(|_| Error::MetadataTypeMismatch)?;
        if !actual.is_finite() || (actual as f32) != expected {
            return Err(Error::UnsupportedLingGgufGeometry);
        }
    }
    for key in ["kda.safe_gate", "expert_weights_norm"] {
        let full = format!("bailingmoe3.{key}");
        let value = d
            .get(full.as_bytes())
            .ok_or(Error::MissingLingGgufMetadata)?;
        if !matches!(value, Value::Boolean(true)) {
            return Err(Error::UnsupportedLingGgufGeometry);
        }
    }
    let kv = d
        .get(b"bailingmoe3.attention.head_count_kv")
        .ok_or(Error::MissingLingGgufMetadata)?;
    let Value::Array(kv) = kv else {
        return Err(Error::UnsupportedLingGgufGeometry);
    };
    if kv.len != 24 {
        return Err(Error::UnsupportedLingGgufGeometry);
    }
    let mut it = kv.iter();
    for layer in 0..24 {
        let value = it
            .next()
            .map_err(|_| Error::MetadataTypeMismatch)?
            .ok_or(Error::UnsupportedLingGgufGeometry)?;
        let unsigned = value.unsigned().map_err(|_| Error::MetadataTypeMismatch)?;
        if unsigned != if layer % 4 == 3 { 1 } else { 0 } {
            return Err(Error::UnsupportedLingGgufGeometry);
        }
    }
    let tokens = d
        .get(b"tokenizer.ggml.tokens")
        .ok_or(Error::MissingLingGgufMetadata)?;
    let Value::Array(tokens) = tokens else {
        return Err(Error::UnsupportedLingGgufGeometry);
    };
    if tokens.kind != MetadataKind::String || tokens.len != 157_184 {
        return Err(Error::UnsupportedLingGgufGeometry);
    }
    if d.get(b"bailingmoe3.swiglu_clamp_exp").is_some()
        || d.get(b"bailingmoe3.swiglu_clamp_shexp").is_some()
    {
        return Err(Error::UnsupportedLingGgufClamp);
    }
    Ok(())
}

/// Upstream: `cpu_gguf.zig:59  pub fn checkTensor`.
///
/// # Errors
/// Shape, small-tensor type, decay-finiteness and quant-kind refusals.
pub fn check_tensor(t: g::Tensor<'_>, n: &names::Name) -> Result<(), Error> {
    if t.rank != n.rank || t.shape[..t.rank as usize] != n.dims[..n.rank as usize] {
        return Err(Error::BadLingGgufTensorShape);
    }
    match n.role {
        names::Role::PositiveExpDecay => {
            if t.kind != TensorKind::F32 || t.bytes.len() != 64 {
                return Err(Error::UnsupportedLingGgufSmallType);
            }
            for i in 0..16 {
                let rate = f32::from_le_bytes(
                    t.bytes[i * 4..][..4].try_into().expect("four bytes"),
                );
                if !rate.is_finite() || rate <= 0.0 {
                    return Err(Error::BadLingGgufDecay);
                }
            }
        }
        names::Role::Vector | names::Role::Convolution => {
            if t.kind != TensorKind::F32 {
                return Err(Error::UnsupportedLingGgufSmallType);
            }
        }
        _ => match t.kind {
            TensorKind::F32 | TensorKind::Q4K | TensorKind::Q6K | TensorKind::Q5_0 => {}
            _ => return Err(Error::UnsupportedLingGgufQuant),
        },
    }
    Ok(())
}

/// Upstream: `cpu_gguf.zig:80  pub fn validateTensors`.
///
/// # Errors
/// Missing tensors, unexpected extra tensors and [`check_tensor`].
pub fn validate_tensors(d: &g::Document<'_>, plan: &[names::Name]) -> Result<(), Error> {
    for name in plan {
        let t = d
            .get_tensor(name.source.as_bytes())
            .ok_or(Error::MissingLingGgufTensor)?;
        check_tensor(t, name)?;
    }
    if d.tensors.len() != plan.len() {
        return Err(Error::UnexpectedLingGgufTensor);
    }
    Ok(())
}

/// A cached decoded value tensor.
///
/// Upstream: `cpu_gguf.zig:88  const CachedValue`.
#[derive(Clone, Debug)]
struct CachedValue {
    data: Vec<f32>,
    rank: u8,
    shape: [usize; 4],
}

/// A checked GGUF file opened for Ling-3.0-tiny CPU inference.
///
/// Upstream: `cpu_gguf.zig:92  pub const File`.
pub struct File {
    source: g::File,
    plan: Vec<names::Name>,
    cached_values: HashMap<String, CachedValue>,
    validated: HashSet<String>,
}

fn tensor_view<'a>(
    doc: &'a g::Document<'_>,
    plan: &[names::Name],
    key: &str,
    width: usize,
    n: usize,
) -> Result<g::Tensor<'a>, Error> {
    let v = views::resolve(doc, plan, key)?;
    if v.tensor.rank != 2 || v.tensor.shape[0] != width as u64 || v.tensor.shape[1] != n as u64 {
        return Err(Error::BadLingGgufMatrix);
    }
    Ok(v.tensor)
}

impl File {
    /// Upstream: `cpu_gguf.zig:99  pub fn open`.
    ///
    /// # Errors
    /// The container's refusals, or [`validate_metadata`] and
    /// [`validate_tensors`].
    pub fn open(path: impl AsRef<Path>) -> Result<File, Error> {
        let source = g::File::open(path, g::Limits::default())
            .map_err(|_| Error::BadLingGgufContainer)?;
        validate_metadata(source.document())?;
        let plan = names::tiny();
        validate_tensors(source.document(), &plan)?;
        Ok(File {
            source,
            plan,
            cached_values: HashMap::new(),
            validated: HashSet::new(),
        })
    }

    /// Upstream: `cpu_gguf.zig:109  pub fn config`.
    ///
    /// # Errors
    /// The tiny config's token refusals.
    pub fn config(&self) -> Result<Config, Error> {
        cpu_gguf_config::tiny(self.source.document())
    }

    /// Upstream: `cpu_gguf.zig:112  pub fn view`.
    ///
    /// # Errors
    /// The source view's lookup refusal.
    pub fn view(&self, key: &str) -> Result<View<'_>, Error> {
        views::resolve(self.source.document(), &self.plan, key)
    }

    /// Upstream: `cpu_gguf.zig:115  pub fn values`.
    ///
    /// # Errors
    /// Shape, view, decode and joined-MLA refusals.
    pub fn values(&mut self, key: &str, shape: &[usize]) -> Result<&[f32], Error> {
        if self.cached_values.contains_key(key) {
            let entry = &self.cached_values[key];
            if shape.len() != entry.rank as usize
                || shape != &entry.shape[..entry.rank as usize]
            {
                return Err(Error::BadLingGgufTensorShape);
            }
            return Ok(entry.data.as_slice());
        }
        let v = self.view(key)?;
        let data: Vec<f32> = if v.name.role != names::Role::MlaKeyTransposed {
            cpu_gguf_values::small(&v, shape)?
        } else {
            if shape != [4096, 512] {
                return Err(Error::BadLingGgufTensorShape);
            }
            let prefix = "model.layers.";
            let tail = key
                .strip_prefix(prefix)
                .ok_or(Error::MissingLingGgufTensor)?;
            let end = tail.find('.').ok_or(Error::MissingLingGgufTensor)?;
            let layer: usize = tail[..end]
                .parse()
                .map_err(|_| Error::MissingLingGgufTensor)?;
            if layer >= 24 || layer % 4 != 3 {
                return Err(Error::BadLingGgufTensorShape);
            }
            let name = format!("blk.{layer}.attn_v_b.weight");
            let value = self
                .source
                .document()
                .get_tensor(name.as_bytes())
                .ok_or(Error::MissingLingGgufTensor)?;
            cpu_gguf_values::join_mla(&v.tensor, &value)?
        };
        if shape.len() <= 4 {
            let mut stored_shape = [0usize; 4];
            stored_shape[..shape.len()].copy_from_slice(shape);
            self.cached_values.insert(
                key.to_owned(),
                CachedValue {
                    data,
                    rank: shape.len() as u8,
                    shape: stored_shape,
                },
            );
            return Ok(self
                .cached_values
                .get(key)
                .expect("inserted just above")
                .data
                .as_slice());
        }
        // The port cannot return a reference to a local; cache under the key
        // even for a rank outside the stored shape (upstream keeps the data
        // in the arena).
        self.cached_values.insert(
            key.to_owned(),
            CachedValue {
                data,
                rank: 0,
                shape: [0; 4],
            },
        );
        Ok(self
            .cached_values
            .get(key)
            .expect("inserted just above")
            .data
            .as_slice())
    }

    fn validate_matrix(&mut self, key: &str, width: usize, n: usize) -> Result<(), Error> {
        let t = tensor_view(self.source.document(), &self.plan, key, width, n)?;
        if t.kind != TensorKind::F32 && !self.validated.contains(key) {
            g::affine::validate(t.kind, t.bytes).map_err(|_| Error::NonFiniteQuantScale)?;
            self.validated.insert(key.to_owned());
        }
        Ok(())
    }

    /// A matrix view whose quantized scales have been validated once.
    ///
    /// Upstream: `cpu_gguf.zig:148  fn matrix`.
    ///
    /// # Errors
    /// Matrix shape, source lookup or quant validation refusals.
    pub fn matrix(&mut self, key: &str, width: usize, n: usize) -> Result<g::Tensor<'_>, Error> {
        self.validate_matrix(key, width, n)?;
        tensor_view(self.source.document(), &self.plan, key, width, n)
    }

    /// Upstream: `cpu_gguf.zig:159  pub fn workers`.
    ///
    /// # Errors
    /// [`Error::CpuThreadCount`] outside 1..=8.
    pub fn workers(&self, threads: usize) -> Result<Pool, Error> {
        Pool::create(threads)
    }

    /// Upstream: `cpu_gguf.zig:171  pub fn project`.
    ///
    /// # Errors
    /// Matrix, thread and projection refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        key: &str,
        input: &[f32],
        output: &mut [f32],
        count: usize,
        width: usize,
        n: usize,
        rounded: bool,
        threads: usize,
    ) -> Result<(), Error> {
        let t = self.matrix(key, width, n)?;
        if threads > 1 {
            let pool = Pool::create(threads)?;
            return pool.project(&t, input, output, count, rounded);
        }
        gguf_rows::project_validated_on(&t, input, output, count, rounded, 1)
    }

    /// One row's routed experts on the workers; `out` holds each result,
    /// `hidden` values apiece, in `ids` order.
    ///
    /// Upstream: `cpu_gguf.zig:177  pub fn projectExperts`.
    ///
    /// # Errors
    /// Matrix, expert-list, thread and projection refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn project_experts(
        &mut self,
        prefix: &str,
        ids: &[u32],
        x: &[f32],
        out: &mut [f32],
        hidden: usize,
        inter: usize,
        limit: f32,
        threads: usize,
    ) -> Result<(), Error> {
        if ids.len() > 16 || out.len() != ids.len() * hidden {
            return Err(Error::BadLingGgufMatrix);
        }
        let pool = self.workers(threads)?;
        for (j, &id) in ids.iter().enumerate() {
            let gate_key = format!("{prefix}experts.{id}.gate_proj.weight");
            let up_key = format!("{prefix}experts.{id}.up_proj.weight");
            let down_key = format!("{prefix}experts.{id}.down_proj.weight");
            // Validate each matrix (and its scales) before taking immutable
            // views of the mapping.
            self.validate_matrix(&gate_key, hidden, inter)?;
            self.validate_matrix(&up_key, hidden, inter)?;
            self.validate_matrix(&down_key, inter, hidden)?;
            let doc = self.source.document();
            let gate = tensor_view(doc, &self.plan, &gate_key, hidden, inter)?;
            let up = tensor_view(doc, &self.plan, &up_key, hidden, inter)?;
            let down = tensor_view(doc, &self.plan, &down_key, inter, hidden)?;
            let mut expert = Expert {
                gate,
                up,
                down,
                out: &mut out[j * hidden..][..hidden],
            };
            Pool::expert(&mut expert, x, hidden, inter, limit)?;
        }
        let _ = pool;
        Ok(())
    }

    /// Upstream: `cpu_gguf.zig:189  pub fn embed`.
    ///
    /// # Errors
    /// The embedding lookup/decode refusals.
    pub fn embed(&self, ids: &[u32], output: &mut [f32]) -> Result<(), Error> {
        cpu_gguf_values::embedding(self.source.document(), ids, output)
    }

    /// Upstream: `cpu_gguf.zig:192  pub fn close`.
    pub fn close(&mut self) {
        self.cached_values.clear();
        self.validated.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::gguf::Limits;

    /// Mirrors `cpu_gguf.zig:196  test "Ling GGUF source views refuse wrong dimensions and quantized small tensors"`.
    #[test]
    fn ling_gguf_source_views_refuse_wrong_dimensions_and_quantized_small_tensors() {
        let n = names::Name {
            source: "matrix".to_owned(),
            native: "matrix".to_owned(),
            role: names::Role::Matrix,
            rank: 2,
            dims: [1536, 512, 1],
        };
        let mut t = g::Tensor {
            name: b"matrix",
            kind: TensorKind::Q4K,
            rank: 2,
            shape: [1536, 512, 1, 1],
            offset: 0,
            len: 0,
            bytes: &[],
        };
        check_tensor(t, &n).unwrap();
        t.shape[1] = 511;
        assert_eq!(
            Err(Error::BadLingGgufTensorShape),
            check_tensor(t, &n)
        );
        let gain = names::Name {
            source: "gain".to_owned(),
            native: "gain".to_owned(),
            role: names::Role::Vector,
            rank: 1,
            dims: [1536, 1, 1],
        };
        t = g::Tensor {
            name: b"gain",
            kind: TensorKind::Q4K,
            rank: 1,
            shape: [1536, 1, 1, 1],
            offset: 0,
            len: 0,
            bytes: &[],
        };
        assert_eq!(
            Err(Error::UnsupportedLingGgufSmallType),
            check_tensor(t, &gain)
        );
        t.kind = TensorKind::F32;
        check_tensor(t, &gain).unwrap();
    }

    // ---- Refusal tests (cpu_gguf_refusal_test.zig) ----

    #[derive(Clone)]
    enum Val {
        Str(String),
        U32(u32),
        I32(i32),
        F32(f32),
        Bool(bool),
    }

    #[derive(Clone)]
    struct MetaOpts {
        arch: Option<Val>,
        block_count: Val,
        rope_freq_base: Val,
        safe_gate: Val,
        tokens_len: u64,
        kv_mode: KvMode,
        clamp_exp: bool,
        clamp_shexp: bool,
        eos: Option<Val>,
        bos: Option<Val>,
    }

    impl Default for MetaOpts {
        fn default() -> Self {
            MetaOpts {
                arch: Some(Val::Str("bailingmoe3".to_owned())),
                block_count: Val::U32(24),
                rope_freq_base: Val::F32(6_000_000.0),
                safe_gate: Val::Bool(true),
                tokens_len: 157_184,
                kv_mode: KvMode::Valid,
                clamp_exp: false,
                clamp_shexp: false,
                eos: Some(Val::U32(157_152)),
                bos: None,
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum KvMode {
        Valid,
        Missing,
        Scalar,
        ShortLen,
        BadPattern,
        StringElems,
    }

    trait LeBytes {
        fn le_bytes(&self) -> Vec<u8>;
    }

    impl LeBytes for u32 {
        fn le_bytes(&self) -> Vec<u8> {
            self.to_le_bytes().to_vec()
        }
    }

    impl LeBytes for i32 {
        fn le_bytes(&self) -> Vec<u8> {
            self.to_le_bytes().to_vec()
        }
    }

    impl LeBytes for u64 {
        fn le_bytes(&self) -> Vec<u8> {
            self.to_le_bytes().to_vec()
        }
    }

    fn append_int<T: LeBytes>(buf: &mut Vec<u8>, v: T) {
        buf.extend_from_slice(&v.le_bytes());
    }

    fn append_str(buf: &mut Vec<u8>, s: &str) {
        append_int(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    fn kind_id(k: MetadataKind) -> u32 {
        match k {
            MetadataKind::Uint8 => 0,
            MetadataKind::Int8 => 1,
            MetadataKind::Uint16 => 2,
            MetadataKind::Int16 => 3,
            MetadataKind::Uint32 => 4,
            MetadataKind::Int32 => 5,
            MetadataKind::Float32 => 6,
            MetadataKind::Boolean => 7,
            MetadataKind::String => 8,
            MetadataKind::Array => 9,
            MetadataKind::Uint64 => 10,
            MetadataKind::Int64 => 11,
            MetadataKind::Float64 => 12,
        }
    }

    fn append_kv(buf: &mut Vec<u8>, key: &str, v: &Val) {
        append_str(buf, key);
        match v {
            Val::Str(s) => {
                append_int(buf, kind_id(MetadataKind::String));
                append_str(buf, s);
            }
            Val::U32(x) => {
                append_int(buf, kind_id(MetadataKind::Uint32));
                append_int(buf, *x);
            }
            Val::I32(x) => {
                append_int(buf, kind_id(MetadataKind::Int32));
                append_int(buf, *x);
            }
            Val::F32(x) => {
                append_int(buf, kind_id(MetadataKind::Float32));
                append_int(buf, x.to_bits());
            }
            Val::Bool(b) => {
                append_int(buf, kind_id(MetadataKind::Boolean));
                buf.push(u8::from(*b));
            }
        }
    }

    fn build_metadata_gguf(opts: &MetaOpts) -> Vec<u8> {
        let mut kvs = Vec::new();
        let mut count: u64 = 0;
        if let Some(v) = &opts.arch {
            append_kv(&mut kvs, "general.architecture", v);
            count += 1;
        }
        append_kv(&mut kvs, "bailingmoe3.block_count", &opts.block_count);
        count += 1;
        let ints = [
            ("embedding_length", 1536u32),
            ("feed_forward_length", 4608),
            ("attention.head_count", 16),
            ("expert_count", 128),
            ("expert_used_count", 8),
            ("expert_group_count", 8),
            ("expert_group_used_count", 4),
            ("expert_gating_func", 2),
            ("vocab_size", 157184),
            ("ssm.conv_kernel", 4),
            ("kda.head_dim", 128),
            ("attention.q_lora_rank", 256),
            ("attention.kv_lora_rank", 512),
            ("rope.dimension_count", 64),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("leading_dense_block_count", 1),
            ("context_length", 131072),
            ("attention.key_length_mla", 192),
            ("attention.value_length_mla", 128),
            ("expert_shared_count", 1),
        ];
        for (name, value) in ints {
            append_kv(
                &mut kvs,
                &format!("bailingmoe3.{name}"),
                &Val::U32(value),
            );
            count += 1;
        }
        append_kv(
            &mut kvs,
            "bailingmoe3.rope.freq_base",
            &opts.rope_freq_base,
        );
        count += 1;
        for (name, value) in [
            ("attention.layer_norm_rms_epsilon", 0.000_001f32),
            ("kda.gate_lower_bound", -5.0f32),
            ("expert_weights_scale", 2.5f32),
        ] {
            append_kv(
                &mut kvs,
                &format!("bailingmoe3.{name}"),
                &Val::F32(value),
            );
            count += 1;
        }
        append_kv(&mut kvs, "bailingmoe3.kda.safe_gate", &opts.safe_gate);
        append_kv(&mut kvs, "bailingmoe3.expert_weights_norm", &Val::Bool(true));
        count += 2;
        match opts.kv_mode {
            KvMode::Missing => {}
            KvMode::Scalar => {
                append_kv(
                    &mut kvs,
                    "bailingmoe3.attention.head_count_kv",
                    &Val::U32(16),
                );
                count += 1;
            }
            KvMode::Valid | KvMode::ShortLen | KvMode::BadPattern => {
                let len: u64 = if opts.kv_mode == KvMode::ShortLen {
                    23
                } else {
                    24
                };
                append_str(&mut kvs, "bailingmoe3.attention.head_count_kv");
                append_int(&mut kvs, kind_id(MetadataKind::Array));
                append_int(&mut kvs, kind_id(MetadataKind::Uint32));
                append_int(&mut kvs, len);
                for layer in 0..len {
                    let mut val: u32 = if layer % 4 == 3 { 1 } else { 0 };
                    if opts.kv_mode == KvMode::BadPattern && layer == 0 {
                        val = 1;
                    }
                    append_int(&mut kvs, val);
                }
                count += 1;
            }
            KvMode::StringElems => {
                append_str(&mut kvs, "bailingmoe3.attention.head_count_kv");
                append_int(&mut kvs, kind_id(MetadataKind::Array));
                append_int(&mut kvs, kind_id(MetadataKind::String));
                append_int(&mut kvs, 24u64);
                for _ in 0..24 {
                    append_str(&mut kvs, "0");
                }
                count += 1;
            }
        }
        append_str(&mut kvs, "tokenizer.ggml.tokens");
        append_int(&mut kvs, kind_id(MetadataKind::Array));
        append_int(&mut kvs, kind_id(MetadataKind::String));
        append_int(&mut kvs, opts.tokens_len);
        kvs.resize(kvs.len() + opts.tokens_len as usize * 8, 0);
        count += 1;
        if opts.clamp_exp {
            append_kv(&mut kvs, "bailingmoe3.swiglu_clamp_exp", &Val::F32(7.0));
            count += 1;
        }
        if opts.clamp_shexp {
            append_kv(
                &mut kvs,
                "bailingmoe3.swiglu_clamp_shexp",
                &Val::F32(7.0),
            );
            count += 1;
        }
        if let Some(v) = &opts.eos {
            append_kv(&mut kvs, "tokenizer.ggml.eos_token_id", v);
            count += 1;
        }
        if let Some(v) = &opts.bos {
            append_kv(&mut kvs, "tokenizer.ggml.bos_token_id", v);
            count += 1;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        append_int(&mut out, 3u32);
        append_int(&mut out, 0u64);
        append_int(&mut out, count);
        out.extend_from_slice(&kvs);
        let aligned = out.len().div_ceil(32) * 32;
        out.resize(aligned, 0);
        out
    }

    fn parse_and_check_meta(opts: &MetaOpts) -> Result<(), Error> {
        let bytes = build_metadata_gguf(opts);
        let doc = g::Document::parse(&bytes, Limits::default())
            .map_err(|_| Error::BadLingGgufContainer)?;
        validate_metadata(&doc)
    }

    fn parse_and_check_config(opts: &MetaOpts) -> Result<Config, Error> {
        let bytes = build_metadata_gguf(opts);
        let doc = g::Document::parse(&bytes, Limits::default())
            .map_err(|_| Error::BadLingGgufContainer)?;
        validate_metadata(&doc)?;
        cpu_gguf_config::tiny(&doc)
    }

    /// Mirrors `cpu_gguf_refusal_test.zig:164  test "Ling GGUF refuses wrong architecture and wrong geometry"`.
    #[test]
    fn ling_gguf_refuses_wrong_architecture_and_wrong_geometry() {
        parse_and_check_config(&MetaOpts::default()).unwrap();
        assert_eq!(
            Err(Error::MissingLingGgufMetadata),
            parse_and_check_meta(&MetaOpts {
                arch: None,
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufArchitecture),
            parse_and_check_meta(&MetaOpts {
                arch: Some(Val::Str("llama".to_owned())),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufArchitecture),
            parse_and_check_meta(&MetaOpts {
                arch: Some(Val::U32(1)),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufGeometry),
            parse_and_check_meta(&MetaOpts {
                block_count: Val::U32(23),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::BadLingGgufMetadata),
            parse_and_check_meta(&MetaOpts {
                block_count: Val::I32(24),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufGeometry),
            parse_and_check_meta(&MetaOpts {
                rope_freq_base: Val::F32(10_000.0),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufGeometry),
            parse_and_check_meta(&MetaOpts {
                rope_freq_base: Val::F32(f32::NAN),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufGeometry),
            parse_and_check_meta(&MetaOpts {
                safe_gate: Val::Bool(false),
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufGeometry),
            parse_and_check_meta(&MetaOpts {
                tokens_len: 157_183,
                ..Default::default()
            })
        );
        // Verify File.open itself refuses wrong architecture end-to-end on disk.
        let bad = build_metadata_gguf(&MetaOpts {
            arch: Some(Val::Str("qwen2".to_owned())),
            ..Default::default()
        });
        let path = std::env::temp_dir().join(format!(
            "tf-l1509-bad-arch-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bad).unwrap();
        let got = File::open(&path).err();
        let _ = std::fs::remove_file(&path);
        assert_eq!(Some(Error::UnsupportedLingGgufArchitecture), got);
    }

    /// Mirrors `cpu_gguf_refusal_test.zig:211  test "Ling GGUF refuses malformed KV-head metadata and forbidden clamps"`.
    #[test]
    fn ling_gguf_refuses_malformed_kv_head_metadata_and_forbidden_clamps() {
        assert_eq!(
            Err(Error::MissingLingGgufMetadata),
            parse_and_check_meta(&MetaOpts {
                kv_mode: KvMode::Missing,
                ..Default::default()
            })
        );
        for mode in [KvMode::Scalar, KvMode::ShortLen, KvMode::BadPattern] {
            assert_eq!(
                Err(Error::UnsupportedLingGgufGeometry),
                parse_and_check_meta(&MetaOpts {
                    kv_mode: mode,
                    ..Default::default()
                })
            );
        }
        assert_eq!(
            Err(Error::MetadataTypeMismatch),
            parse_and_check_meta(&MetaOpts {
                kv_mode: KvMode::StringElems,
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufClamp),
            parse_and_check_meta(&MetaOpts {
                clamp_exp: true,
                ..Default::default()
            })
        );
        assert_eq!(
            Err(Error::UnsupportedLingGgufClamp),
            parse_and_check_meta(&MetaOpts {
                clamp_shexp: true,
                ..Default::default()
            })
        );
    }

    /// Mirrors `cpu_gguf_refusal_test.zig:225  test "Ling GGUF config refuses missing or invalid EOS and BOS tokens"`.
    #[test]
    fn ling_gguf_config_refuses_missing_or_invalid_eos_and_bos_tokens() {
        assert_eq!(
            Err(Error::MissingLingGgufEos),
            parse_and_check_config(&MetaOpts {
                eos: None,
                ..Default::default()
            })
            .map(|_| ())
        );
        assert_eq!(
            Err(Error::BadLingGgufToken),
            parse_and_check_config(&MetaOpts {
                eos: Some(Val::U32(157_184)),
                ..Default::default()
            })
            .map(|_| ())
        );
        assert_eq!(
            Err(Error::MetadataTypeMismatch),
            parse_and_check_config(&MetaOpts {
                eos: Some(Val::Str("eos".to_owned())),
                ..Default::default()
            })
            .map(|_| ())
        );
        assert_eq!(
            Err(Error::MetadataTypeMismatch),
            parse_and_check_config(&MetaOpts {
                eos: Some(Val::I32(-1)),
                ..Default::default()
            })
            .map(|_| ())
        );
        assert_eq!(
            Err(Error::BadLingGgufToken),
            parse_and_check_config(&MetaOpts {
                bos: Some(Val::U32(157_184)),
                ..Default::default()
            })
            .map(|_| ())
        );
    }

    fn one_tensor_gguf(extra: bool) -> Vec<u8> {
        let count: u64 = if extra { 2 } else { 1 };
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        append_int(&mut out, 3u32);
        append_int(&mut out, count);
        append_int(&mut out, 0u64);
        let names: &[&str] = if extra {
            &["blk.0.attn_norm.weight", "blk.0.extra.weight"]
        } else {
            &["blk.0.attn_norm.weight"]
        };
        for (i, name) in names.iter().enumerate() {
            append_str(&mut out, name);
            append_int(&mut out, 1u32); // rank
            append_int(&mut out, 4u64); // dim
            append_int(&mut out, 0u32); // F32
            append_int(&mut out, 32u64 * i as u64); // offset
        }
        let pad = (32 - out.len() % 32) % 32;
        out.resize(out.len() + pad, 0);
        out.resize(out.len() + 32 * count as usize, 0);
        out
    }

    /// Adapted from `cpu_gguf_refusal_test.zig:252  test "Ling GGUF refuses missing and extra tensors against the tiny tensor plan"`:
    /// the port parses serialized bytes, so a one-tensor plan keeps the data
    /// small while still exercising missing, extra and baseline validation.
    #[test]
    fn ling_gguf_refuses_missing_and_extra_tensors() {
        let plan = [names::Name {
            source: "blk.0.attn_norm.weight".to_owned(),
            native: "model.layers.0.input_layernorm.weight".to_owned(),
            role: names::Role::Matrix,
            rank: 1,
            dims: [4, 1, 1],
        }];
        let base = one_tensor_gguf(false);
        let doc = g::Document::parse(&base, Limits::default()).unwrap();
        validate_tensors(&doc, &plan).unwrap();

        let missing_bytes = {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            append_int(&mut out, 3u32);
            append_int(&mut out, 0u64);
            append_int(&mut out, 0u64);
            let pad = (32 - out.len() % 32) % 32;
            out.resize(out.len() + pad + 32, 0);
            out
        };
        let missing = g::Document::parse(&missing_bytes, Limits::default()).unwrap();
        assert_eq!(
            Err(Error::MissingLingGgufTensor),
            validate_tensors(&missing, &plan)
        );
        let extra_bytes = one_tensor_gguf(true);
        let extra = g::Document::parse(&extra_bytes, Limits::default()).unwrap();
        assert_eq!(
            Err(Error::UnexpectedLingGgufTensor),
            validate_tensors(&extra, &plan)
        );
    }
}
