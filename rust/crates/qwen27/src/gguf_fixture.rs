//! Independent serialized family fixture; dimensions stay small while
//! DeltaNet and attention retain their head widths.
//!
//! Port of `zig/src/families/qwen27/gguf_fixture.zig` (195 lines). Test-only.

use tensorfold_core::gguf::{MetadataKind, TensorKind, Value};

/// A local fixed-capacity serialized container writer, byte-identical to
/// `core/gguf_test_fixture.zig` (the core port's fixture is cfg(test)-only and
/// not visible to this crate's tests).
pub struct Fixture {
    pub bytes: [u8; 16384],
    pub len: usize,
}

pub trait Int: Copy {
    fn write(self, out: &mut [u8]);
}
macro_rules! ints {
    ($($t:ty),*) => {$(
        impl Int for $t {
            fn write(self, out: &mut [u8]) {
                let b = self.to_le_bytes();
                out[..b.len()].copy_from_slice(&b);
            }
        }
    )*};
}
ints!(u8, u32, i32, u64);

impl Fixture {
    pub fn init(nt: u64, nk: u64) -> Fixture {
        let mut f = Fixture { bytes: [0; 16384], len: 0 };
        f.put(b"GGUF");
        f.int(3u32);
        f.int(nt);
        f.int(nk);
        f
    }
    pub fn slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
    pub fn put(&mut self, x: &[u8]) {
        self.bytes[self.len..self.len + x.len()].copy_from_slice(x);
        self.len += x.len();
    }
    pub fn int<T: Int>(&mut self, x: T) {
        let at = self.len;
        self.set(at, x);
        self.len += std::mem::size_of::<T>();
    }
    pub fn set<T: Int>(&mut self, at: usize, x: T) {
        x.write(&mut self.bytes[at..]);
    }
    pub fn string(&mut self, x: &[u8]) {
        self.int(x.len() as u64);
        self.put(x);
    }
    pub fn kv(&mut self, key: &[u8], v: Value<'_>) {
        self.string(key);
        let tag: u32 = match v {
            Value::Uint8(_) => 0,
            Value::Int8(_) => 1,
            Value::Uint16(_) => 2,
            Value::Int16(_) => 3,
            Value::Uint32(_) => 4,
            Value::Int32(_) => 5,
            Value::Float32(_) => 6,
            Value::Boolean(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::Uint64(_) => 10,
            Value::Int64(_) => 11,
            Value::Float64(_) => 12,
        };
        self.int(tag);
        match v {
            Value::String(x) => self.string(x),
            Value::Float32(x) => self.int(x.to_bits()),
            Value::Float64(x) => self.int(x.to_bits()),
            Value::Boolean(x) => self.int(u8::from(x)),
            Value::Uint32(x) => self.int(x),
            _ => unreachable!(),
        }
    }
    pub fn array(&mut self, key: &[u8], kind: MetadataKind, n: u64) {
        self.string(key);
        self.int(9u32);
        self.int(kind as u32);
        self.int(n);
    }
    pub fn tensor(&mut self, name: &[u8], shape: &[u64], kind: TensorKind, offset: u64) {
        self.string(name);
        self.int(shape.len() as u32);
        for d in shape {
            self.int(*d);
        }
        self.int(kind as u32);
        self.int(offset);
    }
    pub fn finish(&mut self, alignment: usize, data: usize) {
        self.len = self.len.div_ceil(alignment) * alignment;
        for (i, v) in self.bytes[self.len..self.len + data].iter_mut().enumerate() {
            *v = (i.wrapping_mul(37).wrapping_add(13)) as u8;
        }
        self.len += data;
    }
}

pub const JSON: &str = r#"{"model_type":"qwen3_5","hidden_size":256,"intermediate_size":256,"num_hidden_layers":4,"vocab_size":32,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":256,"linear_num_key_heads":1,"linear_num_value_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":0.000001,"partial_rotary_factor":0.25,"rope_theta":10000000,"full_attention_interval":4,"max_position_embeddings":262144,"eos_token_id":2}"#;

pub struct Record {
    pub source: &'static str,
    pub native: &'static str,
    pub dims: &'static [u64],
    pub matrix: bool,
}

pub const GLOBALS: [Record; 3] = [
    Record { source: "token_embd.weight", native: "model.embed_tokens.weight", dims: &[256, 32], matrix: true },
    Record { source: "output.weight", native: "lm_head.weight", dims: &[256, 32], matrix: true },
    Record { source: "output_norm.weight", native: "model.norm.weight", dims: &[256], matrix: false },
];

pub const COMMON: [Record; 5] = [
    Record { source: "attn_norm.weight", native: "input_layernorm.weight", dims: &[256], matrix: false },
    Record { source: "post_attention_norm.weight", native: "post_attention_layernorm.weight", dims: &[256], matrix: false },
    Record { source: "ffn_gate.weight", native: "mlp.gate_proj.weight", dims: &[256, 256], matrix: true },
    Record { source: "ffn_up.weight", native: "mlp.up_proj.weight", dims: &[256, 256], matrix: true },
    Record { source: "ffn_down.weight", native: "mlp.down_proj.weight", dims: &[256, 256], matrix: true },
];

pub const LINEAR: [Record; 9] = [
    Record { source: "attn_qkv.weight", native: "linear_attn.in_proj_qkv.weight", dims: &[256, 2304], matrix: true },
    Record { source: "attn_gate.weight", native: "linear_attn.in_proj_z.weight", dims: &[256, 2048], matrix: true },
    Record { source: "ssm_alpha.weight", native: "linear_attn.in_proj_a.weight", dims: &[256, 16], matrix: true },
    Record { source: "ssm_beta.weight", native: "linear_attn.in_proj_b.weight", dims: &[256, 16], matrix: true },
    Record { source: "ssm_out.weight", native: "linear_attn.out_proj.weight", dims: &[2048, 256], matrix: true },
    Record { source: "ssm_conv1d.weight", native: "linear_attn.conv1d.weight", dims: &[4, 2304], matrix: false },
    Record { source: "ssm_a", native: "linear_attn.A_log", dims: &[16], matrix: false },
    Record { source: "ssm_dt.bias", native: "linear_attn.dt_bias", dims: &[16], matrix: false },
    Record { source: "ssm_norm.weight", native: "linear_attn.norm.weight", dims: &[128], matrix: false },
];

pub const ATTENTION: [Record; 6] = [
    Record { source: "attn_q.weight", native: "self_attn.q_proj.weight", dims: &[256, 512], matrix: true },
    Record { source: "attn_k.weight", native: "self_attn.k_proj.weight", dims: &[256, 256], matrix: true },
    Record { source: "attn_v.weight", native: "self_attn.v_proj.weight", dims: &[256, 256], matrix: true },
    Record { source: "attn_output.weight", native: "self_attn.o_proj.weight", dims: &[256, 256], matrix: true },
    Record { source: "attn_q_norm.weight", native: "self_attn.q_norm.weight", dims: &[256], matrix: false },
    Record { source: "attn_k_norm.weight", native: "self_attn.k_norm.weight", dims: &[256], matrix: false },
];

const COUNT: usize = GLOBALS.len() + 4 * COMMON.len() + 3 * LINEAR.len() + ATTENTION.len();

struct Writer {
    f: Fixture,
    metadata: u64,
    data: usize,
    kinds: [TensorKind; COUNT],
    lengths: [usize; COUNT],
    offsets: [usize; COUNT],
    used: usize,
}

impl Writer {
    fn new() -> Writer {
        Writer {
            f: Fixture::init(COUNT as u64, 0),
            metadata: 0,
            data: 0,
            kinds: [TensorKind::F32; COUNT],
            lengths: [0; COUNT],
            offsets: [0; COUNT],
            used: 0,
        }
    }

    fn kv(&mut self, key: &str, value: Value<'_>) {
        self.metadata += 1;
        self.f.kv(key.as_bytes(), value);
    }

    fn array(&mut self, key: &str, kind: MetadataKind, n: usize) {
        self.metadata += 1;
        self.f.array(key.as_bytes(), kind, n as u64);
    }

    fn tensor(&mut self, layer: Option<usize>, r: &Record, kind: TensorKind) {
        let source = match layer {
            Some(l) => format!("blk.{l}.{}", r.source),
            None => r.source.to_owned(),
        };
        let k = if r.matrix { kind } else { TensorKind::F32 };
        let mut elements = 1usize;
        for d in r.dims {
            elements *= *d as usize;
        }
        let block = k.block();
        let len = elements / block.values * block.bytes;
        self.data = self.data.div_ceil(32) * 32;
        self.offsets[self.used] = self.data;
        self.lengths[self.used] = len;
        self.kinds[self.used] = k;
        self.used += 1;
        self.f.tensor(source.as_bytes(), r.dims, k, self.data as u64);
        self.data += len;
    }
}

/// Serialize the fixture image at one quantization kind and architecture
/// (gguf_fixture.zig:133 `image`).
pub fn image(kind: TensorKind, arch: &str) -> Vec<u8> {
    let mut w = Writer::new();
    w.kv("general.architecture", Value::String(arch.as_bytes()));
    let ints = [
        ("block_count", 4),
        ("context_length", 262144),
        ("embedding_length", 256),
        ("feed_forward_length", 256),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("rope.dimension_count", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 16),
        ("ssm.inner_size", 2048),
        ("full_attention_interval", 4),
    ];
    for (name, value) in ints {
        w.kv(&format!("{arch}.{name}"), Value::Uint32(value));
    }
    w.kv(&format!("{arch}.rope.freq_base"), Value::Float32(10000000.0));
    w.kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), Value::Float32(1e-6));
    w.array(&format!("{arch}.rope.dimension_sections"), MetadataKind::Int32, 4);
    for x in [11i32, 11, 10, 0] {
        w.f.int(x);
    }
    w.array(&format!("{arch}.attention.recurrent_layers"), MetadataKind::Boolean, 4);
    for x in [1u8, 1, 1, 0] {
        w.f.int(x);
    }
    w.kv("tokenizer.ggml.eos_token_id", Value::Uint32(2));
    w.array("tokenizer.ggml.tokens", MetadataKind::String, 32);
    for _ in 0..32 {
        w.f.string(b"x");
    }
    w.f.set(16, w.metadata);
    for r in &GLOBALS {
        w.tensor(None, r, kind);
    }
    for l in 0..4 {
        for r in &COMMON {
            w.tensor(Some(l), r, kind);
        }
        if l == 3 {
            for r in &ATTENTION {
                w.tensor(Some(l), r, kind);
            }
        } else {
            for r in &LINEAR {
                w.tensor(Some(l), r, kind);
            }
        }
    }
    w.f.finish(32, 0);
    let mut out = vec![0u8; w.f.len + w.data];
    out[..w.f.len].copy_from_slice(w.f.slice());
    for (i, (&k, (&offset, &len))) in w
        .kinds
        .iter()
        .zip(w.offsets.iter().zip(w.lengths.iter()))
        .enumerate()
    {
        let bytes = &mut out[w.f.len + offset..w.f.len + offset + len];
        match k {
            TensorKind::F32 => {
                for chunk in bytes.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&1.0001f32.to_le_bytes());
                }
            }
            TensorKind::F16 => {
                for chunk in bytes.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&0x3c01u16.to_le_bytes());
                }
            }
            TensorKind::Bf16 => {
                for chunk in bytes.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&0x3f81u16.to_le_bytes());
                }
            }
            TensorKind::Q8_1 | TensorKind::Q8K | TensorKind::I8 => bytes.fill(0x55),
            _ => {
                let geo = tensorfold_core::gguf_repack_ref::geometry(k);
                bytes.fill(0x55);
                for block in 0..len / geo.bytes {
                    for (j, &at) in geo.halves.iter().enumerate() {
                        let half = if j == 0 {
                            0x3c01u16 + i as u16
                        } else {
                            0x2801
                        };
                        bytes[block * geo.bytes + at..][..2]
                            .copy_from_slice(&half.to_le_bytes());
                    }
                }
            }
        }
    }
    out
}
