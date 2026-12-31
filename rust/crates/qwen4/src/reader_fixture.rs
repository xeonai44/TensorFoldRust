//! A synthetic safetensors file exercises the real read-only checkpoint and
//! PLE constant admission.
//!
//! Port of `zig/src/families/qwen4/reader_fixture.zig` (155 lines): the
//! test-only writer of the weight census in a temp directory. Labelled
//! adaptation: owned `Vec` items and `std::fs` replace the Zig arena and
//! `std.Io.Dir`; the generated tensor payloads, dtype spellings, shapes and
//! header layout are byte-for-byte the same.

use crate::config::Config;
use crate::quant::Format;
use crate::weights::{self, PackedPle, Role, Shape, SharedExpert, Sink, Want};
use std::path::Path;
use tensorfold_core::quant::convert;
use tensorfold_flashnext::ngram_geometry as ngram;

pub struct Item {
    pub name: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
    pub dtype: &'static str,
}

/// The CPU math fixture's deterministic tensor payload
/// (`zig/tests/qwen4/math.zig:29 source`).
fn source(name: &str, n: usize, norm_weight: bool, gated_norm: bool) -> Vec<u16> {
    let mut hash: u32 = 2_166_136_261;
    for &byte in name.as_bytes() {
        hash = (hash ^ u32::from(byte)).wrapping_mul(16_777_619);
    }
    (0..n)
        .map(|i| {
            let i = i as u64;
            let code = (u64::from(hash) + 17 * i + 3 * i * i) % 31;
            let x = (code as i64 - 15) as f32 / if norm_weight { 512.0 } else { 128.0 };
            convert::bf16(x + if gated_norm { 1.0 } else { 0.0 })
        })
        .collect()
}

struct SinkState<'a> {
    c: &'a Config,
    broken: bool,
    nonzero: bool,
    f32_vectors: bool,
    list: Vec<Item>,
}

impl SinkState<'_> {
    fn item(&mut self, stem: &str, tail: &str, shape: Shape, dtype: &'static str, bytes: Vec<u8>) {
        self.list.push(Item {
            name: format!("{stem}.{tail}"),
            shape: shape.dims[..shape.rank as usize].to_vec(),
            bytes,
            dtype,
        });
    }

    fn packed_matrix(&mut self, name: &str, w: Want) -> Result<(), weights::WeightsError> {
        let n = w.shape.dims[0];
        let k = w.shape.dims[1];
        let f = w.recipe.format;
        let mlx = f == Format::Mlx4 || f == Format::Mlx8;
        let len = n * k
            / if f == Format::Mlx4 || f == Format::Nvfp4 {
                2
            } else {
                1
            };
        let fill = match f {
            Format::Mlx4 => 0x11,
            Format::Mlx8 => 1,
            Format::Fp8 => 0x38,
            _ => 0x22,
        };
        let bytes = vec![fill; len];
        let mut shape = w.shape;
        shape.dims[1] = if mlx {
            k / if f == Format::Mlx4 { 8 } else { 4 }
        } else if f == Format::Nvfp4 {
            k / 2
        } else {
            k
        };
        let dtype = if mlx {
            "U32"
        } else if f == Format::Fp8 {
            "F8_E4M3"
        } else {
            "U8"
        };
        self.item(name, "weight", shape, dtype, bytes);
        if mlx {
            let scale_len = n * (k / w.recipe.group) * 2;
            let mut sc = vec![0u8; scale_len];
            let mut bi = vec![0u8; scale_len];
            for i in 0..scale_len / 2 {
                sc[2 * i..][..2].copy_from_slice(&0x3f80u16.to_le_bytes());
                bi[2 * i..][..2].copy_from_slice(&0xbf00u16.to_le_bytes());
            }
            shape.dims[1] = k / w.recipe.group;
            self.item(name, "scales", shape, "BF16", sc);
            self.item(name, "biases", shape, "BF16", bi);
        } else {
            if f == Format::Nvfp4 {
                let sc = vec![0x38u8; n * (k / 16)];
                shape.dims[1] = k / 16;
                self.item(name, "weight_scale", shape, "F8_E4M3", sc);
            }
            let global = 0.5f32.to_le_bytes().to_vec();
            self.item(
                name,
                if f == Format::Fp8 {
                    "weight_scale"
                } else {
                    "weight_scale_2"
                },
                Shape {
                    rank: 0,
                    dims: [1; 3],
                },
                "F32",
                global,
            );
        }
        Ok(())
    }
}

impl Sink for SinkState<'_> {
    fn take(
        &mut self,
        name: &str,
        w: Want,
        _p: &mut crate::fields::Problem,
    ) -> Result<(), weights::WeightsError> {
        let count: usize = w.shape.dims[..w.shape.rank as usize].iter().product();
        let integers = w.role == Role::IntegerVector;
        let matrix = w.role == Role::Matrix || w.role == Role::Embedding;
        if matrix && w.recipe.format != Format::Bf16 {
            return self.packed_matrix(name, w);
        }
        let f32_vector = self.f32_vectors && !matrix && !integers;
        if w.role == Role::Fp8Table || w.role == Role::TableScale {
            let fp8 = w.role == Role::Fp8Table;
            let mut bytes = vec![0u8; count * if fp8 { 1 } else { 2 }];
            for (i, v) in bytes.iter_mut().enumerate() {
                *v = if fp8 {
                    (i * 37 + 11) as u8
                } else if i % 2 == 0 {
                    0x80
                } else {
                    0x3f
                };
            }
            self.list.push(Item {
                name: name.to_string(),
                shape: w.shape.dims[..w.shape.rank as usize].to_vec(),
                bytes,
                dtype: if fp8 { "F8_E4M3" } else { "BF16" },
            });
            return Ok(());
        }
        let width = if integers {
            8
        } else if f32_vector {
            4
        } else {
            2
        };
        let mut bytes = vec![0u8; count * width];
        if integers {
            let mut prime: u64 = self.c.ngram_vocab as u64 - 1;
            let mut offset: i64 = 0;
            for i in 0..count {
                prime = ngram::next_prime(prime)?;
                let mut value: i64 = if name.ends_with("layer_multipliers") {
                    ngram::multiplier(self.c.seed, 0, i, self.c.vocab)?
                } else if name.ends_with("ngram_heads_offsets") {
                    offset
                } else {
                    prime as i64
                };
                if self.broken && name.ends_with("layer_multipliers") && i == 0 {
                    value += 1;
                }
                bytes[i * 8..][..8].copy_from_slice(&value.to_le_bytes());
                offset += prime as i64;
            }
        } else if self.nonzero {
            let key = format!("{name}{}", if matrix { ".weight" } else { "" });
            let direct = key.ends_with(".linear_attn.norm.weight");
            let norm = !direct
                && (key.ends_with("norm.weight")
                    || key.ends_with("norm_key.weight")
                    || key.ends_with("norm_query.weight")
                    || key.ends_with("norm_conv.weight"));
            for (i, v) in source(&key, count, norm, direct).into_iter().enumerate() {
                if f32_vector {
                    bytes[4 * i..][..4].copy_from_slice(&(u32::from(v) << 16).to_le_bytes());
                } else {
                    bytes[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        self.list.push(Item {
            name: format!("{name}{}", if matrix { ".weight" } else { "" }),
            shape: w.shape.dims[..w.shape.rank as usize].to_vec(),
            bytes,
            dtype: if integers {
                "I64"
            } else if f32_vector {
                "F32"
            } else {
                "BF16"
            },
        });
        Ok(())
    }
}

/// Write the dense tiny fixture checkpoint into `dir`.
pub fn write(dir: &Path, c: &Config, broken: bool) -> Result<(), Box<dyn std::error::Error>> {
    write_options(dir, c, broken, false, false)
}

/// Write the dense tiny fixture checkpoint with nonzero payloads.
pub fn write_nonzero(dir: &Path, c: &Config) -> Result<(), Box<dyn std::error::Error>> {
    write_options(dir, c, false, true, false)
}

/// Write the dense tiny fixture checkpoint with F32 norm/conv/A_log vectors.
pub fn write_f32_vectors(dir: &Path, c: &Config) -> Result<(), Box<dyn std::error::Error>> {
    write_options(dir, c, false, true, true)
}

fn write_options(
    dir: &Path,
    c: &Config,
    broken: bool,
    nonzero: bool,
    f32_vectors: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut sink = SinkState {
        c,
        broken,
        nonzero,
        f32_vectors,
        list: Vec::new(),
    };
    let mut p = crate::fields::Problem::new();
    weights::walk(c, weights::Namespace::Causal, &mut sink, &mut p)?;
    save(dir, &sink.list, "model.safetensors")
}

/// A routed pack with packed experts beside it and the MTP head's tensors in
/// the same checkpoint (upstream `writeRouted`).
pub fn write_routed(dir: &Path, c: &Config, mtp: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut sink = SinkState {
        c,
        broken: false,
        nonzero: false,
        f32_vectors: false,
        list: Vec::new(),
    };
    let mut p = crate::fields::Problem::new();
    weights::walk_layout(
        c,
        weights::Namespace::Causal,
        PackedPle::ScaledFp8,
        SharedExpert::Tfp6,
        &mut sink,
        &mut p,
    )?;
    if mtp {
        weights::walk_mtp(c, &mut sink, &mut p)?;
    }
    save(dir, &sink.list, "model.safetensors")
}

/// The MTP head's tensors alone, with nonzero values, as a checkpoint of
/// their own (upstream `writeMtp`).
pub fn write_mtp(dir: &Path, c: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let mut sink = SinkState {
        c,
        broken: false,
        nonzero: true,
        f32_vectors: false,
        list: Vec::new(),
    };
    let mut p = crate::fields::Problem::new();
    weights::walk_mtp(c, &mut sink, &mut p)?;
    save(dir, &sink.list, "model.safetensors")
}

fn save(dir: &Path, items: &[Item], path: &str) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::write(dir.join(path), image(items, None))?;
    Ok(())
}

/// A safetensors file of `items` in order, with `meta` as its
/// `__metadata__` object when given (upstream `image`).
pub fn image(items: &[Item], meta: Option<&str>) -> Vec<u8> {
    let mut header = String::from("{");
    if let Some(m) = meta {
        header.push_str(&format!(
            "\"__metadata__\":{m}{}",
            if items.is_empty() { "" } else { "," }
        ));
    }
    let mut at = 0usize;
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
            item.name, item.dtype
        ));
        for (j, n) in item.shape.iter().enumerate() {
            if j > 0 {
                header.push(',');
            }
            header.push_str(&n.to_string());
        }
        let start = at;
        at += item.bytes.len();
        header.push_str(&format!("],\"data_offsets\":[{start},{at}]}}"));
    }
    header.push('}');
    let h = header.into_bytes();
    let mut out = Vec::with_capacity(8 + h.len() + at);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for item in items {
        out.extend_from_slice(&item.bytes);
    }
    out
}
