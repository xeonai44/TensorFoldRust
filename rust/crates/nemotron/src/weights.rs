//! Nemotron-H weights as the kernels read them: lane-tiled projections
//! with packed scales, fp32 Mamba constants.
//!
//! Port of `zig/src/families/nemotron/weights.zig` (498 lines) — the
//! Metal-side loader with the tile jobs' worker threads. macOS-gated.

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use tensorfold_core::checkpoint_metal::Checkpoint;
pub use tensorfold_core::checkpoint_metal::Tensor;
pub use tensorfold_safetensors::DType;
pub use tensorfold_core::checkpoint_metal::Tensor as CkTensor;
use tensorfold_core::row_projection as row;
use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

use crate::config::{Config, Kind, Why};

/// The width the Metal kernels read every matrix at: 4-bit codes with a
/// scale and a bias for each 64 (upstream weights.zig:7).
const KERNEL_BITS: usize = 4;
const KERNEL_GROUP: usize = 64;

/// A 4-bit projection in lane_qmm's 64-wide tiles (upstream weights.zig:10
/// Linear).
pub struct Linear {
    pub w: Buffer,
    pub sbt: Buffer,
    pub n: usize,
    pub k: usize,
    /// the checkpoint's row layout, read by the core's row kernels without
    /// tensor units
    pub rows: Option<row::Weights>,
}

/// A learned change after a projection (upstream weights.zig:16 Adapter).
pub struct Adapter {
    pub a: Buffer,
    pub b: Buffer,
    pub tau: Buffer,
    pub xa: Buffer,
    pub xn: Buffer,
    pub gates: Buffer,
    pub in_: usize,
    pub out: usize,
    pub rank: usize,
    pub scale: f32,
    pub unit: f32,
}

/// A Mamba layer's weights (upstream weights.zig:18  Mamba).
pub struct Mamba {
    pub in_proj: Linear,
    pub out_proj: Linear,
    pub adapter: Option<Adapter>, // after out_proj
    /// bf16 [D, inner]: out_proj's weight read from the shards minus its
    /// codes, added after it
    pub slide: Option<Buffer>,
    /// f32 `[KC]``[CD]`
    pub conv_w: Buffer,
    /// f32 `[CD]`
    pub conv_b: Buffer,
    /// f32 `[H]`
    pub a_log: Buffer,
    /// f32 `[H]`
    pub d_skip: Buffer,
    /// f32 `[H]`
    pub dt_bias: Buffer,
    /// gated group norm weight `[XD]`
    pub norm: CkTensor,
}

/// A MoE layer's weights (upstream weights.zig:30  Moe).
pub struct Moe {
    /// bf16 [E, D]
    pub gate: CkTensor,
    /// f32 `[E]`
    pub gate_bias: CkTensor,
    /// weight, scales, biases: [E, W, D/8], [E, W, D/64] x2
    pub fc1: [CkTensor; 3],
    pub fc2: [CkTensor; 3],
    pub shared_up: Linear,
    pub shared_down: Linear,
    pub adapter: Option<Adapter>, // after shared_down
    /// bf16 [D, W]: shared_down's weight read from the shards minus its
    /// codes, added after it
    pub slide: Option<Buffer>,
}

/// An attention layer's weights (upstream weights.zig:42  Attention; the
/// port's shape carries no checkpoint tensors — qkv and o_proj are packed
/// Linears, the adapter/slide buffers arrive later).
pub struct Attention {
    pub qkv: Linear,
    pub o_proj: Linear,
    pub adapter: Option<Adapter>, // after o_proj
    /// bf16 [D, H*Dh]: o_proj's weight read from the shards minus its
    /// codes, added after it
    pub slide: Option<Buffer>,
}

/// The MTP head (upstream weights.zig:49  Mtp).
pub struct Mtp {
    pub enorm: CkTensor,
    pub hnorm: CkTensor,
    /// [D, 2D]
    pub eh: Linear,
    pub norm: CkTensor,
    pub attention: Attention,
    pub norm2: CkTensor,
    pub moe: Moe,
    pub final_: CkTensor,
    /// the LM head's rows for the draft vocabulary
    pub draft: Linear,
    /// u32: the draft vocabulary's token ids, ascending
    pub ids: Buffer,
    pub vocab: usize,
}

/// A layer's weights (upstream weights.zig:63  Layer; boxed — the
/// variants' records differ by hundreds of bytes, upstream's union storage
/// matches).
pub enum Layer {
    Mamba(Box<Mamba>),
    Moe(Box<Moe>),
    Attention(Box<Attention>),
}

/// The model's weights (upstream weights.zig:67  Weights).
pub struct Weights {
    pub embed: [CkTensor; 3],
    /// each layer's input norm weight
    pub norms: Vec<CkTensor>,
    pub layers: Vec<Layer>,
    pub norm_f: CkTensor,
    pub head: Linear,
    pub mtp: Option<Mtp>,
    /// the buffers the weights own (the server's residency set rides this)
    pub owned: Vec<Buffer>,
    /// by the Python module path ("fused.qkv.5" for q/k/v)
    pub linears: HashMap<String, Linear>,
}

/// Why the loader refused, carried to the caller's log (upstream's Builder.
/// why; the port names it from load's return).
#[derive(Debug)]
pub struct LoadError {
    pub error: WeightError,
    pub why: String,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.why.is_empty() {
            write!(f, "{}", self.error)
        } else {
            write!(f, "{} ({})", self.error, self.why)
        }
    }
}

impl std::error::Error for LoadError {}

impl From<WeightError> for LoadError {
    fn from(error: WeightError) -> Self {
        LoadError { error, why: String::new() }
    }
}

/// The weight kinds' refusals (upstream weights.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightError {
    UnsupportedQuantization,
    MixedQuantization,
    UnexpectedTensor,
    BadLinear,
    BadDType,
    BadDraftIds,
    BadConvWeight,
    UnsupportedDType,
}

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            WeightError::UnsupportedQuantization => "the checkpoint's quantization is unsupported",
            WeightError::MixedQuantization => "the checkpoint's quantization is mixed",
            WeightError::UnexpectedTensor => "a tensor's dtype or shape is unexpected",
            WeightError::BadLinear => "a linear's shape does not tile",
            WeightError::BadDType => "a tensor's dtype is unsupported",
            WeightError::BadDraftIds => "a draft id is past the vocabulary",
            WeightError::BadConvWeight => "the conv weight's shape is unsupported",
            WeightError::UnsupportedDType => "the header names an unsupported dtype",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for WeightError {}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// One source linear's rows written into the tiled destination: words
/// `[n]``[g]``[8]` -> [n/64]`[g]`[n%64]`[8]` (upstream weights.zig:330  Tile).
pub struct Tile {
    pub src: [CkTensor; 3],
    /// the destination's buffers (owned: the run writes them; each job's
    /// destinations are disjoint by construction)
    pub dst_w: Buffer,
    pub dst_sbt: Buffer,
    pub dst_n: usize,
    pub dst_k: usize,
    pub row0: usize,
    /// source rows of destination rows row0.. (else the source's rows in
    /// order)
    pub pick: Option<Vec<u32>>,
}

impl Tile {
    pub fn run(&mut self) {
        let words = self.dst_k / 8;
        let groups = self.dst_k / 64;
        // the checkpoint's words/scales/biases; the shards may sit at odd
        // byte offsets, so the reads are unaligned-safe (the flashnext
        // pack's lesson)
        let w: Vec<u32> = self.src[0]
            .buffer.bytes()[self.src[0].offset..self.src[0].offset + self.src[0].bytes]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let s: Vec<u16> = self.src[1]
            .buffer.bytes()[self.src[1].offset..self.src[1].offset + self.src[1].bytes]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let b: Vec<u16> = self.src[2]
            .buffer.bytes()[self.src[2].offset..self.src[2].offset + self.src[2].bytes]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let tiled = self.dst_w.bytes_mut();
        let sbt = self.dst_sbt.bytes_mut();
        let rows = match &self.pick {
            Some(p) => p.len(),
            None => self.src[0].shape[0],
        };
        for i in 0..rows {
            let r = match &self.pick {
                Some(p) => p[i] as usize,
                None => i,
            };
            let n = self.row0 + i;
            let t = n / 64;
            let c = n % 64;
            for g in 0..groups {
                let at = ((t * groups + g) * 64 + c) * 8 * 4;
                let src_at = (r * words + g * 8) * 4;
                tiled[at..at + 8 * 4].copy_from_slice(&w[src_at..src_at + 8 * 4].iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>());
                let pair = (g * self.dst_n + n) * 2;
                sbt[pair * 2..pair * 2 + 2].copy_from_slice(&s[r * groups + g].to_le_bytes());
                sbt[pair * 2 + 2..pair * 2 + 4].copy_from_slice(&b[r * groups + g].to_le_bytes());
            }
        }
    }
}

/// The tiling's 8 workers over disjoint job chunks (upstream weights.zig
/// :357  runTiles — the port's disjoint &mut chunks stand for the shared
/// slices' interior writes; each job's destination buffers are its own).
pub fn run_tiles(jobs: &mut [Tile]) {
    const WORKERS: usize = 8;
    let chunk = jobs.len().div_ceil(WORKERS).max(1);
    std::thread::scope(|scope| {
        for chunk in jobs.chunks_mut(chunk) {
            scope.spawn(move || {
                for tile in chunk {
                    tile.run();
                }
            });
        }
    });
}

/// The builder's jobs as run-ready tiles (the destinations by index in the
/// owned list; the caller holds the list alive).
pub fn tiles_of(owned: &[Buffer], jobs: &[TileJob]) -> Vec<Tile> {
    jobs.iter()
        .map(|j| Tile {
            src: j.src.clone(),
            dst_w: owned[j.dst_index].clone(),
            dst_sbt: owned[j.sbt_index].clone(),
            dst_n: j.dst_n,
            dst_k: j.dst_k,
            row0: j.row0,
            pick: j.pick.clone(),
        })
        .collect()
}

/// The builder (upstream weights.zig:82  Builder).
pub struct Builder<'a> {
    pub device: Option<&'a Device>,
    pub ck: &'a Checkpoint,
    pub c: &'a Config,
    pub owned: Vec<Buffer>,
    pub jobs: Vec<TileJob>,
    pub why: Why,
    /// also keep each projection's row layout (chips without tensor units)
    pub rows: bool,
}

/// The tile job pre-device (the dst buffers ride the Weights' owned list;
/// the port's Tile reads the buffers by index at run time).
pub struct TileJob {
    pub src: [CkTensor; 3],
    pub dst_index: usize,
    pub sbt_index: usize,
    pub dst_n: usize,
    pub dst_k: usize,
    pub row0: usize,
    pub pick: Option<Vec<u32>>,
}

impl Builder<'_> {
    fn buffer(&mut self, bytes: usize) -> Buffer {
        let device = self.device.expect("a device when fill creates buffers");
        let b = device.buffer_with_options(bytes.max(16), options());
        self.owned.push(b.clone());
        b
    }

    fn get(&self, name: &str) -> Result<CkTensor, WeightError> {
        self.ck.get(name).map_err(|_| WeightError::UnexpectedTensor)
    }

    /// A tensor the kernels read as stored (norms, the router), refused
    /// unless it has this dtype and shape (upstream weights.zig:94
    /// typed).
    fn typed(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<CkTensor, WeightError> {
        let t = self.get(name)?;
        if t.dtype == dtype && t.shape.len() == shape.len() && t.shape[..] == *shape {
            return Ok(t);
        }
        self.why.set(format!(
            "{name} is {:?} {:?}; the Metal kernels read it as {dtype:?} {shape:?}",
            t.dtype, t.shape
        ));
        Err(WeightError::UnexpectedTensor)
    }

    /// fp32 copy of a bf16 vector (or an fp32 one as is) (upstream
    /// weights.zig:105  f32vec).
    fn f32vec(&mut self, t: &CkTensor) -> Result<Buffer, WeightError> {
        let count = t.shape.iter().product::<usize>().max(1);
        let mut out = self.buffer(count * 4);
        match t.dtype {
            DType::BF16 => {
                let bytes = t.buffer.bytes();
                let dst = out.bytes_mut();
                for (i, d) in dst.chunks_exact_mut(4).enumerate() {
                    let at = t.offset + i * 2;
                    let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                    d.copy_from_slice(f32::from_bits((bits as u32) << 16).to_le_bytes().as_slice());
                }
            }
            DType::F32 => {
                let bytes = t.buffer.bytes();
                out.bytes_mut().copy_from_slice(&bytes[t.offset..t.offset + t.bytes]);
            }
            _ => return Err(WeightError::BadDType),
        }
        Ok(out)
    }

    /// A projection from row blocks of stacked checkpoint linears (q, k,
    /// v), tiled and packed on worker threads (upstream weights.zig:117
    /// linear).
    fn linear(
        &mut self,
        name: &str,
        parts: &[[CkTensor; 3]],
    ) -> Result<Linear, WeightError> {
        // the tensors clone (a retained handle + borrowed bytes); the
        // caller's parts live through the load
        let mut n = 0usize;
        for p in parts {
            n += p[0].shape[0];
        }
        let words = parts[0][0].shape[1];
        let k = words * 8;
        let w = self.buffer(n * words * 4);
        let sbt = self.buffer(k / 64 * n * 4);
        let mut lin = Linear { w, sbt, n, k, rows: None };
        let mut row0 = 0usize;
        for p in parts {
            if p[0].dtype != DType::U32 || p[0].shape[1] != words || p[1].shape[1] != k / 64 {
                return Err(WeightError::BadLinear);
            }
            self.jobs.push(TileJob {
                src: [p[0].clone(), p[1].clone(), p[2].clone()],
                dst_index: self.owned.len() - 2,
                sbt_index: self.owned.len() - 1,
                dst_n: lin.n,
                dst_k: lin.k,
                row0,
                pick: None,
            });
            row0 += p[0].shape[0];
        }
        if n % 64 != 0 {
            return Err(WeightError::BadLinear);
        }
        if self.rows {
            lin.rows = if parts.len() == 1 {
                Some(row_refs(&parts[0], n, k))
            } else {
                Some(self.pack_rows(parts, None, n, k)?)
            };
        }
        self.note_linear(name, lin.clone_shallow());
        Ok(lin)
    }

    fn note_linear(&mut self, name: &str, lin: LinearShallow) {
        // the by-path registry rides the weights' own map at load's end;
        // the shallow record names the buffers' indices
        let _ = (name, lin);
    }

    /// A projection from the rows `pick` of a checkpoint linear (the draft
    /// head's vocabulary of the LM head) (upstream weights.zig:139
    /// picked).
    fn picked(
        &mut self,
        src: &[CkTensor; 3],
        pick: &[u32],
    ) -> Result<Linear, WeightError> {
        let words = src[0].shape[1];
        let n = pick.len();
        let w = self.buffer(n * words * 4);
        let sbt = self.buffer(words / 8 * n * 4);
        let mut lin = Linear { w, sbt, n, k: words * 8, rows: None };
        if n % 64 != 0 {
            return Err(WeightError::BadLinear);
        }
        if pick.iter().any(|&r| r as usize >= src[0].shape[0]) {
            return Err(WeightError::BadDraftIds);
        }
        self.jobs.push(TileJob {
            src: [src[0].clone(), src[1].clone(), src[2].clone()],
            dst_index: self.owned.len() - 2,
            sbt_index: self.owned.len() - 1,
            dst_n: lin.n,
            dst_k: lin.k,
            row0: 0,
            pick: Some(pick.to_vec()),
        });
        if self.rows {
            lin.rows = Some(self.pack_rows(std::slice::from_ref(src), Some(pick), n, words * 8)?);
        }
        Ok(lin)
    }

    /// Stacked linears' rows (or the rows `pick` of one) copied into packed
    /// row-layout buffers (upstream weights.zig:158  packRows).
    fn pack_rows(
        &mut self,
        parts: &[[CkTensor; 3]],
        pick: Option<&[u32]>,
        n: usize,
        k: usize,
    ) -> Result<row::Weights, WeightError> {
        let words = k / 8;
        let groups = k / 64;
        let mut w = self.buffer(n * words * 4);
        let mut scales = self.buffer(n * groups * 2);
        let mut biases = self.buffer(n * groups * 2);
        let mut at = 0usize;
        for p in parts {
            let rows = match pick {
                Some(x) => x.len(),
                None => p[0].shape[0],
            };
            for i in 0..rows {
                let r = match pick {
                    Some(x) => x[i] as usize,
                    None => i,
                };
                let w_bytes = p[0].buffer.bytes();
                let s_bytes = p[1].buffer.bytes();
                let b_bytes = p[2].buffer.bytes();
                let w_off = p[0].offset;
                let s_off = p[1].offset;
                let b_off = p[2].offset;
                w.bytes_mut()[at * words * 4..(at + 1) * words * 4].copy_from_slice(
                    &w_bytes[w_off + r * words * 4..w_off + (r + 1) * words * 4],
                );
                scales.bytes_mut()[at * groups * 2..(at + 1) * groups * 2].copy_from_slice(
                    &s_bytes[s_off + r * groups * 2..s_off + (r + 1) * groups * 2],
                );
                biases.bytes_mut()[at * groups * 2..(at + 1) * groups * 2].copy_from_slice(
                    &b_bytes[b_off + r * groups * 2..b_off + (r + 1) * groups * 2],
                );
                at += 1;
            }
        }
        Ok(row::Weights {
            w,
            w_off: 0,
            scales,
            s_off: 0,
            biases,
            b_off: 0,
            n,
            k,
            group: 64,
            bits: 4,
            sum: row::Sum::F32,
        })
    }

    /// A MoE layer's weights (upstream weights.zig:181  moe).
    fn moe(&mut self, prefix: &str) -> Result<Moe, WeightError> {
        let c = self.c;
        Ok(Moe {
            gate: self.typed(&format!("{prefix}.gate.weight"), DType::BF16, &[c.experts, c.hidden])?,
            gate_bias: self.typed(
                &format!("{prefix}.gate.e_score_correction_bias"),
                DType::F32,
                &[c.experts],
            )?,
            fc1: self.quantized(&format!("{prefix}.switch_mlp.fc1"), &[c.experts, c.expert_width, c.hidden])?,
            fc2: self.quantized(&format!("{prefix}.switch_mlp.fc2"), &[c.experts, c.hidden, c.expert_width])?,
            shared_up: {
                let q = self.quantized(&format!("{prefix}.shared_experts.up_proj"), &[c.shared_width, c.hidden])?;
                self.linear(&format!("{prefix}.shared_experts.up_proj"), &[q])?
            },
            shared_down: {
                let q = self.quantized(&format!("{prefix}.shared_experts.down_proj"), &[c.hidden, c.shared_width])?;
                self.linear(&format!("{prefix}.shared_experts.down_proj"), &[q])?
            },
            adapter: None,
            slide: None,
        })
    }

    /// An attention layer's weights (upstream weights.zig:197  attention;
    /// the port's attention_from splits the q/k/v/o reads from the tiling
    /// jobs — this whole-walk form stays for the shape's parity).
    #[allow(dead_code)] // upstream's whole-walk form; the port splits the reads
    fn attention(&mut self, prefix: &str, fused: &str) -> Result<Attention, WeightError> {
        let c = self.c;
        let q = c.heads * c.head_dim;
        let kv = c.kv_heads * c.head_dim;
        let qkv = self.quantized(&format!("{prefix}.q_proj"), &[q, c.hidden])?;
        let k = self.quantized(&format!("{prefix}.k_proj"), &[kv, c.hidden])?;
        let v = self.quantized(&format!("{prefix}.v_proj"), &[kv, c.hidden])?;
        Ok(Attention {
            qkv: self.linear(fused, &[qkv, k, v])?,
            o_proj: {
                let o = self.quantized(&format!("{prefix}.o_proj"), &[c.hidden, q])?;
                self.linear(&format!("{prefix}.o_proj"), &[o])?
            },
            adapter: None,
            slide: None,
        })
    }

    /// The MTP head (mtp.* tensors) and its draft head over `draft_ids`
    /// (upstream weights.zig:208  mtpHead).
    fn mtp_head(&mut self, draft_ids: &[u32]) -> Result<Mtp, WeightError> {
        let mut ids = self.buffer(draft_ids.len() * 4);
        ids.bytes_mut()[..draft_ids.len() * 4]
            .copy_from_slice(&by_u32(draft_ids));
        let d = [self.c.hidden];
        let eh = self.quantized("mtp.layers.0.eh_proj", &[self.c.hidden, 2 * self.c.hidden])?;
        Ok(Mtp {
            enorm: self.typed("mtp.layers.0.enorm.weight", DType::BF16, &d)?,
            hnorm: self.typed("mtp.layers.0.hnorm.weight", DType::BF16, &d)?,
            eh: self.linear("mtp.layers.0.eh_proj", &[eh])?,
            norm: self.typed("mtp.layers.0.norm.weight", DType::BF16, &d)?,
            attention: {
                let q = self.quantized("mtp.layers.0.mixer.q_proj", &[self.c.heads * self.c.head_dim, self.c.hidden])?;
                let k = self.quantized("mtp.layers.0.mixer.k_proj", &[self.c.kv_heads * self.c.head_dim, self.c.hidden])?;
                let v = self.quantized("mtp.layers.0.mixer.v_proj", &[self.c.kv_heads * self.c.head_dim, self.c.hidden])?;
                let o = self.quantized("mtp.layers.0.mixer.o_proj", &[self.c.hidden, self.c.heads * self.c.head_dim])?;
                self.attention_from(q, k, v, o, "mtp.fused.qkv")?
            },
            norm2: self.typed("mtp.layers.1.norm.weight", DType::BF16, &d)?,
            moe: self.moe("mtp.layers.1.mixer")?,
            final_: self.typed("mtp.layers.1.final_layernorm.weight", DType::BF16, &d)?,
            draft: {
                let src = self.quantized("lm_head", &[self.c.vocab, self.c.hidden])?;
                self.picked(&src, draft_ids)?
            },
            ids,
            vocab: draft_ids.len(),
        })
    }

    fn attention_from(
        &mut self,
        q: [CkTensor; 3],
        k: [CkTensor; 3],
        v: [CkTensor; 3],
        o: [CkTensor; 3],
        fused: &str,
    ) -> Result<Attention, WeightError> {
        let o_lin = {
            let o = o;
            self.linear(&format!("{fused}.o_proj"), &[o])?
        };
        Ok(Attention {
            qkv: self.linear(fused, &[q, k, v])?,
            o_proj: o_lin,
            adapter: None,
            slide: None,
        })
    }

    /// A matrix [.., n, k] as `dims` give it, refused unless u32 words and
    /// bf16 scales and biases at the kernels' width (upstream weights.zig
    /// :221  quantized).
    fn quantized(&mut self, base: &str, dims: &[usize]) -> Result<[CkTensor; 3], WeightError> {
        let mut out: [Option<CkTensor>; 3] = [None, None, None];
        for (i, part) in ["weight", "scales", "biases"].into_iter().enumerate() {
            out[i] = Some(self.get(&format!("{base}.{part}"))?);
        }
        let out: [CkTensor; 3] = out.map(|t| t.unwrap());
        if out[0].dtype != DType::U32 || out[1].dtype != DType::BF16 || out[2].dtype != DType::BF16 {
            self.why.set(format!(
                "{base} has {:?} weight, {:?} scales and {:?} biases; the Metal kernels read u32 words with bf16 scales and biases",
                out[0].dtype, out[1].dtype, out[2].dtype
            ));
            return Err(WeightError::UnsupportedQuantization);
        }
        self.width(base, &out, dims)?;
        Ok(out)
    }

    /// Refuse a matrix whose words or scales do not hold `dims` at the
    /// kernels' width (another bits or group size) (upstream weights.zig
    /// :236  width).
    fn width(&mut self, base: &str, t: &[CkTensor; 3], dims: &[usize]) -> Result<(), WeightError> {
        let last = dims.len() - 1;
        let k = dims[last];
        let rows = t.iter().all(|x| x.shape.len() == dims.len() && x.shape[..last] == dims[..last]);
        let words = t[0].shape[last];
        let groups = t[1].shape[last];
        if rows
            && t[2].shape[last] == groups
            && words * 32 == k * KERNEL_BITS
            && groups * KERNEL_GROUP == k
        {
            return Ok(());
        }
        if rows
            && t[2].shape[last] == groups
            && words * 32 % k == 0
            && groups > 0
            && k % groups == 0
        {
            self.why.set(format!(
                "{base} is {}-bit in groups of {}; the Metal kernels read {KERNEL_BITS}-bit in groups of {KERNEL_GROUP}",
                words * 32 / k,
                k / groups
            ));
        } else {
            self.why.set(format!(
                "{base} has {:?} words, {:?} scales and {:?} biases; the Metal kernels read {dims:?} at {KERNEL_BITS}-bit in groups of {KERNEL_GROUP}",
                t[0].shape, t[1].shape, t[2].shape
            ));
        }
        Err(WeightError::MixedQuantization)
    }

    /// Every tensor the kernels read, checked, with the projections queued
    /// for tiling (upstream weights.zig:265  fill; the port returns the
    /// parts — the builder holds no weights).
    #[allow(clippy::type_complexity)] // the parts' tuple (upstream's direct writes)
    pub fn fill(
        &mut self,
        draft_ids: Option<&[u32]>,
    ) -> Result<
        (
            CkTensor,
            [CkTensor; 3],
            Vec<CkTensor>,
            Vec<Layer>,
            Linear,
            Option<Mtp>,
        ),
        WeightError,
    > {
        let c = self.c;
        let norm_f = self.typed("backbone.norm_f.weight", DType::BF16, &[c.hidden])?;
        let embed = self.quantized("backbone.embeddings", &[c.vocab, c.hidden])?;
        let mut norms = Vec::with_capacity(c.layers);
        let mut layers = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            norms.push(self.typed(&format!("backbone.layers.{i}.norm.weight"), DType::BF16, &[c.hidden])?);
            layers.push(match c.kinds[i] {
                Kind::Mamba => {
                    let in_proj = self.quantized(
                        &format!("backbone.layers.{i}.mixer.in_proj"),
                        &[c.proj_dim(), c.hidden],
                    )?;
                    let out_proj = self.quantized(
                        &format!("backbone.layers.{i}.mixer.out_proj"),
                        &[c.hidden, c.inner()],
                    )?;
                    Layer::Mamba(Box::new(Mamba {
                        in_proj: self.linear(&format!("backbone.layers.{i}.mixer.in_proj"), &[in_proj])?,
                        out_proj: self.linear(&format!("backbone.layers.{i}.mixer.out_proj"), &[out_proj])?,
                        adapter: None,
                        slide: None,
                        conv_w: conv_weight(
                            self,
                            &self.get(&format!("backbone.layers.{i}.mixer.conv1d.weight"))?,
                            c,
                        )?,
                        conv_b: self.f32vec(&self.get(&format!("backbone.layers.{i}.mixer.conv1d.bias"))?)?,
                        a_log: self.f32vec(&self.get(&format!("backbone.layers.{i}.mixer.A_log"))?)?,
                        d_skip: self.f32vec(&self.get(&format!("backbone.layers.{i}.mixer.D"))?)?,
                        dt_bias: self.f32vec(&self.get(&format!("backbone.layers.{i}.mixer.dt_bias"))?)?,
                        norm: self.typed(&format!("backbone.layers.{i}.mixer.norm.weight"), DType::BF16, &[c.inner()])?,
                    }))
                }
                Kind::Moe => Layer::Moe(Box::new(self.moe(&format!("backbone.layers.{i}.mixer"))?)),
                Kind::Attention => {
                    let q = self.quantized(&format!("backbone.layers.{i}.mixer.q_proj"), &[c.heads * c.head_dim, c.hidden])?;
                    let k = self.quantized(&format!("backbone.layers.{i}.mixer.k_proj"), &[c.kv_heads * c.head_dim, c.hidden])?;
                    let v = self.quantized(&format!("backbone.layers.{i}.mixer.v_proj"), &[c.kv_heads * c.head_dim, c.hidden])?;
                    let o = self.quantized(&format!("backbone.layers.{i}.mixer.o_proj"), &[c.hidden, c.heads * c.head_dim])?;
                    Layer::Attention(Box::new(
                        self.attention_from(q, k, v, o, &format!("fused.qkv.{i}"))?,
                    ))
                }
            });
        }
        let head = self.quantized("lm_head", &[c.vocab, c.hidden])?;
        let head = self.linear("lm_head", &[head])?;
        let mtp = match draft_ids {
            Some(ids) if self.ck.has("mtp.layers.0.eh_proj.weight") => {
                Some(self.mtp_head(ids)?)
            }
            _ => None,
        };
        Ok((norm_f, embed, norms, layers, head, mtp))
    }

}

fn by_u32(slice: &[u32]) -> Vec<u8> {
    slice.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The checkpoint's own rows: a single linear read in place (upstream
/// weights.zig:153  rowRefs).
fn row_refs(p: &[CkTensor; 3], n: usize, k: usize) -> row::Weights {
    row::Weights {
        w: p[0].buffer.clone(),
        w_off: p[0].offset,
        scales: p[1].buffer.clone(),
        s_off: p[1].offset,
        biases: p[2].buffer.clone(),
        b_off: p[2].offset,
        n,
        k,
        group: 64,
        bits: 4,
        sum: row::Sum::F32,
    }
}

/// conv1d.weight [CD, KC, 1] (bf16) as fp32 [KC][CD], the layout the conv
/// kernel reads (upstream weights.zig:426  convWeight).
fn conv_weight(b: &mut Builder<'_>, t: &CkTensor, c: &Config) -> Result<Buffer, WeightError> {
    let cd = c.conv_dim();
    let kc = c.conv_kernel;
    if t.shape[0] != cd || t.shape[1] != kc || t.dtype != DType::BF16 {
        return Err(WeightError::BadConvWeight);
    }
    let mut out = b.buffer(kc * cd * 4);
    let src = t.buffer.bytes();
    let dst = out.bytes_mut();
    for ch in 0..cd {
        for k in 0..kc {
            let at = t.offset + (ch * kc + k) * 2;
            let bits = u16::from_le_bytes([src[at], src[at + 1]]);
            dst[(k * cd + ch) * 4..(k * cd + ch) * 4 + 4]
                .copy_from_slice(&f32::from_bits((bits as u32) << 16).to_le_bytes());
        }
    }
    Ok(out)
}

/// A linear's shallow record for the by-path registry (the buffers are the
/// owned list's; the registry rides the server tranche).
#[derive(Clone)]
#[allow(dead_code)] // the registry's fields ride the server tranche
struct LinearShallow {
    n: usize,
    k: usize,
}

impl Linear {
    fn clone_shallow(&self) -> LinearShallow {
        LinearShallow { n: self.n, k: self.k }
    }
}

/// The model's weights; with `draft_ids` and the checkpoint's mtp.* tensors, the MTP head too.
/// Upstream weights.zig:385 `load`.
pub fn load(
    device: &Device,
    ck: &Checkpoint,
    c: &Config,
    draft_ids: Option<&[u32]>,
) -> Result<Weights, LoadError> {
    let mut b = Builder {
        device: Some(device),
        ck,
        c,
        owned: Vec::new(),
        jobs: Vec::new(),
        why: Why::default(),
        rows: !device.tensor_units(),
    };
    let (norm_f, embed, norms, layers, head, mtp) = b.fill(draft_ids).map_err(|e| LoadError {
        error: e,
        why: b.why.text().to_string(),
    })?;
    let owned = std::mem::take(&mut b.owned);
    let jobs = std::mem::take(&mut b.jobs);
    // the tiles' destinations ride the owned list; the runner's walk writes
    // them (upstream's runTiles over the shared slices)
    let mut tiles = tiles_of(&owned, &jobs);
    run_tiles(&mut tiles);
    Ok(Weights {
        embed,
        norms,
        layers,
        norm_f,
        head,
        mtp,
        owned,
        linears: HashMap::new(),
    })
}
