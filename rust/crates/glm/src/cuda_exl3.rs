//! GLM's EXL3 routed experts on CUDA: mcg or mul1 trellises, whole-bit
//! widths mixed per projection; the rest bf16.
//!
//! Port of `zig/src/families/glm/cuda_exl3.zig` (the admission, trellis
//! checks, magic markers, host loader/upload staging, width tables and
//! scratch sizing; the device `run`/`runDirect` launches and the shared
//! `cuda.exl3_experts` layer/scratch module are not in this host crate).

use serde_json::{Map, Value};
use tensorfold_core::exl3_load::{Codebook, MARKERS};
use tensorfold_core::modelopt::{self, Why};
use tensorfold_safetensors::{DType, Tensor};

use crate::cuda_shard::Span;

/// The half-bit widths (2 * bits) the grouped kernels decode on mcg: whole
/// bits from 1 to 8 (odd halves are mul1's) (cuda_exl3.zig:28 min_k2/max_k2).
pub const MIN_K2: u32 = 2;
pub const MAX_K2: u32 = 16;

/// The mul1 kind (GLM-5.3-Flash-EXL3-Spark): EXL3 in every projection, which
/// this family does not read outside experts (cuda_exl3.zig:49 mul1_refusal).
pub const MUL1_REFUSAL: &str =
    "EXL3 codebook \"mul1\": MTP and vision projections are not loaded by the CUDA family";

/// config.json's quantization_config (top level, else text_config's), when
/// it has one (cuda_exl3.zig:11 block).
pub fn block(root: &Value) -> Option<&Map<String, Value>> {
    let root = root.as_object()?;
    if let Some(q) = root.get("quantization_config").and_then(Value::as_object) {
        return Some(q);
    }
    if let Some(t) = root.get("text_config").and_then(Value::as_object) {
        if let Some(q) = t.get("quantization_config").and_then(Value::as_object) {
            return Some(q);
        }
    }
    None
}

/// Whether config.json names EXL3 (quant_method "exl3"): `admit` then says
/// whether this family reads it (cuda_exl3.zig:19 isExl3).
pub fn is_exl3(config_json: &str) -> bool {
    let Ok(parsed) = serde_json::from_str::<Value>(config_json) else {
        return false;
    };
    let Some(q) = block(&parsed) else {
        return false;
    };
    let Some(m) = q.get("quant_method") else {
        return false;
    };
    m.as_str() == Some("exl3")
}

/// A trellis's half-bit width from its last dimension (16 * bits int16 a
/// tile), null if the kernels skip it (cuda_exl3.zig:32 halves).
pub fn halves(last: usize) -> Option<u32> {
    if last % 8 != 0 {
        return None;
    }
    let k2 = (last / 8) as u32;
    if !(MIN_K2..=MAX_K2).contains(&k2) || k2 % 2 != 0 {
        return None;
    }
    Some(k2)
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn json_text(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".to_string())
}

/// The EXL3 the kernels read: "mcg" routed experts at 1 to 8 bits, each
/// trellis's width taken from its shape (cuda_exl3.zig:52 admit).
pub fn admit(config_json: &str, why: &mut Why) -> Result<(), modelopt::Error> {
    let parsed: Value = serde_json::from_str(config_json).map_err(|_| modelopt::Error::Json)?;
    let Some(q) = block(&parsed) else {
        why.set("no quantization_config");
        return Err(modelopt::Error::UnsupportedQuant);
    };
    let book = q.get("codebook").unwrap_or(&Value::Null);
    if book.as_str() == Some("mul1") {
        // before its widths: 2.05 bpw is not the reason
        why.set(MUL1_REFUSAL);
        return Err(modelopt::Error::UnsupportedQuant);
    }
    let lo = f64::from(MIN_K2) / 2.0;
    let hi = f64::from(MAX_K2) / 2.0;
    if let Some(bits) = q.get("bits") {
        let b = number(bits);
        if b.is_none_or(|b| b.fract() != 0.0 || !(lo..=hi).contains(&b)) {
            why.set(format!(
                "EXL3 at {} bits: the CUDA family reads mcg experts of 1 to 8 whole bits",
                json_text(bits)
            ));
            return Err(modelopt::Error::UnsupportedQuant);
        }
    }
    if let Some(avg) = q.get("avg_bits") {
        let b = number(avg);
        if b.is_none_or(|b| !(lo..=hi).contains(&b)) {
            why.set(format!(
                "EXL3 averaging {} bits: the CUDA family reads mcg experts of 1 to 8 bits",
                json_text(avg)
            ));
            return Err(modelopt::Error::UnsupportedQuant);
        }
    }
    if book.as_str() != Some("mcg") {
        why.set(format!(
            "EXL3 codebook {}: the CUDA family reads \"mcg\"",
            json_text(book)
        ));
        return Err(modelopt::Error::UnsupportedQuant);
    }
    Ok(())
}

/// One layer's EXL3 experts on a rank: trellis words [E][K/16][N/16][8 * k2]
/// and fp16 scales (suh [E][K], svh [E][N]) (cuda_exl3.zig:87 Experts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Experts {
    pub gt: u64,
    pub ut: u64,
    pub dt: u64,
    pub suh_g: u64,
    pub suh_u: u64,
    pub svh_g: u64,
    pub svh_u: u64,
    pub suh_d: u64,
    pub svh_d: u64,
    pub k2: u64,
    pub k2_up: u64,
    pub k2_down: u64,
    pub uniform_gu: u32,
    pub uniform_d: u32,
    pub mixed_gu: u32,
    pub mixed_d: u32,
    pub shx: bool,
    pub codebook: Codebook,
}

impl Default for Experts {
    fn default() -> Experts {
        Experts {
            gt: 0,
            ut: 0,
            dt: 0,
            suh_g: 0,
            suh_u: 0,
            svh_g: 0,
            svh_u: 0,
            suh_d: 0,
            svh_d: 0,
            k2: 0,
            k2_up: 0,
            k2_down: 0,
            uniform_gu: 8,
            uniform_d: 8,
            mixed_gu: 0,
            mixed_d: 0,
            shx: false,
            codebook: Codebook::Mcg,
        }
    }
}

impl Experts {
    /// The gate, up and down width tables (cuda_exl3.zig:109 tables).
    pub fn tables(&self) -> [u64; 3] {
        [
            self.k2,
            if self.k2_up != 0 { self.k2_up } else { self.k2 },
            if self.k2_down != 0 {
                self.k2_down
            } else {
                self.k2
            },
        ]
    }
}

/// A 16 x 16 tile's bytes at `k2` half-bits a value (128 at 4 bits, 96 at
/// 3) (cuda_exl3.zig:115 tileBytes).
pub fn tile_bytes(k2: u32) -> usize {
    16 * k2 as usize
}

/// The width every entry of `k2s` has, or 0 when they differ (or there are
/// none) (cuda_exl3.zig:120 uniform).
fn uniform(k2s: &[i32]) -> u32 {
    let Some(first) = k2s.first() else {
        return 0;
    };
    if k2s.iter().any(|k| k != first) {
        return 0;
    }
    *first as u32
}

/// Why trellis `t` of a K x N projection is not one the kernels read, or
/// null when it is (cuda_exl3.zig:127 refusal).
pub fn refusal(t: &Tensor<'_>, k: usize, n: usize) -> Option<&'static str> {
    if t.dtype != DType::I16 || t.shape.len() != 3 {
        return Some("not an int16 trellis [K/16, N/16, 16 * bits]");
    }
    if t.shape[0] != k / 16 || t.shape[1] != n / 16 {
        return Some("its tiles do not cover the projection's K x N");
    }
    if halves(t.shape[2]).is_none() {
        return Some("a width other than 1 to 8 whole bits (16 to 128 int16 a tile)");
    }
    let numel = t.shape.iter().product::<usize>();
    if t.data.len() != numel * 2 {
        return Some("its bytes do not match its shape");
    }
    None
}

/// The codebooks the grouped kernels decode (tf_exl3_grouped_0..2), numbered
/// as they are (cuda_exl3.133 Codebook re-export).
pub use tensorfold_core::exl3_load::Codebook as Exl3Codebook;

/// The value `book`'s marker tensor holds (exl3_load.markers), null for
/// inst3, which stores none (cuda_exl3.zig:139 magic).
pub fn magic(book: Codebook) -> Option<u32> {
    MARKERS
        .iter()
        .find(|m| codebook_name(m.codebook) == codebook_name(book))
        .map(|m| m.value)
}

fn codebook_name(book: Codebook) -> &'static str {
    match book {
        Codebook::Inst3 => "inst3",
        Codebook::Mcg => "mcg",
        Codebook::Mul1 => "mul1",
    }
}

/// A tensor a loader hands the host shard reader: owned bytes for the safe
/// shape (upstream borrows the checkpoint's mapping).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl OwnedTensor {
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn as_tensor(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.bytes,
        }
    }
}

/// The shard loader the EXL3 expert reader drives: `get` reads a tensor,
/// `host` stages bytes, `put` publishes the staged bytes and returns the
/// device pointer (upstream's `L` anytype).
pub trait Loader {
    fn get(&self, name: &str) -> Result<OwnedTensor, LoadError>;
    fn host(&mut self) -> &mut Vec<u8>;
    fn put(&mut self, name: &str) -> Result<u64, LoadError>;
}

/// The host loader's refusals (upstream's inferred set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    MissingTensor,
    UnreadableExl3,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LoadError::MissingTensor => "MissingTensor",
            LoadError::UnreadableExl3 => "UnreadableExl3",
        })
    }
}

impl std::error::Error for LoadError {}

/// Layer `i`'s mcg experts by `cut`'s tile columns (gate, up) and rows
/// (down); `mixed`: note full GLM-5.3's widths (cuda_exl3.zig:145 load).
pub fn load<L: Loader>(
    l: &mut L,
    i: u32,
    count: usize,
    dims: usize,
    inter: usize,
    cut: Span,
    mixed: bool,
) -> Result<Experts, LoadError> {
    load_as(l, i, count, dims, inter, cut, mixed, Codebook::Mcg)
}

/// `load` for experts whose every projection carries `book`'s marker (mcg or
/// mul1); others are refused (cuda_exl3.zig:150 loadAs).
#[allow(clippy::too_many_arguments)]
pub fn load_as<L: Loader>(
    l: &mut L,
    i: u32,
    count: usize,
    dims: usize,
    inter: usize,
    cut: Span,
    mixed: bool,
    book: Codebook,
) -> Result<Experts, LoadError> {
    if dims % 128 != 0 || cut.lo % 128 != 0 || cut.hi % 128 != 0 {
        return Err(LoadError::UnreadableExl3);
    }
    let want = magic(book).ok_or(LoadError::UnreadableExl3)?;
    let width = cut.len();
    let mut out = Experts {
        shx: true,
        codebook: book,
        ..Experts::default()
    };
    let mut k2s = vec![0i32; 3 * count]; // gate's, up's, down's by expert
    struct Mat {
        k: usize,
        n: usize,
        by_cols: bool,
    }
    let mats = [
        Mat {
            k: dims,
            n: inter,
            by_cols: true,
        },
        Mat {
            k: dims,
            n: inter,
            by_cols: true,
        },
        Mat {
            k: inter,
            n: dims,
            by_cols: false,
        },
    ];
    let projs = ["gate_proj", "up_proj", "down_proj"];
    let tws = ["gt", "ut", "dt"];
    let sus = ["suh_g", "suh_u", "suh_d"];
    let svs = ["svh_g", "svh_u", "svh_d"];
    let mut first_suh: Option<Vec<u8>> = None;
    for (pi, m) in mats.iter().enumerate() {
        let kt = (if m.by_cols { m.k } else { width }) / 16; // the rank's tiles
        let nt = (if m.by_cols { width } else { m.n }) / 16;
        for e in 0..count {
            let t_name = format!("layers.{i}.mlp.experts.{e}.{}.trellis", projs[pi]);
            let t = l.get(&t_name)?;
            if let Some(why) = refusal(&t.as_tensor(), m.k, m.n) {
                eprintln!(
                    "{t_name}: {why} (shape {:?}); GLM's CUDA experts read trellises of 1 to 8 bits",
                    t.shape
                );
                return Err(LoadError::UnreadableExl3);
            }
            let h = halves(t.dim(2)).expect("refusal checked the width");
            let tile = tile_bytes(h);
            let marker_name = format!(
                "layers.{i}.mlp.experts.{e}.{}.{}",
                projs[pi],
                codebook_name(book)
            );
            let marker = l.get(&marker_name).map_err(|_| LoadError::UnreadableExl3)?;
            if marker.dtype != DType::I32
                || marker.numel() != 1
                || marker.bytes.len() != 4
                || u32::from_le_bytes(marker.bytes[0..4].try_into().expect("4 bytes")) != want
            {
                return Err(LoadError::UnreadableExl3);
            }
            if m.by_cols {
                // every tile row, the rank's tile columns
                let row = (m.n / 16) * tile;
                for r in 0..kt {
                    let at = r * row + (cut.lo / 16) * tile;
                    l.host().extend_from_slice(&t.bytes[at..at + nt * tile]);
                }
            } else {
                let at = (cut.lo / 16) * nt * tile;
                l.host()
                    .extend_from_slice(&t.bytes[at..at + kt * nt * tile]);
            }
            k2s[pi * count + e] = h as i32;
        }
        let tw = tws[pi];
        let base = l.put(&format!("layers.{i}.moe.exl3.{tw}"))?;
        let mut ptr: u64 = base;
        for e in 0..count {
            // each expert's trellis follows the one before, at its own width
            l.host().extend_from_slice(&ptr.to_le_bytes());
            ptr += (kt * nt * tile_bytes(k2s[pi * count + e] as u32)) as u64;
        }
        let tw_ptr = l.put(&format!("layers.{i}.moe.exl3.{tw}_ptrs"))?;
        match pi {
            0 => out.gt = tw_ptr,
            1 => out.ut = tw_ptr,
            _ => out.dt = tw_ptr,
        }
        for e in 0..count {
            // suh: the input's scales (gate, up: every input; down: the rank's)
            let t = l.get(&format!(
                "layers.{i}.mlp.experts.{e}.{}.suh",
                projs[pi]
            ))?;
            if t.dtype != DType::F16 || t.numel() != m.k {
                return Err(LoadError::UnreadableExl3);
            }
            let own: Vec<u8> = if m.by_cols {
                t.bytes.clone()
            } else {
                t.bytes[cut.lo * 2..cut.hi * 2].to_vec()
            };
            if m.by_cols {
                // one rotation shared by the layer's every gate and up input?
                if let Some(f) = &first_suh {
                    if f != &own {
                        out.shx = false;
                    }
                } else {
                    first_suh = Some(own.clone());
                }
            }
            l.host().extend_from_slice(&own);
        }
        let su_ptr = l.put(&format!("layers.{i}.moe.exl3.{}", sus[pi]))?;
        if pi == 0 {
            out.suh_g = su_ptr;
        } else if pi == 1 {
            out.suh_u = su_ptr;
        } else {
            out.suh_d = su_ptr;
        }
        for e in 0..count {
            // svh: the output's scales (gate, up: the rank's; down: every output)
            let t = l.get(&format!(
                "layers.{i}.mlp.experts.{e}.{}.svh",
                projs[pi]
            ))?;
            if t.dtype != DType::F16 || t.numel() != m.n {
                return Err(LoadError::UnreadableExl3);
            }
            if m.by_cols {
                l.host()
                    .extend_from_slice(&t.bytes[cut.lo * 2..cut.hi * 2]);
            } else {
                l.host().extend_from_slice(&t.bytes);
            }
        }
        let sv_ptr = l.put(&format!("layers.{i}.moe.exl3.{}", svs[pi]))?;
        if pi == 0 {
            out.svh_g = sv_ptr;
        } else if pi == 1 {
            out.svh_u = sv_ptr;
        } else {
            out.svh_d = sv_ptr;
        }
    }
    out.uniform_gu = uniform(&k2s[0..2 * count]);
    out.uniform_d = uniform(&k2s[2 * count..]);
    let tabs = [
        &k2s[0..count],
        &k2s[count..2 * count],
        &k2s[2 * count..],
    ];
    out.mixed_gu = 0;
    out.mixed_d = 0;
    if mixed {
        // the prompt kernels a width each
        if tabs[0] == tabs[1] {
            for &k in tabs[0] {
                out.mixed_gu |= 1u32 << k;
            }
        }
        for &k in tabs[2] {
            out.mixed_d |= 1u32 << k;
        }
    }
    // one table, as a 4-bit layer has it
    if tabs[0] == tabs[1] && tabs[0] == tabs[2] {
        for &k in tabs[0] {
            l.host().extend_from_slice(&k.to_le_bytes());
        }
        out.k2 = l.put(&format!("layers.{i}.moe.exl3.k2"))?;
        out.k2_up = out.k2;
        out.k2_down = out.k2;
        return Ok(out);
    }
    let names = ["k2_gate", "k2_up", "k2_down"];
    let mut ptrs = [0u64; 3];
    for p in 0..3 {
        let mut same: Option<u64> = None;
        for before in 0..p {
            if same.is_none() && tabs[before] == tabs[p] {
                same = Some(ptrs[before]);
            }
        }
        ptrs[p] = match same {
            Some(ptr) => ptr,
            None => {
                for &k in tabs[p] {
                    l.host().extend_from_slice(&k.to_le_bytes());
                }
                l.put(&format!("layers.{i}.moe.exl3.{}", names[p]))?
            }
        };
    }
    out.k2 = ptrs[0];
    out.k2_up = ptrs[1];
    out.k2_down = ptrs[2];
    Ok(out)
}

/// A chunk's compacted picks ahead of the common scratch, 256-aligned; the
/// usize keeps @min from narrowing (cuda_exl3.zig:287 picksBytes).
pub fn picks_bytes(rows: usize) -> usize {
    let cap = rows.min(CHUNK_ROWS);
    (cap * TOP_K * 4).next_multiple_of(256)
}

/// Rows a call to the common experts takes (cuda_exl3.zig:254 chunk_rows).
pub const CHUNK_ROWS: usize = 1024;
/// The routed picks a token takes (cuda_exl3.zig:252 top_k).
pub const TOP_K: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tensorfold_core::exl3_format::{self, Width};

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Rng {
            Rng(seed)
        }
        fn byte(&mut self) -> u8 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u8
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.byte()).collect()
        }
    }

    /// A checkpoint in memory and device uploads recorded on the host, as
    /// cuda_weights' loader is to `load` (cuda_exl3_test.zig:51 Mock).
    #[derive(Default)]
    pub struct Mock {
        pub tensors: HashMap<String, OwnedTensor>,
        pub host: Vec<u8>,
        pub puts: Vec<Put>,
        pub next: u64,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Put {
        pub name: String,
        pub bytes: Vec<u8>,
        pub ptr: u64,
    }

    impl Mock {
        fn new() -> Mock {
            Mock {
                tensors: HashMap::new(),
                host: Vec::new(),
                puts: Vec::new(),
                next: 0x7f00_0000_0000,
            }
        }
        fn add(&mut self, name: &str, dtype: DType, shape: &[usize], bytes: &[u8]) {
            self.tensors.insert(
                name.to_string(),
                OwnedTensor {
                    dtype,
                    shape: shape.to_vec(),
                    bytes: bytes.to_vec(),
                },
            );
        }
        fn find(&self, name: &str) -> Option<&Put> {
            self.puts.iter().find(|p| p.name == name)
        }
        fn tensor(&self, name: &str) -> &OwnedTensor {
            self.tensors.get(name).expect("synth tensor")
        }
    }

    impl Loader for Mock {
        fn get(&self, name: &str) -> Result<OwnedTensor, LoadError> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or(LoadError::MissingTensor)
        }
        fn host(&mut self) -> &mut Vec<u8> {
            &mut self.host
        }
        fn put(&mut self, name: &str) -> Result<u64, LoadError> {
            let ptr = self.next;
            let len = self.host.len();
            self.next += ((len + 1).div_ceil(1 << 20) * (1 << 20)) as u64;
            self.puts.push(Put {
                name: name.to_string(),
                bytes: self.host.clone(),
                ptr,
            });
            self.host.clear();
            Ok(ptr)
        }
    }

    const PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

    /// Layer `i`'s experts: p of e at `k2s[p][e]` half-bits, random mcg words
    /// and scales; `shared`: one input scale (cuda_exl3_test.zig:126 synth).
    #[allow(clippy::too_many_arguments)]
    fn synth(
        m: &mut Mock,
        rng: &mut Rng,
        i: u32,
        count: usize,
        dims: usize,
        inter: usize,
        k2s: [&[u32]; 3],
        shared: bool,
    ) {
        let rot = rng.bytes(dims * 2);
        for (p, proj) in PROJS.iter().enumerate() {
            let k = if p < 2 { dims } else { inter };
            let n = if p < 2 { inter } else { dims };
            for (e, &k2) in k2s[p].iter().take(count).enumerate() {
                let words = rng.bytes(k / 16 * (n / 16) * 16 * k2 as usize);
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.trellis"),
                    DType::I16,
                    &[k / 16, n / 16, 8 * k2 as usize],
                    &words,
                );
                let marker = tensorfold_core::exl3_load::MARKERS[0].value.to_le_bytes();
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.mcg"),
                    DType::I32,
                    &[1],
                    &marker,
                );
                let suh = if shared && p < 2 {
                    rot.clone()
                } else {
                    rng.bytes(k * 2)
                };
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.suh"),
                    DType::F16,
                    &[k],
                    &suh,
                );
                let svh = rng.bytes(n * 2);
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.svh"),
                    DType::F16,
                    &[n],
                    &svh,
                );
            }
        }
    }

    /// The rank's tiles of projection `p`, tile by tile (gate/up: every tile
    /// row, `cut`'s cols; down: `cut`'s rows) (cuda_exl3_test.zig:150).
    fn expected_tiles(
        m: &Mock,
        i: u32,
        count: usize,
        dims: usize,
        inter: usize,
        cut: Span,
        p: usize,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let k = if p < 2 { dims } else { inter };
        let n = if p < 2 { inter } else { dims };
        for e in 0..count {
            let t = m.tensor(&format!("layers.{i}.mlp.experts.{e}.{}.trellis", PROJS[p]));
            let tile = t.dim(2) * 2;
            let (r0, r1) = if p < 2 { (0, k / 16) } else { (cut.lo / 16, cut.hi / 16) };
            let (c0, c1) = if p < 2 { (cut.lo / 16, cut.hi / 16) } else { (0, n / 16) };
            for r in r0..r1 {
                for c in c0..c1 {
                    let at = (r * (n / 16) + c) * tile;
                    out.extend_from_slice(&t.bytes[at..at + tile]);
                }
            }
        }
        out
    }

    fn ptrs_of(bytes: &[u8]) -> Vec<u64> {
        bytes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    /// Every projection's tiles, pointers and width table as `load` uploaded
    /// them, vs the checkpoint, tile by tile (cuda_exl3_test.zig:171).
    #[allow(clippy::too_many_arguments)]
    fn expect_uploads(
        m: &Mock,
        w: &Experts,
        i: u32,
        count: usize,
        dims: usize,
        inter: usize,
        cut: Span,
        k2s: [&[u32]; 3],
    ) {
        let ptrs_at = [w.gt, w.ut, w.dt];
        for (p, tw) in ["gt", "ut", "dt"].into_iter().enumerate() {
            let words = m.find(&format!("layers.{i}.moe.exl3.{tw}")).unwrap();
            assert_eq!(
                words.bytes,
                expected_tiles(m, i, count, dims, inter, cut, p),
                "{tw}"
            );
            let ptrs = m.find(&format!("layers.{i}.moe.exl3.{tw}_ptrs")).unwrap();
            assert_eq!(ptrs.ptr, ptrs_at[p]);
            let tiles = dims / 16 * (cut.len() / 16);
            let mut at = words.ptr;
            for (ptr, e) in ptrs_of(&ptrs.bytes).into_iter().zip(0..count) {
                assert_eq!(at, ptr);
                at += (tiles * 16 * k2s[p][e] as usize) as u64;
            }
            assert_eq!(words.ptr + words.bytes.len() as u64, at);
            let table = m
                .puts
                .iter()
                .find(|put| put.ptr == w.tables()[p])
                .expect("width table put");
            for (got, want) in table
                .bytes
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .zip(k2s[p])
            {
                assert_eq!(got, *want as i32);
            }
        }
    }

    /// Upstream cuda_exl3_test.zig:11's test.
    #[test]
    fn glm_exl3_mia_ailabs_4_bit_block_and_a_mixed_block_without_bits_pass_other_widths_and_codebooks_are_refused_by_name()
    {
        let mia = r#"{"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mcg", "head_bits": 16}}"#;
        assert!(is_exl3(mia));
        let mut why = Why::default();
        assert_eq!(admit(mia, &mut why), Ok(()));
        let mixed = r#"{"quantization_config": {"quant_method": "exl3", "avg_bits": 3.5039, "codebook": "mcg", "head_bits": 16, "scope": "glm53_routed_experts_only"}}"#;
        assert!(is_exl3(mixed));
        assert_eq!(admit(mixed, &mut why), Ok(()));
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "bits": 3, "codebook": "mcg"}}"#,
                &mut why
            ),
            Ok(())
        );
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "bits": 8.0, "codebook": "mcg"}}"#,
                &mut why
            ),
            Ok(())
        );
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "codebook": "mcg"}}"#,
                &mut why
            ),
            Ok(())
        );
        assert!(!is_exl3(r#"{"quantization_config": {"quant_method": "modelopt"}}"#));
        assert!(!is_exl3("{}"));
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "bits": 9, "codebook": "mcg"}}"#,
                &mut why
            ),
            Err(modelopt::Error::UnsupportedQuant)
        );
        assert_eq!(
            why.text(),
            "EXL3 at 9 bits: the CUDA family reads mcg experts of 1 to 8 whole bits"
        );
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "bits": 3.5, "codebook": "mcg"}}"#,
                &mut why
            ),
            Err(modelopt::Error::UnsupportedQuant)
        );
        assert_eq!(
            why.text(),
            "EXL3 at 3.5 bits: the CUDA family reads mcg experts of 1 to 8 whole bits"
        );
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "bits": "4", "codebook": "mcg"}}"#,
                &mut why
            ),
            Err(modelopt::Error::UnsupportedQuant)
        );
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "avg_bits": 0.5, "codebook": "mcg"}}"#,
                &mut why
            ),
            Err(modelopt::Error::UnsupportedQuant)
        );
        assert_eq!(
            why.text(),
            "EXL3 averaging 0.5 bits: the CUDA family reads mcg experts of 1 to 8 bits"
        );
        assert_eq!(
            admit(
                r#"{"text_config": {"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mul1"}}}"#,
                &mut why
            ),
            Err(modelopt::Error::UnsupportedQuant)
        );
        assert_eq!(why.text(), MUL1_REFUSAL);
        assert_eq!(
            admit(
                r#"{"quantization_config": {"quant_method": "exl3", "avg_bits": 3.5}}"#,
                &mut why
            ),
            Err(modelopt::Error::UnsupportedQuant)
        );
        assert_eq!(
            why.text(),
            "EXL3 codebook null: the CUDA family reads \"mcg\""
        );
    }

    /// Upstream cuda_exl3_test.zig:42's test.
    #[test]
    fn glm_exl3_a_trelliss_last_dimension_gives_whole_bit_mcg_widths_from_1_to_8_half_steps_and_wider_are_refused()
    {
        for (last, k2) in [
            (16usize, 2u32),
            (32, 4),
            (48, 6),
            (64, 8),
            (80, 10),
            (96, 12),
            (112, 14),
            (128, 16),
        ] {
            assert_eq!(halves(last), Some(k2));
        }
        for last in [0usize, 8, 24, 40, 56, 50, 136, 144] {
            assert_eq!(halves(last), None);
        }
        assert_eq!(tile_bytes(8), 128);
        assert_eq!(tile_bytes(6), 96);
    }

    /// Upstream cuda_exl3_test.zig:170's test.
    #[test]
    fn glm_exl3_a_mixed_layer_3_bit_gate_and_up_4_bit_down_loads_each_widths_tiles_pointers_and_tables_on_either_rank()
    {
        let mut rng = Rng::new(53);
        let count = 5;
        let dims = 256;
        let inter = 512;
        let gu = [6u32; 5];
        let dn = [8u32; 5];
        let k2s: [&[u32]; 3] = [&gu, &gu, &dn];
        for cut in [
            Span { lo: 0, hi: 256 },
            Span { lo: 256, hi: 512 },
            Span { lo: 128, hi: 384 },
        ] {
            let mut m = Mock::new();
            synth(&mut m, &mut rng, 4, count, dims, inter, k2s, true);
            let w = load(&mut m, 4, count, dims, inter, cut, false).unwrap();
            expect_uploads(&m, &w, 4, count, dims, inter, cut, k2s);
            assert_eq!(w.uniform_gu, 6);
            assert_eq!(w.uniform_d, 8);
            assert!(w.shx);
            assert_eq!(w.k2, w.k2_up); // gate and up's widths agree: one table
            assert_ne!(w.k2, w.k2_down);
            assert!(m.find("layers.4.moe.exl3.k2_gate").is_some());
            assert!(m.find("layers.4.moe.exl3.k2_down").is_some());
            assert!(m.find("layers.4.moe.exl3.k2_up").is_none());
            assert!(m.find("layers.4.moe.exl3.k2").is_none());
            assert_eq!(w.tables(), [w.k2, w.k2_up, w.k2_down]);
        }
    }

    /// Upstream cuda_exl3_test.zig:200's test.
    #[test]
    fn glm_exl3_widths_that_differ_by_expert_and_projection_keep_their_own_offsets_no_uniform_width_is_claimed()
    {
        let mut rng = Rng::new(7);
        let count = 4;
        let g = [6u32, 8, 2, 16];
        let u = [8u32; 4];
        let d = [4u32, 6, 8, 12];
        let k2s: [&[u32]; 3] = [&g, &u, &d];
        let mut m = Mock::new();
        synth(&mut m, &mut rng, 9, count, 256, 256, k2s, false);
        let cut = Span { lo: 128, hi: 256 };
        let w = load(&mut m, 9, count, 256, 256, cut, false).unwrap();
        expect_uploads(&m, &w, 9, count, 256, 256, cut, k2s);
        assert_eq!(w.uniform_gu, 0);
        assert_eq!(w.uniform_d, 0);
        assert!(!w.shx);
        assert_ne!(w.k2, w.k2_up);
        assert_ne!(w.k2_up, w.k2_down);
        assert_ne!(w.k2, w.k2_down);
    }

    /// Upstream cuda_exl3_test.zig:223's test (the device prompt eligibility
    /// lives with the CUDA exl3_experts module).
    #[test]
    fn glm_exl3_full_glm_5_3s_2_3_and_4_bit_experts_note_mixed_widths_per_projection() {
        let mut rng = Rng::new(11);
        let count = 4;
        let g = [6u32, 4, 6, 8];
        let d = [6u32, 6, 4, 6];
        let cut = Span { lo: 0, hi: 256 };
        for alike in [true, false] {
            let u = if alike { g } else { [6u32, 6, 6, 8] };
            let k2s: [&[u32]; 3] = [&g, &u, &d];
            let mut m = Mock::new();
            synth(&mut m, &mut rng, 5, count, 256, 256, k2s, false);
            let w = load(&mut m, 5, count, 256, 256, cut, true).unwrap();
            expect_uploads(&m, &w, 5, count, 256, 256, cut, k2s);
            assert_eq!(
                w.mixed_gu,
                if alike { 1 << 4 | 1 << 6 | 1 << 8 } else { 0 }
            );
            assert_eq!(w.mixed_d, 1 << 4 | 1 << 6);
            let flash = load(&mut m, 5, count, 256, 256, cut, false).unwrap();
            assert_eq!((flash.mixed_gu, flash.mixed_d), (0, 0));
        }
    }

    /// Upstream cuda_exl3_test.zig:247's test.
    #[test]
    fn glm_exl3_a_trellis_at_a_width_the_kernels_do_not_read_or_of_the_wrong_shape_is_refused_with_its_reason()
    {
        let bytes = vec![0u8; 72 * 2 * 2 * 2];
        let mut shape = [2usize, 2, 40];
        let t = Tensor {
            dtype: DType::I16,
            shape: &shape,
            data: &bytes[..2 * 2 * 40 * 2],
        };
        assert!(refusal(&t, 32, 32).is_some()); // 2.5 bits: mul1's half steps
        shape[2] = 72; // 4.5 bits
        let t = Tensor {
            dtype: DType::I16,
            shape: &shape,
            data: &bytes[..2 * 2 * 72 * 2],
        };
        assert!(refusal(&t, 32, 32).is_some());
        shape[2] = 64;
        let t = Tensor {
            dtype: DType::I16,
            shape: &shape,
            data: &bytes[..2 * 2 * 64 * 2],
        };
        assert_eq!(refusal(&t, 32, 32), None);
        assert!(refusal(&t, 48, 32).is_some()); // tiles that do not cover K
        let t = Tensor {
            dtype: DType::I32,
            shape: &shape,
            data: &bytes[..2 * 2 * 64 * 2],
        };
        assert!(refusal(&t, 32, 32).is_some());
        let t = Tensor {
            dtype: DType::I16,
            shape: &shape,
            data: &bytes[..10],
        };
        assert!(refusal(&t, 32, 32).is_some());
    }

    /// Upstream cuda_exl3_test.zig:274's 4-bit loader (f350cd3e), verbatim
    /// but its result's type.
    struct Upstream4 {
        gt: u64,
        ut: u64,
        dt: u64,
        suh_g: u64,
        suh_u: u64,
        svh_g: u64,
        svh_u: u64,
        suh_d: u64,
        svh_d: u64,
        k2: u64,
        shx: bool,
    }

    fn upstream4(
        l: &mut Mock,
        i: u32,
        count: usize,
        dims: usize,
        inter: usize,
        cut: Span,
    ) -> Result<Upstream4, LoadError> {
        let tile = 128usize;
        if dims % 128 != 0 || cut.lo % 128 != 0 || cut.hi % 128 != 0 {
            return Err(LoadError::UnreadableExl3);
        }
        let width = cut.len();
        let mut out = Upstream4 {
            gt: 0,
            ut: 0,
            dt: 0,
            suh_g: 0,
            suh_u: 0,
            svh_g: 0,
            svh_u: 0,
            suh_d: 0,
            svh_d: 0,
            k2: 0,
            shx: true,
        };
        struct Mat {
            k: usize,
            n: usize,
            by_cols: bool,
        }
        let mats = [
            Mat { k: dims, n: inter, by_cols: true },
            Mat { k: dims, n: inter, by_cols: true },
            Mat { k: inter, n: dims, by_cols: false },
        ];
        let tws = ["gt", "ut", "dt"];
        let sus = ["suh_g", "suh_u", "suh_d"];
        let svs = ["svh_g", "svh_u", "svh_d"];
        let mut first_suh: Option<Vec<u8>> = None;
        for (p, (m, proj)) in mats.iter().zip(PROJS).enumerate() {
            let kt = (if m.by_cols { m.k } else { width }) / 16;
            let nt = (if m.by_cols { width } else { m.n }) / 16;
            for e in 0..count {
                let t = l.get(&format!("layers.{i}.mlp.experts.{e}.{proj}.trellis"))?;
                if t.dtype != DType::I16
                    || t.rank() != 3
                    || t.dim(0) != m.k / 16
                    || t.dim(1) != m.n / 16
                    || t.dim(2) != 64
                {
                    return Err(LoadError::UnreadableExl3);
                }
                let marker = l
                    .get(&format!("layers.{i}.mlp.experts.{e}.{proj}.mcg"))
                    .map_err(|_| LoadError::UnreadableExl3)?;
                if marker.dtype != DType::I32
                    || marker.numel() != 1
                    || marker.bytes.len() != 4
                    || u32::from_le_bytes(marker.bytes[0..4].try_into().unwrap())
                        != MARKERS[0].value
                {
                    return Err(LoadError::UnreadableExl3);
                }
                if m.by_cols {
                    let row = (m.n / 16) * tile;
                    for r in 0..kt {
                        let at = r * row + (cut.lo / 16) * tile;
                        l.host().extend_from_slice(&t.bytes[at..at + nt * tile]);
                    }
                } else {
                    let at = (cut.lo / 16) * nt * tile;
                    l.host()
                        .extend_from_slice(&t.bytes[at..at + kt * nt * tile]);
                }
            }
            let base = l.put(&format!("layers.{i}.moe.exl3.{}", tws[p]))?;
            for e in 0..count {
                let ptr = base + (e * kt * nt * tile) as u64;
                l.host().extend_from_slice(&ptr.to_le_bytes());
            }
            let tw_ptr = l.put(&format!("layers.{i}.moe.exl3.{}_ptrs", tws[p]))?;
            match p {
                0 => out.gt = tw_ptr,
                1 => out.ut = tw_ptr,
                _ => out.dt = tw_ptr,
            }
            for e in 0..count {
                let t = l.get(&format!("layers.{i}.mlp.experts.{e}.{proj}.suh"))?;
                if t.dtype != DType::F16 || t.numel() != m.k {
                    return Err(LoadError::UnreadableExl3);
                }
                let mine: Vec<u8> = if m.by_cols {
                    t.bytes.clone()
                } else {
                    t.bytes[cut.lo * 2..cut.hi * 2].to_vec()
                };
                if m.by_cols {
                    if let Some(f) = &first_suh {
                        if f != &mine {
                            out.shx = false;
                        }
                    } else {
                        first_suh = Some(mine.clone());
                    }
                }
                l.host().extend_from_slice(&mine);
            }
            let su_ptr = l.put(&format!("layers.{i}.moe.exl3.{}", sus[p]))?;
            match p {
                0 => out.suh_g = su_ptr,
                1 => out.suh_u = su_ptr,
                _ => out.suh_d = su_ptr,
            }
            for e in 0..count {
                let t = l.get(&format!("layers.{i}.mlp.experts.{e}.{proj}.svh"))?;
                if t.dtype != DType::F16 || t.numel() != m.n {
                    return Err(LoadError::UnreadableExl3);
                }
                if m.by_cols {
                    l.host()
                        .extend_from_slice(&t.bytes[cut.lo * 2..cut.hi * 2]);
                } else {
                    l.host().extend_from_slice(&t.bytes);
                }
            }
            let sv_ptr = l.put(&format!("layers.{i}.moe.exl3.{}", svs[p]))?;
            match p {
                0 => out.svh_g = sv_ptr,
                1 => out.svh_u = sv_ptr,
                _ => out.svh_d = sv_ptr,
            }
        }
        for _ in 0..count {
            let bits: i32 = 8;
            l.host().extend_from_slice(&bits.to_le_bytes());
        }
        out.k2 = l.put(&format!("layers.{i}.moe.exl3.k2"))?;
        Ok(out)
    }

    /// Upstream cuda_exl3_test.zig:328's test.
    #[test]
    fn glm_exl3_a_4_bit_layer_uploads_upstreams_bytes_names_and_pointers_and_keeps_one_width_for_every_path() {
        for shared in [true, false] {
            for cut in [Span { lo: 256, hi: 512 }, Span { lo: 0, hi: 512 }] {
                let mut rng = Rng::new(4);
                let count = 6;
                let four = [8u32; 6];
                let mut m = Mock::new();
                synth(
                    &mut m,
                    &mut rng,
                    3,
                    count,
                    256,
                    512,
                    [&four, &four, &four],
                    shared,
                );
                let mut old = Mock::new();
                old.tensors = m.tensors.clone();
                let want = upstream4(&mut old, 3, count, 256, 512, cut).unwrap();
                let got = load(&mut m, 3, count, 256, 512, cut, false).unwrap();
                assert_eq!(old.puts.len(), m.puts.len());
                for (a, b) in old.puts.iter().zip(&m.puts) {
                    assert_eq!(a.name, b.name);
                    assert_eq!(a.ptr, b.ptr);
                    assert_eq!(a.bytes, b.bytes);
                }
                assert_eq!(
                    (want.gt, want.ut, want.dt, want.suh_g, want.suh_u),
                    (got.gt, got.ut, got.dt, got.suh_g, got.suh_u)
                );
                assert_eq!(
                    (want.svh_g, want.svh_u, want.suh_d, want.svh_d, want.k2),
                    (got.svh_g, got.svh_u, got.suh_d, got.svh_d, got.k2)
                );
                assert_eq!(want.shx, got.shx);
                assert_eq!(got.tables(), [want.k2, want.k2, want.k2]);
                assert!(got.uniform_gu == 8 && got.uniform_d == 8);
            }
        }
    }

    /// Upstream cuda_exl3_mul1_test.zig:11's scale bytes: fp16 scales of
    /// either sign between 1/2 and 2.
    fn finite_scale_bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
        const CHOICES: [u16; 8] = [
            0x3800, 0xB800, 0x3C00, 0xBC00, 0x3E00, 0xBE00, 0x4000, 0xC000,
        ];
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let bits = CHOICES[(rng.byte() as usize) % CHOICES.len()];
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    /// Upstream cuda_exl3_mul1_test.zig:27's synth.
    #[allow(clippy::too_many_arguments)]
    fn synth_book(
        m: &mut Mock,
        rng: &mut Rng,
        i: u32,
        count: usize,
        dims: usize,
        inter: usize,
        k2: u32,
        book: Codebook,
    ) {
        for (p, proj) in PROJS.iter().enumerate() {
            let k = if p < 2 { dims } else { inter };
            let n = if p < 2 { inter } else { dims };
            for e in 0..count {
                let words = rng.bytes(k / 16 * (n / 16) * 16 * k2 as usize);
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.trellis"),
                    DType::I16,
                    &[k / 16, n / 16, 8 * k2 as usize],
                    &words,
                );
                let marker = magic(book).unwrap().to_le_bytes();
                m.add(
                    &format!(
                        "layers.{i}.mlp.experts.{e}.{proj}.{}",
                        codebook_name(book)
                    ),
                    DType::I32,
                    &[1],
                    &marker,
                );
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.suh"),
                    DType::F16,
                    &[k],
                    &finite_scale_bytes(rng, k),
                );
                m.add(
                    &format!("layers.{i}.mlp.experts.{e}.{proj}.svh"),
                    DType::F16,
                    &[n],
                    &finite_scale_bytes(rng, n),
                );
            }
        }
    }

    fn decode_ref(
        k2: u32,
        words: &[u8],
        suh: &[u8],
        svh: &[u8],
        k: usize,
        n: usize,
    ) -> Vec<f64> {
        let trellis: Vec<i16> = words
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let su: Vec<u16> = suh
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let sv: Vec<u16> = svh
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut out = vec![0.0f64; k * n];
        let mut scratch = vec![0.0f64; 2 * k * n];
        exl3_format::dequantize(
            Width { halves: k2 as u16 },
            Codebook::Mul1,
            &trellis,
            k / 16,
            n / 16,
            &su,
            &sv,
            &mut out,
            &mut scratch,
        );
        out
    }

    /// Upstream cuda_exl3_mul1_test.zig:56's test.
    #[test]
    fn glm_exl3_mul1_experts_at_2_3_and_5_bits_upload_what_cores_float64_decoder_reads_as_the_stored_rank_cut_bit_for_bit()
    {
        let count = 2;
        let dims = 256;
        let inter = 256;
        let i = 7;
        for (k2, seed) in [(4u32, 0u64), (6, 1), (10, 2)] {
            let mut rng = Rng::new(0x6d756c31 + seed);
            let mut m = Mock::new();
            synth_book(&mut m, &mut rng, i, count, dims, inter, k2, Codebook::Mul1);
            // each stored projection decoded whole, once
            let mut whole = Vec::new();
            for (p, proj) in PROJS.iter().enumerate() {
                let mut per_expert = Vec::new();
                for e in 0..count {
                    let t = m.tensor(&format!("layers.{i}.mlp.experts.{e}.{proj}.trellis"));
                    let su = m.tensor(&format!("layers.{i}.mlp.experts.{e}.{proj}.suh"));
                    let sv = m.tensor(&format!("layers.{i}.mlp.experts.{e}.{proj}.svh"));
                    per_expert.push(decode_ref(
                        k2,
                        &t.bytes,
                        &su.bytes,
                        &sv.bytes,
                        t.dim(0) * 16,
                        t.dim(1) * 16,
                    ));
                }
                let _ = p;
                whole.push(per_expert);
            }
            for cut in [Span { lo: 0, hi: 256 }, Span { lo: 128, hi: 256 }] {
                m.puts.clear();
                let w = load_as(&mut m, i, count, dims, inter, cut, false, Codebook::Mul1).unwrap();
                assert_eq!(w.codebook, Codebook::Mul1);
                assert_eq!((w.uniform_gu, w.uniform_d), (k2, k2));
                for (p, ((tw, su_name), sv_name)) in ["gt", "ut", "dt"]
                    .into_iter()
                    .zip(["suh_g", "suh_u", "suh_d"])
                    .zip(["svh_g", "svh_u", "svh_d"])
                    .enumerate()
                {
                    let words = m.find(&format!("layers.{i}.moe.exl3.{tw}")).unwrap();
                    let su = m.find(&format!("layers.{i}.moe.exl3.{su_name}")).unwrap();
                    let sv = m.find(&format!("layers.{i}.moe.exl3.{sv_name}")).unwrap();
                    let k = if p < 2 { dims } else { cut.len() }; // the rank's rows and columns
                    let n = if p < 2 { cut.len() } else { dims };
                    let per = k / 16 * (n / 16) * tile_bytes(k2);
                    assert_eq!(words.bytes.len(), count * per);
                    for e in 0..count {
                        let got = decode_ref(
                            k2,
                            &words.bytes[e * per..][..per],
                            &su.bytes[e * k * 2..][..k * 2],
                            &sv.bytes[e * n * 2..][..n * 2],
                            k,
                            n,
                        );
                        let full_n = if p < 2 { inter } else { dims };
                        let r0 = if p < 2 { 0 } else { cut.lo };
                        let c0 = if p < 2 { cut.lo } else { 0 };
                        for r in 0..k {
                            let want = &whole[p][e][(r0 + r) * full_n + c0..][..n];
                            for (w, g) in want.iter().zip(&got[r * n..][..n]) {
                                assert_eq!(w.to_bits(), g.to_bits(), "p={p} e={e} r={r}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Upstream cuda_exl3_mul1_test.zig:108's test.
    #[test]
    fn glm_exl3_an_experts_marker_must_be_the_codebook_it_is_loaded_as() {
        let mut rng = Rng::new(31);
        for stored in [Codebook::Mcg, Codebook::Mul1] {
            let mut m = Mock::new();
            synth_book(&mut m, &mut rng, 2, 1, 128, 128, 6, stored);
            let cut = Span { lo: 0, hi: 128 };
            let other = if stored == Codebook::Mcg {
                Codebook::Mul1
            } else {
                Codebook::Mcg
            };
            assert_eq!(
                load_as(&mut m, 2, 1, 128, 128, cut, false, other).err(),
                Some(LoadError::UnreadableExl3)
            );
            assert_eq!(
                load_as(&mut m, 2, 1, 128, 128, cut, false, Codebook::Inst3).err(),
                Some(LoadError::UnreadableExl3)
            );
            let w = load_as(&mut m, 2, 1, 128, 128, cut, false, stored).unwrap();
            assert_eq!(w.codebook, stored);
            if stored == Codebook::Mcg {
                assert_eq!(
                    load(&mut m, 2, 1, 128, 128, cut, false).unwrap().codebook,
                    Codebook::Mcg
                );
            }
        }
        assert_eq!(magic(Codebook::Mcg), Some(0xCBAC1FED));
        assert_eq!(magic(Codebook::Mul1), Some(0x83DCD12D));
        assert_eq!(magic(Codebook::Inst3), None);
    }

    /// Upstream cuda_exl3.zig:376's test.
    #[test]
    fn a_chunks_compacted_picks_end_before_the_common_scratch_at_every_row_count() {
        for rows in 1..3 * CHUNK_ROWS {
            let cap = rows.min(CHUNK_ROWS);
            assert!(picks_bytes(rows) >= cap * TOP_K * 4);
            assert_eq!(picks_bytes(rows) % 256, 0);
        }
    }
}
