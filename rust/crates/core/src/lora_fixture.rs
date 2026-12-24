//! Synthetic dense and shipped checkpoint folders and PEFT adapters for the
//! merge tests: no model, no GPU.
//!
//! Port of `zig/src/core/lora_fixture.zig` (227 lines) for the Rust test
//! suite. Upstream's `testing.TmpDir`/arena become a unique scratch
//! directory cleaned on drop and owned vectors; the PEFT/checkpoint shapes
//! and values are the same.

use crate::affine4_host;
use crate::lora_merge as lm;
use crate::lora_merge_dir as dir;
use crate::lora_plan as lp;
use crate::lora_shards::{self as sh};
use crate::shard_edit::{self, New, Replacement};
use crate::test_rng::Rng;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tensorfold_safetensors::DType;

pub const BASE_CONFIG: &str =
    r#"{"model_type":"x","quantization":{"group_size":64,"bits":4,"mode":"affine"}}"#;
pub const SHARD_NAMES: [&str; 2] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];
pub const FILES: [&str; 4] = [
    "config.json",
    "model.safetensors.index.json",
    SHARD_NAMES[0],
    SHARD_NAMES[1],
];
pub const MODULE: &str = "backbone.layers.0.mixer.in_proj";

static SERIAL: AtomicU64 = AtomicU64::new(0);

/// A scratch root unique to the test process, cleaned on drop.
pub struct Scratch {
    pub root: PathBuf,
}

impl Scratch {
    pub fn new() -> Scratch {
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tf-lora-{}-{serial}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("scratch root");
        Scratch { root }
    }

    pub fn path(&self, parts: &[&str]) -> PathBuf {
        let mut path = self.root.clone();
        for part in parts {
            path.push(part);
        }
        path
    }

    pub fn read(&self, folder: &str, name: &str) -> Vec<u8> {
        fs::read(self.path(&[folder, name])).expect("read scratch file")
    }

    pub fn write(&self, folder: &str, name: &str, data: impl AsRef<[u8]>) {
        let path = self.path(&[folder, name]);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("parent");
        }
        fs::write(path, data).expect("write scratch file");
    }

    /// The names in `folder` (relative to the scratch root), sorted.
    pub fn list(&self, folder: &str) -> Vec<String> {
        let Ok(entries) = fs::read_dir(self.path(&[folder])) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .map(|e| {
                e.expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

pub fn contains(hay: &str, needle: &str) -> bool {
    hay.contains(needle)
}

pub fn absent(s: &Scratch, name: &str) -> bool {
    matches!(fs::symlink_metadata(s.path(&[name])), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

/// One tensor for a fixture file.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

pub fn tensor(
    name: impl Into<String>,
    dtype: DType,
    shape: &[usize],
    bytes: impl Into<Vec<u8>>,
) -> Tensor {
    Tensor {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        bytes: bytes.into(),
    }
}

pub fn create(
    s: &Scratch,
    folder: &str,
    name: &str,
    metadata: &[(&str, &str)],
    tensors: &[Tensor],
) -> Result<(), shard_edit::ShardEditError> {
    let refs: Vec<New<'_>> = tensors
        .iter()
        .map(|t| New {
            name: &t.name,
            dtype: t.dtype,
            shape: &t.shape,
            bytes: &t.bytes,
        })
        .collect();
    let path = s.path(&[folder, name]);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("parent");
    }
    shard_edit::create(&path, metadata, &refs)
}

pub fn overwrite(
    s: &Scratch,
    folder: &str,
    edits: &[Tensor],
) -> Result<(), shard_edit::ShardEditError> {
    let refs: Vec<Replacement<'_>> = edits
        .iter()
        .map(|t| Replacement {
            name: &t.name,
            dtype: t.dtype,
            shape: &t.shape,
            bytes: &t.bytes,
            drop: &[],
        })
        .collect();
    shard_edit::overwrite(&s.path(&[folder]), &refs)
}

fn u32_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn u16_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The three leaves and the dense weight of a projection whose values are
/// `vals` (each exactly a bf16).
pub fn leaves(
    name: &str,
    n: usize,
    k: usize,
    vals: &[f32],
    dense: &mut Vec<Tensor>,
    quantized: &mut Vec<Tensor>,
) {
    let bf: Vec<u16> = vals.iter().map(|&v| affine4_host::bf16_of(v)).collect();
    let mut q = lm::alloc_quant(n, k, 64).expect("quant table");
    if lm::quantize(64, vals, &mut q).expect("quantize") .is_some() {
        panic!("NonFinite");
    }
    let group = vec![n, k / 64];
    dense.push(tensor(
        format!("{name}.weight"),
        DType::BF16,
        &[n, k],
        u16_bytes(&bf),
    ));
    quantized.push(tensor(
        format!("{name}.weight"),
        DType::U32,
        &[n, k / 8],
        u32_bytes(&q.words),
    ));
    quantized.push(tensor(
        format!("{name}.scales"),
        DType::BF16,
        &group,
        u16_bytes(&q.scales),
    ));
    quantized.push(tensor(
        format!("{name}.biases"),
        DType::BF16,
        &group,
        u16_bytes(&q.biases),
    ));
}

/// Pseudo-random bf16-exact values.
pub fn random_values(count: usize, seed: u64) -> Vec<f32> {
    let mut prng = Rng::new(seed);
    (0..count)
        .map(|_| affine4_host::f32_of(affine4_host::bf16_of((prng.float32() - 0.5) * 0.2)))
        .collect()
}

/// The folders `dense` and `base` (shipped): layer 0 in_proj (8 x 128) in
/// shard 1, layer 1 out_proj (8 x 64) in 2.
pub fn make_base(s: &Scratch, config: &str) -> PathBuf {
    let base = s.path(&["base"]);
    fs::create_dir_all(&base).expect("base dir");
    let mut dense: Vec<Tensor> = Vec::new();
    let mut first: Vec<Tensor> = Vec::new();
    first.push(tensor(
        "backbone.embeddings.weight",
        DType::BF16,
        &[2, 4],
        b"0123456789abcdef".to_vec(),
    ));
    leaves(
        MODULE,
        8,
        128,
        &random_values(8 * 128, 1),
        &mut dense,
        &mut first,
    );
    let mut second: Vec<Tensor> = Vec::new();
    leaves(
        "backbone.layers.1.mixer.out_proj",
        8,
        64,
        &random_values(8 * 64, 2),
        &mut dense,
        &mut second,
    );
    second.push(tensor(
        "backbone.layers.1.norm.weight",
        DType::BF16,
        &[4],
        b"ABCDEFGH".to_vec(),
    ));
    let mut index = String::from(r#"{"metadata":{},"weight_map":{"#);
    for (i, tensors) in [&first, &second].into_iter().enumerate() {
        create(
            s,
            "base",
            SHARD_NAMES[i],
            &[("format", "mlx")],
            tensors,
        )
        .expect("create base shard");
        for (j, t) in tensors.iter().enumerate() {
            if i != 0 || j != 0 {
                index.push(',');
            }
            index.push_str(&format!(
                "\"{}\":\"{}\"",
                t.name, SHARD_NAMES[i]
            ));
        }
    }
    index.push_str("}}");
    s.write("base", "model.safetensors.index.json", index);
    s.write("base", "config.json", config);
    fs::create_dir_all(s.path(&["dense"])).expect("dense dir");
    create(s, "dense", "model.safetensors", &[], &dense).expect("create dense");
    base
}

/// A one-projection pair of folders `dense` and `base` (one shard, no
/// index) around `vals` (n x k, k a multiple of 64).
pub fn make_single(s: &Scratch, n: usize, k: usize, vals: &[f32]) -> PathBuf {
    let mut dense: Vec<Tensor> = Vec::new();
    let mut quantized: Vec<Tensor> = Vec::new();
    leaves(MODULE, n, k, vals, &mut dense, &mut quantized);
    fs::create_dir_all(s.path(&["dense"])).expect("dense dir");
    fs::create_dir_all(s.path(&["base"])).expect("base dir");
    create(s, "dense", "model.safetensors", &[], &dense).expect("create dense");
    create(
        s,
        "base",
        "model.safetensors",
        &[("format", "mlx")],
        &quantized,
    )
    .expect("create base");
    s.write("base", "config.json", BASE_CONFIG);
    s.path(&["base"])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Linear,
    Stacked,
    Plain,
    DenseAbsent,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub dense: String,
    /// The module's name in the shipped checkpoint.
    pub shipped: String,
    pub n: usize,
    pub k: usize,
    pub kind: Kind,
}

impl Entry {
    pub fn new(dense: &str, shipped: &str) -> Entry {
        Entry {
            dense: dense.to_string(),
            shipped: shipped.to_string(),
            n: 8,
            k: 128,
            kind: Kind::Linear,
        }
    }

    pub fn k(mut self, k: usize) -> Entry {
        self.k = k;
        self
    }

    pub fn kind(mut self, kind: Kind) -> Entry {
        self.kind = kind;
        self
    }
}

/// `dense` and `base` folders (one shard each, no index) holding
/// `entries`, the shipped one under the shipped names.
pub fn make_named(s: &Scratch, entries: &[Entry]) -> PathBuf {
    let mut dense: Vec<Tensor> = Vec::new();
    let mut quantized: Vec<Tensor> = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        let zeros = vec![0u8; 2 * e.n * e.k * 2];
        match e.kind {
            Kind::Linear | Kind::DenseAbsent => {
                let before = dense.len();
                leaves(
                    &e.shipped,
                    e.n,
                    e.k,
                    &random_values(e.n * e.k, 10 + i as u64),
                    &mut dense,
                    &mut quantized,
                );
                dense[before].name = format!("{}.weight", e.dense);
                if e.kind == Kind::DenseAbsent {
                    dense.pop();
                }
            }
            Kind::Stacked => {
                quantized.push(tensor(
                    format!("{}.weight", e.shipped),
                    DType::U32,
                    &[2, e.n, e.k / 8],
                    zeros[..2 * e.n * e.k * 4 / 8].to_vec(),
                ));
                quantized.push(tensor(
                    format!("{}.scales", e.shipped),
                    DType::BF16,
                    &[2, e.n, e.k / 64],
                    zeros[..2 * e.n * e.k * 2 / 64].to_vec(),
                ));
                quantized.push(tensor(
                    format!("{}.biases", e.shipped),
                    DType::BF16,
                    &[2, e.n, e.k / 64],
                    zeros[..2 * e.n * e.k * 2 / 64].to_vec(),
                ));
                dense.push(tensor(
                    format!("{}.weight", e.dense),
                    DType::BF16,
                    &[2, e.n, e.k],
                    zeros[..2 * e.n * e.k * 2].to_vec(),
                ));
            }
            Kind::Plain => {
                quantized.push(tensor(
                    format!("{}.weight", e.shipped),
                    DType::BF16,
                    &[e.n, e.k],
                    zeros[..e.n * e.k * 2].to_vec(),
                ));
                dense.push(tensor(
                    format!("{}.weight", e.dense),
                    DType::BF16,
                    &[e.n, e.k],
                    zeros[..e.n * e.k * 2].to_vec(),
                ));
            }
        }
    }
    fs::create_dir_all(s.path(&["dense"])).expect("dense dir");
    fs::create_dir_all(s.path(&["base"])).expect("base dir");
    create(s, "dense", "model.safetensors", &[], &dense).expect("create dense");
    create(
        s,
        "base",
        "model.safetensors",
        &[("format", "mlx")],
        &quantized,
    )
    .expect("create base");
    s.write("base", "config.json", BASE_CONFIG);
    s.path(&["base"])
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub module: &'static str,
    pub n: usize,
    pub k: usize,
    pub r: usize,
    pub zero: bool,
    pub neg_zero: bool,
    pub nan: bool,
    pub value: Option<f32>,
}

impl Default for Spec {
    fn default() -> Spec {
        Spec {
            module: MODULE,
            n: 8,
            k: 128,
            r: 2,
            zero: false,
            neg_zero: false,
            nan: false,
            value: None,
        }
    }
}

pub static DEFAULT_SPECS: [Spec; 1] = [Spec {
    module: MODULE,
    n: 8,
    k: 128,
    r: 2,
    zero: false,
    neg_zero: false,
    nan: false,
    value: None,
}];

#[derive(Clone, Debug)]
pub struct Adapter<'a> {
    pub specs: &'a [Spec],
    pub alpha: &'a str,
    pub extra: &'a str,
    pub names: Option<&'a [&'a str]>,
    pub rank: &'a str,
}

impl Default for Adapter<'_> {
    fn default() -> Adapter<'static> {
        Adapter {
            specs: &DEFAULT_SPECS,
            alpha: "4",
            extra: "",
            names: None,
            rank: "2",
        }
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// An adapter folder: A and B for each spec; `value` fills both factors,
/// `names` replaces the tensor names.
pub fn make_adapter(s: &Scratch, o: &Adapter<'_>) -> PathBuf {
    let folder = s.path(&["adapter"]);
    fs::create_dir_all(&folder).expect("adapter dir");
    let mut prng = Rng::new(5);
    let mut tensors: Vec<Tensor> = Vec::new();
    for (i, sp) in o.specs.iter().enumerate() {
        let mut la = vec![0.0f32; sp.r * sp.k];
        for v in &mut la {
            *v = match sp.value {
                Some(value) => value,
                None => (prng.float32() - 0.5) * 0.1,
            };
        }
        let mut lb = vec![0.0f32; sp.n * sp.r];
        for v in &mut lb {
            *v = if sp.neg_zero {
                -0.0
            } else if sp.zero {
                0.0
            } else {
                match sp.value {
                    Some(value) => value,
                    None => (prng.float32() - 0.5) * 0.1,
                }
            };
        }
        if sp.nan {
            la[0] = f32::NAN;
        }
        let an = match o.names {
            Some(nm) => nm[2 * i].to_string(),
            None => format!("base_model.model.{}.lora_A.weight", sp.module),
        };
        let bn = match o.names {
            Some(nm) => nm[2 * i + 1].to_string(),
            None => format!("base_model.model.{}.lora_B.weight", sp.module),
        };
        tensors.push(tensor(an, DType::F32, &[sp.r, sp.k], f32_bytes(&la)));
        tensors.push(tensor(bn, DType::F32, &[sp.n, sp.r], f32_bytes(&lb)));
    }
    create(s, "adapter", "adapter_model.safetensors", &[], &tensors)
        .expect("create adapter");
    s.write(
        "adapter",
        "adapter_config.json",
        format!(
            "{{\"peft_type\":\"LORA\",\"r\":{},\"lora_alpha\":{}{}}}",
            o.rank, o.alpha, o.extra
        ),
    );
    folder
}

pub struct RunResult {
    pub code: u8,
    pub out: String,
    pub err: String,
}

/// `merge` of the scratch folders `dense` and `base` into `merged`, with
/// the messages it printed.
pub fn merge(s: &Scratch, base: &Path, adapter: &Path) -> RunResult {
    let mut out: Vec<u8> = Vec::new();
    let mut err: Vec<u8> = Vec::new();
    let dense = s.path(&["dense"]);
    let dest = s.path(&["merged"]);
    let code = dir::run(
        &mut out,
        &mut err,
        Some(&dense),
        adapter,
        &dest,
        base,
    );
    RunResult {
        code,
        out: String::from_utf8_lossy(&out).into_owned(),
        err: String::from_utf8_lossy(&err).into_owned(),
    }
}

pub struct GateResult {
    pub ok: bool,
    pub out: String,
}

/// The tf-merge-check gates on the scratch folders, with what they printed.
pub fn gates(s: &Scratch, base: &Path, adapter: &Path) -> GateResult {
    let mut out: Vec<u8> = Vec::new();
    let dense = s.path(&["dense"]);
    let dest = s.path(&["merged"]);
    let ok = dir::gate::check(&mut out, Some(&dense), adapter, &dest, base)
        .expect("gates");
    GateResult {
        ok,
        out: String::from_utf8_lossy(&out).into_owned(),
    }
}

/// `merge`'s default on the scratch folders: the adapter folded onto
/// `base`'s own scales into `merged`.
pub fn fold(s: &Scratch, base: &Path, adapter: &Path) -> RunResult {
    let mut out: Vec<u8> = Vec::new();
    let mut err: Vec<u8> = Vec::new();
    let dest = s.path(&["merged"]);
    let code = dir::run(&mut out, &mut err, None, adapter, &dest, base);
    RunResult {
        code,
        out: String::from_utf8_lossy(&out).into_owned(),
        err: String::from_utf8_lossy(&err).into_owned(),
    }
}

/// The fold's tf-merge-check gates on the scratch folders, with what they
/// printed.
pub fn fold_gates(s: &Scratch, base: &Path, adapter: &Path) -> GateResult {
    let mut out: Vec<u8> = Vec::new();
    let dest = s.path(&["merged"]);
    let ok = dir::gate::check(&mut out, None, adapter, &dest, base)
        .expect("gates");
    GateResult {
        ok,
        out: String::from_utf8_lossy(&out).into_owned(),
    }
}

/// A `Shards` reader with a private error sink (the merge's writer is not
/// needed by the tests' tampering helpers).
pub fn shards_at(path: &Path) -> (lp::Shards, Vec<u8>) {
    let mut err: Vec<u8> = Vec::new();
    let shards = sh::Shards::init(&mut err, path).expect("shards");
    (shards, err)
}
