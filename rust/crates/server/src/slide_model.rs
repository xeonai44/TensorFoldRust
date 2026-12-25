//! The served model as the Living Weights view draws it: layers, pockets
//! and shards, named as its family names them.
//!
//! Port of `zig/src/server/slide_model.zig` (300 lines). The family table
//! is `tensorfold_living::families`, the safetensors header reader is
//! `tensorfold_core::safetensors` (upstream `@import("core").safetensors`).
//! The graph's `model` view and `originals` snapshot wiring that call
//! `scan`/`written` are not wired into the server route yet.

use serde_json::{json, Value};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use tensorfold_core::safetensors::{
    header_size, parse_header_options, Entry, ParseOptions, Unsupported,
};
use tensorfold_living::families;
use tensorfold_living::family::Family;

/// A shard file: its size and identity on disk, the layers whose shared
/// expert it holds, and those tensors' bytes (upstream `slide_model.zig:10
/// Shard`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shard {
    pub name: String,
    pub bytes: u64,
    pub mtime: i128,
    pub inode: u64,
    pub layers: Vec<u16>,
    pub expert_bytes: u64,
}

/// The model's layers, its pockets and its shards, as the folder holds
/// them (upstream `slide_model.zig:13 Model`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Model {
    /// one letter a layer: M mamba, E MoE, * attention, - MLP, ? other
    pub kinds: String,
    /// the pocket's width in the shards (0: none written yet)
    pub pocket: usize,
    /// the MoE layers
    pub moe: Vec<u16>,
    /// the neurons each of them holds in the shards
    pub used: Vec<u16>,
    pub shards: Vec<Shard>,
}

/// The scan's failures (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    UnknownFamily,
    BadSafetensors,
    Io,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::BadConfig => "BadConfig",
            Error::UnknownFamily => "UnknownFamily",
            Error::BadSafetensors => "BadSafetensors",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The family a config names by its model_type; Nemotron's for one that
/// names none (upstream `familyOf`).
fn family_of(o: &serde_json::Map<String, Value>) -> Option<Family> {
    let Some(v) = o.get("model_type") else {
        return Some(families::NEMOTRON_H);
    };
    match v.as_str() {
        Some(s) => {
            let canon =
                tensorfold_core::checkpoint_config::canonical_model_type(s);
            families::by_model_type(canon)
        }
        None => None,
    }
}

fn read_json(path: &Path) -> Result<Value, Error> {
    let bytes = std::fs::read(path).map_err(|_| Error::Io)?;
    if bytes.len() > (1 << 24) {
        return Err(Error::BadConfig);
    }
    serde_json::from_slice(&bytes).map_err(|_| Error::BadConfig)
}

/// The folder's config, shard headers and stats; the pocket's rows read
/// where the shards hold one (upstream `scan`).
pub fn scan(dir: &Path) -> Result<Model, Error> {
    let config = read_json(&dir.join("config.json"))?;
    let config_obj = config.as_object().ok_or(Error::BadConfig)?;
    let f = family_of(config_obj).ok_or(Error::UnknownFamily)?;
    let keys = families::scoped(f, config_obj).ok_or(Error::BadConfig)?;
    let kinds_bytes = families::kinds(f, keys);
    let kinds = String::from_utf8_lossy(&kinds_bytes).to_string();
    let pocket = families::int_field(keys, f.keys.pocket).unwrap_or(0);
    let moe: Vec<u16> = kinds_bytes
        .iter()
        .enumerate()
        .filter(|(_, k)| **k == b'E')
        .map(|(l, _)| l as u16)
        .collect();
    let mut used = vec![0u16; moe.len()];
    let mut shards: Vec<Shard> = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|_| Error::Io)?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".safetensors") {
            continue;
        }
        let path = entry.path();
        let meta = std::fs::metadata(&path).map_err(|_| Error::Io)?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i128)
            .unwrap_or(0);
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt;
            meta.ino()
        };
        #[cfg(not(unix))]
        let inode = 0u64;
        let mut shard = Shard {
            name,
            bytes: meta.len(),
            mtime,
            inode,
            layers: Vec::new(),
            expert_bytes: 0,
        };
        let _ = read_shard(&path, &f, &mut shard, pocket, &moe, &mut used);
        shards.push(shard);
    }
    shards.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Model {
        kinds,
        pocket,
        moe,
        used,
        shards,
    })
}

fn read_at(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), Error> {
    file.seek(SeekFrom::Start(offset)).map_err(|_| Error::Io)?;
    file.read_exact(buf).map_err(|_| Error::Io)
}

/// The shard's header: the layers whose shared expert it holds and their
/// bytes, and the pocket's neurons in use there (upstream `readShard`).
pub(crate) fn read_shard(
    path: &Path,
    f: &Family,
    shard: &mut Shard,
    pocket: usize,
    moe: &[u16],
    used: &mut [u16],
) -> Result<(), Error> {
    let mut file = File::open(path).map_err(|_| Error::BadSafetensors)?;
    let mut len = [0u8; 8];
    read_at(&mut file, 0, &mut len).map_err(|_| Error::BadSafetensors)?;
    let n = header_size(u64::from_le_bytes(len), shard.bytes)
        .map_err(|_| Error::BadSafetensors)?;
    let mut text = vec![0u8; n];
    read_at(&mut file, 8, &mut text).map_err(|_| Error::BadSafetensors)?;
    let text = std::str::from_utf8(&text).map_err(|_| Error::BadSafetensors)?;
    let data_len = (shard.bytes - 8 - n as u64) as usize;
    let entries = parse_header_options(
        text,
        data_len,
        ParseOptions {
            prefixes: &[],
            unsupported: Unsupported::Omit,
        },
    )
    .map_err(|_| Error::BadSafetensors)?;
    let data = 8 + n as u64;
    let mut layers: Vec<u16> = Vec::new();
    for (name, e) in &entries {
        let expert = f.names.expert;
        let Some(at) = name.find(expert) else {
            continue;
        };
        shard.expert_bytes = shard
            .expert_bytes
            .checked_add((e.end - e.start) as u64)
            .ok_or(Error::BadSafetensors)?;
        let layer = f
            .expert_layer(name)
            .and_then(|l| u16::try_from(l).ok())
            .ok_or(Error::BadSafetensors)?;
        if !layers.contains(&layer) {
            layers.push(layer);
        }
        if pocket == 0 {
            continue;
        }
        let leaf = &name[at + expert.len()..];
        let proj = f.up_input();
        if !leaf.starts_with(proj) || leaf.len() <= proj.len() || leaf.as_bytes()[proj.len()] != b'.' {
            continue;
        }
        let part = &leaf[proj.len() + 1..];
        if part != "scales" && part != "biases" {
            continue;
        }
        let Some(slot) = moe.iter().position(|l| *l == layer) else {
            continue;
        };
        let n_used = in_use(&mut file, data, e, pocket)?;
        if slot < used.len() {
            used[slot] = used[slot].max(n_used);
        }
    }
    layers.sort_unstable();
    shard.layers = layers;
    Ok(())
}

/// Neurons in use among a per-row tensor's last `pocket` rows (bf16
/// scales or biases): up to the last not all zero (upstream `inUse`).
fn in_use(
    file: &mut File,
    data: u64,
    e: &Entry,
    pocket: usize,
) -> Result<u16, Error> {
    if e.shape.len() != 2 || e.shape[1] < 1 || e.shape[0] < pocket {
        return Ok(0);
    }
    let Some(row) = e.shape[1].checked_mul(2) else {
        return Ok(0);
    };
    let Some(need) = e.shape[0].checked_mul(row) else {
        return Ok(0);
    };
    if need > e.end - e.start {
        return Ok(0);
    }
    let Some(len) = pocket.checked_mul(row) else {
        return Ok(0);
    };
    if len == 0 {
        return Ok(0);
    }
    let offset = data
        + e.start as u64
        + ((e.shape[0] - pocket) * row) as u64;
    let mut bytes = vec![0u8; len];
    match read_at(file, offset, &mut bytes) {
        Ok(()) => {}
        Err(_) => return Ok(0),
    }
    let mut last = 0usize;
    for r in 0..pocket {
        if bytes[r * row..(r + 1) * row].iter().any(|b| *b != 0) {
            last = r + 1;
        }
    }
    u16::try_from(last).map_err(|_| Error::BadSafetensors)
}

/// The shards a save changed (size, inode or time moved, or new) and
/// their shared experts' bytes (upstream `written`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Written {
    pub files: Vec<String>,
    pub bytes: u64,
}

pub fn written(before: &[Shard], after: &[Shard]) -> Written {
    let mut w = Written::default();
    for s in after {
        let old = before.iter().find(|b| b.name == s.name);
        if let Some(b) = old {
            if b.bytes == s.bytes && b.mtime == s.mtime && b.inode == s.inode {
                continue;
            }
        }
        w.files.push(s.name.clone());
        w.bytes += s.expert_bytes;
    }
    w
}

fn ints(xs: &[u16]) -> Value {
    Value::Array(xs.iter().map(|x| json!(*x)).collect())
}

/// {"layers", "kinds", "pocket": {"neurons", "layers", "used"}, "shards":
/// [{"name", "bytes", "pocket", "layers"}]} (upstream `value`).
pub fn value(m: &Model) -> Value {
    let shards: Vec<Value> = m
        .shards
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "bytes": s.bytes,
                "pocket": m.pocket > 0 && s.expert_bytes > 0,
                "layers": ints(&s.layers),
            })
        })
        .collect();
    json!({
        "layers": m.kinds.len(),
        "kinds": m.kinds,
        "pocket": {
            "neurons": m.pocket,
            "layers": ints(&m.moe),
            "used": ints(&m.used),
        },
        "shards": shards,
    })
}

/// The folder a scan reads (used by callers and tests).
pub fn folder(dir: &Path) -> PathBuf {
    dir.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_living::family::{Activation, Experts, Keys, Names, Neuron, Quant};

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-slide-model-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(
        dir: &Path,
        name: &str,
        tensors: &[(&str, &str, [usize; 2], &[u8])],
    ) {
        let mut head = String::from("{");
        let mut data: Vec<u8> = Vec::new();
        for (i, (tname, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if i > 0 {
                head.push_str(", ");
            }
            head.push_str(&format!(
                "\"{tname}\": {{\"dtype\": \"{dtype}\", \"shape\": [{}, {}], \"data_offsets\": [{}, {}]}}",
                shape[0],
                shape[1],
                data.len(),
                data.len() + bytes.len()
            ));
            data.extend_from_slice(bytes);
        }
        head.push('}');
        let mut out = Vec::new();
        out.extend_from_slice(&(head.len() as u64).to_le_bytes());
        out.extend_from_slice(head.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(dir.join(name), out).unwrap();
    }

    /// Mirrors `slide_model.zig` "a folder's layers, pockets in use and
    /// shards; a save's files and bytes".
    #[test]
    fn a_folders_layers_pockets_in_use_and_shards_a_saves_files_and_bytes() {
        let dir = tmpdir("folder");
        std::fs::write(
            dir.join("config.json"),
            r#"{"layers_block_type": ["mamba", "moe", "attention", "moe"], "tensorfold_learned_neurons": 64}"#,
        )
        .unwrap();
        let mut scales = vec![0u8; 128 * 2];
        scales[64 * 2 + 1] = 0x3f;
        scales[(64 + 2) * 2 + 1] = 0x3f;
        let zeros = vec![0u8; 128 * 2];
        write_shard(
            &dir,
            "model-00001-of-00002.safetensors",
            &[
                ("backbone.layers.1.mixer.shared_experts.up_proj.scales", "BF16", [128, 1], &scales),
                ("backbone.layers.1.mixer.shared_experts.up_proj.biases", "BF16", [128, 1], &zeros),
                ("backbone.layers.0.mixer.in_proj.scales", "BF16", [128, 1], &zeros),
            ],
        );
        write_shard(
            &dir,
            "model-00002-of-00002.safetensors",
            &[("backbone.layers.3.mixer.shared_experts.up_proj.scales", "BF16", [128, 1], &zeros)],
        );
        let m = scan(&dir).unwrap();
        assert_eq!(m.kinds, "ME*E");
        assert_eq!(m.pocket, 64);
        assert_eq!(m.moe, vec![1, 3]);
        assert_eq!(m.used, vec![3, 0]);
        assert_eq!(m.shards.len(), 2);
        assert_eq!(m.shards[0].layers, vec![1]);
        assert_eq!(m.shards[0].expert_bytes, 512);
        write_shard(
            &dir,
            "model-00002-of-00002.safetensors",
            &[
                ("backbone.layers.3.mixer.shared_experts.up_proj.scales", "BF16", [128, 1], &scales),
                ("backbone.layers.3.mixer.shared_experts.up_proj.biases", "BF16", [128, 1], &zeros),
            ],
        );
        let again = scan(&dir).unwrap();
        assert_eq!(again.used, vec![3, 3]);
        let w = written(&m.shards, &again.shards);
        assert_eq!(w.files.len(), 1);
        assert_eq!(w.files[0], "model-00002-of-00002.safetensors");
        assert_eq!(w.bytes, 512);
        let text = serde_json::to_string(&value(&again)).unwrap();
        assert!(
            text.contains("\"pocket\":{\"neurons\":64,\"layers\":[1,3],\"used\":[3,3]}"),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn swiglu_family() -> Family {
        Family {
            model_type: "swiglu_scan_test",
            names: Names {
                layers: "language_model.model.layers.",
                expert: "mlp.shared_expert.",
                inputs: &["gate_proj", "up_proj"],
                output: "down_proj",
                mtp: None,
            },
            neuron: Neuron {
                act: Activation::Swiglu,
                gated: false,
                margin: 0.5,
                sharp: 16.0,
            },
            quant: Quant { bits: 4, group: 32 },
            keys: Keys {
                width: "shared_expert_intermediate_size",
                ..Keys::default()
            },
            experts: Experts::Every,
            widths: None,
            neurons: 64,
        }
    }

    /// Mirrors `slide_model.zig` "a SwiGLU pocket counts its neurons by
    /// their up rows: one retired with its gate row left is free".
    #[test]
    fn a_swiglu_pocket_counts_its_neurons_by_their_up_rows() {
        let dir = tmpdir("swiglu");
        let f = swiglu_family();
        let mut gate = vec![0u8; 64 * 2];
        let mut up = vec![0u8; 64 * 2];
        for r in [0usize, 1, 2] {
            gate[(32 + r) * 2 + 1] = 0x3f;
        }
        for r in [0usize, 1] {
            up[(32 + r) * 2 + 1] = 0x3f;
        }
        write_shard(
            &dir,
            "model.safetensors",
            &[
                ("language_model.model.layers.0.mlp.shared_expert.gate_proj.scales", "BF16", [64, 1], &gate),
                ("language_model.model.layers.0.mlp.shared_expert.up_proj.scales", "BF16", [64, 1], &up),
            ],
        );
        let path = dir.join("model.safetensors");
        let mut shard = Shard {
            name: "model.safetensors".into(),
            bytes: std::fs::metadata(&path).unwrap().len(),
            mtime: 0,
            inode: 0,
            layers: Vec::new(),
            expert_bytes: 0,
        };
        let mut used = [0u16; 1];
        read_shard(&path, &f, &mut shard, 32, &[0], &mut used).unwrap();
        assert_eq!(used[0], 2);
        assert_eq!(f.up_input(), "up_proj");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `slide_model.zig` "a shard whose header would overflow a
    /// sum, a layer or a row read is refused with an error".
    #[test]
    fn a_shard_header_whose_sum_layer_or_row_read_overflows_is_refused() {
        let dir = tmpdir("overflow");
        let f = swiglu_family();
        let p = "language_model.model.layers.";
        let big = "\"dtype\":\"U8\",\"shape\":[9223372036854775807],\"data_offsets\":[0,9223372036854775807]";
        let headers = [
            format!(
                "{{\"{p}0.mlp.shared_expert.a.weight\":{{{big}}},\"{p}1.mlp.shared_expert.a.weight\":{{{big}}},\"{p}2.mlp.shared_expert.a.weight\":{{{big}}}}}"
            ),
            format!(
                "{{\"{p}65536.mlp.shared_expert.down_proj.weight\":{{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}}}"
            ),
            format!(
                "{{\"{p}0.mlp.shared_expert.up_proj.scales\":{{\"dtype\":\"BF16\",\"shape\":[4611686018427387904,2],\"data_offsets\":[0,4]}}}}"
            ),
            format!(
                "{{\"{p}0.mlp.shared_expert.up_proj.scales\":{{\"dtype\":\"BF16\",\"shape\":[2,34359738368],\"data_offsets\":[0,4]}}}}"
            ),
        ];
        for h in headers {
            let mut bytes: Vec<u8> = vec![0u8; 8];
            bytes.extend_from_slice(&(h.len() as u64).to_le_bytes());
            // the upstream test writes the header length at bytes[0..8]
            bytes[..8].copy_from_slice(&(h.len() as u64).to_le_bytes());
            bytes.extend_from_slice(h.as_bytes());
            bytes.extend_from_slice(&[0u8; 4]);
            std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
            let path = dir.join("model.safetensors");
            let mut shard = Shard {
                name: "model.safetensors".into(),
                bytes: bytes.len() as u64,
                mtime: 0,
                inode: 0,
                layers: Vec::new(),
                expert_bytes: 0,
            };
            let mut used = [0u16; 1];
            assert_eq!(
                read_shard(&path, &f, &mut shard, 1, &[0], &mut used),
                Err(Error::BadSafetensors),
                "{h}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `slide_model.zig` "a qwen4_moe config, transformers' name
    /// for qwen4_exp, names Flash Next's family".
    #[test]
    fn a_qwen4_moe_config_names_flash_nexts_family() {
        let v: Value = serde_json::from_str(r#"{"model_type": "qwen4_moe"}"#).unwrap();
        let f = family_of(v.as_object().unwrap()).unwrap();
        assert_eq!(f.model_type, families::QWEN4_EXP.model_type);
    }
}
