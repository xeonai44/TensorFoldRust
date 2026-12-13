//! Small synthetic shards and a recording byte sink for the actual tower
//! weight loader.
//!
//! Port of `zig/src/vision/qwen_cuda_weights_fixture.zig` (180 lines). The
//! caller's `TmpDir` becomes a path; `directory` (a formatter over the Zig
//! test runner's cache) has no counterpart.

use std::path::Path;

/// The tower's dimensions.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:4  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub depth: usize,
    pub out_hidden: usize,
}

impl Config {
    /// The merged width.
    ///
    /// Upstream: `qwen_cuda_weights_fixture.zig:10  pub fn merged`.
    pub fn merged(&self) -> usize {
        self.hidden * 4
    }
}

/// The one default config.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:13  pub const config`.
pub const CONFIG: Config = Config {
    hidden: 2,
    intermediate: 3,
    depth: 2,
    out_hidden: 5,
};

/// One tensor of the synthetic checkpoint: its suffix and shape.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:45  pub const Tensor`.
#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    pub suffix: &'static str,
    pub shape: &'static [usize],
}

/// The tensors of the synthetic checkpoint.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:46  pub const tensors`.
pub const TENSORS: &[Tensor] = &[
    Tensor {
        suffix: "patch_embed.proj.weight",
        shape: &[2, 2, 16, 16, 3],
    },
    Tensor {
        suffix: "patch_embed.proj.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "pos_embed.weight",
        shape: &[2304, 2],
    },
    Tensor {
        suffix: "blocks.0.norm1.weight",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.0.norm1.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.0.attn.qkv.weight",
        shape: &[6, 2],
    },
    Tensor {
        suffix: "blocks.0.attn.qkv.bias",
        shape: &[6],
    },
    Tensor {
        suffix: "blocks.0.attn.proj.weight",
        shape: &[2, 2],
    },
    Tensor {
        suffix: "blocks.0.attn.proj.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.0.norm2.weight",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.0.norm2.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.0.mlp.linear_fc1.weight",
        shape: &[3, 2],
    },
    Tensor {
        suffix: "blocks.0.mlp.linear_fc1.bias",
        shape: &[3],
    },
    Tensor {
        suffix: "blocks.0.mlp.linear_fc2.weight",
        shape: &[2, 3],
    },
    Tensor {
        suffix: "blocks.0.mlp.linear_fc2.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.1.norm1.weight",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.1.norm1.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.1.attn.qkv.weight",
        shape: &[6, 2],
    },
    Tensor {
        suffix: "blocks.1.attn.qkv.bias",
        shape: &[6],
    },
    Tensor {
        suffix: "blocks.1.attn.proj.weight",
        shape: &[2, 2],
    },
    Tensor {
        suffix: "blocks.1.attn.proj.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.1.norm2.weight",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.1.norm2.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "blocks.1.mlp.linear_fc1.weight",
        shape: &[3, 2],
    },
    Tensor {
        suffix: "blocks.1.mlp.linear_fc1.bias",
        shape: &[3],
    },
    Tensor {
        suffix: "blocks.1.mlp.linear_fc2.weight",
        shape: &[2, 3],
    },
    Tensor {
        suffix: "blocks.1.mlp.linear_fc2.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "merger.norm.weight",
        shape: &[2],
    },
    Tensor {
        suffix: "merger.norm.bias",
        shape: &[2],
    },
    Tensor {
        suffix: "merger.linear_fc1.weight",
        shape: &[8, 8],
    },
    Tensor {
        suffix: "merger.linear_fc1.bias",
        shape: &[8],
    },
    Tensor {
        suffix: "merger.linear_fc2.weight",
        shape: &[5, 8],
    },
    Tensor {
        suffix: "merger.linear_fc2.bias",
        shape: &[5],
    },
];

/// How the synthetic checkpoint is written.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:79  pub const Options`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub hf: bool,
    pub indexed: bool,
    pub missing: Option<usize>,
    pub wrong_dtype: bool,
    pub wrong_patch_shape: bool,
    pub extra: bool,
    pub mixed: bool,
}

/// Distinct bf16 bit patterns make every channel, frame and spatial
/// permutation observable.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:90  pub fn value`.
pub fn value(tensor: usize, element: usize) -> u16 {
    ((tensor * 7919 + element * 17 + 0x3800) % 0x10000) as u16
}

/// The elements a shape holds.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:94  pub fn count`.
pub fn count(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Appends one tensor's header entry and its bf16 data.
fn append_tensor(
    header: &mut String,
    data: &mut Vec<u8>,
    name: &str,
    shape: &[usize],
    dtype: &str,
    id: usize,
    hf: bool,
) {
    let shape_text = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let size = 2 * count(shape);
    let comma = if header.len() == 1 { "" } else { "," };
    header.push_str(&format!(
        "{comma}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_text}],\"data_offsets\":[{},{size}]}}",
        data.len(),
        size = data.len() + size
    ));
    let begin = data.len();
    data.resize(begin + size, 0);
    for i in 0..count(shape) {
        let mut stored = i;
        if id == 0 && hf && shape.len() == 5 && shape[1] == 3 {
            let output = i / 1536;
            let channel = (i / 512) % 3;
            let time_y_x = i % 512;
            stored = output * 1536 + time_y_x * 3 + channel;
        }
        data[begin + i * 2..][..2].copy_from_slice(&value(id, stored).to_le_bytes());
    }
}

/// Writes one shard (or the shard half of an indexed file).
fn shard(dir: &Path, name: &str, options: Options, parity: Option<usize>) -> std::io::Result<()> {
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (i, tensor) in TENSORS.iter().enumerate() {
        if options.missing == Some(i) || parity.is_some_and(|p| i % 2 != p) {
            continue;
        }
        let full = format!(
            "{}{}",
            if options.hf {
                "model.visual."
            } else {
                "vision_tower."
            },
            tensor.suffix
        );
        let patch_shape: &[usize] = if options.hf {
            if options.wrong_patch_shape {
                &[2, 3, 2, 8, 32]
            } else {
                &[2, 3, 2, 16, 16]
            }
        } else if options.wrong_patch_shape {
            &[2, 2, 16, 8, 6]
        } else {
            tensor.shape
        };
        let shape = if i == 0 { patch_shape } else { tensor.shape };
        append_tensor(
            &mut header,
            &mut data,
            &full,
            shape,
            if options.wrong_dtype && i == 0 {
                "F16"
            } else {
                "BF16"
            },
            i,
            options.hf,
        );
    }
    if parity.is_none_or(|p| p == 0) {
        if options.extra {
            append_tensor(
                &mut header,
                &mut data,
                if options.hf {
                    "model.visual.extra"
                } else {
                    "vision_tower.extra"
                },
                &[1],
                "BF16",
                22,
                false,
            );
        }
        if options.mixed {
            append_tensor(
                &mut header,
                &mut data,
                "vision_tower.patch_embed.proj.weight",
                &[2, 2, 16, 16, 3],
                "BF16",
                0,
                false,
            );
        }
        append_tensor(
            &mut header,
            &mut data,
            "language_model.unrelated",
            &[1],
            "BF16",
            23,
            false,
        );
    }
    header.push('}');
    let mut image = Vec::with_capacity(8 + header.len() + data.len());
    image.extend_from_slice(&(header.len() as u64).to_le_bytes());
    image.extend_from_slice(header.as_bytes());
    image.extend_from_slice(&data);
    std::fs::write(dir.join(name), image)
}

/// Writes the synthetic checkpoint into `dir`.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:160  pub fn write`.
pub fn write(dir: &Path, options: Options) -> std::io::Result<()> {
    if !options.indexed {
        return shard(dir, "model.safetensors", options, None);
    }
    shard(dir, "model-00001-of-00002.safetensors", options, Some(0))?;
    shard(dir, "model-00002-of-00002.safetensors", options, Some(1))?;
    let mut map = String::from("{\"weight_map\":{");
    for (i, tensor) in TENSORS.iter().enumerate() {
        if i > 0 {
            map.push(',');
        }
        map.push_str(&format!(
            "\"{}{}\":\"model-0000{}-of-00002.safetensors\"",
            if options.hf {
                "model.visual."
            } else {
                "vision_tower."
            },
            tensor.suffix,
            i % 2 + 1
        ));
    }
    map.push_str("}}");
    std::fs::write(dir.join("model.safetensors.index.json"), map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value as Json;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-vision-fixture-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).expect("a dir");
        dir
    }

    /// The shard's header and data, as the loader reads them.
    fn read_shard(path: &Path) -> (Json, usize) {
        let bytes = std::fs::read(path).expect("a shard");
        let len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        let header: Json = serde_json::from_slice(&bytes[8..8 + len]).expect("a header");
        (header, bytes.len() - 8 - len)
    }

    /// Upstream is itself test support with no walk; this one pins the plain
    /// and indexed shapes the loader tests read.
    #[test]
    fn the_plain_and_indexed_checkpoints_are_written() {
        assert_eq!(CONFIG.merged(), 8);
        let plain = temp_dir("plain");
        write(&plain, Options::default()).expect("written");
        let (header, data) = read_shard(&plain.join("model.safetensors"));
        let object = header.as_object().expect("an object");
        assert_eq!(object.len(), TENSORS.len() + 1);
        assert!(object.contains_key("vision_tower.patch_embed.proj.weight"));
        assert!(object.contains_key("language_model.unrelated"));
        let patch = object["vision_tower.patch_embed.proj.weight"]
            .as_object()
            .expect("an entry");
        assert_eq!(patch["dtype"], "BF16");
        assert_eq!(patch["shape"], serde_json::json!([2, 2, 16, 16, 3]));
        let total: usize = object
            .values()
            .map(|e| {
                let off = e["data_offsets"].as_array().expect("offsets");
                off[1].as_u64().unwrap() as usize - off[0].as_u64().unwrap() as usize
            })
            .sum();
        assert_eq!(data, total);
        std::fs::remove_dir_all(&plain).expect("cleanup");

        let indexed = temp_dir("indexed");
        write(
            &indexed,
            Options {
                indexed: true,
                hf: true,
                ..Options::default()
            },
        )
        .expect("written");
        let map: Json = serde_json::from_slice(
            &std::fs::read(indexed.join("model.safetensors.index.json")).expect("the index"),
        )
        .expect("an index");
        let weight_map = map["weight_map"].as_object().expect("a map");
        assert_eq!(weight_map.len(), TENSORS.len());
        assert_eq!(
            weight_map["model.visual.patch_embed.proj.weight"],
            "model-00001-of-00002.safetensors"
        );
        for name in [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ] {
            let (header, _) = read_shard(&indexed.join(name));
            assert!(header.as_object().expect("an object").len() > 1);
        }
        std::fs::remove_dir_all(&indexed).expect("cleanup");
    }

    /// The options each plant a different shard.
    #[test]
    fn the_options_change_the_shard() {
        let dir = temp_dir("options");
        write(
            &dir,
            Options {
                missing: Some(0),
                wrong_dtype: true,
                wrong_patch_shape: true,
                extra: true,
                mixed: true,
                ..Options::default()
            },
        )
        .expect("written");
        let (header, _) = read_shard(&dir.join("model.safetensors"));
        let object = header.as_object().expect("an object");
        assert!(
            !object.contains_key("vision_tower.patch_embed.proj.weight")
                || object["vision_tower.patch_embed.proj.weight"]["dtype"] == "BF16"
        );
        assert!(object.contains_key("vision_tower.extra"));
        assert!(object.contains_key("vision_tower.patch_embed.proj.weight"));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
