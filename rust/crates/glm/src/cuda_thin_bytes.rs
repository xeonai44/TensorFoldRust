//! GLM's weight bytes under TF_GLM_LAYERS: counted by tensor from the shard headers, only those the loader reads.
//!
//! Port of `zig/src/families/glm/cuda_thin_bytes.zig` (83 lines) and its
//! inline walk (`:57`).

use std::path::Path;

use tensorfold_core::Checkpoint;

/// The names the CUDA loader reads from: the language model's (layers, embedding, norm) and the head.
const PREFIXES: [&str; 2] = ["model.language_model.", "lm_head."];
const LAYER: &str = "model.language_model.layers.";

/// The bytes `weightShare` divides: the files' `total`, or under TF_GLM_LAYERS (`setting`) the tensors `bytes` counts.
///
/// Upstream: `cuda_thin_bytes.zig:10  pub fn count`.
pub fn count(dir: &str, total: u64, setting: Option<&str>, layers: u32, mtp: bool) -> u64 {
    let Some(v) = setting else {
        return total;
    };
    // the open refuses it by name
    let Ok(keep) = v.parse::<u32>() else {
        return total;
    };
    if keep == 0 || keep > layers {
        return total;
    }
    bytes(dir, keep, layers, mtp).unwrap_or(total)
}

/// The stored bytes of every tensor a load of the first `keep` layers reads.
///
/// Upstream: `cuda_thin_bytes.zig:18  pub fn bytes`.
pub fn bytes(
    dir: &str,
    keep: u32,
    layers: u32,
    mtp: bool,
) -> Result<u64, tensorfold_core::CheckpointOpenError> {
    let ck = Checkpoint::open_prefixes(Path::new(dir), &PREFIXES)?;
    let mut total: u64 = 0;
    for (name, e) in ck.entries() {
        if reads(name, keep, layers, mtp) {
            total += (e.end - e.start) as u64;
        }
    }
    Ok(total)
}

/// Layers below `keep`, the MTP layers from `layers` on when `mtp`, and every tensor outside a layer.
///
/// Upstream: `cuda_thin_bytes.zig:29  fn reads`.
fn reads(name: &str, keep: u32, layers: u32, mtp: bool) -> bool {
    let Some(rest) = name.strip_prefix(LAYER) else {
        return true;
    };
    let head = match rest.find('.') {
        Some(at) => &rest[..at],
        None => rest,
    };
    let Ok(i) = head.parse::<u32>() else {
        return true;
    };
    i < keep || (mtp && i >= layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// One safetensors file of BF16 tensors, `sizes[i]` elements each, under `names[i]`.
    fn write_shard(dir: &Path, path: &str, names: &[&str], sizes: &[usize]) {
        let mut header = String::from("{");
        let mut at: usize = 0;
        for (i, (name, &size)) in names.iter().zip(sizes).enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{size}],\"data_offsets\":[{at},{}]}}",
                at + 2 * size
            ));
            at += 2 * size;
        }
        header.push('}');
        let mut data = Vec::with_capacity(8 + header.len() + at);
        data.extend_from_slice(&(header.len() as u64).to_le_bytes());
        data.extend_from_slice(header.as_bytes());
        data.resize(8 + header.len() + at, 0);
        fs::write(dir.join(path), data).unwrap();
    }

    fn temp_dir() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-glm-thin-bytes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `cuda_thin_bytes.zig:57`.
    #[test]
    fn glm_thin_weights_tf_glm_layers_counts_the_layers_below_n_mtp_with_drafts_the_rest_whole_unset_keeps_the_files()
     {
        let dir = temp_dir();
        // three layers and one MTP layer (index 3), over two shards an index names; a tower the loader does not read
        let one: [&str; 4] = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.mlp.w",
            "model.language_model.layers.1.mlp.w",
            "model.visual.blocks.0.w",
        ];
        let two: [&str; 5] = [
            "model.language_model.layers.2.mlp.w",
            "model.language_model.layers.3.mlp.w",
            "model.language_model.layers.10.mlp.w",
            "model.language_model.norm.weight",
            "lm_head.weight",
        ];
        write_shard(&dir, "model-1.safetensors", &one, &[64, 100, 101, 1000]);
        write_shard(&dir, "model-2.safetensors", &two, &[102, 50, 7, 8, 32]);
        let mut index = String::from("{\"metadata\":{},\"weight_map\":{");
        for n in one {
            index.push_str(&format!("\"{n}\":\"model-1.safetensors\","));
        }
        for (i, n) in two.iter().enumerate() {
            index.push_str(&format!(
                "\"{n}\":\"model-2.safetensors\"{}",
                if i + 1 < two.len() { "," } else { "" }
            ));
        }
        index.push_str("}}");
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        let dir_text = dir.to_str().unwrap().to_string();
        let result = std::panic::catch_unwind(|| {
            let outside: u64 = 2 * (64 + 8 + 32); // embedding, norm, head
            assert_eq!(
                bytes(&dir_text, 2, 3, false).unwrap(),
                outside + 2 * (100 + 101)
            );
            assert_eq!(
                bytes(&dir_text, 2, 3, true).unwrap(),
                outside + 2 * (100 + 101 + 50 + 7)
            );
            assert_eq!(
                bytes(&dir_text, 3, 3, false).unwrap(),
                outside + 2 * (100 + 101 + 102)
            );
            assert_eq!(
                count(&dir_text, 999, Some("1"), 3, false),
                outside + 2 * 100
            );
            // unset, malformed, 0 or past the config's layers: the files' count, as before
            for s in [None, Some("x"), Some("0"), Some("4")] {
                assert_eq!(count(&dir_text, 999, s, 3, true), 999);
            }
        });
        let _ = fs::remove_dir_all(&dir);
        result.unwrap();
    }
}
