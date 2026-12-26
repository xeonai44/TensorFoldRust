//! A native Llama model's host record: config, the glue pipeline names, the
//! shared-queue ownership rule, TFQ5 store accounting and the safetensors
//! directory fallback.
//!
//! Port of the host config/model half of `zig/src/families/llama/model.zig`
//! (176 lines). The Metal device, checkpoint buffers, pipeline compilation,
//! weights load and deinit stay device-bound gaps.

use std::path::Path;

use crate::config::Config;
use crate::contracts::GLUE_NAMES;

/// The glue pipeline enum in upstream `model.zig:15` order; its backing int
/// is the pipeline slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Glue {
    Embed = 0,
    Norm,
    Add,
    AddNorm,
    Prep,
    SiluGu,
    DecodeVec,
    MergeVec,
    Argmax,
    Matvec1,
    Matvec2,
    Matvec4,
    Matvec8,
    Matvec16,
    Matvec32,
    Q4Matvec1,
    Q4Matvec2,
    Q4Matvec4,
    Q4Matvec8,
    Q4Matvec16,
    Q4Matvec32,
    Q4Dequant,
    AddQkvBias,
}

impl Glue {
    /// Every glue enum value in upstream declaration order.
    pub const ALL: [Glue; 23] = [
        Glue::Embed,
        Glue::Norm,
        Glue::Add,
        Glue::AddNorm,
        Glue::Prep,
        Glue::SiluGu,
        Glue::DecodeVec,
        Glue::MergeVec,
        Glue::Argmax,
        Glue::Matvec1,
        Glue::Matvec2,
        Glue::Matvec4,
        Glue::Matvec8,
        Glue::Matvec16,
        Glue::Matvec32,
        Glue::Q4Matvec1,
        Glue::Q4Matvec2,
        Glue::Q4Matvec4,
        Glue::Q4Matvec8,
        Glue::Q4Matvec16,
        Glue::Q4Matvec32,
        Glue::Q4Dequant,
        Glue::AddQkvBias,
    ];

    /// The pipeline slot (`model.zig:135 pipe`'s `@backingInt(g)`).
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }

    /// The pipeline name in `glue_names`.
    #[must_use]
    pub fn name(self) -> &'static str {
        GLUE_NAMES[self.index()]
    }

    /// The enum value for a pipeline name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Glue> {
        Self::ALL.into_iter().find(|g| g.name() == name)
    }
}

/// The model's glue names (model.zig:14 `glue_names`).
pub const GLUE_NAME_LIST: [&str; 23] = GLUE_NAMES;

/// Why the host model or directory lookup refused (model.zig:64,71,174).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LlamaNeedsTensorUnits,
    NoSafetensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::LlamaNeedsTensorUnits => "LlamaNeedsTensorUnits",
            Error::NoSafetensors => "NoSafetensors",
        })
    }
}

impl std::error::Error for Error {}

/// The model's host record (the non-Metal fields of `model.zig:17 Model`).
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub config: Config,
    /// The queue is another model's (a drafter's commands behind the served
    /// model's, in its residency set) (model.zig:33).
    pub shared_queue: bool,
    /// Qwen3 embeddings alone normalize each projected Q and K head before
    /// RoPE (model.zig:36).
    pub head_norm: bool,
    /// Optional TFQ5 `.tffp5` shard store bytes when serving a TFQ5
    /// checkpoint (model.zig:38).
    pub tfq5_store_bytes: Option<u64>,
    /// Optional TFQ5 Metal pipelines loaded for the store (model.zig:39).
    pub tfq5_pipes: bool,
}

impl Model {
    /// A model host record around `config`, before loading (`loadPrepared`
    /// model.zig:57-59's host fields).
    #[must_use]
    pub fn new(config: Config) -> Model {
        Model {
            config,
            shared_queue: false,
            head_norm: false,
            tfq5_store_bytes: None,
            tfq5_pipes: false,
        }
    }

    /// A model loaded on another model's queue: the model never releases it
    /// (model.zig:45 loadOn, :65 shared_queue).
    #[must_use]
    pub fn on_shared_queue(mut self) -> Model {
        self.shared_queue = true;
        self
    }

    /// The glue pipeline in its slot (model.zig:135 `pipe`).
    #[must_use]
    pub fn pipe(&self, g: Glue) -> &'static str {
        GLUE_NAMES[g.index()]
    }

    /// Device bytes the model keeps resident: the checkpoint's shards plus
    /// the TFQ5 store when one is loaded (model.zig:139 `residentBytes`).
    #[must_use]
    pub fn resident_bytes(&self, checkpoint_bytes: u64) -> u64 {
        checkpoint_bytes + self.tfq5_store_bytes.unwrap_or(0)
    }

    /// Whether deinit releases the queue: only when the model made it
    /// (model.zig:154 `if (!m.shared_queue) m.queue.deinit()`).
    #[must_use]
    pub fn releases_queue(&self) -> bool {
        !self.shared_queue
    }

    /// The TFQ5 store requirement: a TFQ5 checkpoint needs the `.tffp5`
    /// store and pipelines (model.zig:76-79).
    #[must_use]
    pub fn needs_tfq5_store(&self) -> bool {
        self.config.weights == crate::config::Weights::Tfq5
    }
}

/// The safetensors files in `dir`: regular files or symlinks ending in
/// `.safetensors`, joined with `dir`; empty refuses `NoSafetensors`
/// (model.zig:160 `anySafetensors`).
///
/// # Errors
/// [`Error::NoSafetensors`] when the directory cannot be read or holds no
/// matching file.
pub fn any_safetensors(dir: &Path) -> Result<Vec<String>, Error> {
    let entries = std::fs::read_dir(dir).map_err(|_| Error::NoSafetensors)?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|_| Error::NoSafetensors)?;
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !kind.is_file() && !kind.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        names.push(format!("{}/{}", dir.display(), name));
    }
    if names.is_empty() {
        return Err(Error::NoSafetensors);
    }
    names.sort(); // deterministic host order (upstream's dir iteration order varies)
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    const CONFIG: &str = include_str!("../fixtures/config.json");

    /// Port-added: every glue slot and name maps both ways in upstream order
    /// (model.zig:14-15,135).
    #[test]
    fn port_added_glue_slots_and_names_map_both_ways_in_upstream_order() {
        assert_eq!(Glue::ALL.len(), 23);
        assert_eq!(GLUE_NAME_LIST.len(), 23);
        for (i, g) in Glue::ALL.into_iter().enumerate() {
            assert_eq!(i, g.index());
            assert_eq!(GLUE_NAME_LIST[i], g.name());
            assert_eq!(Glue::from_name(g.name()), Some(g));
        }
        let m = Model::new(config::parse(CONFIG.as_bytes()).unwrap());
        assert_eq!(m.pipe(Glue::Embed), "ll_embed");
        assert_eq!(m.pipe(Glue::AddQkvBias), "ll_add_qkv_bias");
        assert_eq!(Glue::from_name("nope"), None);
    }

    /// Port-added: resident bytes sum the checkpoint and TFQ5 store; the
    /// queue ownership and TFQ5 store requirement follow loadOn/loadPrepared
    /// (model.zig:65,139,154).
    #[test]
    fn port_added_resident_bytes_queue_ownership_and_tfq5_store_follow_the_model_record() {
        let c = config::parse(CONFIG.as_bytes()).unwrap();
        let m = Model::new(c);
        assert_eq!(m.resident_bytes(1000), 1000);
        assert!(m.releases_queue());
        assert!(!m.needs_tfq5_store());
        let mut tfq5 = m.clone();
        tfq5.config.weights = config::Weights::Tfq5;
        tfq5.tfq5_store_bytes = Some(500);
        tfq5.tfq5_pipes = true;
        assert_eq!(tfq5.resident_bytes(1000), 1500);
        assert!(tfq5.needs_tfq5_store());
        let shared = m.clone().on_shared_queue();
        assert!(shared.shared_queue && !shared.releases_queue());
    }

    /// Port-added: the safetensors fallback lists only matching files or
    /// symlinks, and an empty/missing directory refuses NoSafetensors
    /// (model.zig:160).
    #[test]
    fn port_added_any_safetensors_lists_matching_files_and_refuses_empty_dirs() {
        let base = std::env::temp_dir().join(format!(
            "tf-llama-model-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("notes.txt"), b"x").unwrap();
        std::fs::write(base.join("a.safetensors"), b"x").unwrap();
        std::fs::write(base.join("b.safetensors"), b"x").unwrap();
        let got = any_safetensors(&base).unwrap();
        assert_eq!(got.len(), 2);
        assert!(got[0].ends_with("/a.safetensors"));
        assert!(got[1].ends_with("/b.safetensors"));
        std::fs::remove_file(base.join("a.safetensors")).unwrap();
        std::fs::remove_file(base.join("b.safetensors")).unwrap();
        assert_eq!(any_safetensors(&base), Err(Error::NoSafetensors));
        std::fs::remove_dir_all(&base).unwrap();
        assert_eq!(any_safetensors(&base), Err(Error::NoSafetensors));
    }
}
