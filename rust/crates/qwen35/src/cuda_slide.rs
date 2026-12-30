//! The Qwen3.5 `--slide` learner's host layout and shared-data checks:
//! every layer's MLP carries the pocket, all but the last learn, and a
//! lesson refuses a checkpoint whose rewritten files are linked.
//!
//! Port of the host planning/validation subset of
//! `zig/src/families/qwen3_5/cuda_slide.zig` (130 lines): `layout` (`:12`),
//! `layoutOf` (`:21`) and `linked` (`:36`). The learner host, trainer,
//! shard writer and CUDA engine bindings stay with the unported CUDA
//! trainer.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde_json::Value;
use tensorfold_core::shard_edit::{self, ShardEditError};
use tensorfold_living::families;
use tensorfold_living::family::{self, Layers, Layout};

/// The host checks' refusals (upstream's inferred error set).
#[derive(Debug)]
pub enum SlideError {
    /// `error.BadConfig`.
    BadConfig,
    /// `error.BadIndex`.
    BadIndex,
    /// The bounded config/index read exceeded its limit.
    StreamTooLong,
    Io(std::io::Error),
    Json(serde_json::Error),
    ShardEdit(ShardEditError),
}

impl std::fmt::Display for SlideError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SlideError::BadConfig => f.write_str("BadConfig"),
            SlideError::BadIndex => f.write_str("BadIndex"),
            SlideError::StreamTooLong => f.write_str("StreamTooLong"),
            SlideError::Io(e) => write!(f, "{e}"),
            SlideError::Json(e) => write!(f, "{e}"),
            SlideError::ShardEdit(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SlideError {}

impl From<std::io::Error> for SlideError {
    fn from(e: std::io::Error) -> Self {
        SlideError::Io(e)
    }
}

impl From<serde_json::Error> for SlideError {
    fn from(e: serde_json::Error) -> Self {
        SlideError::Json(e)
    }
}

impl From<ShardEditError> for SlideError {
    fn from(e: ShardEditError) -> Self {
        SlideError::ShardEdit(e)
    }
}

fn read_limited(path: &Path, limit: usize) -> Result<Vec<u8>, SlideError> {
    if fs::metadata(path)?.len() > limit as u64 {
        return Err(SlideError::StreamTooLong);
    }
    let bytes = fs::read(path)?;
    if bytes.len() > limit {
        return Err(SlideError::StreamTooLong);
    }
    Ok(bytes)
}

/// Every layer's MLP carries the pocket and all but the last learn;
/// `width` still holds a pocket written earlier (upstream
/// `cuda_slide.zig:13 layout`).
pub fn layout(
    hidden: usize,
    layers: usize,
    width: usize,
    pocket: usize,
) -> Result<Layout, SlideError> {
    if layers > family::MAX_LAYERS || pocket >= width {
        return Err(SlideError::BadConfig);
    }
    let mut every = Layers::empty();
    for layer in 0..layers {
        every.set(layer);
    }
    Ok(Layout::from_experts(hidden, width - pocket, layers, every))
}

/// The layout `dir/config.json` gives: `text_config`'s keys, with a pocket
/// written earlier left out of the width (upstream `cuda_slide.zig:22
/// layoutOf`).
pub fn layout_of(dir: &Path) -> Result<Layout, SlideError> {
    let path = dir.join("config.json");
    let bytes = read_limited(&path, 16 << 20)?;
    let doc: Value = serde_json::from_slice(&bytes)?;
    let Value::Object(root) = doc else {
        return Err(SlideError::BadConfig);
    };
    let text = families::scoped(families::QWEN3_5, &root).ok_or(SlideError::BadConfig)?;
    let keys = families::QWEN3_5.keys;
    let hidden = families::int_field(text, keys.hidden).ok_or(SlideError::BadConfig)?;
    let layers = families::int_field(text, keys.layers).ok_or(SlideError::BadConfig)?;
    let width = families::int_field(text, keys.width).ok_or(SlideError::BadConfig)?;
    let pocket = families::int_field(text, keys.pocket).unwrap_or(0);
    layout(hidden, layers, width, pocket)
}

fn is_linked(info: &fs::Metadata) -> bool {
    if info.file_type().is_symlink() {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if info.nlink() > 1 {
            return true;
        }
    }
    false
}

/// The first file a lesson rewrites (config, index, shards with an MLP)
/// that shares its data through a link, or `None` (upstream
/// `cuda_slide.zig:36 linked`).
///
/// Labelled adaptation: `linked` without an index delegates to
/// `tensorfold_core::shard_edit::linked` as upstream calls
/// `core.shard_edit.linked`; the file walk uses `symlink_metadata` (no
/// directory-follow), matching `statFile(.follow_symlinks = false)`.
pub fn linked(dir: &Path) -> Result<Option<String>, SlideError> {
    let _ = fs::read_dir(dir)?;
    let index_path = dir.join("model.safetensors.index.json");
    let bytes = match read_limited(&index_path, 1 << 26) {
        Ok(bytes) => bytes,
        Err(SlideError::Io(e)) if e.kind() == ErrorKind::NotFound => {
            return Ok(shard_edit::linked(dir)?);
        }
        Err(e) => return Err(e),
    };
    let index: Value = serde_json::from_slice(&bytes)?;
    let Value::Object(root) = index else {
        return Err(SlideError::BadIndex);
    };
    let Some(Value::Object(map)) = root.get("weight_map") else {
        return Err(SlideError::BadIndex);
    };
    let mut names: Vec<String> = vec![
        "config.json".to_string(),
        "model.safetensors.index.json".to_string(),
    ];
    for (key, value) in map {
        if families::QWEN3_5.expert_layer(key).is_none() {
            continue;
        }
        let Value::String(name) = value else {
            return Err(SlideError::BadIndex);
        };
        if !names.iter().any(|known| known == name) {
            names.push(name.clone());
        }
    }
    for name in &names {
        let info = match fs::symlink_metadata(dir.join(name)) {
            Ok(info) => info,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        if is_linked(&info) {
            return Ok(Some(name.clone()));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tensorfold-qwen35-slide-{}-{tag}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Mirrors `cuda_slide.zig:125` "the 27B's layout: every layer widened,
    /// all but the last learning, a written pocket left out of the width".
    #[test]
    fn the_27b_layout_widens_every_layer_learns_all_but_the_last_and_leaves_a_written_pocket_out() {
        let lay = layout(5120, 64, 17408 + 64, 64).expect("the 27B layout admits");
        assert_eq!(lay.width, 17408);
        assert!(lay.widen.is_set(63) && !lay.learn.is_set(63) && lay.learn.is_set(12));
    }

    #[test]
    fn layout_checks_layer_count_and_pocket_width() {
        assert!(matches!(
            layout(5120, family::MAX_LAYERS + 1, 17408, 0),
            Err(SlideError::BadConfig)
        ));
        assert!(matches!(
            layout(5120, 4, 64, 64),
            Err(SlideError::BadConfig)
        ));
        assert!(matches!(
            layout(5120, 4, 10, 11),
            Err(SlideError::BadConfig)
        ));
        let lay = layout(5120, 4, 17408 + 64, 64).expect("the pocket is left out");
        assert_eq!(lay.hidden, 5120);
        assert_eq!(lay.width, 17408);
        assert_eq!(lay.layers, 4);
        for layer in 0..4 {
            assert!(lay.widen.is_set(layer));
            assert_eq!(lay.learn.is_set(layer), layer != 3);
        }
        let empty = layout(5120, 0, 64, 0).expect("no layers still has a layout");
        assert_eq!(empty.layers, 0);
        assert_eq!(empty.width, 64);
        assert!(!empty.widen.is_set(0) && !empty.learn.is_set(0));
    }

    #[test]
    fn layout_of_reads_the_text_config_and_defaults_the_pocket() {
        let dir = TempDir::new("layout");
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"hidden_size":5120,"num_hidden_layers":4,"intermediate_size":17472,"tensorfold_learned_neurons":64}}"#,
        )
        .expect("config written");
        let lay = layout_of(dir.path()).expect("the config parses");
        assert_eq!(lay.hidden, 5120);
        assert_eq!(lay.width, 17408);
        assert_eq!(lay.layers, 4);
        assert!(lay.widen.is_set(3) && !lay.learn.is_set(3) && lay.learn.is_set(0));

        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"hidden_size":5120,"num_hidden_layers":2,"intermediate_size":17408}}"#,
        )
        .expect("config rewritten");
        let implicit = layout_of(dir.path()).expect("the absent pocket is zero");
        assert_eq!(implicit.width, 17408);
        assert_eq!(implicit.layers, 2);
        assert!(implicit.widen.is_set(1) && !implicit.learn.is_set(1));

        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5"}"#,
        )
        .expect("config rewritten");
        assert!(matches!(layout_of(dir.path()), Err(SlideError::BadConfig)));

        fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"hidden_size":5120,"num_hidden_layers":4,"intermediate_size":64,"tensorfold_learned_neurons":64}}"#,
        )
        .expect("config rewritten");
        assert!(matches!(layout_of(dir.path()), Err(SlideError::BadConfig)));

        fs::write(dir.path().join("config.json"), r#"["not","an","object"]"#)
            .expect("config rewritten");
        assert!(matches!(layout_of(dir.path()), Err(SlideError::BadConfig)));

        fs::write(dir.path().join("config.json"), "{").expect("config rewritten");
        assert!(matches!(layout_of(dir.path()), Err(SlideError::Json(_))));

        assert!(matches!(
            layout_of(dir.path().join("missing").as_path()),
            Err(SlideError::Io(_))
        ));
    }

    #[test]
    fn layout_of_refuses_a_config_over_the_read_limit() {
        let dir = TempDir::new("layout-limit");
        let mut bytes = vec![b' '; (16 << 20) + 1];
        bytes[0] = b'{';
        fs::write(dir.path().join("config.json"), bytes).expect("large config written");
        assert!(matches!(
            layout_of(dir.path()),
            Err(SlideError::StreamTooLong)
        ));
    }

    #[test]
    fn linked_without_an_index_uses_the_core_walk() {
        let dir = TempDir::new("linked-core");
        fs::write(dir.path().join("config.json"), "{}").expect("config written");
        assert_eq!(
            linked(dir.path()).expect("regular files link nothing"),
            None
        );

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                dir.path().join("config.json"),
                dir.path().join("model.safetensors"),
            )
            .expect("symlink shard");
            assert_eq!(
                linked(dir.path()).expect("the core walk finds the symlink"),
                Some("model.safetensors".to_string())
            );
        }
    }

    #[test]
    fn linked_with_an_index_checks_config_index_and_expert_shards_only() {
        let dir = TempDir::new("linked-index");
        fs::write(dir.path().join("config.json"), "{}").expect("config written");
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"language_model.model.layers.0.mlp.gate_proj":"shard-a.safetensors","language_model.model.embed_tokens.weight":"shard-b.safetensors"}}"#,
        )
        .expect("index written");
        fs::write(dir.path().join("shard-a.safetensors"), "a").expect("shard a written");
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            dir.path().join("missing-target"),
            dir.path().join("shard-b.safetensors"),
        )
        .expect("symlink non-expert shard");
        assert_eq!(
            linked(dir.path()).expect("non-expert shard links are ignored"),
            None
        );

        #[cfg(unix)]
        {
            let copy = dir.path().join("shard-a-copy");
            fs::write(&copy, "a").expect("copy written");
            fs::remove_file(dir.path().join("shard-a.safetensors")).expect("shard a removed");
            fs::hard_link(&copy, dir.path().join("shard-a.safetensors")).expect("hard link");
            assert_eq!(
                linked(dir.path()).expect("the expert shard's second link is found"),
                Some("shard-a.safetensors".to_string())
            );
            fs::remove_file(dir.path().join("shard-a.safetensors")).expect("hard link removed");
            std::os::unix::fs::symlink(copy, dir.path().join("shard-a.safetensors"))
                .expect("symlink expert shard");
            assert_eq!(
                linked(dir.path()).expect("the expert shard symlink is found"),
                Some("shard-a.safetensors".to_string())
            );
        }

        fs::write(dir.path().join("shard-a.safetensors"), "a").expect("shard a regular again");
        #[cfg(unix)]
        {
            fs::remove_file(dir.path().join("config.json")).expect("config removed");
            std::os::unix::fs::symlink(
                dir.path().join("shard-a.safetensors"),
                dir.path().join("config.json"),
            )
            .expect("symlink config");
            assert_eq!(
                linked(dir.path()).expect("config is checked before the shards"),
                Some("config.json".to_string())
            );
        }
    }

    #[test]
    fn linked_refuses_malformed_indexes() {
        let dir = TempDir::new("linked-bad");
        fs::write(dir.path().join("config.json"), "{}").expect("config written");
        for index in [
            "[]",
            "{}",
            r#"{"weight_map":[]}"#,
            r#"{"weight_map":{"language_model.model.layers.0.mlp.gate_proj":7}}"#,
        ] {
            fs::write(dir.path().join("model.safetensors.index.json"), index)
                .expect("index written");
            assert!(matches!(linked(dir.path()), Err(SlideError::BadIndex)));
        }
        fs::write(dir.path().join("model.safetensors.index.json"), "{")
            .expect("malformed index written");
        assert!(matches!(linked(dir.path()), Err(SlideError::Json(_))));
    }
}
