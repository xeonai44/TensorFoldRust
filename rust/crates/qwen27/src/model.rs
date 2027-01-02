//! A native text model keeps immutable checkpoint bytes and prepared
//! affine layouts under one owner.
//!
//! Port of `zig/src/families/qwen27/model.zig` (107 lines) — the Model
//! owner and the qualification walk. macOS-gated (the Metal host). The
//! Neural Engine's prompt share is Phase 3 (ane_mlp.zig stays unported;
//! prompts run on the GPU alone).

#![cfg(target_os = "macos")]

use tensorfold_core::checkpoint_metal::Checkpoint;
use tensorfold_metal::{Device, Queue};

use crate::affine::Formats;
use crate::config::{self, Config};
use crate::glue_gpu;
use crate::gpu_frame::Frame;
use crate::gpu_weights::{self, Weights};
use crate::quant_gpu::Kernels;

/// Gate/up columns a layer the Neural Engine computes for prompt chunks
/// (TF_ANE_COLUMNS overrides); M5 only (upstream model.zig:10).
pub const ANE_COLUMNS: u32 = 3072;

/// Why a model load refused (upstream model.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadConfig(config::Error),
    UnqualifiedQwenShape,
    UnqualifiedLayerSchedule,
    MissingAffineFormat,
    UnqualifiedQwenFormat,
    QwenMetalQualificationRequired,
    MissingTextNamespace,
    AmbiguousTextNamespace,
    BadNativeTensor,
    BadAffineMetadata,
    BadProjectionShape,
    OpenFailed,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig(e) => write!(f, "{e}"),
            Error::UnqualifiedQwenShape => {
                write!(f, "the model's shape is not the qualified 27B target")
            }
            Error::UnqualifiedLayerSchedule => {
                write!(f, "the layer schedule is not the qualified one")
            }
            Error::MissingAffineFormat => write!(f, "the checkpoint declares no affine format"),
            Error::UnqualifiedQwenFormat => {
                write!(f, "the checkpoint's affine format is not the qualified one")
            }
            Error::QwenMetalQualificationRequired => {
                write!(f, "this GPU's generation is not qualified")
            }
            Error::MissingTextNamespace => write!(f, "the checkpoint has no text namespace"),
            Error::AmbiguousTextNamespace => write!(f, "two text namespaces are present"),
            Error::BadNativeTensor => write!(f, "the native tensor's metadata is wrong"),
            Error::BadAffineMetadata => write!(f, "the affine metadata is wrong"),
            Error::BadProjectionShape => write!(f, "the projection's shape is wrong"),
            Error::OpenFailed => write!(f, "the checkpoint failed to open"),
            Error::Io => write!(f, "io: the config failed to read"),
        }
    }
}

impl std::error::Error for Error {}

/// A native text model (upstream model.zig:12  Model).
pub struct Model {
    pub device: Device,
    pub queue: Queue,
    pub config: Config,
    pub checkpoint: Checkpoint,
    pub weights: Weights,
    pub kernels: Kernels,
    pub glue: glue_gpu::Kernels,
    pub frame: Frame,
}

impl Model {
    /// Load `dir`'s model for `rows` rows (upstream model.zig:21  load;
    /// the ANE share is Phase 3).
    pub fn load(dir: &str, rows: u32) -> Result<Box<Model>, Error> {
        let config_path = format!("{dir}/config.json");
        let text = std::fs::read_to_string(&config_path).map_err(|_| Error::Io)?;
        let c = config::parse(text.as_bytes(), None).map_err(Error::BadConfig)?;
        supported(&c, text.as_bytes())?;
        let gpu = tensorfold_metal::Gpu::open().ok_or(Error::QwenMetalQualificationRequired)?;
        let device = gpu.device().clone();
        if !qualified_generation(device.generation()) {
            return Err(Error::QwenMetalQualificationRequired);
        }
        let queue = device.new_queue();
        let mut checkpoint = Checkpoint::init();
        let files = tensorfold_core::checkpoint::shard_files(std::path::Path::new(dir))
            .map_err(|_| Error::OpenFailed)?;
        for file in &files {
            let path = file.to_str().ok_or(Error::OpenFailed)?;
            checkpoint
                .add_file_selected(&device, path, "", Some("language_model."))
                .map_err(|_| Error::OpenFailed)?;
        }
        let weights = gpu_weights::load(&device, &checkpoint, &c).map_err(|e| match e {
            gpu_weights::Error::MissingTextNamespace => Error::MissingTextNamespace,
            gpu_weights::Error::AmbiguousTextNamespace => Error::AmbiguousTextNamespace,
            gpu_weights::Error::BadNativeTensor => Error::BadNativeTensor,
            gpu_weights::Error::BadAffineMetadata => Error::BadAffineMetadata,
            _ => Error::BadProjectionShape,
        })?;
        let kernels = Kernels::init(device.clone());
        let glue = glue_gpu::Kernels::init(&device).map_err(|_| Error::Io)?;
        let frame = Frame::init(&device, &c, rows).map_err(|_| Error::BadProjectionShape)?;
        Ok(Box::new(Model {
            device,
            queue,
            config: c,
            checkpoint,
            weights,
            kernels,
            glue,
            frame,
        }))
    }
}

/// The qualified shapes and geometry (upstream model.zig:338  supported).
pub fn qualified_shape(c: &Config) -> Result<(), Error> {
    crate::geometry::qualified_supported(c).map_err(|e| match e {
        crate::geometry::Error::UnqualifiedQwenShape => Error::UnqualifiedQwenShape,
        crate::geometry::Error::UnqualifiedLayerSchedule => Error::UnqualifiedLayerSchedule,
    })
}

/// The qualification walk: the shape's every field, the layer schedule,
/// and the affine formats (upstream model.zig:55  supported).
pub fn supported(c: &Config, text: &[u8]) -> Result<(), Error> {
    qualified_shape(c)?;
    let formats = Formats::init(text).map_err(|_| Error::BadConfig(config::Error::BadConfig))?;
    let declared = formats
        .resolve(None)
        .map_err(|_| Error::BadConfig(config::Error::BadConfig))?
        .ok_or(Error::MissingAffineFormat)?;
    if declared.bits != 4 || declared.group_size != 64 {
        return Err(Error::UnqualifiedQwenFormat);
    }
    if let Some(q) = &formats.quant {
        for key in q.keys() {
            if !key.contains('.') {
                continue;
            }
            let own = formats
                .resolve(Some(key))
                .map_err(|_| Error::BadConfig(config::Error::BadConfig))?
                .ok_or(Error::UnqualifiedQwenFormat)?;
            if own.bits != 4 || own.group_size != 64 {
                return Err(Error::UnqualifiedQwenFormat);
            }
        }
    }
    Ok(())
}

/// The GPU generation's qualification (upstream model.zig:351
/// qualifiedGeneration; M1 is 13, M5 is 17, generation 18 is admitted).
pub fn qualified_generation(generation: u32) -> bool {
    (13..=18).contains(&generation)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unknown and older GPU generations refuse before any weight load
    /// (upstream's test).
    #[test]
    fn the_generation_qualification_pins() {
        assert!(qualified_generation(13));
        assert!(qualified_generation(15));
        assert!(qualified_generation(17));
        assert!(!qualified_generation(0));
        assert!(!qualified_generation(12));
        assert!(qualified_generation(18));
        assert!(!qualified_generation(19));
    }

    fn shape_tied(
        hidden: u32,
        intermediate: u32,
        layers: u32,
        heads: u32,
        v_heads: u32,
    ) -> Result<(), Error> {
        let text = format!(
            r#"{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{hidden},"intermediate_size":{intermediate},"num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"tie_word_embeddings":true,"linear_num_key_heads":16,"linear_num_value_heads":{v_heads},"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}"#
        );
        let c = config::parse_tied(text.as_bytes(), None, true).map_err(Error::BadConfig)?;
        qualified_shape(&c)
    }

    fn shape_kv(
        hidden: u32,
        intermediate: u32,
        layers: u32,
        heads: u32,
        kv_heads: u32,
        v_heads: u32,
    ) -> Result<(), Error> {
        let text = format!(
            r#"{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{hidden},"intermediate_size":{intermediate},"num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":{kv_heads},"head_dim":256,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":{v_heads},"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}"#
        );
        let c = config::parse(text.as_bytes(), None).map_err(Error::BadConfig)?;
        qualified_shape(&c)
    }

    fn shape(
        hidden: u32,
        intermediate: u32,
        layers: u32,
        heads: u32,
        v_heads: u32,
    ) -> Result<(), Error> {
        let text = format!(
            r#"{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{hidden},"intermediate_size":{intermediate},"num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":{v_heads},"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}"#
        );
        let c = config::parse(text.as_bytes(), None).map_err(Error::BadConfig)?;
        qualified_shape(&c)
    }

    /// Mirror `model.zig:422` ("a qwen3_5 dense checkpoint opens at the 27B
    /// and 9B shapes and refuses its neighbours").
    #[test]
    fn a_qwen3_5_dense_checkpoint_opens_at_the_27b_and_9b_shapes() {
        shape(5120, 17408, 64, 24, 48).unwrap();
        shape(4096, 12288, 32, 16, 32).unwrap();
        shape_tied(2560, 9216, 32, 16, 32).unwrap();
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape_kv(2560, 9216, 32, 16, 2, 32)
        );
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape_kv(1024, 3584, 24, 8, 4, 16)
        );
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape(4096, 12288, 64, 16, 32)
        );
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape(5120, 17408, 64, 24, 32)
        );
    }
}
