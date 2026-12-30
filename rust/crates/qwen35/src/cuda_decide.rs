//! A plain BF16 Qwen3.5 checkpoint on CUDA (Clef-Flash decisions,
//! LightOnOCR-3 chat): its refusals before device work.
//!
//! Port of `zig/src/families/qwen3_5/cuda_decide.zig` (168 lines) and both
//! inline walks (`:103`, `:132`). The host logic uses the ported
//! [`crate::cuda_geometry::read`], [`crate::cuda_bf16_bytes::head_present`]
//! and the host vision-tower settings reader in `cuda_bf16_bytes`.
//!
//! Labelled adaptations:
//! - `gpa`/`io` allocator and `std.Io` arguments are dropped: paths are
//!   `&std::path::Path` and file access is `std::fs`.
//! - Zig's flat `anyerror` refusals become [`DecideError`] (exact upstream
//!   names via [`DecideError::name`]); the free [`explain`] takes an error
//!   name string (the `cuda_native_explain` convention) so it can also word
//!   the non-check refusals (`QwenJointPages` etc.) in the same 28-entry
//!   table. `cuda_native_explain::decide_explain` delegates here.
//! - `tower.Settings.read` is the ported host reader in `cuda_bf16_bytes`
//!   (`qwen27::qwen_vl::Config::parse` + `qwen27::qwen_cuda_vision::Config::of`);
//!   its helper maps every refusal/I/O failure to `Err(())`, so all of them
//!   become [`DecideError::QwenBf16ChatTower`] (upstream propagates non
//!   `UnsupportedQwenVision` I/O errors unchanged).
//! - `Geometry.read` is the full ported [`crate::cuda_geometry::read`]
//!   (config parse + EXLR8/CT/TFQ5/TFQ3 sweeps); any error counts as the
//!   `catch return false` in `check`.

use std::path::Path;

use crate::cuda_geometry;
use crate::cuda_sm110::Arith;

/// The joint schema head's config beside the weights marks a Clef
/// checkpoint.
///
/// Upstream: `cuda_decide.zig:7  pub const head_file` (the constant lives in
/// `cuda_bf16_bytes` from the earlier port).
pub const HEAD_FILE: &str = crate::cuda_bf16_bytes::HEAD_FILE;

/// What `open` asks of a checkpoint, as the flags set it.
///
/// Upstream: `cuda_decide.zig:10  pub const Asked`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Asked {
    pub drafter: bool,
    pub slide: bool,
    pub vision: bool,
    pub kv8: bool,
    pub prompt_int8: bool,
}

/// Why a BF16 Qwen3.5 checkpoint on CUDA was refused by name.
///
/// Upstream: the error names `cuda_decide.zig:13-48` return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum DecideError {
    SenseNovaVision,
    SenseNovaLearning,
    SenseNovaPrecision,
    QwenHeadNeedsBf16,
    QwenBf16DecisionOnly,
    QwenBf16ChatDrafter,
    QwenBf16ChatSlide,
    QwenBf16ChatKv8,
    QwenBf16ChatPromptInt8,
    QwenJointTied,
    QwenBf16Drafter,
    QwenBf16Slide,
    QwenBf16Vision,
    QwenBf16Kv8,
    QwenBf16PromptInt8,
    QwenBf16ChatTower,
}

impl DecideError {
    /// The flat upstream error name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            DecideError::SenseNovaVision => "SenseNovaVision",
            DecideError::SenseNovaLearning => "SenseNovaLearning",
            DecideError::SenseNovaPrecision => "SenseNovaPrecision",
            DecideError::QwenHeadNeedsBf16 => "QwenHeadNeedsBf16",
            DecideError::QwenBf16DecisionOnly => "QwenBf16DecisionOnly",
            DecideError::QwenBf16ChatDrafter => "QwenBf16ChatDrafter",
            DecideError::QwenBf16ChatSlide => "QwenBf16ChatSlide",
            DecideError::QwenBf16ChatKv8 => "QwenBf16ChatKv8",
            DecideError::QwenBf16ChatPromptInt8 => "QwenBf16ChatPromptInt8",
            DecideError::QwenJointTied => "QwenJointTied",
            DecideError::QwenBf16Drafter => "QwenBf16Drafter",
            DecideError::QwenBf16Slide => "QwenBf16Slide",
            DecideError::QwenBf16Vision => "QwenBf16Vision",
            DecideError::QwenBf16Kv8 => "QwenBf16Kv8",
            DecideError::QwenBf16PromptInt8 => "QwenBf16PromptInt8",
            DecideError::QwenBf16ChatTower => "QwenBf16ChatTower",
        }
    }

    /// The words of this refusal.
    #[must_use]
    pub fn words(self) -> Option<&'static str> {
        explain(self.name())
    }
}

impl std::fmt::Display for DecideError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for DecideError {}

/// True: BF16 decisions; false: other formats or image chat; refused: no
/// head or tower, flags, a quantized/tied head.
///
/// Upstream: `cuda_decide.zig:13  pub fn check`.
///
/// # Errors
/// The named [`DecideError`] refusal of this checkpoint or its flags.
pub fn check(dir: &Path, asked: Asked) -> Result<bool, DecideError> {
    let Ok(g) = cuda_geometry::read(dir) else {
        return Ok(false);
    };
    if g.arith == Arith::SenseNova {
        if asked.vision {
            return Err(DecideError::SenseNovaVision);
        }
        if asked.slide {
            return Err(DecideError::SenseNovaLearning);
        }
        if asked.kv8 || asked.prompt_int8 {
            return Err(DecideError::SenseNovaPrecision);
        }
        return Ok(false);
    }
    let head = present(dir);
    if !g.bf16 {
        return if head {
            Err(DecideError::QwenHeadNeedsBf16)
        } else {
            Ok(false)
        };
    }
    if !head {
        if !chat(dir, g.hidden)? {
            return Err(DecideError::QwenBf16DecisionOnly);
        }
        // a BF16 chat checkpoint is qualified on its own drafts, bf16 caches
        // and bf16 prompts only
        if asked.drafter {
            return Err(DecideError::QwenBf16ChatDrafter);
        }
        if asked.slide {
            return Err(DecideError::QwenBf16ChatSlide);
        }
        if asked.kv8 {
            return Err(DecideError::QwenBf16ChatKv8);
        }
        if asked.prompt_int8 {
            return Err(DecideError::QwenBf16ChatPromptInt8);
        }
        return Ok(false);
    }
    // the joint schema head is qualified on untied backbones; a tied one
    // would read a head packed from the embedding
    if g.tied {
        return Err(DecideError::QwenJointTied);
    }
    if asked.drafter {
        return Err(DecideError::QwenBf16Drafter);
    }
    if asked.slide {
        return Err(DecideError::QwenBf16Slide);
    }
    if asked.vision {
        return Err(DecideError::QwenBf16Vision);
    }
    if asked.kv8 {
        return Err(DecideError::QwenBf16Kv8);
    }
    if asked.prompt_int8 {
        return Err(DecideError::QwenBf16PromptInt8);
    }
    Ok(true)
}

/// A headless BF16 checkpoint chats if the CUDA tower reads its tower at the
/// text's width; false without a tower.
///
/// Upstream: `cuda_decide.zig:43  pub fn chat`.
///
/// # Errors
/// [`DecideError::QwenBf16ChatTower`] for a tower the CUDA tower refuses or
/// whose merger width differs from `hidden`.
pub fn chat(dir: &Path, hidden: usize) -> Result<bool, DecideError> {
    let s = match crate::cuda_bf16_bytes::vision_tower(dir) {
        Ok(Some(s)) => s,
        Ok(None) => return Ok(false),
        Err(()) => return Err(DecideError::QwenBf16ChatTower),
    };
    if s.out_hidden != hidden {
        return Err(DecideError::QwenBf16ChatTower);
    }
    Ok(true)
}

/// Whether `dir` ships the joint schema head's config.
///
/// Upstream: `cuda_decide.zig:51  pub fn present`.
#[must_use]
pub fn present(dir: &Path) -> bool {
    crate::cuda_bf16_bytes::head_present(dir)
}

/// The words of each refusal above (the 28 named refusals of
/// `cuda_decide.zig:59  pub fn explain`; `None` for any other name).
#[must_use]
pub fn explain(err: &str) -> Option<&'static str> {
    Some(match err {
        "SenseNovaVision" => {
            "SenseNova Loop supports text only; image input and --vision are not supported"
        }
        "LoopTapInsideMhc" => {
            "this drafter taps inside an mHC block before its streams merge into a hidden row; select a single-execution layer at the block exit or outside it"
        }
        "SenseNovaDrafter" => {
            "--drafter: SenseNova Loop drafts with its MTP head only; pass --drafter mtp"
        }
        "NoLoopMtpFile" => {
            "--drafter: no MTP file found; expected <dir>/mtp.safetensors or <dir>/mtp/*.safetensors"
        }
        "SenseNovaLearning" => "SenseNova Loop does not support learning or training",
        "SenseNovaRanks" => {
            "SenseNova Loop does not support pipeline stages or tensor-parallel ranks"
        }
        "UnsupportedSenseNovaMhc" => {
            "SenseNova mHC requires 2 streams, fixed_identity false, at most 1000 iterations and a pre_scale that fits FP32"
        }
        "SenseNovaPocket" => "SenseNova Loop CUDA does not support learned pocket shards",
        "SenseNovaMoe" => "SenseNova Loop CUDA does not support MoE checkpoints",
        "SenseNovaMtp" => {
            "SenseNova Loop CUDA does not support MTP layers in the target configuration"
        }
        "SenseNovaPrecision" => "SenseNova Loop requires BF16 prompts and KV caches",
        "BadLoops" => "--loops: SenseNova Loop accepts a count from 1 to 4",
        "BadLoopConfig" => "invalid SenseNova Loop or mHC configuration",
        "ScheduleTooLarge" => "SenseNova Loop execution schedule is too large",
        "QwenBf16DecisionOnly" => {
            "BF16 Qwen3.5 serves as a decision backbone only: this checkpoint has no joint_head_config.json"
        }
        "QwenHeadNeedsBf16" => {
            "the joint schema head needs the BF16 checkpoint: this one is quantized"
        }
        "QwenJointTied" => {
            "the joint schema head is qualified on untied BF16 checkpoints: this one ties its head to the embedding (tie_word_embeddings)"
        }
        "QwenBf16Drafter" => {
            "--drafter: a BF16 Qwen3.5 decision backbone drafts nothing; serve without --drafter"
        }
        "QwenBf16Slide" => {
            "--slide: a BF16 Qwen3.5 decision backbone does not learn; serve without --slide"
        }
        "QwenBf16Vision" => {
            "--vision: a BF16 Qwen3.5 decision backbone reads text records only; serve without --vision"
        }
        "QwenBf16Kv8" => {
            "--kv-cache fp8: the joint schema head is qualified on bf16 caches only; serve without it"
        }
        "QwenBf16PromptInt8" => {
            "--prompt-precision int8: the joint schema head is qualified on bf16 prompts only; serve without it"
        }
        "QwenBf16ChatTower" => {
            "a BF16 Qwen3.5 checkpoint without a joint head serves image chat, and the CUDA tower cannot read its image tower"
        }
        "QwenBf16ChatDrafter" => {
            "--drafter: a BF16 Qwen3.5 image checkpoint drafts from its own replies; serve without --drafter"
        }
        "QwenBf16ChatSlide" => {
            "--slide: a BF16 Qwen3.5 image checkpoint does not learn; serve without --slide"
        }
        "QwenBf16ChatKv8" => {
            "--kv-cache fp8: a BF16 Qwen3.5 image checkpoint is qualified on bf16 caches only; serve without it"
        }
        "QwenBf16ChatPromptInt8" => {
            "--prompt-precision int8: a BF16 Qwen3.5 image checkpoint is qualified on bf16 prompts only; serve without it"
        }
        "QwenJointPages" => {
            "TF_QWEN_KV_PAGES: the joint schema head plans a window a stream; unset it"
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const CONFIG_TEXT: &str = concat!(
        "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,QUANT\"text_config\":{\"model_type\":\"qwen3_5_text\",",
        "\"attention_bias\":false,\"attn_output_gate\":true,\"hidden_act\":\"silu\",\"head_dim\":256,\"linear_key_head_dim\":128,",
        "\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\"hidden_size\":4096,\"intermediate_size\":12288,",
        "\"num_hidden_layers\":4,\"vocab_size\":248320,\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,",
        "\"num_attention_heads\":16,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-06,\"max_position_embeddings\":262144,",
        "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],",
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}"
    );

    const LIGHTON: &str = include_str!("../fixtures/lighton-ocr-0.8b.json");

    fn temp_dir(label: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen35-cuda-decide-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `cuda_decide.zig:103` test "a bf16 checkpoint without a joint
    /// head is refused as decision-only on CUDA; with one, every flag the
    /// head lacks".
    #[test]
    fn bf16_checkpoint_without_joint_head_is_decision_only_and_with_one_every_flag_it_lacks() {
        let dir = temp_dir("decision");
        let plain = CONFIG_TEXT.replace("QUANT", "");
        std::fs::write(dir.join("config.json"), &plain).unwrap();
        assert_eq!(
            Err(DecideError::QwenBf16DecisionOnly),
            check(&dir, Asked::default())
        );
        assert!(
            explain("QwenBf16DecisionOnly")
                .unwrap()
                .starts_with("BF16 Qwen3.5 serves as a decision backbone only")
        );
        std::fs::write(dir.join(HEAD_FILE), "{}").unwrap();
        assert_eq!(
            Err(DecideError::QwenBf16Drafter),
            check(
                &dir,
                Asked {
                    drafter: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16Slide),
            check(
                &dir,
                Asked {
                    slide: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16Vision),
            check(
                &dir,
                Asked {
                    vision: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16Kv8),
            check(
                &dir,
                Asked {
                    kv8: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16PromptInt8),
            check(
                &dir,
                Asked {
                    prompt_int8: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(Ok(true), check(&dir, Asked::default()));
        // a quantized checkpoint that ships the head is refused; without the
        // head it opens as before
        let mlx = CONFIG_TEXT.replace("QUANT", "\"quantization\":{\"group_size\":64,\"bits\":4},");
        std::fs::write(dir.join("config.json"), &mlx).unwrap();
        assert_eq!(
            Err(DecideError::QwenHeadNeedsBf16),
            check(&dir, Asked::default())
        );
        std::fs::remove_file(dir.join(HEAD_FILE)).unwrap();
        assert_eq!(
            Ok(false),
            check(
                &dir,
                Asked {
                    drafter: true,
                    kv8: true,
                    ..Asked::default()
                }
            )
        );
        for name in ["QwenHeadNeedsBf16", "QwenBf16Drafter", "QwenJointPages"] {
            assert!(explain(name).is_some(), "{name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `cuda_decide.zig:132` test "a bf16 image checkpoint without a
    /// joint head opens as chat on CUDA, refusing unqualified flags and a
    /// foreign tower".
    #[test]
    fn bf16_image_checkpoint_without_joint_head_opens_as_chat_refusing_flags_and_foreign_tower() {
        let dir = temp_dir("chat");
        std::fs::write(dir.join("config.json"), LIGHTON).unwrap();
        assert_eq!(Ok(false), check(&dir, Asked::default()));
        assert_eq!(
            Ok(false),
            check(
                &dir,
                Asked {
                    vision: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16ChatDrafter),
            check(
                &dir,
                Asked {
                    drafter: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16ChatSlide),
            check(
                &dir,
                Asked {
                    slide: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16ChatKv8),
            check(
                &dir,
                Asked {
                    kv8: true,
                    ..Asked::default()
                }
            )
        );
        assert_eq!(
            Err(DecideError::QwenBf16ChatPromptInt8),
            check(
                &dir,
                Asked {
                    prompt_int8: true,
                    ..Asked::default()
                }
            )
        );
        for name in [
            "QwenBf16ChatDrafter",
            "QwenBf16ChatSlide",
            "QwenBf16ChatKv8",
            "QwenBf16ChatPromptInt8",
        ] {
            assert!(explain(name).unwrap().starts_with("--"), "{name}");
        }
        // a tower whose merger is not the text's width is refused before any
        // weights, without or with --vision
        let narrow = LIGHTON.replace("\"out_hidden_size\": 1024", "\"out_hidden_size\": 768");
        std::fs::write(dir.join("config.json"), &narrow).unwrap();
        assert_eq!(
            Err(DecideError::QwenBf16ChatTower),
            check(&dir, Asked::default())
        );
        assert_eq!(
            Err(DecideError::QwenBf16ChatTower),
            check(
                &dir,
                Asked {
                    vision: true,
                    ..Asked::default()
                }
            )
        );
        assert!(!explain("QwenBf16ChatTower").unwrap().starts_with("--"));
        // a tower geometry the CUDA tower does not run (14-pixel patches) at
        // the same width, refused the same way
        let patch14 = LIGHTON.replace("\"patch_size\": 16", "\"patch_size\": 14");
        assert_ne!(patch14, LIGHTON);
        std::fs::write(dir.join("config.json"), &patch14).unwrap();
        assert_eq!(
            Err(DecideError::QwenBf16ChatTower),
            check(&dir, Asked::default())
        );
        // a joint head beside a tied backbone is refused by name before any
        // flag: no Clef checkpoint ties its head
        std::fs::write(dir.join("config.json"), LIGHTON).unwrap();
        std::fs::write(dir.join(HEAD_FILE), "{}").unwrap();
        assert_eq!(
            Err(DecideError::QwenJointTied),
            check(&dir, Asked::default())
        );
        assert_eq!(
            Err(DecideError::QwenJointTied),
            check(
                &dir,
                Asked {
                    vision: true,
                    ..Asked::default()
                }
            )
        );
        assert!(
            explain("QwenJointTied")
                .unwrap()
                .starts_with("the joint schema head is qualified on untied")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
