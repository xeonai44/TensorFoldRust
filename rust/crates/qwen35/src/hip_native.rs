//! Qwen3.5 / Qwen3.6 for the native server on HIP: registry metadata and
//! the config-only refusals decided before any shard is read.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/engine/native.zig`
//! (`formatsOf`, `Native` metadata) and `native_refusals.zig` (55 lines),
//! with their host tests from `native.zig:454-582`. Device open/load and the
//! `engine.chatBf16` tower check stay a gap: `decision_only` takes the chat
//! gate's boolean from the caller.

use std::path::Path;

use tensorfold_core::joint_schema::load::CONFIG_FILE as JOINT_CONFIG;
use tensorfold_core::quant::aggregate;
use tensorfold_core::quant::mlx_widths::{BIT_WIDTHS, GROUPS, Width};

use crate::weights_config;

/// The dense and the sparse checkpoints (`native.zig:21  fn formatsOf`).
#[must_use]
pub fn formats_of(model_type: &str) -> Vec<String> {
    if model_type != "qwen3_5" && model_type != "qwen3_5_moe" {
        return Vec::new();
    }
    let mut out = Vec::new();
    for bits in BIT_WIDTHS {
        for group in GROUPS {
            out.push(format!("mlx-q{bits}g{group}"));
        }
    }
    if model_type == "qwen3_5" {
        out.push("modelopt-nvfp4".to_string());
        out.push("modelopt-fp8".to_string());
    }
    out
}

/// The model type's registry entry (`native.zig:36  pub fn Native`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Native {
    pub model_type: &'static str,
    pub formats: Vec<String>,
    /// BF16 serves decisions only, with a joint schema head
    /// (`joint_head_config.json`); chat refuses it.
    pub decision_formats: &'static [&'static str],
    /// Positions a stream holds when neither `--context` nor the checkpoint's
    /// config names a window.
    pub default_context: i64,
    /// The engine cuts prompts itself.
    pub prefill_step: u32,
    /// `--drafter` loads a DFlash2 draft model over the dense checkpoints;
    /// the sparse ones take none.
    pub takes_drafter: bool,
}

/// The registry entry for `model_type`, when it is one of this engine's two.
#[must_use]
pub fn native(model_type: &str) -> Option<Native> {
    if model_type != "qwen3_5" && model_type != "qwen3_5_moe" {
        return None;
    }
    Some(Native {
        model_type: if model_type == "qwen3_5" {
            "qwen3_5"
        } else {
            "qwen3_5_moe"
        },
        formats: formats_of(model_type),
        decision_formats: &["bf16"],
        default_context: 32768,
        prefill_step: 0,
        takes_drafter: model_type == "qwen3_5",
    })
}

/// Whether `dir` carries `joint_head_config.json` (`joint_readout.zig:16
/// pub fn present`).
#[must_use]
pub fn joint_present(dir: &Path) -> bool {
    dir.join(JOINT_CONFIG).exists()
}

/// Bytes as GiB (`native_refusals.zig:19  pub fn gibs`).
#[must_use]
pub fn gibs(bytes: usize) -> f64 {
    bytes as f64 / (1usize << 30) as f64
}

/// The `--drafter` refusal over a BF16 target (`native_refusals.zig:45`).
pub const BF16_DRAFTER: &str = "--drafter: the HIP engine runs its DFlash2 drafter over quantized checkpoints only; serve this BF16 checkpoint without --drafter";

fn is_bf16(quant: &aggregate::Config) -> bool {
    matches!(quant, aggregate::Config::Bf16(_))
}

fn quant_name(quant: &aggregate::Config) -> &'static str {
    match quant {
        aggregate::Config::Mlx(_) => "mlx",
        aggregate::Config::Dense(_) => "dense",
        aggregate::Config::Bf16(_) => "bf16",
    }
}

/// Why `dir` cannot be served: BF16 Qwen3.5 serves only with its joint head,
/// and the head only on the BF16 weights (`native_refusals.zig:24
/// decisionOnly`). `chat_bf16` is the caller's result of the engine's tower
/// check (`engine.chatBf16`, a device-config gap in this port).
#[must_use]
pub fn decision_only(dir: &Path, chat_bf16: bool) -> Option<String> {
    // a config that does not read is the loader's to report
    let c = weights_config::Config::read(dir).ok()?;
    let head = joint_present(dir);
    if !is_bf16(&c.quant) && head {
        let what = "the joint schema head needs the BF16 checkpoint";
        return Some(format!(
            "{what}: {} is quantized ({})",
            dir.display(),
            quant_name(&c.quant)
        ));
    }
    if !is_bf16(&c.quant) || c.modelopt || head {
        return None;
    }
    if chat_bf16 {
        return None; // an image checkpoint: a tower the engine reads, no joint head
    }
    let what = "BF16 Qwen3.5 serves as a decision backbone only";
    Some(format!(
        "{what}: {} has no {JOINT_CONFIG}",
        dir.display()
    ))
}

/// Why a Clef checkpoint cannot open under tensor parallelism: its head runs
/// on one rank, so no rank opens it (`native_refusals.zig:40  oneRank`).
#[must_use]
pub fn one_rank(dir: &Path, world: usize) -> Option<&'static str> {
    if world <= 1 || !joint_present(dir) {
        return None;
    }
    Some("the joint schema head serves on one rank; drop --tp")
}

/// Why `--drafter` cannot run over `dir`: the drafter's rounds are priced by
/// timed windows, which BF16 targets skip (`native_refusals.zig:49
/// bf16Drafter`).
#[must_use]
pub fn bf16_drafter(dir: &Path, drafter: Option<&Path>) -> Option<&'static str> {
    drafter?;
    // a config that does not read is the loader's to report
    let c = weights_config::Config::read(dir).ok()?;
    if is_bf16(&c.quant) {
        Some(BF16_DRAFTER)
    } else {
        None
    }
}

/// The audit test's width: `Width { bits, group }` from the quant table.
pub type NativeWidth = Width;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Tmp(std::path::PathBuf);

    impl Tmp {
        fn new() -> Tmp {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tf-qwen35-native-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Tmp(dir)
        }

        fn write(&self, name: &str, data: &[u8]) {
            std::fs::write(self.0.join(name), data).unwrap();
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const CONFIG: &str = r#"{"model_type": "qwen3_5", "tie_word_embeddings": false,
 "text_config": {"hidden_size": 64, "intermediate_size": 32, "num_hidden_layers": 2,
  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 1,
  "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 16,
  "linear_conv_kernel_dim": 4, "vocab_size": 16, "full_attention_interval": 2,
  "layer_types": ["linear_attention", "full_attention"], "eos_token_id": 1}}"#;

    /// Mirrors `native.zig:454` test "a bf16 checkpoint without a joint head is refused as decision-only, an MLX one with a head too; others load".
    #[test]
    fn native_decision_only_refusals() {
        let tmp = Tmp::new();
        tmp.write("config.json", CONFIG.as_bytes());
        let bare = decision_only(&tmp.0, false).unwrap();
        assert!(bare.starts_with("BF16 Qwen3.5 serves as a decision backbone only: "));
        assert!(bare.ends_with("has no joint_head_config.json"));
        // with its head's files a bf16 checkpoint opens (the head's own loader checks them), on one rank only
        tmp.write("joint_head_config.json", b"{}");
        assert_eq!(None, decision_only(&tmp.0, false));
        assert_eq!(None, one_rank(&tmp.0, 1));
        assert_eq!(
            Some("the joint schema head serves on one rank; drop --tp"),
            one_rank(&tmp.0, 2)
        );
        for kind in ["qwen3_5", "qwen3_5_moe"] {
            let n = native(kind).unwrap();
            assert!(!n.formats.iter().any(|f| f == "bf16"));
            assert_eq!("bf16", n.decision_formats[0]);
            assert_eq!(32768, n.default_context);
            assert_eq!(0, n.prefill_step);
            assert_eq!(kind == "qwen3_5", n.takes_drafter);
        }
        // the sparse family refuses a ModelOpt checkpoint, so it offers neither format; the dense one offers both
        let moe_offered = native("qwen3_5_moe")
            .unwrap()
            .formats
            .iter()
            .filter(|f| f.starts_with("modelopt-"))
            .count();
        assert_eq!(0, moe_offered);
        let dense_offered = native("qwen3_5")
            .unwrap()
            .formats
            .iter()
            .filter(|f| f.starts_with("modelopt-"))
            .count();
        assert_eq!(2, dense_offered);
        let mlx = CONFIG.replace(
            "\"tie_word_embeddings\": false,",
            "\"tie_word_embeddings\": false, \"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"affine\"},",
        );
        tmp.write("config.json", mlx.as_bytes());
        // a quantized checkpoint that ships the head would open as a text model: refused by name instead
        let quantized = decision_only(&tmp.0, false).unwrap();
        assert!(quantized.starts_with("the joint schema head needs the BF16 checkpoint: "));
        std::fs::remove_file(tmp.0.join("joint_head_config.json")).unwrap();
        assert_eq!(None, decision_only(&tmp.0, false)); // without it, a text model
    }

    const LIGHTON: &str = include_str!("../fixtures/lighton-ocr-0.8b.json");

    /// Mirrors `native.zig:504` test "a bf16 checkpoint without a joint head serves chat when the engine reads its tower".
    /// Port-adapted: the caller supplies the tower check's result.
    #[test]
    fn native_bf16_serves_chat_when_tower_read() {
        let tmp = Tmp::new();
        tmp.write("config.json", LIGHTON.as_bytes());
        assert!(matches!(
            weights_config::Config::read(&tmp.0).unwrap().quant,
            aggregate::Config::Bf16(_)
        ));
        // the tower check passes: decision_only lets the chat checkpoint through
        assert_eq!(None, decision_only(&tmp.0, true));
        // the same weights with Clef's joint head file are not a chat checkpoint: the joint schema path takes them
        tmp.write("joint_head_config.json", b"{}");
        assert_eq!(None, decision_only(&tmp.0, false));
    }

    /// Mirrors `native.zig:522` test "--drafter is refused over a BF16 checkpoint before it loads; a quantized one, or no --drafter, is not".
    #[test]
    fn native_bf16_drafter_refused() {
        let tmp = Tmp::new();
        tmp.write("config.json", LIGHTON.as_bytes());
        // a BF16 checkpoint the engine serves for chat: decisionOnly lets it through, --drafter does not
        assert_eq!(None, decision_only(&tmp.0, true));
        let drafter = Path::new("/models/drafter");
        assert_eq!(Some(BF16_DRAFTER), bf16_drafter(&tmp.0, Some(drafter)));
        assert_eq!(None, bf16_drafter(&tmp.0, None));
        let affine = "\"image_token_id\": 248056, \"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"affine\"},";
        let mlx = LIGHTON.replace("\"image_token_id\": 248056,", affine);
        assert_ne!(LIGHTON, mlx);
        tmp.write("config.json", mlx.as_bytes());
        let read = weights_config::Config::read(&tmp.0).unwrap(); // it reads, so the null below is no read failure
        assert!(!is_bf16(&read.quant));
        assert_eq!(None, bf16_drafter(&tmp.0, Some(drafter)));
    }

    const AUDIT_CONFIG: &str = r#"{"model_type":"qwen3_5","tie_word_embeddings":false,
 "hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":8,
 "num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,
 "linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,
 "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"vocab_size":248320,
 "full_attention_interval":4,"eos_token_id":248044}"#;

    /// Mirrors `native.zig:545` test "capability audit: HIP Qwen format names cover the admitted affine widths".
    #[test]
    fn native_format_names_cover_affine_widths() {
        for kind in ["qwen3_5", "qwen3_5_moe"] {
            let n = native(kind).unwrap();
            for bits in [2u8, 3, 4, 5, 6, 8] {
                for group in [32u16, 64, 128] {
                    let doc: serde_json::Value =
                        serde_json::from_str(&AUDIT_CONFIG.replace("qwen3_5", kind)).unwrap();
                    let mut doc = doc.as_object().unwrap().clone();
                    let mut q = serde_json::Map::new();
                    q.insert("bits".into(), serde_json::json!(bits));
                    q.insert("group_size".into(), serde_json::json!(group));
                    doc.insert("quantization".into(), serde_json::Value::Object(q));
                    let text = serde_json::to_vec(&serde_json::Value::Object(doc)).unwrap();
                    let parsed = weights_config::Config::parse(&text, None).unwrap();
                    assert_eq!(
                        NativeWidth { bits, group },
                        parsed.quant.width("").unwrap()
                    );
                    let name = format!("mlx-q{bits}g{group}");
                    assert!(n.formats.iter().any(|listed| listed == &name));
                }
            }
            let affine_count = n.formats.iter().filter(|f| f.starts_with("mlx-")).count();
            assert_eq!(18, affine_count);
        }
        // port-added: bytes as GiB
        assert_eq!(1.0, gibs(1 << 30));
    }
}
