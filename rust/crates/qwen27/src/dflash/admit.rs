//! --drafter's config against the target's, from the two folders' config.json:
//! a refusal comes before either loads.
//!
//! Port of `zig/src/families/qwen27/dflash/admit.zig` (94 lines) and its three
//! host tests.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::config as target_config;
use crate::dflash::config::{self as draft_config, Error as DraftError, Target};

/// Why admission refused (`admit.zig`'s error union).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmitError {
    Io(String),
    TooLarge(&'static str),
    TargetConfig(String),
    BadDraftConfig,
    UnsupportedDraftTaps,
    NotStockDFlash2,
    DraftForAnotherTarget,
    DraftTargetLayersMissing,
    UnsupportedQwen4Draft,
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmitError::Io(e) => write!(f, "{e}"),
            AdmitError::TooLarge(what) => write!(f, "{what}"),
            AdmitError::TargetConfig(e) => write!(f, "{e}"),
            other => write!(
                f,
                "{}",
                match other {
                    AdmitError::BadDraftConfig => "BadDraftConfig",
                    AdmitError::UnsupportedDraftTaps => "UnsupportedDraftTaps",
                    AdmitError::NotStockDFlash2 => "NotStockDFlash2",
                    AdmitError::DraftForAnotherTarget => "DraftForAnotherTarget",
                    AdmitError::DraftTargetLayersMissing => "DraftTargetLayersMissing",
                    AdmitError::UnsupportedQwen4Draft => "UnsupportedQwen4Draft",
                    _ => unreachable!(),
                }
            ),
        }
    }
}

impl std::error::Error for AdmitError {}

fn map_draft(e: DraftError) -> AdmitError {
    match e {
        DraftError::BadDraftConfig => AdmitError::BadDraftConfig,
        DraftError::UnsupportedDraftTaps => AdmitError::UnsupportedDraftTaps,
        DraftError::NotStockDFlash2 => AdmitError::NotStockDFlash2,
        DraftError::DraftForAnotherTarget => AdmitError::DraftForAnotherTarget,
        DraftError::DraftTargetLayersMissing => AdmitError::DraftTargetLayersMissing,
        DraftError::UnsupportedQwen4Draft => AdmitError::UnsupportedQwen4Draft,
    }
}

fn read_config(dir: &Path, limit: u64) -> Result<Vec<u8>, AdmitError> {
    let path = dir.join("config.json");
    let file = File::open(&path).map_err(|e| AdmitError::Io(e.to_string()))?;
    let mut buf = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut buf)
        .map_err(|e| AdmitError::Io(e.to_string()))?;
    if buf.len() as u64 > limit {
        return Err(AdmitError::TooLarge("config.json is larger than its read limit"));
    }
    Ok(buf)
}

/// `--drafter`'s config against the target's, from the two folders'
/// `config.json` (`admit.zig:8  pub fn admit`).
///
/// # Errors
/// The target/draft config or read refusal, including
/// [`AdmitError::DraftForAnotherTarget`] and [`AdmitError::NotStockDFlash2`].
pub fn admit(target_dir: &Path, draft_dir: &Path) -> Result<draft_config::Config, AdmitError> {
    let target_text = read_config(target_dir, 16 << 20)?;
    let draft_text = read_config(draft_dir, 1 << 20)?;
    let t = target_config::parse(&target_text, None)
        .map_err(|e| AdmitError::TargetConfig(e.to_string()))?;
    let layers = u32::try_from(t.layers).map_err(|_| AdmitError::DraftForAnotherTarget)?;
    let c = draft_config::parse_with(&draft_text, Some(Target { layers })).map_err(map_draft)?;
    c.bind(t.hidden, t.vocab, t.layers)
        .map_err(|_| AdmitError::DraftForAnotherTarget)?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::config::{Variant, FIXTURE, V1_FIXTURE};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn target_json(hidden: u32, intermediate: u32, layers: u32, heads: u32, v_heads: u32) -> String {
        format!(
            concat!(
                r#"{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{},"intermediate_size":{},"#,
                r#""num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"#,
                r#""linear_num_key_heads":16,"linear_num_value_heads":{},"linear_key_head_dim":128,"linear_value_head_dim":128,"#,
                r#""linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}"#
            ),
            hidden, intermediate, layers, heads, v_heads
        )
    }

    /// Two checkpoint folders holding only their config.json: `admit` reads no
    /// weights, since none exist (`admit.zig:33  fn admitFolders`).
    fn admit_folders(target: &str, draft: &str) -> Result<draft_config::Config, AdmitError> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "tf-dflash-admit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let t = root.join("target");
        let d = root.join("draft");
        std::fs::create_dir_all(&t).unwrap();
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(t.join("config.json"), target).unwrap();
        std::fs::write(d.join("config.json"), draft).unwrap();
        let got = admit(&t, &d);
        let _ = std::fs::remove_dir_all(&root);
        got
    }

    /// Mirrors `admit.zig:53` test "a 9B target refuses the 27B's DFlash2 and
    /// a 9B-shaped DFlash2 by name from their configs alone".
    #[test]
    fn nine_b_target_refuses_27b_and_nine_shaped_dflash2() {
        let nine = target_json(4096, 12288, 32, 16, 32);
        let big = target_json(5120, 17408, 64, 24, 48);
        assert_eq!(
            Ok(draft_config::Config::default()),
            admit_folders(&big, FIXTURE)
        );
        assert_eq!(
            Err(AdmitError::DraftForAnotherTarget),
            admit_folders(&nine, FIXTURE)
        );
        let mut small = FIXTURE.to_owned();
        for (from, to) in [
            ("\"hidden_size\":5120", "\"hidden_size\":4096"),
            ("\"intermediate_size\":17408", "\"intermediate_size\":12288"),
            ("\"num_target_layers\":64", "\"num_target_layers\":32"),
            ("[5,19,33,47,61]", "[1,8,15,22,29]"),
        ] {
            small = small.replace(from, to);
        }
        assert_eq!(
            Err(AdmitError::NotStockDFlash2),
            admit_folders(&nine, &small)
        );
    }

    /// Mirrors `admit.zig:71` test "the 9B target takes its own DFlash v1
    /// drafter, and the 27B target refuses it by name".
    #[test]
    fn nine_b_takes_v1_and_27b_refuses_it() {
        let nine = target_json(4096, 12288, 32, 16, 32);
        let big = target_json(5120, 17408, 64, 24, 48);
        assert_eq!(
            Variant::V1,
            admit_folders(&nine, V1_FIXTURE).unwrap().variant
        );
        assert_eq!(
            Err(AdmitError::DraftForAnotherTarget),
            admit_folders(&big, V1_FIXTURE)
        );
    }

    /// Mirrors `admit.zig:81` test "DFlash target layers: admission reads an
    /// omitted count from the target's own config, refusals by name".
    #[test]
    fn omitted_target_layers_read_from_target() {
        let nine = target_json(4096, 12288, 32, 16, 32);
        let big = target_json(5120, 17408, 64, 24, 48);
        let v2 = draft_config::omit_target_layers(FIXTURE).unwrap();
        let v1 = draft_config::omit_target_layers(V1_FIXTURE).unwrap();
        assert_eq!(
            admit_folders(&big, FIXTURE).unwrap(),
            admit_folders(&big, &v2).unwrap()
        );
        assert_eq!(
            admit_folders(&nine, V1_FIXTURE).unwrap(),
            admit_folders(&nine, &v1).unwrap()
        );
        assert_eq!(
            Err(AdmitError::BadDraftConfig),
            admit_folders(&nine, &v2)
        ); // the 27B's taps lie past the 9B's 32
        assert_eq!(
            Err(AdmitError::DraftForAnotherTarget),
            admit_folders(&big, &v1)
        ); // the 9B's drafter on the 27B
    }
}
