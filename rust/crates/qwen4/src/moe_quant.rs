//! Qwen4's packed-expert files: the shard names, the geometry, the tensor shapes,
//! the directory's match, and the byte bound.
//!
//! Port of `zig/src/families/qwen4/moe_quant.zig` (90 lines).

use crate::arena::{Kind, Tensor};
use crate::config::Config;
use crate::fields::Problem;
use crate::moe_geometry::{EXPERTS, TOP};
use std::path::Path;

/// The n-gram tables' file beside the layer shards.
const TABLES: &str = "pw_v5_tables.bin";

/// The packed-expert refusals (upstream's own set plus the file causes it
/// passes through).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoeError {
    Qwen4RouterGeometry,
    Qwen4RouterShape,
    Qwen4MoeTablesMissing,
    Qwen4MoeShardMissing,
    Qwen4MoeExpectedFile,
    /// The stat's own cause, passed through (upstream's `anyerror`).
    FileNotFound,
    /// Any other cause, kept by name (upstream passes the error value
    /// through unchanged).
    Other(String),
    /// The arena's own refusal (its extent or row checks).
    Arena(crate::arena::ArenaError),
}

impl std::fmt::Display for MoeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MoeError::Qwen4RouterGeometry => f.write_str("Qwen4RouterGeometry"),
            MoeError::Qwen4RouterShape => f.write_str("Qwen4RouterShape"),
            MoeError::Qwen4MoeTablesMissing => f.write_str("Qwen4MoeTablesMissing"),
            MoeError::Qwen4MoeShardMissing => f.write_str("Qwen4MoeShardMissing"),
            MoeError::Qwen4MoeExpectedFile => f.write_str("Qwen4MoeExpectedFile"),
            MoeError::FileNotFound => f.write_str("FileNotFound"),
            MoeError::Other(name) => f.write_str(name),
            MoeError::Arena(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MoeError {}

impl From<crate::arena::ArenaError> for MoeError {
    fn from(e: crate::arena::ArenaError) -> Self {
        MoeError::Arena(e)
    }
}

/// The layer shard's name (upstream moe_quant.zig:11 shardName).
pub fn shard_name(layer: usize) -> String {
    format!("moe_L{layer:02}.tffp5")
}

/// The router's geometry must be the packed one (upstream moe_quant.zig:15
/// geometry).
pub fn geometry(c: &Config) -> Result<(), MoeError> {
    if c.experts != EXPERTS || c.top_k != TOP {
        return Err(MoeError::Qwen4RouterGeometry);
    }
    Ok(())
}

/// A routed tensor's logical shape must match before dispatch (upstream
/// moe_quant.zig:19 shape).
pub fn shape(t: &Tensor<impl Copy>, rows: usize, width: usize, kind: Kind) -> Result<(), MoeError> {
    if rows == 0 || t.rows != rows || t.width != width || t.kind != kind {
        return Err(MoeError::Qwen4RouterShape);
    }
    Ok(())
}

/// The file's failure recorded under its name: a missing shard or tables file
/// gets its own refusal, any other cause passes through (upstream
/// moe_quant.zig:27 fileError).
pub fn file_error(p: &mut Problem, file: &str, cause: MoeError) -> MoeError {
    p.set_name(&format!("{file}: {cause}"));
    if cause == MoeError::FileNotFound {
        return if file == TABLES {
            MoeError::Qwen4MoeTablesMissing
        } else {
            MoeError::Qwen4MoeShardMissing
        };
    }
    cause
}

/// Whether this directory is a packed Qwen4 checkpoint: the tag, a shard or
/// the tables file, and a qwen4_moe config at hidden 2048 (upstream
/// moe_quant.zig:40 matches).
pub fn matches(dir: &Path, tag: &str) -> bool {
    if tag != "qwen4_exp" {
        return false;
    }
    if !dir.join(shard_name(0)).exists() && !dir.join(TABLES).exists() {
        return false;
    }
    let Ok(config_text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&config_text) else {
        return false;
    };
    let Some(root) = doc.as_object() else {
        return false;
    };
    let Some(t) = root.get("model_type") else {
        return false;
    };
    let Some(serde_json::Value::Object(c)) = root.get("text_config") else {
        return false;
    };
    let Some(h) = c.get("hidden_size") else {
        return false;
    };
    t.as_str() == Some("qwen4_moe") && h.as_u64() == Some(2048)
}

/// Bound persistent allocations by the stored shards plus per-expert launch
/// metadata (upstream moe_quant.zig:51 bytes).
pub fn bytes(dir: &Path, c: &Config, p: &mut Problem) -> Result<usize, MoeError> {
    if c.experts == 0 {
        return Ok(0);
    }
    let mut result: usize = 0;
    for i in 0..c.layers + 1 {
        let file = if i == c.layers {
            TABLES.to_string()
        } else {
            shard_name(i)
        };
        let path = dir.join(&file);
        let st = match std::fs::metadata(&path) {
            Ok(st) => st,
            Err(e) => {
                let cause = if e.kind() == std::io::ErrorKind::NotFound {
                    MoeError::FileNotFound
                } else {
                    MoeError::Other(e.kind().to_string())
                };
                return Err(file_error(p, &file, cause));
            }
        };
        if !st.is_file() {
            return Err(file_error(p, &file, MoeError::Qwen4MoeExpectedFile));
        }
        result = result
            .checked_add(st.len() as usize)
            .ok_or_else(|| file_error(p, &file, MoeError::Qwen4MoeExpectedFile))?;
    }
    let metadata = c
        .layers
        .checked_mul(c.experts)
        .and_then(|n| n.checked_mul(128))
        .ok_or(MoeError::Qwen4MoeExpectedFile)?;
    result.checked_add(metadata).ok_or(MoeError::Qwen4MoeExpectedFile)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch directory that removes itself.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let p = std::env::temp_dir().join(format!(
                "tf-moe-{}-{}-{tag}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn routed_tensors_reject_width_row_and_dtype_mismatches_before_dispatch() {
        // upstream moe_quant.zig:67's test
        let t: Tensor<u8> = Tensor {
            buffer: 0,
            offset: 0,
            rows: 2,
            width: EXPERTS,
            kind: Kind::Bf16,
            allocation_bytes: 2 * EXPERTS * 2,
        };
        assert_eq!(shape(&t, 2, EXPERTS, Kind::Bf16), Ok(()));
        assert_eq!(shape(&t, 2, TOP, Kind::Bf16), Err(MoeError::Qwen4RouterShape));
        assert_eq!(shape(&t, 1, EXPERTS, Kind::Bf16), Err(MoeError::Qwen4RouterShape));
        assert_eq!(shape(&t, 2, EXPERTS, Kind::I32), Err(MoeError::Qwen4RouterShape));
    }

    #[test]
    fn missing_packed_files_retain_their_name_and_distinguish_shards_from_tables() {
        // upstream moe_quant.zig:74's test
        let tmp = TempDir::new("bytes");
        let mut p = Problem::new();
        // a config naming two layers and the packed expert count
        let fixture = Config {
            experts: EXPERTS,
            layers: 2,
            ..parse_tiny()
        };
        std::fs::write(tmp.path().join("moe_L00.tffp5"), "fixture").unwrap();
        assert_eq!(
            bytes(tmp.path(), &fixture, &mut p),
            Err(MoeError::Qwen4MoeShardMissing)
        );
        assert_eq!(p.name(), "moe_L01.tffp5: FileNotFound");
        std::fs::write(tmp.path().join("moe_L01.tffp5"), "fixture").unwrap();
        assert_eq!(
            bytes(tmp.path(), &fixture, &mut p),
            Err(MoeError::Qwen4MoeTablesMissing)
        );
        assert_eq!(p.name(), "pw_v5_tables.bin: FileNotFound");
        assert_eq!(
            file_error(&mut p, "moe_L07.tffp5", MoeError::Other("InvalidTfq5Geometry".into())),
            MoeError::Other("InvalidTfq5Geometry".into())
        );
        assert_eq!(p.name(), "moe_L07.tffp5: InvalidTfq5Geometry");
        // the shards' sizes sum plus the per-expert metadata
        std::fs::write(tmp.path().join("pw_v5_tables.bin"), "1234").unwrap();
        let got = bytes(tmp.path(), &fixture, &mut p).unwrap();
        assert_eq!(got, 7 + 7 + 4 + 2 * EXPERTS * 128);
    }

    fn parse_tiny() -> Config {
        let bytes = include_str!("../tests/fixtures/tiny-dense.json");
        let mut p = Problem::new();
        crate::config::parse(bytes.as_bytes(), &mut p).expect("the tiny fixture admits")
    }
}
