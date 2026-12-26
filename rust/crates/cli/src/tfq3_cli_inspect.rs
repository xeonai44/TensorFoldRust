//! Native TFQ3 inspection backed by the shared full table and shard validators.
//!
//! Port of `zig/src/cli/tfq3_cli_inspect.zig` (76 lines). The host report and
//! its validation walk are here; `tfq3::inspect_native` delegates to [`run`].

use crate::tfq3_validate::{self, Info, Kind};
use std::io::Write;
use std::path::Path;

/// The shared table's byte cap (`64 << 10`).
///
/// Upstream: `tfq3_cli_inspect.zig:11 run`.
pub const TABLE_LIMIT: u64 = 64 << 10;

/// A shard file's required alignment: 16 KiB.
///
/// Upstream: `tfq3_cli_inspect.zig:58 run`.
pub const SHARD_ALIGN: u64 = 16384;

/// `size` is a multiple of 16 KiB.
///
/// Upstream: `tfq3_cli_inspect.zig:58 run`.
#[must_use]
pub fn aligned(size: u64) -> bool {
    size & (SHARD_ALIGN - 1) == 0
}

/// The `row_signs=` tag spelling.
///
/// Upstream: `tfq3_cli_inspect.zig:22 run` (Zig's `@tagName(encoding)`).
#[must_use]
pub fn encoding_name(encoding: tensorfold_core::tfq3_row_signs::Encoding) -> &'static str {
    match encoding {
        tensorfold_core::tfq3_row_signs::Encoding::Unmarked => "unmarked",
        tensorfold_core::tfq3_row_signs::Encoding::Absolute => "absolute",
    }
}

/// The table validation line.
///
/// Upstream: `tfq3_cli_inspect.zig:22 run`.
#[must_use]
pub fn table_line(path: &Path, encoding: tensorfold_core::tfq3_row_signs::Encoding) -> String {
    format!(
        "OK   {} PWV3 v3 | 16384 bytes | row_signs={}",
        path.display(),
        encoding_name(encoding)
    )
}

/// A validated shard's report line, from its info and on-disk byte size.
///
/// Upstream: `tfq3_cli_inspect.zig:67-70 run`.
#[must_use]
pub fn shard_line(path: &Path, info: Info, size: u64) -> String {
    let gib = size as f64 / (1u64 << 30) as f64;
    match info.kind {
        Kind::Dense => format!(
            "OK   {} TFPN v3 | {} tensors | {gib:.3} GiB",
            path.display(),
            info.tensors
        ),
        Kind::Layer => format!(
            "OK   {} TFPW v3 | L{:02} | {} experts | {gib:.3} GiB",
            path.display(),
            info.layer,
            info.experts
        ),
    }
}

/// Validates the `pw_v3_tables.bin` and every sorted `.tffpw` shard in `dir`,
/// writing `OK`/`FAIL` report lines; returns 0 when every file validated.
///
/// Upstream: `tfq3_cli_inspect.zig:7 run`.
///
/// # Errors
/// The writers' I/O error.
pub fn run(out: &mut dyn Write, err: &mut dyn Write, dir: &str) -> std::io::Result<u8> {
    let tbl_path = Path::new(dir).join("pw_v3_tables.bin");
    let tbl = match std::fs::read(&tbl_path) {
        Ok(b) if (b.len() as u64) <= TABLE_LIMIT => b,
        Ok(_) => {
            writeln!(err, "FAIL {}: FileTooBig", tbl_path.display())?;
            return Ok(1);
        }
        Err(e) => {
            writeln!(err, "FAIL {}: {e}", tbl_path.display())?;
            return Ok(1);
        }
    };
    if let Err(e) = tfq3_validate::tables(&tbl) {
        writeln!(err, "FAIL {}: {e}", tbl_path.display())?;
        return Ok(1);
    }
    let encoding = match tensorfold_core::tfq3_row_signs::from_tables(&tbl) {
        Ok(e) => e,
        Err(e) => {
            writeln!(err, "FAIL {}: {e}", tbl_path.display())?;
            return Ok(1);
        }
    };
    writeln!(out, "{}", table_line(&tbl_path, encoding))?;

    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            writeln!(err, "FAIL {dir}: {e}")?;
            return Ok(1);
        }
    };
    let mut names: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".tffpw") {
            let ok_kind = entry
                .file_type()
                .map(|t| t.is_file() || t.is_symlink())
                .unwrap_or(false);
            if ok_kind {
                names.push(name);
            }
        }
    }
    if names.is_empty() {
        writeln!(err, "FAIL {dir}: no .tffpw shards found")?;
        return Ok(1);
    }
    names.sort();
    let mut ok = 0usize;
    for name in &names {
        let path = Path::new(dir).join(name);
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                writeln!(err, "FAIL {}: {e}", path.display())?;
                return Ok(1);
            }
        };
        let size = meta.len();
        if !aligned(size) {
            writeln!(
                err,
                "FAIL {}: size {size} is not 16 KiB-aligned",
                path.display()
            )?;
            return Ok(1);
        }
        let info = match tfq3_validate::shard(&path, size) {
            Ok(i) => i,
            Err(e) => {
                writeln!(err, "FAIL {}: {e}", path.display())?;
                return Ok(1);
            }
        };
        writeln!(out, "{}", shard_line(&path, info, size))?;
        ok += 1;
    }
    writeln!(out, "validated {ok} TFQ3 shard(s) in {dir}")?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-tfq3-inspect-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added: the table/shard report lines and the 16 KiB alignment rule
    /// match upstream's exact formatting (upstream `tfq3_cli_inspect.zig:22`,
    /// `:58`, `:67-70`).
    #[test]
    fn report_lines_and_alignment_match_upstream() {
        use tensorfold_core::tfq3_row_signs::Encoding;
        assert!(aligned(0));
        assert!(aligned(16384));
        assert!(!aligned(16385));
        assert!(!aligned(1));
        let path = Path::new("/tmp/ckpt/pw_v3_tables.bin");
        assert_eq!(
            table_line(path, Encoding::Unmarked),
            "OK   /tmp/ckpt/pw_v3_tables.bin PWV3 v3 | 16384 bytes | row_signs=unmarked"
        );
        assert_eq!(
            table_line(path, Encoding::Absolute),
            "OK   /tmp/ckpt/pw_v3_tables.bin PWV3 v3 | 16384 bytes | row_signs=absolute"
        );
        let shard = Path::new("/tmp/ckpt/layer_03.tffpw");
        let dense = Info {
            kind: Kind::Dense,
            tensors: 7,
            layer: 0,
            experts: 0,
        };
        assert_eq!(
            shard_line(shard, dense, 16384),
            "OK   /tmp/ckpt/layer_03.tffpw TFPN v3 | 7 tensors | 0.000 GiB"
        );
        let layer = Info {
            kind: Kind::Layer,
            tensors: 4,
            layer: 3,
            experts: 40,
        };
        assert_eq!(
            shard_line(shard, layer, 1u64 << 30),
            "OK   /tmp/ckpt/layer_03.tffpw TFPW v3 | L03 | 40 experts | 1.000 GiB"
        );
    }

    /// Port-added: missing tables, a table over the cap, no shards and an
    /// unaligned shard each print upstream's FAIL line and exit 1 (upstream
    /// `tfq3_cli_inspect.zig:7-75`).
    #[test]
    fn run_refuses_missing_or_bad_tables_no_shards_and_unaligned_shards() {
        let dir = scratch("refusals");
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(), 1);
        assert!(String::from_utf8(err).unwrap().contains("pw_v3_tables.bin"));

        let mut table = vec![0u8; 16384];
        table[0..4].copy_from_slice(&0x3356_5750u32.to_le_bytes());
        table[4..8].copy_from_slice(&3u32.to_le_bytes());
        std::fs::write(dir.join("pw_v3_tables.bin"), &table).unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(), 1);
        assert!(String::from_utf8(out).unwrap().contains("PWV3 v3"));
        assert!(String::from_utf8(err).unwrap().contains("no .tffpw shards found"));

        std::fs::write(dir.join("bad.tffpw"), vec![0u8; 10]).unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(), 1);
        assert!(String::from_utf8(err).unwrap().contains("is not 16 KiB-aligned"));

        std::fs::write(dir.join("pw_v3_tables.bin"), vec![0u8; (64 << 10) + 1]).unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(), 1);
        assert!(String::from_utf8(err).unwrap().contains("FileTooBig"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
