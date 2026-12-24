//! `tensorfold merge`: a LoRA folded onto SHIPPED's own scales, or with
//! `--quantize` into DENSE quantized fresh.
//!
//! Port of `zig/src/core/lora_merge_dir.zig` (157 lines). Allocator and
//! `Io` arguments become owned paths, standard filesystem calls and
//! `std::io::Write` writers; staging, refusals and output text match.

pub use crate::lora_gate as gate;
pub use crate::lora_merge as math;
pub use crate::lora_plan as plan;
pub use tensorfold_safetensors as safetensors;

use crate::lora_merge as lm;
use crate::lora_plan as lp;
use crate::lora_shards::{self as sh, Error, Shards};
use crate::shard_edit::{self as se, Replacement};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tensorfold_safetensors::DType;

/// What `tensorfold merge` was asked: fold onto `shipped`'s grid, or, given
/// `dense`, quantize `dense` plus the adapter.
///
/// Upstream: `lora_merge_dir.zig:15  pub const Args`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub dense: Option<String>,
    pub adapter: String,
    pub dest: String,
    pub shipped: String,
}

/// `merge`'s arguments after the subcommand, or none for any other form:
/// MODEL ADAPTER OUT [--quantize SHIPPED].
///
/// Upstream: `lora_merge_dir.zig:18  pub fn parseArgs`.
pub fn parse_args(args: &[&str]) -> Option<Args> {
    if args.len() == 3 {
        return Some(Args {
            dense: None,
            adapter: args[1].to_string(),
            dest: args[2].to_string(),
            shipped: args[0].to_string(),
        });
    }
    if args.len() == 5 && args[3] == "--quantize" {
        return Some(Args {
            dense: Some(args[0].to_string()),
            adapter: args[1].to_string(),
            dest: args[2].to_string(),
            shipped: args[4].to_string(),
        });
    }
    None
}

/// Runs the merge, a fold onto the shipped scales unless `dense` is given;
/// refusals and failures exit 1 via `err`.
///
/// Upstream: `lora_merge_dir.zig:25  pub fn run`.
pub fn run(
    out: &mut dyn io::Write,
    err: &mut dyn io::Write,
    dense: Option<&Path>,
    adapter: &Path,
    dest: &Path,
    shipped: &Path,
) -> u8 {
    match merge(out, err, dense, adapter, dest, shipped) {
        Ok(()) => 0,
        Err(Error::Refused) => 1,
        Err(e) => {
            let _ = writeln!(err, "merge: {e}");
            1
        }
    }
}

fn merge(
    out: &mut dyn io::Write,
    err: &mut dyn io::Write,
    dense_dir: Option<&Path>,
    adapter: &Path,
    dest: &Path,
    shipped_dir: &Path,
) -> Result<(), Error> {
    let mut dense = match dense_dir {
        Some(d) => Some(Shards::init(err, d)?),
        None => None,
    };
    let mut shipped = Shards::init(err, shipped_dir)?;
    let p = lp::plan(err, dense.as_mut(), &mut shipped, adapter)?;
    check_source(err, shipped_dir)?;
    free_dest(err, dest)?;
    let stage = make_stage(dest)?;
    let result = (|| -> Result<(), Error> {
        writeln!(
            out,
            "copying {} to {}",
            shipped_dir.display(),
            stage.display()
        )?;
        copy_folder(shipped_dir, &stage)?;
        for j in &p.jobs {
            let old = sh::quant_of(err, &mut shipped, j)?;
            let f = lp::factors(err, &p, j)?;
            let mut new = lm::alloc_quant(j.n, j.k, j.group).map_err(Error::Quant)?;
            let mut bad: usize = 0;
            let lora = lm::Lora {
                a: &f.a,
                b: &f.b,
                r: p.r,
                scale: p.scale,
            };
            let done = if let Some(d) = dense.as_mut() {
                let w = sh::dense_of(err, d, j)?;
                lm::merge_dense(j.group, j.n, j.k, &w, &lora, &mut new, &mut bad)
            } else {
                lm::fold_shipped(
                    j.group,
                    j.n,
                    j.k,
                    lm::view_of(&old),
                    &lora,
                    &mut new,
                    &mut bad,
                )
            };
            match done {
                Ok(()) => {}
                Err(lm::Error::NonFinite) => {
                    return Err(sh::refuse(
                        err,
                        &j.module,
                        &format!("group {bad}: a non-finite value, range or scale"),
                    ));
                }
                Err(e) => return Err(Error::Merge(e)),
            }
            let changed = lm::differing_groups(j.group, lm::view_of(&old), lm::view_of(&new));
            writeln!(
                out,
                "{}: {} x {}, group {}, {} of {} groups differ from the shipped tensor",
                j.module,
                j.n,
                j.k,
                j.group,
                changed,
                old.scales.len()
            )?;
            if changed == 0 {
                continue;
            }
            let names = [
                format!("{}.weight", j.shipped_name()),
                format!("{}.scales", j.shipped_name()),
                format!("{}.biases", j.shipped_name()),
            ];
            let shard = shipped
                .shard_of(&names[0])
                .map(str::to_owned)
                .ok_or(Error::MissingTensor)?;
            regular_shard(err, &stage, &shard)?;
            let shapes = [
                [j.n, j.k / 8],
                [j.n, j.k / j.group],
                [j.n, j.k / j.group],
            ];
            let words = new
                .words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>();
            let scales = new
                .scales
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect::<Vec<u8>>();
            let biases = new
                .biases
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect::<Vec<u8>>();
            let mut edits = vec![Replacement {
                name: &names[0],
                dtype: j.dtype,
                shape: &shapes[0],
                bytes: &words,
                drop: &[],
            }];
            if dense.is_some() {
                edits.push(Replacement {
                    name: &names[1],
                    dtype: DType::BF16,
                    shape: &shapes[1],
                    bytes: &scales,
                    drop: &[],
                });
                edits.push(Replacement {
                    name: &names[2],
                    dtype: DType::BF16,
                    shape: &shapes[2],
                    bytes: &biases,
                    drop: &[],
                });
            }
            se::overwrite(&stage, &edits)?;
        }
        publish(err, &stage, dest)?;
        let how = if dense.is_none() {
            "folded onto the shipped scales"
        } else {
            "quantized fresh from the dense base"
        };
        writeln!(
            out,
            "merged {} projections ({how}), r = {}, alpha / r = {}; wrote {}",
            p.jobs.len(),
            p.r,
            p.scale,
            dest.display()
        )?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result
}

/// Refuses a source folder holding anything but regular files (or symlinks
/// to them): only flat folders are copied.
///
/// Upstream: `lora_merge_dir.zig:87  fn checkSource`.
fn check_source(w: &mut dyn io::Write, base: &Path) -> Result<(), Error> {
    for entry in fs::read_dir(base)? {
        let entry = entry?;
        if !sh::is_regular(base, &entry) {
            let name = entry.file_name().to_string_lossy().into_owned();
            return Err(sh::refuse(
                w,
                &name,
                "not a regular file (a subdirectory, special file or dangling symlink)",
            ));
        }
    }
    Ok(())
}

/// Moves `stage` to `dest`: rename replaces an empty folder atomically and
/// fails on a non-empty one.
///
/// Upstream: `lora_merge_dir.zig:97  pub fn publish`.
pub fn publish(w: &mut dyn io::Write, stage: &Path, dest: &Path) -> Result<(), Error> {
    match fs::rename(stage, dest) {
        Ok(()) => Ok(()),
        Err(e) if dir_not_empty(&e) => Err(sh::refuse(
            w,
            &dest.display().to_string(),
            "OUT must be a new or empty folder",
        )),
        Err(e) => Err(Error::Io(e)),
    }
}

fn dir_not_empty(e: &io::Error) -> bool {
    if matches!(
        e.kind(),
        io::ErrorKind::DirectoryNotEmpty | io::ErrorKind::AlreadyExists
    ) {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(e.raw_os_error(), Some(c) if c == libc::ENOTEMPTY || c == libc::EEXIST)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Upstream: `lora_merge_dir.zig:104  fn freeDest`.
fn free_dest(w: &mut dyn io::Write, dest: &Path) -> Result<(), Error> {
    let mut d = match fs::read_dir(dest) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotADirectory => {
            return Err(sh::refuse(
                w,
                &dest.display().to_string(),
                "OUT must be a new or empty folder",
            ));
        }
        Err(e) => return Err(Error::Io(e)),
    };
    match d.next() {
        None => Ok(()),
        Some(Ok(_)) => Err(sh::refuse(
            w,
            &dest.display().to_string(),
            "OUT must be a new or empty folder",
        )),
        Some(Err(e)) => Err(Error::Io(e)),
    }
}

/// A sibling folder of `dest`, created exclusively, where the merge is
/// staged until it has all succeeded.
///
/// Upstream: `lora_merge_dir.zig:116  fn makeStage`.
fn make_stage(dest: &Path) -> Result<PathBuf, Error> {
    let text = dest.to_string_lossy();
    let trimmed = text.trim_end_matches('/');
    let base = Path::new(trimmed);
    if let Some(parent) = base.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..100u32 {
        let path = PathBuf::from(format!("{trimmed}.merging-{stamp}-{attempt}"));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Err(Error::Io(io::Error::from(io::ErrorKind::AlreadyExists)))
}

/// `shard` in `dir` must be a regular file, never a symlink a write would
/// pass through.
///
/// Upstream: `lora_merge_dir.zig:133  fn regularShard`.
fn regular_shard(w: &mut dyn io::Write, dir: &Path, shard: &str) -> Result<(), Error> {
    let meta = fs::symlink_metadata(dir.join(shard))?;
    if !meta.is_file() {
        return Err(sh::refuse(w, shard, "a shard that is not a regular file"));
    }
    Ok(())
}

/// Every file of `base` (symlinks followed) copied byte for byte into
/// `dest`.
///
/// Upstream: `lora_merge_dir.zig:139  fn copyFolder`.
fn copy_folder(base: &Path, dest: &Path) -> Result<(), Error> {
    for entry in fs::read_dir(base)? {
        let entry = entry?;
        if !sh::is_regular(base, &entry) {
            return Err(Error::NotRegular);
        }
        fs::copy(entry.path(), dest.join(entry.file_name()))?;
    }
    Ok(())
}
