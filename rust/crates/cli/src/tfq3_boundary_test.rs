//! Host-side TFQ3 boundary regressions: native shard identity, cached revision
//! selection and output containment, without a network or GPU.
//!
//! Port of the pure-host walks in `zig/src/cli/tfq3_boundary_test.zig` (223
//! lines): `:27`, `:120` and `:399` are mirrored; `:102` (`default_out_dir`
//! dot components) is a labelled adaptation omitted because the Rust helper is
//! lexical rather than canonicalizing the source; `:146`, `:169`, `:192` and
//! `:214` exercise the unported native encoder (`tfq3_encode.zig`) or its
//! allocator-failure seam and remain documented gaps.

use super::*;
use crate::tfq3_validate as validate;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tf-tfq3-boundary-{tag}-{}-{serial}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn put_u32(bytes: &mut [u8], off: usize, value: u32) {
    bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], off: usize, value: u64) {
    bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn align16k(x: u64) -> u64 {
    x.div_ceil(16384) * 16384
}

/// The Flash Next mtp_00 layer header and all-zero-bits-4 expert table, as
/// `tfq3_boundary_test.zig:27` builds it.
fn write_mtp_shard(path: &Path) -> u64 {
    use tensorfold_flashnext::tfq3_check as check;
    let hidden = u64::from(check::HIDDEN_SIZE);
    let inter = u64::from(check::MOE_INTER);
    let experts = u64::from(check::NUM_EXPERTS);
    let words = check::mat_words(hidden as usize, inter as usize, 4).unwrap() as u64;
    let halfs = check::mat_scales(hidden as usize, inter as usize) as u64;
    let off_meta = 16384u64;
    let off_scales = align16k(off_meta + experts * 64);
    let off_weights = align16k(off_scales + halfs * 2);
    let size = align16k(off_weights + words * 4);
    let mut head = [0u8; 144];
    put_u32(&mut head, 0, 0x5750_4654);
    put_u32(&mut head, 4, 3);
    put_u32(&mut head, 8, 42);
    put_u32(&mut head, 12, check::NUM_EXPERTS);
    put_u32(&mut head, 16, 3 * check::NUM_EXPERTS);
    put_u32(&mut head, 20, check::HIDDEN_SIZE);
    put_u32(&mut head, 24, check::MOE_INTER);
    put_u64(&mut head, 40, words);
    put_u64(&mut head, 48, halfs);
    put_u64(&mut head, 56, off_meta);
    put_u64(&mut head, 64, off_scales);
    put_u64(&mut head, 72, off_weights);
    let mut meta = vec![0u8; (experts as usize) * 64];
    for e in 0..experts as usize {
        put_u32(&mut meta, e * 64, 4);
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.set_len(size).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file.write_all(&head).unwrap();
    file.seek(SeekFrom::Start(off_meta)).unwrap();
    file.write_all(&meta).unwrap();
    size
}

/// Upstream: `tfq3_boundary_test.zig:27  test "tfq3 boundary: native inspection
/// accepts only the Flash Next mtp_00 shard identity"`.
#[test]
fn tfq3_boundary_native_inspection_accepts_only_the_flash_next_mtp_00_shard_identity() {
    let tmp = TempDir::new("mtp-identity");
    let root = tmp.0.as_path();
    let path = root.join("mtp_00.tffpw");
    let size = write_mtp_shard(&path);
    let got = validate::shard(&path, size).expect("the mtp_00 shard");
    assert_eq!(got.experts, 512);
    assert_eq!(got.layer, 42);
    let ordinary = root.join("layer_42.tffpw");
    std::fs::rename(&path, &ordinary).unwrap();
    validate::shard(&ordinary, size).expect("the ordinary layer shard");
    for name in [
        "mtp_01.tffpw",
        "mtp_0.tffpw",
        "layer_41.tffpw",
        "layer_.tffpw",
    ] {
        let wrong = root.join(name);
        std::fs::rename(&ordinary, &wrong).unwrap();
        let err = validate::shard(&wrong, size).expect_err("wrong shard identity");
        assert_eq!(err.to_string(), "Tfq3Layer", "{name}");
        std::fs::rename(&wrong, &ordinary).unwrap();
    }
    std::fs::rename(&ordinary, &path).unwrap();
    // A Flash Next geometry name that is not mtp_00 and whose header is now
    // the GLM expert geometry refuses the missing layer_NN identity.
    let mut head = std::fs::read(&path).unwrap();
    put_u32(&mut head, 20, 4096);
    put_u32(&mut head, 24, 2048);
    {
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&head[..144]).unwrap();
    }
    let err = validate::shard(&path, size).expect_err("mtp_00 only carries Flash Next geometry");
    assert_eq!(err.to_string(), "Tfq3Layer");
}

struct Capture {
    argv: Vec<String>,
    spawns: usize,
    pulls: usize,
}

impl crate::tfq3::Host for Capture {
    fn pull(
        &mut self,
        _env: Option<&EnvMap>,
        _cache_override: Option<&str>,
        _out: &mut dyn Write,
        _err: &mut dyn Write,
        _spec: &str,
    ) -> i32 {
        self.pulls += 1;
        0
    }

    fn find_converter(&mut self, _env: Option<&EnvMap>, _explicit: Option<&str>) -> Option<String> {
        Some("/fake/bin/tfq3".to_string())
    }

    fn spawn(&mut self, _env: Option<&EnvMap>, argv: &[String]) -> i32 {
        self.argv = argv.to_vec();
        self.spawns += 1;
        0
    }
}

fn run_capture(root: &Path, cap: &mut Capture, args: &[&str]) -> u8 {
    let env: EnvMap = EnvMap::new();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let mut ctx = Context {
        out: &mut out,
        err: &mut err,
        env: Some(&env),
        cache_override: Some(root.to_str().unwrap()),
        host: cap,
    };
    run_with(&mut ctx, args).unwrap()
}

/// Upstream: `tfq3_boundary_test.zig:120  test "tfq3 boundary: omitted revision
/// uses the newest valid cached snapshot while explicit main stays strict"`.
#[test]
fn tfq3_boundary_omitted_revision_uses_the_newest_valid_cached_snapshot_while_explicit_main_stays_strict()
 {
    let tmp = TempDir::new("revision");
    let root = tmp.0.as_path();
    let sha = "abcdef0123456789abcdef0123456789abcdef01";
    let snap = root.join("models--Org--Model/snapshots").join(sha);
    std::fs::create_dir_all(&snap).unwrap();
    std::fs::write(
        snap.join("config.json"),
        r#"{"model_type":"generic_model"}"#,
    )
    .unwrap();
    let mut cap = Capture {
        argv: Vec::new(),
        spawns: 0,
        pulls: 0,
    };
    assert_eq!(run_capture(root, &mut cap, &["Org/Model", "--no-pull"]), 0);
    assert_eq!(cap.argv[2], snap.to_string_lossy());
    assert_eq!(cap.pulls, 0);
    let mut cap = Capture {
        argv: Vec::new(),
        spawns: 0,
        pulls: 0,
    };
    assert_eq!(
        run_capture(root, &mut cap, &["Org/Model@main", "--no-pull"]),
        1
    );
    assert_eq!(cap.spawns, 0);
}

/// Upstream: `tfq3_boundary_test.zig:399  test "KR135.15: staging rejects
/// nested and symlinked source/output containment"`. Labelled adaptation: the
/// containment half is asserted through the production CLI guard
/// (`tfq3_cli_output::check`); the temp-directory publication half
/// (`tfq3_encode_output::Stage`) lives in the lib-only module and is not
/// reproduced here.
#[test]
#[cfg(unix)]
fn tfq3_boundary_staging_rejects_nested_and_symlinked_source_output_containment() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new("containment");
    let root = tmp.0.as_path();
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let nested = src.join("new/output");
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_output::check(&mut err, &src, &nested, true).unwrap(),
        1
    );
    symlink("src", root.join("link")).unwrap();
    let linked = root.join("link/output");
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_output::check(&mut err, &src, &linked, true).unwrap(),
        1
    );
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_output::check(&mut err, &src, root, true).unwrap(),
        1
    );
    let model = root.join("model");
    std::fs::create_dir_all(model.join("sub")).unwrap();
    std::fs::create_dir_all(root.join("links")).unwrap();
    symlink("../model/sub", root.join("links/link")).unwrap();
    let dotdot = root.join("links/link/..");
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_output::check(&mut err, &model, &dotdot, true).unwrap(),
        1
    );
    // A sibling whose name merely starts like the source is not contained.
    let sibling = root.join("model\\out");
    std::fs::create_dir_all(&sibling).unwrap();
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_output::check(&mut err, &model, &sibling, true).unwrap(),
        0
    );
}
