//! Mirrored TFQ3 boundary and KR135 regression walks for the pure-host native
//! encoder.
//!
//! Upstream: `zig/src/cli/tfq3_boundary_test.zig:146`, `:169`, `:192` (and
//! `:214` is a labelled allocator-failure-only omission: safe Rust has no
//! fallible per-container allocator seam to induce `error.OutOfMemory` on the
//! packed-word allocation) and `zig/src/cli/tfq3_regression_test.zig:52-504`.
//! `tfq3_regression_test.zig:136` (KR135.5) is a labelled adaptation: the
//! functional eight-tensor conversion is mirrored, while Zig's
//! `DebugAllocator` 12 MiB live-memory cap cannot be asserted in safe Rust;
//! `parse_file` streams only headers, as `tfq3_encode_safetensors.zig:21`
//! does.

use crate::pull_auth::EnvMap;
use crate::tfq3::{Context, Host, RealHost, run_with};
use crate::tfq3_encode_host::{
    self, EncodeOptions, FLAG_DRAFTER, MAGIC_TFPN_U32, PWV3_TABLES_BYTES, TfpnTensorMeta,
    convert_dir, generate_tables,
};
use crate::tfq3_encode_output as stg;
use crate::tfq3_encode_safetensors as st;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tf-tfq3-encode-{tag}-{}-{serial}",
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

fn convert(opt: &EncodeOptions) -> (u8, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = convert_dir(&mut out, &mut err, opt).unwrap();
    (code, String::from_utf8_lossy(&err).into_owned())
}

fn write_raw(dir: &Path, header: &str, data_len: usize) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    let mut data = vec![0u8; 8 + header.len() + data_len];
    data[0..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
    data[8..8 + header.len()].copy_from_slice(header.as_bytes());
    let body = &mut data[8 + header.len()..];
    for i in 0..body.len() / 2 {
        body[i * 2..i * 2 + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    std::fs::write(dir.join("model.safetensors"), data).unwrap();
}

fn write_synthetic_bf16_ckpt(dir: &Path, rows: usize) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(r#"{{"model_type":"llama","hidden_size":{rows}}}"#),
    )
    .unwrap();
    let cols = 256usize;
    let w_bytes = rows * cols * 2;
    let n_bytes = rows * 2;
    let header = format!(
        r#"{{"model.layers.0.mlp.down_proj.weight":{{"dtype":"BF16","shape":[{rows},{cols}],"data_offsets":[0,{w_bytes}]}},"model.norm.weight":{{"dtype":"BF16","shape":[{rows}],"data_offsets":[{w_bytes},{}]}}}}"#,
        w_bytes + n_bytes
    );
    let mut buf = vec![0u8; 8 + header.len() + w_bytes + n_bytes];
    buf[0..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
    buf[8..8 + header.len()].copy_from_slice(header.as_bytes());
    let mut pos = 8 + header.len();
    let mut state: u32 = 42;
    for _ in 0..(rows * cols) {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = (state >> 8) as f32 / 16_777_216.0;
        let g = (unit - 0.5) * 0.1;
        buf[pos..pos + 2].copy_from_slice(&((g.to_bits() >> 16) as u16).to_le_bytes());
        pos += 2;
    }
    for _ in 0..rows {
        buf[pos..pos + 2].copy_from_slice(&((1.0f32.to_bits() >> 16) as u16).to_le_bytes());
        pos += 2;
    }
    std::fs::write(dir.join("model.safetensors"), buf).unwrap();
}

type Env = EnvMap;

#[derive(Default)]
struct Capture {
    converter: Option<String>,
    pulled: Option<String>,
    pull_creates_snapshot: bool,
    pulls: usize,
    spawns: usize,
    argv: Vec<String>,
    cache_root: String,
    snapshots: Vec<PathBuf>,
}

impl Capture {
    fn with_converter(converter: Option<&str>) -> Capture {
        Capture {
            converter: converter.map(str::to_string),
            ..Capture::default()
        }
    }
}

impl Host for Capture {
    fn pull(
        &mut self,
        _env: Option<&EnvMap>,
        cache_override: Option<&str>,
        _out: &mut dyn Write,
        _err: &mut dyn Write,
        spec: &str,
    ) -> i32 {
        self.pulls += 1;
        self.pulled = Some(spec.to_string());
        if self.pull_creates_snapshot {
            let (repo, revision) = match spec.find('@') {
                Some(i) => (&spec[..i], &spec[i + 1..]),
                None => (spec, "0123456789abcdef0123456789abcdef01234567"),
            };
            let slash = repo.find('/').unwrap();
            let dir_name = format!("models--{}--{}", &repo[..slash], &repo[slash + 1..]);
            let root = Path::new(cache_override.unwrap_or(&self.cache_root));
            let snap = root.join(&dir_name).join("snapshots").join(revision);
            let refs = root.join(&dir_name).join("refs");
            std::fs::create_dir_all(&snap).unwrap();
            std::fs::create_dir_all(&refs).unwrap();
            std::fs::write(refs.join("main"), format!("{revision}\n")).unwrap();
            std::fs::write(snap.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
            self.snapshots.push(snap);
        }
        0
    }

    fn find_converter(&mut self, _env: Option<&EnvMap>, explicit: Option<&str>) -> Option<String> {
        if let Some(p) = explicit {
            return if p == "/missing/tfq3" {
                None
            } else {
                Some(p.to_string())
            };
        }
        self.converter.clone()
    }

    fn spawn(&mut self, _env: Option<&EnvMap>, argv: &[String]) -> i32 {
        self.argv = argv.to_vec();
        self.spawns += 1;
        0
    }
}

fn run_capture(root: &Path, env: &Env, cap: &mut Capture, args: &[&str]) -> u8 {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let mut ctx = Context {
        out: &mut out,
        err: &mut err,
        env: Some(env),
        cache_override: Some(root.to_str().unwrap()),
        host: cap,
    };
    run_with(&mut ctx, args).unwrap()
}

fn expect_native_refusal(root: &Path, src: &Path, name: &str, extra: &[&str]) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let out_path = root.join(format!("refused-{n}"));
    let src_s = src.to_string_lossy().into_owned();
    let out_s = out_path.to_string_lossy().into_owned();
    let mut argv: Vec<&str> = vec![&src_s, "--out", &out_s, "--native"];
    argv.extend_from_slice(extra);
    let env = Env::new();
    let mut cap = Capture::with_converter(None);
    let mut out = Vec::new();
    let mut err = Vec::new();
    let mut ctx = Context {
        out: &mut out,
        err: &mut err,
        env: Some(&env),
        cache_override: Some(root.to_str().unwrap()),
        host: &mut cap,
    };
    assert_eq!(run_with(&mut ctx, &argv).unwrap(), 1);
    assert!(
        String::from_utf8_lossy(&err).contains(name),
        "expected {name} in {err:?}"
    );
    assert!(!out_path.exists());
}

fn put_u32(bytes: &mut [u8], off: usize, value: u32) {
    bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], off: usize, value: u64) {
    bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

/// `tfq3_test.zig:100 writeValidDenseShard` as the existing Rust `tfq3_test`.
fn write_valid_dense_shard(dir: &Path) {
    let mut bytes = vec![0u8; 49152];
    put_u32(&mut bytes, 0, 0x4E50_4654);
    put_u32(&mut bytes, 4, 3);
    put_u32(&mut bytes, 8, 1);
    put_u64(&mut bytes, 16, 128);
    put_u64(&mut bytes, 24, 16384);
    put_u64(&mut bytes, 32, 32768);
    put_u64(&mut bytes, 40, 1);
    put_u64(&mut bytes, 48, 2048);
    let m = 128usize;
    bytes[m..m + 7].copy_from_slice(b"lm_head");
    put_u32(&mut bytes, m + 80, 128);
    put_u32(&mut bytes, m + 84, 128);
    put_u32(&mut bytes, m + 88, 4);
    put_u64(&mut bytes, m + 104, 2048);
    std::fs::write(dir.join("nonmoe.tffpw"), bytes).unwrap();
}

// ---- tfq3_boundary_test.zig:146, :169, :192 (and labelled :214 omission) ----

/// Upstream: `tfq3_boundary_test.zig:146  test "tfq3 boundary: direct encoding
/// refuses an empty metadata stem before publishing output"`.
#[test]
fn tfq3_boundary_direct_encoding_refuses_empty_metadata_stem_before_publishing() {
    let tmp = TempDir::new("empty-stem");
    let root = tmp.0.as_path();
    let header = r#"{".weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]}}"#;
    let mut bytes = vec![0u8; 8 + header.len() + 32768];
    bytes[0..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
    bytes[8..8 + header.len()].copy_from_slice(header.as_bytes());
    let src = root.join("model");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("model.safetensors"), bytes).unwrap();
    let out = root.join("out");
    let (code, err) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        head_bits: 4,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);
    assert!(err.contains("EmptyTensorName"), "{err}");
    assert!(!out.exists());
}

/// Upstream: `tfq3_boundary_test.zig:169  test "tfq3 boundary: direct head bits
/// accept only zero four or five"`.
#[test]
fn tfq3_boundary_direct_head_bits_accept_only_zero_four_or_five() {
    let tmp = TempDir::new("head-bits");
    let root = tmp.0.as_path();
    let src = root.join("model");
    write_synthetic_bf16_ckpt(&src, 128);
    for bits in [1u32, 2, 3, 6, u32::MAX] {
        let out = root.join(format!("bad-{bits}"));
        let (code, err) = convert(&EncodeOptions {
            src_dir: src.to_string_lossy().into_owned(),
            out_dir: out.to_string_lossy().into_owned(),
            head_bits: bits,
            ..EncodeOptions::default()
        });
        assert_eq!(code, 1);
        assert!(err.contains("InvalidBits"), "{err}");
        assert!(!out.exists());
    }
    for bits in [0u32, 4, 5] {
        let out = root.join(format!("good-{bits}"));
        let (code, err) = convert(&EncodeOptions {
            src_dir: src.to_string_lossy().into_owned(),
            out_dir: out.to_string_lossy().into_owned(),
            head_bits: bits,
            ..EncodeOptions::default()
        });
        assert_eq!(code, 0, "{err}");
    }
}

/// Upstream: `tfq3_boundary_test.zig:192  test "tfq3 boundary: config stat
/// errors propagate while genuine absence remains optional"`.
#[test]
#[cfg(unix)]
fn tfq3_boundary_config_stat_errors_propagate_while_genuine_absence_remains_optional() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new("config-stat");
    let root = tmp.0.as_path();
    let src = root.join("model");
    write_synthetic_bf16_ckpt(&src, 128);
    let loop_path = src.join("generation_config.json");
    symlink("generation_config.json", &loop_path).unwrap();
    let out = root.join("out");
    let opt = EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        head_bits: 4,
        ..EncodeOptions::default()
    };
    let (code, err) = convert(&opt);
    assert_eq!(code, 1);
    assert!(err.contains("SymLinkLoop"), "{err}");
    assert!(!out.exists());
    std::fs::remove_file(&loop_path).unwrap();
    let (code, err) = convert(&opt);
    assert_eq!(code, 0, "{err}");
    assert!(out.exists());
}

// ---- tfq3_regression_test.zig (KR135.2 .. KR135.16, row signs) ----

/// Upstream: `tfq3_regression_test.zig:52  test "KR135.2: owner/name@rev
/// selects that cached revision before and after pull"`.
#[test]
fn kr135_2_owner_name_rev_selects_that_cached_revision_before_and_after_pull() {
    let tmp = TempDir::new("kr135-2");
    let root = tmp.0.as_path();
    let main_rev = "0123456789abcdef0123456789abcdef01234567";
    let asked_rev = "abcdef0123456789abcdef0123456789abcdef01";
    let pulled_rev = "fedcba9876543210fedcba9876543210fedcba98";
    let repo = root.join("models--Org--Name");
    for rev in [main_rev, asked_rev] {
        let snap = repo.join("snapshots").join(rev);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    }
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), main_rev).unwrap();
    let env = Env::new();
    let mut cap = Capture::with_converter(Some("/fake/bin/tfq3"));
    let spec = format!("Org/Name@{asked_rev}");
    assert_eq!(run_capture(root, &env, &mut cap, &[&spec, "--no-pull"]), 0);
    assert!(cap.pulled.is_none());
    assert!(cap.argv[2].ends_with(asked_rev), "{:?}", cap.argv);

    let mut pulled = Capture {
        converter: Some("/fake/bin/tfq3".into()),
        pull_creates_snapshot: true,
        cache_root: root.to_string_lossy().into_owned(),
        ..Capture::default()
    };
    let pull_spec = format!("Org/Name@{pulled_rev}");
    assert_eq!(run_capture(root, &env, &mut pulled, &[&pull_spec]), 0);
    assert_eq!(pulled.pulled.as_deref(), Some(pull_spec.as_str()));
    assert!(pulled.argv[2].ends_with(pulled_rev), "{:?}", pulled.argv);
}

/// Upstream: `tfq3_regression_test.zig:86  test "KR135.3: native output cannot
/// alias source, reuse stale output, or survive a failed write"`.
#[test]
fn kr135_3_native_output_cannot_alias_source_reuse_stale_output_or_survive_failed_write() {
    let tmp = TempDir::new("kr135-3");
    let root = tmp.0.as_path();
    let src = root.join("src");
    write_synthetic_bf16_ckpt(&src, 128);
    let src_s = src.to_string_lossy().into_owned();
    let (code, _) = convert(&EncodeOptions {
        src_dir: src_s.clone(),
        out_dir: src_s.clone(),
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);

    let occupied = root.join("occupied");
    std::fs::create_dir_all(&occupied).unwrap();
    let stale = occupied.join("stale.tffpw");
    std::fs::write(&stale, b"do not mix").unwrap();
    let (code, _) = convert(&EncodeOptions {
        src_dir: src_s,
        out_dir: occupied.to_string_lossy().into_owned(),
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);
    assert_eq!(std::fs::read(&stale).unwrap(), b"do not mix");

    let malformed = root.join("malformed");
    let header = r#"{"model.norm.weight":{"dtype":3,"shape":[128],"data_offsets":[0,256]}}"#;
    write_raw(&malformed, header, 256);
    let failed_out = root.join("failed-output");
    let (code, _) = convert(&EncodeOptions {
        src_dir: malformed.to_string_lossy().into_owned(),
        out_dir: failed_out.to_string_lossy().into_owned(),
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);
    assert!(!failed_out.exists());
}

/// Upstream: `tfq3_regression_test.zig:113  test "KR135.4: malformed
/// Safetensors shapes and offsets are rejected before output"`.
#[test]
fn kr135_4_malformed_safetensors_shapes_and_offsets_are_rejected_before_output() {
    let tmp = TempDir::new("kr135-4");
    let root = tmp.0.as_path();
    let cases = [
        r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[0,2]}}"#,
        r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[256,0]}}"#,
        r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[-1,256]}}"#,
        r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[128,128]}}"#,
    ];
    for (i, header) in cases.iter().enumerate() {
        let src = root.join(format!("bad-{i}"));
        let out = root.join(format!("out-{i}"));
        write_raw(&src, header, 256);
        let (code, _) = convert(&EncodeOptions {
            src_dir: src.to_string_lossy().into_owned(),
            out_dir: out.to_string_lossy().into_owned(),
            ..EncodeOptions::default()
        });
        assert_eq!(code, 1, "case {i}");
        assert!(!out.exists(), "case {i}");
    }
}

/// Upstream: `tfq3_regression_test.zig:136  test "KR135.5: native encoding
/// streams compressed tensors within a bounded live allocation"`. Labelled
/// adaptation: Zig's 12 MiB `DebugAllocator` cap is not enforceable in safe
/// Rust; the eight-tensor conversion and shard header are mirrored, and
/// `parse_file` reads only the header so the tensor bodies stay on disk.
#[test]
fn kr135_5_native_encoding_converts_many_compressed_tensors_with_streamed_headers() {
    let tmp = TempDir::new("kr135-5");
    let root = tmp.0.as_path();
    let src = root.join("many");
    let out = root.join("out");
    let tensor_bytes = 128 * 8192 * 2;
    let mut header = String::from("{");
    for i in 0..8 {
        if i != 0 {
            header.push(',');
        }
        header.push_str(&format!(
            r#""model.layers.{i}.weight":{{"dtype":"BF16","shape":[128,8192],"data_offsets":[{},{}]}}"#,
            i * tensor_bytes,
            (i + 1) * tensor_bytes
        ));
    }
    header.push('}');
    write_raw(&src, &header, 8 * tensor_bytes);
    let (code, err) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        bits: 4,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 0, "{err}");
    let shard = std::fs::read(out.join("tfq3-00001-of-00001.tffpw")).unwrap();
    assert_eq!(
        u32::from_le_bytes(shard[0..4].try_into().unwrap()),
        MAGIC_TFPN_U32
    );
    assert_eq!(u32::from_le_bytes(shard[8..12].try_into().unwrap()), 8);
}

/// Upstream: `tfq3_regression_test.zig:165  test "KR135.6: unsupported native
/// options fail by name before writing"`.
#[test]
fn kr135_6_unsupported_native_options_fail_by_name_before_writing() {
    let tmp = TempDir::new("kr135-6");
    let root = tmp.0.as_path();
    let src = root.join("src");
    write_synthetic_bf16_ckpt(&src, 128);
    expect_native_refusal(root, &src, "--profile", &["--profile", "3.5b"]);
    expect_native_refusal(root, &src, "--residual", &["--residual", "q8"]);
    expect_native_refusal(root, &src, "--ple-bits", &["--ple-bits", "3"]);
    expect_native_refusal(root, &src, "--trace", &["--trace", "trace.txt"]);
    expect_native_refusal(root, &src, "--nonmoe-model", &["--nonmoe-model", "other"]);
    expect_native_refusal(root, &src, "--skip-existing", &["--skip-existing"]);
    expect_native_refusal(root, &src, "--family", &["--family", "glm"]);
    std::fs::write(src.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
    expect_native_refusal(root, &src, "qwen27", &[]);
}

/// Upstream: `tfq3_regression_test.zig:187  test "KR135.7: inspect rejects
/// corrupt tensor ranges and table values behind valid headers"`.
#[test]
fn kr135_7_inspect_rejects_corrupt_tensor_ranges_and_table_values_behind_valid_headers() {
    let tmp = TempDir::new("kr135-7");
    let dir = tmp.0.join("inspect");
    std::fs::create_dir_all(&dir).unwrap();
    let mut table = vec![0u8; PWV3_TABLES_BYTES];
    put_u32(&mut table, 0, 0x3356_5750);
    put_u32(&mut table, 4, 3);
    std::fs::write(dir.join("pw_v3_tables.bin"), &table).unwrap();
    write_valid_dense_shard(&dir);
    let dense = dir.join("nonmoe.tffpw");
    let mut bad = std::fs::read(&dense).unwrap();
    put_u64(&mut bad, 128 + 96, 2048);
    std::fs::write(&dense, &bad).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_inspect::run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(),
        1
    );

    write_valid_dense_shard(&dir);
    put_u32(&mut table, 8, 0x7fc0_0000);
    std::fs::write(dir.join("pw_v3_tables.bin"), &table).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_inspect::run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(),
        1
    );
}

/// Upstream: `tfq3_regression_test.zig:218  test "KR135.8: distinct tensor
/// names sharing their last 79 bytes cannot collide"`.
#[test]
fn kr135_8_distinct_tensor_names_sharing_their_last_79_bytes_cannot_collide() {
    let tmp = TempDir::new("kr135-8");
    let root = tmp.0.as_path();
    let src = root.join("collision");
    let out = root.join("out");
    let mut suffix = vec![b'z'; 80];
    suffix[73..].copy_from_slice(b".weight");
    let suffix = String::from_utf8(suffix).unwrap();
    let first = format!("model.layers.a.{suffix}");
    let second = format!("model.layers.b.{suffix}");
    let header = format!(
        r#"{{"{first}":{{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]}},"{second}":{{"dtype":"BF16","shape":[128,128],"data_offsets":[32768,65536]}}}}"#
    );
    write_raw(&src, &header, 65536);
    let (code, _) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);
    assert!(!out.exists());
}

/// Upstream: `tfq3_regression_test.zig:239  test "KR135.9: residual tensor
/// names and dtypes are valid JSON strings"`.
#[test]
fn kr135_9_residual_tensor_names_and_dtypes_are_valid_json_strings() {
    let tmp = TempDir::new("kr135-9");
    let root = tmp.0.as_path();
    let src = root.join("json");
    let out = root.join("out");
    let header = r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]},"model.norm.\"quoted\\.weight":{"dtype":"BF16","shape":[128],"data_offsets":[32768,33024]}}"#;
    write_raw(&src, header, 33024);
    let (code, err) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        bits: 4,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 0, "{err}");
    let residual = std::fs::read(out.join("residual.safetensors")).unwrap();
    let hlen = u64::from_le_bytes(residual[0..8].try_into().unwrap()) as usize;
    let parsed: serde_json::Value = serde_json::from_slice(&residual[8..8 + hlen]).unwrap();
    assert!(parsed.get("model.norm.\"quoted\\.weight").is_some());
}

/// Upstream: `tfq3_regression_test.zig:259  test "KR135.10: unaligned native
/// matrices refuse; aligned output passes inspection"`.
#[test]
fn kr135_10_unaligned_native_matrices_refuse_and_aligned_output_passes() {
    let tmp = TempDir::new("kr135-10");
    let root = tmp.0.as_path();
    let src = root.join("padded");
    let out = root.join("out");
    write_synthetic_bf16_ckpt(&src, 192);
    let (code, _) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        bits: 4,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);
    assert!(!out.exists());

    let aligned = root.join("aligned");
    let aligned_out = root.join("aligned-out");
    write_synthetic_bf16_ckpt(&aligned, 128);
    let (code, err) = convert(&EncodeOptions {
        src_dir: aligned.to_string_lossy().into_owned(),
        out_dir: aligned_out.to_string_lossy().into_owned(),
        bits: 4,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 0, "{err}");
    let mut report = Vec::new();
    let mut errs = Vec::new();
    assert_eq!(
        crate::tfq3_cli_inspect::run(&mut report, &mut errs, aligned_out.to_str().unwrap())
            .unwrap(),
        0,
        "{}",
        String::from_utf8_lossy(&errs)
    );
}

/// Upstream: `tfq3_regression_test.zig:279  test "KR135.1 and .11: impossible
/// and huge budgets refuse; an ordinary exact budget succeeds"`.
#[test]
fn kr135_1_and_11_impossible_and_huge_budgets_refuse_and_exact_budget_succeeds() {
    let tmp = TempDir::new("kr135-11");
    let root = tmp.0.as_path();
    let src = root.join("budget");
    write_synthetic_bf16_ckpt(&src, 128);
    let tiny = root.join("tiny");
    let (code, _) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: tiny.to_string_lossy().into_owned(),
        target_gib: 0.000_000_01,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 1);
    assert!(!tiny.exists());
    let out = root.join("fit");
    let (code, err) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: out.to_string_lossy().into_owned(),
        bits: 5,
        target_gib: 0.001,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 0, "{err}");
    let shard = std::fs::read(out.join("tfq3-00001-of-00001.tffpw")).unwrap();
    let meta = TfpnTensorMeta::read(&shard[64..192]).unwrap();
    assert_eq!(meta.b_bits, 5);
}

/// Upstream: `tfq3_regression_test.zig:298  test "KR135.6: drafter
/// quantization follows tensor role, not a global metadata flag"`.
#[test]
fn kr135_6_drafter_quantization_follows_tensor_role_not_a_global_flag() {
    let tmp = TempDir::new("kr135-drafter");
    let root = tmp.0.as_path();
    let src = root.join("drafter");
    let header = r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]},"mtp.drafter.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[32768,65536]},"model.norm.weight":{"dtype":"BF16","shape":[128],"data_offsets":[65536,65792]}}"#;
    write_raw(&src, header, 65792);
    let plain = root.join("plain");
    let (code, err) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: plain.to_string_lossy().into_owned(),
        bits: 4,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 0, "{err}");
    let shard = std::fs::read(plain.join("tfq3-00001-of-00001.tffpw")).unwrap();
    assert_eq!(u32::from_le_bytes(shard[8..12].try_into().unwrap()), 1);
    let residual = std::fs::read(plain.join("residual.safetensors")).unwrap();
    assert!(
        residual
            .windows(b"mtp.drafter.weight".len())
            .any(|w| w == b"mtp.drafter.weight")
    );

    let enabled = root.join("enabled");
    let (code, err) = convert(&EncodeOptions {
        src_dir: src.to_string_lossy().into_owned(),
        out_dir: enabled.to_string_lossy().into_owned(),
        bits: 4,
        quantize_drafter: true,
        ..EncodeOptions::default()
    });
    assert_eq!(code, 0, "{err}");
    let shard = std::fs::read(enabled.join("tfq3-00001-of-00001.tffpw")).unwrap();
    assert_eq!(u32::from_le_bytes(shard[8..12].try_into().unwrap()), 2);
    let ordinary = TfpnTensorMeta::read(&shard[64..192]).unwrap();
    let drafter = TfpnTensorMeta::read(&shard[192..320]).unwrap();
    assert_eq!(ordinary.pad[2] & FLAG_DRAFTER, 0);
    assert_ne!(drafter.pad[2] & FLAG_DRAFTER, 0);
}

struct PathCapture {
    finder: RealHost,
    argv: Vec<String>,
    spawns: usize,
}

impl Host for PathCapture {
    fn pull(
        &mut self,
        _env: Option<&EnvMap>,
        _cache_override: Option<&str>,
        _out: &mut dyn Write,
        _err: &mut dyn Write,
        _spec: &str,
    ) -> i32 {
        1
    }

    fn find_converter(&mut self, env: Option<&EnvMap>, explicit: Option<&str>) -> Option<String> {
        self.finder.find_converter(env, explicit)
    }

    fn spawn(&mut self, _env: Option<&EnvMap>, argv: &[String]) -> i32 {
        self.argv = argv.to_vec();
        self.spawns += 1;
        0
    }
}

/// Upstream: `tfq3_regression_test.zig:326  test "KR135.12: an explicit bare
/// converter uses PATH and never a CWD decoy"`.
#[test]
fn kr135_12_explicit_bare_converter_uses_path_and_never_a_cwd_decoy() {
    let tmp = TempDir::new("kr135-12");
    let root = tmp.0.as_path();
    let src = root.join("src");
    write_synthetic_bf16_ckpt(&src, 128);
    let converter_name = "tfq3-kr135-cwd-must-not-win";
    std::fs::write(converter_name, b"cwd decoy").unwrap();
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let selected = bin.join(converter_name);
    std::fs::write(&selected, b"PATH selection").unwrap();
    let mut env = Env::new();
    env.insert("PATH".into(), bin.to_string_lossy().into_owned());
    let mut host = PathCapture {
        finder: RealHost,
        argv: Vec::new(),
        spawns: 0,
    };
    let out_path = root.join("out");
    let src_s = src.to_string_lossy().into_owned();
    let out_s = out_path.to_string_lossy().into_owned();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let argv = [
        src_s.as_str(),
        "--converter",
        converter_name,
        "--out",
        &out_s,
    ];
    let code = {
        let mut ctx = Context {
            out: &mut out,
            err: &mut err,
            env: Some(&env),
            cache_override: Some(root.to_str().unwrap()),
            host: &mut host,
        };
        run_with(&mut ctx, &argv).unwrap()
    };
    let _ = std::fs::remove_file(converter_name);
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&err));
    assert_eq!(host.spawns, 1);
    assert_eq!(host.argv[0], selected.to_string_lossy());
}

/// Upstream: `tfq3_regression_test.zig:365  test "KR135.13: generic native
/// CLI conversion refuses a layout no engine loads"`.
#[test]
fn kr135_13_generic_native_cli_conversion_refuses_an_unloadable_layout() {
    let tmp = TempDir::new("kr135-13");
    let root = tmp.0.as_path();
    let src = root.join("src");
    let out = root.join("out");
    write_synthetic_bf16_ckpt(&src, 128);
    let env = Env::new();
    let mut cap = Capture::with_converter(None);
    let mut out_w = Vec::new();
    let mut err_w = Vec::new();
    let src_s = src.to_string_lossy().into_owned();
    let out_s = out.to_string_lossy().into_owned();
    let code = {
        let mut ctx = Context {
            out: &mut out_w,
            err: &mut err_w,
            env: Some(&env),
            cache_override: Some(root.to_str().unwrap()),
            host: &mut cap,
        };
        run_with(
            &mut ctx,
            &[&src_s, "--out", &out_s, "--native", "--bits", "4"],
        )
        .unwrap()
    };
    assert_eq!(code, 1);
    assert!(
        String::from_utf8_lossy(&err_w).contains("production loader"),
        "{err_w:?}"
    );
    assert!(!out.exists());
}

/// Upstream: `tfq3_regression_test.zig:384  test "KR135.14: overlapping
/// Safetensors tensors with distinct names are refused"`.
#[test]
fn kr135_14_overlapping_safetensors_tensors_with_distinct_names_are_refused() {
    let tmp = TempDir::new("kr135-14");
    let src = tmp.0.join("src");
    let header = r#"{"a":{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]},"b":{"dtype":"BF16","shape":[128,128],"data_offsets":[1,32769]}}"#;
    write_raw(&src, header, 32769);
    let mut tensors = Vec::new();
    let err = st::parse_file(&src, "model.safetensors", &mut tensors).unwrap_err();
    assert!(matches!(err, st::Error::InvalidSafetensors), "{err}");
}

/// Upstream: `tfq3_regression_test.zig:399  test "KR135.15: staging rejects
/// nested and symlinked source/output containment"`.
#[test]
#[cfg(unix)]
fn kr135_15_staging_rejects_nested_and_symlinked_source_output_containment() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new("kr135-15");
    let root = tmp.0.as_path();
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let nested = src.join("new/output");
    let err = stg::Stage::init(&src, &nested).unwrap_err();
    assert!(matches!(err, stg::Error::SourceOutputAlias), "{err}");
    symlink("src", root.join("link")).unwrap();
    let linked = root.join("link/output");
    let err = stg::Stage::init(&src, &linked).unwrap_err();
    assert!(matches!(err, stg::Error::SourceOutputAlias), "{err}");
    let err = stg::Stage::init(&src, root).unwrap_err();
    assert!(matches!(err, stg::Error::SourceOutputAlias), "{err}");
    let model = root.join("model");
    std::fs::create_dir_all(model.join("sub")).unwrap();
    std::fs::create_dir_all(root.join("links")).unwrap();
    symlink("../model/sub", root.join("links/link")).unwrap();
    let dotdot = root.join("links/link/..");
    let mut cli_err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_output::check(&mut cli_err, &model, &dotdot, true).unwrap(),
        1
    );
    let sibling = root.join("model\\out");
    std::fs::create_dir_all(&sibling).unwrap();
    let mut stage = stg::Stage::init(&model, &sibling).unwrap();
    stage.cleanup();
}

/// Upstream: `tfq3_regression_test.zig:430  test "KR135.16: inspect refuses a
/// missing explicitly named converter"`.
#[test]
fn kr135_16_inspect_refuses_a_missing_explicitly_named_converter() {
    let tmp = TempDir::new("kr135-16");
    let dir = tmp.0.join("inspect");
    std::fs::create_dir_all(&dir).unwrap();
    let mut table = vec![0u8; PWV3_TABLES_BYTES];
    put_u32(&mut table, 0, 0x3356_5750);
    put_u32(&mut table, 4, 3);
    std::fs::write(dir.join("pw_v3_tables.bin"), &table).unwrap();
    write_valid_dense_shard(&dir);
    let env = Env::new();
    let mut cap = Capture::with_converter(None);
    let mut out = Vec::new();
    let mut err = Vec::new();
    let dir_s = dir.to_string_lossy().into_owned();
    let code = {
        let mut ctx = Context {
            out: &mut out,
            err: &mut err,
            env: Some(&env),
            cache_override: None,
            host: &mut cap,
        };
        run_with(
            &mut ctx,
            &["inspect", "--converter", "/missing/tfq3", &dir_s],
        )
        .unwrap()
    };
    assert_eq!(code, 1);
    assert!(String::from_utf8_lossy(&err).contains("/missing/tfq3"));
    assert_eq!(cap.spawns, 0);
    assert!(!String::from_utf8_lossy(&out).contains("OK"));
}

/// Upstream: `tfq3_regression_test.zig:454  test "TFQ3 row signs: encoder
/// writes ABSOLUTE at the shared wire offsets"`.
#[test]
fn tfq3_row_signs_encoder_writes_absolute_at_the_shared_wire_offsets() {
    let table = generate_tables();
    let bytes = table.to_bytes();
    assert_eq!(bytes.len(), PWV3_TABLES_BYTES);
    assert_eq!(
        u32::from_le_bytes(bytes[32..36].try_into().unwrap()),
        0x3153_5254
    );
    assert_eq!(u32::from_le_bytes(bytes[36..40].try_into().unwrap()), 1);
}

/// Upstream: `tfq3_regression_test.zig:463  test "TFQ3 row signs: generic
/// inspect reports declaration without rejecting unmarked large records"`.
#[test]
fn tfq3_row_signs_generic_inspect_reports_declaration_without_rejecting_unmarked_large_records() {
    let tmp = TempDir::new("row-signs");
    let dir = &tmp.0;
    let mut tbl = generate_tables().to_bytes();
    for b in &mut tbl[32..40] {
        *b = 0;
    }
    std::fs::write(dir.join("pw_v3_tables.bin"), &tbl).unwrap();
    let rows = 8320usize;
    let words = rows * 128 / 8;
    let raw_len = 32768 + words * 4;
    let len = raw_len.div_ceil(16384) * 16384;
    let mut bytes = vec![0u8; len];
    put_u32(&mut bytes, 0, 0x4E50_4654);
    put_u32(&mut bytes, 4, 3);
    put_u32(&mut bytes, 8, 1);
    put_u64(&mut bytes, 16, 128);
    put_u64(&mut bytes, 24, 16384);
    put_u64(&mut bytes, 32, 32768);
    put_u64(&mut bytes, 40, (rows / 128) as u64);
    put_u64(&mut bytes, 48, words as u64);
    let m = 128usize;
    bytes[m..m + 7].copy_from_slice(b"lm_head");
    put_u32(&mut bytes, m + 80, rows as u32);
    put_u32(&mut bytes, m + 84, 128);
    put_u32(&mut bytes, m + 88, 4);
    put_u64(&mut bytes, m + 104, words as u64);
    std::fs::write(dir.join("nonmoe.tffpw"), &bytes).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_inspect::run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(),
        0,
        "{}",
        String::from_utf8_lossy(&err)
    );
    assert!(String::from_utf8_lossy(&out).contains("row_signs=unmarked"));
    assert!(err.is_empty());
    put_u32(&mut tbl, 32, 0x3153_5254);
    put_u32(&mut tbl, 36, 1);
    std::fs::write(dir.join("pw_v3_tables.bin"), &tbl).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        crate::tfq3_cli_inspect::run(&mut out, &mut err, dir.to_str().unwrap()).unwrap(),
        0,
        "{}",
        String::from_utf8_lossy(&err)
    );
    assert!(String::from_utf8_lossy(&out).contains("row_signs=absolute"));
}

// ---- Port-added encoder/header checks beyond upstream's host walks ----

/// Port-added: table layout offsets, finite floats/halves and the absolute row
/// sign declaration, matching the shared validator and `tfq3_encode.zig:73-78`.
#[test]
fn port_added_generated_tables_validate_and_match_the_wire_layout() {
    let table = generate_tables();
    let bytes = table.to_bytes();
    assert_eq!(bytes.len(), 16384);
    assert_eq!(
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        tfq3_encode_host::MAGIC_PWV3_U32
    );
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    assert!(crate::tfq3_validate::tables(&bytes).is_ok());
    assert_eq!(
        tensorfold_core::tfq3_row_signs::from_tables(&bytes),
        Ok(tensorfold_core::tfq3_row_signs::Encoding::Absolute)
    );
    // lut3 channel c starts at index c and strides four; all four channels agree
    // on the packed (x, y) centroid pair of cell i.
    for c in 0..4 {
        for i in 0..64 {
            assert_eq!(table.lut3[i * 4 + c], table.lut3[i * 4]);
        }
    }
    // c64 identity entry: half 1.0, 1.0, 0, 0.
    assert_eq!(table.c64_4[0], [0x3c00, 0x3c00, 0, 0]);
    assert_eq!(table.c64_3[63], [0x3c00, 0x3c00, 0, 0]);
}

/// Port-added: FWHT-128 is its own inverse up to the 128 normalization and the
/// encoder refuses non-multiple-of-128 shapes and unsupported widths safely.
#[test]
fn port_added_fwht_round_trip_and_safe_encode_refusals() {
    let mut v = [0.0f32; 128];
    for (i, slot) in v.iter_mut().enumerate() {
        *slot = (i as f32 * 0.03125) - 2.0;
    }
    let original = v;
    tfq3_encode_host::fwht128(&mut v);
    // A normalized Walsh-Hadamard is symmetric orthogonal: H(H(v)) = v.
    tfq3_encode_host::fwht128(&mut v);
    for (a, b) in v.iter().zip(original.iter()) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
    let table = generate_tables();
    let mut bad = [0.0f32; 128];
    bad[0] = 1.0;
    assert!(matches!(
        tfq3_encode_host::encode_matrix(&table, &bad, 128, 128, 4),
        Err(tfq3_encode_host::Error::InvalidMatrixShape)
    ));
    assert!(matches!(
        tfq3_encode_host::encode_matrix(&table, &[], 128, 128, 6),
        Err(tfq3_encode_host::Error::InvalidBits)
    ));
}

/// Port-added: encoded matrix sizes and finiteness across all three widths,
/// plus header/record round-trips with `tfq3_format`'s wire records.
#[test]
fn port_added_encode_matrix_counts_match_shard_layout_and_records_round_trip() {
    let table = generate_tables();
    let mut weights = vec![0.0f32; 128 * 256];
    for (i, w) in weights.iter_mut().enumerate() {
        *w = ((i % 37) as f32 - 18.0) * 0.01;
    }
    for bits in [3u32, 4, 5] {
        let enc = tfq3_encode_host::encode_matrix(&table, &weights, 128, 256, bits).unwrap();
        let n = crate::tfq3_encode_output::matrix_counts(128, 256, bits).unwrap();
        assert_eq!(enc.scales.len() as u64, n.halfs);
        assert_eq!(enc.words.len() as u64, n.words);
        assert!(enc.snr_db.is_finite());
        assert!(enc.snr_db > 0.0, "bits {bits} snr {}", enc.snr_db);
    }
    let h = tfq3_encode_host::TfpnHeader {
        magic: MAGIC_TFPN_U32,
        version: 3,
        num_tensors: 2,
        pad0: 0,
        off_meta: 64,
        off_scales: 16384,
        off_weights: 32768,
        total_scale_halfs: 2,
        total_weight_words: 4096,
        pad1: 0,
    };
    let hb = h.to_bytes();
    assert_eq!(hb.len(), 64);
    assert_eq!(tfq3_encode_host::TfpnHeader::read(&hb), Some(h));
    assert_eq!(
        tensorfold_core::tfq3_format::NonMoeHeader::read(&hb).map(|x| x.num_tensors),
        Some(2)
    );
    let m = TfpnTensorMeta {
        name: [0u8; 80],
        r: 128,
        c: 256,
        b_bits: 4,
        sc_off: 1,
        word_off: 2,
        word_count: 3,
        snr_db: 12.5,
        pad: [128, 256, 7],
    };
    let mb = m.to_bytes();
    assert_eq!(mb.len(), 128);
    assert_eq!(TfpnTensorMeta::read(&mb), Some(m));
}
