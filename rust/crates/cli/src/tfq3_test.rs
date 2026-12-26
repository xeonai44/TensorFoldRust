//! Host tests for `tensorfold tfq3`: CLI parsing, pull/routing, generic
//! models, and native inspection.
//!
//! Upstream: `zig/src/cli/tfq3_test.zig` (421 lines).

use super::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tf-tfq3-{tag}-{}-{serial}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Capture {
    pulled: Option<String>,
    pull_code: i32,
    pull_creates_snapshot: bool,
    pulls: usize,
    cache_root: String,
    converter: Option<String>,
    argv: Vec<String>,
    spawns: usize,
    spawn_env: Option<HashMap<String, String>>,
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
        if self.pull_creates_snapshot && self.pull_code == 0 {
            let (repo, revision) = match spec.find('@') {
                Some(i) => (&spec[..i], &spec[i + 1..]),
                None => (spec, SHA),
            };
            let slash = repo.find('/').unwrap();
            let dir_name = format!("models--{}--{}", &repo[..slash], &repo[slash + 1..]);
            let root = Path::new(cache_override.unwrap_or(&self.cache_root));
            let snap = root.join(&dir_name).join("snapshots").join(revision);
            let refs = root.join(&dir_name).join("refs");
            std::fs::create_dir_all(&snap).unwrap();
            std::fs::create_dir_all(&refs).unwrap();
            std::fs::write(refs.join("main"), format!("{SHA}\n")).unwrap();
            std::fs::write(snap.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        }
        self.pull_code
    }

    fn find_converter(
        &mut self,
        _env: Option<&EnvMap>,
        explicit: Option<&str>,
    ) -> Option<String> {
        if let Some(p) = explicit {
            return if p == "/missing/tfq3" {
                None
            } else {
                Some(p.to_string())
            };
        }
        self.converter.clone()
    }

    fn spawn(&mut self, env: Option<&EnvMap>, argv: &[String]) -> i32 {
        self.argv = argv.to_vec();
        self.spawn_env = env.cloned();
        self.spawns += 1;
        0
    }
}

fn run_capture(
    out: &mut Vec<u8>,
    err: &mut Vec<u8>,
    env: &HashMap<String, String>,
    cache_root: &str,
    host: &mut Capture,
    args: &[&str],
) -> u8 {
    let mut ctx = Context {
        out,
        err,
        env: Some(env),
        cache_override: Some(cache_root),
        host,
    };
    run_with(&mut ctx, args).unwrap()
}

fn write_valid_dense_shard(dir: &Path) {
    let mut bytes = vec![0u8; 49152];
    bytes[0..4].copy_from_slice(&0x4E50_4654u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[16..24].copy_from_slice(&128u64.to_le_bytes());
    bytes[24..32].copy_from_slice(&16384u64.to_le_bytes());
    bytes[32..40].copy_from_slice(&32768u64.to_le_bytes());
    bytes[40..48].copy_from_slice(&1u64.to_le_bytes());
    bytes[48..56].copy_from_slice(&2048u64.to_le_bytes());
    let m = 128usize;
    bytes[m..m + 7].copy_from_slice(b"lm_head");
    bytes[m + 80..m + 84].copy_from_slice(&128u32.to_le_bytes());
    bytes[m + 84..m + 88].copy_from_slice(&128u32.to_le_bytes());
    bytes[m + 88..m + 92].copy_from_slice(&4u32.to_le_bytes());
    bytes[m + 104..m + 112].copy_from_slice(&2048u64.to_le_bytes());
    std::fs::write(dir.join("nonmoe.tffpw"), &bytes).unwrap();
}

fn write_valid_layer_shard(dir: &Path) {
    let mut bytes = vec![0u8; 32768 + 3 * 1048576 * 4];
    bytes[0..4].copy_from_slice(&0x5750_4654u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&3u32.to_le_bytes());
    bytes[12..16].copy_from_slice(&1u32.to_le_bytes());
    bytes[16..20].copy_from_slice(&3u32.to_le_bytes());
    bytes[20..24].copy_from_slice(&4096u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&2048u32.to_le_bytes());
    bytes[40..48].copy_from_slice(&(3u64 * 1048576).to_le_bytes());
    bytes[48..56].copy_from_slice(&(3u64 * 512).to_le_bytes());
    bytes[56..64].copy_from_slice(&160u64.to_le_bytes());
    bytes[64..72].copy_from_slice(&16384u64.to_le_bytes());
    bytes[72..80].copy_from_slice(&32768u64.to_le_bytes());
    let m = 160usize;
    bytes[m..m + 4].copy_from_slice(&4u32.to_le_bytes());
    bytes[m + 16..m + 24].copy_from_slice(&1048576u64.to_le_bytes());
    bytes[m + 24..m + 32].copy_from_slice(&(2u64 * 1048576).to_le_bytes());
    bytes[m + 36..m + 40].copy_from_slice(&512u32.to_le_bytes());
    bytes[m + 40..m + 44].copy_from_slice(&1024u32.to_le_bytes());
    std::fs::write(dir.join("layer_03.tffpw"), &bytes).unwrap();
}

/// Upstream: `tfq3_test.zig:185  test "parseArgs accepts generic/native/budget flags and rejects invalid inputs"`.
#[test]
fn parse_args_accepts_generic_native_budget_flags_and_rejects_invalid_inputs() {
    let a = parse_args(&["Qwen/Qwen3.8-27B"]).unwrap();
    assert_eq!(a.mode, Mode::Convert);
    assert_eq!(a.model, "Qwen/Qwen3.8-27B");
    assert_eq!(a.profile, "4b");

    let b = parse_args(&[
        "convert",
        "/m/q27",
        "--out",
        "/o/q27",
        "--profile",
        "3.5b",
        "--residual",
        "q8",
        "--head-bits",
        "5",
        "--skip-existing",
    ])
    .unwrap();
    assert_eq!(b.model, "/m/q27");
    assert_eq!(b.out_dir.as_deref(), Some("/o/q27"));
    assert_eq!(b.profile, "3.5b");
    assert_eq!(b.residual, Residual::Q8);
    assert_eq!(b.head_bits, "5");
    assert!(b.skip_existing);

    let g = parse_args(&[
        "/m/llama",
        "--bits",
        "3",
        "--target-gib",
        "4.5",
        "--fit",
        "auto",
        "--quantize-vision",
        "--quantize-drafter",
        "--quantize-embed",
        "--native",
    ])
    .unwrap();
    assert_eq!(g.bits.as_deref(), Some("3"));
    assert_eq!(g.target_gib.as_deref(), Some("4.5"));
    assert_eq!(g.fit.as_deref(), Some("auto"));
    assert!(
        g.quantize_vision && g.quantize_drafter && g.quantize_embed && g.native
    );
    assert!(g.wants_generic());

    let ins = parse_args(&["inspect", "-v", "/o/q27"]).unwrap();
    assert_eq!(ins.mode, Mode::Inspect);
    assert!(ins.verbose);
    assert_eq!(ins.model, "/o/q27");

    assert_eq!(parse_args(&["doctor"]).unwrap().mode, Mode::Doctor);
    assert_eq!(parse_args(&["--help"]).unwrap().mode, Mode::Help);
    assert!(parse_args(&[]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--profile", "9b"]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--bits", "2"]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--target-gib", "-1"]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--target-gib", "1e30"]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--fit", "1e30"]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--fit", "bad"]).is_none());
    assert!(parse_args(&["Qwen/Qwen3.8-27B", "--bogus"]).is_none());
    assert!(parse_args(&["inspect"]).is_none());
}

/// Upstream: `tfq3_test.zig:224  test "tfq3 pulls an uncached repo id, detects qwen27, and spawns converter with exact args"`.
#[test]
fn tfq3_pulls_an_uncached_repo_id_detects_qwen27_and_spawns_converter_with_exact_args() {
    let tmp = TempDir::new("pull");
    let cache_root = tmp.0.join("hub").to_string_lossy().into_owned();
    let env: HashMap<String, String> = HashMap::new();
    let mut cap = Capture {
        pull_creates_snapshot: true,
        cache_root: cache_root.clone(),
        ..Capture::with_converter(Some("/fake/bin/tfq3"))
    };
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_capture(
        &mut out,
        &mut err,
        &env,
        &cache_root,
        &mut cap,
        &["Qwen/Qwen3.8-27B"],
    );
    assert_eq!(code, 0);
    assert_eq!(cap.pulled.as_deref(), Some("Qwen/Qwen3.8-27B"));
    assert_eq!(cap.spawns, 1);
    assert_eq!(cap.argv[0], "/fake/bin/tfq3");
    assert_eq!(cap.argv[1], "convert");
    assert!(cap.argv[2].ends_with(SHA));
    assert_eq!(cap.argv[3], "--out");
    assert_eq!(cap.argv[4], "./Qwen3.8-27B-TFQ3");
    assert_eq!(cap.argv[6], "--family");
    assert_eq!(cap.argv[7], "qwen27");
    assert_eq!(cap.argv[10], "--residual");
    assert_eq!(cap.argv[11], "bf16");
}

/// Upstream: `tfq3_test.zig:255  test "tfq3 guaranteed native refusal does not pull or mutate an uncached repo"`.
#[test]
fn tfq3_guaranteed_native_refusal_does_not_pull_or_mutate_an_uncached_repo() {
    let tmp = TempDir::new("native-refuse");
    let cache_root = tmp.0.join("hub").to_string_lossy().into_owned();
    let env: HashMap<String, String> = HashMap::new();
    let mut cap = Capture {
        pull_creates_snapshot: true,
        cache_root: cache_root.clone(),
        ..Capture::with_converter(Some("/fake/bin/tfq3"))
    };
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_capture(
        &mut out,
        &mut err,
        &env,
        &cache_root,
        &mut cap,
        &["Owner/Uncached", "--native"],
    );
    assert_eq!(code, 1);
    assert_eq!(cap.pulls, 0);
    assert!(cap.pulled.is_none());
    assert_eq!(cap.spawns, 0);
    assert!(String::from_utf8_lossy(&err).contains("production loader"));
    assert!(!Path::new(&cache_root).exists());
}

/// Upstream: `tfq3_test.zig:283  test "tfq3 uncached dry-run keeps its pull plan without pulling"`.
#[test]
fn tfq3_uncached_dry_run_keeps_its_pull_plan_without_pulling() {
    let tmp = TempDir::new("dry-run");
    let cache_root = tmp.0.join("hub").to_string_lossy().into_owned();
    let env: HashMap<String, String> = HashMap::new();
    let mut cap = Capture {
        converter: None,
        pull_creates_snapshot: true,
        cache_root: cache_root.clone(),
        ..Capture::default()
    };
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_capture(
        &mut out,
        &mut err,
        &env,
        &cache_root,
        &mut cap,
        &["Owner/Uncached", "--dry-run"],
    );
    assert_eq!(code, 0);
    assert_eq!(cap.pulls, 0);
    assert_eq!(cap.spawns, 0);
    let text = String::from_utf8(out).unwrap();
    for line in [
        "[dry-run] pull Owner/Uncached",
        "source:    <pull:Owner/Uncached>",
        "family:    auto (model_type=unknown)",
        "converter: native (refused: no production loader)",
        "[dry-run] tfq3 convert <pull:Owner/Uncached>",
    ] {
        assert!(text.contains(line), "missing {line:?} in:\n{text}");
    }
    assert!(!Path::new(&cache_root).exists());
}

/// Upstream: `tfq3_test.zig:310  test "tfq3 routes unknown model_type to generic, fails closed on missing explicit converter, and supports doctor fallback"`.
#[test]
fn tfq3_routes_unknown_model_type_to_generic_fails_closed_on_missing_explicit_converter_and_supports_doctor_fallback() {
    let tmp = TempDir::new("routes");
    let root = tmp.0.clone();
    let cache_root = root.to_string_lossy().into_owned();
    let llama_dir = root.join("llama");
    let q27_dir = root.join("qwen27-q8");
    std::fs::create_dir_all(&llama_dir).unwrap();
    std::fs::create_dir_all(&q27_dir).unwrap();
    std::fs::write(
        llama_dir.join("config.json"),
        r#"{"model_type":"llama"}"#,
    )
    .unwrap();
    std::fs::write(
        q27_dir.join("config.json"),
        r#"{"model_type":"qwen3_5","quantization":{"bits":8,"group_size":64}}"#,
    )
    .unwrap();
    let env: HashMap<String, String> = HashMap::new();

    let mut cap1 = Capture::with_converter(Some("/fake/bin/tfq3"));
    let mut out1 = Vec::new();
    let mut err1 = Vec::new();
    let code = run_capture(
        &mut out1,
        &mut err1,
        &env,
        &cache_root,
        &mut cap1,
        &[
            llama_dir.to_str().unwrap(),
            "--target-gib",
            "5.0",
            "--quantize-embed",
        ],
    );
    assert_eq!(code, 0);
    assert_eq!(cap1.spawns, 1);
    assert_eq!(cap1.argv[7], "generic");

    // Explicit missing --converter must fail closed with exit 1.
    let mut cap2 = Capture::with_converter(None);
    let mut out2 = Vec::new();
    let mut err2 = Vec::new();
    let code = run_capture(
        &mut out2,
        &mut err2,
        &env,
        &cache_root,
        &mut cap2,
        &[q27_dir.to_str().unwrap(), "--converter", "/missing/tfq3"],
    );
    assert_eq!(code, 1);
    assert!(String::from_utf8_lossy(&err2).contains("/missing/tfq3"));

    // Dry-run with missing auto converter reports native fallback and detects q8 residual.
    let mut out3 = Vec::new();
    let mut err3 = Vec::new();
    let code = run_capture(
        &mut out3,
        &mut err3,
        &env,
        &cache_root,
        &mut cap2,
        &[q27_dir.to_str().unwrap(), "--dry-run"],
    );
    assert_eq!(code, 0);
    let text = String::from_utf8(out3).unwrap();
    assert!(text.contains("--residual q8"), "{text}");
    assert!(text.contains("native (refused: no production loader)"), "{text}");

    // Doctor without external tfq3 must not advertise an unloadable native layout.
    let mut out4 = Vec::new();
    let mut err4 = Vec::new();
    let code = run_capture(
        &mut out4,
        &mut err4,
        &env,
        &cache_root,
        &mut cap2,
        &["doctor"],
    );
    assert_eq!(code, 0);
    let text = String::from_utf8(out4).unwrap();
    assert!(text.contains("native Zig TFQ3 encoder: unavailable"));
    assert!(!text.contains("main/install.sh"));
    assert!(!text.contains("| bash"));
    assert!(text.contains("TFQ#installation"));
}

/// Upstream: `tfq3_test.zig:372  test "tfq3 generic native fallback refuses before creating unloadable output"`.
#[test]
fn tfq3_generic_native_fallback_refuses_before_creating_unloadable_output() {
    let tmp = TempDir::new("generic-native");
    let root = tmp.0.clone();
    let cache_root = root.to_string_lossy().into_owned();
    let src_dir = root.join("mini_bf16");
    let out_dir = root.join("mini_tfq3");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(
        src_dir.join("config.json"),
        r#"{"model_type":"llama","hidden_size":128}"#,
    )
    .unwrap();
    let env: HashMap<String, String> = HashMap::new();
    let mut cap = Capture::with_converter(None);
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_capture(
        &mut out,
        &mut err,
        &env,
        &cache_root,
        &mut cap,
        &[
            src_dir.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--bits",
            "4",
        ],
    );
    assert_eq!(code, 1);
    assert_eq!(cap.spawns, 0);
    assert!(String::from_utf8_lossy(&err).contains("production loader"));
    assert!(!out_dir.exists());
}

/// Upstream: `tfq3_test.zig:391  test "tfq3 native inspect validates complete PWV3 + TFPN/TFPW shards and rejects corruption"`.
#[test]
fn tfq3_native_inspect_validates_complete_pwv3_tfpn_tfpw_shards_and_rejects_corruption() {
    let tmp = TempDir::new("inspect");
    let root = tmp.0.clone();
    let cache_root = root.to_string_lossy().into_owned();
    let dir = root.join("ckpt");
    std::fs::create_dir_all(&dir).unwrap();
    let mut tbl = vec![0u8; 16384];
    tbl[0..4].copy_from_slice(&0x3356_5750u32.to_le_bytes());
    tbl[4..8].copy_from_slice(&3u32.to_le_bytes());
    std::fs::write(dir.join("pw_v3_tables.bin"), &tbl).unwrap();
    write_valid_dense_shard(&dir);
    write_valid_layer_shard(&dir);
    let env: HashMap<String, String> = HashMap::new();
    let mut cap = Capture::with_converter(None);
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_capture(
        &mut out,
        &mut err,
        &env,
        &cache_root,
        &mut cap,
        &["inspect", dir.to_str().unwrap()],
    );
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&err));
    let text = String::from_utf8(out.clone()).unwrap();
    assert!(text.contains("TFPN v3 | 1 tensors"), "{text}");
    assert!(text.contains("TFPW v3 | L03 | 1 experts"), "{text}");

    let dense_path = dir.join("nonmoe.tffpw");
    let mut bad = std::fs::read(&dense_path).unwrap();
    bad[128 + 96..128 + 104].copy_from_slice(&2048u64.to_le_bytes());
    std::fs::write(&dense_path, &bad[..100]).unwrap();
    let mut out_bad = Vec::new();
    let mut err_bad = Vec::new();
    let code = run_capture(
        &mut out_bad,
        &mut err_bad,
        &env,
        &cache_root,
        &mut cap,
        &["inspect", dir.to_str().unwrap()],
    );
    assert_eq!(code, 1);
    assert!(
        String::from_utf8_lossy(&err_bad).contains("not 16 KiB-aligned"),
        "{}",
        String::from_utf8_lossy(&err_bad)
    );
}

/// Upstream: `tfq3_test.zig:440  test "tfq3 routes flashnext and glm families and enforces --no-pull"`.
#[test]
fn tfq3_routes_flashnext_and_glm_families_and_enforces_no_pull() {
    let tmp = TempDir::new("families");
    let root = tmp.0.clone();
    let cache_root = root.to_string_lossy().into_owned();
    let fn_dir = root.join("flashnext");
    let glm_dir = root.join("glm");
    std::fs::create_dir_all(&fn_dir).unwrap();
    std::fs::create_dir_all(&glm_dir).unwrap();
    std::fs::write(fn_dir.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
    std::fs::write(glm_dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    let env: HashMap<String, String> = HashMap::new();

    let mut cap_fn = Capture::with_converter(Some("/fake/bin/tfq3"));
    let mut out_fn = Vec::new();
    let mut err_fn = Vec::new();
    let code = run_capture(
        &mut out_fn,
        &mut err_fn,
        &env,
        &cache_root,
        &mut cap_fn,
        &[
            fn_dir.to_str().unwrap(),
            "--ple-bits",
            "4",
            "--skip-existing",
        ],
    );
    assert_eq!(code, 0);
    assert_eq!(cap_fn.argv[7], "flashnext");
    assert_eq!(cap_fn.argv[8], "--ple-bits");
    assert_eq!(cap_fn.argv[9], "4");
    assert_eq!(cap_fn.argv[10], "--skip-existing");

    let mut cap_glm = Capture::with_converter(Some("/fake/bin/tfq3"));
    let mut out_glm = Vec::new();
    let mut err_glm = Vec::new();
    let code = run_capture(
        &mut out_glm,
        &mut err_glm,
        &env,
        &cache_root,
        &mut cap_glm,
        &[glm_dir.to_str().unwrap(), "--trace", "/tmp/r.txt"],
    );
    assert_eq!(code, 0);
    assert_eq!(cap_glm.argv[7], "glm");
    assert_eq!(cap_glm.argv[8], "--trace");

    let mut cap_np = Capture::with_converter(Some("/fake/bin/tfq3"));
    let mut out_np = Vec::new();
    let mut err_np = Vec::new();
    let code = run_capture(
        &mut out_np,
        &mut err_np,
        &env,
        &cache_root,
        &mut cap_np,
        &["Org/Uncached", "--no-pull"],
    );
    assert_eq!(code, 1);
    assert!(cap_np.pulled.is_none());
    assert!(
        String::from_utf8_lossy(&err_np).contains("tensorfold pull Org/Uncached")
    );
}

/// Upstream: `tfq3_test.zig:500  test "tfq3 reads the official qwen4_moe model_type as Flash Next"`.
#[test]
fn tfq3_reads_the_official_qwen4_moe_model_type_as_flash_next() {
    let tmp = TempDir::new("qwen4-moe");
    let dir = tmp.0.clone();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
    let model_type = detect_model_type(&dir);
    assert_eq!(model_type, "qwen4_exp");
    assert_eq!(Family::from_model_type(&model_type), Some(Family::Flashnext));
}

/// Port-added: the host's spawn hook receives the explicit environment map
/// so the real host can clear the child environment to it.
#[test]
fn tfq3_spawn_receives_the_explicit_environment_map() {
    let tmp = TempDir::new("spawn-env");
    let cache_root = tmp.0.join("hub").to_string_lossy().into_owned();
    let env: HashMap<String, String> = [
        ("PATH".to_string(), "/fake/bin".to_string()),
        ("HF_TOKEN".to_string(), "fixture-token".to_string()),
    ]
    .into_iter()
    .collect();
    let mut cap = Capture::with_converter(Some("/fake/bin/tfq3"));
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_capture(&mut out, &mut err, &env, &cache_root, &mut cap, &["doctor"]);
    assert_eq!(code, 0);
    assert_eq!(cap.spawn_env.as_ref(), Some(&env));
}

/// Port-added: the real converter command clears the child environment to the
/// map and the exit-code mapping matches upstream's `defaultSpawn`.
#[test]
#[cfg(unix)]
fn tfq3_real_spawn_command_clears_env_and_maps_exit_codes() {
    let map: EnvMap = [("ONLY_THIS".to_string(), "yes".to_string())]
        .into_iter()
        .collect();
    let mut cmd = command_for_spawn(
        &[
            "/bin/sh".into(),
            "-c".into(),
            "printf '%s:%s' \"$ONLY_THIS\" \"${HOME-unset}\"".into(),
        ],
        Some(&map),
    )
    .unwrap();
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "yes:unset",
        "child env should be exactly the map"
    );
    assert_eq!(status_code(Some(7), None), 7);
    assert_eq!(status_code(Some(300), None), 255);
    assert_eq!(status_code(None, Some(9)), 137);
    assert_eq!(status_code(None, Some(200)), 255);
    assert_eq!(status_code(None, None), 1);
    assert!(command_for_spawn(&[], Some(&map)).is_none());
}

/// Port-added: the real host's converter lookup reads the passed
/// environment map (`HOME`, `PATH`) rather than the process environment.
#[test]
fn tfq3_real_host_find_converter_reads_passed_environment() {
    let tmp = TempDir::new("find-conv");
    let home = tmp.0.join("home");
    let bin = tmp.0.join("bin");
    std::fs::create_dir_all(home.join(".local/bin")).unwrap();
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(home.join(".local/bin/tfq3"), b"#!/bin/sh\n").unwrap();
    let on_path = bin.join("tfq3-custom");
    std::fs::write(&on_path, b"#!/bin/sh\n").unwrap();
    let env: EnvMap = [
        ("HOME".to_string(), home.to_string_lossy().into_owned()),
        ("PATH".to_string(), bin.to_string_lossy().into_owned()),
    ]
    .into_iter()
    .collect();
    let mut host = RealHost;
    assert_eq!(host.find_converter(Some(&env), Some("~/missing/tfq3")), None);
    assert_eq!(
        host.find_converter(Some(&env), Some("tfq3-custom")),
        Some(on_path.to_string_lossy().into_owned())
    );
    assert!(host
        .find_converter(Some(&env), Some("~/.local/bin/tfq3"))
        .is_some());
}

/// Port-added: `RealHost::pull` consumes the passed environment and cache
/// override rather than the process environment.
#[test]
fn tfq3_real_host_pull_uses_passed_cache_override_and_environment() {
    use sha1::Digest as _;
    let tmp = TempDir::new("real-pull");
    let cache_root = tmp.0.join("explicit-cache");
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let config = br#"{"model_type":"qwen3_5"}"#;
    let weight: Vec<u8> = b"hello weights".to_vec();
    let weight_expected = weight.clone();
    let mut git = sha1::Sha1::new();
    git.update(format!("blob {}\0", config.len()).as_bytes());
    git.update(config);
    let config_sha1 = format!("{:x}", git.finalize());
    let weight_sha = format!("{:x}", sha2::Sha256::digest(&weight));
    let tree = format!(
        "[{{\"type\":\"file\",\"path\":\"config.json\",\"size\":{},\"oid\":\"{config_sha1}\"}},{{\"type\":\"file\",\"path\":\"w.bin\",\"size\":{},\"lfs\":{{\"oid\":\"{weight_sha}\",\"size\":{}}}}}]",
        config.len(),
        weight.len(),
        weight.len()
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        use std::io::{BufRead, BufReader, Write};
        let mut served = 0usize;
        let mut idle_ms = 0u32;
        loop {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    idle_ms = 0;
                    served += 1;
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    if reader.read_line(&mut line).is_err() {
                        continue;
                    }
                    loop {
                        let mut h = String::new();
                        if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                            break;
                        }
                    }
                    let target = line.split_whitespace().nth(1).unwrap_or("");
                    let (status, body): (&str, Vec<u8>) = if target
                        .starts_with("/api/models/Org/Tiny/revision/main")
                    {
                        ("200 OK", format!("{{\"sha\":\"{sha}\"}}").into_bytes())
                    } else if target.contains("/api/models/Org/Tiny/tree/") {
                        ("200 OK", tree.clone().into_bytes())
                    } else if target.ends_with("/config.json") {
                        ("200 OK", config.to_vec())
                    } else if target.ends_with("/w.bin") {
                        ("200 OK", weight.clone())
                    } else {
                        ("404 Not Found", Vec::new())
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    idle_ms += 10;
                    if served >= 4 && idle_ms > 300 {
                        break;
                    }
                    if idle_ms > 10_000 {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    let env: EnvMap = [(
        "HF_ENDPOINT".to_string(),
        format!("http://127.0.0.1:{port}"),
    )]
    .into_iter()
    .collect();
    let mut host = RealHost;
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = host.pull(
        Some(&env),
        Some(cache_root.to_str().unwrap()),
        &mut out,
        &mut err,
        "Org/Tiny",
    );
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&out));
    let snap = cache_root
        .join("models--Org--Tiny")
        .join("snapshots")
        .join(sha);
    assert_eq!(std::fs::read(snap.join("config.json")).unwrap(), config);
    assert_eq!(std::fs::read(snap.join("w.bin")).unwrap(), weight_expected);
    let _ = server.join();
}
