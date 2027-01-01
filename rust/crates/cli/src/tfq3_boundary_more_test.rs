//! Remaining pure-host `tfq3_boundary_test` walks: generic residual choices
//! reach the external converter, and dot components derive the same sibling
//! default output.
//!
//! Mirrors `zig/src/cli/tfq3_boundary_test.zig:82` and `:102` over the public
//! `tfq3::{run_with, Context, Host}` seam and a synthetic BF16 checkpoint
//! (no network, no converter spawned).

use crate::pull_auth::EnvMap;
use crate::tfq3::{Context, Host, run_with};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A relative work root under the current directory so `default_out_dir`'s
/// canonicalized cwd resolves the same paths Zig's `realPathFileAlloc` does.
struct RelativeTemp {
    path: PathBuf,
    cwd: PathBuf,
}

impl RelativeTemp {
    fn new(tag: &str) -> RelativeTemp {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let cwd = std::env::current_dir().unwrap();
        let path = PathBuf::from(format!(
            "target/tmp/tf-tfq3-boundary-more-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(cwd.join(&path));
        std::fs::create_dir_all(cwd.join(&path)).unwrap();
        RelativeTemp { path, cwd }
    }
}

impl Drop for RelativeTemp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(self.cwd.join(&self.path));
    }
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
    for i in 0..rows * cols {
        let bits = (((i * 131 + 42) & 0x3ff) as u16).wrapping_add(0x3c00);
        buf[pos..pos + 2].copy_from_slice(&bits.to_le_bytes());
        pos += 2;
    }
    for _ in 0..rows {
        buf[pos..pos + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
        pos += 2;
    }
    std::fs::write(dir.join("model.safetensors"), buf).unwrap();
}

struct Capture {
    argv: Vec<String>,
    spawns: usize,
}

impl Host for Capture {
    fn pull(
        &mut self,
        _env: Option<&EnvMap>,
        _cache_override: Option<&str>,
        _out: &mut dyn Write,
        _err: &mut dyn Write,
        _spec: &str,
    ) -> i32 {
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

/// Upstream: `tfq3_boundary_test.zig:82  test "tfq3 boundary: generic residual
/// choices reach the external converter"`.
#[test]
fn tfq3_boundary_generic_residual_choices_reach_the_external_converter() {
    let tmp = RelativeTemp::new("residual");
    let root = tmp.path.to_str().unwrap();
    let src = tmp.path.join("model");
    write_synthetic_bf16_ckpt(&tmp.cwd.join(&src), 128);
    let src_s = src.to_string_lossy().into_owned();
    for residual in ["q8", "bf16", "auto"] {
        let mut cap = Capture {
            argv: Vec::new(),
            spawns: 0,
        };
        assert_eq!(
            run_capture(Path::new(root), &mut cap, &[&src_s, "--residual", residual]),
            0
        );
        let mut got: Option<&str> = None;
        for pair in cap.argv.windows(2) {
            if pair[0] == "--residual" {
                got = Some(&pair[1]);
            }
        }
        let want = if residual == "auto" { "bf16" } else { residual };
        assert_eq!(got, Some(want), "argv {:?}", cap.argv);
        assert_eq!(cap.spawns, 1);
    }
}

/// Upstream: `tfq3_boundary_test.zig:102  test "tfq3 boundary: dot components
/// derive the same sibling default output"`.
#[test]
fn tfq3_boundary_dot_components_derive_the_same_sibling_default_output() {
    let tmp = RelativeTemp::new("dots");
    let root = tmp.path.to_str().unwrap();
    let src = tmp.path.join("model");
    write_synthetic_bf16_ckpt(&tmp.cwd.join(&src), 128);
    let src_real = std::fs::canonicalize(tmp.cwd.join(&src)).unwrap();
    let want = format!("{}-TFQ3", src_real.display());
    let src_s = src.to_string_lossy().into_owned();
    let forms = [
        format!("./{src_s}/."),
        src_s.clone(),
        format!("{src_s}/../model/."),
    ];
    for path in &forms {
        let mut cap = Capture {
            argv: Vec::new(),
            spawns: 0,
        };
        assert_eq!(
            run_capture(Path::new(root), &mut cap, &[path]),
            0,
            "path {path} argv {:?}",
            cap.argv
        );
        assert_eq!(cap.argv[4], want, "path {path} argv {:?}", cap.argv);
    }
}
