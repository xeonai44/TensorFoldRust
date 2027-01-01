//! Conversion pull admission and symbolic ref publication through the
//! production helpers, without HTTP.
//!
//! Port of `zig/src/cli/pull_conversion_test.zig` (63 lines, 2 walks at `:9`
//! and `:26`). Both walks are mirrored 1:1; the tfq3 converter is a test
//! `Host` capture (same technique as `tfq3_test.rs`) so no process spawns.

use super::*;
use crate::pull_auth::EnvMap;

fn admit(config: &[u8], admission: Admission) -> bool {
    let mut out = Vec::new();
    let mut err = Vec::new();
    admit_config(&mut out, &mut err, "Org/Model", config, admission)
}

/// Upstream: `pull_conversion_test.zig:9  test "conversion pull: generic
/// sources bypass only inference-family admission"`.
#[test]
fn conversion_pull_generic_sources_bypass_only_inference_family_admission() {
    let generic = br#"{"model_type":"generic_architecture"}"#;
    assert!(admit(generic, Admission::Conversion));
    assert!(!admit(generic, Admission::Inference));
    for config in [&b"not json"[..], b"[]", b"null"] {
        assert!(!admit(config, Admission::Conversion));
        assert!(!admit(config, Admission::Inference));
    }
    assert!(admit(br#"{"model_type":"qwen3_5"}"#, Admission::Inference));
}

struct Capture {
    argv: Vec<String>,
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
        1
    }

    fn find_converter(&mut self, _env: Option<&EnvMap>, _explicit: Option<&str>) -> Option<String> {
        Some("/fake/bin/tfq3".to_string())
    }

    fn spawn(&mut self, _env: Option<&EnvMap>, argv: &[String]) -> i32 {
        self.argv = argv.to_vec();
        0
    }
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("tf-pull-conversion-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Upstream: `pull_conversion_test.zig:26  test "conversion pull: a symbolic
/// ref resolves after publication and is revoked before repair"`.
#[test]
fn conversion_pull_symbolic_ref_resolves_after_publication_and_is_revoked_before_repair() {
    let root = scratch("refs");
    let repo = root.join("models--Org--Model");
    let refs = repo.join("refs");
    let sha = "abcdef0123456789abcdef0123456789abcdef01";
    let snap = repo.join("snapshots").join(sha);
    fs::create_dir_all(&refs).unwrap();
    fs::create_dir_all(&snap).unwrap();
    fs::write(
        snap.join("config.json"),
        r#"{"model_type":"generic_architecture"}"#,
    )
    .unwrap();
    publish_refs(&refs, "release", sha).unwrap();
    let env: EnvMap = EnvMap::new();
    let mut cap = Capture { argv: Vec::new() };
    let mut out = Vec::new();
    let mut err = Vec::new();
    let mut ctx = crate::tfq3::Context {
        out: &mut out,
        err: &mut err,
        env: Some(&env),
        cache_override: Some(root.to_str().unwrap()),
        host: &mut cap,
    };
    let code = crate::tfq3::run_with(&mut ctx, &["Org/Model@release", "--no-pull"]).unwrap();
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&err));
    assert_eq!(cap.argv[2], snap.to_string_lossy());
    for name in ["main", "release"] {
        assert_eq!(fs::read_to_string(refs.join(name)).unwrap(), sha);
    }
    revoke_refs(&refs, "release", sha).unwrap();
    for name in ["main", "release"] {
        let e = fs::read_to_string(refs.join(name)).expect_err("revoked ref");
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "{name}");
    }
    publish_refs(&refs, "main", sha).unwrap();
    assert!(matches!(
        publish_refs(&refs, "../bad", sha),
        Err(RefsError::BadRevision)
    ));
    assert!(matches!(
        publish_refs(&refs, "release", "../bad"),
        Err(RefsError::BadRevision)
    ));
    let _ = fs::remove_dir_all(&root);
}
