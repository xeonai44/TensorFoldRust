//! Host-only pull security helpers: bounded metadata reads, model-type
//! redaction/containment and EXLR8 path validation before network or disk.
//!
//! Port of `zig/src/cli/pull.zig:420-465` (`safeModelType`, `readCapped`,
//! cap constants), `pull.zig:229-239` (`admitPipelineIndex` redaction) and the
//! host-safe assertions of `pull_kp50_test.zig`, `pull_kp50_containment_test.zig`
//! and `pull_security_test.zig`. The live HTTP/fake-hub drivers stay out of
//! this tranche; no network is used.

use crate::pull_auth::Auth;
use std::io::Read;
use tensorfold_core::credential::WITHHELD;

/// Decompressed metadata caps upstream enforces independently of transfer
/// encoding (`pull.zig:15-17`).
pub const REVISION_JSON_BYTES: usize = 1 << 20;
pub const TREE_JSON_BYTES: usize = 16 << 20;
pub const CONFIG_JSON_BYTES: usize = 1 << 20;

/// Why a bounded metadata read refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapError {
    /// The decompressed body passed the cap (upstream `error.HubTooLarge`).
    HubTooLarge,
    /// A read failed (upstream `error.HubUnreachable`).
    HubUnreachable,
}

/// Reads one metadata body with its decompressed bytes capped.
///
/// Upstream: `pull.zig:459  fn readCapped`.
///
/// # Errors
/// `HubTooLarge` past `limit`, `HubUnreachable` on a read error.
pub fn read_capped<R: Read>(reader: &mut R, limit: usize) -> Result<Vec<u8>, CapError> {
    let mut body = Vec::new();
    let mut chunk = [0u8; 16 << 10];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|_| CapError::HubUnreachable)?;
        if n == 0 {
            return Ok(body);
        }
        if n > limit.saturating_sub(body.len()) {
            return Err(CapError::HubTooLarge);
        }
        body.extend_from_slice(&chunk[..n]);
    }
}

/// Server-controlled model text made safe for output: each plain or nested
/// percent-encoded credential is redacted, non-printable text becomes the
/// unprintable marker, and the final candidate is contained.
///
/// Upstream: `pull.zig:421  fn safeModelType`.
#[must_use]
pub fn safe_model_type(text: &str, auth: &Auth) -> String {
    let out = auth.redact(text);
    let printable = out.bytes().all(|ch| ch > 0x20 && ch < 0x7f);
    let candidate = if printable {
        out
    } else {
        "[unprintable model_type]".to_string()
    };
    if auth.reflects(&candidate) {
        WITHHELD.to_string()
    } else {
        candidate
    }
}

/// A pipeline admission problem with credentials redacted and withheld if
/// any reflected fragment remains.
///
/// Upstream: `pull.zig:233-234`.
#[must_use]
pub fn safe_problem(text: &str, auth: &Auth) -> String {
    let redacted = auth.redact(text);
    if auth.reflects(&redacted) {
        WITHHELD.to_string()
    } else {
        redacted
    }
}

/// A family title with credentials withheld when it reflects one.
///
/// Upstream: `pull.zig:219`.
#[must_use]
pub fn safe_title(title: &str, auth: &Auth) -> String {
    if auth.reflects(title) {
        WITHHELD.to_string()
    } else {
        title.to_string()
    }
}

/// Whether `secret` (raw or any percent-encoded nesting) appears in `text`.
///
/// Upstream: `pull_kp50_test.zig:63 expectFinalContainment` over the core
/// credential matcher.
#[must_use]
pub fn contains_secret(text: &str, secret: &str) -> bool {
    tensorfold_core::credential::contains(text.as_bytes(), &[secret.as_bytes()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pull_exlr8::{self, Entry};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tf-pull-security-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
    const PLAIN_TOKEN: &str = "fixture-token";
    const LITERAL_TOKEN: &str = "fixture%2Ftoken";
    const REDACTION_MARKER: &str = "[redacted]";

    fn encoded(text: &str) -> String {
        let mut out = String::new();
        for byte in text.bytes() {
            out.push_str(&format!("%{byte:02X}"));
        }
        out
    }

    fn auth_for(secret: &str) -> Auth {
        Auth {
            bearer: Some(format!("Bearer {secret}")),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        }
    }

    fn expect_absent(text: &str, secret: &str) {
        assert!(!text.contains(secret), "leaked {secret:?} in {text:?}");
        assert!(
            !contains_secret(text, secret),
            "encoded {secret:?} leaked in {text:?}"
        );
    }

    /// Upstream: `pull.zig:495  test "security: identity bodies fail only above each Hub metadata cap"`.
    #[test]
    fn security_identity_bodies_fail_only_above_each_hub_metadata_cap() {
        for limit in [REVISION_JSON_BYTES, TREE_JSON_BYTES] {
            let body = vec![b'A'; limit + 1];
            for length in [limit - 1, limit] {
                let mut reader = &body[..length];
                let got = read_capped(&mut reader, limit).unwrap();
                assert_eq!(got, body[..length], "limit {limit} length {length}");
            }
            let mut reader = &body[..];
            assert_eq!(read_capped(&mut reader, limit), Err(CapError::HubTooLarge));
        }
    }

    /// Upstream: `pull_security_test.zig:37  test "security: decompressed revision, tree and config JSON have byte caps"`.
    ///
    /// Labelled adaptation: the fake hub's gzip transfer is replaced by the
    /// already-decompressed reader body; the three cap sites are pinned.
    #[test]
    fn security_decompressed_revision_tree_and_config_json_have_byte_caps() {
        for limit in [REVISION_JSON_BYTES, TREE_JSON_BYTES, CONFIG_JSON_BYTES] {
            let under = vec![b'{'; limit];
            let mut reader = &under[..];
            assert_eq!(read_capped(&mut reader, limit).unwrap().len(), limit);
            let over = vec![b'A'; limit + 1];
            let mut reader = &over[..];
            assert_eq!(read_capped(&mut reader, limit), Err(CapError::HubTooLarge));
        }
        // a read error maps to the unreachable refusal instead of a partial body
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("injected"))
            }
        }
        assert_eq!(
            read_capped(&mut Broken, CONFIG_JSON_BYTES),
            Err(CapError::HubUnreachable)
        );
    }

    /// Upstream: `pull_kp50_test.zig:24` helpers and `pull_kp50_containment_test.zig:244`
    /// KP50-6: percent-encoded credentials are redacted from model_type.
    #[test]
    fn security_kp50_percent_encoded_credentials_are_redacted_from_model_type() {
        let auth = auth_for(PLAIN_TOKEN);
        let once = encoded(PLAIN_TOKEN);
        let twice = encoded(&once);
        let thrice = encoded(&twice);
        for model_type in [&once, &twice, &thrice] {
            let out = safe_model_type(model_type, &auth);
            for variant in [PLAIN_TOKEN, &once, &twice, &thrice] {
                expect_absent(&out, variant);
            }
            assert!(out.contains(REDACTION_MARKER), "{out}");
        }
        let percent_auth = auth_for("%25");
        let encoded_percent = "%2525";
        let out = safe_model_type(encoded_percent, &percent_auth);
        assert!(!out.contains(encoded_percent), "{out}");
        assert!(!out.contains("[redacted]25"), "{out}");
        assert!(out.contains(REDACTION_MARKER), "{out}");
    }

    /// Upstream: `pull_kp50_containment_test.zig:337` KR66-2: mixed-depth hub credentials are redacted from model_type.
    #[test]
    fn security_kr66_mixed_depth_hub_credentials_are_redacted_from_model_type() {
        let payload = "%2566ixture%2Ftoken";
        let variants = [
            "%66ixture/token",
            "fixture/token",
            "%66ixture%2Ftoken",
            "%2566ixture%2Ftoken",
        ];
        let auth = auth_for(LITERAL_TOKEN);
        let out = safe_model_type(payload, &auth);
        for variant in variants {
            expect_absent(&out, variant);
        }
        assert!(out.contains(REDACTION_MARKER), "{out}");
    }

    /// Upstream: `pull_kp50_containment_test.zig:360`, `:373`, `:386` KR67-2:
    /// the exact and substring redaction-marker tokens and their encoded
    /// forms cannot survive model_type output.
    #[test]
    fn security_kr67_redaction_marker_tokens_cannot_survive_model_type_output() {
        let exact = safe_model_type(REDACTION_MARKER, &auth_for(REDACTION_MARKER));
        assert_eq!(exact, WITHHELD);
        let substring = safe_model_type(REDACTION_MARKER, &auth_for("redacted"));
        assert_eq!(substring, WITHHELD);
        assert!(!substring.contains("redacted"));
        let auth = auth_for(REDACTION_MARKER);
        let once = encoded(REDACTION_MARKER);
        let twice = encoded(&once);
        for model_type in [REDACTION_MARKER, &once, &twice] {
            let out = safe_model_type(model_type, &auth);
            assert_eq!(out, WITHHELD, "{model_type}");
            expect_absent(&out, REDACTION_MARKER);
        }
    }

    /// Upstream: `pull_kp50_containment_test.zig:403` KR69-4: credential-bearing
    /// model types are contained and the family output carries the marker.
    #[test]
    fn security_kr69_credential_bearing_model_types_are_contained() {
        let secret = "qwen4_exp";
        let auth = auth_for(secret);
        let out = safe_model_type(secret, &auth);
        expect_absent(&out, secret);
        assert_eq!(out, REDACTION_MARKER);
        let line = format!("Qwen3.8 Flash Next ({})", safe_model_type(secret, &auth));
        assert!(line.contains("Qwen3.8 Flash Next ([redacted])"), "{line}");
        assert!(safe_title("Qwen3.8 Flash Next", &auth) == "Qwen3.8 Flash Next");
        assert_eq!(safe_title("qwen4_exp", &auth), WITHHELD);
        let once = encoded(secret);
        let twice = encoded(&once);
        for model_type in [&once, &twice] {
            let out = safe_model_type(model_type, &auth);
            expect_absent(&out, secret);
            assert_eq!(out, REDACTION_MARKER);
        }
    }

    /// Upstream: `pull_kp50_containment_test.zig:428` KR71: exact two-thirds
    /// prefixes fail closed at every hub boundary.
    #[test]
    fn security_kr71_exact_two_thirds_prefixes_fail_closed() {
        let auth = auth_for("abcdefghi");
        let raw = "abcdef";
        let once = encoded(raw);
        let twice = encoded(&once);
        for payload in [raw, &once, &twice] {
            let out = safe_model_type(payload, &auth);
            for variant in [raw, &once, &twice] {
                expect_absent(&out, variant);
            }
            assert_eq!(out, WITHHELD, "{payload}");
        }
        let marker_auth = auth_for("prefix-[redacted]-suffix");
        let payload = "prefix-prefix-[redacted]-suffix";
        let out = safe_model_type(payload, &marker_auth);
        for variant in [
            "prefix-prefix-[redacted]-suffix",
            "prefix-[redacted]",
            "prefix-[redacted]-suffix",
        ] {
            expect_absent(&out, variant);
        }
        assert_eq!(out, WITHHELD);
        assert!(safe_problem(payload, &marker_auth).contains(WITHHELD));
    }

    /// Port-added: unprintable model text falls back to the printable marker
    /// and a reflected secret still withholds the candidate.
    #[test]
    fn unprintable_model_text_and_problem_redaction_keep_the_withheld_boundary() {
        let auth = auth_for(PLAIN_TOKEN);
        assert_eq!(
            safe_model_type("bad\nname", &auth),
            "[unprintable model_type]"
        );
        assert_eq!(safe_model_type("ok_name", &auth), "ok_name");
        let problem = format!("bad {PLAIN_TOKEN} text");
        assert_eq!(safe_problem(&problem, &auth), "bad [redacted] text");
        assert_eq!(safe_problem(PLAIN_TOKEN, &auth), "[redacted]");
        assert_eq!(safe_problem("abcdef", &auth_for("abcdefghi")), WITHHELD);
    }

    /// Upstream: `pull_kp50_test.zig:96` KP50-1: EXLR8 LFS paths obey
    /// `snapshotPathOk` before filesystem or URL use.
    ///
    /// Labelled adaptation: the fake HTTP hub is not started; `fetch_whole`
    /// validates every entry before its first request, so the refusal is
    /// observable without network or temporary `.pull` directory creation.
    #[test]
    fn security_kp50_exlr8_lfs_paths_obey_snapshot_path_ok_before_filesystem_or_url_use() {
        let tmp = TempDir::new("kp50-paths");
        let names = [
            "../outside",
            "absolute",
            "a/../b",
            "..\\outside",
            ".tensorfold-save-pending",
            "nested/.TensorFold-Original/graphs",
            "weights.tensorfold-rollback",
        ];
        let digest = [0xa1u8; 32];
        for (i, name) in names.iter().enumerate() {
            let case_root = tmp.0.join(format!("case-{i}"));
            let dir = case_root.join("destination");
            std::fs::create_dir_all(&dir).unwrap();
            let absolute = case_root.join("absolute-outside");
            let path = if *name == "absolute" {
                absolute.to_string_lossy().into_owned()
            } else {
                (*name).to_string()
            };
            let entry = Entry {
                path,
                size: 4,
                sha256: Some(digest),
                git_sha1: None,
            };
            let mut out = Vec::new();
            let mut err = Vec::new();
            let result = pull_exlr8::fetch_whole(
                &mut out,
                &mut err,
                &Auth::default(),
                "Org/Flash",
                SHA,
                &dir.to_string_lossy(),
                &[entry],
            );
            assert_eq!(result, Err("SnapshotPath".to_string()), "{name}");
            let final_path = dir.join(name);
            assert!(!final_path.exists(), "{name}: {}", final_path.display());
            if *name == "absolute" {
                assert!(!absolute.exists());
            }
            if *name == "../outside" {
                assert!(!case_root.join("outside").exists());
            }
            assert!(!dir.join(".pull").exists(), "{name}");
        }
    }
}
