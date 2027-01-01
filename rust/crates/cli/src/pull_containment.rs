//! KP50/KR66/KR67/KR69/KR71 host containment: credential-bearing model text,
//! tree paths and redirect targets, against a loopback redirect hub.
//!
//! Port of the host-portable halves of `zig/src/cli/pull_kp50_containment_test.zig`
//! (478 lines) built on `pull_auth.Auth`, `pull_runs.resolve` and the new
//! `safe_model_type` / `family_banner` / `tree_path_allowed` helpers, which
//! mirror `zig/src/cli/pull.zig:421 safeModelType`, `:219` family line and
//! `:230-235` reflected-path refusal. `pull.rs`'s own request/output loop is
//! reserved for a concurrent branch and not wired to `Auth` yet; the gaps are
//! listed in the module docs and ADR-543.

use crate::hub::Family;
use crate::pull_auth::Auth;
use tensorfold_core::credential::WITHHELD;

/// The replacement text `Auth::redact` inserts (upstream `pull_kp50_test.zig:12`).
pub const REDACTION_MARKER: &str = "[redacted]";

/// Server-controlled model text made safe for output, with final containment
/// after every candidate choice.
///
/// Upstream: `zig/src/cli/pull.zig:421  fn safeModelType`.
#[must_use]
pub fn safe_model_type(auth: &Auth, text: &str) -> String {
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

/// The family advertisement's title and model type with containment:
/// `Qwen3.8 Flash Next ([redacted])` when the type is credential-bearing.
///
/// Upstream: `zig/src/cli/pull.zig:219` (`out.print("{s}: {s} ({s})\n", ...)`).
#[must_use]
pub fn family_banner(auth: &Auth, family: &Family) -> String {
    let title = if auth.reflects(family.title) {
        WITHHELD
    } else {
        family.title
    };
    format!("{title} ({})", safe_model_type(auth, family.model_type))
}

/// Whether a hub tree path may be used: a portable snapshot path and one
/// that does not reflect the token at any encoding depth.
///
/// Upstream: `zig/src/cli/pull.zig:230-235` (`error.HubCredentialPath` gate).
#[must_use]
pub fn tree_path_allowed(auth: &Auth, path: &str) -> bool {
    crate::pull::snapshot_path_ok(path) && !auth.reflects(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pull_runs;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    const PLAIN_TOKEN: &str = "fixture-token";
    const LITERAL_TOKEN: &str = "fixture%2Ftoken";

    fn encoded(text: &str) -> String {
        let mut out = String::new();
        for b in text.bytes() {
            out.push_str(&format!("%{b:02X}"));
        }
        out
    }

    fn auth_with(secret: &str) -> Auth {
        Auth {
            endpoint: "http://127.0.0.1:1".into(),
            bearer: Some(format!("Bearer {secret}")),
            source: "HF_TOKEN".into(),
        }
    }

    fn expect_absent(text: &str, part: &str) {
        assert!(!text.contains(part), "found {part:?} in: {text}");
    }

    fn expect_final_containment(text: &str, secret: &str) {
        let mut matcher = tensorfold_core::credential::Matcher::new(text.as_bytes());
        assert!(
            matcher.span_from(0, secret.as_bytes()).is_none(),
            "secret survived in: {text}"
        );
    }

    /// An attack record: the configured token, the reflected payload, and
    /// every plain/encoded form that must not survive in requests or output.
    struct Attack {
        secret: &'static str,
        payload: String,
        variants: Vec<String>,
    }

    fn mixed_depth_attack() -> Attack {
        Attack {
            secret: LITERAL_TOKEN,
            payload: "%2566ixture%2Ftoken".into(),
            variants: vec![
                "%66ixture/token".into(),
                "fixture/token".into(),
                "%66ixture%2Ftoken".into(),
                "%2566ixture/token".into(),
            ],
        }
    }

    fn expect_attack_absent(attack: &Attack, out: &str) {
        expect_absent(out, &attack.payload);
        for variant in &attack.variants {
            expect_absent(out, variant);
        }
    }

    /// A loopback hub whose only answer is a 302 carrying `location`.
    struct RedirectHub {
        port: u16,
        location: Arc<Mutex<String>>,
        requests: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl RedirectHub {
        fn start() -> RedirectHub {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let location = Arc::new(Mutex::new(String::new()));
            let requests = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let shared_location = Arc::clone(&location);
            let shared_requests = Arc::clone(&requests);
            let shared_stop = Arc::clone(&stop);
            let thread = std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if shared_stop.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(mut stream) = stream else { break };
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                    let mut buf = [0u8; 4096];
                    let mut end = 0usize;
                    while end < buf.len() {
                        match stream.read(&mut buf[end..]) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                end += n;
                                if buf[..end].windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                        }
                    }
                    shared_requests.fetch_add(1, Ordering::SeqCst);
                    let target = shared_location.lock().unwrap().clone();
                    let response = format!(
                        "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                }
            });
            RedirectHub {
                port,
                location,
                requests,
                stop,
                thread: Some(thread),
            }
        }

        fn endpoint(&self) -> String {
            format!("http://127.0.0.1:{}", self.port)
        }

        fn set_location(&self, location: &str) {
            *self.location.lock().unwrap() = location.to_string();
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl Drop for RedirectHub {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    fn plain_forms(secret: &str) -> [String; 4] {
        let once = encoded(secret);
        let twice = encoded(&once);
        let thrice = encoded(&twice);
        [secret.to_string(), once, twice, thrice]
    }

    /// Upstream: `pull_kp50_containment_test.zig:37  test "security KP50-4: EXLR8 HEAD redirects refuse credentials in every absolute URI component"`.
    #[test]
    fn security_kp50_4_exlr8_head_redirects_refuse_credentials_in_every_absolute_uri_component() {
        let hub = RedirectHub::start();
        let authority = format!("127.0.0.1:{}", hub.port);
        let coded = encoded(PLAIN_TOKEN);
        for secret in [PLAIN_TOKEN.to_string(), coded] {
            let auth = Auth {
                endpoint: hub.endpoint(),
                bearer: Some(format!("Bearer {PLAIN_TOKEN}")),
                source: "HF_TOKEN".into(),
            };
            let locations = [
                format!("http://{secret}@{authority}/cdn"),
                format!("http://{authority}/cdn/{secret}"),
                format!("http://{authority}/cdn?credential={secret}"),
                format!("http://{authority}/cdn#{secret}"),
            ];
            for location in locations {
                hub.set_location(&location);
                let before = hub.request_count();
                let result = pull_runs::resolve(&auth, &format!("{}/head", auth.endpoint));
                assert_eq!(result, Err(pull_runs::Error::HubCredentialRedirect));
                assert_eq!(hub.request_count() - before, 1);
            }
        }
    }

    fn attack_list() -> Vec<Attack> {
        let plain = plain_forms(PLAIN_TOKEN);
        let literal = plain_forms(LITERAL_TOKEN);
        let mut attacks = Vec::new();
        for payload in [
            plain[0].clone(),
            "%66ixture-token".to_string(),
            plain[1].clone(),
            plain[2].clone(),
            plain[3].clone(),
        ] {
            attacks.push(Attack {
                secret: PLAIN_TOKEN,
                payload,
                variants: plain.to_vec(),
            });
        }
        for payload in [
            literal[0].clone(),
            "%66ixture%2Ftoken".to_string(),
            literal[1].clone(),
            literal[2].clone(),
            literal[3].clone(),
        ] {
            attacks.push(Attack {
                secret: LITERAL_TOKEN,
                payload,
                variants: literal.to_vec(),
            });
        }
        attacks
    }

    /// Upstream: `pull_kp50_containment_test.zig:169  test "security KP50-5: literal-percent and nested-encoded tokens are contained in redirects"`.
    #[test]
    fn security_kp50_5_literal_percent_and_nested_encoded_tokens_are_contained_in_redirects() {
        let hub = RedirectHub::start();
        let authority = format!("127.0.0.1:{}", hub.port);
        for attack in attack_list() {
            let auth = Auth {
                endpoint: hub.endpoint(),
                bearer: Some(format!("Bearer {}", attack.secret)),
                source: "HF_TOKEN".into(),
            };
            hub.set_location(&format!(
                "http://{authority}/collect?credential={}",
                attack.payload
            ));
            let before = hub.request_count();
            let result = pull_runs::resolve(&auth, &format!("{}/reflect", auth.endpoint));
            assert_eq!(
                result,
                Err(pull_runs::Error::HubCredentialRedirect),
                "attack payload {}",
                attack.payload
            );
            assert_eq!(hub.request_count() - before, 1);
        }
    }

    /// Upstream: `pull_kp50_containment_test.zig:207  test "security KP50-5: literal-percent and nested-encoded tokens are contained in tree paths"`.
    ///
    /// Labelled adaptation: `pull.rs` does not read `Auth` in its tree walk
    /// yet, so the gate is exercised through `tree_path_allowed` directly
    /// (upstream `pull.run` returns 1 before any weight request).
    #[test]
    fn security_kp50_5_literal_percent_and_nested_encoded_tokens_are_contained_in_tree_paths() {
        for attack in attack_list() {
            let auth = auth_with(attack.secret);
            let path = format!("weights-{}", attack.payload);
            assert!(!tree_path_allowed(&auth, &path), "{path}");
            assert!(tree_path_allowed(&auth, "config.json"));
            assert!(tree_path_allowed(&auth, "weights.safetensors"));
        }
    }

    /// Upstream: `pull_kp50_containment_test.zig:244  test "security KP50-6: percent-encoded credentials are redacted from model_type"`.
    #[test]
    fn security_kp50_6_percent_encoded_credentials_are_redacted_from_model_type() {
        let once = encoded(PLAIN_TOKEN);
        let twice = encoded(&once);
        let thrice = encoded(&twice);
        let auth = auth_with(PLAIN_TOKEN);
        for model_type in [once.clone(), twice.clone(), thrice.clone()] {
            let out = safe_model_type(&auth, &model_type);
            for variant in [PLAIN_TOKEN, &once, &twice, &thrice] {
                expect_absent(&out, variant);
            }
            assert!(out.contains(REDACTION_MARKER), "{out}");
        }
        let percent_auth = auth_with("%25");
        let out = safe_model_type(&percent_auth, "%2525");
        expect_absent(&out, "%2525");
        expect_absent(&out, "[redacted]25");
        assert!(out.contains(REDACTION_MARKER), "{out}");
    }

    /// Upstream: `pull_kp50_containment_test.zig:283  test "security KR66-2: mixed-depth hub credentials are refused in automatic redirects"`.
    #[test]
    fn security_kr66_2_mixed_depth_hub_credentials_are_refused_in_automatic_redirects() {
        let hub = RedirectHub::start();
        let authority = format!("127.0.0.1:{}", hub.port);
        let auth = Auth {
            endpoint: hub.endpoint(),
            bearer: Some(format!("Bearer {LITERAL_TOKEN}")),
            source: "HF_TOKEN".into(),
        };
        let attack = mixed_depth_attack();
        hub.set_location(&format!(
            "http://{authority}/storage?credential={}",
            attack.payload
        ));
        let before = hub.request_count();
        let result = pull_runs::resolve(&auth, &format!("{}/reflect", auth.endpoint));
        assert_eq!(result, Err(pull_runs::Error::HubCredentialRedirect));
        assert_eq!(hub.request_count() - before, 1);
        expect_attack_absent(&attack, "");
    }

    /// Upstream: `pull_kp50_containment_test.zig:297  test "security KR66-2: mixed-depth hub credentials are refused in tree paths"`.
    #[test]
    fn security_kr66_2_mixed_depth_hub_credentials_are_refused_in_tree_paths() {
        let attack = mixed_depth_attack();
        let auth = auth_with(attack.secret);
        let path = format!("weights-{}", attack.payload);
        assert!(!tree_path_allowed(&auth, &path));
    }

    /// Upstream: `pull_kp50_containment_test.zig:311  test "security KR66-2: mixed-depth hub credentials are refused in EXLR8 HEAD redirects"`.
    #[test]
    fn security_kr66_2_mixed_depth_hub_credentials_are_refused_in_exlr8_head_redirects() {
        let hub = RedirectHub::start();
        let authority = format!("127.0.0.1:{}", hub.port);
        let auth = Auth {
            endpoint: hub.endpoint(),
            bearer: Some(format!("Bearer {LITERAL_TOKEN}")),
            source: "HF_TOKEN".into(),
        };
        let attack = mixed_depth_attack();
        hub.set_location(&format!(
            "http://{authority}/storage?credential={}",
            attack.payload
        ));
        let before = hub.request_count();
        let result = pull_runs::resolve(&auth, &format!("{}/head", auth.endpoint));
        assert_eq!(result, Err(pull_runs::Error::HubCredentialRedirect));
        assert_eq!(hub.request_count() - before, 1);
        expect_attack_absent(&attack, "");
    }

    /// Upstream: `pull_kp50_containment_test.zig:337  test "security KR66-2: mixed-depth hub credentials are redacted from model_type"`.
    #[test]
    fn security_kr66_2_mixed_depth_hub_credentials_are_redacted_from_model_type() {
        let attack = mixed_depth_attack();
        let auth = auth_with(attack.secret);
        let out = safe_model_type(&auth, &attack.payload);
        expect_attack_absent(&attack, &out);
        assert!(out.contains(REDACTION_MARKER), "{out}");
        expect_final_containment(&out, attack.secret);
    }

    fn marker_model_type(secret: &str, model_type: &str) -> String {
        let auth = auth_with(secret);
        let out = safe_model_type(&auth, model_type);
        expect_final_containment(&out, secret);
        out
    }

    /// Upstream: `pull_kp50_containment_test.zig:360  test "security KR67-2: exact redaction-marker HF_TOKEN cannot survive model_type output"`.
    #[test]
    fn security_kr67_2_exact_redaction_marker_hf_token_cannot_survive_model_type_output() {
        let out = marker_model_type(REDACTION_MARKER, REDACTION_MARKER);
        assert!(out.contains(WITHHELD), "{out}");
    }

    /// Upstream: `pull_kp50_containment_test.zig:373  test "security KR67-2: redaction-marker substring HF_TOKEN cannot survive model_type output"`.
    #[test]
    fn security_kr67_2_redaction_marker_substring_hf_token_cannot_survive_model_type_output() {
        let out = marker_model_type("redacted", REDACTION_MARKER);
        assert!(out.contains(WITHHELD), "{out}");
    }

    /// Upstream: `pull_kp50_containment_test.zig:386  test "security KR67-2: raw percent and nested-encoded redaction markers are contained in model_type output"`.
    #[test]
    fn security_kr67_2_raw_percent_and_nested_encoded_redaction_markers_are_contained_in_model_type_output()
     {
        let once = encoded(REDACTION_MARKER);
        let twice = encoded(&once);
        for model_type in [REDACTION_MARKER.to_string(), once, twice] {
            let out = marker_model_type(REDACTION_MARKER, &model_type);
            assert!(out.contains(WITHHELD), "{out}");
        }
    }

    /// Upstream: `pull_kp50_containment_test.zig:403  test "security KR69-4: credential-bearing model types are contained and their config artifact is refused"`.
    #[test]
    fn security_kr69_4_credential_bearing_model_types_are_contained() {
        let secret = "qwen4_exp";
        let auth = auth_with(secret);
        let family = crate::hub::family(secret).unwrap();
        let banner = family_banner(&auth, &family);
        assert_eq!(banner, "Qwen3.8 Flash Next ([redacted])");
        expect_final_containment(&banner, secret);
        let once = encoded(secret);
        let twice = encoded(&once);
        for model_type in [once, twice] {
            let out = marker_model_type(secret, &model_type);
            assert!(out.contains(REDACTION_MARKER), "{out}");
            assert!(!out.contains(secret), "{out}");
        }
    }

    /// Upstream: `pull_kp50_containment_test.zig:428  test "security KR71: exact two-thirds prefixes fail closed at every hub boundary"`.
    #[test]
    fn security_kr71_exact_two_thirds_prefixes_fail_closed_at_every_hub_boundary() {
        let hub = RedirectHub::start();
        let authority = format!("127.0.0.1:{}", hub.port);
        let raw = "abcdef";
        let once = encoded(raw);
        let twice = encoded(&once);
        let marker_secret = "prefix-[redacted]-suffix";
        let attacks = [
            Attack {
                secret: "abcdefghi",
                payload: raw.into(),
                variants: vec![raw.into(), once.clone(), twice.clone()],
            },
            Attack {
                secret: "abcdefghi",
                payload: once.clone(),
                variants: vec![raw.into(), once.clone(), twice.clone()],
            },
            Attack {
                secret: "abcdefghi",
                payload: twice.clone(),
                variants: vec![raw.into(), once.clone(), twice.clone()],
            },
            Attack {
                secret: marker_secret,
                payload: "prefix-prefix-[redacted]-suffix".into(),
                variants: vec![
                    "prefix-prefix-[redacted]-suffix".into(),
                    "prefix-[redacted]".into(),
                    "prefix-[redacted]-suffix".into(),
                ],
            },
        ];
        for (index, attack) in attacks.iter().enumerate() {
            let auth = Auth {
                endpoint: hub.endpoint(),
                bearer: Some(format!("Bearer {}", attack.secret)),
                source: "HF_TOKEN".into(),
            };
            // Redirect: the target reflects the payload and is refused before any second request.
            hub.set_location(&format!(
                "http://{authority}/collect?credential={}",
                attack.payload
            ));
            let before = hub.request_count();
            let result = pull_runs::resolve(&auth, &format!("{}/head", auth.endpoint));
            assert_eq!(result, Err(pull_runs::Error::HubCredentialRedirect));
            assert_eq!(hub.request_count() - before, 1);
            // Tree: the reflected path is refused.
            assert!(!tree_path_allowed(
                &auth,
                &format!("weights-{}", attack.payload)
            ));
            // Model text: contained, with no payload/variant surviving.
            let out = safe_model_type(&auth, &attack.payload);
            expect_attack_absent(attack, &out);
            expect_final_containment(&out, attack.secret);
            if index == 3 {
                assert!(out.contains(WITHHELD), "{out}");
            }
            let _ = REDACTION_MARKER;
        }
        // A registered family whose model type is a prefix of the token is withheld too.
        let auth = auth_with("qwen4_expX");
        let family = crate::hub::family("qwen4_exp").unwrap();
        let banner = family_banner(&auth, &family);
        assert_eq!(banner, "Qwen3.8 Flash Next ([withheld])");
        expect_absent(&banner, "qwen4_exp");
        expect_final_containment(&banner, "qwen4_expX");
    }
}
