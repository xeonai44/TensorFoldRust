//! Opt-in uploads: login, stored credentials, the public-checkpoint check and
//! the submission.
//!
//! Port of `zig/src/server/benchmark_upload.zig` (267 lines).

use crate::benchmark_check::{self, Mode};
use crate::benchmark_receipt;
use crate::benchmark_stream::{self, Fetch, FetchFailed};
use crate::benchmark_suite;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Upstream: `benchmark_upload.zig:10  pub const default_api`.
pub const DEFAULT_API: &str = "https://tensorfold.dev/api/benchmarks/v1";
/// Upstream: `benchmark_upload.zig:11  pub const hf_models`.
pub const HF_MODELS: &str = "https://huggingface.co/api/models/";

/// Enabled only in a release coordinated with the receiver's v2 validation and separate rankings.
///
/// Upstream: `benchmark_upload.zig:14  pub const v2_submissions_enabled`.
pub const V2_SUBMISSIONS_ENABLED: bool = false;
/// Upstream: `benchmark_upload.zig:15  pub const v2_disabled`.
pub const V2_DISABLED: &str = "community-v2 submissions are disabled until the client and receiver both support v2; the receipt remains local";

/// Upstream: `benchmark_upload.zig:17  pub fn publicationAllowed`.
pub fn publication_allowed(v: &Value, problem: &mut String) -> bool {
    let Some(suite) = v.get("suite") else {
        return true;
    };
    if !V2_SUBMISSIONS_ENABLED
        && crate::json::str_or(suite.get("id")) == benchmark_suite::ID
    {
        *problem = V2_DISABLED.into();
        return false;
    }
    true
}

/// ``api`` is an ``apiUrl`` result; ``hf_base`` is a test seam; ``home`` holds ``.tensorfold/benchmarks``.
///
/// Upstream: `benchmark_upload.zig:27  pub const Options`.
#[derive(Clone, Debug)]
pub struct Options {
    pub api: String,
    pub hf_base: String,
    pub environ: BTreeMap<String, String>,
    pub home: PathBuf,
    pub now_ms: i64,
}

impl Options {
    pub fn new(api: &str, environ: BTreeMap<String, String>, home: &Path, now_ms: i64) -> Options {
        Options {
            api: api.to_string(),
            hf_base: HF_MODELS.to_string(),
            environ,
            home: home.to_path_buf(),
            now_ms,
        }
    }
}

/// Upstream: `benchmark_upload.zig:29  pub const Ack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ack {
    pub id: String,
    pub status: String,
    pub results_url: Option<String>,
}

/// The receiver's API URL: no credentials, query or fragment; HTTPS, or HTTP to a loopback host; no trailing slash.
///
/// Upstream: `benchmark_upload.zig:32  pub fn apiUrl`.
pub fn api_url(text: &str, problem: &mut String) -> Option<String> {
    let Some(u) = benchmark_stream::split_url(text) else {
        *problem = "The upload API URL must not contain credentials, a query or a fragment".into();
        return None;
    };
    // split_url accepts empty ? or # trailers; those are empty and allowed.
    let https = u.scheme == "https";
    if !https && !(u.scheme == "http" && loopback(&u.host)) {
        *problem = "Benchmark uploads require HTTPS, except for loopback development servers".into();
        return None;
    }
    Some(text.trim_end_matches('/').to_string())
}

/// ``localhost`` or a loopback IP literal.
///
/// Upstream: `benchmark_upload.zig:49  pub fn loopback`.
pub fn loopback(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let trimmed = host.trim_matches(|c| c == '[' || c == ']');
    let Ok(ip) = trimmed.parse::<std::net::IpAddr>() else {
        return false;
    };
    match ip {
        std::net::IpAddr::V4(v4) => v4.octets()[0] == 127,
        std::net::IpAddr::V6(v6) => v6.segments() == [0, 0, 0, 0, 0, 0, 0, 1],
    }
}

/// The receiver's own token rule: 32 to 256 of ``[A-Za-z0-9_-]``.
///
/// Upstream: `benchmark_upload.zig:59  pub fn tokenOk`.
pub fn token_ok(text: &str) -> bool {
    (32..=256).contains(&text.len())
        && text
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == b'_' || ch == b'-')
}

fn auth_path(home: &Path) -> PathBuf {
    home.join(".tensorfold").join("benchmarks").join("auth.json")
}

/// The upload token: ``TENSORFOLD_BENCHMARK_TOKEN``, else the private auth file bound to this API.
///
/// Upstream: `benchmark_upload.zig:70  pub fn credential`.
pub fn credential(o: &Options, problem: &mut String) -> Option<String> {
    if let Some(t) = o.environ.get("TENSORFOLD_BENCHMARK_TOKEN") {
        if !t.is_empty() {
            if token_ok(t) {
                return Some(t.clone());
            }
            *problem = "Invalid benchmark upload token".into();
            return None;
        }
    }
    let path = auth_path(&o.home);
    let meta = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(_) => {
            *problem = "An upload token is required; run tensorfold benchmark login".into();
            return None;
        }
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            *problem = "Upload credentials have broad file permissions; run benchmark login again".into();
            return None;
        }
    }
    *problem = "Invalid benchmark credentials".into();
    if meta.len() > 4096 {
        return None;
    }
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(_) => return None,
    };
    let v = match crate::json_parse::parse(&bytes) {
        Ok(v) => v,
        Err(_) => {
            *problem = "An upload token is required; run tensorfold benchmark login".into();
            return None;
        }
    };
    let obj = v.as_object()?;
    if obj.len() != 2 || !obj.contains_key("api") || !obj.contains_key("token") {
        return None;
    }
    let api = obj.get("api").and_then(Value::as_str);
    if api != Some(o.api.as_str()) {
        *problem =
            "Upload credentials belong to a different API URL; log in to this receiver first".into();
        return None;
    }
    let Some(token) = obj.get("token").and_then(Value::as_str) else {
        *problem = "Invalid benchmark upload token".into();
        return None;
    };
    if !token_ok(token) {
        *problem = "Invalid benchmark upload token".into();
        return None;
    }
    Some(token.to_string())
}

/// Checks ``token`` with the receiver, then stores it 0600 beside the API it belongs to; the display name.
///
/// Upstream: `benchmark_upload.zig:109  pub fn login`.
pub fn login(o: &Options, token: &str, problem: &mut String) -> Option<String> {
    if !token_ok(token) {
        *problem = "Invalid benchmark upload token".into();
        return None;
    }
    let profile = request(o, "GET", "/me", token, None, problem)?;
    let path = auth_path(&o.home);
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let temp = dir.join(format!(".auth-{}", benchmark_receipt::random_hex()));
    *problem = "Could not store the upload credentials; check the TensorFold directory permissions".into();
    if std::fs::create_dir_all(dir).is_err() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    let mut stored = Map::new();
    stored.insert("api".into(), Value::String(o.api.clone()));
    stored.insert("token".into(), Value::String(token.to_string()));
    let text = crate::json::stringify(&Value::Object(stored), &crate::json_write::Options::default());
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let Ok(mut file) = options.open(&temp) else {
        return None;
    };
    let written = file.write_all(text.as_bytes()).is_ok();
    drop(file);
    if !written || std::fs::rename(&temp, &path).is_err() {
        let _ = std::fs::remove_file(&temp);
        return None;
    }
    problem.clear();
    match profile.get("display_name") {
        Some(Value::String(s)) => Some(s.clone()),
        _ => Some("contributor".into()),
    }
}

/// Upstream: `benchmark_upload.zig:139  pub fn logout`.
pub fn logout(home: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(auth_path(home)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// One receiver exchange; only fixed texts are reported, never the receiver's body.
///
/// Upstream: `benchmark_upload.zig:151  fn request`.
fn request(
    o: &Options,
    method: &str,
    route: &str,
    token: &str,
    body: Option<&[u8]>,
    problem: &mut String,
) -> Option<Value> {
    let url = format!("{}{}", o.api, route);
    let got = benchmark_stream::fetch(&Fetch {
        method,
        url: &url,
        body,
        token: Some(token),
        legacy_key: false,
        limit: benchmark_receipt::MAX_BYTES,
        timeout_s: 30.0,
        agent: benchmark_stream::USER_AGENT,
    });
    match got.failed {
        FetchFailed::Network | FetchFailed::Deadline => {
            *problem = "Could not reach the benchmark receiver; your local receipt is saved".into();
            return None;
        }
        FetchFailed::Stopped => {
            problem.clear();
            return None;
        }
        FetchFailed::None | FetchFailed::TooLarge => {}
    }
    if !(200..300).contains(&got.status) {
        *problem = match got.status {
            401 => "Upload token was refused; run tensorfold benchmark login again".into(),
            403 => "This contributor cannot upload results".into(),
            404 => "The benchmark receiver is not available at that API URL".into(),
            409 => "A different receipt already uses this run identifier".into(),
            413 => "The benchmark receipt is too large".into(),
            429 => "Upload quota reached; retry later".into(),
            503 => "The benchmark receiver is not configured yet".into(),
            code => format!("Benchmark receiver refused the request, HTTP {code}"),
        };
        return None;
    }
    *problem = if !got.json_type {
        "The benchmark receiver returned a non-JSON response".into()
    } else if got.failed == FetchFailed::TooLarge {
        "Benchmark receiver response is too large".into()
    } else {
        "Benchmark receiver returned invalid JSON".into()
    };
    if !got.json_type || got.failed == FetchFailed::TooLarge {
        return None;
    }
    let Ok(v) = crate::json_parse::parse(&got.body) else {
        return None;
    };
    if !v.is_object() {
        *problem = "Benchmark receiver returned an invalid response".into();
        return None;
    }
    Some(v)
}

/// The board's rules, then an unauthenticated Hugging Face lookup proving the model (and drafter) public.
///
/// Upstream: `benchmark_upload.zig:194  pub fn verifyPublic`.
pub fn verify_public(o: &Options, v: &Value, problem: &mut String) -> bool {
    if !benchmark_check::receipt(v, Mode::Publish, o.now_ms, problem) {
        return false;
    }
    if !publication_allowed(v, problem) {
        return false;
    }
    let m = v.get("model").expect("a checked receipt has a model");
    for r in [m.get("repo_id"), m.get("drafter_repo_id")] {
        let Some(repo) = r.and_then(Value::as_str) else {
            continue;
        };
        if repo.is_empty() {
            continue;
        }
        let url = format!("{}{repo}", o.hf_base);
        let got = benchmark_stream::fetch(&Fetch::get(&url, 256 << 10, 15.0));
        *problem = "Could not reach huggingface.co to verify public checkpoint metadata; the receipt remains local".into();
        match got.failed {
            FetchFailed::Network | FetchFailed::Deadline => return false,
            FetchFailed::Stopped => {
                problem.clear();
                return false;
            }
            FetchFailed::None | FetchFailed::TooLarge => {}
        }
        *problem = "Only publicly accessible Hugging Face checkpoint IDs can be published".into();
        if !(200..300).contains(&got.status) {
            return false;
        }
        *problem = "Public checkpoint metadata could not be verified".into();
        if !got.json_type || got.failed == FetchFailed::TooLarge {
            return false;
        }
        let Ok(info) = crate::json_parse::parse(&got.body) else {
            *problem = "Could not verify public checkpoint metadata; the receipt remains local".into();
            return false;
        };
        let private = info.get("private");
        *problem = "Only publicly accessible Hugging Face checkpoint IDs can be published".into();
        if private != Some(&Value::Bool(false)) {
            return false;
        }
    }
    problem.clear();
    true
}

/// Verifies again, then posts the canonical receipt with the contributor token; the receiver's acknowledgement.
///
/// Upstream: `benchmark_upload.zig:234  pub fn upload`.
pub fn upload(o: &Options, v: &Value, problem: &mut String) -> Option<Ack> {
    if !verify_public(o, v, problem) {
        return None;
    }
    let token = credential(o, problem)?;
    let bytes = benchmark_receipt::canonical(v);
    if bytes.len() > benchmark_receipt::MAX_BYTES {
        *problem = "Upload exceeds 1 MiB".into();
        return None;
    }
    let result = request(o, "POST", "/submissions", &token, Some(&bytes), problem)?;
    let id = result.get("id").and_then(Value::as_str);
    let status = crate::json::str_or(result.get("status"));
    if id.is_none() || (status != "pending" && status != "approved") {
        *problem = "Benchmark receiver did not acknowledge a valid submission".into();
        return None;
    }
    let link = result.get("results_url");
    let results_url = link
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some(Ack {
        id: id.unwrap_or("").to_string(),
        status: status.to_string(),
        results_url,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `benchmark_upload_test.zig:253  test "upload URLs need
    /// HTTPS unless loopback, and no credentials, query or fragment"`.
    #[test]
    fn upload_urls_need_https_unless_loopback_and_no_credentials_query_or_fragment() {
        let mut problem = String::new();
        assert_eq!(
            api_url("https://tensorfold.dev/api/benchmarks/v1/", &mut problem).as_deref(),
            Some("https://tensorfold.dev/api/benchmarks/v1")
        );
        for ok in [
            "http://127.0.0.1:9/api",
            "http://localhost:9",
            "http://[::1]:9/x",
        ] {
            assert!(api_url(ok, &mut problem).is_some(), "{ok}");
        }
        for bad in ["http://example.test/api", "http://192.0.2.1/api"] {
            assert!(api_url(bad, &mut problem).is_none());
            assert_eq!(
                problem,
                "Benchmark uploads require HTTPS, except for loopback development servers"
            );
        }
        for bad in [
            "https://u:p@example.test",
            "https://example.test/?k=v",
            "https://example.test/#f",
            "not a url",
        ] {
            assert!(api_url(bad, &mut problem).is_none(), "{bad}");
        }
    }

    /// Upstream: `benchmark_upload_test.zig:264  test "tokens follow the receiver's rule"`.
    #[test]
    fn tokens_follow_the_receivers_rule() {
        assert!(token_ok("synthetic-contributor-token-0001"));
        assert!(token_ok(
            "tfp_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ));
        assert!(!token_ok("short"));
        assert!(!token_ok("synthetic.contributor.token.0001"));
        assert!(!token_ok("synthetic contributor token 0001"));
    }

    /// Upstream: `benchmark_publication_test.zig` — community-v2 publication is
    /// refused before credentials or network. Port-added focused check.
    #[test]
    fn publication_allowed_refuses_community_v2() {
        let mut problem = String::new();
        let v = serde_json::json!({"suite": {"id": benchmark_suite::ID}});
        assert!(!publication_allowed(&v, &mut problem));
        assert_eq!(problem, V2_DISABLED);
        assert!(publication_allowed(
            &serde_json::json!({"suite": {"id": benchmark_suite::LEGACY_ID}}),
            &mut problem
        ));
        assert!(publication_allowed(&serde_json::json!({}), &mut problem));
    }
    const TOKEN: &str = "synthetic-contributor-token-0001";
    const NOW_MS: i64 = 1_767_225_600_000 + 60_000;

    fn world(tag: &str) -> (PathBuf, BTreeMap<String, String>) {
        let home = crate::benchmark_receipt::test_support::tmp_dir(tag);
        (home, BTreeMap::new())
    }

    /// Upstream: `benchmark_upload_test.zig:30  test "login stores the token
    /// 0600 for its API, never shows it, and logout removes it"`.
    #[test]
    fn login_stores_the_token_0600_for_its_api_never_shows_it_and_logout_removes_it() {
        use crate::benchmark_fake::{json_reply, Fake, Route};
        let (home, env) = world("login");
        let f = Fake::start(vec![Route::new(
            "GET",
            "/me",
            vec![json_reply("200 OK", "{\"display_name\": \"example-contributor\"}")],
        )]);
        let o = Options::new(&f.url(""), env, &home, NOW_MS);
        let mut problem = String::new();
        assert_eq!(
            login(&o, TOKEN, &mut problem).as_deref(),
            Some("example-contributor")
        );
        assert_eq!(
            f.header(0, "authorization").as_deref(),
            Some(format!("Bearer {TOKEN}").as_bytes())
        );
        let path = auth_path(&home);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let st = std::fs::metadata(&path).unwrap();
            assert_eq!(st.permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!("{{\"api\": \"{}\", \"token\": \"{TOKEN}\"}}", o.api)
        );
        assert_eq!(
            credential(&o, &mut problem).as_deref(),
            Some(TOKEN)
        );
        logout(&home).unwrap();
        logout(&home).unwrap();
        assert!(std::fs::metadata(&path).is_err());
        assert!(login(&o, "short-token", &mut problem).is_none());
        assert_eq!(problem, "Invalid benchmark upload token");
        f.stop();
        let _ = std::fs::remove_dir_all(&home);
    }

    /// Upstream: `benchmark_upload_test.zig:56  test "stored credentials
    /// refuse broad permissions, another receiver and a malformed file"`.
    #[test]
    fn stored_credentials_refuse_broad_permissions_another_receiver_and_a_malformed_file() {
        let (home, env) = world("cred");
        let path = auth_path(&home);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let o = Options::new("https://example.test/api", env, &home, NOW_MS);
        let mut problem = String::new();
        assert!(credential(&o, &mut problem).is_none());
        assert_eq!(
            problem,
            "An upload token is required; run tensorfold benchmark login"
        );
        let body = format!("{{\"api\": \"https://example.test/api\", \"token\": \"{TOKEN}\"}}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let cases: [(&str, u32, &str, &str); 3] = [
                (&body, 0o644, "https://example.test/api", "broad file permissions"),
                (&body, 0o600, "https://another.example.test/api", "different API"),
                ("[]", 0o600, "https://example.test/api", "Invalid benchmark credentials"),
            ];
            for (text, mode, api, want) in cases {
                std::fs::write(&path, text).unwrap();
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
                let mut with = o.clone();
                with.api = api.to_string();
                assert!(credential(&with, &mut problem).is_none());
                assert!(problem.contains(want), "{problem} !contains {want}");
            }
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    /// Upstream: `benchmark_upload_test.zig:85  test "a refused upload
    /// shows a fixed text and never the receiver's, and a redirect is not
    /// followed"`.
    #[test]
    fn a_refused_upload_shows_a_fixed_text_and_never_the_receivers_and_a_redirect_is_not_followed() {
        use crate::benchmark_fake::{json_reply, Fake, Route, Write};
        let (home, mut env) = world("refused");
        env.insert("TENSORFOLD_BENCHMARK_TOKEN".into(), TOKEN.into());
        let public = json_reply("200 OK", "{\"private\": false}");
        let f = Fake::start(vec![
            Route::new("GET", "/api/models/example-org/test-model", vec![public]),
            Route::new(
                "POST",
                "/submissions",
                vec![
                    json_reply(
                        "401 Unauthorized",
                        "{\"error\": {\"message\": \"private upstream details must not be printed\"}}",
                    ),
                    vec![Write::new(
                        "HTTP/1.1 307 Temporary Redirect\r\nLocation: /untrusted-destination\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )],
                    json_reply(
                        "202 Accepted",
                        "{\"id\": \"synthetic-submission\", \"status\": \"pending\", \"results_url\": null}",
                    ),
                ],
            ),
        ]);
        let o = Options {
            api: f.url(""),
            hf_base: f.url("/api/models/"),
            environ: env,
            home: home.clone(),
            now_ms: NOW_MS,
        };
        let v = crate::benchmark_receipt::test_support::legacy();
        let mut problem = String::new();
        assert!(upload(&o, &v, &mut problem).is_none());
        assert_eq!(
            problem,
            "Upload token was refused; run tensorfold benchmark login again"
        );
        assert!(upload(&o, &v, &mut problem).is_none());
        assert_eq!(problem, "Benchmark receiver refused the request, HTTP 307");
        let ack = upload(&o, &v, &mut problem).expect("ack");
        assert!(ack.id == "synthetic-submission" && ack.status == "pending" && ack.results_url.is_none());
        let mut posts = 0usize;
        for i in 0..f.count() {
            let req = f.request(i);
            if req.method == "POST" {
                posts += 1;
                assert_eq!(req.path, "/submissions");
                assert_eq!(
                    f.header(i, "authorization").as_deref(),
                    Some(format!("Bearer {TOKEN}").as_bytes())
                );
                assert_eq!(req.body, benchmark_receipt::canonical(&v));
            }
        }
        assert_eq!(posts, 3);
        f.stop();
        let _ = std::fs::remove_dir_all(&home);
    }

    /// Upstream: `benchmark_upload_test.zig:122  test "only a public
    /// checkpoint passes, checked without credentials for the model and the drafter"`.
    #[test]
    fn only_a_public_checkpoint_passes_checked_without_credentials_for_the_model_and_the_drafter() {
        use crate::benchmark_fake::{json_reply, Fake, Route, Write};
        let (home, mut env) = world("public");
        env.insert("HF_TOKEN".into(), "synthetic-hf-token-not-forwarded".into());
        let f = Fake::start(vec![
            Route::new(
                "GET",
                "/api/models/example-org/test-model",
                vec![
                    vec![Write::new(
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 15\r\nConnection: close\r\n\r\nprivate details",
                    )],
                    json_reply("200 OK", "{\"private\": true}"),
                    json_reply("200 OK", "{}"),
                    json_reply("200 OK", "{\"private\": false}"),
                ],
            ),
            Route::new(
                "GET",
                "/api/models/example-org/test-draft",
                vec![json_reply("200 OK", "{\"private\": false}")],
            ),
        ]);
        let o = Options {
            api: f.url(""),
            hf_base: f.url("/api/models/"),
            environ: env,
            home: home.clone(),
            now_ms: NOW_MS,
        };
        let mut v = crate::benchmark_receipt::test_support::legacy();
        let mut problem = String::new();
        for _ in 0..3 {
            assert!(!verify_public(&o, &v, &mut problem));
            assert_eq!(
                problem,
                "Only publicly accessible Hugging Face checkpoint IDs can be published"
            );
        }
        crate::benchmark_receipt::test_support::set(
            &mut v,
            &["model", "drafter_repo_id"],
            Some("\"example-org/test-draft\""),
        );
        assert!(verify_public(&o, &v, &mut problem));
        assert_eq!(f.count(), 5);
        for i in 0..f.count() {
            assert!(f.header(i, "authorization").is_none());
            assert!(f.header(i, "cookie").is_none());
            assert_eq!(f.request(i).method, "GET");
        }
        assert_eq!(f.request(4).path, "/api/models/example-org/test-draft");
        f.stop();
        let _ = std::fs::remove_dir_all(&home);
    }

    /// Upstream: `benchmark_upload_test.zig:157  test "the receiver's reply
    /// may be 1 MiB and not one byte more"`.
    #[test]
    fn the_receivers_reply_may_be_1_mib_and_not_one_byte_more() {
        use crate::benchmark_fake::{json_reply, Fake, Route};
        let (home, env) = world("big");
        let head = "{\"display_name\": \"big\", \"pad\": \"";
        let mut bodies = Vec::new();
        for size in [
            benchmark_receipt::MAX_BYTES,
            benchmark_receipt::MAX_BYTES + 1,
        ] {
            let mut text = vec![b'x'; size];
            text[..head.len()].copy_from_slice(head.as_bytes());
            let tail = b"\"}";
            let at = size - tail.len();
            text[at..].copy_from_slice(tail);
            bodies.push(json_reply("200 OK", &String::from_utf8(text).unwrap()));
        }
        let f = Fake::start(vec![Route::new("GET", "/me", bodies)]);
        let o = Options::new(&f.url(""), env, &home, NOW_MS);
        let mut problem = String::new();
        assert_eq!(login(&o, TOKEN, &mut problem).as_deref(), Some("big"));
        assert!(login(&o, TOKEN, &mut problem).is_none());
        assert_eq!(problem, "Benchmark receiver response is too large");
        f.stop();
        let _ = std::fs::remove_dir_all(&home);
    }

    /// Upstream: `benchmark_upload_test.zig:182  test "proxy variables are
    /// never used, so the token cannot reach a proxy in clear text"` — the
    /// port never reads proxy variables and sends no HTTPS request at all.
    #[test]
    fn proxy_variables_are_never_used_so_the_token_cannot_reach_a_proxy_in_clear_text() {
        use crate::benchmark_fake::{json_reply, Fake, Route};
        let (home, mut env) = world("proxy");
        let closed = Fake::start(vec![]);
        let dead_port = closed.port;
        closed.stop();
        let api = format!("https://0.0.0.0:{dead_port}/api");
        let f = Fake::start(vec![
            Route::new("CONNECT", &format!("0.0.0.0:{dead_port}"), vec![]),
            Route::new("GET", &format!("{api}/me"), vec![json_reply("200 OK", "{\"display_name\": \"proxy\"}")]),
        ]);
        for k in [
            "https_proxy",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
            "http_proxy",
            "HTTP_PROXY",
        ] {
            env.insert(k.into(), f.url(""));
        }
        let o = Options {
            api: api.clone(),
            hf_base: format!("https://0.0.0.0:{dead_port}/api/models/"),
            environ: env,
            home: home.clone(),
            now_ms: NOW_MS,
        };
        let mut problem = String::new();
        assert!(login(&o, TOKEN, &mut problem).is_none());
        assert_eq!(
            problem,
            "Could not reach the benchmark receiver; your local receipt is saved"
        );
        assert!(!verify_public(
            &o,
            &crate::benchmark_receipt::test_support::legacy(),
            &mut problem
        ));
        assert_eq!(
            problem,
            "Could not reach huggingface.co to verify public checkpoint metadata; the receipt remains local"
        );
        assert_eq!(f.count(), 0);
        f.stop();
        let _ = std::fs::remove_dir_all(&home);
    }

}
