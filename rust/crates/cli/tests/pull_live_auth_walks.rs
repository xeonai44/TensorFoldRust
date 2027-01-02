//! Live `pull::run_with` walks for the authenticated pull wiring:
//! `zig/src/cli/pull_auth_test.zig:181` (gated repo with HF_TOKEN, token sent
//! to the hub host and never after the CDN redirect), `:198` (reflected
//! HF_TOKEN/control text through live model_type errors), `:246` (reflected
//! token in a tree path refused before output or URL use), `:266` (gated large
//! file comes down as pieces, each redirected to the CDN without the token),
//! `:289` (gated/private refusals by name, wrong-token naming) and `:423`
//! (endpoint userinfo never appears in connection errors), the live local
//! refusal half of `:383` (a token pull cannot send stops before the hub), plus
//! port-added live companions for `:336` (a token read from `HF_TOKEN_PATH` is
//! trimmed and sent to the hub, and its source path names a wrong-token
//! refusal) and `:223` (a reflected redirect through `pull::run_with`).
//!
//! Labelled adaptations: an in-process `127.0.0.1:0` fake hub replaces the Zig
//! `FakeHub`; Rust `pull::run_with` writes progress and errors to its single
//! writer instead of separate `out`/`err_out`; the direct refused-download
//! halves of `:266`/`:289` go through `pull_meta::send` (the live transport
//! seam) instead of `ranged.fetch`/`single.downloadRetrying`. No external
//! network and no fixture files.

use sha1::Digest as _;
use sha2::Sha256;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;
use tensorfold_native::pull::{self, Sizes};
use tensorfold_native::pull_auth::{Auth, EnvMap};
use tensorfold_native::pull_meta::{self, Error as MetaError};

const TOKEN: &str = "hf_ExampleGatedToken0001";
const WRONG: &str = "hf_ExampleOtherToken0002";
const GATED_SHA: &str = "fffffffffffffffffffffffffffffffffffffff6";
const FLASH_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
const FLASH_WEIGHTS_PATH: &str =
    "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/weights.safetensors";
const CONFIG: &str = "{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 262144}";

struct Request {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

struct Response {
    status: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Response {
    fn status(status: &'static str) -> Response {
        Response {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    fn ok(body: Vec<u8>) -> Response {
        Response {
            status: "200 OK",
            headers: Vec::new(),
            body,
        }
    }

    fn moved(location: String) -> Response {
        Response::status("302 Found").header("Location", location)
    }

    fn header(mut self, name: &str, value: impl Into<String>) -> Response {
        self.headers.push((name.to_string(), value.into()));
        self
    }
}

struct FakeHub {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHub {
    fn start<F>(handler: F) -> FakeHub
    where
        F: Fn(&Request) -> Response + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let handler = Arc::new(handler);
        let thread = std::thread::spawn(move || {
            while !shared_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        serve(&mut stream, &*handler);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        FakeHub {
            port,
            stop,
            thread: Some(thread),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

impl Drop for FakeHub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn serve(stream: &mut TcpStream, handler: &dyn Fn(&Request) -> Response) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
        if buf.len() > 64 << 10 {
            return;
        }
    }
    let head = String::from_utf8_lossy(&buf);
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let method = first.next().unwrap_or("").to_string();
    let target = first.next().unwrap_or("").to_string();
    let path = target.split('?').next().unwrap_or(&target).to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let response = handler(&Request {
        method: method.clone(),
        path,
        headers,
    });
    let mut out = format!(
        "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        response.status,
        response.body.len()
    );
    for (name, value) in &response.headers {
        out.push_str(&format!("{name}: {value}\r\n"));
    }
    out.push_str("\r\n");
    if stream.write_all(out.as_bytes()).is_err() {
        return;
    }
    if method != "HEAD" {
        let _ = stream.write_all(&response.body);
    }
    let _ = stream.flush();
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-pull-live-auth-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }

    fn str(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn git_hex(data: &[u8]) -> String {
    let mut hash = sha1::Sha1::new();
    hash.update(format!("blob {}\0", data.len()).as_bytes());
    hash.update(data);
    hex(&hash.finalize()[..])
}

fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

fn weights() -> Vec<u8> {
    vec![0xA5u8; 5000]
}

fn env(pairs: &[(&str, &str)]) -> EnvMap {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

struct GatedCounts {
    hub_token: AtomicUsize,
    hub_other: AtomicUsize,
    cdn: AtomicUsize,
    cdn_auth: AtomicUsize,
}

fn range_response(request: &Request, body: &[u8]) -> Response {
    let spec = request
        .header("range")
        .and_then(|value| value.strip_prefix("bytes="))
        .unwrap_or("0-");
    let (a, b) = spec.split_once('-').unwrap_or(("0", ""));
    let from = a.parse::<usize>().unwrap_or(0);
    let stop = b
        .parse::<usize>()
        .map(|last| last + 1)
        .unwrap_or(body.len())
        .min(body.len());
    if from >= body.len() || from >= stop {
        return Response::status("416 Range Not Satisfiable");
    }
    let mut response = Response::status("206 Partial Content").header(
        "Content-Range",
        format!("bytes {from}-{}/{length}", stop - 1, length = body.len()),
    );
    response.body = body[from..stop].to_vec();
    response
}

/// Org/Gated's files need the token, its weights redirect to the CDN host;
/// Org/Private is 401; /denied is 403 anywhere.
fn gated_hub() -> (FakeHub, Arc<GatedCounts>) {
    let port_cell = Arc::new(AtomicU16::new(0));
    let port = Arc::clone(&port_cell);
    let counts = Arc::new(GatedCounts {
        hub_token: AtomicUsize::new(0),
        hub_other: AtomicUsize::new(0),
        cdn: AtomicUsize::new(0),
        cdn_auth: AtomicUsize::new(0),
    });
    let seen = Arc::clone(&counts);
    let weights_body = weights();
    let weights_sha = sha256_hex(&weights_body);
    let config_git = git_hex(CONFIG.as_bytes());
    let hub = FakeHub::start(move |request| {
        let path = request.path.as_str();
        let authorization = request.header("authorization");
        let host = request.header("host").unwrap_or("");
        if host.starts_with("localhost:") {
            seen.cdn.fetch_add(1, Ordering::SeqCst);
            if authorization.is_some() {
                seen.cdn_auth.fetch_add(1, Ordering::SeqCst);
                return Response::status("400 Bad Request");
            }
            if path == FLASH_WEIGHTS_PATH && request.method == "GET" {
                return range_response(request, &weights_body);
            }
            return Response::status("404 Not Found");
        }
        let good = authorization == Some(&format!("Bearer {TOKEN}"));
        if good {
            seen.hub_token.fetch_add(1, Ordering::SeqCst);
        } else {
            seen.hub_other.fetch_add(1, Ordering::SeqCst);
        }
        if path == "/denied" {
            return Response::status("403 Forbidden");
        }
        if path.starts_with("/api/models/Org/Private/") {
            return Response::status("401 Unauthorized");
        }
        if path == "/api/models/Org/Gated/revision/main" {
            return Response::ok(format!("{{\"sha\": \"{GATED_SHA}\"}}").into_bytes());
        }
        let tree_path = format!("/api/models/Org/Gated/tree/{GATED_SHA}");
        if path == tree_path {
            let tree = format!(
                "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"1111111111111111111111111111111111111111\",\"path\":\"weights.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{weights_sha}\",\"size\":{}}}}}]",
                CONFIG.len(),
                weights_body.len(),
                weights_body.len()
            );
            return Response::ok(tree.into_bytes());
        }
        let config_path = format!("/Org/Gated/resolve/{GATED_SHA}/config.json");
        let weights_path = format!("/Org/Gated/resolve/{GATED_SHA}/weights.safetensors");
        if path == config_path || path == weights_path {
            if authorization.is_none() {
                return Response::status("401 Unauthorized");
            }
            if !good {
                return Response::status("403 Forbidden");
            }
            if path == config_path {
                return Response::ok(CONFIG.as_bytes().to_vec());
            }
            return Response::moved(format!(
                "http://localhost:{}{FLASH_WEIGHTS_PATH}",
                port.load(Ordering::SeqCst)
            ));
        }
        Response::status("404 Not Found")
    });
    port_cell.store(hub.port, Ordering::SeqCst);
    (hub, counts)
}

fn expect_no_file_holds(dir: &Path, secret: &str) {
    fn walk(dir: &Path, secret: &str, files: &mut usize) {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                walk(&entry.path(), secret, files);
            } else if kind.is_file() {
                *files += 1;
                let bytes = fs::read(entry.path()).unwrap();
                let text = String::from_utf8_lossy(&bytes);
                assert!(
                    !text.contains(secret),
                    "{} holds {secret}",
                    entry.path().display()
                );
            }
        }
    }
    let mut files = 0;
    walk(dir, secret, &mut files);
    assert!(files > 0, "{} has cache files", dir.display());
}

fn snapshot(root: &Path, repo: &str, sha: &str, member: &str) -> Vec<u8> {
    fs::read(root.join(repo).join("snapshots").join(sha).join(member)).unwrap()
}

/// Upstream: `pull_auth_test.zig:181  test "security: a gated repo comes down with HF_TOKEN, sent to the hub's host and never after the CDN redirect"`.
#[test]
fn security_a_gated_repo_comes_down_with_hf_token_sent_to_the_hub_and_never_after_the_cdn_redirect()
{
    let (hub, seen) = gated_hub();
    let scratch = Scratch::new("gated");
    let env = env(&[("HF_ENDPOINT", &hub.endpoint()), ("HF_TOKEN", TOKEN)]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Gated");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 0, "{text}");
    assert_eq!(
        snapshot(
            &scratch.0,
            "models--Org--Gated",
            GATED_SHA,
            "weights.safetensors"
        ),
        weights()
    );
    assert_eq!(
        snapshot(&scratch.0, "models--Org--Gated", GATED_SHA, "config.json"),
        CONFIG.as_bytes()
    );
    assert!(!text.contains(TOKEN), "{text}");
    expect_no_file_holds(&scratch.0, TOKEN);
    assert!(seen.hub_token.load(Ordering::SeqCst) > 0);
    assert_eq!(seen.hub_other.load(Ordering::SeqCst), 0);
    assert_eq!(seen.cdn_auth.load(Ordering::SeqCst), 0);
    assert_eq!(seen.cdn.load(Ordering::SeqCst), 1);
}

/// Upstream: `pull_auth_test.zig:198  test "security: a hub cannot reflect HF_TOKEN or controls through model_type errors"`.
#[test]
fn security_a_hub_cannot_reflect_hf_token_or_controls_through_model_type_errors() {
    let scratch = Scratch::new("reflected-model-type");
    let mut shown = String::new();
    for model_type in [TOKEN.to_string(), format!("{TOKEN}\\u001b[31m")] {
        let config = format!("{{\"model_type\": \"{model_type}\"}}");
        let config_git = git_hex(config.as_bytes());
        let response_config = config.clone();
        let hub = FakeHub::start(move |request| {
            match request.path.as_str() {
            "/api/models/Org/Flash/revision/main" => {
                Response::ok(format!("{{\"sha\":\"{FLASH_SHA}\"}}").into_bytes())
            }
            path if path == format!("/api/models/Org/Flash/tree/{FLASH_SHA}") => {
                Response::ok(
                    format!(
                        "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}}]",
                        response_config.len()
                    )
                    .into_bytes(),
                )
            }
            path if path == format!("/Org/Flash/resolve/{FLASH_SHA}/config.json") => {
                Response::ok(response_config.clone().into_bytes())
            }
            _ => Response::status("404 Not Found"),
        }
        });
        let env = env(&[("HF_ENDPOINT", &hub.endpoint()), ("HF_TOKEN", TOKEN)]);
        let mut out = Vec::new();
        let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Flash");
        let text = String::from_utf8_lossy(&out);
        assert_eq!(code, 1, "{text}");
        shown.push_str(&text);
        shown.push('\n');
    }
    assert!(!shown.contains(TOKEN), "{shown:?}");
    assert!(!shown.contains('\u{1b}'), "{shown:?}");
    assert!(shown.contains("[redacted]"), "{shown:?}");
}

/// Upstream: `pull_auth_test.zig:246  test "security: a reflected hub token in a tree path is refused before output or URL use"`.
#[test]
fn security_a_reflected_hub_token_in_a_tree_path_is_refused_before_output_or_url_use() {
    let secret_seen = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&secret_seen);
    let config_git = git_hex(CONFIG.as_bytes());
    let token_path = TOKEN.to_string();
    let hub = FakeHub::start(move |request| {
        if request.path.contains(TOKEN) {
            seen.fetch_add(1, Ordering::SeqCst);
            return Response::ok(Vec::new());
        }
        match request.path.as_str() {
            "/api/models/Org/Flash/revision/main" => {
                Response::ok(format!("{{\"sha\":\"{FLASH_SHA}\"}}").into_bytes())
            }
            path if path == format!("/api/models/Org/Flash/tree/{FLASH_SHA}") => Response::ok(
                format!(
                    "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"path\":\"{token_path}\",\"size\":0}}]",
                    CONFIG.len()
                )
                .into_bytes(),
            ),
            _ => Response::status("404 Not Found"),
        }
    });
    let scratch = Scratch::new("reflected-tree");
    let env = env(&[("HF_ENDPOINT", &hub.endpoint()), ("HF_TOKEN", TOKEN)]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Flash");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(!text.contains(TOKEN), "{text}");
    assert_eq!(secret_seen.load(Ordering::SeqCst), 0);
}

/// Upstream: `pull_auth_test.zig:266  test "a gated repo's large file comes down as pieces, each redirected to the CDN without the token"`.
#[test]
fn a_gated_repos_large_file_comes_down_as_pieces_each_redirected_to_the_cdn_without_the_token() {
    let (hub, seen) = gated_hub();
    let scratch = Scratch::new("gated-pieces");
    let env = env(&[("HF_ENDPOINT", &hub.endpoint()), ("HF_TOKEN", TOKEN)]);
    let mut out = Vec::new();
    let code = pull::run_with_sizes(
        &mut out,
        Some(&env),
        Some(scratch.str()),
        "Org/Gated",
        Sizes {
            threshold: 4096,
            piece: 1250,
        },
    );
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 0, "{text}");
    assert_eq!(
        snapshot(
            &scratch.0,
            "models--Org--Gated",
            GATED_SHA,
            "weights.safetensors"
        ),
        weights()
    );
    assert_eq!(
        snapshot(&scratch.0, "models--Org--Gated", GATED_SHA, "config.json"),
        CONFIG.as_bytes()
    );
    assert!(!text.contains(TOKEN), "{text}");
    expect_no_file_holds(&scratch.0, TOKEN);
    assert_eq!(
        seen.cdn.load(Ordering::SeqCst),
        4,
        "four pieces, four redirects"
    );
    assert_eq!(seen.cdn_auth.load(Ordering::SeqCst), 0);
    assert!(seen.hub_token.load(Ordering::SeqCst) > 0);
    assert_eq!(seen.hub_other.load(Ordering::SeqCst), 0);
    // A piece the hub refuses is not asked for again.
    let before = seen.hub_other.load(Ordering::SeqCst);
    let public_hub = Auth {
        endpoint: hub.endpoint(),
        ..Auth::default()
    };
    let url = format!(
        "{}/Org/Gated/resolve/{GATED_SHA}/weights.safetensors",
        hub.endpoint()
    );
    let result = pull_meta::send(&public_hub, "GET", &url, &[], None);
    assert!(matches!(result, Err(MetaError::HubDenied)));
    assert_eq!(seen.hub_other.load(Ordering::SeqCst), before + 1);
}

/// Upstream: `pull_auth_test.zig:289  test "security: a gated or private repo is refused by name, and a token without access is called that"`.
#[test]
fn security_a_gated_or_private_repo_is_refused_by_name_and_a_token_without_access_is_called_that() {
    let (hub, seen) = gated_hub();
    let scratch = Scratch::new("refused");
    let anonymous = env(&[("HF_ENDPOINT", &hub.endpoint())]);
    for repo in ["Org/Gated", "Org/Private"] {
        let mut out = Vec::new();
        let code = pull::run_with(&mut out, Some(&anonymous), Some(scratch.str()), repo);
        let text = String::from_utf8_lossy(&out);
        assert_eq!(code, 1, "{text}");
        assert!(
            text.contains(&format!(
                "{repo} was refused: it is gated or private, or no repo has that name"
            )),
            "{text}"
        );
        assert!(text.contains("accept its terms on 127.0.0.1"), "{text}");
        assert!(
            text.contains("set HF_TOKEN or log in with `hf auth login`"),
            "{text}"
        );
    }
    let other = env(&[("HF_ENDPOINT", &hub.endpoint()), ("HF_TOKEN", WRONG)]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&other), Some(scratch.str()), "Org/Gated");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains("Org/Gated is gated or private, and the token from HF_TOKEN lacks access"),
        "{text}"
    );
    assert!(!text.contains(WRONG), "{text}");
    // each gated refusal took the revision, the tree and config.json; the
    // private one its revision; none the CDN
    assert_eq!(seen.hub_other.load(Ordering::SeqCst), 7);
    assert_eq!(seen.cdn.load(Ordering::SeqCst), 0);
    // a download the hub refuses is not tried again
    let before = seen.hub_other.load(Ordering::SeqCst);
    let public_hub = Auth {
        endpoint: hub.endpoint(),
        ..Auth::default()
    };
    let url = format!(
        "{}/Org/Gated/resolve/{GATED_SHA}/config.json",
        hub.endpoint()
    );
    let result = pull_meta::send(&public_hub, "GET", &url, &[], None);
    assert!(matches!(result, Err(MetaError::HubDenied)));
    assert_eq!(seen.hub_other.load(Ordering::SeqCst), before + 1);
    assert_eq!(seen.hub_other.load(Ordering::SeqCst), 8);
}

/// Upstream: `pull_auth_test.zig:423  test "security: endpoint userinfo never appears in connection errors"`.
#[test]
fn security_endpoint_userinfo_never_appears_in_connection_errors() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let user = "fixture-endpoint-user";
    let password = "fixture-endpoint-password";
    let scratch = Scratch::new("userinfo");
    let env = env(&[(
        "HF_ENDPOINT",
        &format!("http://{user}:{password}@127.0.0.1:{port}"),
    )]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Name");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    for secret in [user, password] {
        assert!(!text.contains(secret), "{text}");
    }
    assert!(text.contains("HF_ENDPOINT"), "{text}");
}

/// Port-added live companion to `pull_auth_test.zig:223`: a reflected hub
/// token in a redirect is refused by `pull::run_with` before the collector is
/// requested and without echoing the token.
#[test]
fn port_added_live_pull_refuses_a_reflected_redirect_before_collecting() {
    let collected = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&collected);
    let hub = FakeHub::start(move |request| {
        if request.path == "/api/models/Org/Flash/revision/main" {
            return Response::moved(format!("/collect?credential={TOKEN}"));
        }
        if request.path.starts_with("/collect") {
            seen.fetch_add(1, Ordering::SeqCst);
            return Response::ok(b"{}".to_vec());
        }
        Response::status("404 Not Found")
    });
    let scratch = Scratch::new("reflect-redirect-live");
    let env = env(&[("HF_ENDPOINT", &hub.endpoint()), ("HF_TOKEN", TOKEN)]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Flash");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(!text.contains(TOKEN), "{text}");
    assert_eq!(collected.load(Ordering::SeqCst), 0);
}

/// Upstream: `pull_auth_test.zig:383  test "security: a token pull cannot send is refused by its source, and never shown"` (the final live `pull.run` refusal half).
#[test]
fn security_a_token_pull_cannot_send_is_refused_before_any_hub_request() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let scratch = Scratch::new("unsendable-live");
    let env = env(&[
        ("HF_ENDPOINT", &format!("http://127.0.0.1:{port}")),
        ("HF_TOKEN", "hf_Example Spaced"),
    ]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Name");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("in HF_TOKEN has a space"), "{text}");
    assert!(!text.contains("hf_Example"), "{text}");
    assert!(!text.contains("unreachable"), "{text}");
}

/// Port-added live companion to `pull_auth_test.zig:336`: a token read from
/// `HF_TOKEN_PATH` (after a blank `HF_TOKEN`) is trimmed and sent to the hub.
#[test]
fn port_added_live_pull_sends_a_token_trimmed_from_hf_token_path() {
    const FILE_TOKEN: &str = "hf_FromTokenPath0001";
    let seen = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&seen);
    let config_git = git_hex(CONFIG.as_bytes());
    let hub = FakeHub::start(move |request| {
        let want = format!("Bearer {FILE_TOKEN}");
        if request.header("authorization") != Some(want.as_str()) {
            return Response::status("401 Unauthorized");
        }
        match request.path.as_str() {
            "/api/models/Org/Flash/revision/main" => {
                counted.fetch_add(1, Ordering::SeqCst);
                Response::ok(format!("{{\"sha\":\"{FLASH_SHA}\"}}").into_bytes())
            }
            path if path == format!("/api/models/Org/Flash/tree/{FLASH_SHA}") => {
                Response::ok(
                    format!(
                        "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}}]",
                        CONFIG.len()
                    )
                    .into_bytes(),
                )
            }
            path if path == format!("/Org/Flash/resolve/{FLASH_SHA}/config.json") => {
                Response::ok(CONFIG.as_bytes().to_vec())
            }
            _ => Response::status("404 Not Found"),
        }
    });
    let secrets = Scratch::new("token-path-home");
    let token_path = secrets.0.join("token");
    fs::write(&token_path, format!("  {FILE_TOKEN}\n")).unwrap();
    let token_path = token_path.to_string_lossy().into_owned();
    let scratch = Scratch::new("token-path-cache");
    let env = env(&[
        ("HF_ENDPOINT", &hub.endpoint()),
        ("HF_TOKEN", " \t\n"),
        ("HF_TOKEN_PATH", &token_path),
    ]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Flash");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 0, "{text}");
    assert_eq!(
        snapshot(&scratch.0, "models--Org--Flash", FLASH_SHA, "config.json"),
        CONFIG.as_bytes()
    );
    assert!(seen.load(Ordering::SeqCst) > 0);
    assert!(!text.contains(FILE_TOKEN), "{text}");
    expect_no_file_holds(&scratch.0, FILE_TOKEN);
}

/// Port-added live companion to `pull_auth_test.zig:336`: a refusal names the
/// token file it came from, never the token.
#[test]
fn port_added_live_token_file_source_names_a_wrong_token_refusal() {
    const FILE_TOKEN: &str = "hf_ExampleWrongFile0003";
    let hub = FakeHub::start(|request| match request.path.as_str() {
        "/api/models/Org/Gated/revision/main" => Response::status("403 Forbidden"),
        _ => Response::status("404 Not Found"),
    });
    let secrets = Scratch::new("token-source-refusal");
    let token_path = secrets.0.join("token");
    fs::write(&token_path, format!("{FILE_TOKEN}\n")).unwrap();
    let token_path = token_path.to_string_lossy().into_owned();
    let scratch = Scratch::new("token-source-refusal-cache");
    let env = env(&[
        ("HF_ENDPOINT", &hub.endpoint()),
        ("HF_TOKEN_PATH", &token_path),
    ]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Gated");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains(&format!(
            "Org/Gated is gated or private, and the token from {token_path} lacks access"
        )),
        "{text}"
    );
    assert!(!text.contains(FILE_TOKEN), "{text}");
}
