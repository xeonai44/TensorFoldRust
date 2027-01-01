//! Loopback fake-hub walks for the two remaining host-safe `pull_auth_test`
//! walks: a hub redirect keeps the token only on the endpoint's own origin
//! while another host's 403 is not a refusal, and an EXLR8 node's whole files
//! of a gated repo resolve with the token on the hub and come from the CDN
//! without it.
//!
//! Mirrors `zig/src/cli/pull_auth_test.zig:463` and `:491` over the existing
//! host seams (`pull_meta::send` and `pull_exlr8::fetch_whole`). Only
//! `127.0.0.1:0` loopback listeners are used; no external network, no fixture
//! files. The live `pull.rs` driver is concurrently reserved and untouched.

use sha1::Digest as _;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;
use tensorfold_native::pull_auth::Auth;
use tensorfold_native::pull_exlr8::{self, Entry};
use tensorfold_native::pull_meta::{self, Error as MetaError};

const TOKEN: &str = "hf_ExampleGatedToken0001";
const GATED_SHA: &str = "fffffffffffffffffffffffffffffffffffffff6";
const WEIGHTS_PATH: &str =
    "/Org/Gated/resolve/fffffffffffffffffffffffffffffffffffffff6/weights.safetensors";
const CONFIG_PATH: &str = "/Org/Gated/resolve/fffffffffffffffffffffffffffffffffffffff6/config.json";
const CDN_WEIGHTS_PATH: &str = "/cdn/weights.safetensors";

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
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        serve(stream, &*handler);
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
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn serve(mut stream: TcpStream, handler: &dyn Fn(&Request) -> Response) {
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
    Response::status("206 Partial Content")
        .header("Content-Type", "application/octet-stream")
        .header(
            "Content-Range",
            format!("bytes {from}-{}/{length}", stop - 1, length = body.len()),
        )
        .header("Accept-Ranges", "bytes")
        .header_body(body[from..stop].to_vec())
}

impl Response {
    fn header_body(mut self, body: Vec<u8>) -> Response {
        self.body = body;
        self
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let n = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-pull-auth-fake-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

static NEXT_SCRATCH: AtomicU64 = AtomicU64::new(0);

fn auth_with_token(endpoint: String) -> Auth {
    Auth {
        endpoint,
        bearer: Some(format!("Bearer {TOKEN}")),
        source: "HF_TOKEN".into(),
    }
}

/// Upstream: `pull_auth_test.zig:463  test "security: a redirect on the hub
/// keeps the token, another host's 403 is no refusal, and three hops is the
/// most"`.
#[test]
fn security_a_redirect_on_the_hub_keeps_the_token_another_hosts_403_is_no_refusal_and_three_hops_is_the_most()
 {
    let hub_token = Arc::new(AtomicUsize::new(0));
    let hub_other = Arc::new(AtomicUsize::new(0));
    let seen_token = Arc::clone(&hub_token);
    let seen_other = Arc::clone(&hub_other);
    let hub = FakeHub::start(move |request| {
        let host = request.header("host").unwrap_or("");
        if host.starts_with("localhost:") {
            // Another host's 403 is answered as-is, never as HubDenied.
            if request.path == "/denied" {
                return Response::status("403 Forbidden");
            }
            return Response::status("404 Not Found");
        }
        let good =
            request.header("authorization") == Some(concat!("Bearer ", "hf_ExampleGatedToken0001"));
        if good {
            seen_token.fetch_add(1, Ordering::SeqCst);
        } else {
            seen_other.fetch_add(1, Ordering::SeqCst);
        }
        match request.path.as_str() {
            "/moved" => {
                if !good {
                    Response::status("403 Forbidden")
                } else {
                    Response::moved(CONFIG_PATH.to_string())
                }
            }
            CONFIG_PATH => {
                if request.header("authorization").is_none() {
                    Response::status("401 Unauthorized")
                } else if !good {
                    Response::status("403 Forbidden")
                } else {
                    Response::ok(b"{\"model_type\":\"qwen3_5\"}".to_vec())
                }
            }
            "/denied" => Response::status("403 Forbidden"),
            "/loop" => Response::moved("/loop".to_string()),
            _ => Response::status("404 Not Found"),
        }
    });
    let endpoint = hub.endpoint();
    let auth = auth_with_token(endpoint.clone());

    // The gated file answers only to the token, so the relative redirect kept it.
    let kept = pull_meta::send(&auth, "GET", &format!("{endpoint}/moved"), &[], None)
        .expect("the relative redirect keeps the token on the hub");
    assert_eq!(kept.status(), 200);

    assert!(matches!(
        pull_meta::send(&auth, "GET", &format!("{endpoint}/denied"), &[], None),
        Err(MetaError::HubDenied)
    ));
    let elsewhere = pull_meta::send(
        &auth,
        "GET",
        &format!("http://localhost:{}/denied", hub.port),
        &[],
        None,
    )
    .expect("another host's 403 is returned, not mapped to HubDenied");
    assert_eq!(elsewhere.status(), 403);

    assert!(matches!(
        pull_meta::send(&auth, "GET", &format!("{endpoint}/loop"), &[], None),
        Err(MetaError::TooManyHttpRedirects)
    ));
    assert_eq!(hub_other.load(Ordering::SeqCst), 0);
    assert!(hub_token.load(Ordering::SeqCst) > 0);
}

/// Upstream: `pull_auth_test.zig:491  test "an EXLR8 node's whole files of a
/// gated repo resolve with the token, and come from the CDN without it"`.
///
/// Labelled adaptation: `pull_exlr8::fetch_whole` is the port's existing
/// whole-file seam (its `git_sha1` files are fetched with the endpoint token,
/// its `sha256` files resolve the hub link with the token and read ranges from
/// the returned CDN link without it); the reserved `pull.rs` driver is not
/// involved. The fake hub is the same loopback listener under two host names,
/// `127.0.0.1` for the hub and `localhost` for the storage link.
#[test]
fn an_exlr8_nodes_whole_files_of_a_gated_repo_resolve_with_the_token_and_come_from_the_cdn_without_it()
 {
    let config = b"{\"model_type\":\"qwen3_5\"}".to_vec();
    let weights: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
    let mut git = sha1::Sha1::new();
    git.update(format!("blob {}\0", config.len()).as_bytes());
    git.update(&config);
    let config_git_sha1: [u8; 20] = git.finalize().into();
    let weights_sha256: [u8; 32] = sha2::Sha256::digest(&weights).into();

    let hub_token = Arc::new(AtomicUsize::new(0));
    let hub_other = Arc::new(AtomicUsize::new(0));
    let cdn = Arc::new(AtomicUsize::new(0));
    let cdn_auth = Arc::new(AtomicUsize::new(0));
    let seen_token = Arc::clone(&hub_token);
    let seen_other = Arc::clone(&hub_other);
    let seen_cdn = Arc::clone(&cdn);
    let seen_cdn_auth = Arc::clone(&cdn_auth);
    let served_config = config.clone();
    let served_weights = weights.clone();
    let hub = FakeHub::start(move |request| {
        let host = request.header("host").unwrap_or("");
        if host.starts_with("localhost:") {
            seen_cdn.fetch_add(1, Ordering::SeqCst);
            if request.header("authorization").is_some() {
                seen_cdn_auth.fetch_add(1, Ordering::SeqCst);
                return Response::status("400 Bad Request");
            }
            return if request.path == CDN_WEIGHTS_PATH && request.method == "GET" {
                range_response(request, &served_weights)
            } else {
                Response::status("404 Not Found")
            };
        }
        let good =
            request.header("authorization") == Some(concat!("Bearer ", "hf_ExampleGatedToken0001"));
        if good {
            seen_token.fetch_add(1, Ordering::SeqCst);
        } else {
            seen_other.fetch_add(1, Ordering::SeqCst);
        }
        if request.path == "/denied" {
            return Response::status("403 Forbidden");
        }
        let refused = || {
            if request.header("authorization").is_none() {
                Response::status("401 Unauthorized")
            } else {
                Response::status("403 Forbidden")
            }
        };
        if request.path == CONFIG_PATH {
            if !good {
                return refused();
            }
            return match request.method.as_str() {
                "HEAD" => Response::ok(Vec::new()),
                "GET" => Response::ok(served_config.clone()),
                _ => Response::status("405 Method Not Allowed"),
            };
        }
        if request.path == WEIGHTS_PATH {
            if !good {
                return refused();
            }
            return match request.method.as_str() {
                "HEAD" => Response::moved(format!(
                    "http://localhost:{}/cdn/weights.safetensors",
                    hub_port_for(request)
                )),
                "GET" => Response::ok(served_weights.clone()),
                _ => Response::status("405 Method Not Allowed"),
            };
        }
        Response::status("404 Not Found")
    });
    // The weights redirect has to name this listener's own port; recover it
    // from the Host header the hub answered on.
    fn hub_port_for(request: &Request) -> String {
        request
            .header("host")
            .and_then(|h| h.rsplit_once(':'))
            .map(|(_, p)| p.to_string())
            .unwrap_or_default()
    }

    let endpoint = hub.endpoint();
    let auth = auth_with_token(endpoint);
    let scratch = Scratch::new("exlr8-whole");
    let dir = scratch.0.to_string_lossy().into_owned();
    let whole = [
        Entry {
            path: "config.json".into(),
            size: config.len() as u64,
            sha256: None,
            git_sha1: Some(config_git_sha1),
        },
        Entry {
            path: "weights.safetensors".into(),
            size: weights.len() as u64,
            sha256: Some(weights_sha256),
            git_sha1: None,
        },
    ];
    let mut out = Vec::new();
    let mut err = Vec::new();
    let fetched = pull_exlr8::fetch_whole(
        &mut out,
        &mut err,
        &auth,
        "Org/Gated",
        GATED_SHA,
        &dir,
        &whole,
    )
    .expect("the gated whole files resolve with the token");
    assert_eq!(fetched, 2);
    assert_eq!(
        std::fs::read(scratch.0.join("config.json")).unwrap(),
        config
    );
    assert_eq!(
        std::fs::read(scratch.0.join("weights.safetensors")).unwrap(),
        weights
    );
    assert!(
        hub_token.load(Ordering::SeqCst) >= 2,
        "the hub saw the token on config and weights resolution"
    );
    assert_eq!(hub_other.load(Ordering::SeqCst), 0);
    assert_eq!(cdn.load(Ordering::SeqCst), 1, "the weights, from the CDN");
    assert_eq!(cdn_auth.load(Ordering::SeqCst), 0);
}
