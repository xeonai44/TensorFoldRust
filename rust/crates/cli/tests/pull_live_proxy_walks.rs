//! Live `pull::run_with` walks for the proxy-routing tests left seam-mirrored
//! from ADR-637: `zig/src/cli/pull_proxy_test.zig:257` (`http_proxy` carries
//! the hub request and the storage redirect hop, beating `HTTP_PROXY`), `:285`
//! (`HTTPS_PROXY` carries an https hub request and a refusal names the proxy
//! and why) and `:319` (`NO_PROXY` sends the hub direct).
//!
//! Labelled adaptations: an in-process `127.0.0.1:0` fake hub and proxy replace
//! the Zig threaded test servers; Rust `pull::run_with` writes progress and
//! errors to its single writer; `ureq` routes plain-http proxy requests in
//! absolute-form without `Proxy-Authorization` instead of `CONNECT`, so the
//! plain-http hop asserts the absolute-form lines and credential-free output
//! while the https walk asserts `CONNECT` and the Basic credential (matching
//! the seam test in `pull_proxy_host_test`). `name = "HTTPS_PROXY"` on this
//! non-Windows host; the fake hub strips an absolute-form proxy target back to
//! its path. Every payload is synthesized inline; no external network and no
//! fixture files.

use sha1::Digest as _;
use sha2::Sha256;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tensorfold_native::pull;
use tensorfold_native::pull_auth::EnvMap;

const SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb1";
const CONFIG: &str = "{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 262144}";

fn weights() -> Vec<u8> {
    vec![0x3Cu8; 4000]
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

fn git_hex(data: &[u8]) -> String {
    let mut hash = sha1::Sha1::new();
    hash.update(format!("blob {}\0", data.len()).as_bytes());
    hash.update(data);
    hex(&hash.finalize()[..])
}

fn read_head(stream: &mut TcpStream) -> Option<String> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while buf.len() < 8192 {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return None,
            Ok(_) => buf.push(byte[0]),
        }
        if buf.ends_with(b"\r\n\r\n") {
            return String::from_utf8(buf).ok();
        }
    }
    None
}

fn header(head: &str, name: &str) -> Option<String> {
    for line in head.split("\r\n") {
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case(name) {
                return Some(value.trim().to_string());
            }
        }
    }
    None
}

fn send(stream: &mut TcpStream, bytes: &[u8]) {
    let _ = stream.write_all(bytes);
    let _ = stream.flush();
}

struct Hub {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Hub {
    fn start(cdn: bool) -> Hub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if shared_stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                handle_hub(&mut stream, port, cdn);
            }
        });
        Hub {
            port,
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for Hub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn handle_hub(stream: &mut TcpStream, port: u16, cdn: bool) {
    let Some(head) = read_head(stream) else {
        return;
    };
    let line = head.split("\r\n").next().unwrap_or("");
    let mut parts = line.split(' ');
    let _method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let origin = if let Some(rest) = raw_target.strip_prefix("http://") {
        match rest.find('/') {
            Some(i) => &rest[i..],
            None => "/",
        }
    } else {
        raw_target
    };
    let path = origin.split('?').next().unwrap_or(origin);
    let body = weights();
    let weights_sha = sha256_hex(&body);
    let config_git = git_hex(CONFIG.as_bytes());
    if path == "/api/models/Org/Tiny/revision/main" {
        let body = format!("{{\"sha\": \"{SHA}\"}}");
        respond(stream, "200 OK", body.as_bytes());
    } else if path == format!("/api/models/Org/Tiny/tree/{SHA}") {
        let tree = format!(
            "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"1111111111111111111111111111111111111111\",\"path\":\"w.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{weights_sha}\",\"size\":{}}}}}]",
            CONFIG.len(),
            body.len(),
            body.len()
        );
        respond(stream, "200 OK", tree.as_bytes());
    } else if path == format!("/Org/Tiny/resolve/{SHA}/config.json") {
        respond(stream, "200 OK", CONFIG.as_bytes());
    } else if path == format!("/Org/Tiny/resolve/{SHA}/w.safetensors") && cdn {
        let head = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://cdn.test:{port}/cdn/w.safetensors\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        send(stream, head.as_bytes());
    } else if path == format!("/Org/Tiny/resolve/{SHA}/w.safetensors")
        || path == "/cdn/w.safetensors"
    {
        respond(stream, "200 OK", &body);
    } else {
        respond(stream, "404 Not Found", b"");
    }
}

fn respond(stream: &mut TcpStream, status: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    send(stream, head.as_bytes());
    send(stream, body);
}

struct ProxyState {
    status: u16,
    seen: Vec<String>,
    auth_ok: bool,
    want_auth: Option<String>,
}

struct Proxy {
    port: u16,
    state: Arc<std::sync::Mutex<ProxyState>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Proxy {
    fn start(status: u16, want_auth: Option<&str>) -> Proxy {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(std::sync::Mutex::new(ProxyState {
            status,
            seen: Vec::new(),
            auth_ok: true,
            want_auth: want_auth.map(str::to_string),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let shared_state = Arc::clone(&state);
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if shared_stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                handle_proxy(&mut stream, &shared_state);
            }
        });
        Proxy {
            port,
            state,
            stop,
            thread: Some(thread),
        }
    }

    fn saw(&self, line: &str) -> bool {
        self.state.lock().unwrap().seen.iter().any(|s| s == line)
    }

    fn count(&self) -> usize {
        self.state.lock().unwrap().seen.len()
    }

    fn auth_ok(&self) -> bool {
        self.state.lock().unwrap().auth_ok
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn handle_proxy(stream: &mut TcpStream, shared: &std::sync::Mutex<ProxyState>) {
    let Some(head) = read_head(stream) else {
        return;
    };
    let line = head.split("\r\n").next().unwrap_or("").to_string();
    let auth = header(&head, "proxy-authorization");
    let status = {
        let mut st = shared.lock().unwrap();
        if st.seen.len() < 16 {
            st.seen.push(line.clone());
        }
        if let Some(want) = &st.want_auth {
            let ok = auth
                .as_deref()
                .is_some_and(|got| got.eq_ignore_ascii_case(want));
            st.auth_ok = st.auth_ok && ok;
        }
        st.status
    };
    if status != 200 {
        let response =
            format!("HTTP/1.1 {status} No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        send(stream, response.as_bytes());
        return;
    }
    if let Some(rest) = line.strip_prefix("CONNECT ") {
        let Some((_host, port_text)) = rest.rsplit_once(':') else {
            return;
        };
        let Some(port_text) = port_text.split(' ').next() else {
            return;
        };
        let Ok(target_port) = port_text.parse::<u16>() else {
            return;
        };
        let Ok(up) = TcpStream::connect(("127.0.0.1", target_port)) else {
            return;
        };
        let _ = up.set_read_timeout(Some(Duration::from_secs(2)));
        send(stream, b"HTTP/1.1 200 Connection established\r\n\r\n");
        tunnel(stream, up);
    } else {
        let target = line.split(' ').nth(1).unwrap_or("");
        let after = target.split_once("://").map_or(target, |(_, r)| r);
        let authority = after.split('/').next().unwrap_or("");
        let Some((_host, port_text)) = authority.rsplit_once(':') else {
            return;
        };
        let Ok(target_port) = port_text.parse::<u16>() else {
            return;
        };
        let Ok(mut up) = TcpStream::connect(("127.0.0.1", target_port)) else {
            return;
        };
        let _ = up.set_read_timeout(Some(Duration::from_secs(2)));
        send(&mut up, head.as_bytes());
        tunnel(stream, up);
    }
}

fn tunnel(client: &mut TcpStream, up: TcpStream) {
    let Ok(mut client_read) = client.try_clone() else {
        return;
    };
    let Ok(mut client_write) = client.try_clone() else {
        return;
    };
    let Ok(mut up_read) = up.try_clone() else {
        return;
    };
    let mut up_write = up;
    let back = std::thread::spawn(move || {
        let _ = std::io::copy(&mut up_read, &mut client_write);
        let _ = client_write.shutdown(Shutdown::Both);
    });
    let _ = std::io::copy(&mut client_read, &mut up_write);
    let _ = up_write.shutdown(Shutdown::Both);
    let _ = back.join();
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-pull-live-proxy-{tag}-{}-{}",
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

fn env(pairs: &[(&str, &str)]) -> EnvMap {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn closed_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn weights_landed(root: &std::path::Path) {
    let link = root
        .join("models--Org--Tiny")
        .join("snapshots")
        .join(SHA)
        .join("w.safetensors");
    assert_eq!(fs::read(link).unwrap(), weights());
}

fn no_secret(text: &str) {
    assert!(!text.contains("s3cret"), "{text}");
    assert!(!text.contains("ana:"), "{text}");
}

/// Upstream: `pull_proxy_test.zig:257  test "pull proxy: http_proxy carries the hub request and the storage redirect hop, beating HTTP_PROXY"`.
#[test]
fn pull_proxy_http_proxy_carries_the_hub_request_and_the_storage_redirect_hop_beating_http_proxy() {
    let hub = Hub::start(true);
    // Labelled adaptation: ureq 2.12 sends plain-http proxy requests in
    // absolute-form without Proxy-Authorization, so the proxy accepts them
    // without challenging the credential; the credential-free assertion is on
    // the pull's output and the credential-bearing CONNECT is covered by :285.
    let proxy = Proxy::start(200, None);
    let closed = closed_port();
    let endpoint = format!("http://hub.test:{}", hub.port);
    let map = env(&[
        ("HF_ENDPOINT", &endpoint),
        ("HTTP_PROXY", &format!("http://127.0.0.1:{closed}")),
        (
            "http_proxy",
            &format!("http://ana:s3cret@127.0.0.1:{}", proxy.port),
        ),
    ]);
    let scratch = Scratch::new("http-proxy");
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&map), Some(scratch.str()), "Org/Tiny");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 0, "{text}");
    weights_landed(&scratch.0);
    assert!(
        proxy.saw(&format!(
            "GET http://hub.test:{}/api/models/Org/Tiny/revision/main HTTP/1.1",
            hub.port
        )),
        "{:?}",
        proxy.state.lock().unwrap().seen
    );
    assert!(
        proxy.saw(&format!(
            "GET http://cdn.test:{}/cdn/w.safetensors HTTP/1.1",
            hub.port
        )),
        "{:?}",
        proxy.state.lock().unwrap().seen
    );
    assert!(proxy.count() > 0);
    no_secret(&text);
}

/// Upstream: `pull_proxy_test.zig:285  test "pull proxy: HTTPS_PROXY carries an https hub request, and a refusal says which proxy and why"`.
#[test]
fn pull_proxy_https_proxy_carries_an_https_hub_request_and_a_refusal_names_the_proxy() {
    for (status, why) in [
        (403u16, "refused the tunnel (HTTP 403)"),
        (407, "wants credentials it did not accept (HTTP 407)"),
    ] {
        let proxy = Proxy::start(status, Some("Basic YW5hOnMzY3JldA=="));
        let other = Proxy::start(200, None);
        let map = env(&[
            ("HF_ENDPOINT", "https://hub.test:8443"),
            (
                "HTTPS_PROXY",
                &format!("http://ana:s3cret@127.0.0.1:{}", proxy.port),
            ),
            ("HTTP_PROXY", &format!("http://127.0.0.1:{}", other.port)),
        ]);
        let scratch = Scratch::new("https-proxy");
        let mut out = Vec::new();
        let code = pull::run_with(&mut out, Some(&map), Some(scratch.str()), "Org/Tiny");
        let text = String::from_utf8_lossy(&out);
        assert_eq!(code, 1, "{text}");
        assert!(
            proxy.saw("CONNECT hub.test:8443 HTTP/1.1"),
            "{:?}",
            proxy.state.lock().unwrap().seen
        );
        assert!(proxy.auth_ok());
        assert_eq!(other.count(), 0);
        let says = format!(
            "the proxy http://127.0.0.1:{} (from HTTPS_PROXY) {why}",
            proxy.port
        );
        assert!(text.contains(&says), "{text}");
        no_secret(&text);
    }
}

/// Upstream: `pull_proxy_test.zig:319  test "pull proxy: NO_PROXY sends the hub direct"`.
#[test]
fn pull_proxy_no_proxy_sends_the_hub_direct() {
    let hub = Hub::start(false);
    let proxy = Proxy::start(200, None);
    let endpoint = format!("http://127.0.0.1:{}", hub.port);
    let map = env(&[
        ("HF_ENDPOINT", &endpoint),
        ("HTTP_PROXY", &format!("http://127.0.0.1:{}", proxy.port)),
        ("no_proxy", "example.org, 127.0.0.1"),
    ]);
    let scratch = Scratch::new("no-proxy");
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&map), Some(scratch.str()), "Org/Tiny");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 0, "{text}");
    weights_landed(&scratch.0);
    assert_eq!(proxy.count(), 0);
}
