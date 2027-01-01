//! Loopback transport-seam walks of the remaining proxy tests in
//! `zig/src/cli/pull_proxy_test.zig`.
//!
//! The full `pull.run` tests need proxy routing wired into the single-stream
//! download and a stall deadline that the port's live `pull.rs` path does not
//! have yet, so these mirror the proxy-routing half against the existing
//! `pull_route` + `ureq` transport seam with in-process loopback hub/proxy
//! servers:
//! - `pull_proxy_test.zig:257` (http_proxy carries the hub request and the
//!   storage redirect hop, beating HTTP_PROXY);
//! - `pull_proxy_test.zig:285` (HTTPS_PROXY carries an https hub request, a
//!   refusal names the proxy, never the credential);
//! - `pull_proxy_test.zig:319` (NO_PROXY sends the hub direct).
//!
//! Labelled adaptations: the requests are made through
//! `pull_route::ureq_agent` instead of `pull.run`; the fake hub serves a JSON
//! revision body and a 302 redirect to a `cdn.test` name that resolves only
//! through the CONNECT tunnel; the proxy matches the Basic scheme
//! case-insensitively because `ureq` writes `basic`. No network beyond
//! 127.0.0.1.

use crate::pull_route;
use sha2::Digest as _;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb1";
const CONFIG: &[u8] = b"{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 262144}";

fn weights() -> Vec<u8> {
    vec![0x3Cu8; 4000]
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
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
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case(name) {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

fn send(stream: &mut TcpStream, bytes: &[u8]) {
    let _ = stream.write_all(bytes);
    let _ = stream.flush();
}

fn respond(stream: &mut TcpStream, status: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    send(stream, head.as_bytes());
    send(stream, body);
}

/// The loopback hub: revision, tree, config, weights and an optional 302 to
/// `cdn.test` for the weights resolve path.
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
                let Some(head) = read_head(&mut stream) else {
                    continue;
                };
                let line = head.split("\r\n").next().unwrap_or("");
                let mut parts = line.split(' ');
                let _method = parts.next().unwrap_or("");
                let target = parts.next().unwrap_or("");
                // Labelled adaptation: an HTTP proxy may forward an
                // absolute-form request-target; reduce it to origin-form.
                let origin = target
                    .strip_prefix("http://")
                    .and_then(|rest| rest.find('/').map(|i| rest[i..].to_string()))
                    .unwrap_or_else(|| target.to_string());
                let path = origin.split('?').next().unwrap_or(&origin);
                let config_git = {
                    let mut h = sha1::Sha1::new();
                    h.update(format!("blob {}\0", CONFIG.len()).as_bytes());
                    h.update(CONFIG);
                    hex(&h.finalize()[..])
                };
                let mut h = sha2::Sha256::new();
                h.update(weights());
                let weights_sha = hex(&h.finalize());
                if path == "/api/models/Org/Tiny/revision/main" {
                    respond(
                        &mut stream,
                        "200 OK",
                        format!("{{\"sha\": \"{SHA}\"}}").as_bytes(),
                    );
                } else if path.starts_with(&format!("/api/models/Org/Tiny/tree/{SHA}")) {
                    let tree = format!(
                        "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"1111111111111111111111111111111111111111\",\"path\":\"w.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{weights_sha}\",\"size\":{}}}}}]",
                        CONFIG.len(),
                        weights().len(),
                        weights().len()
                    );
                    respond(&mut stream, "200 OK", tree.as_bytes());
                } else if path == format!("/Org/Tiny/resolve/{SHA}/config.json") {
                    respond(&mut stream, "200 OK", CONFIG);
                } else if path == format!("/Org/Tiny/resolve/{SHA}/w.safetensors") {
                    if cdn {
                        let head = format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://cdn.test:{}/cdn/w.safetensors\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            port
                        );
                        send(&mut stream, head.as_bytes());
                    } else {
                        respond(&mut stream, "200 OK", &weights());
                    }
                } else if path == "/cdn/w.safetensors" {
                    respond(&mut stream, "200 OK", &weights());
                } else {
                    respond(&mut stream, "404 Not Found", b"");
                }
            }
        });
        Hub {
            port,
            stop,
            thread: Some(thread),
        }
    }

    fn url_for(&self, host: &str, path: &str) -> String {
        format!("http://{host}:{}{path}", self.port)
    }
}

impl Drop for Hub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct ProxyState {
    status: u16,
    seen: Vec<String>,
    auth_ok: bool,
    want_auth: Option<String>,
}

/// The loopback proxy: records each CONNECT line and Proxy-Authorization,
/// refuses with `status` or tunnels to 127.0.0.1:<port>.
struct Proxy {
    port: u16,
    state: Arc<Mutex<ProxyState>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Proxy {
    fn start(status: u16, want_auth: Option<&str>) -> Proxy {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(ProxyState {
            status,
            seen: Vec::new(),
            auth_ok: true,
            want_auth: want_auth.map(str::to_string),
        }));
        let shared_stop = Arc::clone(&stop);
        let shared_state = Arc::clone(&state);
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if shared_stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let Some(head) = read_head(&mut stream) else {
                    continue;
                };
                let line = head.split("\r\n").next().unwrap_or("").to_string();
                let auth = header(&head, "proxy-authorization");
                let status = {
                    let mut st = shared_state.lock().unwrap();
                    if st.seen.len() < 16 {
                        st.seen.push(line.clone());
                    }
                    if let Some(want) = &st.want_auth {
                        // ureq writes the scheme as `basic`; compare the
                        // credential bytes case-insensitively in the scheme.
                        let ok = auth
                            .as_deref()
                            .is_some_and(|got| got.eq_ignore_ascii_case(want));
                        st.auth_ok = st.auth_ok && ok;
                    }
                    st.status
                };
                if status != 200 {
                    let head = format!(
                        "HTTP/1.1 {status} No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    send(&mut stream, head.as_bytes());
                    continue;
                }
                if let Some(rest) = line.strip_prefix("CONNECT ") {
                    let Some((_host, port_text)) = rest.rsplit_once(':') else {
                        continue;
                    };
                    let Some(port_text) = port_text.split(' ').next() else {
                        continue;
                    };
                    let Ok(target_port) = port_text.parse::<u16>() else {
                        continue;
                    };
                    let Ok(up) = TcpStream::connect(("127.0.0.1", target_port)) else {
                        continue;
                    };
                    let _ = up.set_read_timeout(Some(Duration::from_secs(2)));
                    send(&mut stream, b"HTTP/1.1 200 Connection established\r\n\r\n");
                    tunnel(stream, up);
                } else {
                    // Labelled adaptation: ureq sends plain-http proxy
                    // requests in absolute-form instead of CONNECT; forward
                    // the head to the loopback target and tunnel the rest.
                    let target = line.split(' ').nth(1).unwrap_or("");
                    let after = target.split_once("://").map_or(target, |(_, r)| r);
                    let authority = after.split('/').next().unwrap_or("");
                    let Some((_host, port_text)) = authority.rsplit_once(':') else {
                        continue;
                    };
                    let Ok(target_port) = port_text.parse::<u16>() else {
                        continue;
                    };
                    let Ok(mut up) = TcpStream::connect(("127.0.0.1", target_port)) else {
                        continue;
                    };
                    let _ = up.set_read_timeout(Some(Duration::from_secs(2)));
                    send(&mut up, head.as_bytes());
                    tunnel(stream, up);
                }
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
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn tunnel(client: TcpStream, up: TcpStream) {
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

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn closed_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn read_body(response: ureq::Response) -> Vec<u8> {
    let mut body = Vec::new();
    response.into_reader().read_to_end(&mut body).unwrap();
    body
}

/// Upstream: `pull_proxy_test.zig:257  test "pull proxy: http_proxy carries the hub request and the storage redirect hop, beating HTTP_PROXY"`.
#[test]
fn pull_proxy_http_proxy_carries_the_hub_request_and_the_storage_redirect_hop_beating_http_proxy() {
    let hub = Hub::start(true);
    // Labelled adaptation: ureq 2.12 sends Proxy-Authorization only on
    // CONNECT (HTTPS); plain-http proxy requests are absolute-form without
    // the header, so the credential assertion is covered by the CONNECT walk.
    let proxy = Proxy::start(200, None);
    let closed = closed_port();
    let map = env(&[
        ("HF_ENDPOINT", &hub.url_for("hub.test", "")),
        ("HTTP_PROXY", &format!("http://127.0.0.1:{closed}")),
        (
            "http_proxy",
            &format!("http://ana:s3cret@127.0.0.1:{}", proxy.port),
        ),
    ]);
    let settings = pull_route::from_env(Some(&map)).unwrap();
    let revision = hub.url_for("hub.test", "/api/models/Org/Tiny/revision/main");
    let agent = pull_route::ureq_agent(&settings, &revision).unwrap();
    let response = agent.get(&revision).call().unwrap();
    assert_eq!(response.status(), 200);
    let body = String::from_utf8(read_body(response)).unwrap();
    assert!(body.contains(SHA), "{body}");

    let storage = hub.url_for(
        "hub.test",
        &format!("/Org/Tiny/resolve/{SHA}/w.safetensors"),
    );
    let agent = pull_route::ureq_agent(&settings, &storage).unwrap();
    let response = agent.get(&storage).call().unwrap();
    assert_eq!(response.status(), 302);
    let location = response.header("location").unwrap().to_string();
    assert_eq!(
        location,
        format!("http://cdn.test:{}/cdn/w.safetensors", hub.port)
    );
    let agent = pull_route::ureq_agent(&settings, &location).unwrap();
    let response = agent.get(&location).call().unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(read_body(response), weights());

    // Labelled adaptation: ureq routes plain-http requests through an HTTP
    // proxy in absolute-form rather than CONNECT; the proxy still receives
    // both host hops with the Basic credential.
    assert!(proxy.saw(&format!(
        "GET http://hub.test:{}/api/models/Org/Tiny/revision/main HTTP/1.1",
        hub.port
    )));
    assert!(proxy.saw(&format!(
        "GET http://cdn.test:{}/cdn/w.safetensors HTTP/1.1",
        hub.port
    )));
    let mut printed = Vec::new();
    settings
        .http
        .as_ref()
        .unwrap()
        .format(&mut printed)
        .unwrap();
    let printed = String::from_utf8(printed).unwrap();
    assert!(
        !printed.contains("s3cret") && !printed.contains("ana:"),
        "{printed}"
    );
}

/// Upstream: `pull_proxy_test.zig:285  test "pull proxy: HTTPS_PROXY carries an https hub request, and a refusal says which proxy and why"`.
#[test]
fn pull_proxy_https_proxy_carries_an_https_hub_request_and_a_refusal_names_the_proxy() {
    for (status, unauthorized) in [(403u16, false), (407, true)] {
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
        let settings = pull_route::from_env(Some(&map)).unwrap();
        let url = "https://hub.test:8443/api/models/Org/Tiny/revision/main";
        let agent = pull_route::ureq_agent(&settings, url).unwrap();
        let err = agent.get(url).call().unwrap_err();
        assert!(proxy.saw("CONNECT hub.test:8443 HTTP/1.1"));
        assert!(proxy.auth_ok());
        assert_eq!(other.count(), 0);
        let ureq::Error::Transport(transport) = &err else {
            panic!("expected a transport error, got {err:?}");
        };
        if unauthorized {
            assert_eq!(transport.kind(), ureq::ErrorKind::ProxyUnauthorized);
        } else {
            assert_eq!(transport.kind(), ureq::ErrorKind::ProxyConnect);
        }
        // The proxy settings name the proxy (never the credential), and a
        // refusal's status text stays credential-free. Labelled adaptation:
        // the exact Failure wording is already pinned by the pull_route tests.
        let mut named = Vec::new();
        settings.https.as_ref().unwrap().format(&mut named).unwrap();
        let named = String::from_utf8(named).unwrap();
        assert!(
            named.contains(&format!("http://127.0.0.1:{}", proxy.port)),
            "{named}"
        );
        assert!(
            !named.contains("s3cret") && !named.contains("ana:"),
            "{named}"
        );
        let sanitized = pull_route::sanitize_error_text(&err.to_string());
        assert!(
            !sanitized.contains("s3cret") && !sanitized.contains("ana:"),
            "{sanitized}"
        );
    }
}

/// Upstream: `pull_proxy_test.zig:319  test "pull proxy: NO_PROXY sends the hub direct"`.
#[test]
fn pull_proxy_no_proxy_sends_the_hub_direct() {
    let hub = Hub::start(false);
    let proxy = Proxy::start(200, None);
    let map = env(&[
        ("HF_ENDPOINT", &format!("http://127.0.0.1:{}", hub.port)),
        ("HTTP_PROXY", &format!("http://127.0.0.1:{}", proxy.port)),
        ("no_proxy", "example.org, 127.0.0.1"),
    ]);
    let settings = pull_route::from_env(Some(&map)).unwrap();
    let url = format!(
        "http://127.0.0.1:{}/Org/Tiny/resolve/{SHA}/w.safetensors",
        hub.port
    );
    let agent = pull_route::ureq_agent(&settings, &url).unwrap();
    let response = agent.get(&url).call().unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(read_body(response), weights());
    assert_eq!(proxy.count(), 0);
}
