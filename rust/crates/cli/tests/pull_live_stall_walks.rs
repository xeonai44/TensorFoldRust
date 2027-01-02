//! Live `pull::run_with` walks for the proxy/stall wiring left open from
//! ADR-628: `zig/src/cli/pull_proxy_test.zig:344` (a stalled body times out and
//! the `.incomplete` file resumes with a Range) and `:386` (a body that keeps
//! stalling fails after three resumes, naming the timeout and the proxy).
//!
//! Labelled adaptations: an in-process `127.0.0.1:0` fake hub and proxy
//! replace the Zig threaded test servers; Rust `pull::run_with` writes
//! progress and errors to its single writer; the fake hub strips an
//! absolute-form proxy request-target back to its path. Every payload is
//! synthesized inline; no external network and no fixture files.

use sha1::Digest as _;
use sha2::Sha256;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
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

struct HubState {
    stalls: AtomicU32,
    resumed_at: AtomicU64,
    requests: AtomicU32,
}

struct Hub {
    port: u16,
    state: Arc<HubState>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Hub {
    fn start(stalls: u32) -> Hub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(HubState {
            stalls: AtomicU32::new(stalls),
            resumed_at: AtomicU64::new(0),
            requests: AtomicU32::new(0),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let shared_state = Arc::clone(&state);
        let thread = std::thread::spawn(move || {
            while !shared_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let state = Arc::clone(&shared_state);
                        std::thread::spawn(move || handle_hub(&mut stream, &state));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Hub {
            port,
            state,
            stop,
            thread: Some(thread),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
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

fn handle_hub(stream: &mut TcpStream, state: &HubState) {
    let Some(head) = read_head(stream) else {
        return;
    };
    state.requests.fetch_add(1, Ordering::SeqCst);
    let line = head.split("\r\n").next().unwrap_or("");
    let mut parts = line.split(' ');
    let _method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let path = if let Some(rest) = raw_target.strip_prefix("http://") {
        match rest.find('/') {
            Some(i) => &rest[i..],
            None => "/",
        }
    } else {
        raw_target
    };
    let path = path.split('?').next().unwrap_or(path);
    let body = weights();
    let weights_sha = sha256_hex(&body);
    let config_git = git_hex(CONFIG.as_bytes());
    if path == "/api/models/Org/Tiny/revision/main" {
        let body = format!("{{\"sha\": \"{SHA}\"}}");
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        send(stream, head.as_bytes());
        send(stream, body.as_bytes());
        return;
    }
    if path == format!("/api/models/Org/Tiny/tree/{SHA}") {
        let tree = format!(
            "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"1111111111111111111111111111111111111111\",\"path\":\"w.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{weights_sha}\",\"size\":{}}}}}]",
            CONFIG.len(),
            body.len(),
            body.len()
        );
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            tree.len()
        );
        send(stream, head.as_bytes());
        send(stream, tree.as_bytes());
        return;
    }
    if path == format!("/Org/Tiny/resolve/{SHA}/config.json") {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            CONFIG.len()
        );
        send(stream, head.as_bytes());
        send(stream, CONFIG.as_bytes());
        return;
    }
    if path != format!("/Org/Tiny/resolve/{SHA}/w.safetensors") {
        send(
            stream,
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        return;
    }
    let from = header(&head, "range")
        .and_then(|value| value.strip_prefix("bytes=").map(str::to_string))
        .and_then(|spec| spec.split('-').next().and_then(|n| n.parse::<u64>().ok()))
        .unwrap_or(0);
    if from > 0 {
        state.resumed_at.store(from, Ordering::SeqCst);
    }
    let start = from.min(body.len() as u64) as usize;
    let status = if from > 0 {
        "206 Partial Content"
    } else {
        "200 OK"
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
        body.len() - start,
        start,
        body.len() - 1,
        body.len()
    );
    send(stream, head.as_bytes());
    let stall =
        state.stalls.load(Ordering::SeqCst) > 0 && state.stalls.fetch_sub(1, Ordering::SeqCst) > 0;
    if !stall {
        send(stream, &body[start..]);
        return;
    }
    let end = (body.len() - 1).min(start + 500);
    send(stream, &body[start..end]);
    std::thread::sleep(Duration::from_millis(2500));
}

struct Proxy {
    port: u16,
    requests: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Proxy {
    fn start() -> Proxy {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let shared_requests = Arc::clone(&requests);
        let thread = std::thread::spawn(move || {
            while !shared_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let requests = Arc::clone(&shared_requests);
                        std::thread::spawn(move || handle_proxy(&mut stream, &requests));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Proxy {
            port,
            requests,
            stop,
            thread: Some(thread),
        }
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

fn handle_proxy(stream: &mut TcpStream, requests: &AtomicUsize) {
    let Some(head) = read_head(stream) else {
        return;
    };
    requests.fetch_add(1, Ordering::SeqCst);
    let line = head.split("\r\n").next().unwrap_or("");
    let mut parts = line.split(' ');
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let (up_stream, initial_response) = if method == "CONNECT" {
        let Some((_, port_text)) = target.rsplit_once(':') else {
            return;
        };
        let Ok(port) = port_text.parse::<u16>() else {
            return;
        };
        let Ok(up) = TcpStream::connect(("127.0.0.1", port)) else {
            return;
        };
        (
            up,
            Some(b"HTTP/1.1 200 Connection established\r\n\r\n".as_slice()),
        )
    } else {
        let after = target.split_once("://").map_or(target, |(_, r)| r);
        let authority = after.split('/').next().unwrap_or("");
        let Some((_, port_text)) = authority.rsplit_once(':') else {
            return;
        };
        let Ok(port) = port_text.parse::<u16>() else {
            return;
        };
        let Ok(up) = TcpStream::connect(("127.0.0.1", port)) else {
            return;
        };
        send(&mut up.try_clone().unwrap(), head.as_bytes());
        (up, None)
    };
    if let Some(response) = initial_response {
        send(stream, response);
    }
    let Ok(mut client_read) = stream.try_clone() else {
        return;
    };
    let Ok(mut client_write) = stream.try_clone() else {
        return;
    };
    let Ok(mut up_read) = up_stream.try_clone() else {
        return;
    };
    let mut up_write = up_stream;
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
            "tf-pull-live-stall-{tag}-{}-{}",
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

fn weights_landed(root: &std::path::Path) {
    let link = root
        .join("models--Org--Tiny")
        .join("snapshots")
        .join(SHA)
        .join("w.safetensors");
    assert_eq!(fs::read(link).unwrap(), weights());
}

/// Upstream: `pull_proxy_test.zig:344  test "pull proxy: a stalled body times out and the .incomplete file resumes with a range"`.
#[test]
fn pull_proxy_a_stalled_body_times_out_and_the_incomplete_file_resumes_with_a_range() {
    let hub = Hub::start(1);
    let scratch = Scratch::new("resume");
    let env = env(&[
        ("HF_ENDPOINT", &hub.endpoint()),
        ("TENSORFOLD_PULL_STALL_SECONDS", "1"),
    ]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Tiny");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 0, "{text}");
    weights_landed(&scratch.0);
    assert_eq!(hub.state.resumed_at.load(Ordering::SeqCst), 500);
}

/// Upstream: `pull_proxy_test.zig:386  test "pull proxy: a body that keeps stalling fails after three resumes, naming the timeout and the proxy"`.
#[test]
fn pull_proxy_a_body_that_keeps_stalling_fails_after_three_resumes_naming_the_timeout_and_the_proxy()
 {
    let hub = Hub::start(100);
    let proxy = Proxy::start();
    let scratch = Scratch::new("three-stalls");
    let endpoint = format!("http://hub.test:{}", hub.port);
    let proxy_url = format!("http://ana:s3cret@127.0.0.1:{}", proxy.port);
    let env = env(&[
        ("HF_ENDPOINT", &endpoint),
        ("http_proxy", &proxy_url),
        ("TENSORFOLD_PULL_STALL_SECONDS", "1"),
    ]);
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(scratch.str()), "Org/Tiny");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    let says = format!(
        "w.safetensors: no bytes arrived for 1 s (TENSORFOLD_PULL_STALL_SECONDS), and 3 range resumes stalled too; http through http://127.0.0.1:{} (from http_proxy)",
        proxy.port
    );
    assert!(text.contains(&says), "{text}");
    assert_eq!(hub.state.resumed_at.load(Ordering::SeqCst), 1500);
    assert!(!text.contains("s3cret") && !text.contains("ana:"), "{text}");
    assert!(proxy.requests.load(Ordering::SeqCst) > 0);
}
