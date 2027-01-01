//! Loopback fake-hub walk for the remaining `pull_test` piece-size walk:
//! large files come down as shared pieces with a configured threshold/piece,
//! and fall back to one stream when the hub ignores ranges.
//!
//! Mirrors `zig/src/cli/pull_test.zig:387  test "large files come down as
//! shared pieces, and whole files when the hub ignores ranges"` through the
//! port's new `pull::Sizes` / `pull::run_with_sizes` seam (upstream
//! `pull.zig:25 Sizes`, `:81 runWith`).
//!
//! Labelled adaptations: the fake hub listens on `127.0.0.1:0` only and
//! answers one request per connection; Rust `pull::run_with_sizes` writes
//! progress and errors to its single output writer; the fake hub's `Org/Whole`
//! tree carries explicit git-blob `oid`s as `pull::list_tree` requires them.

use sha1::Digest as _;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;
use tensorfold_native::pull::{self, Sizes};
use tensorfold_native::pull_auth::EnvMap;

const FLASH_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
const WHOLE_SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2";
const CONFIG: &str = "{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 262144}";

fn weights() -> Vec<u8> {
    vec![0xA5; 5000]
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
    hex(&sha2::Sha256::digest(data))
}

struct State {
    flash_weights: AtomicU32,
    whole_weights: AtomicU32,
    flash_ranges: AtomicU64,
}

struct FakeHub {
    port: u16,
    state: Arc<State>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHub {
    fn start() -> FakeHub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(State {
            flash_weights: AtomicU32::new(0),
            whole_weights: AtomicU32::new(0),
            flash_ranges: AtomicU64::new(0),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let accept_state = Arc::clone(&state);
        let accept_stop = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !accept_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        handle(&mut stream, &accept_state);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });
        FakeHub {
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

impl Drop for FakeHub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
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

fn reply(stream: &mut TcpStream, status: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    send(stream, head.as_bytes());
    send(stream, body);
}

fn handle(stream: &mut TcpStream, state: &State) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
        if buf.len() > 64 << 10 {
            return;
        }
    }
    let head = String::from_utf8_lossy(&buf).into_owned();
    let line = head.split("\r\n").next().unwrap_or("");
    let mut parts = line.split(' ');
    let _method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let path = target.split('?').next().unwrap_or(target);
    let body = weights();
    let weights_sha = sha256_hex(&body);
    let config_git = git_hex(CONFIG.as_bytes());
    let tree = format!(
        "[{{\"type\":\"file\",\"oid\":\"{config_git}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"1111111111111111111111111111111111111111\",\"path\":\"weights.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{weights_sha}\",\"size\":{}}}}}]",
        CONFIG.len(),
        body.len(),
        body.len()
    );
    if path == "/api/models/Org/Flash/revision/main" {
        reply(
            stream,
            "200 OK",
            format!("{{\"sha\": \"{FLASH_SHA}\"}}").as_bytes(),
        );
    } else if path == "/api/models/Org/Whole/revision/main" {
        reply(
            stream,
            "200 OK",
            format!("{{\"sha\": \"{WHOLE_SHA}\"}}").as_bytes(),
        );
    } else if path == format!("/api/models/Org/Flash/tree/{FLASH_SHA}")
        || path == format!("/api/models/Org/Whole/tree/{WHOLE_SHA}")
    {
        reply(stream, "200 OK", tree.as_bytes());
    } else if path == format!("/Org/Flash/resolve/{FLASH_SHA}/config.json")
        || path == format!("/Org/Whole/resolve/{WHOLE_SHA}/config.json")
    {
        reply(stream, "200 OK", CONFIG.as_bytes());
    } else if path == format!("/Org/Flash/resolve/{FLASH_SHA}/weights.safetensors") {
        state.flash_weights.fetch_add(1, Ordering::SeqCst);
        let from = header(&head, "range")
            .and_then(|v| v.strip_prefix("bytes=").map(str::to_string))
            .and_then(|spec| {
                spec.split_once('-')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
            })
            .and_then(|(a, b)| {
                let from = a.parse::<usize>().ok()?;
                let stop = b
                    .parse::<usize>()
                    .map(|last| last + 1)
                    .unwrap_or(body.len())
                    .min(body.len());
                Some((from, stop))
            });
        let Some((from, stop)) = from else {
            reply(stream, "200 OK", &body);
            return;
        };
        state
            .flash_ranges
            .fetch_or(1u64 << (from / 1250), Ordering::SeqCst);
        if from >= body.len() || from >= stop {
            reply(stream, "416 Range Not Satisfiable", b"");
            return;
        }
        let head = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{}\r\nConnection: close\r\n\r\n",
            stop - from,
            stop - 1,
            body.len()
        );
        send(stream, head.as_bytes());
        send(stream, &body[from..stop]);
    } else if path == format!("/Org/Whole/resolve/{WHOLE_SHA}/weights.safetensors") {
        state.whole_weights.fetch_add(1, Ordering::SeqCst);
        // The hub ignores Range and always answers the whole file.
        reply(stream, "200 OK", &body);
    } else {
        reply(stream, "404 Not Found", b"");
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-pull-piece-sizes-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn snapshot(root: &Path, repo: &str, sha: &str, member: &str) -> Vec<u8> {
    fs::read(root.join(repo).join("snapshots").join(sha).join(member)).unwrap()
}

/// Upstream: `pull_test.zig:387  test "large files come down as shared pieces,
/// and whole files when the hub ignores ranges"`.
#[test]
fn large_files_come_down_as_shared_pieces_and_whole_files_when_ranges_are_ignored() {
    let hub = FakeHub::start();
    let scratch = Scratch::new("sizes");
    let env: EnvMap = [("HF_ENDPOINT", hub.endpoint())]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let sizes = Sizes {
        threshold: 4096,
        piece: 1250,
    };

    // Flash honours ranges: 5000 bytes at 1250 each is four pieces.
    let mut out = Vec::new();
    let code = pull::run_with_sizes(
        &mut out,
        Some(&env),
        Some(scratch.0.to_str().unwrap()),
        "Org/Flash",
        sizes,
    );
    let text = String::from_utf8_lossy(&out).into_owned();
    assert_eq!(code, 0, "{text}");
    assert_eq!(hub.state.flash_weights.load(Ordering::SeqCst), 4);
    assert!(
        text.contains("weights.safetensors: 0.00 MiB in 4 pieces"),
        "{text}"
    );
    assert_eq!(
        snapshot(
            &scratch.0,
            "models--Org--Flash",
            FLASH_SHA,
            "weights.safetensors"
        ),
        weights()
    );
    let weights_sha = sha256_hex(&weights());
    let flash_blob = scratch
        .0
        .join("models--Org--Flash/blobs")
        .join(&weights_sha);
    for piece in 0..4 {
        let marker = format!("{}.ranges.part{piece}", flash_blob.display());
        assert!(!Path::new(&marker).exists(), "left marker {marker}");
    }
    assert!(!Path::new(&format!("{}.ranges", flash_blob.display())).exists());

    // Whole ignores ranges: the pieces give way to one stream, and no piece
    // file is left behind.
    let mut out2 = Vec::new();
    let code2 = pull::run_with_sizes(
        &mut out2,
        Some(&env),
        Some(scratch.0.to_str().unwrap()),
        "Org/Whole",
        sizes,
    );
    let text2 = String::from_utf8_lossy(&out2).into_owned();
    assert_eq!(code2, 0, "{text2}");
    assert_eq!(
        snapshot(
            &scratch.0,
            "models--Org--Whole",
            WHOLE_SHA,
            "weights.safetensors"
        ),
        weights()
    );
    let whole_blob = scratch
        .0
        .join("models--Org--Whole/blobs")
        .join(&weights_sha);
    assert!(!Path::new(&format!("{}.ranges", whole_blob.display())).exists());
    assert!(hub.state.whole_weights.load(Ordering::SeqCst) >= 1);
    assert_eq!(hub.state.flash_ranges.load(Ordering::SeqCst), 0b1111);
}
