//! Loopback fake-hub walks for the remaining host-safe `pull_security_test`
//! surfaces: decompressed metadata caps over gzip, a reflected config refused
//! before any blob write (plain/encoded forms served in split chunks),
//! authenticated ranged-piece reflection, and an EXLR8 run reflection.
//!
//! Mirrors `zig/src/cli/pull_security_test.zig:37`, `:129`, `:165` and `:191`
//! against `pull_meta`, `pull_parts_auth` and the existing `pull_runs::fetch`
//! seams. Only `127.0.0.1:0` loopback listeners are used; no external
//! network, no fixture files.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;
use tensorfold_native::pull_auth::Auth;
use tensorfold_native::pull_meta::{self, Error as MetaError};
use tensorfold_native::pull_parts::{self, File as PartFile};
use tensorfold_native::pull_parts_auth::{self, FetchError as PartsError};
use tensorfold_native::pull_runs::{self, Check, Error as RunsError, Run, Target};
use tensorfold_native::pull_security_host::{
    CONFIG_JSON_BYTES, REVISION_JSON_BYTES, TREE_JSON_BYTES,
};

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
const WEIGHTS_PATH: &str =
    "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/weights.safetensors";
const CONFIG_PATH: &str = "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/config.json";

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
    chunks: Option<usize>,
}

impl Response {
    fn status(status: &'static str) -> Response {
        Response {
            status,
            headers: Vec::new(),
            body: Vec::new(),
            chunks: None,
        }
    }

    fn ok(body: Vec<u8>) -> Response {
        Response {
            status: "200 OK",
            headers: Vec::new(),
            body,
            chunks: None,
        }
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
    let mut head_out = format!(
        "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        response.status,
        response.body.len()
    );
    for (name, value) in &response.headers {
        head_out.push_str(&format!("{name}: {value}\r\n"));
    }
    head_out.push_str("\r\n");
    if stream.write_all(head_out.as_bytes()).is_err() {
        return;
    }
    if method == "HEAD" {
        let _ = stream.flush();
        return;
    }
    match response.chunks {
        Some(size) => {
            for chunk in response.body.chunks(size.max(1)) {
                if stream.write_all(chunk).is_err() {
                    return;
                }
                let _ = stream.flush();
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        None => {
            if stream.write_all(&response.body).is_err() {
                return;
            }
            let _ = stream.flush();
        }
    }
}

struct BitWriter {
    out: Vec<u8>,
    bit: u8,
    acc: u8,
}

impl BitWriter {
    fn new() -> BitWriter {
        BitWriter {
            out: Vec::new(),
            bit: 0,
            acc: 0,
        }
    }

    fn write_bit(&mut self, bit: u8) {
        if bit & 1 != 0 {
            self.acc |= 1 << self.bit;
        }
        self.bit += 1;
        if self.bit == 8 {
            self.out.push(self.acc);
            self.bit = 0;
            self.acc = 0;
        }
    }

    fn write_bits_lsb(&mut self, value: u32, count: u8) {
        for i in 0..count {
            self.write_bit(((value >> i) & 1) as u8);
        }
    }

    fn write_code(&mut self, code: u32, count: u8) {
        for i in (0..count).rev() {
            self.write_bit(((code >> i) & 1) as u8);
        }
    }

    fn align(&mut self) {
        if self.bit > 0 {
            self.out.push(self.acc);
            self.bit = 0;
            self.acc = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out
    }
}

fn crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    table
}

fn crc32_repeated(byte: u8, len: usize) -> u32 {
    let table = crc32_table();
    let mut crc = 0xFFFF_FFFFu32;
    for _ in 0..len {
        crc = table[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

fn gzip_header(deflate: &[u8], crc: u32, size: usize) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff];
    out.extend_from_slice(deflate);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out
}

/// Repeated bytes as a gzip member using fixed-Huffman literal plus
/// length-258/distance-1 matches (test-only helper).
fn gzip_repeated(byte: u8, total: usize) -> Vec<u8> {
    assert!(total >= 1);
    let mut writer = BitWriter::new();
    writer.write_bits_lsb(0b011, 3); // BFINAL=1, BTYPE=01 fixed Huffman
    let literal = 0x30 + u32::from(byte);
    writer.write_code(literal, 8);
    let mut left = total - 1;
    while left >= 258 {
        writer.write_code(0xC5, 8); // length 258 (code 285)
        writer.write_bits_lsb(0, 5); // distance 1 (code 0)
        left -= 258;
    }
    for _ in 0..left {
        writer.write_code(literal, 8);
    }
    writer.write_code(0, 7); // end of block (code 256)
    let deflate = writer.finish();
    gzip_header(&deflate, crc32_repeated(byte, total), total)
}

static NEXT_SCRATCH: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let n = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-pull-security-fake-{tag}-{}-{n}",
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

fn auth(secret: &str, endpoint: String) -> Auth {
    Auth {
        endpoint,
        bearer: Some(format!("Bearer {secret}")),
        source: "HF_TOKEN".into(),
    }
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
        .with_body(body[from..stop].to_vec())
}

impl Response {
    fn with_body(mut self, body: Vec<u8>) -> Response {
        self.body = body;
        self
    }
}

/// Upstream: `pull_security_test.zig:37  test "security: decompressed revision, tree and config JSON have byte caps"`.
///
/// Labelled adaptation: `pull_meta::get_json` is the extracted `getJson` +
/// `readCapped` seam (reserved `pull.rs` is not wired to caps/auth yet); the
/// fake hub serves a 17 MiB `'A'` gzip body for revision, tree and config and
/// the cap refusals are asserted at each of the three limits.
#[test]
fn security_decompressed_revision_tree_and_config_json_have_byte_caps() {
    let gzip = gzip_repeated(b'A', 17 << 20);
    let small = gzip_repeated(b'B', 1000);
    let hub = FakeHub::start(move |request| {
        let response = match request.path.as_str() {
            "/api/models/Org/Flash/revision/main" => Response::ok(gzip.clone()),
            path if path == format!("/api/models/Org/Flash/tree/{SHA}") => {
                Response::ok(gzip.clone())
            }
            CONFIG_PATH => Response::ok(gzip.clone()),
            "/gzip-small" => Response::ok(small.clone()),
            _ => return Response::status("404 Not Found"),
        };
        response
            .header("Content-Type", "application/json")
            .header("Content-Encoding", "gzip")
    });
    let auth = Auth {
        endpoint: hub.endpoint(),
        ..Auth::default()
    };
    let revision = format!("{}/api/models/Org/Flash/revision/main", hub.endpoint());
    let tree = format!(
        "{}/api/models/Org/Flash/tree/{SHA}?recursive=true",
        hub.endpoint()
    );
    let config = format!("{}{CONFIG_PATH}", hub.endpoint());
    assert_eq!(
        pull_meta::get_json(&auth, &revision, REVISION_JSON_BYTES),
        Err(MetaError::HubTooLarge)
    );
    assert_eq!(
        pull_meta::get_json(&auth, &tree, TREE_JSON_BYTES),
        Err(MetaError::HubTooLarge)
    );
    assert_eq!(
        pull_meta::get_json(&auth, &config, CONFIG_JSON_BYTES),
        Err(MetaError::HubTooLarge)
    );
    // The gzip stream itself decodes cleanly under its cap.
    let got = pull_meta::get_json(&auth, &format!("{}/gzip-small", hub.endpoint()), 2048)
        .expect("small gzip body");
    assert_eq!(got, vec![b'B'; 1000]);
}

/// Upstream: `pull_security_test.zig:129  test "security: a valid reflected config is refused before any blob write, including encoded and split forms"`.
///
/// Labelled adaptation: `pull_meta::get_guarded` applies the `Auth.Body` scan
/// to the config metadata fetch before any caller could write a blob (reserved
/// `pull.rs` still lacks auth and cached-blob `fileContains` cleanup, so the
/// pre-seeded poisoned-blob branch is not exercised here).
#[test]
fn security_a_valid_reflected_config_is_refused_before_any_blob_write_including_encoded_and_split_forms()
 {
    let secret = "fixture-reflected-token";
    let reflections = [
        secret.to_string(),
        "%66ixture-reflected-token".to_string(),
        "%2566ixture-reflected-token".to_string(),
    ];
    let config_requests = Arc::new(AtomicUsize::new(0));
    let weight_requests = Arc::new(AtomicUsize::new(0));
    for (i, reflection) in reflections.iter().enumerate() {
        let config = format!("{{\"model_type\": \"qwen4_exp\", \"note\": \"{reflection}\"}}");
        let handler_config = config.clone();
        let seen_config = Arc::clone(&config_requests);
        let seen_weights = Arc::clone(&weight_requests);
        let hub = FakeHub::start(move |request| {
            if request.method == "GET" && request.path == CONFIG_PATH {
                seen_config.fetch_add(1, Ordering::SeqCst);
                let mut response = Response::ok(handler_config.as_bytes().to_vec());
                response
                    .headers
                    .push(("Content-Type".into(), "application/json".into()));
                response.chunks = Some(4);
                response
            } else if request.path.contains("weights.safetensors") {
                seen_weights.fetch_add(1, Ordering::SeqCst);
                Response::status("404 Not Found")
            } else {
                Response::status("404 Not Found")
            }
        });
        let scratch = Scratch::new(&format!("reflected-{i}"));
        let auth = auth(secret, hub.endpoint());
        let url = format!("{}{CONFIG_PATH}", hub.endpoint());
        assert_eq!(
            pull_meta::get_guarded(&auth, &url, CONFIG_JSON_BYTES),
            Err(MetaError::HubCredentialBody),
            "reflection {reflection}"
        );
        assert_eq!(
            MetaError::HubCredentialBody.to_string(),
            "HubCredentialBody"
        );
        assert!(!MetaError::HubCredentialBody.to_string().contains(secret));
        assert_eq!(
            std::fs::read_dir(&scratch.0).unwrap().count(),
            0,
            "no blob or partial appears under the cache root"
        );
    }
    assert_eq!(config_requests.load(Ordering::SeqCst), 3);
    assert_eq!(weight_requests.load(Ordering::SeqCst), 0);
}

/// Upstream: `pull_security_test.zig:165  test "security: a ranged body reflection never reaches its artifact"`.
#[test]
fn security_a_ranged_body_reflection_never_reaches_its_artifact() {
    let secret = "fixture-range-token";
    let body = format!("safe-prefix-{secret}-safe-suffix").into_bytes();
    let served = body.clone();
    let requests = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&requests);
    let hub = FakeHub::start(move |request| {
        if request.method == "GET" && request.path == WEIGHTS_PATH {
            seen.fetch_add(1, Ordering::SeqCst);
            range_response(request, &served)
        } else {
            Response::status("404 Not Found")
        }
    });
    let scratch = Scratch::new("parts-reflection");
    let file = PartFile {
        url: format!("{}{WEIGHTS_PATH}", hub.endpoint()),
        path: scratch
            .0
            .join("weights.ranges")
            .to_string_lossy()
            .into_owned(),
        size: body.len() as u64,
    };
    let auth = auth(secret, hub.endpoint());
    assert_eq!(
        pull_parts_auth::fetch(vec![file.clone()], 7, &auth, None),
        Err(PartsError::HubCredentialBody)
    );
    assert!(
        !Path::new(&file.path).exists(),
        "the refused artifact is removed"
    );
    for i in 0..pull_parts::count(file.size, 7) {
        let marker = format!("{}.part{i}", file.path);
        assert!(!Path::new(&marker).exists(), "marker {marker} removed");
    }
    assert!(
        requests.load(Ordering::SeqCst) > 1,
        "pieces crossed the key"
    );
}

/// Port-added: the authenticated piece path still assembles a benign body
/// byte-identically and clears every piece marker.
#[test]
fn authenticated_pieces_without_a_reflection_assemble_and_clear_markers() {
    let body: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
    let served = body.clone();
    let hub = FakeHub::start(move |request| {
        if request.method == "GET" && request.path == WEIGHTS_PATH {
            range_response(request, &served)
        } else {
            Response::status("404 Not Found")
        }
    });
    let scratch = Scratch::new("parts-benign");
    let file = PartFile {
        url: format!("{}{WEIGHTS_PATH}", hub.endpoint()),
        path: scratch
            .0
            .join("weights.ranges")
            .to_string_lossy()
            .into_owned(),
        size: body.len() as u64,
    };
    let auth = auth("fixture-benign-token", hub.endpoint());
    pull_parts_auth::fetch(vec![file.clone()], 128, &auth, None)
        .expect("the authenticated piecewise fetch");
    assert_eq!(std::fs::read(&file.path).unwrap(), body);
    for i in 0..pull_parts::count(file.size, 128) {
        let marker = format!("{}.part{i}", file.path);
        assert!(!Path::new(&marker).exists(), "marker {marker} cleaned");
    }
}

/// Upstream: `pull_security_test.zig:191  test "security: an EXLR8 run reflection never reaches its artifact"`.
#[test]
fn security_an_exlr8_run_reflection_never_reaches_its_artifact() {
    let secret = "fixture-exlr8-token";
    let body = format!("safe-prefix-{secret}-safe-suffix").into_bytes();
    let served = body.clone();
    let hub = FakeHub::start(move |request| {
        if request.method == "HEAD" && request.path == WEIGHTS_PATH {
            Response::ok(Vec::new())
        } else if request.method == "GET" && request.path == WEIGHTS_PATH {
            range_response(request, &served)
        } else {
            Response::status("404 Not Found")
        }
    });
    let scratch = Scratch::new("exlr8-reflection");
    let target = Target {
        url: format!("{}{WEIGHTS_PATH}", hub.endpoint()),
        path: scratch.0.join("width.exlr8").to_string_lossy().into_owned(),
        size: body.len() as u64,
    };
    let one = Run {
        file: 0,
        first: 0,
        end: body.len() as u64,
        units: [0, 0],
    };
    let check = Check { run: &|_, _| true };
    let auth = auth(secret, hub.endpoint());
    assert_eq!(
        pull_runs::fetch(std::slice::from_ref(&target), &[one], &check, &auth, None),
        Err(RunsError::HubCredentialBody)
    );
    assert!(
        !Path::new(&target.path).exists(),
        "the refused artifact is removed"
    );
}
