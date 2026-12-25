//! A loopback HTTP fake for the benchmark tests: scripted replies, pauses
//! between writes, recorded requests.
//!
//! Port of `zig/src/server/benchmark_fake.zig` (330 lines), test-only in the port.

use std::io::{Read, Write as _};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A test gate a scripted write waits on until the test releases it.
#[derive(Debug, Default)]
pub struct Gate {
    open: Mutex<bool>,
    cv: std::sync::Condvar,
}

impl Gate {
    pub fn new() -> Arc<Gate> {
        Arc::new(Gate::default())
    }
    pub fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }
    fn wait(&self) {
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
    }
}

/// Write bytes, then wait on a gate and pause.
#[derive(Clone, Debug)]
pub struct Write {
    pub bytes: Vec<u8>,
    pub pause_ms: u32,
    pub after: Option<Arc<Gate>>,
}

impl Write {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Write {
        Write {
            bytes: bytes.into(),
            pause_ms: 0,
            after: None,
        }
    }
    pub fn paused(bytes: impl Into<Vec<u8>>, pause_ms: u32) -> Write {
        Write {
            bytes: bytes.into(),
            pause_ms,
            after: None,
        }
    }
    pub fn gated(bytes: impl Into<Vec<u8>>, after: Arc<Gate>) -> Write {
        Write {
            bytes: bytes.into(),
            pause_ms: 0,
            after: Some(after),
        }
    }
}

/// ``METHOD path`` and its replies: the nth match plays ``replies[min(n, len - 1)]``.
pub struct Route {
    pub method: String,
    pub path: String,
    pub replies: Vec<Vec<Write>>,
    pub tunnel: bool,
}

impl Route {
    pub fn new(method: &str, path: &str, replies: Vec<Vec<Write>>) -> Route {
        Route {
            method: method.to_string(),
            path: path.to_string(),
            replies,
            tunnel: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub head: Vec<u8>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<Vec<u8>> {
        for line in self.head.split(|b| *b == b'\n').skip(1) {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            let Some(colon) = line.iter().position(|b| *b == b':') else {
                continue;
            };
            let k = String::from_utf8_lossy(&line[..colon]);
            if k.trim().eq_ignore_ascii_case(name) {
                let mut v = &line[colon + 1..];
                while v.first() == Some(&b' ') {
                    v = &v[1..];
                }
                return Some(v.to_vec());
            }
        }
        None
    }
}

pub struct Fake {
    pub port: u16,
    shared: Arc<Mutex<Internal>>,
    accept: Option<std::thread::JoinHandle<()>>,
}

struct Internal {
    routes: Vec<Route>,
    key_file: Option<std::path::PathBuf>,
    refused: usize,
    seen: Vec<Request>,
    stop: Arc<AtomicBool>,
}

impl Fake {
    pub fn start(routes: Vec<Route>) -> Fake {
        Fake::start_keyed(routes, None)
    }

    pub fn start_keyed(routes: Vec<Route>, key_file: Option<&std::path::Path>) -> Fake {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake");
        let port = listener.local_addr().expect("addr").port();
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Mutex::new(Internal {
            routes,
            key_file: key_file.map(|p| p.to_path_buf()),
            refused: 0,
            seen: Vec::new(),
            stop: stop.clone(),
        }));
        let s = shared.clone();
        let handle = std::thread::spawn(move || {
            listener.set_nonblocking(true).expect("nonblocking");
            while !stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((conn, _)) => {
                        let shared = s.clone();
                        std::thread::spawn(move || handle_conn(conn, shared));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Fake {
            port,
            shared,
            accept: Some(handle),
        }
    }

    pub fn url(&self, suffix: &str) -> String {
        format!("http://127.0.0.1:{}{suffix}", self.port)
    }

    pub fn stop(mut self) {
        self.shared.lock().unwrap().stop.store(true, Ordering::Release);
        if let Some(h) = self.accept.take() {
            let _ = h.join();
        }
    }

    pub fn count(&self) -> usize {
        self.shared.lock().unwrap().seen.len()
    }

    pub fn request(&self, i: usize) -> Request {
        self.shared.lock().unwrap().seen[i].clone()
    }

    pub fn header(&self, i: usize, name: &str) -> Option<Vec<u8>> {
        self.request(i).header(name)
    }

    pub fn refusals(&self) -> usize {
        self.shared.lock().unwrap().refused
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.shared.lock().unwrap().stop.store(true, Ordering::Release);
        if let Some(h) = self.accept.take() {
            let _ = h.join();
        }
    }
}

fn handle_conn(mut conn: TcpStream, shared: Arc<Mutex<Internal>>) {
    let _ = conn.set_nonblocking(false);
    let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 64 << 10];
    let head_end = loop {
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            break pos;
        }
        match conn.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };
    let head = buf[..head_end].to_vec();
    let head_text = String::from_utf8_lossy(&head).into_owned();
    let mut first = head_text.split("\r\n").next().unwrap_or("").split(' ');
    let method = first.next().unwrap_or("").to_string();
    let path = first.next().unwrap_or("").to_string();
    let mut content_length = 0usize;
    for line in head_text.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while buf.len() < head_end + 4 + content_length {
        match conn.read(&mut tmp) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    }
    let body_end = (head_end + 4 + content_length).min(buf.len());
    let body = buf[head_end + 4..body_end].to_vec();

    let (play, stopped) = {
        let mut guard = shared.lock().unwrap();
        if let Some(key_file) = guard.key_file.clone() {
            let allowed = if method == "GET" && path == "/health" {
                true
            } else {
                match std::fs::read_to_string(&key_file) {
                    Ok(k) => {
                        let key = k.trim_matches(|c| c == '\r' || c == '\n').to_string();
                        let header = Request {
                            method: method.clone(),
                            path: path.clone(),
                            head: head.clone(),
                            body: body.clone(),
                        }
                        .header("authorization");
                        match header {
                            Some(bytes) => {
                                let decoded: String =
                                    bytes.iter().map(|&b| b as char).collect();
                                decoded == format!("Bearer {key}")
                            }
                            None => false,
                        }
                    }
                    Err(_) => false,
                }
            };
            if !allowed {
                guard.refused += 1;
                drop(guard);
                let _ = conn.write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                return;
            }
        }
        let before = guard
            .seen
            .iter()
            .filter(|s| s.method == method && s.path == path)
            .count();
        guard.seen.push(Request {
            method: method.clone(),
            path: path.clone(),
            head,
            body,
        });
        let route = guard
            .routes
            .iter()
            .find(|r| r.method == method && r.path == path);
        let played = route.map(|r| {
            let idx = before.min(r.replies.len().saturating_sub(1));
            (r.replies[idx].clone(), r.tunnel)
        });
        let stopped = guard.stop.load(Ordering::Acquire);
        (played, stopped)
    };
    if stopped {
        return;
    }
    let Some((writes, tunnel)) = play else {
        let _ = conn.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        return;
    };
    for w in writes {
        if shared.lock().unwrap().stop.load(Ordering::Acquire) {
            return;
        }
        if conn.write_all(&w.bytes).is_err() {
            return;
        }
        if let Some(gate) = &w.after {
            gate.wait();
        }
        if w.pause_ms > 0 {
            std::thread::sleep(Duration::from_millis(u64::from(w.pause_ms)));
        }
    }
    if tunnel {
        let mut rest = [0u8; 4096];
        while let Ok(n) = conn.read(&mut rest) {
            if n == 0 {
                break;
            }
        }
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

pub fn head_of(status: &str, content_type: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

pub fn json_reply(status: &str, body: &str) -> Vec<Write> {
    let text = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    vec![Write::new(text)]
}

pub fn event(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// A completion stream of two text deliveries ``gap_ms`` apart, a finish, usage and DONE.
pub fn reply(chat: bool, completion: u64, gap_ms: u32) -> Vec<Write> {
    drafted(chat, completion, gap_ms, "")
}

pub fn drafted(chat: bool, completion: u64, gap_ms: u32, speculative: &str) -> Vec<Write> {
    let first = if chat {
        "{\"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \"synthetic\"}}]}"
    } else {
        "{\"choices\": [{\"index\": 0, \"text\": \"synthetic\"}]}"
    };
    let second = if chat {
        "{\"choices\": [{\"index\": 0, \"delta\": {\"content\": \" output\"}}]}"
    } else {
        "{\"choices\": [{\"index\": 0, \"text\": \" output\"}]}"
    };
    let plain = "{\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"length\"}], \"tensorfold\": {\"tokens_per_second\": 42.0, \"prefill_seconds\": 0.03, \"seconds\": 0.2, \"token_sha\": \"0123456789ab\"}";
    let final_chunk = if speculative.is_empty() {
        format!("{plain}}}")
    } else {
        format!("{plain}, \"speculative\": {{{speculative}}}}}")
    };
    let usage = format!(
        "{{\"choices\": [], \"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": {completion}, \"prompt_tokens_details\": {{\"cached_tokens\": 0}}}}}}"
    );
    let mut head = head_of("200 OK", "text/event-stream");
    head.extend_from_slice(b": keepalive\n\n");
    head.extend_from_slice(event(first).as_bytes());
    vec![
        Write::paused(head, gap_ms),
        Write::new(event(second)),
        Write::new(format!(
            "{}{}{}",
            event(&final_chunk),
            event(&usage),
            event("[DONE]")
        )),
    ]
}
