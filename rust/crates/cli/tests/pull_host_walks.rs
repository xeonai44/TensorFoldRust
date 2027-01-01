//! Host-only fake-hub walks left from `zig/src/cli/pull_test.zig` and
//! `pull_security_test.zig`: a body past the manifest size never writes past
//! that size (`pull_test.zig:498`), a cache held by another mutation refuses
//! before the network or any repo folder (`pull_test.zig:580`), and an EXLR8
//! run reflection never reaches its artifact (`pull_security_test.zig:191`).
//!
//! Every hub listens on 127.0.0.1 and every input is synthesized in-test.

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tensorfold_core::folder_lock;
use tensorfold_native::pull;
use tensorfold_native::pull_auth::{Auth, EnvMap};
use tensorfold_native::pull_runs::{self, Check, Error, Run, Target};

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";

/// A synchronous loopback HTTP server answering one request per connection.
struct FakeHub {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHub {
    fn start(handler: impl Fn(&str, &str, &str) -> Option<Vec<u8>> + Send + 'static) -> FakeHub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !shared_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 8192];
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
                        let head = String::from_utf8_lossy(&buf[..end]).into_owned();
                        let mut lines = head.split("\r\n");
                        let mut first = lines.next().unwrap_or("").split(' ');
                        let method = first.next().unwrap_or("");
                        let target = first.next().unwrap_or("");
                        let path = target.split('?').next().unwrap_or(target);
                        let answer = handler(method, path, &head).unwrap_or_else(|| {
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_vec()
                        });
                        let _ = stream.write_all(&answer);
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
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
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn reply(status: &str, body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn range_from(head: &str) -> Option<(usize, usize)> {
    for line in head.split("\r\n") {
        let Some(colon) = line.find(':') else {
            continue;
        };
        if line[..colon].eq_ignore_ascii_case("range") {
            let spec = line[colon + 1..].trim().strip_prefix("bytes=")?;
            let (a, b) = spec.split_once('-')?;
            return Some((a.parse().ok()?, b.parse().ok()?));
        }
    }
    None
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let path = std::env::temp_dir().join(format!(
            "tf-pull-host-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }

    fn str(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Upstream: `pull_test.zig:498  test "security: a hub response cannot write beyond the manifest file size"`.
#[test]
fn security_a_hub_response_cannot_write_beyond_the_manifest_file_size() {
    let config =
        br#"{"model_type": "qwen4_exp", "quantization": {"bits": 6, "group_size": 32}, "max_position_embeddings": 262144}"#;
    let config_sha = sha256_hex(config);
    let overflow_oid = "1".repeat(64);
    let overflow_oid_in_hub = overflow_oid.clone();
    let overflow_body = vec![0xA5u8; 5000];
    let config_body = config.to_vec();
    let hub_body = overflow_body.clone();
    let sha_for_tree = SHA.to_string();
    let config_oid = config_sha.clone();
    let hub = FakeHub::start(move |method, path, _| {
        if method != "GET" {
            return None;
        }
        if path == "/api/models/Org/Flash/revision/main" {
            return Some(reply("200 OK", format!(r#"{{"sha": "{SHA}"}}"#).as_bytes()));
        }
        if path == format!("/api/models/Org/Flash/tree/{sha_for_tree}") {
            let tree = format!(
                r#"[{{"type":"file","path":"config.json","size":{},"lfs":{{"oid":"{config_oid}","size":{}}}}},{{"type":"file","path":"overflow.bin","size":8,"lfs":{{"oid":"{overflow_oid_in_hub}","size":8}}}}]"#,
                config_body.len(),
                config_body.len()
            );
            return Some(reply("200 OK", tree.as_bytes()));
        }
        if path == format!("/Org/Flash/resolve/{sha_for_tree}/config.json") {
            return Some(reply("200 OK", &config_body));
        }
        if path == format!("/Org/Flash/resolve/{sha_for_tree}/overflow.bin") {
            return Some(reply("200 OK", &hub_body));
        }
        None
    });
    let root = Scratch::new("size");
    let mut env = EnvMap::new();
    env.insert("HF_ENDPOINT".into(), hub.endpoint());
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(root.str()), "Org/Flash");
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("size mismatch"), "{text}");
    let partial = root
        .0
        .join("models--Org--Flash/blobs")
        .join(format!("{overflow_oid}.incomplete"));
    let written = std::fs::metadata(&partial).map_or(0, |m| m.len());
    assert!(
        written <= 8,
        "wrote {written} bytes past the 8-byte manifest size"
    );
    assert!(
        !root
            .0
            .join(format!("models--Org--Flash/blobs/{overflow_oid}"))
            .exists()
    );
}

/// Upstream: `pull_test.zig:580  test "pull refuses cache mutation while rm holds the cache directory"`.
#[test]
fn pull_refuses_cache_mutation_while_rm_holds_the_cache_directory() {
    let root = Scratch::new("lock");
    let lease = folder_lock::hold(&root.0, true).unwrap();
    let mut env = EnvMap::new();
    env.insert("HF_ENDPOINT".into(), "http://127.0.0.1:1".into());
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(&env), Some(root.str()), "Org/Flash");
    drop(lease);
    let text = String::from_utf8_lossy(&out);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("cache"), "{text}");
    assert!(text.contains("Busy"), "{text}");
    assert!(!root.0.join("models--Org--Flash").exists());
}

/// Upstream: `pull_security_test.zig:191  test "security: an EXLR8 run reflection never reaches its artifact"`.
#[test]
fn security_an_exlr8_run_reflection_never_reaches_its_artifact() {
    let secret = "fixture-exlr8-token";
    let weights = format!("safe-prefix-{secret}-safe-suffix").into_bytes();
    let weights_path = format!("/Org/Flash/resolve/{SHA}/width.exlr8");
    let hub_body = weights.clone();
    let served_path = weights_path.clone();
    let total = weights.len();
    let hub = FakeHub::start(move |method, path, head| {
        if method == "HEAD" {
            return Some(reply("200 OK", b""));
        }
        if method == "GET" && path == served_path {
            let (from, to) = range_from(head).unwrap_or((0, total - 1));
            let stop = (to + 1).min(total);
            let body = &hub_body[from..stop];
            let mut out = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{total}\r\nConnection: close\r\n\r\n",
                body.len(),
                stop - 1
            )
            .into_bytes();
            out.extend_from_slice(body);
            return Some(out);
        }
        None
    });
    let root = Scratch::new("exlr8-reflect");
    let target_path = root.0.join("width.exlr8");
    let target = Target {
        url: format!("{}{}", hub.endpoint(), weights_path),
        path: target_path.to_string_lossy().into_owned(),
        size: weights.len() as u64,
    };
    let run = Run {
        file: 0,
        first: 0,
        end: weights.len() as u64,
        units: [0, 0],
    };
    let check = Check { run: &|_, _| true };
    let auth = Auth {
        endpoint: hub.endpoint(),
        bearer: Some(format!("Bearer {secret}")),
        source: "HF_TOKEN".into(),
    };
    let result = pull_runs::fetch(&[target], &[run], &check, &auth, None);
    assert_eq!(result, Err(Error::HubCredentialBody));
    assert!(!Path::new(&target_path).exists());
}
