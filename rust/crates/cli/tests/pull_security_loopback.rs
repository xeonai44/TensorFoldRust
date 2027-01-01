//! Loopback-only host walks for the two remaining EXLR8 reflection/whole-file
//! security tests in `zig/src/cli`.
//!
//! - `zig/src/cli/pull_security_test.zig:191` ("security: an EXLR8 run
//!   reflection never reaches its artifact") through `pull_runs::fetch`.
//! - `zig/src/cli/pull_test.zig:467` ("an EXLR8 node's whole files land in a
//!   relative directory, small files and LFS pieces alike") through
//!   `pull_exlr8::fetch_whole`.
//!
//! Labelled adaptations: an in-process loopback fake hub replaces the Zig
//! `FakeHub`; the run walk fills the target with the release's bytes through
//! `pull_runs::get`; the whole-file walk addresses a temporary scratch
//! directory and identical release bytes. No network beyond 127.0.0.1 and no
//! fixture files (all payloads are synthesized inline).

use sha1::Digest as _;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tensorfold_native::pull_auth::Auth;
use tensorfold_native::pull_exlr8::{self, Entry};
use tensorfold_native::pull_runs::{self, Check, Error, Run, Target};

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";

struct Hub {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Hub {
    fn start(config: Vec<u8>, weights: Vec<u8>) -> Hub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
        let shared_config = config.clone();
        let shared_weights = weights.clone();
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if shared_stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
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
                let head = String::from_utf8_lossy(&buf[..end]);
                let mut lines = head.split("\r\n");
                let mut first = lines.next().unwrap_or("").split(' ');
                let method = first.next().unwrap_or("");
                let target = first.next().unwrap_or("");
                let path = target.split('?').next().unwrap_or(target);
                if method == "HEAD" {
                    let response =
                        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(response.as_bytes());
                } else if path
                    == "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/config.json"
                {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        shared_config.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&shared_config);
                } else if path
                    == "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/width.exlr8"
                    || path
                        == "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/weights.safetensors"
                {
                    let mut range: Option<(usize, usize)> = None;
                    for line in lines {
                        if let Some(colon) = line.find(':') {
                            if line[..colon].eq_ignore_ascii_case("range") {
                                let value = line[colon + 1..].trim();
                                if let Some(spec) = value.strip_prefix("bytes=") {
                                    if let Some((a, b)) = spec.split_once('-') {
                                        if let (Ok(from), Ok(to)) =
                                            (a.parse::<usize>(), b.parse::<usize>())
                                        {
                                            range = Some((from, to));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    match range {
                        Some((from, to)) if from < shared_weights.len() => {
                            let stop = (to + 1).min(shared_weights.len());
                            let body = &shared_weights[from..stop];
                            let head = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                                body.len(),
                                from,
                                stop - 1,
                                shared_weights.len()
                            );
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(body);
                        }
                        _ => {
                            let head = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                shared_weights.len()
                            );
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(&shared_weights);
                        }
                    }
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
                let _ = stream.flush();
            }
        });
        Hub {
            port,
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
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let path = std::env::temp_dir().join(format!(
            "tf-pull-security-loopback-{tag}-{}-{}",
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
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sha256_hex(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest as _;
    let mut hash = sha2::Sha256::new();
    hash.update(bytes);
    hash.finalize().into()
}

fn git_sha1(bytes: &[u8]) -> [u8; 20] {
    let mut hash = sha1::Sha1::new();
    hash.update(format!("blob {}\0", bytes.len()).as_bytes());
    hash.update(bytes);
    hash.finalize().into()
}

/// Upstream: `pull_security_test.zig:191  test "security: an EXLR8 run reflection never reaches its artifact"`.
#[test]
fn security_an_exlr8_run_reflection_never_reaches_its_artifact() {
    let secret = "fixture-exlr8-token";
    let mut payload = b"safe-prefix-".to_vec();
    payload.extend_from_slice(secret.as_bytes());
    payload.extend_from_slice(b"-safe-suffix");
    let hub = Hub::start(b"{}".to_vec(), payload.clone());
    let scratch = Scratch::new("run-reflection");
    let path = scratch.0.join("width.exlr8");
    let target = Target {
        url: format!("{}/Org/Flash/resolve/{SHA}/width.exlr8", hub.endpoint()),
        path: path.to_string_lossy().into_owned(),
        size: payload.len() as u64,
    };
    let runs = [Run {
        file: 0,
        first: 0,
        end: payload.len() as u64,
        units: [0, 0],
    }];
    let check = Check { run: &|_, _| true };
    let auth = Auth {
        endpoint: hub.endpoint(),
        bearer: Some(format!("Bearer {secret}")),
        source: "HF_TOKEN".into(),
    };
    let result = pull_runs::fetch(&[target], &runs, &check, &auth, None);
    assert_eq!(result, Err(Error::HubCredentialBody));
    assert!(
        !Path::new(&path).exists(),
        "the refused artifact is removed"
    );
}

/// Upstream: `pull_test.zig:467  test "an EXLR8 node's whole files land in a relative directory, small files and LFS pieces alike"`.
#[test]
fn an_exlr8_nodes_whole_files_land_in_a_relative_directory_small_files_and_lfs_pieces_alike() {
    let config = b"{\"model_type\": \"qwen4_exp\"}".to_vec();
    let weights = vec![0xA5u8; 5000];
    let hub = Hub::start(config.clone(), weights.clone());
    let scratch = Scratch::new("whole-files");
    let dir = scratch.0.join("relative/members");
    std::fs::create_dir_all(&dir).unwrap();
    let whole = [
        Entry {
            path: "config.json".into(),
            size: config.len() as u64,
            sha256: None,
            git_sha1: Some(git_sha1(&config)),
        },
        Entry {
            path: "weights.safetensors".into(),
            size: weights.len() as u64,
            sha256: Some(sha256_hex(&weights)),
            git_sha1: None,
        },
    ];
    let auth = Auth {
        endpoint: hub.endpoint(),
        bearer: None,
        source: String::new(),
    };
    let mut out = Vec::new();
    let mut err = Vec::new();
    let got = pull_exlr8::fetch_whole(
        &mut out,
        &mut err,
        &auth,
        "Org/Flash",
        SHA,
        &dir.to_string_lossy(),
        &whole,
    );
    assert_eq!(got, Ok(2));
    assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), config);
    assert_eq!(
        std::fs::read(dir.join("weights.safetensors")).unwrap(),
        weights
    );
}
