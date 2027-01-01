//! Authenticated EXLR8 sparse-run pulls over `pull_runs::fetch` against a
//! loopback fake hub: runs land at their offsets, holes stay untouched, and a
//! credential completed across a run edge or from bytes on disk is refused
//! before it is written.
//!
//! Mirrors `zig/src/cli/pull_security_test.zig:305` and `:336` (the two
//! sparse-run walks) on the port's existing `pull_runs`/`pull_auth` seams.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tensorfold_native::pull_auth::Auth;
use tensorfold_native::pull_runs::{self, Check, Error, Run, Target};

const WEIGHTS_PATH: &str =
    "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/width.exlr8";
const SPARSE_BEARER: &str = "Bearer fixture-sparse-token";

/// A loopback hub answering HEAD with 200 and `GET` with the requested byte
/// range of `weights` (206, inclusive end), then closing the connection.
struct FakeHub {
    port: u16,
    weights: Vec<u8>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHub {
    fn start(weights: Vec<u8>) -> FakeHub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let shared_stop = Arc::clone(&stop);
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
                } else if method == "GET" && path == WEIGHTS_PATH {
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
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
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
        FakeHub {
            port,
            weights,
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

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let path = std::env::temp_dir().join(format!(
            "tf-pull-sparse-{tag}-{}-{}",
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

/// A 256-byte release of binary bytes, with `text` placed at `at` when given.
fn release(text: &[u8], at: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..256).map(|i| ((i * 151 + 7) % 256) as u8).collect();
    bytes[at..at + text.len()].copy_from_slice(text);
    bytes
}

/// An authenticated EXLR8 pull of `ranges` from a 256-byte release, over
/// `existing` bytes already on disk if any.
fn sparse_pull(
    hub: &FakeHub,
    root: &Path,
    ranges: &[(u64, u64)],
    existing: Option<&[u8]>,
) -> (Result<(), Error>, std::path::PathBuf) {
    let path = root.join("width.exlr8");
    match existing {
        Some(bytes) => std::fs::write(&path, bytes).unwrap(),
        None => {
            let _ = std::fs::remove_file(&path);
        }
    }
    let target = Target {
        url: format!("{}{}", hub.endpoint(), WEIGHTS_PATH),
        path: path.to_string_lossy().into_owned(),
        size: hub.weights.len() as u64,
    };
    let runs: Vec<Run> = ranges
        .iter()
        .map(|&(first, end)| Run {
            file: 0,
            first,
            end,
            units: [0, 0],
        })
        .collect();
    let check = Check { run: &|_, _| true };
    let auth = Auth {
        endpoint: hub.endpoint(),
        bearer: Some(SPARSE_BEARER.into()),
        source: "HF_TOKEN".into(),
    };
    let result = pull_runs::fetch(&[target], &runs, &check, &auth, None);
    (result, path)
}

/// Upstream: `pull_security_test.zig:305  test "security: an authenticated EXLR8 node pulls its sparse runs and trailing holes as main does"`.
#[test]
fn security_an_authenticated_exlr8_node_pulls_its_sparse_runs_and_trailing_holes_as_main_does() {
    let scratch = Scratch::new("runs");
    let weights = release(b"", 0);
    let range_sets: &[&[(u64, u64)]] = &[&[(0, 16), (64, 80)], &[(16, 32)], &[(8, 40), (200, 256)]];
    for ranges in range_sets {
        let hub = FakeHub::start(weights.clone());
        let (result, path) = sparse_pull(&hub, &scratch.0, ranges, None);
        result.expect("the sparse pull");
        let got = std::fs::read(&path).unwrap();
        assert_eq!(got.len(), weights.len());
        let mut next = 0usize;
        for &(first, end) in *ranges {
            let (first, end) = (first as usize, end as usize);
            // each run is the release's bytes, every hole is left untouched
            for b in &got[next..first] {
                assert_eq!(*b, 0);
            }
            assert_eq!(&got[first..end], &weights[first..end]);
            next = end;
        }
        for b in &got[next..] {
            assert_eq!(*b, 0);
        }
        // a second pull over the same file reuses it and leaves the same bytes
        let hub2 = FakeHub::start(weights.clone());
        let (again, again_path) = sparse_pull(&hub2, &scratch.0, ranges, Some(&got));
        again.expect("the repeated sparse pull");
        assert_eq!(std::fs::read(&again_path).unwrap(), got);
    }
}

/// Upstream: `pull_security_test.zig:336  test "security: a key completed across a sparse run's edge with bytes on disk is refused before it is written"`.
#[test]
fn security_a_key_completed_across_a_sparse_runs_edge_with_bytes_on_disk_is_refused_before_it_is_written()
 {
    let scratch = Scratch::new("edge");
    let secret = SPARSE_BEARER.strip_prefix("Bearer ").unwrap().as_bytes();

    // inside a run, at a gap and at the release's end
    let hub = FakeHub::start(release(secret, 70));
    let (result, path) = sparse_pull(&hub, &scratch.0, &[(0, 16), (64, 96)], None);
    assert_eq!(result, Err(Error::HubCredentialBody));
    assert!(!path.exists(), "the refused artifact is removed");

    // the key's head already on disk before a run, its rest brought by the run
    let mut disk = vec![0u8; 256];
    disk[40..48].copy_from_slice(&secret[..8]);
    let hub = FakeHub::start(release(&secret[8..], 48));
    let (result, path) = sparse_pull(&hub, &scratch.0, &[(48, 64)], Some(&disk));
    assert_eq!(result, Err(Error::HubCredentialBody));
    assert!(!path.exists(), "the refused artifact is removed");

    // a run's last bytes begin the key and the bytes after it on disk end it
    let mut after = vec![0u8; 256];
    after[16..16 + secret.len() - 8].copy_from_slice(&secret[8..]);
    let hub = FakeHub::start(release(&secret[..8], 8));
    let (result, path) = sparse_pull(&hub, &scratch.0, &[(0, 16)], Some(&after));
    assert_eq!(result, Err(Error::HubCredentialBody));
    assert!(!path.exists(), "the refused artifact is removed");
}
