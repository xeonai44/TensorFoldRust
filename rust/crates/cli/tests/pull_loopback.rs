//! Host-safe loopback walks of remaining `zig/src/cli` pull tests.
//!
//! Mirrors the host-safe, loopback-only walks left out of the existing cli
//! modules:
//! - `zig/src/cli/pull_test.zig:305` (downloads, retries a cut body, resumes,
//!   cached blobs, family refusal, DFlash2 drafter, bad repo id);
//! - `zig/src/cli/pull_test.zig:528` (nested shard folder inside the snapshot);
//! - `zig/src/cli/pull_test.zig:553` (reserved TensorFold tree path refused);
//! - `zig/src/cli/pull_repair_test.zig:83` (ref read before creating absent
//!   blob or snapshot directories);
//! - `zig/src/cli/pull_repair_test.zig:116` (symlinked cache root and parents);
//! - `zig/src/cli/pull_repair_test.zig:189` (redirected snapshots directory);
//! - `zig/src/cli/pull_proxy_test.zig:365` (close-delimited read failure
//!   persists buffered bytes before range resume).
//!
//! Labelled adaptations: this drives the port's `pull::run_with` entry with an
//! in-process loopback fake hub; the Rust tree reader requires an `oid` on
//! non-LFS entries, so the synthetic `Org/Draft` and `Org/DFlash` tree replies
//! carry the git blob oid (upstream's replies omit it); the reserved-path
//! diagnostic says "not a portable snapshot path; refusing" rather than
//! upstream's "reserves"; Rust reports I/O refusals as code 1 with the message
//! written to `out` instead of throwing. No network beyond 127.0.0.1.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tensorfold_native::pull;
use tensorfold_native::pull_auth::EnvMap;

const SHA_FLASH: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
const SHA_WHOLE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2";
const SHA_DRAFT: &str = "ccccccccccccccccccccccccccccccccccccccc3";
const SHA_DFLASH: &str = "ddddddddddddddddddddddddddddddddddddddd4";
const SHA_RESERVED: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee5";
const CONFIG: &str = "{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 262144}";
const FLAKY: &str = "{\"chat_template\": \"{{ messages }}\"}";
const DFLASH: &str = "{\"model_type\": \"qwen3\", \"architectures\": [\"DFlash2DraftModel\"], \"dflash_config\": {\"block_size\": 8}}";

fn weights() -> Vec<u8> {
    vec![0xA5; 5000]
}

fn nested() -> Vec<u8> {
    vec![0x5A; 1234]
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn git_hex(bytes: &[u8]) -> String {
    let mut hash = sha1::Sha1::new();
    hash.update(format!("blob {}\0", bytes.len()).as_bytes());
    hash.update(bytes);
    hex(&hash.finalize()[..])
}

struct State {
    weights_requests: u64,
    flaky_requests: u64,
    range_starts: u64,
    failures: u64,
}

/// A loopback hub answering revision/tree/config/weights, a cut `flaky.json`,
/// an optional cut weights body, and the reserved-path tree.
struct FakeHub {
    port: u16,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHub {
    fn start(failures: u64) -> FakeHub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(State {
            weights_requests: 0,
            flaky_requests: 0,
            range_starts: 0,
            failures,
        }));
        let shared_stop = Arc::clone(&stop);
        let shared_state = Arc::clone(&state);
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if shared_stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(stream) = stream else { break };
                handle(stream, &shared_state);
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

    fn weights_requests(&self) -> u64 {
        self.state.lock().unwrap().weights_requests
    }

    fn flaky_requests(&self) -> u64 {
        self.state.lock().unwrap().flaky_requests
    }

    fn range_starts(&self) -> u64 {
        self.state.lock().unwrap().range_starts
    }
}

impl Drop for FakeHub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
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

fn respond_json(stream: &mut TcpStream, body: &str) {
    respond(stream, "200 OK", body.as_bytes());
}

fn handle(mut stream: TcpStream, state: &Mutex<State>) {
    let Some(head) = read_head(&mut stream) else {
        return;
    };
    let line = head.split("\r\n").next().unwrap_or("");
    let mut parts = line.split(' ');
    let _method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let path = target.split('?').next().unwrap_or(target);
    let range_from = header(&head, "range").and_then(|v| {
        v.strip_prefix("bytes=")
            .and_then(|r| r.split_once('-'))
            .and_then(|(from, _)| from.trim().parse::<u64>().ok())
    });
    let config_hex = git_hex(CONFIG.as_bytes());
    let flaky_hex = git_hex(FLAKY.as_bytes());
    let dflash_hex = git_hex(DFLASH.as_bytes());
    let weights_sha = sha256_hex(&weights());
    let nested_sha = sha256_hex(&nested());
    let tree = format!(
        "[{{\"type\":\"file\",\"oid\":\"{config_hex}\",\"path\":\"config.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"1111111111111111111111111111111111111111\",\"path\":\"weights.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{weights_sha}\",\"size\":{}}}}},\
{{\"type\":\"file\",\"oid\":\"{flaky_hex}\",\"path\":\"flaky.json\",\"size\":{}}},\
{{\"type\":\"file\",\"oid\":\"3333333333333333333333333333333333333333\",\"path\":\"tensors/model-00001-of-00001.safetensors\",\"size\":{},\"lfs\":{{\"oid\":\"{nested_sha}\",\"size\":{}}}}}]",
        CONFIG.len(),
        weights().len(),
        weights().len(),
        FLAKY.len(),
        nested().len(),
        nested().len()
    );
    let range_path = |repo: &str, sha: &str, tail: &str| format!("/{repo}/resolve/{sha}/{tail}");
    if path == "/api/models/Org/Flash/revision/main" {
        respond_json(&mut stream, &format!("{{\"sha\": \"{SHA_FLASH}\"}}"));
    } else if path == "/api/models/Org/Whole/revision/main" {
        respond_json(&mut stream, &format!("{{\"sha\": \"{SHA_WHOLE}\"}}"));
    } else if path == "/api/models/Org/Draft/revision/main" {
        respond_json(&mut stream, &format!("{{\"sha\": \"{SHA_DRAFT}\"}}"));
    } else if path == format!("/api/models/Org/Draft/tree/{SHA_DRAFT}") {
        // Labelled adaptation: the Rust tree reader keeps non-LFS entries only
        // when they carry an `oid`; upstream's synthetic reply omits it.
        respond_json(
            &mut stream,
            &format!(
                "[{{\"type\": \"file\", \"oid\": \"{config_hex}\", \"path\": \"config.json\", \"size\": 27}}]"
            ),
        );
    } else if path == format!("/Org/Draft/resolve/{SHA_DRAFT}/config.json") {
        respond_json(&mut stream, "{\"model_type\": \"gemma3n\"}");
    } else if path == "/api/models/Org/DFlash/revision/main" {
        respond_json(&mut stream, &format!("{{\"sha\": \"{SHA_DFLASH}\"}}"));
    } else if path == format!("/api/models/Org/DFlash/tree/{SHA_DFLASH}") {
        respond_json(
            &mut stream,
            &format!(
                "[{{\"type\": \"file\", \"oid\": \"{dflash_hex}\", \"path\": \"config.json\", \"size\": {}}}]",
                DFLASH.len()
            ),
        );
    } else if path == format!("/Org/DFlash/resolve/{SHA_DFLASH}/config.json") {
        respond_json(&mut stream, DFLASH);
    } else if path == "/api/models/Org/Reserved/revision/main" {
        respond_json(&mut stream, &format!("{{\"sha\": \"{SHA_RESERVED}\"}}"));
    } else if path == format!("/api/models/Org/Reserved/tree/{SHA_RESERVED}") {
        respond_json(
            &mut stream,
            &format!(
                "[{{\"type\": \"file\", \"oid\": \"0000000000000000000000000000000000000000\", \"path\": \".tensorfold-save-pending\", \"size\": 3}}, \
{{\"type\": \"file\", \"oid\": \"{config_hex}\", \"path\": \"config.json\", \"size\": {}}}]",
                CONFIG.len()
            ),
        );
    } else if path == format!("/Org/Reserved/resolve/{SHA_RESERVED}/config.json") {
        respond_json(&mut stream, CONFIG);
    } else if path == format!("/api/models/Org/Flash/tree/{SHA_FLASH}")
        || path == format!("/api/models/Org/Whole/tree/{SHA_WHOLE}")
    {
        respond_json(&mut stream, &tree);
    } else if path == range_path("Org/Flash", SHA_FLASH, "config.json")
        || path == range_path("Org/Whole", SHA_WHOLE, "config.json")
    {
        respond_json(&mut stream, CONFIG);
    } else if path.ends_with("/flaky.json") {
        let n = {
            let mut st = state.lock().unwrap();
            st.flaky_requests += 1;
            st.flaky_requests
        };
        if n > 1 {
            respond_json(&mut stream, FLAKY);
        } else {
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                FLAKY.len()
            );
            send(&mut stream, head.as_bytes());
            send(&mut stream, &FLAKY.as_bytes()[..FLAKY.len() / 2]);
        }
    } else if path == range_path("Org/Flash", SHA_FLASH, "weights.safetensors") {
        let full = weights();
        let from = range_from.unwrap_or(0);
        let mut cut = false;
        {
            let mut st = state.lock().unwrap();
            st.weights_requests += 1;
            if from > 0 {
                st.range_starts = from;
            }
            if st.failures > 0 {
                st.failures -= 1;
                cut = true;
            }
        }
        let start = from.min(full.len() as u64) as usize;
        let slice = &full[start..];
        let status = if from > 0 {
            "206 Partial Content"
        } else {
            "200 OK"
        };
        let head = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
            slice.len(),
            start,
            full.len() - 1,
            full.len()
        );
        send(&mut stream, head.as_bytes());
        if cut {
            send(&mut stream, &slice[..slice.len().min(500)]);
        } else {
            send(&mut stream, slice);
        }
    } else if path
        == range_path(
            "Org/Flash",
            SHA_FLASH,
            "tensors/model-00001-of-00001.safetensors",
        )
    {
        respond(&mut stream, "200 OK", &nested());
    } else {
        respond(&mut stream, "404 Not Found", b"");
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!(
            "tf-pull-loopback-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn env_for(hub: &FakeHub) -> EnvMap {
    let mut env = HashMap::new();
    env.insert("HF_ENDPOINT".to_string(), hub.endpoint());
    env
}

fn run_pull(env: &EnvMap, root: &Path, spec: &str) -> (u8, String) {
    let mut out = Vec::new();
    let code = pull::run_with(&mut out, Some(env), Some(root.to_str().unwrap()), spec);
    (code, String::from_utf8_lossy(&out).into_owned())
}

/// Upstream: `pull_test.zig:305  test "pull downloads, verifies, retries a cut body, resumes and refuses a family Zig cannot serve"`.
#[test]
fn pull_downloads_verifies_retries_a_cut_body_resumes_and_refuses_a_family_zig_cannot_serve() {
    let hub = FakeHub::start(0);
    let scratch = Scratch::new("download");
    let root = &scratch.0;
    let mut env = env_for(&hub);
    env.insert("HF_TOKEN".to_string(), "fixture-resume-token".to_string());

    let (code, out) = run_pull(&env, root, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let snapshot = root.join(format!("models--Org--Flash/snapshots/{SHA_FLASH}"));
    assert_eq!(
        std::fs::read(snapshot.join("config.json")).unwrap(),
        CONFIG.as_bytes()
    );
    assert_eq!(
        std::fs::read(snapshot.join("weights.safetensors")).unwrap(),
        weights()
    );
    assert_eq!(
        std::fs::read(snapshot.join("tensors/model-00001-of-00001.safetensors")).unwrap(),
        nested()
    );
    assert!(
        root.join(format!(
            "models--Org--Flash/blobs/{}",
            sha256_hex(&nested())
        ))
        .exists()
    );
    let reference = std::fs::read_to_string(root.join("models--Org--Flash/refs/main")).unwrap();
    assert_eq!(reference.trim(), SHA_FLASH);
    assert!(out.contains("weights.safetensors"), "{out}");
    assert_eq!(hub.weights_requests(), 1);
    assert!(
        root.join(format!(
            "models--Org--Flash/blobs/{}",
            sha256_hex(&weights())
        ))
        .exists()
    );
    assert_eq!(hub.flaky_requests(), 2);
    assert!(
        root.join(format!(
            "models--Org--Flash/blobs/{}",
            git_hex(CONFIG.as_bytes())
        ))
        .exists()
    );
    assert!(
        root.join(format!(
            "models--Org--Flash/blobs/{}",
            git_hex(FLAKY.as_bytes())
        ))
        .exists()
    );
    assert_eq!(
        std::fs::read(snapshot.join("flaky.json")).unwrap(),
        FLAKY.as_bytes()
    );

    // A second pull skips the verified blob and touches the weights endpoint no more.
    let (code2, out2) = run_pull(&env, root, "Org/Flash");
    assert_eq!(code2, 0, "{out2}");
    assert_eq!(hub.weights_requests(), 1);
    assert!(out2.contains("weights.safetensors: cached"), "{out2}");
    assert!(
        out2.contains("tensors/model-00001-of-00001.safetensors: cached"),
        "{out2}"
    );
    assert!(out2.contains("flaky.json: cached"), "{out2}");
    assert_eq!(hub.flaky_requests(), 2);

    // A partial blob resumes from its own length.
    let blob_path = root.join(format!(
        "models--Org--Flash/blobs/{}",
        sha256_hex(&weights())
    ));
    let _ = std::fs::remove_file(&blob_path);
    std::fs::write(
        format!("{}.incomplete", blob_path.display()),
        &weights()[..2000],
    )
    .unwrap();
    let (code3, out3) = run_pull(&env, root, "Org/Flash");
    assert_eq!(code3, 0, "{out3}");
    assert_eq!(hub.range_starts(), 2000);
    assert_eq!(hub.weights_requests(), 2);
    assert_eq!(
        std::fs::read(snapshot.join("weights.safetensors")).unwrap(),
        weights()
    );

    // A family Zig cannot serve is refused with the 0.6 line, after the config check only.
    let (refused_code, refused_out) = run_pull(&env, root, "Org/Draft");
    assert_eq!(refused_code, 1, "{refused_out}");
    assert!(refused_out.contains("gemma3n"), "{refused_out}");
    assert!(refused_out.contains("tensorfold@0.6"), "{refused_out}");

    // A DFlash2 drafter repo comes down for serve --drafter although no family serves its model_type.
    let (drafter_code, drafter_out) = run_pull(&env, root, "Org/DFlash");
    assert_eq!(drafter_code, 0, "{drafter_out}");
    assert!(
        drafter_out.contains("DFlash2 drafter (qwen3)"),
        "{drafter_out}"
    );
    assert_eq!(
        std::fs::read(root.join(format!(
            "models--Org--DFlash/snapshots/{SHA_DFLASH}/config.json"
        )))
        .unwrap(),
        DFLASH.as_bytes()
    );

    // A bad repo id is usage.
    let (bad_code, bad_out) = run_pull(&env, root, "no-slash");
    assert_eq!(bad_code, 2, "{bad_out}");
}

/// Upstream: `pull_test.zig:528  test "security: a shard in a folder inside the model folder lands inside the snapshot"`.
#[test]
fn security_a_shard_in_a_folder_inside_the_model_folder_lands_inside_the_snapshot() {
    let hub = FakeHub::start(0);
    let scratch = Scratch::new("nested");
    let env = env_for(&hub);
    let (code, out) = run_pull(&env, &scratch.0, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let link = scratch.0.join(format!(
        "models--Org--Flash/snapshots/{SHA_FLASH}/tensors/model-00001-of-00001.safetensors"
    ));
    assert_eq!(std::fs::read(&link).unwrap(), nested());
    assert!(
        scratch
            .0
            .join(format!(
                "models--Org--Flash/blobs/{}",
                sha256_hex(&nested())
            ))
            .exists()
    );
}

/// Upstream: `pull_test.zig:553  test "security: a hub tree path TensorFold reserves is refused, naming the path and why"`.
#[test]
fn security_a_hub_tree_path_tensorfold_reserves_is_refused_naming_the_path_and_why() {
    let hub = FakeHub::start(0);
    let scratch = Scratch::new("reserved");
    let env = env_for(&hub);
    let (code, text) = run_pull(&env, &scratch.0, "Org/Reserved");
    assert_eq!(code, 1, "{text}");
    assert!(text.contains(".tensorfold-save-pending"), "{text}");
    assert!(text.contains("refusing"), "{text}");
    // Labelled adaptation: upstream's wording includes "reserves"; the Rust
    // diagnostic says "not a portable snapshot path; refusing".
    assert!(text.contains("snapshot path"), "{text}");
    let planted = scratch.0.join(format!(
        "models--Org--Reserved/snapshots/{SHA_RESERVED}/.tensorfold-save-pending"
    ));
    assert!(!planted.exists());
}

/// Upstream: `pull_repair_test.zig:83  test "pull reads the ref before creating absent blob or snapshot directories"`.
#[test]
fn pull_reads_the_ref_before_creating_absent_blob_or_snapshot_directories() {
    let hub = FakeHub::start(0);
    let scratch = Scratch::new("ref-read-first");
    let env = env_for(&hub);
    let (code, out) = run_pull(&env, &scratch.0, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let repo = scratch.0.join("models--Org--Flash");
    let blobs = repo.join("blobs");
    let snapshots = repo.join("snapshots");
    let ref_path = repo.join("refs/main");
    std::fs::remove_dir_all(&blobs).unwrap();
    std::fs::remove_dir_all(&snapshots).unwrap();
    std::fs::remove_file(&ref_path).unwrap();
    std::fs::create_dir_all(&ref_path).unwrap();
    let (code2, out2) = run_pull(&env, &scratch.0, "Org/Flash");
    assert_eq!(code2, 1, "{out2}");
    assert!(!blobs.exists());
    assert!(!snapshots.exists());
}

/// Upstream: `pull_repair_test.zig:116  test "pull succeeds through symlinked cache root and parent directories"`.
#[cfg(unix)]
#[test]
fn pull_succeeds_through_symlinked_cache_root_and_parent_directories() {
    use std::os::unix::fs::symlink;
    let hub = FakeHub::start(0);
    let scratch = Scratch::new("symlink");
    let base = &scratch.0;
    let env = env_for(&hub);

    let real_hub = base.join("real_hub");
    let link_hub = base.join("link_hub");
    std::fs::create_dir_all(&real_hub).unwrap();
    symlink("real_hub", &link_hub).unwrap();
    let (code, out) = run_pull(&env, &link_hub, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    assert!(
        real_hub
            .join(format!(
                "models--Org--Flash/snapshots/{SHA_FLASH}/config.json"
            ))
            .exists()
    );

    let real_parent = base.join("real_parent");
    let link_parent = base.join("link_parent");
    std::fs::create_dir_all(&real_parent).unwrap();
    symlink("real_parent", &link_parent).unwrap();
    let nested_hub = link_parent.join("huggingface/hub");
    let (code2, out2) = run_pull(&env, &nested_hub, "Org/Flash");
    assert_eq!(code2, 0, "{out2}");
    assert!(
        real_parent
            .join(format!(
                "huggingface/hub/models--Org--Flash/snapshots/{SHA_FLASH}/config.json"
            ))
            .exists()
    );
}

/// Upstream: `pull_repair_test.zig:189  test "pull publishes verified members through a redirected snapshots directory"`.
#[cfg(unix)]
#[test]
fn pull_publishes_verified_members_through_a_redirected_snapshots_directory() {
    use std::os::unix::fs::symlink;
    let hub = FakeHub::start(0);
    let scratch = Scratch::new("redirected-snapshots");
    let base = &scratch.0;
    let env = env_for(&hub);
    let repo = base.join("hub/models--Org--Flash");
    let members = base.join("elsewhere/members");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::create_dir_all(&members).unwrap();
    symlink(&members, repo.join("snapshots")).unwrap();
    let (code, out) = run_pull(&env, &base.join("hub"), "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let snapshot = members.join(SHA_FLASH);
    assert_eq!(
        std::fs::read(snapshot.join("config.json")).unwrap(),
        CONFIG.as_bytes()
    );
    assert_eq!(
        std::fs::read(snapshot.join("weights.safetensors")).unwrap(),
        weights()
    );
    assert_eq!(
        std::fs::read(snapshot.join("tensors/model-00001-of-00001.safetensors")).unwrap(),
        nested()
    );
}

/// Upstream: `pull_proxy_test.zig:365  test "pull download: a close-delimited read failure persists buffered bytes before range resume"`.
#[test]
fn pull_download_a_close_delimited_read_failure_persists_buffered_bytes_before_range_resume() {
    let hub = FakeHub::start(1);
    let scratch = Scratch::new("close-delimited");
    let env = env_for(&hub);
    let (code, out) = run_pull(&env, &scratch.0, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let snapshot = scratch
        .0
        .join(format!("models--Org--Flash/snapshots/{SHA_FLASH}"));
    assert_eq!(
        std::fs::read(snapshot.join("weights.safetensors")).unwrap(),
        weights()
    );
    assert_eq!(hub.range_starts(), 500);
}
