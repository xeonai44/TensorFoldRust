//! Live loopback fake-hub walks for `pull` and `pull_repair_test`.
//!
//! Mirrors the host-safe live walks of `zig/src/cli/pull_test.zig` (`:305`,
//! `:422`, `:467`, `:528`, `:553`) and
//! `zig/src/cli/pull_repair_test.zig` (`:13`, `:49`, `:83`, `:116`, `:189`)
//! against a local 127.0.0.1 fake hub. The repair walks `:153`/`:221` are
//! already mirrored without a live hub in `pull_cache_host.rs`.
//!
//! Adaptations (labelled at each test):
//! - Rust `pull::run_with` writes both progress and errors to its single
//!   output writer and returns the exit code, where Zig's `runWith` takes a
//!   separate `err_out` and propagates `error.IsDir`; assertions read the
//!   combined output/exit code.
//! - Rust `pull::list_tree` drops tree entries without an `oid`/`lfs` digest,
//!   while Zig's fake trees for `Org/Draft`, `Org/DFlash` and `Org/Reserved`
//!   omit the `oid`; the fake hub adds the git-blob `oid` for those entries so
//!   the walks reach the admission/path decisions.
//! - The reserved-path refusal message in `pull.rs` says "not a portable
//!   snapshot path" rather than "reserves"; the path and "refusing" assertions
//!   stay exact.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;
use tensorfold_native::pull;
use tensorfold_native::pull_auth::{Auth, EnvMap};
use tensorfold_native::pull_exlr8::{self, Entry};
use tensorfold_native::pull_parts::{self, FetchError, File};

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
const WHOLE_SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2";
const DRAFT_SHA: &str = "ccccccccccccccccccccccccccccccccccccccc3";
const DFLASH_SHA: &str = "ddddddddddddddddddddddddddddddddddddddd4";
const RESERVED_SHA: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee5";
const WEIGHTS_PATH: &str =
    "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/weights.safetensors";
const CONFIG_PATH: &str = "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/config.json";
const NESTED_PATH: &str = "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/tensors/model-00001-of-00001.safetensors";

// Byte-identical inline bodies from `zig/src/cli/pull_test.zig`.
const CONFIG_BODY: &str = "{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 262144}";
const DRAFTER_CONFIG: &str = "{\"model_type\": \"qwen3\", \"architectures\": [\"DFlash2DraftModel\"], \"dflash_config\": {\"block_size\": 8}}";
const FLAKY_BODY: &str = "{\"chat_template\": \"{{ messages }}\"}";
const DRAFT_CONFIG_BODY: &str = "{\"model_type\": \"gemma3n\"}";

fn sha256_hex(data: &[u8]) -> String {
    use sha2::Digest as _;
    format!("{:x}", sha2::Sha256::digest(data))
}

fn git_hex(data: &[u8]) -> String {
    use sha1::Digest as _;
    let mut hash = sha1::Sha1::new();
    hash.update(format!("blob {}\0", data.len()).as_bytes());
    hash.update(data);
    format!("{:x}", hash.finalize())
}

fn decode_hex<const N: usize>(text: &str) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).unwrap();
    }
    out
}

struct HubState {
    config_git: String,
    flaky_git: String,
    weights: Vec<u8>,
    nested: Vec<u8>,
    weights_sha: String,
    nested_sha: String,
    weight_requests: AtomicU32,
    flaky_requests: AtomicU32,
    range_starts: AtomicU64,
    refuse_weight: AtomicBool,
}

impl HubState {
    fn new() -> HubState {
        let weights = vec![0xA5; 5000];
        let nested = vec![0x5A; 1234];
        HubState {
            config_git: git_hex(CONFIG_BODY.as_bytes()),
            flaky_git: git_hex(FLAKY_BODY.as_bytes()),
            weights_sha: sha256_hex(&weights),
            nested_sha: sha256_hex(&nested),
            weights,
            nested,
            weight_requests: AtomicU32::new(0),
            flaky_requests: AtomicU32::new(0),
            range_starts: AtomicU64::new(0),
            refuse_weight: AtomicBool::new(false),
        }
    }
}

/// A fake hub on 127.0.0.1: revision/tree APIs, ranged resolve endpoints, a
/// body cut once, and a repo whose ranges can be refused for repair walks.
struct FakeHub {
    port: u16,
    state: Arc<HubState>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHub {
    fn start() -> FakeHub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(HubState::new());
        let stop = Arc::new(AtomicBool::new(false));
        let accept_state = Arc::clone(&state);
        let accept_stop = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !accept_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let state = Arc::clone(&accept_state);
                        std::thread::spawn(move || handle(stream, state));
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
            state,
            stop,
            thread: Some(thread),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn set_refuse_weight(&self, yes: bool) {
        self.state.refuse_weight.store(yes, Ordering::SeqCst);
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

fn handle(mut stream: TcpStream, state: Arc<HubState>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        head.clear();
        loop {
            match stream.read(&mut byte) {
                Ok(0) | Err(_) => return,
                Ok(_) => {
                    head.push(byte[0]);
                    if head.len() > 8192 {
                        return;
                    }
                    if head.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&head);
        if !respond(&mut stream, &text, &state) {
            return;
        }
    }
}

fn send(stream: &mut TcpStream, bytes: &[u8]) {
    let _ = stream.write_all(bytes);
    let _ = stream.flush();
}

fn respond(stream: &mut TcpStream, head: &str, state: &HubState) -> bool {
    let mut lines = head.split("\r\n");
    let line = lines.next().unwrap_or("");
    let mut parts = line.split(' ');
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let path = raw_target.split('?').next().unwrap_or(raw_target);
    if method == "HEAD" {
        send(
            stream,
            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
        );
        return true;
    }
    if method != "GET" {
        return false;
    }
    if path == WEIGHTS_PATH && state.refuse_weight.load(Ordering::SeqCst) {
        send(
            stream,
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        return false;
    }
    if path == "/api/models/Org/Flash/revision/main" {
        reply(stream, &format!("{{\"sha\": \"{SHA}\"}}"));
    } else if path == "/api/models/Org/Whole/revision/main" {
        reply(stream, &format!("{{\"sha\": \"{WHOLE_SHA}\"}}"));
    } else if path == "/api/models/Org/Draft/revision/main" {
        reply(stream, &format!("{{\"sha\": \"{DRAFT_SHA}\"}}"));
    } else if path == format!("/api/models/Org/Draft/tree/{DRAFT_SHA}") {
        // Adapted: include the git oid Rust's list_tree requires.
        let tree = format!(
            "[{{\"type\": \"file\", \"path\": \"config.json\", \"size\": {}, \"oid\": \"{}\"}}]",
            DRAFT_CONFIG_BODY.len(),
            git_hex(DRAFT_CONFIG_BODY.as_bytes())
        );
        reply(stream, &tree);
    } else if path == format!("/Org/Draft/resolve/{DRAFT_SHA}/config.json") {
        reply(stream, DRAFT_CONFIG_BODY);
    } else if path == "/api/models/Org/DFlash/revision/main" {
        reply(stream, &format!("{{\"sha\": \"{DFLASH_SHA}\"}}"));
    } else if path == format!("/api/models/Org/DFlash/tree/{DFLASH_SHA}") {
        // Adapted: include the git oid Rust's list_tree requires.
        let tree = format!(
            "[{{\"type\": \"file\", \"path\": \"config.json\", \"size\": {}, \"oid\": \"{}\"}}]",
            DRAFTER_CONFIG.len(),
            git_hex(DRAFTER_CONFIG.as_bytes())
        );
        reply(stream, &tree);
    } else if path == format!("/Org/DFlash/resolve/{DFLASH_SHA}/config.json") {
        reply(stream, DRAFTER_CONFIG);
    } else if path == "/api/models/Org/Reserved/revision/main" {
        reply(stream, &format!("{{\"sha\": \"{RESERVED_SHA}\"}}"));
    } else if path == format!("/api/models/Org/Reserved/tree/{RESERVED_SHA}") {
        // Adapted: include oids Rust's list_tree requires; the planted name
        // is still what the pull must refuse.
        let tree = format!(
            "[{{\"type\": \"file\", \"path\": \".tensorfold-save-pending\", \"size\": 3, \"oid\": \"{}\"}}, {{\"type\": \"file\", \"path\": \"config.json\", \"size\": {}, \"oid\": \"{}\"}}]",
            git_hex(b"abc"),
            CONFIG_BODY.len(),
            state.config_git
        );
        reply(stream, &tree);
    } else if path == format!("/api/models/Org/Reserved/resolve/{RESERVED_SHA}/config.json") {
        reply(stream, CONFIG_BODY);
    } else if path == format!("/api/models/Org/Flash/tree/{SHA}")
        || path == format!("/api/models/Org/Whole/tree/{WHOLE_SHA}")
    {
        let tree = format!(
            "[{{\"type\": \"file\", \"oid\": \"{}\", \"path\": \"config.json\", \"size\": {}}}, \
             {{\"type\": \"file\", \"oid\": \"1111111111111111111111111111111111111111\", \"path\": \"weights.safetensors\", \"size\": {}, \"lfs\": {{\"oid\": \"{}\", \"size\": {}}}}}, \
             {{\"type\": \"file\", \"oid\": \"{}\", \"path\": \"flaky.json\", \"size\": {}}}, \
             {{\"type\": \"file\", \"oid\": \"3333333333333333333333333333333333333333\", \"path\": \"tensors/model-00001-of-00001.safetensors\", \"size\": {}, \"lfs\": {{\"oid\": \"{}\", \"size\": {}}}}}]",
            state.config_git,
            CONFIG_BODY.len(),
            state.weights.len(),
            state.weights_sha,
            state.weights.len(),
            state.flaky_git,
            FLAKY_BODY.len(),
            state.nested.len(),
            state.nested_sha,
            state.nested.len()
        );
        reply(stream, &tree);
    } else if path == CONFIG_PATH || path == format!("/Org/Whole/resolve/{WHOLE_SHA}/config.json") {
        reply(stream, CONFIG_BODY);
    } else if path.ends_with("/flaky.json") {
        if state.flaky_requests.fetch_add(1, Ordering::SeqCst) > 0 {
            reply(stream, FLAKY_BODY);
        } else {
            // The first answer stops halfway and drops the connection.
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                FLAKY_BODY.len()
            );
            send(stream, head.as_bytes());
            send(stream, &FLAKY_BODY.as_bytes()[..FLAKY_BODY.len() / 2]);
            return false;
        }
    } else if path == format!("/Org/Whole/resolve/{WHOLE_SHA}/weights.safetensors") {
        state.weight_requests.fetch_add(1, Ordering::SeqCst);
        whole(stream, &state.weights);
        return false;
    } else if path == NESTED_PATH
        || path
            == format!("/Org/Whole/resolve/{WHOLE_SHA}/tensors/model-00001-of-00001.safetensors")
    {
        whole(stream, &state.nested);
        return false;
    } else if path == WEIGHTS_PATH {
        state.weight_requests.fetch_add(1, Ordering::SeqCst);
        let (start, end) = range(head);
        let Some(from) = start else {
            whole(stream, &state.weights);
            return true;
        };
        state.range_starts.store(from, Ordering::SeqCst);
        if from as usize >= state.weights.len() {
            reply(stream, "");
            return true;
        }
        let stop = end
            .map(|last| (last + 1).min(state.weights.len() as u64))
            .unwrap_or(state.weights.len() as u64) as usize;
        let body = &state.weights[from as usize..stop];
        let header = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: keep-alive\r\n\r\n",
            body.len(),
            from,
            stop - 1,
            state.weights.len()
        );
        send(stream, header.as_bytes());
        send(stream, body);
    } else {
        reply(stream, "{}");
    }
    true
}

fn range(head: &str) -> (Option<u64>, Option<u64>) {
    for line in head.split("\r\n").skip(1) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if !name.trim().eq_ignore_ascii_case("range") {
            continue;
        }
        let value = value.trim();
        let Some(spec) = value.strip_prefix("bytes=") else {
            continue;
        };
        let spec = spec.trim_start();
        let Some((first, last)) = spec.split_once('-') else {
            continue;
        };
        let start = first.parse::<u64>().ok();
        let end = if last.is_empty() {
            None
        } else {
            last.parse::<u64>().ok()
        };
        return (start, end);
    }
    (None, None)
}

fn reply(stream: &mut TcpStream, body: &str) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        body.len()
    );
    send(stream, head.as_bytes());
    send(stream, body.as_bytes());
}

fn whole(stream: &mut TcpStream, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        body.len()
    );
    send(stream, head.as_bytes());
    send(stream, body);
}

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-pull-fake-hub-{tag}-{}-{next}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Scratch { path }
    }

    fn path(&self, rest: &str) -> PathBuf {
        self.path.join(rest)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn env(pairs: &[(&str, &str)]) -> EnvMap {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn endpoint_env(hub: &FakeHub) -> EnvMap {
    env(&[("HF_ENDPOINT", &hub.endpoint())])
}

fn run_pull(env: &EnvMap, root: &Path, spec: &str) -> (u8, String) {
    let mut out = Vec::new();
    let root_text = root.to_string_lossy().into_owned();
    let code = pull::run_with(&mut out, Some(env), Some(root_text.as_str()), spec);
    (code, String::from_utf8_lossy(&out).into_owned())
}

fn read_snapshot(root: &Path, repo: &str, sha: &str, member: &str) -> Vec<u8> {
    fs::read(root.join(repo).join("snapshots").join(sha).join(member)).unwrap()
}

fn incomplete_of(blob: &Path) -> PathBuf {
    let mut os = blob.as_os_str().to_os_string();
    os.push(".incomplete");
    PathBuf::from(os)
}

/// Upstream: `pull_test.zig:305  test "pull downloads, verifies, retries a cut body, resumes and refuses a family Zig cannot serve"`.
#[test]
fn pull_downloads_verifies_retries_a_cut_body_resumes_and_refuses_a_family() {
    let scratch = Scratch::new("download");
    let hub = FakeHub::start();
    let endpoint = hub.endpoint();
    let env = env(&[
        ("HF_ENDPOINT", &endpoint),
        ("HF_TOKEN", "fixture-resume-token"),
    ]);
    let root = scratch.path("cache");

    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        read_snapshot(&root, "models--Org--Flash", SHA, "config.json"),
        CONFIG_BODY.as_bytes()
    );
    assert_eq!(
        read_snapshot(&root, "models--Org--Flash", SHA, "weights.safetensors"),
        hub.state.weights
    );
    assert_eq!(
        read_snapshot(
            &root,
            "models--Org--Flash",
            SHA,
            "tensors/model-00001-of-00001.safetensors"
        ),
        hub.state.nested
    );
    assert!(
        root.join("models--Org--Flash/blobs")
            .join(&hub.state.nested_sha)
            .exists()
    );
    let refs = fs::read_to_string(root.join("models--Org--Flash/refs/main")).unwrap();
    assert_eq!(refs.trim_matches([' ', '\r', '\n']), SHA);
    assert!(out.contains("weights.safetensors"), "{out}");
    assert_eq!(hub.state.weight_requests.load(Ordering::SeqCst), 1);
    let weights_blob = root
        .join("models--Org--Flash/blobs")
        .join(&hub.state.weights_sha);
    assert!(weights_blob.exists());
    assert_eq!(hub.state.flaky_requests.load(Ordering::SeqCst), 2);
    assert!(
        root.join("models--Org--Flash/blobs")
            .join(&hub.state.config_git)
            .exists()
    );
    assert!(
        root.join("models--Org--Flash/blobs")
            .join(&hub.state.flaky_git)
            .exists()
    );
    assert_eq!(
        read_snapshot(&root, "models--Org--Flash", SHA, "flaky.json"),
        FLAKY_BODY.as_bytes()
    );

    // A second pull skips the verified blob and touches the weights endpoint no more.
    let (code, out2) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out2}");
    assert_eq!(hub.state.weight_requests.load(Ordering::SeqCst), 1);
    assert!(out2.contains("weights.safetensors: cached"), "{out2}");
    assert!(
        out2.contains("tensors/model-00001-of-00001.safetensors: cached"),
        "{out2}"
    );
    assert!(out2.contains("flaky.json: cached"), "{out2}");
    assert_eq!(hub.state.flaky_requests.load(Ordering::SeqCst), 2);

    // A partial blob resumes from its own length.
    fs::remove_file(&weights_blob).unwrap();
    fs::write(incomplete_of(&weights_blob), &hub.state.weights[..2000]).unwrap();
    let (code, out3) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out3}");
    assert_eq!(hub.state.range_starts.load(Ordering::SeqCst), 2000);
    assert_eq!(hub.state.weight_requests.load(Ordering::SeqCst), 2);
    assert_eq!(
        read_snapshot(&root, "models--Org--Flash", SHA, "weights.safetensors"),
        hub.state.weights
    );

    // A family Zig cannot serve is refused with the 0.6 line.
    let (code, refused) = run_pull(&env, &root, "Org/Draft");
    assert_eq!(code, 1, "{refused}");
    assert!(refused.contains("model_type gemma3n"), "{refused}");
    assert!(refused.contains("tensorfold@0.6"), "{refused}");

    // A DFlash2 drafter repo comes down for serve --drafter.
    let (code, drafter) = run_pull(&env, &root, "Org/DFlash");
    assert_eq!(code, 0, "{drafter}");
    assert!(drafter.contains("DFlash2 drafter (qwen3)"), "{drafter}");
    assert_eq!(
        read_snapshot(&root, "models--Org--DFlash", DFLASH_SHA, "config.json"),
        DRAFTER_CONFIG.as_bytes()
    );

    // A bad repo id is usage.
    let (code, bad) = run_pull(&env, &root, "no-slash");
    assert_eq!(code, 2, "{bad}");
}

/// Upstream: `pull_test.zig:422  test "shared pieces fill every byte across files, restart only unmarked pieces and refuse a server without ranges"`.
#[test]
fn shared_pieces_fill_every_byte_restart_only_unmarked_and_refuse_rangeless() {
    let scratch = Scratch::new("ranges");
    let hub = FakeHub::start();
    let url = format!("{}{}", hub.endpoint(), WEIGHTS_PATH);
    let size = hub.state.weights.len() as u64;
    let files = vec![
        File {
            url: url.clone(),
            path: scratch.path("first.ranges").to_string_lossy().into_owned(),
            size,
        },
        File {
            url: url.clone(),
            path: scratch.path("second.ranges").to_string_lossy().into_owned(),
            size,
        },
    ];

    pull_parts::fetch(files.clone(), 1250, None).expect("the shared-piece fetch");
    assert_eq!(hub.state.weight_requests.load(Ordering::SeqCst), 8);
    for file in &files {
        assert_eq!(fs::read(&file.path).unwrap(), hub.state.weights);
    }

    // Pieces 0 and 2 already marked done: only 1 and 3 are fetched again.
    let first = files[0].clone();
    let first_path = Path::new(&first.path);
    fs::remove_file(first_path).unwrap();
    fs::write(first_path, &hub.state.weights).unwrap();
    for i in [0u32, 2] {
        let marker = format!("{}.part{i}", first.path);
        fs::write(marker, b"").unwrap();
    }
    pull_parts::fetch(vec![first.clone()], 1250, None).expect("the marked restart");
    assert_eq!(hub.state.weight_requests.load(Ordering::SeqCst), 10);
    let digest = pull_parts::digest(&first.path, size).unwrap();
    let want: [u8; 32] = decode_hex::<32>(&hub.state.weights_sha);
    assert_eq!(digest, want);

    // A server that answers a range with the whole file is refused for pieces.
    let config_url = format!("{}{}", hub.endpoint(), CONFIG_PATH);
    let config_file = File {
        url: config_url,
        path: scratch.path("config.ranges").to_string_lossy().into_owned(),
        size: CONFIG_BODY.len() as u64,
    };
    let err = pull_parts::fetch(vec![config_file], 50, None).unwrap_err();
    assert!(matches!(err, FetchError::RangeUnsupported), "{err:?}");
}

/// Upstream: `pull_test.zig:467  test "an EXLR8 node's whole files land in a relative directory, small files and LFS pieces alike"`.
#[test]
fn exlr8_whole_files_land_in_a_relative_directory_small_files_and_lfs_alike() {
    let scratch = Scratch::new("exlr8");
    let hub = FakeHub::start();
    let dir = scratch.path("node");
    let whole = [
        Entry {
            path: "config.json".into(),
            size: CONFIG_BODY.len() as u64,
            sha256: None,
            git_sha1: Some(decode_hex::<20>(&hub.state.config_git)),
        },
        Entry {
            path: "weights.safetensors".into(),
            size: hub.state.weights.len() as u64,
            sha256: Some(decode_hex::<32>(&hub.state.weights_sha)),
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
    let dir_text = dir.to_string_lossy().into_owned();
    let fetched = pull_exlr8::fetch_whole(
        &mut out,
        &mut err,
        &auth,
        "Org/Flash",
        SHA,
        &dir_text,
        &whole,
    );
    assert_eq!(fetched, Ok(2), "{}", String::from_utf8_lossy(&err));
    assert_eq!(
        fs::read(dir.join("config.json")).unwrap(),
        CONFIG_BODY.as_bytes()
    );
    assert_eq!(
        fs::read(dir.join("weights.safetensors")).unwrap(),
        hub.state.weights
    );
}

/// Upstream: `pull_test.zig:528  test "security: a shard in a folder inside the model folder lands inside the snapshot"`.
#[test]
fn security_a_shard_in_a_folder_inside_the_model_folder_lands_inside_the_snapshot() {
    let scratch = Scratch::new("nested");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let root = scratch.path("cache");
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        read_snapshot(
            &root,
            "models--Org--Flash",
            SHA,
            "tensors/model-00001-of-00001.safetensors"
        ),
        hub.state.nested
    );
    assert!(
        root.join("models--Org--Flash/blobs")
            .join(&hub.state.nested_sha)
            .exists()
    );
}

/// Upstream: `pull_test.zig:553  test "security: a hub tree path TensorFold reserves is refused, naming the path and why"`.
#[test]
fn security_a_hub_tree_path_tensorfold_reserves_is_refused_naming_the_path_and_why() {
    let scratch = Scratch::new("reserved");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let root = scratch.path("cache");
    let (code, text) = run_pull(&env, &root, "Org/Reserved");
    assert_eq!(code, 1, "{text}");
    assert!(text.contains(".tensorfold-save-pending"), "{text}");
    assert!(text.contains("refusing"), "{text}");
    // Adapted: `pull.rs` says "not a portable snapshot path" where Zig says
    // TensorFold "reserves" the name.
    assert!(text.contains("not a portable snapshot path"), "{text}");
    let planted = root
        .join("models--Org--Reserved/snapshots")
        .join(RESERVED_SHA)
        .join(".tensorfold-save-pending");
    assert!(!planted.exists(), "the planted name is not linked");
}

/// Upstream: `pull_repair_test.zig:13  test "pull revokes completion before a failed repair of a published snapshot"`.
#[test]
fn pull_revokes_completion_before_a_failed_repair_of_a_published_snapshot() {
    let scratch = Scratch::new("repair-revoke");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let root = scratch.path("cache");
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out}");

    let repo = root.join("models--Org--Flash");
    let ref_path = repo.join("refs/main");
    let weights_blob = repo.join("blobs").join(&hub.state.weights_sha);
    fs::remove_file(&weights_blob).unwrap();
    hub.set_refuse_weight(true);
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 1, "{out}");
    assert_eq!(
        read_snapshot(&root, "models--Org--Flash", SHA, "config.json"),
        CONFIG_BODY.as_bytes()
    );
    assert!(!ref_path.exists(), "completion revoked");

    hub.set_refuse_weight(false);
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let ref_text = fs::read_to_string(&ref_path).unwrap();
    assert_eq!(ref_text, SHA);
}

/// Upstream: `pull_repair_test.zig:49  test "pull leaves a published snapshot untouched when its ref cannot be read"`.
#[test]
fn pull_leaves_a_published_snapshot_untouched_when_its_ref_cannot_be_read() {
    let scratch = Scratch::new("repair-unreadable");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let root = scratch.path("cache");
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out}");

    let repo = root.join("models--Org--Flash");
    let ref_path = repo.join("refs/main");
    let blob = repo.join("blobs").join(&hub.state.weights_sha);
    fs::remove_file(&blob).unwrap();
    fs::remove_file(&ref_path).unwrap();
    fs::create_dir(&ref_path).unwrap();
    hub.set_refuse_weight(true);
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    // Adapted: Zig propagates error.IsDir; Rust returns exit code 1 with the
    // I/O refusal written to its output writer.
    assert_eq!(code, 1, "{out}");
    assert!(
        out.to_lowercase().contains("is a directory") || out.contains("IsDir"),
        "{out}"
    );
    assert_eq!(
        read_snapshot(&root, "models--Org--Flash", SHA, "config.json"),
        CONFIG_BODY.as_bytes()
    );
    assert!(ref_path.is_dir(), "the ref entry is untouched");
    assert!(!blob.exists(), "the missing blob was not recreated");
}

/// Upstream: `pull_repair_test.zig:83  test "pull reads the ref before creating absent blob or snapshot directories"`.
#[test]
fn pull_reads_the_ref_before_creating_absent_blob_or_snapshot_directories() {
    let scratch = Scratch::new("repair-order");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let root = scratch.path("cache");
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 0, "{out}");

    let repo = root.join("models--Org--Flash");
    let blobs = repo.join("blobs");
    let snapshots = repo.join("snapshots");
    let ref_path = repo.join("refs/main");
    fs::remove_dir_all(&blobs).unwrap();
    fs::remove_dir_all(&snapshots).unwrap();
    fs::remove_file(&ref_path).unwrap();
    fs::create_dir(&ref_path).unwrap();
    hub.set_refuse_weight(true);
    let (code, out) = run_pull(&env, &root, "Org/Flash");
    assert_eq!(code, 1, "{out}");
    assert!(
        out.to_lowercase().contains("is a directory") || out.contains("IsDir"),
        "{out}"
    );
    assert!(!blobs.exists(), "blobs directory was not created");
    assert!(!snapshots.exists(), "snapshots directory was not created");
}

/// Upstream: `pull_repair_test.zig:116  test "pull succeeds through symlinked cache root and parent directories"`.
#[test]
fn pull_succeeds_through_symlinked_cache_root_and_parent_directories() {
    use std::os::unix::fs::symlink;

    let scratch = Scratch::new("repair-symlink");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let base = &scratch.path;

    let real_hub = base.join("real_hub");
    let link_hub = base.join("link_hub");
    fs::create_dir_all(&real_hub).unwrap();
    symlink("real_hub", &link_hub).unwrap();
    let (code, out) = run_pull(&env, &link_hub, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    assert!(
        real_hub
            .join("models--Org--Flash/snapshots")
            .join(SHA)
            .join("config.json")
            .exists()
    );

    let real_parent = base.join("real_parent");
    let link_parent = base.join("link_parent");
    fs::create_dir_all(&real_parent).unwrap();
    symlink("real_parent", &link_parent).unwrap();
    let nested_hub = link_parent.join("huggingface/hub");
    let (code, out) = run_pull(&env, &nested_hub, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    assert!(
        real_parent
            .join("huggingface/hub/models--Org--Flash/snapshots")
            .join(SHA)
            .join("config.json")
            .exists()
    );
}

/// Upstream: `pull_repair_test.zig:189  test "pull publishes verified members through a redirected snapshots directory"`.
#[test]
fn pull_publishes_verified_members_through_a_redirected_snapshots_directory() {
    use std::os::unix::fs::symlink;

    let scratch = Scratch::new("repair-redirected");
    let hub = FakeHub::start();
    let env = endpoint_env(&hub);
    let base = &scratch.path;
    let hub_root = base.join("hub");
    let repo_dir = hub_root.join("models--Org--Flash");
    fs::create_dir_all(&repo_dir).unwrap();
    let redirected = base.join("elsewhere/members");
    fs::create_dir_all(&redirected).unwrap();
    symlink(&redirected, repo_dir.join("snapshots")).unwrap();

    let (code, out) = run_pull(&env, &hub_root, "Org/Flash");
    assert_eq!(code, 0, "{out}");
    let snapshot = redirected.join(SHA);
    assert_eq!(
        fs::read(snapshot.join("config.json")).unwrap(),
        CONFIG_BODY.as_bytes()
    );
    assert_eq!(
        fs::read(snapshot.join("weights.safetensors")).unwrap(),
        hub.state.weights
    );
    assert_eq!(
        fs::read(snapshot.join("tensors/model-00001-of-00001.safetensors")).unwrap(),
        hub.state.nested
    );
}
