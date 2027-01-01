//! Host-seam walks left from `zig/src/cli/pull_auth_test.zig`: a reflected
//! hub token never enters a redirect request target (`:223`), a hub cannot
//! reflect HF_TOKEN or terminal controls through model_type errors (`:198`),
//! and a gated/private refusal names the token's source, never the token
//! (`:289`).
//!
//! Only `127.0.0.1:0` loopback listeners are used. Labelled adaptations: the
//! redirect walk drives `pull_meta::send` (the port's authenticated metadata
//! seam) instead of `pull.run`; the model_type walk reads the hub's config
//! through `pull_meta::get_json` and passes the parsed model_type through
//! `pull_security_host::safe_model_type` because the live `pull.rs` driver is
//! still tokenless; the refusal walk calls `Auth::refuse` directly instead of
//! running a full live pull.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;
use tensorfold_native::pull_auth::Auth;
use tensorfold_native::pull_meta::{self, Error as MetaError};
use tensorfold_native::pull_security_host::safe_model_type;

const TOKEN: &str = "hf_ExampleGatedToken0001";
const WRONG: &str = "hf_ExampleOtherToken0002";

struct Request {
    path: String,
}

struct Response {
    status: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Response {
    fn status(status: &'static str) -> Response {
        Response {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    fn ok(body: Vec<u8>) -> Response {
        Response {
            status: "200 OK",
            headers: Vec::new(),
            body,
        }
    }

    fn moved(location: String) -> Response {
        Response::status("302 Found").header("Location", location)
    }

    fn header(mut self, name: &str, value: impl Into<String>) -> Response {
        self.headers.push((name.to_string(), value.into()));
        self
    }
}

struct Hub {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Hub {
    fn start<F>(handler: F) -> Hub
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
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        serve(&mut stream, &*handler);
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

fn serve(stream: &mut TcpStream, handler: &dyn Fn(&Request) -> Response) {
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
    let mut first = head.split("\r\n").next().unwrap_or("").split(' ');
    let method = first.next().unwrap_or("").to_string();
    let target = first.next().unwrap_or("").to_string();
    let path = target.split('?').next().unwrap_or(&target).to_string();
    let response = handler(&Request { path });
    let mut out = format!(
        "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        response.status,
        response.body.len()
    );
    for (name, value) in &response.headers {
        out.push_str(&format!("{name}: {value}\r\n"));
    }
    out.push_str("\r\n");
    if stream.write_all(out.as_bytes()).is_err() {
        return;
    }
    if method != "HEAD" {
        let _ = stream.write_all(&response.body);
    }
    let _ = stream.flush();
}

fn auth_with_token(endpoint: String) -> Auth {
    Auth {
        endpoint,
        bearer: Some(format!("Bearer {TOKEN}")),
        source: "HF_TOKEN".into(),
    }
}

/// Upstream: `pull_auth_test.zig:223  test "security: a reflected hub token
/// never enters a redirect request target"`.
#[test]
fn security_a_reflected_hub_token_never_enters_a_redirect_request_target() {
    let collected = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&collected);
    let hub = Hub::start(move |request| {
        if request.path == "/reflect" {
            return Response::moved(format!("/collect?credential={TOKEN}"));
        }
        if request.path.starts_with("/collect") {
            seen.fetch_add(1, Ordering::SeqCst);
            return Response::ok(b"{}".to_vec());
        }
        Response::status("404 Not Found")
    });
    let endpoint = hub.endpoint();
    let auth = auth_with_token(endpoint.clone());
    let result = pull_meta::send(&auth, "GET", &format!("{endpoint}/reflect"), &[], None);
    assert!(matches!(result, Err(MetaError::HubCredentialRedirect)));
    assert_eq!(collected.load(Ordering::SeqCst), 0);
}

/// Upstream: `pull_auth_test.zig:198  test "security: a hub cannot reflect
/// HF_TOKEN or controls through model_type errors"`.
#[test]
fn security_a_hub_cannot_reflect_hf_token_or_controls_through_model_type_errors() {
    let first = format!("{{\"model_type\": \"{TOKEN}\"}}");
    let escaped = format!("{{\"model_type\": \"{TOKEN}\\u001b[31m\"}}");
    let hub = Hub::start(move |request| {
        if request.path == "/config-0" {
            Response::ok(first.clone().into_bytes())
        } else if request.path == "/config-1" {
            Response::ok(escaped.clone().into_bytes())
        } else {
            Response::status("404 Not Found")
        }
    });
    let endpoint = hub.endpoint();
    let auth = auth_with_token(endpoint.clone());
    let mut shown = String::new();
    for index in 0..2 {
        let body = pull_meta::get_json(&auth, &format!("{endpoint}/config-{index}"), 1 << 20)
            .expect("the hub answers config");
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let model_type = value["model_type"].as_str().unwrap();
        shown.push_str(&safe_model_type(model_type, &auth));
        shown.push('\n');
    }
    assert!(!shown.contains(TOKEN), "{shown:?}");
    assert!(!shown.contains('\u{1b}'), "{shown:?}");
    assert!(shown.contains("[redacted]"), "{shown:?}");
}

/// Upstream: `pull_auth_test.zig:289  test "security: a gated or private repo
/// is refused by name, and a token without access is called that"`.
#[test]
fn security_a_gated_or_private_repo_is_refused_by_name_and_a_token_without_access_is_called_that() {
    let anonymous = Auth {
        endpoint: "http://127.0.0.1:9".into(),
        ..Auth::default()
    };
    for repo in ["Org/Gated", "Org/Private"] {
        let mut err = Vec::new();
        let code = anonymous.refuse(&mut err, repo).unwrap();
        let text = String::from_utf8(err).unwrap();
        assert_eq!(code, 1);
        assert!(
            text.contains(&format!(
                "{repo} was refused: it is gated or private, or no repo has that name"
            )),
            "{text}"
        );
        assert!(text.contains("accept its terms on 127.0.0.1"), "{text}");
        assert!(
            text.contains("set HF_TOKEN or log in with `hf auth login`"),
            "{text}"
        );
    }
    let other = Auth {
        endpoint: "http://127.0.0.1:9".into(),
        bearer: Some(format!("Bearer {WRONG}")),
        source: "HF_TOKEN".into(),
    };
    let mut err = Vec::new();
    let code = other.refuse(&mut err, "Org/Gated").unwrap();
    let text = String::from_utf8(err).unwrap();
    assert_eq!(code, 1);
    assert!(
        text.contains("Org/Gated is gated or private, and the token from HF_TOKEN lacks access"),
        "{text}"
    );
    assert!(!text.contains(WRONG), "{text}");
}
