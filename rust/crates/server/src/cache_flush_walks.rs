//! Remaining `cache_flush_test.zig` host walks, mirrored or host-safely adapted.
//!
//! Upstream `zig/src/server/cache_flush_test.zig`:
//! - `:221` "a body that cannot be read, or is refused, still gets main's full
//!   flush and reply"
//! - `:344` "security: a caller that may not flush is refused before a large
//!   body is read"
//!
//! Labelled adaptations: the live port is axum (ADR-004), so the raw `Conn`
//! framing state machine is exercised through the production
//! `http_body::read` over a `Conn`, and the handler is called through
//! `cache_flush::post` with the raw bytes the framing pass leaves (`""` for a
//! refusal). The `routes.dispatch` call itself is not exposed in the axum port.

use crate::cache_flush;
use crate::http_conn::{Conn, Header};
use crate::state::AppState;
use axum::http::{HeaderMap, StatusCode};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use tensorfold_engine::{Engine, EventSink, Id, Info, Memory, Request, Status, SubmitError};

/// An engine whose flush answers at once with the fixed counts the upstream
/// fixture reports.
struct FakeEngine {
    asks: AtomicU32,
    answers: AtomicBool,
    remain_seen: AtomicU32,
}

impl FakeEngine {
    fn new() -> Arc<Self> {
        Arc::new(FakeEngine {
            asks: AtomicU32::new(0),
            answers: AtomicBool::new(true),
            remain_seen: AtomicU32::new(0),
        })
    }
}

impl Engine for FakeEngine {
    fn info(&self) -> Info {
        Info::default()
    }

    fn submit(
        &self,
        _id: Id,
        _request: Box<Request<'static>>,
        _sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        Err(SubmitError::Busy)
    }

    fn cancel(&self, _id: Id) {}

    fn status(&self, _stream_tokens: &mut [u32]) -> Status {
        Status::default()
    }

    fn memory(&self, _reset_peak: bool) -> Option<Memory> {
        None
    }

    fn imprint(&self, ask: Box<dyn std::any::Any + Send + Sync>) -> bool {
        let Ok(queued) = ask.downcast::<tensorfold_lanes::rows_ask::Queued>() else {
            return false;
        };
        self.asks.fetch_add(1, Ordering::AcqRel);
        let mut a = queued.lock();
        self.remain_seen.store(a.retain, Ordering::Release);
        if !self.answers.load(Ordering::Acquire) {
            return true;
        }
        a.dropped = 3;
        a.ram_freed = 4096;
        a.freed = 512;
        a.disk = true;
        a.done.store(true, Ordering::Release);
        true
    }
}

fn state_with(engine: Arc<dyn Engine>) -> Arc<AppState> {
    let mut state = AppState::new(crate::Config::new("m".into()));
    state.engine = Some(engine);
    Arc::new(state)
}

/// One flush through the production handler, with the peer and headers the
/// dispatcher would have handed it after the framing pass.
async fn post(
    state: Arc<AppState>,
    peer: &str,
    headers: &[(&str, &str)],
    body: Vec<u8>,
) -> (StatusCode, Value) {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        map.insert(
            axum::http::HeaderName::from_bytes(name.as_bytes()).expect("header name"),
            axum::http::HeaderValue::from_str(value).expect("header value"),
        );
    }
    let addr: std::net::SocketAddr = peer.parse().expect("peer address");
    let response = cache_flush::post(
        axum::extract::State(state),
        map,
        Some(axum::Extension(axum::extract::ConnectInfo(addr))),
        axum::body::Bytes::from(body),
    )
    .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("reply body");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or("")
}

/// Run the production body framing pass over a raw request buffer, returning
/// the outcome, how many bytes it consumed, and whether it closed the conn.
fn framing(
    body: &[u8],
    headers: &[(&str, &str)],
    limit: usize,
) -> (crate::http_body::Body, usize, bool) {
    let mut conn = Conn::init("127.0.0.1");
    conn.close = false;
    conn.version = b"HTTP/1.1".to_vec();
    conn.headers = headers
        .iter()
        .map(|(name, value)| Header {
            name: name.as_bytes().to_vec(),
            value: value.as_bytes().to_vec(),
        })
        .collect();
    conn.buf = body.to_vec();
    conn.start = 0;
    conn.end = body.len();
    let got = crate::http_body::read(&mut conn, limit);
    (got, conn.start, conn.close)
}

/// Mirrors `cache_flush_test.zig:221  test "prompt cache flush: a body that
/// cannot be read, or is refused, still gets main's full flush and reply"`.
#[tokio::test]
async fn prompt_cache_flush_a_body_that_cannot_be_read_or_is_refused_still_gets_mains_full_flush_and_reply()
{
    struct Case {
        body: &'static str,
        headers: &'static [(&'static str, &'static str)],
        refused: bool,
    }
    let cases = [
        // past the 32 MiB body limit, even with a retain count in the bytes
        Case {
            body: "{\"retain\":0}",
            headers: &[("content-length", "33554433")],
            refused: true,
        },
        Case {
            body: "{\"retain\":2}",
            headers: &[("content-length", "33554433")],
            refused: true,
        },
        // an invalid length
        Case {
            body: "{}",
            headers: &[("content-length", "4x")],
            refused: true,
        },
        // shorter than its length
        Case {
            body: "{\"retain\":2}",
            headers: &[("content-length", "40")],
            refused: true,
        },
        // a length and a transfer coding together
        Case {
            body: "{}",
            headers: &[("content-length", "2"), ("transfer-encoding", "chunked")],
            refused: true,
        },
        // valid empty and full-flush bodies still flush all
        Case {
            body: "",
            headers: &[("content-length", "0")],
            refused: false,
        },
        Case {
            body: "{}",
            headers: &[("content-length", "2")],
            refused: false,
        },
        Case {
            body: "{\"retain\":0}",
            headers: &[("content-length", "12")],
            refused: false,
        },
    ];
    let engine = FakeEngine::new();
    let state = state_with(Arc::clone(&engine) as Arc<dyn Engine>);
    for case in cases {
        let (framed, start, close) = framing(case.body.as_bytes(), case.headers, crate::http_body::LIMIT);
        let raw = match framed {
            crate::http_body::Body::Ok(bytes) => {
                assert!(!case.refused, "expected refusal for {:?}", case.body);
                let _ = close;
                let _ = start;
                bytes
            }
            crate::http_body::Body::Refused(_) => {
                assert!(case.refused, "unexpected refusal for {:?}", case.body);
                Vec::new() // upstream maps a refused body to raw ""
            }
        };
        let before = engine.asks.load(Ordering::Acquire);
        engine.remain_seen.store(99, Ordering::Release);
        let (status, got) = post(
            Arc::clone(&state),
            "127.0.0.1:1",
            case.headers,
            raw,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engine.asks.load(Ordering::Acquire), before + 1);
        assert_eq!(engine.remain_seen.load(Ordering::Acquire), 0, "full flush");
        assert_eq!(got["object"], "prompt_cache.flush");
        assert_eq!(got["states"], 3);
        assert_eq!(got["ram_bytes"], 4096);
        assert_eq!(got["disk_bytes"], 512);
        assert_eq!(got["disk"], true);
        assert!(got.get("waited_seconds").is_some());
    }
}

/// Mirrors `cache_flush_test.zig:344  test "security: prompt cache flush: a
/// caller that may not flush is refused before a large body is read"`.
#[tokio::test]
async fn security_prompt_cache_flush_a_caller_that_may_not_flush_is_refused_before_a_large_body_is_read()
{
    let engine = FakeEngine::new();
    let state = state_with(Arc::clone(&engine) as Arc<dyn Engine>);
    for size in [2usize, 100 * 1024] {
        let body = vec![b' '; size];
        let length = size.to_string();
        let headers = [("content-length", length.as_str())];
        let (framed, start, close) =
            framing(&body, &headers, crate::http_body::UNREAD_LIMIT);
        if size > crate::http_body::UNREAD_LIMIT {
            assert!(matches!(framed, crate::http_body::Body::Refused(_)));
            assert_eq!(start, 0); // the oversize refusal read nothing
            assert!(close); // its unread bytes never become a request
        } else {
            assert_eq!(framed, crate::http_body::Body::Ok(body.clone()));
            assert_eq!(start, size); // a small body is taken, so the connection stays in step
            assert!(!close);
        }
        let (status, got) = post(Arc::clone(&state), "10.1.2.3:1", &headers, body).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(code(&got), "loopback_only");
    }
    assert_eq!(engine.asks.load(Ordering::Acquire), 0);
}
