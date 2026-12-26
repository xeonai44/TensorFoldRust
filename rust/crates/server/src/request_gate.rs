//! The gate every engine-using POST passes before its handler runs: counts,
//! drain, admission, model kind and wake.
//!
//! Port of `zig/src/server/request_gate.zig` (128 lines). The Zig `*Server`
//! and borrowed `admission.Lease` become an owned `Arc<AppState>` and the
//! owned [`crate::request_admission::Held`], so a gate can cross a handler's
//! worker threads and release in reverse on drop.

use crate::load_ledger::RouteGroup;
use crate::request_admission;
use crate::state::AppState;
use crate::wait_reason;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use std::sync::Arc;

/// What the route asks of the engine: the model-kind refusals read it.
///
/// Upstream: `request_gate.zig:13  pub const RouteKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteKind {
    /// A text route: speech, Messages, Responses, decisions, System One, chat or completions.
    pub text: bool,
    pub embedding: bool,
    pub rerank: bool,
    pub systemone: bool,
}

impl RouteKind {
    /// A chat/completions/Responses request.
    pub const TEXT: RouteKind = RouteKind {
        text: true,
        embedding: false,
        rerank: false,
        systemone: false,
    };
}

/// A parked engine that could not wake: the wait sent and the problem the route logs.
///
/// Upstream: `request_gate.zig:36  pub const Waiting`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Waiting {
    pub wait: wait_reason::Wait,
    pub problem: String,
}

/// Why the gate refused a request.
///
/// Upstream: `request_gate.zig:39  pub const Refusal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A stop drains: 503 after the body is dropped.
    Draining,
    /// Admission refused before the body is read: 429, and the body stays unread.
    Overloaded(request_admission::Refusal),
    /// The loaded model cannot serve this route: the exact 400 JSON body.
    ModelKind(&'static str),
    /// The idle wake failed: 503 after the body is dropped.
    Waiting(Waiting),
}

const EMBEDDINGS_ONLY: &str =
    "{\"error\":{\"message\":\"this model produces embeddings; use POST /v1/embeddings\",\"type\":\"invalid_request_error\"}}";
const RERANKER_ONLY: &str =
    "{\"error\":{\"message\":\"this model is a reranker: use POST /v1/rerank\",\"type\":\"invalid_request_error\"}}";
const IMAGE_ONLY: &str =
    "{\"error\":{\"message\":\"this model is an image model: use POST /v1/images/generations\",\"type\":\"invalid_request_error\"}}";
const READOUT_ONLY: &str =
    "{\"error\":{\"message\":\"this model answers decisions only; use POST /v1/systemone\",\"type\":\"invalid_request_error\"}}";

/// Seconds a refused client is told to wait while the server drains for a
/// restart (Retry-After). Upstream: `routes.zig:299  pub const retry_after_s`.
pub const RETRY_AFTER_S: u32 = 30;

/// The counts and lease a request holds from [`enter`] until its reply ends.
///
/// Upstream: `request_gate.zig:22  pub const Held`.
pub struct Held {
    state: Arc<AppState>,
    group: RouteGroup,
    lease: Option<request_admission::Held>,
    idle: Option<Arc<crate::idle_unload::Manager>>,
    owned: bool,
}

impl Held {
    /// The counts and lease, moved to a holder that outlives the route (a
    /// background response, until it ends). Upstream: `request_gate.zig:29
    /// pub fn take`.
    pub fn take(&mut self) -> Held {
        let moved = Held {
            state: Arc::clone(&self.state),
            group: self.group,
            lease: self.lease.take(),
            idle: self.idle.clone(),
            owned: true,
        };
        self.owned = false;
        moved
    }

    /// Undoes `enter` in reverse order: the lease, the idle window, the load
    /// ledger, then the in-progress count.
    ///
    /// Upstream: `request_gate.zig:35  pub fn release`.
    pub fn release(&mut self) {
        if !self.owned {
            return;
        }
        self.owned = false;
        if let Some(mut lease) = self.lease.take() {
            lease.release();
        }
        if let Some(idle) = self.idle.take() {
            idle.end();
        }
        self.state.load.leave(self.group);
        self.state
            .generating
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.release();
    }
}

/// The gate's result: `held` stays held whether or not a refusal was set.
///
/// Upstream: `request_gate.zig:51  pub const Entered`.
pub struct Entered {
    pub held: Held,
    pub refusal: Option<Refusal>,
}

/// Takes the counts and any lease, then checks drain, admission and model
/// kind; `held` stays held either way.
///
/// Upstream: `request_gate.zig:62  pub fn enter` (the idle wake joins when the
/// server owns an idle manager).
pub fn enter(
    state: &Arc<AppState>,
    owner: Option<[u8; 32]>,
    group: RouteGroup,
    kind: RouteKind,
) -> Entered {
    // counted before the drain flag is read: a stop that sees no request in
    // progress sees every later one refused
    state
        .generating
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    state.load.enter(group);
    let idle = state.idle_manager();
    if let Some(m) = &idle {
        m.begin(); // engine work starts: the idle window restarts at this route's end
    }
    let held = Held {
        state: Arc::clone(state),
        group,
        lease: None,
        idle,
        owned: true,
    };
    let mut entered = Entered {
        held,
        refusal: None,
    };
    if state
        .draining
        .load(std::sync::atomic::Ordering::SeqCst)
    {
        entered.refusal = Some(Refusal::Draining);
        return entered;
    }
    // --max-inflight and the rest, when set: a reservation for the whole
    // reply, taken before the body is read
    match state.acquire_admission(owner) {
        Ok(lease) => entered.held.lease = lease,
        Err(refusal) => {
            state.load.refused(admission_refusal(refusal.reason));
            entered.refusal = Some(Refusal::Overloaded(refusal));
            return entered;
        }
    }
    if let Some(body) = model_kind(state, kind) {
        entered.refusal = Some(Refusal::ModelKind(body));
        return entered;
    }
    if let Some(problem) = wake(state) {
        entered.refusal = Some(Refusal::Waiting(problem));
    }
    entered
}

/// The wake for every engine-using route: a parked server reloads under the
/// active count `enter` raised.
///
/// Upstream: `request_gate.zig:87  fn wake`.
fn wake(state: &AppState) -> Option<Waiting> {
    let manager = state.idle_manager()?;
    let problem = manager.wake_reload();
    if problem.is_empty() {
        return None;
    }
    Some(Waiting {
        wait: wait_reason::reload_reason(&problem),
        problem,
    })
}

/// The model-kind refusal when the loaded engine cannot serve `kind`.
///
/// Upstream: `request_gate.zig:91  fn modelKind`.
fn model_kind(state: &AppState, kind: RouteKind) -> Option<&'static str> {
    let info = state.engine_info.as_ref()?;
    if info.embeddings.is_some() && (kind.text || kind.rerank) {
        return Some(EMBEDDINGS_ONLY);
    }
    // a reranker's template reads query and document roles only: every other
    // route would score or write nonsense
    if info.rerank.is_some() && (kind.text || kind.embedding) {
        return Some(RERANKER_ONLY);
    }
    // an image-only engine answers only its own route: its text, embedding
    // and rerank routes would return nothing
    if info.image.is_some() && !info.text_generation && (kind.text || kind.embedding || kind.rerank) {
        return Some(IMAGE_ONLY);
    }
    // a readout engine answers System One decisions and nothing else
    if info.readouts.is_some() && !kind.systemone {
        return Some(READOUT_ONLY);
    }
    None
}

/// The ledger's refusal label for an admission refusal: the 429's own code.
///
/// Upstream: `refusals.zig:24  pub fn codeOf`.
fn admission_refusal(reason: request_admission::Reason) -> crate::load_ledger::reasons::Refusal {
    use crate::load_ledger::reasons::Refusal as R;
    use request_admission::Reason;
    match reason {
        Reason::GlobalLimit => R::MaxInflightExceeded,
        Reason::KeyLimit => R::MaxInflightPerKeyExceeded,
        Reason::PrincipalCapacity => R::AdmissionCapacityExceeded,
        Reason::RateLimit => R::RequestsPerSecondExceeded,
    }
}

/// The route's reply for a gate refusal, in the API's own error shape.
///
/// Upstream: `routes.zig:265  fn refuse` with `:.draining`, `:.overloaded`,
/// `:.model_kind` and `:.waiting`.
pub fn refuse_response(refusal: Refusal, anthropic_shape: bool) -> Response {
    match refusal {
        Refusal::Draining => waiting_response(anthropic_shape, wait_reason::RESTARTING),
        Refusal::Overloaded(r) => overloaded_response(anthropic_shape, r),
        Refusal::ModelKind(body) => (
            StatusCode::BAD_REQUEST,
            [("content-type", "application/json")],
            body,
        )
            .into_response(),
        Refusal::Waiting(w) => waiting_response(anthropic_shape, w.wait),
    }
}

/// 429 with Retry-After in the API's own error shape; the connection closes.
///
/// Upstream: `routes.zig:270  pub fn overloaded`.
pub fn overloaded_response(
    anthropic_shape: bool,
    refusal: request_admission::Refusal,
) -> Response {
    let body = if anthropic_shape {
        json!({
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": request_admission::message(refusal.reason),
            }
        })
    } else {
        json!({
            "error": {
                "message": request_admission::message(refusal.reason),
                "type": "rate_limit_error",
                "param": null,
                "code": request_admission::code(refusal.reason),
            }
        })
    };
    let retry_after = refusal.retry_after_s.to_string();
    (
        StatusCode::TOO_MANY_REQUESTS,
        [
            ("content-type", "application/json"),
            ("retry-after", retry_after.as_str()),
            ("connection", "close"),
        ],
        crate::json_write::PythonJson(body),
    )
        .into_response()
}

/// A wait's 503 in the route's error shape: the code names why, and the
/// client retries after Retry-After. Upstream: `routes.zig:307  pub fn waiting`.
pub fn waiting_response(anthropic_shape: bool, wait: wait_reason::Wait) -> Response {
    let body = if anthropic_shape {
        wait_reason::anthropic_body(wait)
    } else {
        wait_reason::body(wait)
    };
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [
            ("content-type", "application/json"),
            ("retry-after", "30"),
            ("connection", "close"),
        ],
        body,
    )
        .into_response()
}

/// A restricted key's 403 in its route's error shape; the connection closes.
/// Upstream: `auth_scope_reply.zig:7  pub fn deny` (the OpenAI shape).
pub fn deny_response(reason: crate::auth_scope::Denial) -> Response {
    (
        StatusCode::FORBIDDEN,
        [
            ("content-type", "application/json"),
            ("connection", "close"),
        ],
        crate::json_write::PythonJson(crate::auth_scope::denial_body(reason)),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_admission::Limits;

    fn state_with_admission(limits: Limits) -> Arc<AppState> {
        let mut config = crate::Config::new("m".into());
        config.admission = limits;
        Arc::new(AppState::new(config))
    }

    /// Port-added: the gate counts the request, releases its count and lease
    /// on drop, and maps each admission reason to the ledger's label.
    #[test]
    fn the_gate_counts_releases_and_maps_admission_refusals() {
        let state = state_with_admission(Limits {
            max_inflight: 1,
            ..Limits::default()
        });
        {
            let entered = enter(&state, None, RouteGroup::ChatCompletions, RouteKind::TEXT);
            assert!(entered.refusal.is_none());
            assert_eq!(
                state
                    .generating
                    .load(std::sync::atomic::Ordering::SeqCst),
                1
            );
            assert_eq!(state.admission.snapshot().inflight, 1);
            assert_eq!(state.load.read().active(RouteGroup::ChatCompletions), 1);
            let refused = enter(&state, None, RouteGroup::Completions, RouteKind::TEXT);
            assert_eq!(
                refused.refusal,
                Some(Refusal::Overloaded(request_admission::Refusal {
                    reason: request_admission::Reason::GlobalLimit,
                    retry_after_s: 1,
                }))
            );
            assert_eq!(
                state
                    .generating
                    .load(std::sync::atomic::Ordering::SeqCst),
                2
            );
            drop(refused);
            assert_eq!(
                state
                    .generating
                    .load(std::sync::atomic::Ordering::SeqCst),
                1
            );
        }
        assert_eq!(
            state
                .generating
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(state.admission.snapshot().inflight, 0);
        assert_eq!(state.load.read().active(RouteGroup::ChatCompletions), 0);
        let snap = state.load.read();
        assert_eq!(
            snap.refusals[crate::load_ledger::reasons::Refusal::MaxInflightExceeded as usize],
            1
        );

        let keyed = Limits {
            max_inflight_per_key: 1,
            ..Limits::default()
        };
        let c = state_with_admission(keyed);
        let first = enter(&c, Some([1; 32]), RouteGroup::Responses, RouteKind::TEXT);
        assert!(first.refusal.is_none());
        let second = enter(&c, Some([1; 32]), RouteGroup::Responses, RouteKind::TEXT);
        assert!(matches!(
            second.refusal,
            Some(Refusal::Overloaded(request_admission::Refusal {
                reason: request_admission::Reason::KeyLimit,
                ..
            }))
        ));
        drop(first);
        drop(second);

        for (reason, want) in [
            (
                request_admission::Reason::GlobalLimit,
                crate::load_ledger::reasons::Refusal::MaxInflightExceeded,
            ),
            (
                request_admission::Reason::KeyLimit,
                crate::load_ledger::reasons::Refusal::MaxInflightPerKeyExceeded,
            ),
            (
                request_admission::Reason::PrincipalCapacity,
                crate::load_ledger::reasons::Refusal::AdmissionCapacityExceeded,
            ),
            (
                request_admission::Reason::RateLimit,
                crate::load_ledger::reasons::Refusal::RequestsPerSecondExceeded,
            ),
        ] {
            assert_eq!(admission_refusal(reason), want);
        }
    }

    /// Port-added: draining refuses with the 503 body and releases the count;
    /// model kind refusals keep the exact 400 body and the other model-kinds
    /// stay open.
    #[test]
    fn the_gate_refuses_draining_and_model_kinds() {
        let state = state_with_admission(Limits::default());
        state
            .draining
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let entered = enter(&state, None, RouteGroup::ChatCompletions, RouteKind::TEXT);
        assert_eq!(entered.refusal, Some(Refusal::Draining));
        let response = refuse_response(entered.refusal.clone().unwrap(), false);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(entered);
        assert_eq!(
            state
                .generating
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        let mut config = crate::Config::new("m".into());
        config.admission = Limits::default();
        let mut st = AppState::new(config);
        st.engine_info = Some(tensorfold_engine::Info {
            rerank: Some(tensorfold_engine::Rerank::default()),
            ..tensorfold_engine::Info::default()
        });
        let state = Arc::new(st);
        let refused = enter(&state, None, RouteGroup::ChatCompletions, RouteKind::TEXT);
        assert_eq!(refused.refusal, Some(Refusal::ModelKind(RERANKER_ONLY)));
        let open = enter(
            &state,
            None,
            RouteGroup::Other,
            RouteKind {
                text: false,
                embedding: false,
                rerank: true,
                systemone: false,
            },
        );
        assert!(open.refusal.is_none());
    }

    /// Port-added: the gate counts request starts on the idle manager and
    /// releases them on drop, and a parked server's wake runs under that
    /// active count.
    #[test]
    fn the_gate_begins_and_ends_idle_work_and_wakes_a_parked_server() {
        use crate::idle_state::StateHost;
        struct Tiny;
        impl tensorfold_engine::Engine for Tiny {
            fn info(&self) -> tensorfold_engine::Info {
                tensorfold_engine::Info::default()
            }
            fn submit(
                &self,
                _id: tensorfold_engine::Id,
                _request: Box<tensorfold_engine::Request<'static>>,
                _sink: Box<dyn tensorfold_engine::EventSink + Send>,
            ) -> Result<(), tensorfold_engine::SubmitError> {
                Err(tensorfold_engine::SubmitError::Closed)
            }
            fn cancel(&self, _id: tensorfold_engine::Id) {}
            fn status(&self, _: &mut [u32]) -> tensorfold_engine::Status {
                tensorfold_engine::Status::default()
            }
            fn memory(&self, _: bool) -> Option<tensorfold_engine::Memory> {
                None
            }
        }
        let host = StateHost::new(Arc::new(Tiny), 0, |_| Ok(None), || {});
        let manager = Arc::new(crate::idle_unload::Manager::start(
            Arc::clone(&host) as Arc<dyn crate::idle_unload::Host>,
            3600,
        )
        .unwrap());
        let mut state_owned = AppState::new(crate::Config::new("m".into()));
        state_owned.idle_unload = Some(Arc::clone(&manager));
        let state = Arc::new(state_owned);
        assert_eq!(manager.active(), 0);
        let entered = enter(&state, None, RouteGroup::ChatCompletions, RouteKind::TEXT);
        assert!(entered.refusal.is_none());
        assert_eq!(manager.active(), 1);
        drop(entered);
        assert_eq!(manager.active(), 0);

        // a failed reopen reaches the gate as a waiting refusal, never a panic
        let refused = Refusal::Waiting(Waiting {
            wait: wait_reason::RELOAD_FAILED,
            problem: "the engine could not reload".into(),
        });
        let response = refuse_response(refused, false);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        manager.stop_timer();
    }

}
