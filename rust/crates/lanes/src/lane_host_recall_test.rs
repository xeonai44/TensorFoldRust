//! LaneHost with Recall's record on disk: a request read again after a
//! restart, read-only, and a salted or scoped request kept out of it.
//!
//! Port of `zig/src/core/lane_host_recall_test.zig`'s walks that fit the
//! port's Request/backend surface (image and allocation-fault walks skipped).

use super::*;
use crate::backend::FixedClock;
use crate::config::{Config, Cost, Model};
use crate::fake::Fake;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tensorfold_engine::Request as ApiRequest;

fn drafted_config() -> Config {
    let costs: &'static [Cost] = Box::leak(
        (1..=16)
            .map(|w| Cost { width: w, ms: 5.0 + 0.8 * w as f64 })
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        16,
        15,
    )
    .expect("the drafted config")
}

struct Boxed {
    inner: Arc<Mutex<BoxedInner>>,
}

#[derive(Default)]
struct BoxedInner {
    tokens: Vec<u32>,
    cached: Option<u32>,
    rounds: u64,
    telemetry: String,
    done: Option<Reason>,
}

impl Boxed {
    fn new() -> Boxed {
        Boxed {
            inner: Arc::new(Mutex::new(BoxedInner::default())),
        }
    }
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "RecallWaiterStranded");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn tokens(&self) -> Vec<u32> {
        self.inner.lock().unwrap().tokens.clone()
    }
    fn rounds(&self) -> u64 {
        self.inner.lock().unwrap().rounds
    }
    fn telemetry(&self) -> String {
        self.inner.lock().unwrap().telemetry.clone()
    }
}

impl EventSink for Boxed {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Prefilled(c) => g.cached = Some(c),
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => {
                g.rounds = f.stats.rounds;
                g.telemetry = f.stats.telemetry_json.clone();
                g.done = Some(f.reason);
            }
            _ => {}
        }
    }
}

fn open_store(path: &str, read_only: bool) -> recall_store::Store {
    recall_store::Store::open(
        recall_store::Identity {
            digest: [9; 32],
            vocab: crate::fake::VOCAB,
            name: "fake".into(),
        },
        recall_store::Options {
            dir: path.to_string(),
            cap_bytes: 64 << 20,
            read_only,
        },
    )
    .expect("the recall store")
}

fn prompt(n: usize, seed: u32) -> &'static [u32] {
    let mut out = Vec::with_capacity(n);
    let mut x = seed;
    for _ in 0..n {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        out.push((x >> 16) % 90);
    }
    Box::leak(out.into_boxed_slice())
}

fn scripted_host(
    store: Arc<Mutex<recall_store::Store>>,
    lanes: u32,
) -> Arc<LaneHost> {
    let cfg: &'static Config = Box::leak(Box::new(drafted_config()));
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    let host = LaneHost::new(
        core,
        Info {
            lanes,
            ..Info::default()
        },
    );
    host.attach_recall(store);
    host.start()
}

fn run(host: &Arc<LaneHost>, r: &'static ApiRequest<'static>, id: Id, b: &Boxed) -> Reason {
    host.submit(id, Box::new(ApiRequest { ..clone_request(r) }), Box::new(b.clone_boxed()))
        .expect("the queue");
    b.wait()
}

// Request is not Clone because of the stop callback; the tests build owned
// copies with the same fields.
fn clone_request(r: &'static ApiRequest<'static>) -> ApiRequest<'static> {
    ApiRequest {
        prompt: r.prompt,
        max_tokens: r.max_tokens,
        eos: r.eos,
        drafts: r.drafts,
        background: r.background,
        sampling: r.sampling,
        salted: r.salted,
        cache_key: r.cache_key,
        cache_salt: r.cache_salt,
        scope: r.scope,
        ..ApiRequest::default()
    }
}

impl Boxed {
    fn clone_boxed(&self) -> Boxed {
        Boxed {
            inner: Arc::clone(&self.inner),
        }
    }
}

fn leak_request(r: ApiRequest<'static>) -> &'static ApiRequest<'static> {
    Box::leak(Box::new(r))
}

fn fresh_dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "tf-recall-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&p);
    p
}

/// Upstream: `lane_host_recall_test.zig:70  test "a request read again after a
/// restart copies its earlier reply: the same tokens, fewer rounds, counters
/// in stats"`.
#[test]
fn a_request_read_again_after_a_restart_copies_its_earlier_reply() {
    let root = fresh_dir("restart");
    let path = root.join("recall").to_string_lossy().to_string();
    let p = prompt(200, 5);
    let r = leak_request(ApiRequest {
        prompt: p,
        max_tokens: 120,
        ..ApiRequest::default()
    });
    let first = Boxed::new();
    let first_rounds;
    {
        let store = Arc::new(Mutex::new(open_store(&path, false)));
        let host = scripted_host(store.clone(), 2);
        assert_eq!(Reason::Length, run(&host, r, 1, &first));
        first_rounds = first.rounds();
        assert!(store.lock().unwrap().added > 0);
        host.stop();
    }
    let store = Arc::new(Mutex::new(open_store(&path, false)));
    let host = scripted_host(store.clone(), 2);
    let again = Boxed::new();
    assert_eq!(Reason::Length, run(&host, r, 2, &again));
    assert_eq!(first.tokens(), again.tokens());
    assert!(again.rounds() < first_rounds);
    assert!(
        !again.telemetry().contains("\"accepted\": 0"),
        "{}",
        again.telemetry()
    );
    assert_eq!(0, store.lock().unwrap().added); // all of it was held already
    let plain = Boxed::new();
    let ref_req = leak_request(ApiRequest {
        prompt: p,
        max_tokens: 120,
        drafts: false,
        ..ApiRequest::default()
    });
    assert_eq!(Reason::Length, run(&host, ref_req, 3, &plain));
    assert_eq!(first.tokens(), plain.tokens());
    host.stop();
    let _ = std::fs::remove_dir_all(&root);
}

/// Upstream: `lane_host_recall_test.zig:128  test "a read-only record serves
/// copies and adds nothing"`.
#[test]
fn a_read_only_record_serves_copies_and_adds_nothing() {
    let root = fresh_dir("readonly");
    let path = root.join("recall").to_string_lossy().to_string();
    let p = prompt(150, 6);
    let r = leak_request(ApiRequest {
        prompt: p,
        max_tokens: 100,
        ..ApiRequest::default()
    });
    let first = Boxed::new();
    {
        let store = Arc::new(Mutex::new(open_store(&path, false)));
        let host = scripted_host(store, 2);
        let _ = run(&host, r, 1, &first);
        host.stop();
    }
    let store = Arc::new(Mutex::new(open_store(&path, true)));
    let host = scripted_host(store.clone(), 2);
    let again = Boxed::new();
    let other = prompt(120, 7);
    let r2 = leak_request(ApiRequest {
        prompt: other,
        max_tokens: 40,
        ..ApiRequest::default()
    });
    let fresh = Boxed::new();
    let _ = run(&host, r, 2, &again);
    let _ = run(&host, r2, 3, &fresh);
    assert_eq!(first.tokens(), again.tokens());
    assert!(again.rounds() < first.rounds());
    assert_eq!(0, store.lock().unwrap().added);
    host.stop();
    let _ = std::fs::remove_dir_all(&root);
}

/// Upstream: `lane_host_recall_test.zig:346  test "a salted request neither
/// drafts from Recall's record nor adds to it, and its tokens are the same"`.
#[test]
fn a_salted_request_neither_drafts_from_nor_adds_to_the_record() {
    let root = fresh_dir("salted");
    let path = root.join("recall").to_string_lossy().to_string();
    let store = Arc::new(Mutex::new(open_store(&path, false)));
    let host = scripted_host(store.clone(), 2);
    let p = prompt(200, 8);
    let first = Boxed::new();
    assert_eq!(
        Reason::Length,
        run(
            &host,
            leak_request(ApiRequest {
                prompt: p,
                max_tokens: 120,
                ..ApiRequest::default()
            }),
            1,
            &first
        )
    );
    let added = store.lock().unwrap().added;
    assert!(added > 0 && !first.telemetry().is_empty());
    let again = Boxed::new();
    assert_eq!(
        Reason::Length,
        run(
            &host,
            leak_request(ApiRequest {
                prompt: p,
                max_tokens: 120,
                cache_key: p,
                salted: true,
                ..ApiRequest::default()
            }),
            2,
            &again
        )
    );
    assert_eq!(first.tokens(), again.tokens());
    assert!(again.telemetry().is_empty()); // no reader: nothing drafted from the record
    let q = prompt(150, 9);
    let fresh = Boxed::new();
    assert_eq!(
        Reason::Length,
        run(
            &host,
            leak_request(ApiRequest {
                prompt: q,
                max_tokens: 60,
                cache_key: q,
                salted: true,
                ..ApiRequest::default()
            }),
            3,
            &fresh
        )
    );
    assert_eq!(added, store.lock().unwrap().added); // its prompt and reply stay out
    let plain = Boxed::new();
    assert_eq!(
        Reason::Length,
        run(
            &host,
            leak_request(ApiRequest {
                prompt: p,
                max_tokens: 120,
                ..ApiRequest::default()
            }),
            4,
            &plain
        )
    );
    assert!(plain.rounds() < first.rounds()); // the record serves an unsalted repeat
    host.stop();
    let _ = std::fs::remove_dir_all(&root);
}

/// Upstream: `lane_host_recall_test.zig:403  test "a scoped request does not
/// read the shared Recall record"`.
#[test]
fn a_scoped_request_does_not_read_the_shared_record() {
    let root = fresh_dir("scoped");
    let path = root.join("recall").to_string_lossy().to_string();
    let store = Arc::new(Mutex::new(open_store(&path, false)));
    let host = LaneHost::test_host(1);
    host.attach_recall(store);
    let p = prompt(200, 21);
    let shared = Box::leak(Box::new(ApiRequest {
        prompt: p,
        max_tokens: 4,
        ..ApiRequest::default()
    }));
    let job0 = host.test_job(1, Box::new(clone_request(shared)));
    {
        let mut j = job0.lock().unwrap();
        assert!(host.recall_reader(&mut j));
        assert!(j.recall.reading);
    }
    let scoped = Box::leak(Box::new(ApiRequest {
        prompt: p,
        max_tokens: 4,
        scope: 1,
        ..ApiRequest::default()
    }));
    let job1 = host.test_job(2, Box::new(clone_request(scoped)));
    {
        let mut j = job1.lock().unwrap();
        assert!(!host.recall_reader(&mut j));
        assert!(!j.recall.reading);
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Upstream's allocation-fault and failed-round walks need a failing
/// allocator and round failure injection the port's host/backend do not
/// expose; the slot's idempotent release and telemetry are covered above and
/// by `a_prompted_pass_writes_the_recall_record_and_a_finish_carries_its_telemetry`.
#[test]
fn recall_release_is_idempotent_and_drops_the_reader() {
    let root = fresh_dir("release");
    let path = root.join("recall").to_string_lossy().to_string();
    let store = Arc::new(Mutex::new(open_store(&path, false)));
    {
        let mut st = store.lock().unwrap();
        st.read_prompt(prompt(64, 17), 0);
    }
    let host = LaneHost::test_host(1);
    host.attach_recall(store);
    let p = prompt(64, 17);
    let request = Box::leak(Box::new(ApiRequest {
        prompt: p,
        max_tokens: 4,
        ..ApiRequest::default()
    }));
    let job = host.test_job(1, Box::new(clone_request(request)));
    let mut j = job.lock().unwrap();
    assert!(host.recall_reader(&mut j));
    assert!(!j.recall.reader.as_mut().unwrap().propose(&p[..32], 4, 0).is_empty());
    LaneHost::recall_release(&mut j);
    LaneHost::recall_release(&mut j);
    assert!(!j.recall.reading);
    let _ = std::fs::remove_dir_all(&root);
}
