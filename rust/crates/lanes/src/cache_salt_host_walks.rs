//! Lane-host prompt-cache cache-salt isolation: only the same salt's states
//! resume; a masked high-bit prefix never aliases; a salted text prompt's
//! repeat mark is under its own key.
//!
//! Mirrors the lane-host/store walks of `zig/src/server/cache_salt_test.zig`
//! (`:76`, `:161`, `:212`) and the route-cache host-store isolation halves of
//! `:476`/`:500`. Labelled adaptations: the port's `LaneHost` holds a type-
//! erased `CacheStore`, so these walks keep `Arc<Mutex<Store<Snaps>>>` beside
//! a `SharedStore` forwarder and exercise the real host engine thread; upstream
//! assigns `host.cache = &store` directly. The key-derived salts of `:76` are
//! fixed distinct nonzero values (the server's HMAC salt mixing lives in
//! `tensorfold-server`); `:476`/`:500`'s server route envelopes (whole/streamed
//! replies and OCR page markup) stay in the server route walks, while these
//! host-store walks pin two keys' requests never resuming each other's states
//! and each key resuming its own. `cache_salt::salted` comes from
//! `tensorfold_core::cache_salt_key`.

use std::sync::{Arc, Mutex};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use crate::lane_host_test_support::{SharedStore, Snaps, rules};
use crate::prompt_cache::{Rules, Store};
use tensorfold_core::cache_salt_key::{Error as SaltError, WORDS, salted};
use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

static T1: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
static T2: [u32; 12] = [8, 2, 7, 1, 8, 2, 8, 4, 5, 9, 0, 4];
const SALT_A: u64 = 0xa11ce;
const SALT_B: u64 = 0xb0b;
const SALT_C: u64 = 0xc0ffee;

#[derive(Clone, Default)]
struct Boxed(Arc<Mutex<BoxInner>>);

#[derive(Default)]
struct BoxInner {
    tokens: Vec<u32>,
    cached: Option<u32>,
    done: Option<Reason>,
}

impl Boxed {
    fn new() -> Boxed {
        Boxed::default()
    }
    fn wait(&self) -> Reason {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if let Some(r) = self.0.lock().unwrap().done {
                return r;
            }
            assert!(std::time::Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    fn tokens(&self) -> Vec<u32> {
        self.0.lock().unwrap().tokens.clone()
    }
    fn cached(&self) -> Option<u32> {
        self.0.lock().unwrap().cached
    }
}

impl EventSink for Boxed {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.0.lock().unwrap();
        match e {
            Event::Prefilled(c) => g.cached = Some(c),
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
    }
}

struct Rig {
    store: Arc<Mutex<Store<Snaps>>>,
    host: Arc<LaneHost>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.host.stop();
    }
}

fn rig(store_rules: Rules) -> Rig {
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(
            &Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            },
            8,
            7,
        )
        .expect("the test config"),
    ));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, target, clock);
    let store = Arc::new(Mutex::new(Store::new(
        Snaps::default(),
        store_rules,
        1 << 20,
    )));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
    .start();
    Rig { store, host }
}

struct Ran {
    tokens: Vec<u32>,
    cached: Option<u32>,
}

/// One request run to its end under `salt` (0: none): its tokens and where it
/// resumed. Upstream: `cache_salt_test.zig:44  fn run`.
fn run(
    host: &Arc<LaneHost>,
    id: Id,
    prompt: &'static [u32],
    history: u32,
    max: u32,
    salt: u64,
) -> Ran {
    let cache_key: &'static [u32] = if salt != 0 {
        Box::leak(
            salted(prompt, salt)
                .expect("test prompt prefix admits the salt")
                .into_boxed_slice(),
        )
    } else {
        &[]
    };
    let b = Boxed::new();
    host.submit(
        id,
        Box::new(Request {
            prompt,
            max_tokens: max,
            history_len: history,
            cache_key,
            salted: salt != 0,
            cache_salt: salt,
            ..Request::default()
        }),
        Box::new(b.clone()),
    )
    .expect("the queue");
    assert_eq!(Reason::Length, b.wait());
    Ran {
        tokens: b.tokens(),
        cached: b.cached(),
    }
}

/// Mirrors `cache_salt_test.zig:76  test "cache salt isolation: A keeps, B and
/// an unsalted request miss, A resumes exactly, high-bit words never alias"`.
#[test]
fn cache_salt_isolation_a_keeps_b_and_unsalted_miss_a_resumes_and_high_bit_words_never_alias() {
    let rig = rig(rules());
    let e = &rig.host;
    let t1 = &T1;
    let kept = run(e, 1, t1, 8, 6, SALT_A);
    assert_eq!(kept.cached, Some(0));
    let other = run(e, 2, t1, 8, 6, SALT_B);
    assert_eq!(other.cached, Some(0));
    let own = run(e, 3, t1, 8, 6, SALT_A);
    assert_eq!(own.cached, Some(8));
    let plain = run(e, 4, t1, 8, 6, 0);
    assert_eq!(plain.cached, Some(0));
    for ids in [&other.tokens, &own.tokens, &plain.tokens] {
        assert_eq!(&kept.tokens, ids);
    }
    let own_key = salted(t1, SALT_A).expect("own salted key");
    // A salt masks only four words. Construct a different raw prompt under
    // salt B with SALT_A's key.
    let zero = [0u32; WORDS];
    let masks = salted(&zero, SALT_B).expect("mask words");
    let mut collision = *t1;
    for i in 0..WORDS {
        collision[i] = if i == 0 {
            ((own_key[i] & 0x7fff_ffff) ^ (masks[i] & 0x7fff_ffff)) & 0x7fff_ffff
        } else {
            own_key[i] ^ masks[i]
        };
    }
    let collision_key = salted(&collision, SALT_B).expect("collision key");
    assert_eq!(own_key, collision_key);
    let collision: &'static [u32] = Box::leak(collision.to_vec().into_boxed_slice());
    let cross = run(e, 5, collision, 8, 6, SALT_B);
    assert_eq!(cross.cached, Some(0));
    let restored = run(e, 6, t1, 8, 6, SALT_A);
    assert_eq!(restored.cached, Some(8));
    assert_eq!(kept.tokens, restored.tokens);
    for (i, own_word) in own_key.iter().enumerate().take(WORDS) {
        let mut image = *t1;
        image[i] |= 0x8000_0000;
        if i == 0 {
            assert_eq!(
                salted(&image, SALT_A).expect_err("high-bit first key word refused"),
                SaltError::UnsupportedCacheSaltPrefix
            );
        } else {
            let key = salted(&image, SALT_A).expect("later image word keeps bit 31");
            assert_ne!(own_key, key);
            assert_eq!(0x8000_0000, own_word ^ key[i]);
        }
    }
}

/// Mirrors `cache_salt_test.zig:161  test "two salts never resume each other's
/// states, the same salt resumes as an unsalted turn does, tokens unchanged"`.
#[test]
fn two_salts_never_resume_each_others_states_the_same_salt_resumes_and_tokens_unchanged() {
    let rig = rig(rules());
    let e = &rig.host;
    assert!(e.info().cache_salt);
    let t1 = &T1;
    // the plain conversation: turn 2 resumes the 8 tokens turn 1 kept
    let p1 = run(e, 1, t1, 8, 6, 0);
    assert_eq!(p1.cached, Some(0));
    let mut t2_vec = t1.to_vec();
    t2_vec.extend_from_slice(&p1.tokens[..4]);
    t2_vec.extend_from_slice(&[7, 7, 5, 3]);
    let t2_len = t2_vec.len();
    let t2: &'static [u32] = Box::leak(t2_vec.into_boxed_slice());
    let h2 = (t2_len - 2) as u32;
    let p2 = run(e, 2, t2, h2, 12, 0);
    assert_eq!(p2.cached, Some(8));
    // salt A's first turn: the plain states are not its own
    let a1 = run(e, 3, t1, 8, 6, SALT_A);
    assert_eq!(a1.cached, Some(0));
    assert_eq!(p1.tokens, a1.tokens);
    // salt B's second turn: neither A's states nor the plain ones
    let b2 = run(e, 4, t2, h2, 12, SALT_B);
    assert_eq!(b2.cached, Some(0));
    // salt A's second turn resumes A's first turn, at the same place the plain
    // turn did
    let a2 = run(e, 5, t2, h2, 12, SALT_A);
    assert_eq!(p2.cached, a2.cached);
    // salts never change tokens
    assert_eq!(p2.tokens, b2.tokens);
    assert_eq!(p2.tokens, a2.tokens);
    // a third salt, and no salt, after all of them: each resumes only its own
    let c2 = run(e, 6, t2, h2, 12, SALT_C);
    assert_eq!(c2.cached, Some(0));
    let again = run(e, 7, t2, h2, 12, 0);
    assert!(again.cached.unwrap_or(0) >= 8); // the plain turns' own states
}

/// Mirrors `cache_salt_test.zig:212  test "a salted text prompt counts as a
/// repeat under its own key, as a plain one does under its tokens"`.
#[test]
fn a_salted_text_prompt_counts_as_a_repeat_under_its_own_key() {
    let rig = rig(Rules {
        min_gap: 4,
        min_prompt: 0,
        repeat_min: 4,
        ..Rules::default()
    });
    let t1 = &T1;
    let key = salted(t1, SALT_A).expect("salted key");
    assert_eq!(
        rig.store
            .lock()
            .unwrap()
            .repeat_log
            .mark(4, &key, 0, 0, false),
        0
    );
    let once = run(&rig.host, 1, t1, 0, 6, SALT_A);
    assert_eq!(once.tokens.len(), 6);
    let store = rig.store.lock().unwrap();
    assert!(store.repeat_log.mark(4, &key, 0, 0, false) > 0); // its key, never its plain tokens
    assert_eq!(store.repeat_log.mark(4, t1, 0, 0, false), 0);
}

/// Host-store adaptation of `cache_salt_test.zig:476  test "cache salt
/// isolation: two keys list completions never resume each other, with whole
/// and streamed replies"`: two keys run two prompts each; each key's second
/// pass resumes only its own states. The server route's whole/streamed reply
/// envelopes stay in the server walks.
#[test]
fn two_keys_list_prompt_states_never_resume_each_other() {
    let rig = rig(rules());
    let e = &rig.host;
    let prompts: [&'static [u32]; 2] = [&T1, &T2];
    let histories = [8u32, 10u32];
    let mut first_tokens: [Option<Vec<u32>>; 2] = [None, None];
    let mut id = 0u64;
    for (salt, resumed) in [
        (SALT_A, false),
        (SALT_A, true),
        (SALT_B, false),
        (SALT_B, true),
        (SALT_A, true),
    ] {
        for (i, prompt) in prompts.iter().enumerate() {
            id += 1;
            let r = run(e, id, prompt, histories[i], 6, salt);
            assert_eq!(r.cached.is_some_and(|c| c > 0), resumed);
            if let Some(tokens) = &first_tokens[i] {
                assert_eq!(tokens, &r.tokens);
            } else {
                first_tokens[i] = Some(r.tokens);
            }
        }
    }
}

/// Host-store adaptation of `cache_salt_test.zig:500  test "cache salt
/// isolation: two keys OCR pages never resume each other and each key resumes
/// its own page"`: each key resumes only its own page state. The OCR route's
/// page-Markdown reply stays in the server OCR route walk.
#[test]
fn two_keys_page_states_never_resume_each_other() {
    let rig = rig(rules());
    let e = &rig.host;
    let page = &T1;
    let mut first: Option<Vec<u32>> = None;
    let mut id = 0u64;
    for (salt, resumed) in [
        (SALT_A, false),
        (SALT_A, true),
        (SALT_B, false),
        (SALT_B, true),
        (SALT_A, true),
    ] {
        id += 1;
        let r = run(e, id, page, 8, 6, salt);
        assert_eq!(r.cached.is_some_and(|c| c > 0), resumed);
        if let Some(tokens) = &first {
            assert_eq!(tokens, &r.tokens);
        } else {
            first = Some(r.tokens);
        }
    }
}
