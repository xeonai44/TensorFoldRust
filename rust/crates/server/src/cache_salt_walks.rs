//! Mirrored host walks (host halves) of `zig/src/server/cache_salt_test.zig`
//! (526 lines, 9 walks): the masked high-bit prefix refusal (`:146`), the
//! Messages/Responses `cache_salt` pass-through and imprint lookup key
//! (`:379`, `:393`).
//!
//! Adaptations: upstream drives a fake engine through `Server.init` and
//! `openai.run`; the port's route layer does not yet wire `cache_salt` into
//! chat requests, so these walks pin the ported host seams directly
//! (`cache_salt::key`/`field`, `anthropic_translate::translate`,
//! `responses_translate::translate`, `imprint_routes::ask_key`). The
//! lane-host resume/isolation walks (`:76`, `:161`, `:212`, `:337`, `:476`,
//! `:500`) need the lanes prompt-cache store and stay unported.

use crate::errors::Kind;
use crate::ids::Key;
use crate::{anthropic_translate, cache_salt, imprint_routes, responses, responses_translate};
use serde_json::json;

/// Mirrors `cache_salt_test.zig:146  test "cache salt isolation: a masked high-bit prefix is a request refusal and unsalted input stays unchanged"`.
#[test]
fn a_masked_high_bit_prefix_is_a_request_refusal_and_unsalted_input_stays_unchanged() {
    let salt_a: u64 = 0xa11ce;
    let image = [0x8000_0005u32, 1, 2, 3, 4];
    let err = cache_salt::key(&image, salt_a, true, "m").expect_err("high-bit refused");
    assert_eq!(err.kind, Kind::Request);
    assert!(err.message.contains("high-bit"), "{}", err.message);
    assert_eq!(
        cache_salt::key(&image, 0, true, "m").expect("unsalted passes"),
        image
    );
}

/// Mirrors `cache_salt_test.zig:379  test "the routes: Messages passes the salt on, and an imprint ask looks up a salted request by its salted key"`.
#[test]
fn messages_passes_the_salt_on_and_an_imprint_ask_looks_up_a_salted_request_by_its_salted_key() {
    let body = json!({
        "model": "m",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "x"}],
        "cache_salt": "tenant-a",
    });
    let translated = anthropic_translate::translate(&body, false).expect("translate");
    assert_eq!(translated["cache_salt"], json!("tenant-a"));

    let salt_a: u64 = 0xa11ce;
    let prompt = [1u32, 2, 3, 4, 5];
    let key = cache_salt::salted(&prompt, salt_a).expect("salted key");
    let plain = tensorfold_engine::Request {
        prompt: &prompt,
        max_tokens: 1,
        ..tensorfold_engine::Request::default()
    };
    assert_eq!(imprint_routes::ask_key(&plain), prompt.as_slice());
    let salted = tensorfold_engine::Request {
        prompt: &prompt,
        max_tokens: 1,
        cache_key: &key,
        salted: true,
        ..tensorfold_engine::Request::default()
    };
    assert_eq!(imprint_routes::ask_key(&salted), key.as_slice());
}

/// Mirrors `cache_salt_test.zig:393  test "the routes: an engine keyed by tokens alone refuses a salt, a malformed salt is refused, Responses passes it on"` (host seams).
#[test]
fn token_keyed_engine_refuses_a_salt_a_malformed_salt_is_refused_and_responses_passes_it_on() {
    let salt_a: u64 = 0xa11ce;
    let prompt = [1u32, 2, 3, 4, 5];
    // An engine keyed by tokens alone refuses the salt; without one it serves as before.
    let err = cache_salt::key(&prompt, salt_a, false, "m").expect_err("token-keyed refusal");
    assert_eq!(err.kind, Kind::Request);
    assert!(err.message.contains("not supported"), "{}", err.message);
    assert_eq!(
        cache_salt::key(&prompt, 0, false, "m").expect("unsalted passes"),
        prompt
    );

    // A malformed salt (an empty string here) is a request refusal.
    let secret = Key::of(b"one server's salt key");
    let err = cache_salt::field(&secret, &json!({"cache_salt": ""})).expect_err("empty salt");
    assert_eq!(err.kind, Kind::Request);
    assert!(err.message.contains("cache_salt"), "{}", err.message);

    // Responses passes the salt on to the chat request it builds; absent stays absent.
    let translated = responses_translate::translate(
        &json!({"model": "m", "input": "x", "cache_salt": "tenant-a"}),
        &responses::Store::default(),
    )
    .expect("translate");
    assert_eq!(translated.chat["cache_salt"], json!("tenant-a"));
    let plain = responses_translate::translate(
        &json!({"model": "m", "input": "x"}),
        &responses::Store::default(),
    )
    .expect("translate plain");
    assert!(plain.chat.get("cache_salt").is_none());
}
