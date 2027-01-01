//! The on-disk stage fixture checks from `zig/src/fabric/stage/fixtures_test.zig`.
//!
//! The checked-in fixtures under `fixtures/stage/` are compared byte for
//! byte with what the encoders write, judged by name, and unique by name.

use crate::stage_fixtures as fixtures;
use std::collections::HashSet;
use std::path::PathBuf;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("stage")
        .join(name)
}

/// The fixtures written into `TF_STAGE_FIXTURES_OUT` when it names a
/// directory; true if they were. Mirrors `fixtures_test.zig:8`.
fn rewrite() -> bool {
    let Ok(dir) = std::env::var("TF_STAGE_FIXTURES_OUT") else {
        return false;
    };
    for f in fixtures::all() {
        let mut buf = [0u8; 8192];
        let n = (f.build)(&mut buf).expect("the fixture builder");
        std::fs::write(PathBuf::from(&dir).join(f.name), &buf[..n])
            .expect("the fixture directory is writable");
    }
    true
}

/// Mirrors `fixtures_test.zig:27`: every message's golden bytes are what the
/// encoders write today.
#[test]
fn stage_fixtures_every_messages_golden_bytes_are_what_the_encoders_write_today() {
    if rewrite() {
        return;
    }
    for f in fixtures::all() {
        let mut buf = [0u8; 8192];
        let n = (f.build)(&mut buf).expect("the fixture builder");
        let disk = std::fs::read(fixture_path(f.name)).expect("fixture file");
        assert_eq!(&buf[..n], disk.as_slice(), "fixture {} changed", f.name);
    }
}

/// Mirrors `fixtures_test.zig:42`: each good fixture is taken and each bad
/// one refused by its name.
#[test]
fn stage_fixtures_each_good_fixture_is_taken_and_each_bad_one_refused_by_its_name() {
    for f in fixtures::all() {
        let disk = std::fs::read(fixture_path(f.name)).expect("fixture file");
        let got = fixtures::judge(f.kind, &disk);
        match f.want {
            Some(want) => assert_eq!(got.err().as_deref(), Some(want), "{}", f.name),
            None => assert_eq!(got, Ok(()), "{}", f.name),
        }
    }
}

/// Mirrors `fixtures_test.zig:55`: every name is unique.
#[test]
fn stage_fixtures_every_name_is_unique() {
    let mut names = HashSet::new();
    for f in fixtures::all() {
        assert!(names.insert(f.name), "duplicate fixture name {}", f.name);
    }
}
