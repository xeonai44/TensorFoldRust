//! The remaining fake-connector walk of `zig/src/cli/pull_http_test.zig`
//! (`:144`): completion cleanup keeps one owner on restoration or address
//! failure. The socket is a host fake, as upstream's `Fake`.

use crate::pull_http::{AttemptError, Begin, ConnectError, ConnectOps, connect};

#[derive(Default)]
struct Fake {
    begins: usize,
    waits: usize,
    closes: usize,
    restored: bool,
    fail_restore: bool,
    fail_local: bool,
}

impl ConnectOps for Fake {
    type Socket = u32;

    fn open(&mut self, _: &str, _: u16) -> Result<u32, AttemptError> {
        Ok(7)
    }

    fn begin(&mut self, _: &mut u32) -> Begin {
        self.begins += 1;
        Begin::Success
    }

    fn wait(&mut self, _: &mut u32) -> Result<bool, AttemptError> {
        self.waits += 1;
        Ok(true)
    }

    fn finish(&mut self, _: &mut u32) -> Result<(), AttemptError> {
        Ok(())
    }

    fn blocking(&mut self, _: &mut u32) -> Result<(), AttemptError> {
        if self.fail_restore {
            return Err(AttemptError::Connect(ConnectError::Unexpected));
        }
        self.restored = true;
        Ok(())
    }

    fn local_port(&mut self, _: &mut u32) -> Result<u16, AttemptError> {
        if self.fail_local {
            return Err(AttemptError::Connect(ConnectError::Unexpected));
        }
        Ok(1234)
    }

    fn close(&mut self, _: u32) {
        self.closes += 1;
    }

    fn now_ms(&mut self) -> u64 {
        0
    }
}

/// Upstream: `pull_http_test.zig:144  test "pull connect: completion cleanup keeps one owner on restoration or address failure"`.
#[test]
fn pull_connect_completion_cleanup_keeps_one_owner_on_restoration_or_address_failure() {
    let mut fake = Fake {
        fail_restore: true,
        ..Fake::default()
    };
    assert_eq!(
        connect(&mut fake, "127.0.0.1", 80, 30_000),
        Err(AttemptError::Connect(ConnectError::Unexpected))
    );
    assert_eq!(fake.begins, 1);
    assert_eq!(fake.waits, 0);
    assert_eq!(fake.closes, 1);
    assert!(!fake.restored);

    let mut fake = Fake {
        fail_local: true,
        ..Fake::default()
    };
    assert_eq!(
        connect(&mut fake, "127.0.0.1", 80, 30_000),
        Err(AttemptError::Connect(ConnectError::Unexpected))
    );
    assert_eq!(fake.begins, 1);
    assert_eq!(fake.waits, 0);
    assert_eq!(fake.closes, 1);
    assert!(fake.restored);
}
