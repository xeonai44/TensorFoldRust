//! A read budget belongs to a whole head or body, never to an individual
//! socket fill.
//!
//! Port of `zig/src/server/http_deadline.zig` (42 lines).

/// The budget's refusal, a read past its deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timeout;

impl std::fmt::Display for Timeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Timeout")
    }
}

impl std::error::Error for Timeout {}

/// The read policy and its millisecond budgets (http_deadline.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub head_ms: u32,
    pub body_ms: u32,
    pub body_bytes_per_s: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            head_ms: 30_000,
            body_ms: 30_000,
            body_bytes_per_s: 65_536,
        }
    }
}

/// What a read is in (http_deadline.zig:10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    None,
    Idle,
    Head,
    Body,
}

/// What the budget has read and when it must finish
/// (http_deadline.zig:10 Budget).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub phase: Phase,
    pub start: i64,
    pub end: i64,
    pub bytes: u64,
}

impl Budget {
    pub fn head(&mut self, now: i64, idle: bool, policy: Policy) {
        *self = Budget {
            phase: if idle { Phase::Idle } else { Phase::Head },
            start: now,
            end: now.saturating_add(i64::from(policy.head_ms)),
            bytes: 0,
        };
    }

    pub fn arrived(&mut self, now: i64, policy: Policy) {
        if self.phase == Phase::Idle {
            self.head(now, false, policy);
        }
    }

    pub fn body(&mut self, now: i64, policy: Policy) {
        *self = Budget {
            phase: Phase::Body,
            start: now,
            end: now.saturating_add(i64::from(policy.body_ms)),
            bytes: 0,
        };
    }

    /// Chunk declarations extend the original body's deadline, not the time
    /// of the last chunk (http_deadline.zig:24).
    pub fn declared(&mut self, count: u64, policy: Policy) {
        debug_assert!(self.phase == Phase::Body);
        self.bytes = self.bytes.saturating_add(count);
        let rate = u64::from(policy.body_bytes_per_s.max(1));
        let scaled = self.bytes.saturating_mul(1000);
        let ms = scaled / rate + u64::from(scaled % rate != 0);
        self.end = self
            .start
            .saturating_add(i64::from(policy.body_ms))
            .saturating_add(i64::try_from(ms.min(i64::MAX as u64)).unwrap_or(i64::MAX));
    }

    /// How long to wait: the idle budget when none or idle, the time left
    /// otherwise, refused past the deadline (http_deadline.zig:30).
    ///
    /// # Errors
    /// [`Timeout`] at or past the deadline.
    pub fn wait(&self, now: i64, idle_ms: i32) -> Result<i32, Timeout> {
        if self.phase == Phase::None || self.phase == Phase::Idle {
            return Ok(idle_ms);
        }
        if now >= self.end {
            return Err(Timeout);
        }
        Ok(i32::try_from(i64::from(idle_ms).min(self.end - now)).unwrap_or(i32::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The head budget starts a deadline, an idle one arms on arrival, and
    /// the wait is the lesser of idle and the time left
    /// (http_deadline.zig:13-33).
    #[test]
    fn the_head_budget_arms_and_waits() {
        let policy = Policy::default();
        let mut b = Budget::default();
        assert_eq!(b.wait(100, 500), Ok(500));
        b.head(1000, true, policy);
        assert_eq!(b.phase, Phase::Idle);
        assert_eq!(b.wait(1500, 500), Ok(500));
        b.arrived(1500, policy);
        assert_eq!(b.phase, Phase::Head);
        assert_eq!(b.end, 1500 + 30_000);
        assert_eq!(b.wait(1600, 500), Ok(500));
        assert_eq!(b.wait(1500 + 30_000, 500), Err(Timeout));
    }

    /// Declarations extend the body's deadline from its start by the bytes at
    /// the policy rate (http_deadline.zig:24).
    #[test]
    fn the_body_budget_extends_by_its_declarations() {
        let policy = Policy {
            body_ms: 1000,
            body_bytes_per_s: 1000,
            ..Policy::default()
        };
        let mut b = Budget::default();
        b.body(0, policy);
        assert_eq!(b.end, 1000);
        b.declared(1000, policy);
        // 1,000 bytes at 1,000 a second is another second
        assert_eq!(b.end, 2000);
        b.declared(500, policy);
        // 1,500 bytes: 1.5 seconds (rounded up)
        assert_eq!(b.end, 2500);
        assert_eq!(b.bytes, 1500);
    }
}
