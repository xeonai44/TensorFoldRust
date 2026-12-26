//! Command queue selection for the native single-device Qwen27 server.
//!
//! Port of the host-selection half of `zig/src/families/qwen27/submission.zig`
//! (77 lines). Upstream's `open(device, served)` binds a real Metal device and
//! reads `TF_METAL4`; the port keeps the queue choice as a generic host
//! helper (`QueueDevice`) and leaves queue creation/device launches to the
//! device tranche.

/// A Metal queue creation failure (upstream's `error.Unsupported`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported;

/// The queue surface `select` reads: a Metal 3 queue and the Metal 4 attempt.
///
/// Upstream: `submission.zig:19  select`'s `device.queue()` / `device.queue4()`.
pub trait QueueDevice {
    type Queue;
    fn queue(&self) -> Self::Queue;
    fn queue4(&self) -> Result<Self::Queue, Unsupported>;
}

/// Choose the command queue: Metal 4 only when requested and the Neural
/// Engine did not ask for the GPU share, else Metal 3.
///
/// Upstream: `submission.zig:19  select`.
pub fn select<D: QueueDevice>(device: &D, requested: bool, ane_requested: bool) -> D::Queue {
    if requested && !ane_requested {
        if let Ok(q) = device.queue4() {
            return q;
        }
    }
    device.queue()
}

/// A Metal 4 primary already owns every pass; only a Metal 3 primary needs the
/// separate verify queue.
///
/// Upstream: `submission.zig:30  separateVerifyQueue`.
#[must_use]
pub fn separate_verify_queue(primary_is_metal4: bool, wanted: bool) -> bool {
    wanted && !primary_is_metal4
}

/// The host-visible policy behind `open`: Metal 4 is requested only for a
/// served run with `TF_METAL4` on, in a build declaring `tf_metal4`.
///
/// Upstream: `submission.zig:9  open`.
#[must_use]
pub fn metal4_requested(served: bool, tf_metal4_build: bool, env_metal4: bool) -> bool {
    served && tf_metal4_build && env_metal4
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Fake<'a> {
        available: bool,
        attempted: &'a std::cell::Cell<bool>,
    }

    impl QueueDevice for Fake<'_> {
        type Queue = u8;
        fn queue(&self) -> u8 {
            3
        }
        fn queue4(&self) -> Result<u8, Unsupported> {
            self.attempted.set(true);
            if !self.available {
                return Err(Unsupported);
            }
            Ok(4)
        }
    }

    /// Mirrors submission.zig:33: Qwen27 selects Metal 4 only when requested
    /// and supported.
    #[test]
    fn qwen27_selects_metal_4_only_when_requested_and_supported() {
        let attempted = std::cell::Cell::new(false);
        let available = Fake {
            available: true,
            attempted: &attempted,
        };
        assert_eq!(3, select(&available, false, false));
        assert_eq!(3, select(&available, true, true));
        assert!(!attempted.get());
        assert_eq!(4, select(&available, true, false));
        assert!(attempted.get());
        attempted.set(false);
        let unavailable = Fake {
            available: false,
            attempted: &attempted,
        };
        assert_eq!(3, select(&unavailable, true, false));
        assert!(attempted.get());
    }

    /// Mirrors submission.zig:62: Qwen27 whole-queue Metal 4 owns verify
    /// without a second queue.
    #[test]
    fn qwen27_whole_queue_metal_4_owns_verify_without_a_second_queue() {
        assert!(!separate_verify_queue(true, true));
        assert!(separate_verify_queue(false, true));
        assert!(!separate_verify_queue(false, false));
    }

    /// Adapted from submission.zig:75 ("Qwen27 submission exposes its Metal
    /// queue API on a host"): no device launch, so expose the open policy and
    /// the selection API instead of taking a Metal `open` function item.
    #[test]
    fn qwen27_submission_exposes_its_queue_policy_on_a_host() {
        assert!(metal4_requested(true, true, true));
        assert!(!metal4_requested(false, true, true));
        assert!(!metal4_requested(true, false, true));
        assert!(!metal4_requested(true, true, false));
        let attempted = std::cell::Cell::new(false);
        let fake = Fake {
            available: true,
            attempted: &attempted,
        };
        assert_eq!(3, select(&fake, false, false));
    }
}
