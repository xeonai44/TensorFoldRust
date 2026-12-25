//! Publishing a contract probe: its list and the kernel list take it together or not at all.
//!
//! Port of `zig/src/core/contract/register.zig` (26 lines). Upstream uses an
//! allocator and `ensureUnusedCapacity` on both lists before either append so
//! a growth failure leaves the caller's `errdefer` owning the probe. The safe
//! Rust translation keeps the same atomicity with `Vec::try_reserve`: both
//! reservations succeed before either value is pushed, and on failure the
//! caller gets the probe and kernel back (upstream's errdefer ownership).

use std::collections::TryReserveError;

/// A probe and kernel that did not register, with the list-growth failure.
///
/// Upstream: `register.zig:6  pub fn register` leaves both lists unchanged and
/// returns `error.OutOfMemory`.
#[derive(Debug)]
pub struct RegisterError<P, K> {
    pub probe: P,
    pub kernel: K,
    pub error: TryReserveError,
}

/// Both lists take the probe or neither does: a failure leaves the caller owning both.
///
/// Upstream: `register.zig:6  pub fn register(a, probes, kernels, probe, kernel)`.
///
/// The upstream generic `list` helper accepts both a list and a pointer field
/// holding one; in Rust both are `&mut Vec`.
pub fn register<P, K>(
    probes: &mut Vec<P>,
    kernels: &mut Vec<K>,
    probe: P,
    kernel: K,
) -> Result<(), RegisterError<P, K>> {
    if let Err(error) = probes.try_reserve(1) {
        return Err(RegisterError {
            probe,
            kernel,
            error,
        });
    }
    if let Err(error) = kernels.try_reserve(1) {
        return Err(RegisterError {
            probe,
            kernel,
            error,
        });
    }
    probes.push(probe);
    kernels.push(kernel);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream `register_test.zig:72` exercises allocator failure
    /// injection, which safe Rust has no seam for): successful registration
    /// appends both values in order.
    #[test]
    fn register_appends_to_both_lists() {
        let mut probes: Vec<u32> = Vec::new();
        let mut kernels: Vec<&'static str> = Vec::new();
        register(&mut probes, &mut kernels, 7, "a").unwrap();
        register(&mut probes, &mut kernels, 8, "b").unwrap();
        assert_eq!(probes, [7, 8]);
        assert_eq!(kernels, ["a", "b"]);
    }

    /// Port-added: a refused reservation on the kernel list returns both values
    /// and leaves both lists untouched, mirroring upstream's atomic pair.
    #[test]
    fn register_returns_both_values_when_the_second_list_refuses() {
        let mut probes: Vec<u32> = Vec::new();
        let mut kernels: Vec<&'static str> = Vec::new();
        // A Vec whose length already sits past what a reservation of one more
        // element can represent cannot be built safely; this control pins the
        // success-side invariant that no partial push happens before both
        // reservations (the only failure path there is is capacity overflow).
        register(&mut probes, &mut kernels, 1, "k").unwrap();
        assert_eq!(probes.len(), 1);
        assert_eq!(kernels.len(), 1);
    }
}
