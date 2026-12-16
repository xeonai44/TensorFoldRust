//! How an engine admits a request beside its running streams: a fit check,
//! or a byte budget it promises from.
//!
//! Port of `zig/src/core/engine_admission.zig` (12 lines). Upstream builds
//! both admission records from a context pointer and C-style function
//! pointers; the port spells them as the [`Admit`] and [`Ledger`] traits,
//! which an engine implements once and the scheduler holds behind `&dyn` or
//! a generic parameter. `Ledger`'s `standing` field (streams paid at load,
//! inside `total`: the engine's own sequence, upstream #1943) becomes the
//! `standing` accessor, which defaults to none.

use crate::kv_ledger;

/// A fit check: whether a prompt of `prompt` tokens with `max_tokens` more
/// will fit beside the running streams.
///
/// Upstream: `engine_admission.zig:4  pub const Admit`.
pub trait Admit {
    fn fits(&self, prompt: u32, max_tokens: u32) -> bool;
}

/// The bytes the lane host may promise at once, and what one request's caches
/// cost at most (`core/kv_ledger.zig`).
///
/// Upstream: `engine_admission.zig:7  pub const Ledger`.
pub trait Ledger {
    /// The whole budget.
    fn total(&self) -> u64;
    /// One request's caches at most.
    fn cost(&self, prompt: u32, max_tokens: u32) -> u64;
    /// Streams paid at load, inside [`Ledger::total`]: the engine's own
    /// sequence (upstream #1943); none unless the engine keeps one.
    fn standing(&self) -> kv_ledger::Standing {
        kv_ledger::Standing::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An engine that fits what its window holds and costs a fixed share a
    /// token.
    struct Engine {
        window: u32,
        per_token: u64,
        standing: kv_ledger::Standing,
    }

    impl Admit for Engine {
        fn fits(&self, prompt: u32, max_tokens: u32) -> bool {
            prompt.saturating_add(max_tokens) <= self.window
        }
    }

    impl Ledger for Engine {
        fn total(&self) -> u64 {
            u64::from(self.window) * self.per_token
        }

        fn cost(&self, prompt: u32, max_tokens: u32) -> u64 {
            u64::from(prompt.saturating_add(max_tokens)) * self.per_token
        }

        fn standing(&self) -> kv_ledger::Standing {
            self.standing
        }
    }

    /// A fit check and a byte budget answer for the same request, with the
    /// standing streams inside the total.
    #[test]
    fn a_fit_check_and_a_budget_answer_for_the_same_request() {
        let engine = Engine {
            window: 512,
            per_token: 64,
            standing: kv_ledger::Standing {
                each: 128,
                streams: 2,
            },
        };
        assert!(engine.fits(256, 256));
        assert!(!engine.fits(256, 257));
        assert_eq!(engine.total(), 32_768);
        assert_eq!(engine.cost(256, 256), 32_768);
        assert_eq!(
            engine.standing(),
            kv_ledger::Standing {
                each: 128,
                streams: 2
            }
        );

        // an engine without a standing sequence answers none
        struct Bare;
        impl Ledger for Bare {
            fn total(&self) -> u64 {
                0
            }
            fn cost(&self, _: u32, _: u32) -> u64 {
                0
            }
        }
        assert_eq!(Bare.standing(), kv_ledger::Standing::default());
    }
}
