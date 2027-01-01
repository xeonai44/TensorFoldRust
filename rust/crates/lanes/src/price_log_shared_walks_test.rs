//! Host-safe `zig/src/core/lanes/price_log_test.zig:76` walk deferred from
//! unmerged ADR-574: the shared-drafts path reads `TF_SHARED_PRICE_LOG` and
//! leaves the plain price unobserved.
//!
//! The environment is injected through the engine's safe `env` seam instead of
//! mutating the process environment.

use crate::config::Config;
use crate::drafted::Drafted;
use crate::engine::Engine;
use crate::proposer::{Params, SuffixLookup};
use crate::stream::{Spec, Stream};
use crate::{FixedClock, drafted_host_fixtures as fixtures};

static PRIOR: [f64; 3] = [0.9, 0.8, 0.7];
const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

/// Mirrors `price_log_test.zig:76` test "shared price log: the shared-drafts
/// path reads the flag and leaves the plain price unobserved".
#[test]
fn shared_drafts_path_reads_the_flag_and_leaves_the_plain_price_unobserved() {
    for raw in [None::<&str>, Some("1")] {
        let head = fixtures::FakeDrafter::with_facts(crate::drafter::Facts {
            depth: 6,
            step_ms: 0.5,
            plain_guard: false,
            batched: true,
            prior: &PRIOR,
            ..crate::drafter::Facts::default()
        });
        let wrapped =
            Drafted::init(Box::new(fixtures::Strict::new()), Box::new(head.clone())).unwrap();
        let conf = Config::new(&wrapped.facts(fixtures::base()), 16, 15).unwrap();
        let mut clock = FixedClock::default();
        let mut wrapped = wrapped;
        let env = move |name: &str| -> Option<String> {
            if name == crate::price_log::NAME {
                raw.map(str::to_owned)
            } else {
                None
            }
        };
        let mut core = Engine::init(&conf, &mut wrapped, &mut clock);
        core.env = Some(&env);
        let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
        for _ in 0..2 {
            let proposer = SuffixLookup::new(Params {
                min_match: 4,
                ..Params::default()
            })
            .unwrap();
            let mut s = Box::new(Stream::init(Spec {
                eos: &[96],
                proposer: Some(Box::new(proposer)),
                ..Spec::new("log", &P1, 80)
            }));
            // SAFETY: the boxed stream is stable and the engine adopts it.
            unsafe { core.add_stream(&mut *s) }.unwrap();
            streams.push(s);
        }
        assert_eq!(core.price_log, None);
        core.step().unwrap();
        assert!(core.shared_rounds > 0);
        assert!(head.holds() > 0);
        assert_eq!(core.price_log, Some(raw.is_some()));
        assert_eq!(core.rule.shared_price.buckets_len(), 0);
    }
}
