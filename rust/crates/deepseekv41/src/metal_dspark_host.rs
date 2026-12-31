//! Host metadata of the DeepSeek V4.1 Metal DSpark drafter: the GPU chain
//! ask derived from a slot's params, the ingest window trim, and the chain
//! kernel's role names and constants from the emitter.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/dspark.zig` (`askOf`
//! `:564`, `ingestSpan` `:572` and its inline walk `:577`) and the chain
//! metadata of `zig/src/families/deepseek_v41/dspark_emit.zig` (`chain_roles`
//! `:381`, `chain_kp`/`chain_ch`/`chain_rb` `:394`–`:396`). Metal `Pass`,
//! buffers, encoders, residency, `markov` pipelines and the full draft
//! emitter (`dspark_emit.emitIngest`/`emitChain`/`emitPass`/`phases`/
//! `checkDraft`) stay device/emitter gaps.

use crate::draft_dspark::Params;

/// One GPU chain ask (`metal/markov.zig:69  pub const Ask`), the
/// `extern struct` layout the kernel reads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ask {
    pub seed: u64,
    pub pos0: u64,
    pub t: f32,
    pub sampled: u32,
}

/// An ask's draws as the GPU chain reads them (the host's keyed rule: the
/// seed, T floored at 1e-6, pos0 + i) (`metal/dspark.zig:564  pub fn askOf`).
#[must_use]
pub fn ask_of(p: &Params) -> Ask {
    Ask {
        seed: p.seed,
        pos0: p.pos0,
        t: (p.temperature.max(1e-6)) as f32,
        sampled: u32::from(p.sampled),
    }
}

/// Which committed rows an ingest writes: only the last `window` (older ones
/// are never read) (`metal/dspark.zig:572  pub fn ingestSpan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IngestSpan {
    pub skip: usize,
    pub count: usize,
}

/// Upstream: `metal/dspark.zig:572  pub fn ingestSpan`.
#[must_use]
pub fn ingest_span(n: usize, window: usize) -> IngestSpan {
    let skip = n.saturating_sub(window);
    IngestSpan {
        skip,
        count: n - skip,
    }
}

/// The chain's roles (`TF_DSV41_DRAFT_CHAIN`; `dspark_dev.zig` binds them):
/// `_chain`'s tensors at the most slots a round
/// (`dspark_emit.zig:381  pub const chain_roles`).
pub mod chain_roles {
    pub const CAND: &str = "s.ds.chain.cand";
    pub const CVAL: &str = "s.ds.chain.cval";
    pub const HID: &str = "s.ds.chain.hid";
    pub const ANCHOR: &str = "s.ds.chain.anchor";
    pub const IPAR: &str = "s.ds.chain.ipar";
    pub const FPAR: &str = "s.ds.chain.fpar";
    pub const DRAFT: &str = "s.ds.chain.draft";
    pub const CONF: &str = "s.ds.chain.conf";
    pub const SCR: &str = "s.ds.chain.scr";
}

/// The chain kernel's candidate cap (`dspark_emit.zig:394  chain_kp`).
pub const CHAIN_KP: i64 = 128;
/// The chain kernel's per-row chunk (`dspark_emit.zig:395  chain_ch`).
pub const CHAIN_CH: i64 = 16;
/// The chain kernel's max rank block (`dspark_emit.zig:396  chain_rb`).
pub const CHAIN_RB: i64 = 32;

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::sampling::Sampling;

    /// Mirrors `metal/dspark.zig:577` test "an ingest keeps the last window of
    /// its rows".
    #[test]
    fn an_ingest_keeps_the_last_window_of_its_rows() {
        let s = ingest_span(300, 128);
        assert_eq!(s.skip, 172);
        assert_eq!(s.count, 128);
        assert_eq!(ingest_span(5, 128).skip, 0);
        assert_eq!(ingest_span(5, 128).count, 5);
        assert_eq!(
            ingest_span(128, 128),
            IngestSpan {
                skip: 0,
                count: 128
            }
        );
    }

    /// Port-added: pins `askOf` (`metal/dspark.zig:564`) over sampled and
    /// greedy params, including the 1e-6 temperature floor, and the chain
    /// metadata constants from `dspark_emit.zig:381`–`:396`.
    #[test]
    fn port_added_ask_of_floors_temperature_and_carries_sampling_flag() {
        let p = Params::of(
            Some(Sampling {
                seed: 99,
                temperature: 0.0,
                top_k: 8,
                top_p: 0.9,
                min_p: 0.0,
            }),
            7,
        );
        assert_eq!(
            ask_of(&p),
            Ask {
                seed: 0,
                pos0: 8,
                t: 1.0,
                sampled: 0,
            }
        );
        let p = Params {
            seed: 0x1234,
            pos0: 1000,
            sampled: true,
            temperature: 0.5,
            ..Params::default()
        };
        assert_eq!(
            ask_of(&p),
            Ask {
                seed: 0x1234,
                pos0: 1000,
                t: 0.5,
                sampled: 1,
            }
        );
        let cold = Params {
            sampled: true,
            temperature: 1e-9,
            ..Params::default()
        };
        assert_eq!(ask_of(&cold).t, 1e-6f32);

        assert_eq!(CHAIN_KP, 128);
        assert_eq!(CHAIN_CH, 16);
        assert_eq!(CHAIN_RB, 32);
        assert_eq!(chain_roles::CAND, "s.ds.chain.cand");
        assert_eq!(chain_roles::CVAL, "s.ds.chain.cval");
        assert_eq!(chain_roles::HID, "s.ds.chain.hid");
        assert_eq!(chain_roles::ANCHOR, "s.ds.chain.anchor");
        assert_eq!(chain_roles::IPAR, "s.ds.chain.ipar");
        assert_eq!(chain_roles::FPAR, "s.ds.chain.fpar");
        assert_eq!(chain_roles::DRAFT, "s.ds.chain.draft");
        assert_eq!(chain_roles::CONF, "s.ds.chain.conf");
        assert_eq!(chain_roles::SCR, "s.ds.chain.scr");
    }
}
