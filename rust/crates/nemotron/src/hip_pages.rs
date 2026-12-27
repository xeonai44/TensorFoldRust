//! Nemotron-H's paged KV and Mamba state on a HIP rank: page counts and
//! bytes, the stream descriptor's word count, and one Mamba layer's state
//! bytes.
//!
//! Host subset of `zig/src/families/nemotron/hip/pages.zig` (`tokens`,
//! `pagesFor`, `Pool.bytes`, `header_words`, `Stream.stateBytes`,
//! `Stream.descBytes`), `mamba.zig` (`convBytes`, `ssmBytes`), and
//! `hip_serve/pages.zig:8-13`, with their host tests. Device buffers and
//! page-table uploads stay device-bound gaps.

use crate::hip_model::{Act, Dims};

/// Positions a page holds (`hip_serve/pages.zig:8  pub const tokens`).
pub const TOKENS: usize = 64;
/// Words of a stream's descriptor before its pool slots: the capacity, and
/// the last kept row (`pages.zig:135  pub const header_words`).
pub const HEADER_WORDS: usize = 2;

/// Pages that hold `n` positions (`hip_serve/pages.zig:11  pub fn pagesFor`).
#[must_use]
pub fn pages_for(n: usize) -> usize {
    n.div_ceil(TOKENS)
}

/// Device bytes of `count` pages over `layers` attention layers
/// (`pages.zig:32  Pool.bytes`).
#[must_use]
pub fn pool_bytes(
    layers: usize,
    count: usize,
    kv_heads: usize,
    head_dim: usize,
    act: Act,
) -> usize {
    2 * layers * count * kv_heads * TOKENS * head_dim * act.size()
}

/// Bytes of a Mamba state's conv tail on this rank (`mamba.zig:31  convBytes`).
#[must_use]
pub fn conv_bytes(d: &Dims, act: Act) -> usize {
    (d.conv_kernel - 1) * d.conv_dim() * act.size()
}

/// Bytes of a Mamba state's SSM state on this rank (`mamba.zig:36  ssmBytes`).
#[must_use]
pub fn ssm_bytes(d: &Dims) -> usize {
    d.mamba_heads * d.mamba_head_dim * d.state * 4
}

/// Device bytes of a stream's Mamba state on this rank over `layers` Mamba
/// layers (`pages.zig:162  Stream.stateBytes`).
#[must_use]
pub fn state_bytes(d: &Dims, act: Act, layers: usize) -> usize {
    layers * (conv_bytes(d, act) + ssm_bytes(d))
}

/// Bytes of the descriptor of a stream of `cap` positions over `slots` pool
/// slots (`pages.zig:167  Stream.descBytes`).
#[must_use]
pub fn desc_bytes(slots: usize, cap: usize) -> usize {
    let table_words = pages_for(cap).max(1);
    let even = (table_words + 1) & !1usize;
    8 * (HEADER_WORDS + 2 * slots) + 4 * even
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use crate::hip_plan::MambaState;

    /// Mirrors `pages.zig:277` test "a pool of pages holds keys and values of every attention layer".
    #[test]
    fn hip_pages_pool_holds_keys_and_values() {
        assert_eq!(
            2 * 7 * 10 * 2 * 64 * 128 * 2,
            pool_bytes(7, 10, 2, 128, Act::Bf16)
        );
    }

    /// Mirrors `pages.zig:281` test "a descriptor holds the header, two addresses a slot and an even count of table words".
    #[test]
    fn hip_pages_descriptor_header_addresses_and_even_table_words() {
        assert_eq!(8 * (2 + 2 * 7) + 4 * 2, desc_bytes(7, 64));
        assert_eq!(8 * (2 + 2 * 7) + 4 * 4, desc_bytes(7, 65 * 3));
    }

    /// Mirrors `mamba.zig:131` test "a State's bytes are the plan's".
    #[test]
    fn hip_mamba_state_bytes_are_the_plans() {
        let mut why = Why::default();
        let c = config::parse(include_bytes!("../fixtures/config.json"), &mut why).unwrap();
        for world in [1u32, 2, 4] {
            let d = Dims::of(&c, world as usize, 0).unwrap();
            let p = MambaState::of(&c, world, 2).unwrap();
            assert_eq!(p.conv as usize, conv_bytes(&d, Act::Bf16));
            assert_eq!(p.ssm as usize, ssm_bytes(&d));
            assert_eq!(
                (p.conv + p.ssm) as usize,
                state_bytes(&d, Act::Bf16, 1)
            );
        }
    }
}
