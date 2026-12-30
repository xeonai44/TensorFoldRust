//! Drama 3's lm_head candidate token ids, from the host config.
//!
//! Host subset of `zig/src/families/drama3/shards.zig` (96 lines):
//! [`candidate_ids`] (`:81`), the eos token then the sorted semantic band as
//! the sampler's candidate list. `shards.zig` has no inline walk; port-added
//! walks pin the shipped 4,097-entry list and both eos sides of the band.
//!
//! Labelled adaptations: upstream's allocator parameter is dropped and the
//! `![]i32` OutOfMemory error becomes an infallible owned `Vec<i32>`; a
//! hand-built config with eos inside the semantic band (refused by
//! `Config::parse`) leaves its final slot zero rather than Zig's `undefined`
//! allocation.
//!
//! Device/IO blocker: `Shards::{open, close, locate, get, release}` map
//! safetensors shards through `core.safetensors.File`, hold an arena and use
//! Linux `posix_fadvise` page-cache drops; this host module does not map
//! files or touch the page cache (the existing `load_limit` seam uses core
//! `Checkpoint::open`).

use crate::config::Config;

/// The candidate token ids the frame step scores: eos, then the semantic band
/// (sorted, as the sampler's list) (`shards.zig:81  pub fn candidateIds`).
#[must_use]
pub fn candidate_ids(c: &Config) -> Vec<i32> {
    let n = c.candidates();
    let mut ids = vec![0i32; n];
    let mut j: usize = 0;
    if c.ids.eos < c.ids.sem_begin && n > 0 {
        ids[0] = c.ids.eos;
        j = 1;
    }
    let mut tok = c.ids.sem_begin;
    while tok <= c.ids.sem_end {
        if j < n {
            ids[j] = tok;
            j += 1;
        }
        tok += 1;
    }
    if c.ids.eos > c.ids.sem_end && n > 0 {
        ids[n - 1] = c.ids.eos;
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CODEBOOK_SIZE, Ids, LAYERS};

    fn cfg(eos: i32, sem_begin: i32, sem_end: i32) -> Config {
        Config {
            ids: Ids {
                eos,
                pad: 248_044,
                sem_begin,
                sem_end,
                audio_pad: 248_076,
            },
            full_attention: [false; LAYERS],
        }
    }

    /// Port-added: the shipped config's eos precedes the 4,096-id semantic
    /// band, so the list starts with eos and covers the sorted band.
    #[test]
    fn port_added_shipped_candidate_ids_put_eos_first() {
        let c = cfg(248_046, 248_099, 252_194);
        assert_eq!(4097, c.candidates());
        let ids = candidate_ids(&c);
        assert_eq!(4097, ids.len());
        assert_eq!(CODEBOOK_SIZE, ids.len() - 1);
        assert_eq!(248_046, ids[0]);
        assert_eq!(248_099, ids[1]);
        assert_eq!(252_194, ids[4096]);
        for (i, &id) in ids[1..].iter().enumerate() {
            assert_eq!(248_099 + i as i32, id);
        }
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
    }

    /// Port-added: eos above the band lands in the last slot, the band alone
    /// fills the front.
    #[test]
    fn port_added_eos_after_the_band_lands_last() {
        let c = cfg(5003, 100, 100 + CODEBOOK_SIZE as i32 - 1);
        let ids = candidate_ids(&c);
        assert_eq!(4097, ids.len());
        assert_eq!(100, ids[0]);
        assert_eq!(4195, ids[4095]);
        assert_eq!(5003, ids[4096]);
        for (i, &id) in ids[..4096].iter().enumerate() {
            assert_eq!(100 + i as i32, id);
        }
    }

    /// Port-added: the first/last slots are written only on their eos side;
    /// the in-band config is refused by `Config::parse`, and its port keeps
    /// the zero-initialised tail.
    #[test]
    fn port_added_in_band_eos_is_refused_by_parse_and_leaves_zero_tail() {
        let text = r#"{"eos_token_id": 100, "pad_token_id": 2, "semantic_start_token_id": 10, "semantic_end_token_id": 4105,
 "audio_pad_token_id": 3, "text_config": {"hidden_size": 4096}, "audio_decoder_config": {}}"#;
        // Even before the shape checks, an eos inside the semantic band is BadConfig.
        assert!(matches!(
            Config::parse(text),
            Err(crate::config::Error::BadConfig) | Err(crate::config::Error::UnsupportedConfig)
        ));
        let c = cfg(100, 10, 4105);
        let ids = candidate_ids(&c);
        assert_eq!(4097, ids.len());
        assert_eq!(10, ids[0]);
        assert_eq!(4105, ids[4095]);
        assert_eq!(0, ids[4096]);
    }
}
