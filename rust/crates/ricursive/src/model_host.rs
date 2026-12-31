//! Ripple's Metal model host checks: a drafter's tap layers mapped to their
//! feature slots.
//!
//! Port of `zig/src/families/ricursive/model.zig` host subset (`setTaps`
//! validation `:119`–`:125`, `attentionSource` header `:201`–`:206`,
//! `glueSource` `:197`–`:199`). Metal pipelines, checkpoint buffers and device
//! uploads need Metal and are not part of this slice.

use crate::config::{Config, HEAD_DIM, MAX_LAYERS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapError {
    UnsupportedRicursiveTaps,
}

impl std::fmt::Display for TapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedRicursiveTaps")
    }
}

impl std::error::Error for TapError {}

/// Maps a drafter's tap layers to their feature indices: 1 to 16 taps, each a
/// layer of the model and each named at most once.
///
/// Upstream: `model.zig:119  pub fn setTaps` (`:120`–`:125`).
///
/// # Errors
/// [`TapError::UnsupportedRicursiveTaps`] for an empty set, more than 16 taps,
/// a layer past `c.layers`, or a repeated layer.
pub fn set_taps(c: &Config, layers: &[u32]) -> Result<[i8; MAX_LAYERS], TapError> {
    if layers.is_empty() || layers.len() > 16 {
        return Err(TapError::UnsupportedRicursiveTaps);
    }
    let mut at = [-1i8; MAX_LAYERS];
    for (i, &l) in layers.iter().enumerate() {
        if l as usize >= c.layers || at[l as usize] >= 0 {
            return Err(TapError::UnsupportedRicursiveTaps);
        }
        at[l as usize] = i as i8;
    }
    Ok(at)
}

/// The glue source with its head-size define, as `model.zig:197 glueSource`
/// formats it.
#[must_use]
pub fn glue_source(fmt: &str, body: &str) -> String {
    fmt.replacen("{d}", &HEAD_DIM.to_string(), 1)
        .replacen("{s}", body, 1)
}

/// The prompt attention source header for a geometry, as `model.zig:202
/// attentionSource` formats it (before the inlined `nax.h` body).
#[must_use]
pub fn attention_source(c: &Config, body: &str) -> String {
    let g = c.group();
    let scale = c.scale();
    format!(
        "#define DH {HEAD_DIM}\n#define NQ {}\n#define G {g}\n#define KVH {}\n#define SCALE {scale:e}f\n{body}",
        c.heads, c.kv_heads
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `model.zig:119` setTaps validation and source headers from
    /// `model.zig:197`/`:202`.
    #[test]
    fn port_added_set_taps_and_attention_header() {
        let c = crate::config::parse(crate::config::FIXTURE).unwrap();
        let at = set_taps(&c, &[0, 4, 8]).unwrap();
        assert_eq!(at[0], 0);
        assert_eq!(at[4], 1);
        assert_eq!(at[8], 2);
        assert_eq!(at[1], -1);
        assert_eq!(set_taps(&c, &[]), Err(TapError::UnsupportedRicursiveTaps));
        assert_eq!(
            set_taps(&c, &[0; 17]),
            Err(TapError::UnsupportedRicursiveTaps)
        );
        assert_eq!(
            set_taps(&c, &[0, 0]),
            Err(TapError::UnsupportedRicursiveTaps)
        );
        assert_eq!(
            set_taps(&c, &[c.layers as u32]),
            Err(TapError::UnsupportedRicursiveTaps)
        );
        assert_eq!(
            glue_source("#define RC_DH {d}\n{s}", "body"),
            "#define RC_DH 128\nbody"
        );
        let src = attention_source(&c, "kernel");
        assert!(src.starts_with("#define DH 128\n"));
        assert!(src.contains("#define NQ 80\n"));
        assert!(src.contains("#define G 10\n"));
        assert!(src.contains("#define KVH 8\n"));
        assert!(src.ends_with("\nkernel"));
    }
}
