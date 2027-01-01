//! Remaining host-only DeepSeek V4.1 startup readers and planning seams.
//!
//! Mirrors the previously unported host walks of
//! `zig/src/families/deepseek_v41/env_startup_test.zig`:
//! - `:213` "default-on graphs and lookup, nucleus and layer values are
//!   unchanged" (`nucleusEnv`, `layersEnv`, plus the already ported graph and
//!   lookup seams in [`crate::env_startup_host`]);
//! - `:260` "context, slots, pool and layers read blank as unset and refuse
//!   bad text by name" (`cuda_model.zig:60` `layersEnv`, `:68` `contextEnv`;
//!   `slots.zig:15` `countFromEnv`; `cuda_kv.zig:38` `optionsFromEnv`).
//!
//! Upstream reads the process environment; every seam here takes an explicit
//! getter (the [`crate::env_startup_host::Get`] alias) so tests never mutate
//! process globals and stay parallel-safe.
//!
//! Labelled adaptations:
//! - `slots.zig countFromEnv` returns `u32` through the shared registry rule;
//!   `cuda_model.zig contextEnv` reads the u64 registry value and converts
//!   after the rule's `i64::MAX` bound (the core reader has no signed
//!   integer decode) instead of Zig's `?i64` read.
//! - `layersEnv` allocates `lo..=hi` as an owned `Vec<u32>` (the allocator
//!   parameter is dropped); the shared registry guarantees `lo <= hi`.
//! - `cuda_kv.zig optionsFromEnv`'s rounding is checked and maps overflow to
//!   `InvalidEnvironment` (Zig integer overflow would trap); valid registry
//!   values produce the same tokens/split/capacity/union_cap.
//! - Device `Model.open`/`Served.fromEnv`, session options (owned by the
//!   concurrent `session_options` slice), flag readers and the engram/session
//!   CUDA readers stay excluded runtime/process gaps.

use tensorfold_core::environment_read;

use crate::env_startup_host::Get;
use crate::sampling::NUCLEUS_COUNT;

/// Refusals shared by the startup readers (upstream's `error.InvalidEnvironment`
/// and `cuda_kv.zig optionsFromEnv`'s `error.SplitNeedsTp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    SplitNeedsTp,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::SplitNeedsTp => "SplitNeedsTp",
        })
    }
}

impl std::error::Error for Error {}

/// `sampling_pipe.zig:120  pub fn nucleusEnv` over an injected environment:
/// candidates a nucleus row asks for, default [`NUCLEUS_COUNT`] (512), 0 off.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for malformed or out-of-range text.
pub fn nucleus_from_get(get: &Get<'_>) -> Result<u32, Error> {
    let raw = get("TF_DSV41_NUCLEUS");
    environment_read::value::<u32>("TF_DSV41_NUCLEUS", raw.as_deref(), NUCLEUS_COUNT)
        .map_err(|_| Error::InvalidEnvironment)
}

/// `cuda_model.zig:60  pub fn layersEnv`: `TF_DSV41_LAYERS=<lo>-<hi>`
/// selects the inclusive backbone layer prefix; unset/blank is none.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for any text the registry range rule refuses.
pub fn layers_from_get(get: &Get<'_>) -> Result<Option<Vec<u32>>, Error> {
    let raw = get("TF_DSV41_LAYERS");
    let range = environment_read::range("TF_DSV41_LAYERS", raw.as_deref())
        .map_err(|_| Error::InvalidEnvironment)?;
    let Some([lo, hi]) = range else {
        return Ok(None);
    };
    Ok(Some((lo..=hi).collect()))
}

/// `cuda_model.zig:68  pub fn contextEnv`: `TF_DSV41_CONTEXT` slot positions;
/// unset/blank is `None` (the block default 4,096).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for malformed or out-of-range text.
pub fn context_from_get(get: &Get<'_>) -> Result<Option<i64>, Error> {
    let raw = get("TF_DSV41_CONTEXT");
    environment_read::value::<Option<u64>>("TF_DSV41_CONTEXT", raw.as_deref(), None)
        .map(|v| v.map(|n| n as i64))
        .map_err(|_| Error::InvalidEnvironment)
}

/// `slots.zig:15  pub fn countFromEnv`: live slots `TF_DSV41_SLOTS`, default 1.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for malformed, zero, or >16 text.
pub fn slots_from_get(get: &Get<'_>) -> Result<u32, Error> {
    let raw = get("TF_DSV41_SLOTS");
    environment_read::value::<u32>("TF_DSV41_SLOTS", raw.as_deref(), 1)
        .map_err(|_| Error::InvalidEnvironment)
}

/// Pool options returned by `cuda_kv.zig:38  optionsFromEnv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvOptions {
    pub tokens: u64,
    pub split: bool,
    pub capacity: u64,
    pub union_cap: u64,
}

/// `cuda_kv.zig:38  pub fn optionsFromEnv` over an injected environment:
/// `TF_DSV41_POOL_TOKENS` selects the pool (rounded up to whole pages of
/// every residue), split requires TP world >= 2, union capacity defaults to
/// 128 MiB.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for malformed text or rounding overflow,
/// [`Error::SplitNeedsTp`] for split without TP.
pub fn kv_options_from_get(
    get: &Get<'_>,
    capacity: u64,
    world: u32,
) -> Result<Option<KvOptions>, Error> {
    let tokens = environment_read::value::<Option<u64>>(
        "TF_DSV41_POOL_TOKENS",
        get("TF_DSV41_POOL_TOKENS").as_deref(),
        None,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    let Some(tokens) = tokens else {
        return Ok(None);
    };
    let split = environment_read::value::<bool>(
        "TF_DSV41_KV_SPLIT",
        get("TF_DSV41_KV_SPLIT").as_deref(),
        false,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    if split && world < 2 {
        return Err(Error::SplitNeedsTp);
    }
    let mib = environment_read::value::<u64>(
        "TF_DSV41_KV_SPLIT_UNION_MIB",
        get("TF_DSV41_KV_SPLIT_UNION_MIB").as_deref(),
        128,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    let unit = 256u64
        .checked_mul(u64::from(world))
        .ok_or(Error::InvalidEnvironment)?;
    if unit == 0 {
        return Err(Error::InvalidEnvironment);
    }
    let rounded = tokens
        .checked_add(unit - 1)
        .ok_or(Error::InvalidEnvironment)?
        / unit
        * unit;
    Ok(Some(KvOptions {
        tokens: rounded,
        split,
        capacity,
        union_cap: mib << 20,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env_startup_host::{graph_settings_from_get, lookup_settings_from_get};

    fn map(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'static {
        let owned: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| {
            owned
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    fn empty(_: &str) -> Option<String> {
        None
    }

    /// Mirrors `env_startup_test.zig:213` ("default-on graphs and lookup,
    /// nucleus and layer values are unchanged"): graph on/off defaults,
    /// lookup/copy-drafter coupling and refusals, blank lookup off words,
    /// nucleus default/0, layers range, and the closing blank GRAPHS/
    /// LOOKUP_PLAN + `LOOKUP=yes` defaults.
    #[test]
    fn default_on_graphs_and_lookup_nucleus_and_layer_values_are_unchanged() {
        assert!(graph_settings_from_get(&empty, true).unwrap().on);
        assert!(!graph_settings_from_get(&empty, false).unwrap().on);
        let s = lookup_settings_from_get(&empty).unwrap();
        assert!(s.lookup && !s.plan && !s.copy_drafter);
        let g = map(&[
            ("TF_DSV41_COPY_DRAFTER", "1"),
            ("TF_DSV41_LOOKUP_PLAN", "0"),
        ]);
        let s = lookup_settings_from_get(&g).unwrap();
        assert!(s.copy_drafter && s.plan);
        for raw in ["0", "false", "off", "no", "", " \t"] {
            let g = map(&[("TF_DSV41_COPY_DRAFTER", "1"), ("TF_DSV41_LOOKUP", raw)]);
            assert!(
                lookup_settings_from_get(&g).is_err(),
                "copy_drafter=1 lookup={raw:?}"
            );
        }
        let g = map(&[("TF_DSV41_COPY_DRAFTER", " ")]);
        let s = lookup_settings_from_get(&g).unwrap();
        assert!(!s.copy_drafter && !s.plan);
        let g = map(&[("TF_DSV41_COPY_DRAFTER", "true")]);
        assert!(lookup_settings_from_get(&g).is_err());

        assert_eq!(nucleus_from_get(&empty), Ok(512));
        assert_eq!(layers_from_get(&empty), Ok(None));
        let g = map(&[("TF_DSV41_LAYERS", "2-4")]);
        assert_eq!(layers_from_get(&g), Ok(Some(vec![2, 3, 4])));
        let g = map(&[("TF_DSV41_NUCLEUS", "0")]);
        assert_eq!(nucleus_from_get(&g), Ok(0));
        let g = map(&[("TF_DSV41_GRAPHS", "0")]);
        assert!(!graph_settings_from_get(&g, true).unwrap().on);
        for raw in ["false", "OFF", "no", "", " \t"] {
            let g = map(&[("TF_DSV41_LOOKUP", raw)]);
            assert!(
                !lookup_settings_from_get(&g).unwrap().lookup,
                "lookup={raw:?}"
            );
        }
        let g = map(&[
            ("TF_DSV41_GRAPHS", ""),
            ("TF_DSV41_LOOKUP_PLAN", ""),
            ("TF_DSV41_LOOKUP", "yes"),
        ]);
        assert!(graph_settings_from_get(&g, true).unwrap().on);
        let s = lookup_settings_from_get(&g).unwrap();
        assert!(s.lookup && !s.plan);
    }

    /// Mirrors `env_startup_test.zig:260` ("context, slots, pool and layers
    /// read blank as unset and refuse bad text by name"): all four blank rows
    /// keep unset/defaults, then `CONTEXT=0`, `SLOTS=17`, `POOL_TOKENS=1x`
    /// and `LAYERS=3` each refuse with `InvalidEnvironment`.
    #[test]
    fn context_slots_pool_and_layers_read_blank_as_unset_and_refuse_bad_text_by_name() {
        let blanks = map(&[
            ("TF_DSV41_CONTEXT", ""),
            ("TF_DSV41_SLOTS", ""),
            ("TF_DSV41_POOL_TOKENS", ""),
            ("TF_DSV41_LAYERS", ""),
        ]);
        assert_eq!(context_from_get(&blanks), Ok(None));
        assert_eq!(slots_from_get(&blanks), Ok(1));
        assert_eq!(kv_options_from_get(&blanks, 4096, 2), Ok(None));
        assert_eq!(layers_from_get(&blanks), Ok(None));
        let bad = map(&[
            ("TF_DSV41_CONTEXT", "0"),
            ("TF_DSV41_SLOTS", "17"),
            ("TF_DSV41_POOL_TOKENS", "1x"),
            ("TF_DSV41_LAYERS", "3"),
        ]);
        assert_eq!(context_from_get(&bad), Err(Error::InvalidEnvironment));
        assert_eq!(slots_from_get(&bad), Err(Error::InvalidEnvironment));
        assert_eq!(
            kv_options_from_get(&bad, 4096, 2),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(layers_from_get(&bad), Err(Error::InvalidEnvironment));
    }

    /// Port-added: valid pool options round to `256 * world`, carry split and
    /// union capacity, and refuse split without TP (`cuda_kv.zig:38-46`).
    #[test]
    fn port_added_pool_options_round_tokens_split_and_union_capacity() {
        let g = map(&[
            ("TF_DSV41_POOL_TOKENS", "513"),
            ("TF_DSV41_KV_SPLIT", "1"),
            ("TF_DSV41_KV_SPLIT_UNION_MIB", "64"),
        ]);
        assert_eq!(
            kv_options_from_get(&g, 4096, 2),
            Ok(Some(KvOptions {
                tokens: 1024,
                split: true,
                capacity: 4096,
                union_cap: 64 << 20,
            }))
        );
        assert_eq!(kv_options_from_get(&g, 4096, 1), Err(Error::SplitNeedsTp));
        let bad_split = map(&[
            ("TF_DSV41_POOL_TOKENS", "512"),
            ("TF_DSV41_KV_SPLIT", "bad"),
        ]);
        assert_eq!(
            kv_options_from_get(&bad_split, 4096, 2),
            Err(Error::InvalidEnvironment)
        );
    }
}
