//! Muse Spark's native-server host side: registry constants, the keyed row
//! draw, TP weight-share admission and refusal wording.
//!
//! Port of the host half of `zig/src/families/muse_spark/native.zig`
//! (`model_type`, `formats`, `default_context`, `max_segments`, `prompt_rows`,
//! `takes_drafter`, `prompt_cache_gib`, `Options`, `draft_prior`,
//! `first_copy_rows`, `ring`, `draw`, `snap_lookahead`, `warm_quiet`,
//! `tpRead`/`tpFrom`, `weightShare`/`share`, `explains_open`, `explain`). The
//! CUDA engine, lanes backend, plan-link TP session and prompt cache need a
//! device/live pair and are not part of this slice.

use tensorfold_fabric::tp::config::{Config as TpConfig, Error as TpConfigError};
use tensorfold_lanes::sampling::{choose, Sampling, SamplingError};

use crate::forward;

pub const MODEL_TYPE: &str = "muse_spark";
pub const FORMATS: [&str; 1] = ["exl3"];
pub const DEFAULT_CONTEXT: i64 = 131072;
pub const MAX_SEGMENTS: u32 = 1;
pub const PROMPT_ROWS: u32 = forward::DECODE_ROWS as u32;
/// `--drafter`: the DFlash2 pack (the server refuses it to families without this).
pub const TAKES_DRAFTER: bool = true;
/// The cache budget a rank when `--prompt-cache-gib` is not given.
pub const PROMPT_CACHE_GIB: f64 = 1.0;
/// `explain` words this family's open refusals too.
pub const EXPLAINS_OPEN: bool = true;

/// The server's settings: `lanes` (`--parallel`) the streams' cache slots,
/// `drafter` (`--drafter`) the DFlash2 pack.
///
/// Upstream: `native.zig:26  pub const Options`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub drafts: bool,
    pub segments: usize,
    pub slide: bool,
    pub lanes: u32,
    pub drafter: Option<String>,
}

impl Options {
    #[must_use]
    pub fn new(context: usize, drafts: bool) -> Options {
        Options {
            context,
            drafts,
            segments: 1,
            slide: false,
            lanes: 4,
            drafter: None,
        }
    }
}

/// DFlash2's acceptance by depth until a stream has its own: a prior from
/// RadixArk's reported acceptance lengths.
///
/// Upstream: `native.zig:45  const draft_prior`.
pub const DRAFT_PRIOR: [f64; 7] = [0.80, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78];
/// A lone stream's first copy window beside the drafter.
///
/// Upstream: `native.zig:46  const first_copy_rows`.
pub const FIRST_COPY_ROWS: u32 = 6;
/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
///
/// Upstream: `native.zig:49  const ring`.
pub const RING: usize = 1024;

/// No lookahead: a state after `at` tokens holds exactly the rows of those
/// tokens.
///
/// Upstream: `native.zig:390  pub const snap_lookahead`.
pub const SNAP_LOOKAHEAD: u32 = 0;
/// Warm passes (a reply re-read while the server is idle) wait this long for
/// other work first.
///
/// Upstream: `native.zig:397  pub const warm_quiet`.
pub const WARM_QUIET: u64 = 150 * 1_000_000;

/// Why the keyed row draw refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DrawError {
    NonfiniteLogits,
    Sampling(SamplingError),
}

impl std::fmt::Display for DrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DrawError::NonfiniteLogits => f.write_str("NonfiniteLogits"),
            DrawError::Sampling(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DrawError {}

/// The token for a row: the first maximum when greedy (or temperature 0),
/// else the keyed sampler over the top-k.
///
/// Upstream: `native.zig:351  pub fn draw`.
///
/// # Errors
/// [`DrawError::NonfiniteLogits`] when the row's maximum is not finite;
/// [`DrawError::Sampling`] from the shared sampler.
pub fn draw(
    row: &[f32],
    settings: Option<Sampling>,
    position: u64,
) -> Result<u32, DrawError> {
    let mut best = 0usize;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    if !row[best].is_finite() {
        return Err(DrawError::NonfiniteLogits);
    }
    let Some(sampling) = settings else {
        return Ok(best as u32);
    };
    if sampling.temperature <= 0.0 {
        return Ok(best as u32);
    }
    let k = if sampling.top_k == 0 {
        row.len()
    } else {
        row.len().min(sampling.top_k as usize)
    };
    let mut values = vec![0.0f64; k];
    let mut ids = vec![0u64; k];
    let mut filled = 0usize;
    for (id, &x32) in row.iter().enumerate() {
        let x = f64::from(x32);
        if k == row.len() {
            // the whole row in id order: the sampler cuts and orders it
            values[id] = x;
            ids[id] = id as u64;
            continue;
        }
        if filled == k && x <= values[k - 1] {
            continue;
        }
        let mut at = filled.min(k - 1);
        while at > 0 && x > values[at - 1] {
            values[at] = values[at - 1];
            ids[at] = ids[at - 1];
            at -= 1;
        }
        values[at] = x;
        ids[at] = id as u64;
        filled = (filled + 1).min(k);
    }
    choose(&values, &ids, position, sampling)
        .map(|id| id as u32)
        .map_err(DrawError::Sampling)
}

/// Why the TP weight share refuses (tp.config.Error or
/// MuseSparkRequiresTwoRanks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareError {
    BadSetting,
    MuseSparkRequiresTwoRanks,
}

impl std::fmt::Display for ShareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl ShareError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ShareError::BadSetting => "BadSetting",
            ShareError::MuseSparkRequiresTwoRanks => "MuseSparkRequiresTwoRanks",
        }
    }
}

impl std::error::Error for ShareError {}

/// The process's TF_TP_* through tp's own reader; None while TF_TP_WORLD is
/// unset or blank (tp's default is two).
///
/// Upstream: `native.zig:480  fn tpRead` (with `tpFrom` below for fake
/// environments).
///
/// # Errors
/// [`TpConfigError`] for a malformed setting.
pub fn tp_from<F: Fn(&str) -> Option<String>>(
    get: &F,
) -> Result<Option<TpConfig>, TpConfigError> {
    if get("TF_TP_WORLD").is_none() {
        return Ok(None);
    }
    TpConfig::parse(get).map(Some)
}

/// Admission bytes of a rank: the checkpoint over the two TP ranks (the
/// embedding stays in host memory).
///
/// Upstream: `native.zig:492  pub fn weightShare` (with `share` at line 497).
///
/// # Errors
/// [`ShareError::BadSetting`] for a malformed setting;
/// [`ShareError::MuseSparkRequiresTwoRanks`] for an unset, one-rank or
/// multi-rank world.
pub fn share(total: u64, read: Result<Option<TpConfig>, TpConfigError>) -> Result<u64, ShareError> {
    let Some(c) = (match read {
        Ok(c) => c,
        Err(TpConfigError::BadSetting) => return Err(ShareError::BadSetting),
    }) else {
        return Err(ShareError::MuseSparkRequiresTwoRanks);
    };
    if c.world != 2 {
        return Err(ShareError::MuseSparkRequiresTwoRanks);
    }
    Ok(total / u64::from(c.world))
}

/// The refusals' wording, by upstream error name; None leaves it to the server.
///
/// Upstream: `native.zig:505  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<&'static str> {
    match err {
        "PromptTooLong" => Some("the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"),
        "NoFreeSlot" => Some("every stream slot is busy: retry once another request ends"),
        "BadSetting" => Some("a TF_TP_* setting is malformed or out of range (TF_TP_WORLD, TF_TP_RANK below it, TF_TP_PORT): Muse Spark serves at TF_TP_WORLD=2"),
        "MuseSparkRequiresSm121" => Some("Muse Spark is served on GB10 (sm_121) only so far, and this GPU is another"),
        "MuseSparkRequiresTwoRanks" => Some("Muse Spark is served at two TP ranks only so far: TF_TP_WORLD=2 and TF_TP_RANK=0 here, `tf-muse follow` on rank 1"),
        "FollowerServes" => Some("TF_TP_RANK is not 0: rank 0 serves, the other ranks run `tf-muse follow`"),
        "MuseSparkTpPlatform" => Some("Muse Spark is served at two TP ranks, and tensor parallelism across ranks runs on Linux only: serve it from a Linux build"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tp_env(
        world: &'static str,
        rank: &'static str,
    ) -> impl Fn(&str) -> Option<String> {
        move |name| {
            if name == "TF_TP_WORLD" {
                Some(world.to_string())
            } else if name == "TF_TP_RANK" && !rank.is_empty() {
                Some(rank.to_string())
            } else {
                None
            }
        }
    }

    /// Upstream: `native.zig:544  test "a bad TF_TP_* refuses the weight share; one rank is refused by name"`.
    #[test]
    fn a_bad_tf_tp_refuses_the_weight_share_one_rank_is_refused_by_name() {
        let unset = |_: &str| None;
        assert_eq!(
            share(1000, tp_from(&unset)),
            Err(ShareError::MuseSparkRequiresTwoRanks)
        );
        assert_eq!(
            share(1000, tp_from(&tp_env("1", ""))),
            Err(ShareError::MuseSparkRequiresTwoRanks)
        );
        assert_eq!(
            share(1000, tp_from(&tp_env("4", "3"))),
            Err(ShareError::MuseSparkRequiresTwoRanks)
        );
        for (world, rank) in [
            ("two", ""),
            ("0", ""),
            ("65", ""),
            ("2", "2"),
            ("2", "-1"),
            ("2", "one"),
        ] {
            assert_eq!(
                share(1000, tp_from(&tp_env(world, rank))),
                Err(ShareError::BadSetting)
            );
        }
        assert_eq!(share(1000, tp_from(&tp_env("2", "1"))), Ok(500));
    }

    /// Upstream: `native.zig:559  test "Windows refuses Muse Spark's two ranks by name, before any TP session opens"`.
    #[test]
    fn windows_refuses_muse_sparks_two_ranks_by_name_before_any_tp_session_opens() {
        let why = explain("MuseSparkTpPlatform").unwrap();
        assert!(why.contains("runs on Linux only"));
    }

    /// Port-added: registry constants and the keyed row draw follow native.zig's host rules.
    #[test]
    fn port_added_registry_constants_and_draw() {
        assert_eq!(MODEL_TYPE, "muse_spark");
        assert_eq!(FORMATS, ["exl3"]);
        assert_eq!(DEFAULT_CONTEXT, 131072);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(PROMPT_ROWS, 128);
        const { assert!(TAKES_DRAFTER) };
        assert_eq!(PROMPT_CACHE_GIB, 1.0);
        assert_eq!(SNAP_LOOKAHEAD, 0);
        assert_eq!(WARM_QUIET, 150_000_000);
        assert_eq!(FIRST_COPY_ROWS, 6);
        assert_eq!(RING, 1024);
        assert_eq!(DRAFT_PRIOR.len(), 7);
        let o = Options::new(4096, true);
        assert_eq!(o.context, 4096);
        assert!(o.drafts);
        assert_eq!(o.segments, 1);
        assert_eq!(o.lanes, 4);
        assert!(o.drafter.is_none());

        let row = [0.25f32, 1.5, 0.5];
        assert_eq!(draw(&row, None, 0), Ok(1));
        let greedy = Sampling {
            seed: 7,
            temperature: 0.0,
            ..Sampling::default()
        };
        assert_eq!(draw(&row, Some(greedy), 99), Ok(1));
        let bad = [f32::NAN, 1.0];
        assert_eq!(draw(&bad, None, 0), Err(DrawError::NonfiniteLogits));
        assert_eq!(explain("OutOfMemory"), None);
        for name in [
            "PromptTooLong",
            "NoFreeSlot",
            "BadSetting",
            "MuseSparkRequiresSm121",
            "MuseSparkRequiresTwoRanks",
            "FollowerServes",
            "MuseSparkTpPlatform",
        ] {
            assert!(explain(name).is_some());
        }
    }
}
