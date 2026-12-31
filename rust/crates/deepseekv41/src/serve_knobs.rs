//! The served engine knobs the engine reads under their shared names; every
//! rank reads the same environment.
//!
//! Port of `zig/src/families/deepseek_v41/serve_knobs.zig` (202 lines). The
//! environment is injectable (a `get` closure) so tests need no process
//! environment; `env` reads the process environment for the production path.

use tensorfold_core::environment_read as environment;

use crate::knob_types::PfDense;
use crate::longpf;

/// Reads one setting; null when unset or empty (the environment in `get`, a
/// fixture in tests).
pub type Get<'a> = dyn Fn(&str) -> Option<String> + 'a;

/// Why a knob is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTable,
    InvalidEnvironment,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTable => "BadTable",
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::environment::Error> for Error {
    fn from(_: tensorfold_core::environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

impl From<crate::knob_types::Error> for Error {
    fn from(e: crate::knob_types::Error) -> Self {
        match e {
            crate::knob_types::Error::BadTable => Error::BadTable,
            crate::knob_types::Error::InvalidEnvironment => Error::InvalidEnvironment,
        }
    }
}

fn raw(get: &Get<'_>, name: &str) -> Option<String> {
    get(name)
}

fn bool_value(get: &Get<'_>, name: &str, default: bool) -> Result<bool, Error> {
    let v = raw(get, name);
    Ok(environment::value::<bool>(name, v.as_deref(), default)?)
}

fn u64_value(get: &Get<'_>, name: &str, default: u64) -> Result<u64, Error> {
    let v = raw(get, name);
    Ok(environment::value::<u64>(name, v.as_deref(), default)?)
}

/// TF_DSV41_PF_DENSE (off | fused; 0 / no / false = off): the fused path's
/// settings, null when off.
///
/// Upstream: `serve_knobs.zig:15  pub fn pfDense`.
///
/// # Errors
/// A malformed switch, override pair, tuning table or unreadable table file.
pub fn pf_dense(get: &Get<'_>) -> Result<Option<PfDense>, Error> {
    if !bool_value(get, "TF_DSV41_PF_DENSE", false)? {
        return Ok(None);
    }
    let override_cfg = match raw(get, "TF_DSV41_PF_DENSE_CFG") {
        Some(text) => Some(PfDense::parse_override(&text)?),
        None => None,
    };
    let mut entries = Vec::new();
    let table_raw = raw(get, "TF_DSV41_PF_DENSE_TABLE");
    if let Some(path) = environment::path("TF_DSV41_PF_DENSE_TABLE", table_raw.as_deref())? {
        let bytes = std::fs::read_to_string(path).map_err(|_| Error::Io)?;
        entries = PfDense::parse_table(&bytes)?;
    }
    Ok(Some(PfDense {
        entries,
        override_cfg,
    }))
}

/// pf4k.TARGET: the only prefill segment above 2,048 rows.
pub const PF4K_ROWS: u32 = 4096;

/// TF_DSV41_PF_4K ("0" or "1"): 4,096-row prefill segments, refused without
/// TF_DSV41_PF_4K_MEMORY_OK=1.
///
/// Upstream: `serve_knobs.zig:40  pub fn pf4k`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] when PF_4K is on without MEMORY_OK.
pub fn pf4k(get: &Get<'_>) -> Result<bool, Error> {
    if !bool_value(get, "TF_DSV41_PF_4K", false)? {
        return Ok(false);
    }
    if !bool_value(get, "TF_DSV41_PF_4K_MEMORY_OK", false)? {
        return Err(Error::InvalidEnvironment);
    }
    Ok(true)
}

/// A prompt segment's rows: min(TF_DSV41_PREFILL_CHUNK, _ROWS) on the 16-row
/// grid, 32-2,048; 4,096 under PF_4K.
///
/// Upstream: `serve_knobs.zig:50  pub fn prefillRows`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for an out-of-grid row count or PF_4K
/// without MEMORY_OK.
pub fn prefill_rows(get: &Get<'_>) -> Result<Option<u32>, Error> {
    let big = pf4k(get)?;
    let mut rows: Option<u32> = None;
    for name in ["TF_DSV41_PREFILL_CHUNK", "TF_DSV41_PREFILL_ROWS"] {
        let v_raw = raw(get, name);
        let Some(v) = environment::value::<Option<u64>>(name, v_raw.as_deref(), None)? else {
            continue;
        };
        if (big && v != u64::from(PF4K_ROWS))
            || v < 32
            || (v > 2048 && !big)
            || v % 16 != 0
        {
            return Err(Error::InvalidEnvironment);
        }
        rows = Some(match rows {
            Some(r) => r.min(v as u32),
            None => v as u32,
        });
    }
    Ok(if big { Some(PF4K_ROWS) } else { rows })
}

/// TF_DSV41_PF_OVERLAP (unset / 0 / 1: off): a prefill segment's two exchanges
/// a layer in this many row pieces (2-8).
///
/// Upstream: `serve_knobs.zig:67  pub fn pfOverlap`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn pf_overlap(get: &Get<'_>) -> Result<i64, Error> {
    let v = u64_value(get, "TF_DSV41_PF_OVERLAP", 0)?;
    Ok(if v < 2 { 0 } else { v as i64 })
}

/// TF_DSV41_MHC_SITE_ROWS (unset / 0 off, else 256-4,096, a multiple of 16): a
/// prefill boundary site's rows a piece.
///
/// Upstream: `serve_knobs.zig:73  pub fn mhcSiteRows`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn mhc_site_rows(get: &Get<'_>) -> Result<i64, Error> {
    Ok(u64_value(get, "TF_DSV41_MHC_SITE_ROWS", 0)? as i64)
}

/// TF_DSV41_GM_GU2 (0 / 1, with TF_DSV41_GM_V2=1): a 4,096-row segment's
/// routed gate / up at x3gm's 128-member tile.
///
/// Upstream: `serve_knobs.zig:79  pub fn gmGu2`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn gm_gu2(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_GM_GU2", false)
}

/// TF_DSV41_PF_OVERLAP_SITE (0 / 1, with PF_OVERLAP >= 2): every exchange
/// piece forked, the next site in pieces.
///
/// Upstream: `serve_knobs.zig:85  pub fn pfOverlapSite`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn pf_overlap_site(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_PF_OVERLAP_SITE", false)
}

/// TF_DSV41_PF_TBO (0 / 1, default 0): CED encoder segments two at a time on
/// two streams.
///
/// Upstream: `serve_knobs.zig:91  pub fn pfTbo`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn pf_tbo(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_PF_TBO", false)
}

/// TF_DSV41_PF_TBO_GM_SMS (under TF_DSV41_PF_TBO): the SMs x3gm's persistent
/// grid covers at most, 8-48; 0: every SM.
pub const TBO_GM_SMS: u32 = 0;

/// Upstream: `serve_knobs.zig:96  pub fn pfTboGmSms`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn pf_tbo_gm_sms(get: &Get<'_>) -> Result<u32, Error> {
    let v = raw(get, "TF_DSV41_PF_TBO_GM_SMS");
    Ok(environment::value::<u32>(
        "TF_DSV41_PF_TBO_GM_SMS",
        v.as_deref(),
        TBO_GM_SMS,
    )?)
}

/// TF_DSV41_STREAM_RB (unset / 0 off, 1, 2 or 4): the stream top-k's twin: 1
/// `_stream_pf`, 2 / 4 `_stream_rb<N>`.
///
/// Upstream: `serve_knobs.zig:101  pub fn streamRb`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn stream_rb(get: &Get<'_>) -> Result<i64, Error> {
    Ok(u64_value(get, "TF_DSV41_STREAM_RB", 0)? as i64)
}

/// TF_DSV41_INDEX_BOUND (0 by default): decode windows' dense index scores as
/// `_scores_b`.
///
/// Upstream: `serve_knobs.zig:106  pub fn indexBound`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn index_bound(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_INDEX_BOUND", false)
}

/// TF_DSV41_PREFETCH_AHEAD (0 by default): the next prompt segment's Engram
/// reads before this one runs.
///
/// Upstream: `serve_knobs.zig:111  pub fn prefetchAhead`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn prefetch_ahead(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_PREFETCH_AHEAD", false)
}

/// TF_DSV41_KV_NORM_STORE=1: KV-only RMS + SWA RoPE/FP8 store, default off.
///
/// Upstream: `serve_knobs.zig:116  pub fn kvNormStore`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn kv_norm_store(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_KV_NORM_STORE", false)
}

/// TF_DSV41_FLOAT_LINEAR=1: a projection a pack keeps as a float matrix alone
/// is planned and run as one; default off.
///
/// Upstream: `serve_knobs.zig:121  pub fn floatLinear`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn float_linear(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_FLOAT_LINEAR", false)
}

/// TF_DSV41_ROUTER_GROUP_ROT=1: histogram grouping + input rotation, default
/// off.
///
/// Upstream: `serve_knobs.zig:126  pub fn routerGroupRot`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn router_group_rot(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_ROUTER_GROUP_ROT", false)
}

/// TF_DSV41_X3LD_EPI (unset / 0 off, 1 on, else refused): the decode MoE's
/// expert epilogues in x3ld's tail.
///
/// Upstream: `serve_knobs.zig:131  pub fn x3ldEpi`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn x3ld_epi(get: &Get<'_>) -> Result<bool, Error> {
    bool_value(get, "TF_DSV41_X3LD_EPI", false)
}

/// The decode R1 set (ATTN_SPLIT=4 and seven switches at 1), or TF_DSV41_R1
/// (wins): R1 runs whole or not at all.
///
/// Upstream: `serve_knobs.zig:136  pub fn r1`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn r1(get: &Get<'_>) -> Result<bool, Error> {
    if let Some(v) = raw(get, "TF_DSV41_R1") {
        return Ok(environment::value::<bool>(
            "TF_DSV41_R1",
            Some(&v),
            false,
        )?);
    }
    let names = [
        "TF_DSV41_ATTN_SPLIT",
        "TF_DSV41_ATTN_ROPE",
        "TF_DSV41_MHC_TAIL",
        "TF_DSV41_MHC_DEFER",
        "TF_DSV41_MOE_BF16",
        "TF_DSV41_PRUNE_KIT",
        "TF_DSV41_RG_PRUNE",
        "TF_DSV41_RMS_FOLD",
    ];
    let mut set = 0usize;
    let mut served = 0usize;
    for (i, n) in names.iter().enumerate() {
        if let Some(raw) = get(n) {
            set += 1;
            if raw.trim_matches(' ') == if i == 0 { "4" } else { "1" } {
                served += 1;
            }
        }
    }
    if served == names.len() {
        return Ok(true);
    }
    let _ = set;
    Ok(false)
}

/// TF_DSV41_MHC_PFDEC: unset / 0 off, else the fewest rows (1-64) a window's
/// mixing mHC sites take mhc_pf at.
///
/// Upstream: `serve_knobs.zig:156  pub fn mhcPfRows`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn mhc_pf_rows(get: &Get<'_>) -> Result<i64, Error> {
    Ok(u64_value(get, "TF_DSV41_MHC_PFDEC", 0)? as i64)
}

/// TF_DSV41_INDEX_BUDGET_MIB (1-4,096): the indexer's scores and sort keys a
/// launch; prefill row blocks follow it.
///
/// Upstream: `serve_knobs.zig:162  pub fn indexBudget`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn index_budget(get: &Get<'_>) -> Result<Option<i64>, Error> {
    let v_raw = raw(get, "TF_DSV41_INDEX_BUDGET_MIB");
    let Some(v) = environment::value::<Option<u64>>(
        "TF_DSV41_INDEX_BUDGET_MIB",
        v_raw.as_deref(),
        None,
    )? else {
        return Ok(None);
    };
    Ok(Some((v as i64) << 20))
}

/// block_prefill's stream threshold (TF_DSV41_INDEX_STREAM_MIN, 4,096 visible
/// keys): the emitter's constant.
pub const STREAM_MIN: i64 = 4096;

/// The long-prompt stream top-k's scratch the buffer plan holds for `limit`
/// positions and `rows`-row segments.
///
/// Upstream: `serve_knobs.zig:170  pub fn streamScratch`.
#[must_use]
pub fn stream_scratch(cfg: &crate::config::Config, limit: i64, rows: i64) -> u64 {
    use crate::config::Mode;
    let k = i64::from(cfg.index_topk);
    if rows <= 16 || !k.is_positive() || k.count_ones() != 1 {
        return 0;
    }
    let mut most: i64 = 0;
    for i in 0..cfg.layers {
        let l = i;
        if cfg.mode(l) != Mode::Full || !cfg.is_index_source(l) || cfg.is_candidate_source(l) {
            continue;
        }
        let ratio = i64::from(cfg.compress_ratio(l));
        if ratio <= 0 {
            continue;
        }
        let keys = limit.div_euclid(ratio);
        if keys < STREAM_MIN {
            continue;
        }
        let scratch = longpf::plan(rows, keys, k)
            * longpf::splits(keys)
            * 2
            * k
            * 8;
        most = most.max(scratch);
    }
    most as u64
}

/// TF_DSV41_PREFILL: the prompt's prefill mode (full | replay); unset is
/// `full`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    Full,
    Replay,
}

/// Upstream: `serve_knobs.zig:182  pub fn prefillMode`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn prefill_mode(get: &Get<'_>) -> Result<PrefillMode, Error> {
    let v_raw = raw(get, "TF_DSV41_PREFILL");
    match environment::value::<u64>("TF_DSV41_PREFILL", v_raw.as_deref(), 0)? {
        0 => Ok(PrefillMode::Full),
        1 => Ok(PrefillMode::Replay),
        _ => Err(Error::InvalidEnvironment),
    }
}

/// Where a served prompt's last token runs (TF_DSV41_PROMPT_TAIL): `verify`
/// as a decode row (default), or `prefill`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptTail {
    Verify,
    Prefill,
}

/// Upstream: `serve_knobs.zig:187  pub fn promptTail`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn prompt_tail(get: &Get<'_>) -> Result<PromptTail, Error> {
    let v_raw = raw(get, "TF_DSV41_PROMPT_TAIL");
    match environment::value::<u64>("TF_DSV41_PROMPT_TAIL", v_raw.as_deref(), 0)? {
        0 => Ok(PromptTail::Verify),
        1 => Ok(PromptTail::Prefill),
        _ => Err(Error::InvalidEnvironment),
    }
}

/// A prompt of `n` rows in `tail`'s shape: the rows through the prefill, then
/// the rows of one decode window.
///
/// Upstream: `serve_knobs.zig:194  pub fn promptSplit`.
#[must_use]
pub fn prompt_split(n: usize, tail: PromptTail) -> (usize, usize) {
    match tail {
        PromptTail::Prefill => (n, 0),
        PromptTail::Verify => (n.saturating_sub(1), n.min(1)),
    }
}

/// The process environment as a `get`, blank trimmed to null (the engine's
/// own `env` helper).
///
/// Upstream: `serve_knobs.zig:197  pub fn env`.
#[must_use]
pub fn env(name: &str) -> Option<String> {
    let v = std::env::var(name).ok()?;
    if v.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
        None
    } else {
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    /// Mirrors `serve_knobs_test.zig:25 test "router grouping/rotation fusion
    /// is explicitly opt-in"`.
    #[test]
    fn router_grouping_rotation_fusion_is_explicitly_opt_in() {
        assert!(!router_group_rot(&table(&[])).expect("unset"));
        for value in ["0", "", " "] {
            assert!(
                !router_group_rot(&table(&[("TF_DSV41_ROUTER_GROUP_ROT", value)]))
                    .expect("off")
            );
        }
        for value in ["false", "yes", "2"] {
            assert_eq!(
                router_group_rot(&table(&[("TF_DSV41_ROUTER_GROUP_ROT", value)])),
                Err(Error::InvalidEnvironment),
                "{value}"
            );
        }
        assert!(router_group_rot(&table(&[("TF_DSV41_ROUTER_GROUP_ROT", " 1 ")])).expect("on"));
    }

    /// Mirrors `serve_knobs_test.zig:40 test "pfdense.pick: the override, the
    /// table (its small config at few rows), the heuristic; stages must
    /// divide K"`.
    #[test]
    fn pfdense_pick_prefers_override_then_table_then_the_heuristic() {
        let entries = PfDense::parse_table(
            r#"{"4096,1024": {"cfg": 1, "group": 4, "small": 3, "small_rows": 512}, "1024, 7168": {"cfg": 7}}"#,
        )
        .expect("table");
        let p = PfDense {
            entries,
            override_cfg: None,
        };
        assert_eq!(p.pick(4096, 1024, 10, 2048), [1, 4]);
        assert_eq!(p.pick(4096, 1024, 10, 512), [3, 4]);
        assert_eq!(p.pick(1024, 7168, 8, 2048), [7, 8]);
        // not in the table: pfdense.heuristic on 48 SMs (BM 128 at 512 CTAs;
        // BM 64 when 128's last wave is a third empty)
        assert_eq!(p.pick(4096, 4096, 10, 2048), [0, 8]);
        assert_eq!(PfDense::default().pick(4096, 1024, 10, 2048), [3, 8]);
        let o = PfDense {
            entries: p.entries.clone(),
            override_cfg: Some([5, 2]),
        };
        assert_eq!(o.pick(4096, 1024, 10, 2048), [5, 2]);
        assert_eq!(
            PfDense::parse_table(r#"{"4096": {"cfg": 1}}"#),
            Err(crate::knob_types::Error::BadTable)
        );
        assert_eq!(
            PfDense::parse_table(r#"{"4096,128": {"group": 1}}"#),
            Err(crate::knob_types::Error::BadTable)
        );
        assert!(PfDense::eligible(4096, 1024, 16, false));
        assert!(!PfDense::eligible(4096, 1024, 16, true));
        assert!(!PfDense::eligible(4096, 1024, 6, false));
        assert!(!PfDense::eligible(4160, 1024, 8, false));
    }

    /// Mirrors `serve_knobs_test.zig:65 test "serve knob readers: PF_DENSE
    /// modes, prefill rows, prefetch ahead, prefill mode"`.
    #[test]
    fn serve_knob_readers_default_and_refuse() {
        assert_eq!(pf_dense(&table(&[])), Ok(None));
        assert_eq!(prefill_rows(&table(&[])), Ok(None));
        assert_eq!(prefetch_ahead(&table(&[])), Ok(false));
        assert_eq!(prefill_mode(&table(&[])), Ok(PrefillMode::Full));
        let pairs = [
            ("TF_DSV41_PF_DENSE", "off"),
            ("TF_DSV41_PREFILL_CHUNK", "2048"),
            ("TF_DSV41_PREFILL_ROWS", "1024"),
            ("TF_DSV41_PREFETCH_AHEAD", "1"),
            ("TF_DSV41_PREFILL", "replay"),
        ];
        assert_eq!(pf_dense(&table(&pairs)), Ok(None));
        assert_eq!(prefill_rows(&table(&pairs)), Ok(Some(1024)));
        assert_eq!(prefetch_ahead(&table(&pairs)), Ok(true));
        assert_eq!(prefill_mode(&table(&pairs)), Ok(PrefillMode::Replay));
        let fused = [
            ("TF_DSV41_PF_DENSE", "fused"),
            ("TF_DSV41_PF_DENSE_CFG", "3,16"),
        ];
        let p = pf_dense(&table(&fused)).expect("fused").expect("some");
        assert_eq!(p.override_cfg, Some([3, 16]));
        assert_eq!(
            pf_dense(&table(&[("TF_DSV41_PF_DENSE", "tiles")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            prefill_rows(&table(&[("TF_DSV41_PREFILL_ROWS", "1000")])),
            Err(Error::InvalidEnvironment)
        );
        // the served table file through the reader
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-pfdense-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("pfdense-table.json");
        std::fs::write(&path, r#"{"4096,1024": {"cfg": 2, "group": 8}}"#).expect("write table");
        let file_pairs = [
            ("TF_DSV41_PF_DENSE", "fused"),
            ("TF_DSV41_PF_DENSE_TABLE", path.to_str().expect("utf8 path")),
        ];
        let t = pf_dense(&table(&file_pairs)).expect("fused").expect("some");
        assert_eq!(t.pick(4096, 1024, 10, 2048), [2, 8]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `serve_knobs_test.zig:117 test "TF_DSV41_PROMPT_TAIL:
    /// Python's server splits a prompt at its last token, Forward.prompt does
    /// not"`.
    #[test]
    fn prompt_tail_splits_at_the_last_token_only_in_verify_mode() {
        assert_eq!(prompt_tail(&table(&[])), Ok(PromptTail::Verify));
        assert_eq!(
            prompt_tail(&table(&[("TF_DSV41_PROMPT_TAIL", "prefill")])),
            Ok(PromptTail::Prefill)
        );
        assert_eq!(
            prompt_tail(&table(&[("TF_DSV41_PROMPT_TAIL", "decode")])),
            Err(Error::InvalidEnvironment)
        );
        // pieces prefill [0, n - 1), the finals make prompt[-1] the pending
        // row (a 1-token prompt: no piece)
        for n in [1usize, 2, 45, 2048, 2049, 4097] {
            let (prefill, window) = prompt_split(n, PromptTail::Verify);
            assert_eq!(prefill, n - 1);
            assert_eq!(window, 1);
            let (prefill, window) = prompt_split(n, PromptTail::Prefill);
            assert_eq!(prefill, n);
            assert_eq!(window, 0);
        }
    }

    /// Mirrors the pure assertions of `serve_knobs_test.zig:220 test "the
    /// stream top-k's resident scratch for the boot check: none under the
    /// threshold, stream_topk.BUDGET at 1M"` (the emitter comparison needs
    /// the CUDA prefill emitter).
    #[test]
    fn stream_scratch_is_zero_under_the_threshold_and_budgeted_at_one_million() {
        let cfg = crate::config::Config::default();
        assert_eq!(stream_scratch(&cfg, 4096, 2048), 0);
        assert_eq!(stream_scratch(&cfg, 1 << 20, 2048), u64::from(256u32 << 20));
        assert_eq!(stream_scratch(&cfg, 1 << 20, 512), u64::from(128u32 << 20));
    }

    /// Mirrors `serve_knobs_test.zig:251 test "KV producer norm/store fusion is
    /// separately opt-in"`.
    #[test]
    fn kv_norm_store_is_separately_opt_in() {
        assert!(!kv_norm_store(&table(&[])).expect("unset"));
        for value in ["0", "", " "] {
            assert!(!kv_norm_store(&table(&[("TF_DSV41_KV_NORM_STORE", value)])).expect("off"));
        }
        for value in ["false", "yes", "2"] {
            assert_eq!(
                kv_norm_store(&table(&[("TF_DSV41_KV_NORM_STORE", value)])),
                Err(Error::InvalidEnvironment),
                "{value}"
            );
        }
        assert!(!kv_norm_store(&table(&[("TF_DSV41_ROUTER_GROUP_ROT", "1")])).expect("separate"));
        assert!(kv_norm_store(&table(&[("TF_DSV41_KV_NORM_STORE", " 1 ")])).expect("on"));
        assert!(!router_group_rot(&table(&[("TF_DSV41_KV_NORM_STORE", "1")])).expect("separate"));
    }

    /// Mirrors `pfovl_test.zig:22 test "TF_DSV41_PF_OVERLAP: unset / 0 / 1
    /// off, 2-8 row pieces, anything else refused"` and `:151 test
    /// "TF_DSV41_PF_OVERLAP_SITE: unset / 0 off, 1 on, anything else
    /// refused"` (the knob reader halves of both walks).
    #[test]
    fn pf_overlap_and_site_knob_walks_match_pfovl_test() {
        assert_eq!(pf_overlap(&table(&[])), Ok(0));
        for (raw, want) in [("0", 0), ("1", 0), ("2", 2), ("4", 4), ("8", 8)] {
            assert_eq!(
                pf_overlap(&table(&[("TF_DSV41_PF_OVERLAP", raw)])),
                Ok(want),
                "{raw}"
            );
        }
        for raw in ["9", "-1", "on"] {
            assert_eq!(
                pf_overlap(&table(&[("TF_DSV41_PF_OVERLAP", raw)])),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
        assert_eq!(pf_overlap_site(&table(&[])), Ok(false));
        assert_eq!(
            pf_overlap_site(&table(&[("TF_DSV41_PF_OVERLAP_SITE", "1")])),
            Ok(true)
        );
        assert_eq!(
            pf_overlap_site(&table(&[("TF_DSV41_PF_OVERLAP_SITE", "0")])),
            Ok(false)
        );
        for raw in ["2", "on", "-1"] {
            assert_eq!(
                pf_overlap_site(&table(&[("TF_DSV41_PF_OVERLAP_SITE", raw)])),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
        // TF_DSV41_MHC_SITE_ROWS reader (`pfovl_test.zig:176`): 0 or 256-4096
        // in multiples of 16; 128, 520, 8192 and non-numbers refused.
        assert_eq!(mhc_site_rows(&table(&[])), Ok(0));
        assert_eq!(
            mhc_site_rows(&table(&[("TF_DSV41_MHC_SITE_ROWS", "512")])),
            Ok(512)
        );
        for raw in ["128", "520", "8192", "x"] {
            assert_eq!(
                mhc_site_rows(&table(&[("TF_DSV41_MHC_SITE_ROWS", raw)])),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
    }

    /// Mirrors the knob reader walk of `pftbo_test.zig:23 test
    /// "TF_DSV41_PF_TBO and _GM_SMS: 0 / 1; 0 or 8-48 SMs, 0 (every SM) by
    /// default; the pair split"` (pair_split itself is in `block_prefill`).
    #[test]
    fn pf_tbo_and_gm_sms_knob_walks_match_pftbo_test() {
        assert_eq!(pf_tbo(&table(&[])), Ok(false));
        assert_eq!(pf_tbo_gm_sms(&table(&[])), Ok(TBO_GM_SMS));
        let pairs = [
            ("TF_DSV41_PF_TBO", "1"),
            ("TF_DSV41_PF_TBO_GM_SMS", "36"),
        ];
        assert_eq!(pf_tbo(&table(&pairs)), Ok(true));
        assert_eq!(pf_tbo_gm_sms(&table(&pairs)), Ok(36));
        let bad = [
            ("TF_DSV41_PF_TBO", "2"),
            ("TF_DSV41_PF_TBO_GM_SMS", "4"),
        ];
        assert_eq!(pf_tbo(&table(&bad)), Err(Error::InvalidEnvironment));
        assert_eq!(
            pf_tbo_gm_sms(&table(&bad)),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            pf_tbo_gm_sms(&table(&[("TF_DSV41_PF_TBO_GM_SMS", "0")])),
            Ok(0)
        );
        for raw in ["1", "7", "49"] {
            assert_eq!(
                pf_tbo_gm_sms(&table(&[("TF_DSV41_PF_TBO_GM_SMS", raw)])),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
    }

    /// Mirrors `pf4k_test.zig:22 test "TF_DSV41_PF_4K: 0 / 1 only, refused
    /// without TF_DSV41_PF_4K_MEMORY_OK=1, 4,096-row segments (an explicit
    /// other size refused)"` and the `TF_DSV41_GM_GU2` reader assertions of
    /// `:332 test "TF_DSV41_GM_GU2: 0 / 1, ..."`.
    #[test]
    fn pf4k_and_gm_gu2_knob_walks_match_pf4k_test() {
        let ok = ("TF_DSV41_PF_4K_MEMORY_OK", "1");
        let on = ("TF_DSV41_PF_4K", "1");
        assert_eq!(pf4k(&table(&[])), Ok(false));
        assert_eq!(prefill_rows(&table(&[])), Ok(None));
        assert_eq!(
            pf4k(&table(&[("TF_DSV41_PF_4K", "0")])),
            Ok(false)
        );
        assert_eq!(
            pf4k(&table(&[("TF_DSV41_PF_4K", "2")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            pf4k(&table(&[on])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            prefill_rows(&table(&[on])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            pf4k(&table(&[on, ("TF_DSV41_PF_4K_MEMORY_OK", "0")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(pf4k(&table(&[on, ok])), Ok(true));
        assert_eq!(
            prefill_rows(&table(&[on, ok])),
            Ok(Some(4096))
        );
        let both = [
            on,
            ok,
            ("TF_DSV41_PREFILL_CHUNK", "4096"),
            ("TF_DSV41_PREFILL_ROWS", "4096"),
        ];
        assert_eq!(prefill_rows(&table(&both)), Ok(Some(4096)));
        // the default words (2,048 both) with 4K on are refused, not 2,048
        // under a 4K label; an explicit other size is refused too
        assert_eq!(
            prefill_rows(&table(&[on, ok, ("TF_DSV41_PREFILL_CHUNK", "2048")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            prefill_rows(&table(&[on, ok, ("TF_DSV41_PREFILL_ROWS", "2048")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            prefill_rows(&table(&[on, ok, ("TF_DSV41_PREFILL_ROWS", "4112")])),
            Err(Error::InvalidEnvironment)
        );
        // without 4K the 2,048 limit stands
        assert_eq!(
            prefill_rows(&table(&[("TF_DSV41_PREFILL_CHUNK", "4096")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(gm_gu2(&table(&[])), Ok(false));
        assert_eq!(
            gm_gu2(&table(&[("TF_DSV41_GM_GU2", "1")])),
            Ok(true)
        );
        assert_eq!(
            gm_gu2(&table(&[("TF_DSV41_GM_GU2", "2")])),
            Err(Error::InvalidEnvironment)
        );
    }

    /// Mirrors `serve_knobs_test.zig:276 test "float linear projections are
    /// opt-in"`.
    #[test]
    fn float_linear_projections_are_opt_in() {
        assert!(!float_linear(&table(&[])).expect("unset"));
        for value in ["0", "", " "] {
            assert!(!float_linear(&table(&[("TF_DSV41_FLOAT_LINEAR", value)])).expect("off"));
        }
        for value in ["false", "yes", "2"] {
            assert_eq!(
                float_linear(&table(&[("TF_DSV41_FLOAT_LINEAR", value)])),
                Err(Error::InvalidEnvironment),
                "{value}"
            );
        }
        assert!(float_linear(&table(&[("TF_DSV41_FLOAT_LINEAR", " 1 ")])).expect("on"));
    }
}
