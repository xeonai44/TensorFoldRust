//! Host-only DeepSeek V4.1 startup readers and planning seams.
//!
//! Mirrors the non-device walks of `zig/src/families/deepseek_v41/env_startup_test.zig`
//! (315 lines): default-on graphs and lookup settings (`:215`), exact-empty
//! lookup/session defaults (`:101`), whitespace refusal of graph numbers
//! (`:59`), shared floor / graph room / knob values (`:171`), the rows-cap
//! bucket list (`:249`), and empty served-knob defaults (`:141`).
//!
//! Upstream reads the process environment; the host seam here takes an
//! explicit getter (like the port's existing `serve_knobs` and
//! `batch::cap_from_get`) so tests never mutate process globals and stay
//! parallel-safe. The CUDA `Model.open`, `aot_needs.Served.fromEnv`, flag
//! reader bodies (`ownPrefillEnv`, `piecesEnv`, ...) and engram/session CUDA
//! readers are device/process-env gaps documented in the ADR.
//!
//! Production helpers ported here fill host seams that had no injectable
//! reader in the crate yet:
//! - [`graph_settings_from_get`] / [`graph_room_from_get`] mirror
//!   `graphs.zig:46`-`:70` `Settings.fromEnv`/`fromEnvOr` and `:127`-`:134`
//!   `Room.fromEnv`.
//! - [`lookup_settings_from_get`] mirrors `draft/lookup.zig:63`-`:72`
//!   `Settings.fromEnv`.
//! - [`hard_floor_from_get`] / [`workspace_floor_from_get`] /
//!   [`target_floor_from_get`] mirror `kv/budget.zig:540`-`:551`.

use crate::draft_lookup::{LookupError, Settings as LookupSettings};
use crate::graphs::{Error as GraphError, Room, Settings as GraphSettings};
use crate::kv_budget::EnvError;
use tensorfold_core::environment_read;

/// The injectable environment used by the startup host seams.
pub type Get<'a> = dyn Fn(&str) -> Option<String> + 'a;

/// Graph settings refusal, including the shared environment refusal that
/// `graphs.zig`'s inferred error set carries through `environment.read`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphReadError {
    InvalidEnvironment,
    BadGraphBucket,
    BadGraphFloor,
}

impl std::fmt::Display for GraphReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GraphReadError::InvalidEnvironment => "InvalidEnvironment",
            GraphReadError::BadGraphBucket => "BadGraphBucket",
            GraphReadError::BadGraphFloor => "BadGraphFloor",
        })
    }
}

impl std::error::Error for GraphReadError {}

fn env_error(_: tensorfold_core::environment::Error) -> GraphReadError {
    GraphReadError::InvalidEnvironment
}

/// `graphs.zig:16  fn invalidLegacyBlank`: a present, nonempty, whitespace-only
/// value is rejected by the old exact-string floor reader.
fn invalid_legacy_blank(raw: Option<&str>) -> bool {
    matches!(raw, Some(text) if !text.is_empty()
        && text.trim_matches([' ', '\t', '\r', '\n']).is_empty())
}

/// `graphs.zig:21  fn canonicalNumber`: unset or a nonempty exact number
/// (no surrounding whitespace) is accepted; anything else is refused before
/// the shared registry trims it.
fn canonical_number(get: &Get<'_>, name: &str) -> Result<(), GraphReadError> {
    let Some(raw) = get(name) else {
        return Ok(());
    };
    if !raw.is_empty() && raw == raw.trim_matches([' ', '\t', '\r', '\n']) {
        return Ok(());
    }
    Err(GraphReadError::InvalidEnvironment)
}

/// `kv/budget.zig:540  pub fn hardFloorGiB` over an injected environment.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a malformed or nonpositive value.
pub fn hard_floor_from_get(get: &Get<'_>) -> Result<f64, EnvError> {
    let raw = get("TF_DSV41_FLOOR_HARD_GIB");
    environment_read::value::<f64>("TF_DSV41_FLOOR_HARD_GIB", raw.as_deref(), 4.0)
        .map_err(|_| EnvError::InvalidEnvironment)
}

/// `kv/budget.zig:544  pub fn workspaceFloorGiB` over an injected environment.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a malformed value.
pub fn workspace_floor_from_get(get: &Get<'_>) -> Result<f64, EnvError> {
    let raw = get("TF_DSV41_PF_WS_FLOOR_GIB");
    environment_read::value::<f64>(
        "TF_DSV41_PF_WS_FLOOR_GIB",
        raw.as_deref(),
        hard_floor_from_get(get)?,
    )
    .map_err(|_| EnvError::InvalidEnvironment)
}

/// `kv/budget.zig:549  pub fn targetFloorGiB` over an injected environment.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a malformed value.
pub fn target_floor_from_get(get: &Get<'_>, hard: f64) -> Result<f64, EnvError> {
    let raw = get("TF_DSV41_FLOOR_GIB");
    environment_read::value::<f64>("TF_DSV41_FLOOR_GIB", raw.as_deref(), 5.0_f64.max(hard))
        .map_err(|_| EnvError::InvalidEnvironment)
}

/// `graphs.zig:127  Room.fromEnv` over an injected environment.
///
/// # Errors
/// [`GraphReadError::InvalidEnvironment`] for a malformed floor/cost value.
pub fn graph_room_from_get(get: &Get<'_>) -> Result<Room, GraphReadError> {
    let mut r = Room::default();
    if let Some(v) = environment_read::value::<Option<f64>>(
        "TF_DSV41_GRAPH_FLOOR_GIB",
        get("TF_DSV41_GRAPH_FLOOR_GIB").as_deref(),
        None,
    )
    .map_err(env_error)?
    {
        r.floor_gib = Some(v);
    }
    let cost_mib = environment_read::value::<f64>(
        "TF_DSV41_GRAPH_COST_MIB",
        get("TF_DSV41_GRAPH_COST_MIB").as_deref(),
        64.0,
    )
    .map_err(env_error)?;
    r.cost_gib = cost_mib / 1024.0;
    let hard = hard_floor_from_get(get).map_err(|_| GraphReadError::InvalidEnvironment)?;
    let workspace =
        workspace_floor_from_get(get).map_err(|_| GraphReadError::InvalidEnvironment)?;
    r.keep_gib = hard.max(workspace + Room::PREFILL_2K_GIB);
    Ok(r)
}

/// `graphs.zig:46`/`:51  Settings.fromEnv`/`fromEnvOr` over an injected
/// environment.
///
/// # Errors
/// [`GraphReadError::InvalidEnvironment`] for malformed numbers or rows,
/// [`GraphReadError::BadGraphFloor`] for the floor knob, or the validation
/// errors of [`GraphSettings::validate`].
pub fn graph_settings_from_get(
    get: &Get<'_>,
    on_default: bool,
) -> Result<GraphSettings, GraphReadError> {
    let mut s = GraphSettings {
        on: on_default,
        ..GraphSettings::default()
    };
    s.on = environment_read::value::<bool>(
        "TF_DSV41_GRAPHS",
        get("TF_DSV41_GRAPHS").as_deref(),
        on_default,
    )
    .map_err(env_error)?;
    s.max = environment_read::value::<u32>(
        "TF_DSV41_GRAPHS_MAX",
        get("TF_DSV41_GRAPHS_MAX").as_deref(),
        48,
    )
    .map_err(env_error)?;
    canonical_number(get, "TF_DSV41_GRAPH_BUCKET")?;
    s.bucket = environment_read::value::<u32>(
        "TF_DSV41_GRAPH_BUCKET",
        get("TF_DSV41_GRAPH_BUCKET").as_deref(),
        2048,
    )
    .map_err(env_error)?;
    s.grow = environment_read::value::<f64>(
        "TF_DSV41_GRAPH_BUCKET_GROW",
        get("TF_DSV41_GRAPH_BUCKET_GROW").as_deref(),
        1.25,
    )
    .map_err(env_error)?;
    canonical_number(get, "TF_DSV41_GRAPH_ROWS_MAX")?;
    let rows = environment_read::value::<u64>(
        "TF_DSV41_GRAPH_ROWS_MAX",
        get("TF_DSV41_GRAPH_ROWS_MAX").as_deref(),
        64,
    )
    .map_err(env_error)?;
    if rows == 0 || rows > 64 {
        return Err(GraphReadError::InvalidEnvironment);
    }
    s.rows_max = rows as u32;
    s.room = graph_room_from_get(get)?;
    let floor_raw = get("TF_DSV41_GRAPH_FLOOR");
    if invalid_legacy_blank(floor_raw.as_deref()) {
        return Err(GraphReadError::BadGraphFloor);
    }
    s.floor_hold =
        environment_read::value::<bool>("TF_DSV41_GRAPH_FLOOR", floor_raw.as_deref(), false)
            .map_err(|_| GraphReadError::BadGraphFloor)?;
    s.validate().map_err(|e| match e {
        GraphError::BadGraphBucket => GraphReadError::BadGraphBucket,
        GraphError::BadGraphFloor => GraphReadError::BadGraphFloor,
    })?;
    Ok(s)
}

/// `draft/lookup.zig:63  Settings.fromEnv` over an injected environment.
///
/// # Errors
/// [`LookupError::InvalidEnvironment`] for a malformed switch/number or the
/// copy-drafter-without-lookup refusal.
pub fn lookup_settings_from_get(get: &Get<'_>) -> Result<LookupSettings, LookupError> {
    let mut s = LookupSettings::default();
    let plan = environment_read::value::<bool>(
        "TF_DSV41_LOOKUP_PLAN",
        get("TF_DSV41_LOOKUP_PLAN").as_deref(),
        false,
    )
    .map_err(|_| LookupError::InvalidEnvironment)?;
    let raw_copy = get("TF_DSV41_COPY_DRAFTER");
    let raw_lookup = get("TF_DSV41_LOOKUP");
    let (copy_drafter, lookup) =
        LookupSettings::check_copy_drafter(raw_copy.as_deref(), raw_lookup.as_deref())?;
    s.copy_drafter = copy_drafter;
    s.lookup = lookup;
    s.plan = plan || copy_drafter;
    let min_match = environment_read::value::<u64>(
        "TF_DSV41_LOOKUP_MIN",
        get("TF_DSV41_LOOKUP_MIN").as_deref(),
        s.min_match as u64,
    )
    .map_err(|_| LookupError::InvalidEnvironment)?;
    let max_rows = environment_read::value::<u64>(
        "TF_DSV41_MAX_ROWS",
        get("TF_DSV41_MAX_ROWS").as_deref(),
        s.max_rows as u64,
    )
    .map_err(|_| LookupError::InvalidEnvironment)?;
    s.min_match = min_match as i64;
    s.max_rows = max_rows as i64;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve_knobs;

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

    /// Mirrors `env_startup_test.zig:59` (`graphNumberError`) and the graph
    /// settings walks of `:215`: graph numbers keep the strict unset-only
    /// canonical spelling, graph floors keep their legacy blank refusal, and
    /// graphs/lookup defaults stay unchanged.
    #[test]
    fn graph_settings_host_seam_refuses_whitespace_and_preserves_defaults() {
        let on = graph_settings_from_get(&empty, true).unwrap();
        assert!(on.on);
        assert_eq!(on.max, 48);
        assert_eq!(on.bucket, 2048);
        assert_eq!(on.grow, 1.25);
        assert_eq!(on.rows_max, 64);
        assert_eq!(on.room.floor_gib, None);
        assert_eq!(on.room.cost_gib, 64.0 / 1024.0);
        assert_eq!(on.room.keep_gib, 4.0 + 64.0 / 1024.0);
        assert!(!on.floor_hold);
        let off = graph_settings_from_get(&empty, false).unwrap();
        assert!(!off.on);

        // `graphNumberError`: "", " " and " 64 " all refuse.
        for name in ["TF_DSV41_GRAPH_BUCKET", "TF_DSV41_GRAPH_ROWS_MAX"] {
            for raw in ["", " ", " 64 "] {
                let g = map(&[(name, raw)]);
                assert!(
                    matches!(
                        graph_settings_from_get(&g, false),
                        Err(GraphReadError::InvalidEnvironment)
                    ),
                    "{name}={raw:?} must refuse with InvalidEnvironment"
                );
            }
        }
        // whitespace-only floor / non-number keep BadGraphFloor.
        for raw in [" ", "\t", "garbage"] {
            let g = map(&[("TF_DSV41_GRAPH_FLOOR", raw)]);
            assert_eq!(
                graph_settings_from_get(&g, false),
                Err(GraphReadError::BadGraphFloor),
                "GRAPH_FLOOR={raw:?}"
            );
        }
        // valid values and word forms.
        let g = map(&[
            ("TF_DSV41_GRAPHS", "0"),
            ("TF_DSV41_GRAPHS_MAX", "12"),
            ("TF_DSV41_GRAPH_BUCKET", "4096"),
            ("TF_DSV41_GRAPH_BUCKET_GROW", "2"),
            ("TF_DSV41_GRAPH_ROWS_MAX", "32"),
            ("TF_DSV41_GRAPH_FLOOR", "hold"),
        ]);
        let s = graph_settings_from_get(&g, true).unwrap();
        assert!(!s.on);
        assert_eq!(s.max, 12);
        assert_eq!(s.bucket, 4096);
        assert_eq!(s.grow, 2.0);
        assert_eq!(s.rows_max, 32);
        assert!(s.floor_hold);
        // GRAPH_ROWS_MAX 65 violates the capture window; 0 too.
        for raw in ["0", "65"] {
            let g = map(&[("TF_DSV41_GRAPH_ROWS_MAX", raw)]);
            assert_eq!(
                graph_settings_from_get(&g, false),
                Err(GraphReadError::InvalidEnvironment),
                "rows {raw}"
            );
        }
        // invalid growth/bucket is caught by the shared environment or validate.
        assert_eq!(
            graph_settings_from_get(&map(&[("TF_DSV41_GRAPH_BUCKET_GROW", "0.5")]), false),
            Err(GraphReadError::InvalidEnvironment)
        );
        // GRAPHS is a 0/1 flag: word forms are refused.
        assert_eq!(
            graph_settings_from_get(&map(&[("TF_DSV41_GRAPHS", "yes")]), false),
            Err(GraphReadError::InvalidEnvironment)
        );
        assert!(
            graph_settings_from_get(&map(&[("TF_DSV41_GRAPHS", "1")]), false)
                .unwrap()
                .on
        );
        // GRAPH_FLOOR is a word: shed (default) / hold (true).
        assert!(
            !graph_settings_from_get(&map(&[("TF_DSV41_GRAPH_FLOOR", "shed")]), false)
                .unwrap()
                .floor_hold
        );
    }

    /// Mirrors `env_startup_test.zig:101` and `:215`: lookup readers preserve
    /// exact-empty defaults (min 4, max rows 16), refuse nonempty whitespace,
    /// keep blank-off lookup and plan/copy-drafter coupling.
    #[test]
    fn lookup_settings_host_seam_preserves_exact_empty_defaults_and_whitespace_refusals() {
        let defaults = LookupSettings::default();
        assert_eq!(defaults.min_match, 4);
        assert_eq!(defaults.max_rows, 16);
        let got = lookup_settings_from_get(&empty).unwrap();
        assert_eq!(got, defaults);
        assert!(got.lookup);
        assert!(!got.plan);
        assert!(!got.copy_drafter);

        for name in ["TF_DSV41_LOOKUP_MIN", "TF_DSV41_MAX_ROWS"] {
            let blank = map(&[(name, "")]);
            let got = lookup_settings_from_get(&blank).unwrap();
            assert_eq!(got.min_match, 4);
            assert_eq!(got.max_rows, 16);
            let space = map(&[(name, " ")]);
            assert_eq!(
                lookup_settings_from_get(&space),
                Err(LookupError::InvalidEnvironment),
                "{name}=space"
            );
        }
        for raw in ["0", "false", "off", "no", "", " \t"] {
            let g = map(&[("TF_DSV41_LOOKUP", raw)]);
            assert!(!lookup_settings_from_get(&g).unwrap().lookup, "{raw:?}");
        }
        let g = map(&[
            ("TF_DSV41_LOOKUP_PLAN", "1"),
            ("TF_DSV41_COPY_DRAFTER", "1"),
        ]);
        let s = lookup_settings_from_get(&g).unwrap();
        assert!(s.lookup && s.copy_drafter && s.plan);
        let g = map(&[("TF_DSV41_LOOKUP", "0"), ("TF_DSV41_COPY_DRAFTER", "1")]);
        assert_eq!(
            lookup_settings_from_get(&g),
            Err(LookupError::InvalidEnvironment)
        );
        // COPY_DRAFTER=space behaves as unset/off; lookup=yes keeps lookup on
        // (the graph/lookup default-on walk).
        let g = map(&[("TF_DSV41_LOOKUP", "yes"), ("TF_DSV41_GRAPH_BUCKET", "")]);
        // lookup yes is a toggle word accepted; graph bucket stays unset.
        assert!(
            lookup_settings_from_get(&map(&[("TF_DSV41_LOOKUP", "yes")]))
                .unwrap()
                .lookup
        );
        assert_eq!(
            graph_settings_from_get(&g, true),
            Err(GraphReadError::InvalidEnvironment)
        );
    }

    /// Mirrors `env_startup_test.zig:171` (`shared floor, graph room and
    /// reader counts retain their valid values`): hard/workspace/target
    /// floors share their defaults, trim spaces for the pool boot target and
    /// refuse malformed or zero/nonpositive values; graph room cost/keep derive
    /// from them.
    #[test]
    fn shared_floor_and_graph_room_readers_retain_defaults_and_values() {
        assert_eq!(hard_floor_from_get(&empty), Ok(4.0));
        assert_eq!(workspace_floor_from_get(&empty), Ok(4.0));
        assert_eq!(target_floor_from_get(&empty, 4.0), Ok(5.0));
        assert_eq!(target_floor_from_get(&empty, 6.0), Ok(6.0));
        let g = map(&[("TF_DSV41_FLOOR_HARD_GIB", "3.25")]);
        assert_eq!(hard_floor_from_get(&g), Ok(3.25));
        assert_eq!(workspace_floor_from_get(&g), Ok(3.25));
        let g = map(&[
            ("TF_DSV41_FLOOR_HARD_GIB", "3.25"),
            ("TF_DSV41_PF_WS_FLOOR_GIB", "6.5"),
        ]);
        assert_eq!(hard_floor_from_get(&g), Ok(3.25));
        assert_eq!(workspace_floor_from_get(&g), Ok(6.5));
        let cost = graph_room_from_get(&empty).unwrap();
        assert_eq!(cost.cost_gib, 64.0 / 1024.0);
        assert_eq!(cost.keep_gib, 4.0 + 64.0 / 1024.0);
        assert_eq!(cost.floor_gib, None);
        let g = map(&[
            ("TF_DSV41_GRAPH_COST_MIB", "128"),
            ("TF_DSV41_GRAPH_FLOOR_HARD_GIB", "3.25"),
            ("TF_DSV41_PF_WS_FLOOR_GIB", "6.5"),
            ("TF_DSV41_GRAPH_FLOOR_GIB", "5"),
        ]);
        let room = graph_room_from_get(&g).unwrap();
        assert_eq!(room.cost_gib, 0.125);
        assert_eq!(room.keep_gib, 6.5 + 64.0 / 1024.0);
        assert_eq!(room.floor_gib, Some(5.0));
        assert_eq!(
            hard_floor_from_get(&map(&[("TF_DSV41_FLOOR_HARD_GIB", "0")])),
            Err(EnvError::InvalidEnvironment)
        );
        assert_eq!(
            hard_floor_from_get(&map(&[("TF_DSV41_FLOOR_HARD_GIB", "-1")])),
            Err(EnvError::InvalidEnvironment)
        );
        let g = map(&[("TF_DSV41_FLOOR_GIB", " 6.5 ")]);
        assert_eq!(target_floor_from_get(&g, 4.0), Ok(6.5));
        for raw in ["bad", "nan", "0", "-1"] {
            let g = map(&[("TF_DSV41_FLOOR_GIB", raw)]);
            assert_eq!(
                target_floor_from_get(&g, 4.0),
                Err(EnvError::InvalidEnvironment),
                "FLOOR_GIB={raw:?}"
            );
        }
        // empty hard floor keeps its default 4.
        assert_eq!(
            hard_floor_from_get(&map(&[("TF_DSV41_FLOOR_HARD_GIB", "")])),
            Ok(4.0)
        );
    }

    /// Mirrors `env_startup_test.zig:249`: the rows-cap reader accepts all
    /// registered buckets, treats whitespace as unset, and refuses the rest.
    #[test]
    fn rows_cap_host_seam_accepts_all_buckets_and_refuses_bad_text() {
        let name = "TF_DSV41_ROWS_CAP";
        assert_eq!(crate::batch::cap_from_get(&|_| None), Ok(16));
        for rows in [1u32, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64] {
            let raw = rows.to_string();
            let g = map(&[(name, raw.as_str())]);
            assert_eq!(crate::batch::cap_from_get(&g), Ok(rows), "{rows}");
        }
        for raw in ["0", "9", "63", "65", "bad"] {
            let g = map(&[(name, raw)]);
            assert_eq!(
                crate::batch::cap_from_get(&g),
                Err(crate::batch::Error::InvalidEnvironment),
                "{raw}"
            );
        }
        let g = map(&[(name, " ")]);
        assert_eq!(crate::batch::cap_from_get(&g), Ok(16));
    }

    /// Mirrors `env_startup_test.zig:141`: empty served-knob reads retain
    /// their local defaults (the port's readers take the same explicit getter
    /// and see an empty string rather than a trimmed process read).
    #[test]
    fn empty_served_knob_reads_retain_their_local_defaults() {
        let all_empty = |_: &str| Some(String::new());
        let get: &serve_knobs::Get<'_> = &all_empty;
        assert_eq!(serve_knobs::pf_dense(get), Ok(None));
        assert_eq!(serve_knobs::pf4k(get), Ok(false));
        assert_eq!(serve_knobs::pf_overlap(get), Ok(0));
        assert_eq!(serve_knobs::mhc_site_rows(get), Ok(0));
        assert_eq!(serve_knobs::gm_gu2(get), Ok(false));
        assert_eq!(serve_knobs::pf_overlap_site(get), Ok(false));
        assert_eq!(serve_knobs::pf_tbo(get), Ok(false));
        assert!(serve_knobs::pf_tbo_gm_sms(get).is_ok());
        assert_eq!(serve_knobs::stream_rb(get), Ok(0));
        assert_eq!(serve_knobs::index_bound(get), Ok(false));
        assert_eq!(serve_knobs::mhc_pf_rows(get), Ok(0));
        assert_eq!(serve_knobs::index_budget(get), Ok(None));
        assert_eq!(
            serve_knobs::prefill_mode(get),
            Ok(serve_knobs::PrefillMode::Full)
        );
        assert_eq!(
            serve_knobs::prompt_tail(get),
            Ok(serve_knobs::PromptTail::Verify)
        );
        assert_eq!(serve_knobs::x3ld_epi(get), Ok(false));
        assert_eq!(serve_knobs::prefetch_ahead(get), Ok(false));
        assert_eq!(serve_knobs::kv_norm_store(get), Ok(false));
        assert_eq!(serve_knobs::float_linear(get), Ok(false));
        assert_eq!(serve_knobs::router_group_rot(get), Ok(false));
        assert_eq!(serve_knobs::r1(get), Ok(false));
    }
}
