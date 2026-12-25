//! Validate GLM's TF_GLM_* settings on every rank before its CUDA open reads
//! ranks, NCCL or weights.
//!
//! Port of `zig/src/families/glm/cuda_env.zig` (29 lines): the wrappers over
//! the shared environment registry (`crates/core/src/environment*`), the
//! request-start refusal and the raised context ceiling. The environment is
//! injectable here as everywhere in the port's registry.

use tensorfold_core::environment::{self, Scope};
use tensorfold_core::environment_read::{self, Process, ReadEnvironment};
use tensorfold_core::kv_prompts::{self, BadKvShare};
use tensorfold_core::profile::{self, Switch};

/// Every `.glm` row of the shared table, parsed exactly as its later reader
/// parses it (cuda_env.zig:7 startup).
pub fn startup() -> Result<(), environment::Error> {
    startup_with(&Process)
}

/// The injectable form of [`startup`] (the port's test hook, matching the
/// registry's own `checkScope`).
pub fn startup_with<E: ReadEnvironment>(env: &E) -> Result<(), environment::Error> {
    environment_read::check_scope(Scope::Glm, env)
}

/// Why the request-start combination refused (cuda_native.zig's explain
/// names these errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestStartsError {
    GlmRequestStartsWithLearnConversations,
    GlmRequestStartsWithSharedKv,
    BadKvShare,
}

impl std::fmt::Display for RequestStartsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RequestStartsError::GlmRequestStartsWithLearnConversations => {
                "GlmRequestStartsWithLearnConversations"
            }
            RequestStartsError::GlmRequestStartsWithSharedKv => "GlmRequestStartsWithSharedKv",
            RequestStartsError::BadKvShare => "BadKvShare",
        })
    }
}

impl std::error::Error for RequestStartsError {}

impl From<BadKvShare> for RequestStartsError {
    fn from(_: BadKvShare) -> Self {
        RequestStartsError::BadKvShare
    }
}

/// TF_GLM_REQUEST_STARTS=1 cuts off the rows TF_KV_SHARE and
/// --learn-conversations keep on: refused with either (cuda_env.zig:12
/// requestStartsAlone).
pub fn request_starts_alone(learn_conversations: bool) -> Result<(), RequestStartsError> {
    let on = profile::get(Switch::TfGlmRequestStarts).as_deref() == Some("1");
    request_starts_alone_with(learn_conversations, on, kv_prompts::sharing)
}

/// The injectable core of [`request_starts_alone`]: the switch's decision
/// and the shared store's count are parameters so tests never touch the
/// process environment.
pub fn request_starts_alone_with(
    learn_conversations: bool,
    on: bool,
    sharing: impl FnOnce() -> Result<usize, BadKvShare>,
) -> Result<(), RequestStartsError> {
    if on && learn_conversations {
        return Err(RequestStartsError::GlmRequestStartsWithLearnConversations);
    }
    if on && sharing()? > 0 {
        return Err(RequestStartsError::GlmRequestStartsWithSharedKv);
    }
    Ok(())
}

/// TF_GLM_CONTEXT_CEILING: --context past config.json's window, as the
/// attention has no rotary positions to stretch (cuda_env.zig:18
/// ceiling_switch).
pub const CEILING_SWITCH: &str = "TF_GLM_CONTEXT_CEILING";

/// The window TF_GLM_CONTEXT_CEILING raises --context's ceiling to, read
/// once the open has checked every .glm row (cuda_env.zig:21 raisedCeiling).
pub fn raised_ceiling() -> Result<Option<u64>, environment::Error> {
    raised_ceiling_with(&Process)
}

/// The injectable form of [`raised_ceiling`].
pub fn raised_ceiling_with<E: ReadEnvironment>(
    env: &E,
) -> Result<Option<u64>, environment::Error> {
    startup_with(env)?;
    let raw = env.get(CEILING_SWITCH);
    environment_read::value::<Option<u64>>(CEILING_SWITCH, raw.as_deref(), None)
}

/// A decode window's rows (`cuda_state.window_rows`).
pub const WINDOW_ROWS: usize = 32;

/// The sequence capacity a context needs: context plus the verify window,
/// 64-aligned (cuda_native.zig:150 capacity).
pub fn capacity(context: usize) -> usize {
    (context + WINDOW_ROWS).next_multiple_of(64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::environment::{Kind, Rule};
    use tensorfold_core::environment_flags::Flags;
    use tensorfold_core::environment_read::refusal;

    struct Fixture {
        name: String,
        raw: Option<String>,
    }
    impl ReadEnvironment for Fixture {
        fn get(&self, key: &str) -> Option<String> {
            if key == self.name {
                self.raw.clone()
            } else {
                None
            }
        }
    }

    /// The row by name so a missing row fails an assertion instead of
    /// panicking (cuda_env_test.zig:36 row).
    fn row(name: &str) -> Result<Rule, ()> {
        environment::rules()
            .find(|r| r.name == name)
            .copied()
            .ok_or(())
    }

    fn check(name: &str, raw: &str, valid: bool) {
        let fx = Fixture {
            name: name.to_owned(),
            raw: Some(raw.to_owned()),
        };
        let why = refusal(&fx, Flags { glm: true, ..Flags::default() });
        // a non-GLM CUDA start checks the cuda scope only, so a GLM typo never stops it
        assert_eq!(
            refusal(
                &fx,
                Flags {
                    cuda: true,
                    dsv41: true,
                    ..Flags::default()
                }
            ),
            None
        );
        if valid {
            assert_eq!(startup_with(&fx), Ok(()));
            assert_eq!(why, None);
        } else {
            assert_eq!(
                startup_with(&fx),
                Err(tensorfold_core::environment::Error)
            );
            let why = why.expect("refusal words");
            assert!(why.starts_with(name), "{why}");
            if !raw.contains(['\t', '\r', '\n']) {
                assert!(why.contains(raw), "{why} {raw:?}");
            }
            assert!(why.ends_with(row(name).unwrap().forms), "{why}");
        }
    }

    fn value<T: environment_read::Plain>(
        name: &str,
        raw: Option<&str>,
        default: T,
    ) -> Result<T, tensorfold_core::environment::Error> {
        environment_read::value(name, raw, default)
    }

    /// Upstream cuda_env_test.zig:55's test.
    #[test]
    fn glm_strict_env_every_glm_readers_name_is_a_glm_row_and_the_glm_scope_holds_nothing_else() {
        let switches = [
            "TF_GLM_KEEP_SEQS",
            "TF_GLM_STARTUP_WARMUP",
            "TF_GLM_HOST_CACHE",
            "TF_GLM_VISION_HOST",
            "TF_GLM_VISION_FUSED",
            "TF_GLM_PROF",
            "TF_GLM_LINK_WAIT",
            "TF_GLM_PDL",
            "TF_GLM_PROMPT_STEPS",
            "TF_GLM_SHARED",
            "TF_GLM_DSEL",
            "TF_GLM_GRAPHS",
            "TF_GLM_DSCORES",
            "TF_GLM_GATHER_POST",
            "TF_GLM_SHARED_EXPERT",
            "TF_GLM_MOE_DIRECT",
            "TF_GLM_WIDE_EXPERT_TILE",
        ];
        for name in switches {
            assert_eq!(row(name).unwrap().kind, Kind::Flag, "{name}");
        }
        let counts = ["TF_GLM_DFLASH2_LOG", "TF_GLM_DFLASH_MAX_CTX"];
        for name in counts {
            assert_eq!(row(name).unwrap().kind, Kind::U64, "{name}");
        }
        let reals = ["TF_GLM_DRAFT_CONFIDENCE"];
        for name in reals {
            assert_eq!(row(name).unwrap().kind, Kind::Real, "{name}");
        }
        let draft_knobs: [(&str, Kind); 4] = [
            ("TF_GLM_DRAFT_NOISE", Kind::Real),
            ("TF_GLM_DRAFT_EDGE", Kind::SignedReal),
            ("TF_GLM_DRAFT_BETA", Kind::PositiveReal),
            ("TF_GLM_DRAFT_CUTS", Kind::Pairs),
        ];
        for (name, kind) in draft_knobs {
            assert_eq!(row(name).unwrap().kind, kind, "{name}");
        }
        let windows = ["TF_GLM_CONTEXT_CEILING"];
        for name in windows {
            assert_eq!(row(name).unwrap().kind, Kind::U64);
        }
        let words = ["TF_GLM_EXPERT_FORM"];
        for name in words {
            assert_eq!(row(name).unwrap().kind, Kind::Word);
        }
        let added = ["TF_GLM_INDEX_CUDA", "TF_GLM_INDEX_SPLIT", "TF_GLM_KV_HOST_GIB"];
        for name in added {
            assert_ne!(row(name).unwrap().kind, Kind::Flag);
        }
        let ranks = ["TF_GLM_RANK", "TF_GLM_WORLD"];
        for name in ranks {
            assert_eq!(row(name).unwrap().kind, Kind::U32);
        }
        let mut n = 0usize;
        for r in environment::rules() {
            if r.scope == Scope::Glm {
                assert!(r.name.starts_with("TF_GLM_"));
                n += 1;
            }
        }
        assert_eq!(
            n,
            switches.len()
                + counts.len()
                + reals.len()
                + draft_knobs.len()
                + windows.len()
                + words.len()
                + added.len()
                + ranks.len()
        );
    }

    /// Upstream cuda_env_test.zig:76's test.
    #[test]
    fn glm_strict_env_index_split_accepts_the_32k_local_indexer_opt_in_and_refuses_malformed_positions()
    {
        let name = "TF_GLM_INDEX_SPLIT";
        assert_eq!(row(name).unwrap().kind, Kind::U32);
        for raw in [None, Some(""), Some(" \t\r\n")] {
            assert_eq!(
                value::<Option<u32>>(name, raw, None),
                Ok(None)
            );
            if let Some(v) = raw {
                check(name, v, true);
            }
        }
        for raw in ["0", "2048", "32768", "4294967295"] {
            assert_eq!(
                value::<Option<u32>>(name, Some(raw), None),
                Ok(Some(raw.parse::<u32>().unwrap()))
            );
            check(name, raw, true);
        }
        for raw in ["64k", "-1", "4294967296", " 2048", "2048 "] {
            check(name, raw, false);
        }
    }

    /// Upstream cuda_env_test.zig:93's test.
    #[test]
    fn glm_strict_env_the_expert_form_takes_classic_or_factored_leaves_blank_to_the_race_and_refuses_the_rest_by_name()
    {
        let name = "TF_GLM_EXPERT_FORM";
        for raw in [None, Some(""), Some(" "), Some(" \t\r\n")] {
            assert_eq!(value::<Option<u64>>(name, raw, None), Ok(None));
            if let Some(v) = raw {
                check(name, v, true);
            }
        }
        assert_eq!(
            value::<Option<u64>>(name, Some("classic"), None),
            Ok(Some(0))
        );
        assert_eq!(
            value::<Option<u64>>(name, Some("factored"), None),
            Ok(Some(1))
        );
        for raw in [
            "Classic",
            "FACTORED",
            "0",
            "1",
            "race",
            "auto",
            " classic",
            "factored ",
        ] {
            check(name, raw, false);
        }
    }

    /// Upstream cuda_env_test.zig:112's test.
    #[test]
    fn glm_strict_env_switches_keep_unset_blank_0_and_1_and_refuse_words_and_padded_digits_by_name() {
        let switches: [(&str, bool); 17] = [
            ("TF_GLM_KEEP_SEQS", false),
            ("TF_GLM_STARTUP_WARMUP", false),
            ("TF_GLM_HOST_CACHE", false),
            ("TF_GLM_VISION_HOST", false),
            ("TF_GLM_VISION_FUSED", false),
            ("TF_GLM_PROF", false),
            ("TF_GLM_LINK_WAIT", false),
            ("TF_GLM_PDL", true),
            ("TF_GLM_PROMPT_STEPS", true),
            ("TF_GLM_SHARED", true),
            ("TF_GLM_DSEL", true),
            ("TF_GLM_GRAPHS", false),
            ("TF_GLM_DSCORES", true),
            ("TF_GLM_GATHER_POST", true),
            ("TF_GLM_SHARED_EXPERT", true),
            ("TF_GLM_MOE_DIRECT", false),
            ("TF_GLM_WIDE_EXPERT_TILE", false),
        ];
        for (name, default) in switches {
            _ = row(name).unwrap();
            for raw in [None, Some(""), Some(" "), Some(" \t\r\n")] {
                assert_eq!(value::<bool>(name, raw, default), Ok(default));
                if let Some(v) = raw {
                    check(name, v, true);
                }
            }
            assert_eq!(value::<bool>(name, Some("0"), true), Ok(false));
            assert_eq!(value::<bool>(name, Some("1"), false), Ok(true));
            for raw in [
                "yes", "true", "on", "off", "2", "01", "-1", " 1", "1 ", "0\t", "bad",
            ] {
                check(name, raw, false);
            }
        }
    }

    /// Upstream cuda_env_test.zig:130's test.
    #[test]
    fn glm_strict_env_the_dflash2_log_takes_a_whole_count_as_its_old_parseint_did_and_refuses_the_rest_by_name()
    {
        for name in ["TF_GLM_DFLASH2_LOG", "TF_GLM_DFLASH_MAX_CTX"] {
            _ = row(name).unwrap();
            assert_eq!(value::<u64>(name, None, 0), Ok(0));
            assert_eq!(value::<u64>(name, Some(" "), 0), Ok(0));
            assert_eq!(value::<u64>(name, Some("+4"), 0), Ok(4));
            assert_eq!(
                value::<u64>(name, Some("18446744073709551615"), 0),
                Ok(u64::MAX)
            );
            for raw in ["0", "16"] {
                check(name, raw, true);
            }
            for raw in ["all", "-1", "1.5", " 4", "0x10", "18446744073709551616"] {
                check(name, raw, false);
            }
        }
    }

    /// Upstream cuda_env_test.zig:149's test (the actual module readers are
    /// absent on the host; the scope check and the same values are pinned).
    #[test]
    fn glm_strict_env_the_actual_readers_and_the_opens_check_keep_defaults_0_and_1_and_refuse_a_typo() {
        for name in [
            "TF_GLM_HOST_CACHE",
            "TF_GLM_VISION_HOST",
            "TF_GLM_VISION_FUSED",
            "TF_GLM_PROF",
            "TF_GLM_WIDE_EXPERT_TILE",
        ] {
            _ = row(name).unwrap();
            check(name, "", true);
            check(name, "0", true);
            check(name, "1", true);
            check(name, "\t", true);
            check(name, "yes", false);
            let fx = Fixture {
                name: name.to_owned(),
                raw: Some("yes".to_owned()),
            };
            assert_eq!(startup_with(&fx), Err(tensorfold_core::environment::Error));
        }
    }

    /// Upstream cuda_env_test.zig:181's test (the DFlash2 reader itself is
    /// dflash.rs's; the row and its forms are pinned).
    #[test]
    fn glm_strict_env_the_dflash2_cut_is_a_finite_chance_from_0_to_1() {
        let name = "TF_GLM_DRAFT_CONFIDENCE";
        _ = row(name).unwrap();
        assert_eq!(value::<f64>(name, None, 0.7), Ok(0.7));
        assert_eq!(value::<f64>(name, Some(" \t"), 0.7), Ok(0.7));
        for raw in ["0", "0.25", "0.7", "1", "1e-3"] {
            assert_eq!(
                value::<f64>(name, Some(raw), 0.7),
                Ok(raw.parse::<f64>().unwrap())
            );
            check(name, raw, true);
        }
        for raw in [
            "nan", "-nan", "inf", "-inf", "1e999", "-0.1", "-1", "1.01", "2", "text", " 0.5",
            "0.5 ",
        ] {
            check(name, raw, false);
        }
    }

    /// Upstream cuda_env_test.zig:202's test (the drafter's Knobs reader is
    /// not ported; the row's accepted and refused texts are pinned).
    #[test]
    fn glm_strict_env_the_draft_knobs_take_their_accepted_forms_and_refuse_the_rest_by_name() {
        for raw in ["0", "1", "0.5", "2.5", "1e300"] {
            check("TF_GLM_DRAFT_NOISE", raw, true);
        }
        for raw in ["-0.1", "-1", "nan", "inf", "-inf", "1e999", "text", " 1", "1 "] {
            check("TF_GLM_DRAFT_NOISE", raw, false);
        }
        for raw in ["0", "1", "0.6", "-0.6", "-3", "1e300"] {
            check("TF_GLM_DRAFT_EDGE", raw, true);
        }
        for raw in ["nan", "inf", "-inf", "1e999", "text"] {
            check("TF_GLM_DRAFT_EDGE", raw, false);
        }
        for raw in ["2", "0.5", "1e-9", "1e300"] {
            check("TF_GLM_DRAFT_BETA", raw, true);
        }
        for raw in ["0", "-0", "-1", "nan", "inf", "1e999", "text"] {
            check("TF_GLM_DRAFT_BETA", raw, false);
        }
        for raw in [
            "1:0.3",
            "1:0.3,4:0.5",
            " 1 : 0.3 , 4 : 0.5 ",
            "1:0",
            "2:1",
            "1:2",
            "0:0.3",
            "1:0.3,1:0.4",
            "a:b",
        ] {
            check("TF_GLM_DRAFT_CUTS", raw, true);
        }
        for raw in [
            "",
            " ",
            "1",
            "1:",
            ":0.3",
            "1:0.3,",
            ",1:0.3",
            "1:0.3:0.4",
            "1-0.3",
            "1:0.3\n",
            "1:0.3,2:0.4,3:0.5,4:0.5,5:0.5,6:0.5,7:0.5,8:0.5,9:0.5,10:0.5,11:0.5,12:0.5,13:0.5,14:0.5,15:0.5,16:0.5,17:0.5",
        ] {
            check("TF_GLM_DRAFT_CUTS", raw, false);
        }
    }

    /// Upstream cuda_env_test.zig:235's test.
    #[test]
    fn glm_strict_env_the_context_ceiling_is_a_whole_token_count_from_1_to_2147483616_unset_or_blank_keeps_config_jsons()
    {
        let name = CEILING_SWITCH;
        _ = row(name).unwrap();
        for raw in [None, Some(""), Some(" \t")] {
            assert_eq!(value::<Option<u64>>(name, raw, None), Ok(None));
            if let Some(v) = raw {
                check(name, v, true);
            }
        }
        for raw in ["1", "2097152", "2147483616"] {
            assert_eq!(
                value::<Option<u64>>(name, Some(raw), None),
                Ok(Some(raw.parse::<u64>().unwrap()))
            );
            check(name, raw, true);
        }
        for raw in [
            "0",
            "2147483617",
            "+2097152",
            " 2097152",
            "2097152 ",
            "2M",
            "0x200000",
            "2097152.0",
        ] {
            check(name, raw, false);
        }
    }

    /// Upstream cuda_env_test.zig:253's test.
    #[test]
    fn glm_strict_env_the_opens_check_refuses_a_malformed_ceiling_before_ranks_nccl_or_weights() {
        let name = CEILING_SWITCH;
        _ = row(name).unwrap();
        assert_eq!(raised_ceiling_with(&Fixture { name: name.into(), raw: None }), Ok(None));
        assert_eq!(
            raised_ceiling_with(&Fixture {
                name: name.into(),
                raw: Some("2097152".into())
            }),
            Ok(Some(2097152))
        );
        assert_eq!(
            raised_ceiling_with(&Fixture {
                name: name.into(),
                raw: Some("2M".into())
            }),
            Err(tensorfold_core::environment::Error)
        );
    }

    /// Upstream cuda_env_test.zig:270's test.
    #[test]
    fn tf_glm_context_ceilings_largest_window_is_the_last_whose_slots_verify_rows_included_keep_i32_positions()
    {
        let most = row(CEILING_SWITCH).unwrap().max;
        assert!(capacity(most as usize) <= i32::MAX as usize + 1);
        assert!(capacity(most as usize + 1) > i32::MAX as usize + 1);
    }

    /// The request-start refusal matrix (cuda_request_starts_test.zig's
    /// pure cases) through the injectable core.
    #[test]
    fn request_starts_alone_refuses_learn_and_shared_kv_only_when_the_switch_is_on() {
        assert_eq!(
            request_starts_alone_with(true, true, || Ok(0)),
            Err(RequestStartsError::GlmRequestStartsWithLearnConversations)
        );
        assert_eq!(
            request_starts_alone_with(false, true, || Ok(32)),
            Err(RequestStartsError::GlmRequestStartsWithSharedKv)
        );
        assert_eq!(request_starts_alone_with(true, false, || Ok(32)), Ok(()));
        assert_eq!(request_starts_alone_with(false, false, || Ok(32)), Ok(()));
        assert_eq!(
            request_starts_alone_with(false, true, || Err(BadKvShare)),
            Err(RequestStartsError::BadKvShare)
        );
        assert_eq!(
            request_starts_alone_with(false, true, || Ok(0)),
            Ok(())
        );
    }
}
