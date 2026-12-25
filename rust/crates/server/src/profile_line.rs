//! The selected profile and applicable registered overrides; arbitrary
//! environment variables never enter this line.
//!
//! Port of `zig/src/server/profile_line.zig` (290 lines). The registry and
//! profile lookups live in `tensorfold_core::profile`; the environment map is
//! a borrowed [`Environment`] so tests and callers can read it without
//! touching the process environment.

use tensorfold_core::profile::{self, Class, Profile};

/// A read-only environment source, upstream's `Environ.Map` argument.
pub trait Environment {
    fn get(&self, name: &str) -> Option<&str>;
}

impl Environment for std::collections::BTreeMap<String, String> {
    fn get(&self, name: &str) -> Option<&str> {
        std::collections::BTreeMap::get(self, name).map(String::as_str)
    }
}

/// Bounded switch text cannot inject terminal controls or another startup
/// line. Upstream: `profile_line.zig:6  fn shown`.
fn shown(raw: &str) -> String {
    let limit = raw.len().min(64);
    let mut out = String::new();
    for &byte in &raw.as_bytes()[..limit] {
        if !(0x20..=0x7e).contains(&byte) {
            out.push_str(&format!("\\x{byte:02x}"));
        } else {
            out.push(byte as char);
        }
    }
    if raw.len() > limit {
        out.push_str("...");
    }
    out
}

fn profile_name(profile: Profile) -> &'static str {
    match profile {
        Profile::Stable => "stable",
    }
}

fn class_name(class: Class) -> &'static str {
    match class {
        Class::Identical => "identical",
        Class::Arithmetic => "arithmetic",
        Class::Experimental => "experimental",
        Class::Debug => "debug",
    }
}

fn append(
    out: &mut String,
    name: &str,
    raw: &str,
    class: Class,
    from: &str,
    found: &mut bool,
) {
    out.push_str(if *found { ";" } else { "" });
    out.push(' ');
    out.push_str(name);
    out.push('=');
    out.push_str(&shown(raw));
    out.push_str(&format!(" ({}, {})", class_name(class), from));
    *found = true;
}

/// Registry coverage is explicit: unregistered variables and another
/// family's switches are not advertised as active.
///
/// Upstream: `profile_line.zig:15  pub fn format`.
pub fn format(
    profile: Profile,
    family: &str,
    backend: &str,
    environment: &dyn Environment,
) -> String {
    let mut out = format!(
        "profile: {}; registered overrides:",
        profile_name(profile)
    );
    let mut found = false;
    let scope = if family == "deepseek_v4" {
        "deepseek_v41"
    } else {
        family
    };
    for e in &profile::ENTRIES {
        if !e.applies(scope, backend) {
            continue;
        }
        if let Some(members) = e.members {
            for member in members {
                if !member.applies(scope) {
                    continue;
                }
                let Some(raw) = environment.get(member.name) else {
                    continue;
                };
                if !member.differs(raw) {
                    continue;
                }
                append(&mut out, member.name, raw, e.class, "env", &mut found);
            }
        } else {
            let own = environment.get(e.name());
            let by = e.on_with.and_then(|w| environment.get(w.name()));
            let Some(raw) = e.served(own, by) else {
                continue;
            };
            if e.id == profile::Switch::TfDsv41ToolGrammar
                && environment.get("TENSORFOLD_TOOL_GRAMMAR").is_some()
            {
                continue;
            }
            if e.differs(raw) {
                append(
                    &mut out,
                    e.name(),
                    if e.redact { "<set>" } else { raw },
                    e.class,
                    if own.is_none() {
                        e.on_with
                            .expect("served without own has on_with")
                            .name()
                    } else {
                        "env"
                    },
                    &mut found,
                );
            }
        }
    }
    if !found {
        out.push_str(" none");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct TestEnv<'a> {
        qwen: Option<&'a str>,
        all: Option<&'a str>,
        share: Option<&'a str>,
        glm_pages: Option<&'a str>,
        glm_host: Option<&'a str>,
        glm_shared: Option<&'a str>,
        dory: Option<&'a str>,
        gemma4: Option<&'a str>,
        spark25: Option<&'a str>,
        nemotron_metal: Option<&'a str>,
        kv_share: Option<&'a str>,
    }

    impl Environment for TestEnv<'_> {
        fn get(&self, name: &str) -> Option<&str> {
            match name {
                "TF_QWEN_KV_PAGES" => self.qwen,
                "TF_QWEN_KV_PAGES_ALL" => self.all,
                "TF_QWEN_KV_SHARE" => self.share,
                "TF_KV_PAGES" => self.glm_pages,
                "TF_GLM_KV_HOST" => self.glm_host,
                "TF_GLM_KV_HOST_SHARED" => self.glm_shared,
                "TF_KV_SHARE" => self.kv_share,
                "TENSORFOLD_DORY_KV_PAGES" => self.dory,
                "TENSORFOLD_GEMMA4_KV_PAGES" => self.gemma4,
                "TENSORFOLD_SPARK25_KV_PAGES" => self.spark25,
                "TF_NEMOTRON_METAL_KV_PAGES" => self.nemotron_metal,
                _ => {
                    if profile::registered(name).is_some() {
                        None
                    } else {
                        Some("fixture-secret-must-not-be-read")
                    }
                }
            }
        }
    }

    /// Mirrors `profile_line.zig:78`.
    #[test]
    fn only_applicable_allowlisted_changes_are_shown_without_claiming_all_environment_coverage() {
        let env = TestEnv {
            qwen: Some("256"),
            all: Some("1"),
            share: Some("8"),
            ..TestEnv::default()
        };
        let line = format(Profile::Stable, "qwen3_5", "cuda", &env);
        assert_eq!(
            line,
            "profile: stable; registered overrides: TF_QWEN_KV_PAGES=256 (identical, env); TF_QWEN_KV_PAGES_ALL=1 (debug, env); TF_QWEN_KV_SHARE=8 (identical, env)"
        );
        for (family, backend) in [("unknown", "cuda"), ("qwen3_5", "metal"), ("qwen3_5", "hip")] {
            assert_eq!(
                format(Profile::Stable, family, backend, &env),
                "profile: stable; registered overrides: none"
            );
        }
        let defaults = TestEnv {
            qwen: Some("00"),
            all: Some("true"),
            share: Some("+0"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "qwen3_5", "cuda", &defaults),
            "profile: stable; registered overrides: none"
        );
    }

    /// Mirrors `profile_line.zig:105`.
    #[test]
    fn glm_reports_explicit_page_policies_including_off_without_treating_auto_as_an_override() {
        for raw in [None, Some("auto")] {
            let env = TestEnv {
                glm_pages: raw,
                ..TestEnv::default()
            };
            assert_eq!(
                format(Profile::Stable, "glm5_next", "cuda", &env),
                "profile: stable; registered overrides: none"
            );
        }
        for raw in ["off", "0", "on", "1", "all", "", "false"] {
            let env = TestEnv {
                glm_pages: Some(raw),
                ..TestEnv::default()
            };
            assert_eq!(
                format(Profile::Stable, "glm5_next", "cuda", &env),
                format!(
                    "profile: stable; registered overrides: TF_KV_PAGES={raw} (identical, env)"
                )
            );
        }
        for (family, backend) in [
            ("qwen3_5", "cuda"),
            ("glm5_next", "metal"),
            ("unknown", "cuda"),
        ] {
            let env = TestEnv {
                glm_pages: Some("off"),
                ..TestEnv::default()
            };
            assert_eq!(
                format(Profile::Stable, family, backend, &env),
                "profile: stable; registered overrides: none"
            );
        }
    }

    /// Mirrors `profile_line.zig:128`.
    #[test]
    fn the_glm_host_kv_tier_is_reported_for_its_own_family_and_backend_only() {
        let env = TestEnv {
            glm_host: Some("1"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "glm5_next", "cuda", &env),
            "profile: stable; registered overrides: TF_GLM_KV_HOST=1 (identical, env)"
        );
        let both = TestEnv {
            glm_host: Some("1"),
            glm_shared: Some("1"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "glm5_next", "cuda", &both),
            "profile: stable; registered overrides: TF_GLM_KV_HOST=1 (identical, env); TF_GLM_KV_HOST_SHARED=1 (identical, env)"
        );
        for raw in ["0", "", "01", "true", " 1 "] {
            let env = TestEnv {
                glm_host: Some(raw),
                glm_shared: Some(raw),
                ..TestEnv::default()
            };
            assert_eq!(
                format(Profile::Stable, "glm5_next", "cuda", &env),
                "profile: stable; registered overrides: none"
            );
        }
        for (family, backend) in [
            ("qwen3_5", "cuda"),
            ("gemma4", "cuda"),
            ("glm5_next", "mlx"),
            ("unknown", "cuda"),
        ] {
            assert_eq!(
                format(Profile::Stable, family, backend, &both),
                "profile: stable; registered overrides: none"
            );
        }
    }

    /// Mirrors `profile_line.zig:144`.
    #[test]
    fn control_bytes_and_overlong_values_stay_bounded_on_a_single_line() {
        let raw = format!("4\n\x1b[31m\t{}", "x".repeat(200));
        let env = TestEnv {
            qwen: Some(&raw),
            ..TestEnv::default()
        };
        let line = format(Profile::Stable, "qwen3_5", "cuda", &env);
        assert!(line.contains("4\\x0a\\x1b[31m\\x09"));
        assert!(line.contains("..."));
        assert!(line.len() < 200);
        assert!(line.bytes().all(|byte| (0x20..=0x7e).contains(&byte)));
    }

    /// Mirrors `profile_line.zig:157`.
    #[test]
    fn nemotron_paging_reports_exact_off_and_all_independently_of_glms_auto_default() {
        for family in ["nemotron_h", "nemotron_h_omni"] {
            for raw in ["0", "all"] {
                let env = TestEnv {
                    glm_pages: Some(raw),
                    ..TestEnv::default()
                };
                assert_eq!(
                    format(Profile::Stable, family, "cuda", &env),
                    format!(
                        "profile: stable; registered overrides: TF_KV_PAGES={raw} (identical, env)"
                    )
                );
            }
            for raw in [
                None,
                Some(""),
                Some("1"),
                Some("on"),
                Some("off"),
                Some("auto"),
                Some("00"),
                Some("+0"),
                Some("false"),
                Some("ALL"),
                Some(" all "),
                Some("0\n"),
            ] {
                let env = TestEnv {
                    glm_pages: raw,
                    ..TestEnv::default()
                };
                assert_eq!(
                    format(Profile::Stable, family, "cuda", &env),
                    "profile: stable; registered overrides: none"
                );
            }
            for backend in ["metal", "hip", "xpu"] {
                let env = TestEnv {
                    glm_pages: Some("0"),
                    ..TestEnv::default()
                };
                assert_eq!(
                    format(Profile::Stable, family, backend, &env),
                    "profile: stable; registered overrides: none"
                );
            }
        }
    }

    struct ExtraEnv<'a> {
        name: &'a str,
        value: &'a str,
    }

    impl Environment for ExtraEnv<'_> {
        fn get(&self, name: &str) -> Option<&str> {
            if name == self.name {
                Some(self.value)
            } else {
                None
            }
        }
    }

    /// Mirrors `profile_line.zig:185`.
    #[test]
    fn new_rows_and_every_grouped_member_report_real_names_and_scoped_classes() {
        for (name, raw, family, backend, class) in [
            (
                "TENSORFOLD_KOLIBRI_KV_PAGES",
                "0",
                "kolibri1",
                "cuda",
                "arithmetic",
            ),
            ("TENSORFOLD_DORY_KV_PAGES", "", "dory", "cuda", "arithmetic"),
            (
                "GEMMA_DRAFT_BF16",
                "self_attn.q_proj",
                "gemma4",
                "metal",
                "debug",
            ),
            ("TF_ANE_COLUMNS", "3072", "qwen3_5", "metal", "experimental"),
            ("TF_PROMPT_ROWS", "128", "qwen3_5", "metal", "arithmetic"),
            (
                "TF_SLIDE_POCKET_KEY",
                "both",
                "nemotron_h",
                "metal",
                "experimental",
            ),
            (
                "TF_SLIDE_EDIT",
                "0",
                "nemotron_h",
                "metal",
                "experimental",
            ),
            (
                "TF_SLIDE_PROBE",
                "",
                "nemotron_h",
                "cuda",
                "experimental",
            ),
            (
                "TF_SLIDE_ROUTED",
                "1",
                "nemotron_h",
                "cuda",
                "experimental",
            ),
            (
                "TF_QWEN27_METAL_KV_PAGES",
                "1",
                "qwen3_5",
                "metal",
                "arithmetic",
            ),
            (
                "TF_QWEN35_METAL_KV_PAGES",
                "1",
                "qwen3_5",
                "metal",
                "arithmetic",
            ),
            (
                "TF_Q27_MTP_GPU_PICK",
                "1",
                "qwen3_5",
                "metal",
                "arithmetic",
            ),
        ] {
            let env = ExtraEnv { name, value: raw };
            let line = format(Profile::Stable, family, backend, &env);
            assert_eq!(
                line,
                format!("profile: stable; registered overrides: {name}={raw} ({class}, env)")
            );
            assert_eq!(
                format(Profile::Stable, "unknown", backend, &env),
                "profile: stable; registered overrides: none"
            );
            assert!(!line.contains("slide_learn_mode="));
        }
    }

    /// Mirrors `profile_line.zig:203`.
    #[test]
    fn qwen_cuda_does_not_advertise_nemotron_only_learning_modes() {
        for name in ["TF_SLIDE_EDIT", "TF_SLIDE_PROBE", "TF_SLIDE_ROUTED"] {
            let env = ExtraEnv { name, value: "1" };
            assert_eq!(
                format(Profile::Stable, "qwen3_5", "cuda", &env),
                "profile: stable; registered overrides: none"
            );
        }
        let env = ExtraEnv {
            name: "TF_SLIDE_POCKET_KEY",
            value: "both",
        };
        assert_eq!(
            format(Profile::Stable, "qwen3_5", "cuda", &env),
            "profile: stable; registered overrides: TF_SLIDE_POCKET_KEY=both (experimental, env)"
        );
    }

    /// Mirrors `profile_line.zig:215`.
    #[test]
    fn the_pool_page_switches_and_nemotrons_metal_paging_report_for_their_own_scopes() {
        let env = TestEnv {
            dory: Some("1"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "dory", "cuda", &env),
            "profile: stable; registered overrides: TENSORFOLD_DORY_KV_PAGES=1 (arithmetic, env)"
        );
        let env = TestEnv {
            dory: Some("0"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "dory", "cuda", &env),
            "profile: stable; registered overrides: none"
        );
        let env = TestEnv {
            gemma4: Some("0"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "gemma4", "cuda", &env),
            "profile: stable; registered overrides: TENSORFOLD_GEMMA4_KV_PAGES=0 (identical, env)"
        );
        let env = TestEnv {
            gemma4: Some("1"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "gemma4", "cuda", &env),
            "profile: stable; registered overrides: none"
        );
        let env = TestEnv {
            spark25: Some("0"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "spark2_5", "cuda", &env),
            "profile: stable; registered overrides: TENSORFOLD_SPARK25_KV_PAGES=0 (identical, env)"
        );
        let env = TestEnv {
            nemotron_metal: Some("1"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "nemotron_h", "metal", &env),
            "profile: stable; registered overrides: TF_NEMOTRON_METAL_KV_PAGES=1 (identical, env)"
        );
        assert_eq!(
            format(Profile::Stable, "nemotron_h", "cuda", &env),
            "profile: stable; registered overrides: none"
        );
    }

    struct DeepEnv<'a> {
        name: &'a str,
        raw: &'a str,
        canonical: Option<&'a str>,
    }

    impl Environment for DeepEnv<'_> {
        fn get(&self, key: &str) -> Option<&str> {
            if key == "TENSORFOLD_TOOL_GRAMMAR" {
                return self.canonical;
            }
            if key == self.name {
                Some(self.raw)
            } else {
                None
            }
        }
    }

    /// Mirrors `profile_line.zig:230`.
    #[test]
    fn every_independent_deepseek_override_is_scoped_and_paths_are_redacted() {
        let mut count: usize = 0;
        for e in &profile::ENTRIES {
            if !e.applies("deepseek_v41", "cuda") {
                continue;
            }
            count += 1;
            let env = DeepEnv {
                name: e.name(),
                raw: if e.redact {
                    "fixture-private-directory"
                } else {
                    "0"
                },
                canonical: None,
            };
            assert_eq!(
                format(Profile::Stable, "deepseek_v41", "cuda", &env),
                format!(
                    "profile: stable; registered overrides: {}={} ({}, env)",
                    e.name(),
                    if e.redact { "<set>" } else { "0" },
                    class_name(e.class)
                )
            );
            for (family, backend) in [("deepseek_v41", "metal"), ("glm5_next", "cuda")] {
                assert_eq!(
                    format(Profile::Stable, family, backend, &env),
                    "profile: stable; registered overrides: none"
                );
            }
        }
        assert_eq!(count, 21);
        let env = DeepEnv {
            name: "TF_DSV41_TOOL_GRAMMAR",
            raw: "0",
            canonical: Some("0"),
        };
        assert_eq!(
            format(Profile::Stable, "deepseek_v41", "cuda", &env),
            "profile: stable; registered overrides: none"
        );
    }

    /// Mirrors `profile_line.zig:243`.
    #[test]
    fn both_deepseek_model_type_names_report_the_same_cuda_registry_rows() {
        struct Env;
        impl Environment for Env {
            fn get(&self, name: &str) -> Option<&str> {
                if name == "TF_DSV41_OWN_PREFILL" {
                    Some("on")
                } else {
                    None
                }
            }
        }
        let canonical = format(Profile::Stable, "deepseek_v41", "cuda", &Env);
        let alias = format(Profile::Stable, "deepseek_v4", "cuda", &Env);
        assert_eq!(canonical, alias);
        assert!(alias.contains("TF_DSV41_OWN_PREFILL=on"));
        assert_eq!(
            format(Profile::Stable, "deepseek_v4", "metal", &Env),
            "profile: stable; registered overrides: none"
        );
    }

    /// Mirrors `profile_line.zig:267`.
    #[test]
    fn dorys_pages_count_as_on_from_tf_kv_share_when_tf_kv_share_turns_them_on() {
        let env = TestEnv {
            kv_share: Some("4"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "dory", "cuda", &env),
            "profile: stable; registered overrides: TF_KV_SHARE=4 (identical, env); TENSORFOLD_DORY_KV_PAGES=1 (arithmetic, TF_KV_SHARE)"
        );
        let env = TestEnv {
            kv_share: Some("4"),
            dory: Some("1"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "dory", "cuda", &env),
            "profile: stable; registered overrides: TF_KV_SHARE=4 (identical, env); TENSORFOLD_DORY_KV_PAGES=1 (arithmetic, env)"
        );
        for env in [
            TestEnv::default(),
            TestEnv {
                kv_share: Some("0"),
                ..TestEnv::default()
            },
            TestEnv {
                dory: Some("0"),
                ..TestEnv::default()
            },
            TestEnv {
                kv_share: Some("0"),
                dory: Some("0"),
                ..TestEnv::default()
            },
        ] {
            assert_eq!(
                format(Profile::Stable, "dory", "cuda", &env),
                "profile: stable; registered overrides: none"
            );
        }
        let env = TestEnv {
            kv_share: Some("4"),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "gemma4", "cuda", &env),
            "profile: stable; registered overrides: TF_KV_SHARE=4 (identical, env)"
        );
    }

    /// Mirrors `profile_line.zig:279`.
    #[test]
    fn an_empty_or_whitespace_only_tf_kv_share_does_not_turn_dorys_pages_on() {
        let env = TestEnv {
            kv_share: Some(""),
            ..TestEnv::default()
        };
        assert_eq!(
            format(Profile::Stable, "dory", "cuda", &env),
            "profile: stable; registered overrides: TF_KV_SHARE= (identical, env)"
        );
        for raw in [" ", "\t", " \t\r\n"] {
            let env = TestEnv {
                kv_share: Some(raw),
                ..TestEnv::default()
            };
            let line = format(Profile::Stable, "dory", "cuda", &env);
            assert!(!line.contains("TENSORFOLD_DORY_KV_PAGES"));
        }
    }

    /// Mirrors `profile_line.zig:287`.
    #[test]
    fn qwens_metal_paging_shows_only_for_exact_1() {
        for (name, raw) in [
            ("TF_QWEN27_METAL_KV_PAGES", "0"),
            ("TF_QWEN35_METAL_KV_PAGES", "0"),
        ] {
            let env = ExtraEnv { name, value: raw };
            assert_eq!(
                format(Profile::Stable, "qwen3_5", "metal", &env),
                "profile: stable; registered overrides: none"
            );
        }
    }
}
