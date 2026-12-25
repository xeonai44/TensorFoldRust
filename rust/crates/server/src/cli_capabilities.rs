//! ``capabilities --json``: engine facts, native flags and selected
//! documented variables.
//!
//! Port of `zig/src/server/cli_capabilities.zig` (197 lines) with its 6 inline
//! capability-audit tests. The JSON layout matches upstream's spaced object
//! fields so capability audits can search either spelling.

use crate::glp_startup;
use tensorfold_core::platform::optional_libraries::Status as OptionalLibrary;
use tensorfold_core::profile::{Class, Entry, Member, Scope, Syntax};

/// One family's chat formats and decision-only formats.
///
/// Upstream: `engine_api.Family`.
#[derive(Clone, Copy, Debug)]
pub struct FamilyInfo<'a> {
    pub model_type: &'a str,
    pub formats: &'a [&'a str],
    pub decision_formats: &'a [&'a str],
}

/// What ``capabilities --json`` reports about the engine side: its version,
/// chip, backends and families.
///
/// Upstream: `cli_capabilities.zig:6  pub const Engines`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Engines<'a> {
    pub version: &'a str,
    pub chip: Option<&'a str>,
    pub kernels: Option<bool>,
    pub kernel_sms: Option<&'a [u32]>,
    pub optional_libraries: &'a [OptionalLibrary],
    pub backends: &'a [&'a str],
    pub families: &'a [FamilyInfo<'a>],
    pub p2p: Option<&'a str>,
}

fn json_text(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".into())
}

fn syntax_name(s: Syntax) -> &'static str {
    match s {
        Syntax::Count => "count",
        Syntax::One => "one",
        Syntax::Auto => "auto",
        Syntax::Present => "present",
        Syntax::NotZero => "not_zero",
    }
}

fn class_name(c: Class) -> &'static str {
    match c {
        Class::Identical => "identical",
        Class::Arithmetic => "arithmetic",
        Class::Experimental => "experimental",
        Class::Debug => "debug",
    }
}

fn strings(values: &[&str]) -> serde_json::Value {
    serde_json::Value::Array(
        values
            .iter()
            .map(|s| serde_json::Value::String((*s).to_string()))
            .collect(),
    )
}

fn scope_value(s: &Scope) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    o.insert("backend".into(), serde_json::Value::String(s.backend.into()));
    o.insert("families".into(), strings(s.families));
    serde_json::Value::Object(o)
}

fn member_value(m: &Member) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    o.insert("name".into(), serde_json::Value::String(m.name.into()));
    o.insert(
        "syntax".into(),
        serde_json::Value::String(syntax_name(m.syntax).into()),
    );
    o.insert(
        "families".into(),
        m.families.map_or(serde_json::Value::Null, strings),
    );
    serde_json::Value::Object(o)
}

fn entry_value(e: &Entry) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    o.insert("id".into(), serde_json::Value::String(e.name().into()));
    o.insert(
        "members".into(),
        e.members.map_or(serde_json::Value::Null, |list| {
            serde_json::Value::Array(list.iter().map(member_value).collect())
        }),
    );
    o.insert(
        "scopes".into(),
        e.scopes.map_or(serde_json::Value::Null, |list| {
            serde_json::Value::Array(list.iter().map(scope_value).collect())
        }),
    );
    o.insert(
        "report_values".into(),
        e.report_values
            .map_or(serde_json::Value::Null, strings),
    );
    o.insert("redact".into(), serde_json::Value::Bool(e.redact));
    o.insert("families".into(), strings(e.families));
    o.insert(
        "backend".into(),
        serde_json::Value::String(e.backend.into()),
    );
    o.insert(
        "class".into(),
        serde_json::Value::String(class_name(e.class).into()),
    );
    o.insert(
        "effect".into(),
        serde_json::Value::String(e.effect.into()),
    );
    o.insert(
        "evidence".into(),
        serde_json::Value::String(e.evidence.into()),
    );
    o.insert(
        "syntax".into(),
        serde_json::Value::String(syntax_name(e.syntax).into()),
    );
    o.insert(
        "stable".into(),
        e.stable.map_or(serde_json::Value::Null, |s| {
            serde_json::Value::String(s.into())
        }),
    );
    o.insert(
        "on_with".into(),
        e.on_with.map_or(serde_json::Value::Null, |w| {
            serde_json::Value::String(tensorfold_core::profile::entry(w).name().into())
        }),
    );
    serde_json::Value::Object(o)
}

fn optional_library_value(s: &OptionalLibrary) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    o.insert("name".into(), serde_json::Value::String(s.name.into()));
    o.insert("feature".into(), serde_json::Value::String(s.feature.into()));
    o.insert("soname".into(), serde_json::Value::String(s.soname.into()));
    o.insert("found".into(), serde_json::Value::Bool(s.found));
    o.insert("install".into(), serde_json::Value::String(s.install.into()));
    o.insert(
        "usable".into(),
        s.usable.map_or(serde_json::Value::Null, serde_json::Value::Bool),
    );
    o.insert(
        "problem".into(),
        s.problem
            .as_ref()
            .map_or(serde_json::Value::Null, |p| serde_json::Value::String(p.clone())),
    );
    serde_json::Value::Object(o)
}

/// Native flags and selected supported variables; env is non-exhaustive,
/// profiles lists registered switches.
///
/// Upstream: `cli_capabilities.zig:19  pub fn capabilities`.
///
/// # Errors
/// The writer's error (the string writer here is infallible).
pub fn capabilities(out: &mut String, e: &Engines<'_>) -> Result<(), std::fmt::Error> {
    capabilities_for(out, e, glp_startup::STEERS)
}

/// As `capabilities`, with `steers` naming whether this build serves the
/// flags only a steering build accepts.
///
/// Upstream: `cli_capabilities.zig:24  pub fn capabilitiesFor`.
pub fn capabilities_for(
    out: &mut String,
    e: &Engines<'_>,
    steers: bool,
) -> Result<(), std::fmt::Error> {
    use std::fmt::Write as _;
    let _ = write!(
        out,
        "{{\"schema\": 1, \"engine\": \"zig\", \"version\": {}, \"chip\": ",
        json_text(e.version)
    );
    match e.chip {
        Some(c) => {
            let _ = write!(out, "{}", json_text(c));
        }
        None => out.push_str("null"),
    }
    out.push_str(", \"backends\": [");
    for (i, b) in e.backends.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{}", json_text(b));
    }
    out.push_str("], \"families\": {");
    for (i, fam) in e.families.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{}: [", json_text(fam.model_type));
        for (j, fmt) in fam.formats.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", json_text(fmt));
        }
        out.push(']');
    }
    out.push_str("}, \"decisions\": {");
    let mut listed = false;
    for fam in e.families {
        if fam.decision_formats.is_empty() {
            continue;
        }
        if listed {
            out.push_str(", ");
        }
        listed = true;
        let _ = write!(out, "{}: [", json_text(fam.model_type));
        for (j, fmt) in fam.decision_formats.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", json_text(fmt));
        }
        out.push(']');
    }
    out.push_str("}, \"serve\": {\"flags\": {");
    let mut first = true;
    for flag in crate::cli::flags() {
        if !flag.native || (!flag.advertised && !steers) {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        let _ = write!(out, "{}: {{", json_text(flag.name));
        let values = flag.native_values.unwrap_or(flag.choices);
        if !values.is_empty() {
            out.push_str("\"values\": [");
            for (j, v) in values.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{}", json_text(v));
            }
            out.push(']');
        }
        out.push('}');
    }
    out.push_str("}}, \"env\": [");
    for (i, name) in crate::cli::env().iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{}", json_text(name));
    }
    out.push_str("], \"optional_libraries\": ");
    let libs: Vec<serde_json::Value> = e
        .optional_libraries
        .iter()
        .map(optional_library_value)
        .collect();
    out.push_str(&serde_json::to_string(&libs).unwrap_or_else(|_| "[]".into()));
    out.push_str(", \"profiles\": ");
    let mut profiles = serde_json::Map::new();
    profiles.insert("default".into(), serde_json::Value::String("stable".into()));
    profiles.insert(
        "available".into(),
        serde_json::Value::Array(vec![serde_json::Value::String("stable".into())]),
    );
    profiles.insert(
        "registered_switches".into(),
        serde_json::Value::Array(
            tensorfold_core::profile::ENTRIES
                .iter()
                .map(entry_value)
                .collect(),
        ),
    );
    out.push_str(
        &serde_json::to_string(&serde_json::Value::Object(profiles))
            .unwrap_or_else(|_| "{}".into()),
    );
    if let Some(sms) = e.kernel_sms {
        out.push_str(", \"kernels\": ");
        out.push_str(&serde_json::to_string(&e.kernels).unwrap_or_else(|_| "null".into()));
        out.push_str(", \"kernel_sms\": ");
        out.push_str(&serde_json::to_string(sms).unwrap_or_else(|_| "[]".into()));
    }
    out.push_str(", \"token_stream_versions\": ");
    out.push_str(
        &serde_json::to_string(&crate::token_stream::VERSIONS).unwrap_or_else(|_| "[1]".into()),
    );
    out.push_str(", \"tfq3_row_signs\": ");
    out.push_str(
        &serde_json::to_string(&serde_json::json!({
            "magic": "TRS1",
            "offset": 32,
            "absolute": 1,
            "unmarked": 0,
            "glm_nonmoe_unmarked_max_rows": 16384,
            "refusal_scope": "glm.nonmoe.tffpw"
        }))
        .unwrap_or_else(|_| "{}".into()),
    );
    if let Some(p) = e.p2p {
        let _ = write!(out, ", \"p2p\": {p}");
    }
    out.push_str("}\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps() -> String {
        let mut out = String::new();
        capabilities(&mut out, &Engines { version: "test", ..Engines::default() }).unwrap();
        out
    }

    /// Upstream: `cli_capabilities.zig:66  test "capability audit: environment list is a subset beside the complete profile registry"`.
    #[test]
    fn capability_audit_environment_list_is_a_subset_beside_the_complete_profile_registry() {
        let out = caps();
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let env = parsed["env"].as_array().unwrap();
        let entries = parsed["profiles"]["registered_switches"].as_array().unwrap();
        assert_eq!(entries.len(), tensorfold_core::profile::ENTRIES.len());
        let mut additional = 0usize;
        for (value, row) in entries.iter().zip(tensorfold_core::profile::ENTRIES.iter()) {
            let name = value["id"].as_str().unwrap();
            assert_eq!(name, row.name());
            let listed = env.iter().any(|v| v.as_str() == Some(name));
            if !listed {
                additional += 1;
            }
        }
        assert!(additional > 0);
    }

    /// Upstream: `cli_capabilities.zig:84  test "capability audit: environment declares every variable serve reads"`.
    #[test]
    fn capability_audit_environment_declares_every_variable_serve_reads() {
        use tensorfold_core::environment::Scope;
        let listed = crate::cli::env();
        for r in tensorfold_core::environment_rules::STOCK_RULES.iter() {
            if r.scope != Scope::Common {
                continue;
            }
            assert!(listed.contains(&r.name), "env misses {}", r.name);
        }
        for name in [
            "TENSORFOLD_LOG_TIME",
            "TENSORFOLD_TOOL_GRAMMAR",
            "TF_DSV41_TOOL_GRAMMAR",
            "TF_GLM_WORLD",
            "TF_GLM_CLEAR_THINKING",
            "TF_DSV41_SCHEMA_PROMPT",
            "TF_SLIDE_TAKE_OUT_CHECK",
        ] {
            assert!(listed.contains(&name), "env misses {name}");
        }
    }

    /// Upstream: `cli_capabilities.zig:99  test "capability audit: decision-only formats are listed apart from the formats a family chats in"`.
    #[test]
    fn capability_audit_decision_only_formats_are_listed_apart_from_the_formats_a_family_chats_in() {
        let families = [
            FamilyInfo { model_type: "plain", formats: &["mlx-q4g64"], decision_formats: &[] },
            FamilyInfo { model_type: "decides", formats: &["mlx-q4g64"], decision_formats: &["bf16"] },
        ];
        let mut out = String::new();
        capabilities(
            &mut out,
            &Engines { version: "test", families: &families, ..Engines::default() },
        )
        .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let chat = parsed["families"]["decides"].as_array().unwrap();
        assert_eq!(chat.len(), 1);
        assert_eq!(chat[0], "mlx-q4g64");
        let decisions = parsed["decisions"].as_object().unwrap();
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions["decides"][0], "bf16");
        let mut empty = String::new();
        capabilities(&mut empty, &Engines { version: "test", ..Engines::default() }).unwrap();
        let none: serde_json::Value = serde_json::from_str(&empty).unwrap();
        assert_eq!(none["decisions"].as_object().unwrap().len(), 0);
    }

    /// Upstream: `cli_capabilities.zig:123  test "capability audit: environment table omits dead readers and slide metadata names its members"`.
    #[test]
    fn capability_audit_environment_table_omits_dead_readers_and_slide_metadata_names_its_members() {
        let out = caps();
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let env = parsed["env"].as_array().unwrap();
        for value in env {
            let s = value.as_str().unwrap();
            assert_ne!(s, "TENSORFOLD_NO_UPDATE_CHECK");
            assert_ne!(s, "HF_HUB_OFFLINE");
        }
        let rows = parsed["profiles"]["registered_switches"].as_array().unwrap();
        let mut groups = 0usize;
        for row in rows {
            if row["id"] != "slide_learn_mode" {
                continue;
            }
            groups += 1;
            assert_eq!(row["class"], "experimental");
            assert_eq!(row["members"].as_array().unwrap().len(), 4);
            assert_eq!(row["scopes"].as_array().unwrap().len(), 2);
            assert!(row["stable"].is_null());
        }
        assert_eq!(groups, 1);
    }

    /// Upstream: `cli_capabilities.zig:152  test "capability audit: a flag a build only refuses is not advertised"`.
    #[test]
    fn capability_audit_a_flag_a_build_only_refuses_is_not_advertised() {
        let steers = glp_startup::STEERS;
        let mut without = String::new();
        capabilities_for(&mut without, &Engines { version: "test", ..Engines::default() }, false).unwrap();
        assert_eq!(
            steers,
            without.contains("\"--glp\":")
        );
        let mut serving = String::new();
        capabilities_for(&mut serving, &Engines { version: "test", ..Engines::default() }, true).unwrap();
        assert!(serving.contains("\"--glp\":"));
        let real = caps();
        assert_eq!(steers, real.contains("\"--glp\":"));
    }

    /// Upstream: `cli_capabilities.zig:170  test "TFQ3 row signs: capabilities describe ABSOLUTE and the unmarked row limit"`.
    #[test]
    fn tfq3_row_signs_capabilities_describe_absolute_and_the_unmarked_row_limit() {
        let out = caps();
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let decl = &parsed["tfq3_row_signs"];
        assert_eq!(decl["magic"], "TRS1");
        assert_eq!(decl["refusal_scope"], "glm.nonmoe.tffpw");
        assert_eq!(decl["absolute"], 1);
        assert_eq!(decl["glm_nonmoe_unmarked_max_rows"], 16384);
    }
}
