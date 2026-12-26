//! CPU regression for the required Qwen tool grammar's structural-tag JSON.
//!
//! Port of `zig/src/server/grammar_real_budget_host.zig` (136 lines, 6 tests).
//! Test 1 is ported here: it builds the structural_tag JSON for parallel
//! true/false and parses it back.
//!
//! Gaps, not faked: tests 2–5 in upstream open libtfgrammar through the FFI
//! fixture with an external real Qwen3.8 tokenizer supplied by a Zig build
//! option (`grammar_real_fixture.zig`). Neither the FFI fixture nor the real
//! tokenizer checkpoint exists in this port, so those tests are not ported.
//! Test 6 (`actual server helper emits distinct 400s and keeps legacy status
//! fallback`) is already mirrored by
//! `grammar_budget::tests::the_server_helper_emits_distinct_400s_and_keeps_legacy_status_fallback`
//! in `grammar_budget.rs`.

/// The two offered tools: weather and clock.
///
/// Upstream: `grammar_real_budget_host.zig:7  const offered`.
pub const OFFERED: &str = r#"[{"type":"function","function":{"name":"weather","description":"Get a weather forecast","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false}}},{"type":"function","function":{"name":"clock","description":"Read local time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}},"required":["timezone"],"additionalProperties":false}}}]"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_grammar::{build, Style};
    use serde_json::{json, Value};

    /// Upstream: `grammar_real_budget_host.zig:11  test "real grammar budget: export the actual required Qwen tool grammar for both parallel settings"`.
    #[test]
    fn real_grammar_budget_exports_the_actual_required_qwen_tool_grammar_for_both_parallel_settings() {
        let tools: Vec<Value> = serde_json::from_str(OFFERED).expect("offered tools parse");
        for parallel in [true, false] {
            let text = build(Style::Xml, &tools, parallel);
            let parsed: Value = serde_json::from_str(&text).expect("structural tag parses");
            assert_eq!(parsed["type"], "structural_tag");
            let input = json!({
                "name": if parallel { "required_tools" } else { "required_tools_single" },
                "kind": 5,
                "text": text,
            });
            eprintln!("REAL_BUDGET_INPUT {input}");
        }
    }
}
