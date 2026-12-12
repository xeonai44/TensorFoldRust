//! The two-column geometry's fixed K loop, derived from the captured source
//! without changing other instances.
//!
//! Port of `zig/src/families/nemotron/geo_source.zig` (30 lines). Upstream
//! does this at comptime and fails the build; the port does it at run time and
//! panics on the same captured-source mismatches.

fn replace(text: &str, from: &str, to: &str) -> String {
    text.replace(from, to)
}

/// A separate kernel template for RPS=2; the captured kernel and every other
/// geometry remain intact.
///
/// Upstream: `geo_source.zig:14  pub fn body`.
///
/// # Panics
/// When the captured template's threadgroup reservation or K loop is not the
/// one this rewrite expects (upstream's `@compileError`).
pub fn body(source: &str, function: &str) -> String {
    let start = source
        .find("template <int K, int GS, int RPS>")
        .expect("the captured template header");
    let end = source
        .find("\ntemplate [[host_name")
        .expect("the captured template end");
    let rows = replace(&source[start..end], "tf_rowdot", "tf_geo_rowdot");
    let named = replace(&rows, function, "tf_geo_experts");
    let attribute = "[[max_total_threads_per_threadgroup(SG * 32)]]\n";
    let bounded = if named.matches("max_total_threads_per_threadgroup").count() == 1
        && named
            .matches(&format!("{attribute}[[kernel]] void "))
            .count()
            == 1
    {
        named
    } else if named.matches("max_total_threads_per_threadgroup").count() == 0 {
        replace(
            &named,
            "[[kernel]] void ",
            &format!("{attribute}[[kernel]] void "),
        )
    } else {
        panic!("captured geometry threadgroup reservation changed");
    };
    let kloop = "  for (int k0 = 0; k0 < FULL; k0 += 512) {";
    assert_eq!(
        bounded.matches(kloop).count(),
        1,
        "captured geometry K loop changed"
    );
    let unrolled = format!("  #pragma clang loop unroll(full)\n{kloop}");
    format!("\n{}\n", replace(&bounded, kloop, &unrolled))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "before\ntemplate <int K, int GS, int RPS>\n  tf_rowdot(a);\n  kernel_fn(b);\n  for (int k0 = 0; k0 < FULL; k0 += 512) {\n  }\n  [[kernel]] void run() {}\ntemplate [[host_name(\"x\")]] void other() {}\nafter";

    /// Upstream has no walk for this file; this one pins the rename, the
    /// attribute insertion, the unroll pragma and the surrounding newlines.
    #[test]
    fn the_captured_template_is_renamed_bounded_and_unrolled() {
        let out = body(SOURCE, "kernel_fn");
        assert!(out.contains("tf_geo_rowdot(a);"));
        assert!(out.contains("tf_geo_experts(b);"));
        assert!(
            out.contains("[[max_total_threads_per_threadgroup(SG * 32)]]\n[[kernel]] void run()")
        );
        assert!(out.contains("  #pragma clang loop unroll(full)\n  for (int k0"));
        assert!(out.starts_with('\n'));
        assert!(out.ends_with('\n'));
        assert!(!out.contains("before"));
        assert!(!out.contains("after"));
    }

    /// An already-bounded template is left alone rather than bounded twice.
    #[test]
    fn an_already_bounded_template_is_unchanged() {
        let source = "template <int K, int GS, int RPS>\n  some_fn();\n  [[max_total_threads_per_threadgroup(SG * 32)]]\n[[kernel]] void run() {}\n  for (int k0 = 0; k0 < FULL; k0 += 512) {\n  }\ntemplate [[host_name(\"x\")]] void other() {}";
        let out = body(source, "some_fn");
        assert_eq!(out.matches("max_total_threads_per_threadgroup").count(), 1);
        assert!(out.contains("tf_geo_experts();"));
    }

    /// The captured-source mismatches fail loudly, as upstream's compile errors do.
    #[test]
    #[should_panic(expected = "threadgroup reservation changed")]
    fn a_reserved_attribute_twice_is_refused() {
        let source = "template <int K, int GS, int RPS>\n  [[max_total_threads_per_threadgroup(SG * 32)]]\n[[kernel]] void a() {}\n  [[max_total_threads_per_threadgroup(SG * 32)]]\n[[kernel]] void b() {}\n  for (int k0 = 0; k0 < FULL; k0 += 512) {\n  }\ntemplate [[host_name(\"x\")]] void other() {}";
        body(source, "some_fn");
    }

    #[test]
    #[should_panic(expected = "K loop changed")]
    fn a_changed_k_loop_is_refused() {
        let source = "template <int K, int GS, int RPS>\n  x();\n[[kernel]] void run() {}\ntemplate [[host_name(\"x\")]] void other() {}";
        body(source, "x");
    }

    #[test]
    #[should_panic(expected = "template header")]
    fn a_missing_header_is_refused() {
        body("nothing", "x");
    }
}
