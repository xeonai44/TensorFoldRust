//! Geometry adapters fail closed if a maintained kernel's source boundary
//! moves.
//!
//! Port of `zig/src/families/flashnext/geometry_source.zig` (57 lines): the
//! source-text walks the control sources use to splice a kernel's
//! declaration, each refusing when its boundary is not exactly where the
//! maintained source expects.

/// The adapter's one refusal (upstream's `error.HybridGeometrySourceChanged`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridGeometrySourceChanged;

impl std::fmt::Display for HybridGeometrySourceChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HybridGeometrySourceChanged")
    }
}

impl std::error::Error for HybridGeometrySourceChanged {}

/// Replace `before` with `after`, requiring exactly one occurrence
/// (upstream geometry_source.zig:3 once).
pub fn once(source: &str, before: &str, after: &str) -> Result<String, HybridGeometrySourceChanged> {
    if source.matches(before).count() != 1 {
        return Err(HybridGeometrySourceChanged);
    }
    Ok(source.replacen(before, after, 1))
}

/// Preserve a declaration's intended reservation; refuse a conflicting one
/// rather than compiling duplicates (upstream geometry_source.zig:9
/// reserve).
pub fn reserve(
    source: &str,
    marker: &str,
    threads: usize,
) -> Result<String, HybridGeometrySourceChanged> {
    if source.matches(marker).count() != 1 {
        return Err(HybridGeometrySourceChanged);
    }
    let at = source.find(marker).expect("counted once");
    // the last of "{};" before the marker: the declaration's boundary
    let boundary = source[..at].rfind(['{', '}', ';']);
    let start = boundary.map(|i| i + 1).unwrap_or(0);
    let prefix = &source[start..at];
    let existing = prefix.matches("max_total_threads_per_threadgroup").count();
    let attribute = format!("[[max_total_threads_per_threadgroup({threads})]]");
    if existing != 0 {
        if existing == 1 && prefix.matches(&attribute).count() == 1 {
            return Ok(source.to_string());
        }
        return Err(HybridGeometrySourceChanged);
    }
    let mut out = String::with_capacity(source.len() + attribute.len() + 1);
    out.push_str(&source[..at]);
    out.push_str(&attribute);
    out.push(' ');
    out.push_str(&source[at..]);
    Ok(out)
}

/// One whole function's text, from its line's start through its closing
/// brace (upstream geometry_source.zig:29 function).
pub fn function<'a>(
    source: &'a str,
    name: &str,
) -> Result<&'a str, HybridGeometrySourceChanged> {
    let at = source.find(name).ok_or(HybridGeometrySourceChanged)?;
    if source[at + name.len()..].contains(name) {
        return Err(HybridGeometrySourceChanged);
    }
    let start = source[..at].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let open = source[at..]
        .find('{')
        .map(|i| at + i)
        .ok_or(HybridGeometrySourceChanged)?;
    let mut depth: usize = 1;
    let mut end = open + 1;
    let bytes = source.as_bytes();
    while end < source.len() && depth > 0 {
        if bytes[end] == b'{' {
            depth += 1;
        }
        if bytes[end] == b'}' {
            depth -= 1;
        }
        end += 1;
    }
    if depth != 0 {
        return Err(HybridGeometrySourceChanged);
    }
    Ok(&source[start..end])
}

/// The declaration enclosing `name`'s marker inside its function
/// (upstream geometry_source.zig:44 declaration).
fn declaration<'a>(
    source: &'a str,
    name: &str,
    marker: &str,
) -> Result<&'a str, HybridGeometrySourceChanged> {
    let body = function(source, name)?;
    let at = body.find(marker).ok_or(HybridGeometrySourceChanged)?;
    let base = body.as_ptr() as usize - source.as_ptr() as usize;
    let boundary = source[..base + at].rfind(['{', '}', ';']);
    let start = boundary.map(|i| i + 1).unwrap_or(0);
    Ok(&source[start..base + body.len()])
}

/// Validate the whole original declaration, then emit today's canonical
/// single-line reservation (upstream geometry_source.zig:54
/// reservedFunction).
pub fn reserved_function(
    source: &str,
    name: &str,
    marker: &str,
    threads: usize,
) -> Result<String, HybridGeometrySourceChanged> {
    let checked = reserve(declaration(source, name, marker)?, marker, threads)?;
    reserve(function(&checked, name)?, marker, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KERNEL: &str = "[[kernel]] void k(device float* x [[buffer(0)]]) {\n  if (t < n) {\n    x[t] = 1;\n  }\n}\nvoid other() {}\n";

    #[test]
    fn the_once_walk_replaces_the_single_occurrence() {
        assert_eq!(once("a b a", "b", "c"), Ok("a c a".into()));
        assert_eq!(once("a a", "a", "b"), Err(HybridGeometrySourceChanged));
        assert_eq!(once("a", "z", "b"), Err(HybridGeometrySourceChanged));
    }

    #[test]
    fn the_reservation_splices_once_and_preserves_a_matching_one() {
        let marker = "x[t] = 1;";
        let out = reserve(KERNEL, marker, 128).unwrap();
        assert!(out.contains("[[max_total_threads_per_threadgroup(128)]] x[t] = 1;"));
        // a matching reservation stays as it is
        assert_eq!(reserve(&out, marker, 128), Ok(out.clone()));
        // a conflicting one refuses
        assert_eq!(reserve(&out, marker, 64), Err(HybridGeometrySourceChanged));
        // the marker must be unique
        assert_eq!(reserve("m m", "m", 1), Err(HybridGeometrySourceChanged));
    }

    #[test]
    fn the_function_walk_returns_the_whole_body_and_refuses_ambiguity() {
        let body = function(KERNEL, "void k(").unwrap();
        assert!(body.starts_with("[[kernel]] void k("));
        assert!(body.trim_end().ends_with('}'));
        assert_eq!(function(KERNEL, "void other(").unwrap(), "void other() {}");
        assert_eq!(function(KERNEL, "missing"), Err(HybridGeometrySourceChanged));
        assert_eq!(function("x x", "x"), Err(HybridGeometrySourceChanged));
        assert_eq!(function("void broken() {", "broken"), Err(HybridGeometrySourceChanged));
    }

    #[test]
    fn the_reserved_function_validates_the_declaration_then_emits_the_canonical_line() {
        // the real callers' shape: the marker precedes the kernel name
        // (metal_ple.zig:17), so the enclosing declaration holds both
        const MARKED: &str =
            "[[kernel]] void long_name(device float* x [[buffer(0)]]) {\n  x[0] = 1;\n}\n";
        let out = reserved_function(MARKED, "long_name", "[[kernel]]", 128).unwrap();
        assert!(out.starts_with("[[max_total_threads_per_threadgroup(128)]] [[kernel]] void long_name"));
        // idempotent: the canonical line validates as already reserved
        assert_eq!(
            reserved_function(&out, "long_name", "[[kernel]]", 128),
            Ok(out.clone())
        );
        // a conflicting count refuses
        assert_eq!(
            reserved_function(&out, "long_name", "[[kernel]]", 64),
            Err(HybridGeometrySourceChanged)
        );
        // a missing name refuses
        assert_eq!(
            reserved_function(MARKED, "absent", "[[kernel]]", 1),
            Err(HybridGeometrySourceChanged)
        );
    }
}
