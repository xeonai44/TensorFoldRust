//! Checked text edits of the shape adapters: `geometry_source.zig`'s
//! rules, in a file the engine module can import.
//!
//! Port of `zig/src/families/flashnext/shape_edit.zig` (24 lines).

use crate::geometry_source::HybridGeometrySourceChanged;

/// `before` must occur exactly once in `source`; a moved or repeated
/// boundary is refused, never compiled around (upstream shape_edit.zig:5
/// once).
pub fn once(
    source: &str,
    before: &str,
    after: &str,
) -> Result<String, HybridGeometrySourceChanged> {
    if source.matches(before).count() != 1 {
        return Err(HybridGeometrySourceChanged);
    }
    Ok(source.replacen(before, after, 1))
}

/// The one function whose text holds `name`: from the start of its line
/// through its closing brace (upstream shape_edit.zig:11 function).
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
        match bytes[end] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        end += 1;
    }
    if depth != 0 {
        return Err(HybridGeometrySourceChanged);
    }
    Ok(&source[start..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_edits_are_checked_like_the_geometry_sources() {
        assert_eq!(once("a b a", "b", "c").unwrap(), "a c a");
        assert!(once("a a", "a", "b").is_err());
        let text = "x\nvoid f() { if (t) { y; } }\nvoid g() {}\n";
        assert_eq!(function(text, "void f(").unwrap(), "void f() { if (t) { y; } }");
        assert!(function(text, "missing").is_err());
        assert!(function("x x", "x").is_err());
        assert!(function("void broken() {", "broken").is_err());
    }
}
