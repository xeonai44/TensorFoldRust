//! A token list as Python's json.dumps writes it, "[1, 2, 3]": the text
//! every engine's token SHA is taken over.
//!
//! Port of `zig/src/core/ids_json.zig` (21 lines). Note the separator is
//! `", "` — the server's runtime-object `tokenSha` (tokens.zig:101)
//! hashes a different text, ids joined by a bare `","`, which the
//! server crate's `token_sha` carries.

/// The caller owns the text (upstream ids_json.zig:5 write).
pub fn write(ids: &[u32]) -> String {
    let mut out = String::with_capacity(ids.len() * 4 + 2);
    out.push('[');
    for (i, t) in ids.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&t.to_string());
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_json_dumps() {
        // upstream ids_json.zig's test
        assert_eq!(write(&[1, 22, 333]), "[1, 22, 333]");
        assert_eq!(write(&[]), "[]");
        assert_eq!(write(&[7]), "[7]");
    }
}
