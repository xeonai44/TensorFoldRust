//! Width specialization shared by the prompt-weight loaders and source
//! compiler gate.
//!
//! Port of `zig/src/core/qmmw_source.zig` (5 lines).

/// The kernel source with its width and group defined ahead of the body
/// (upstream qmmw_source.zig:4 source; the port returns the owned text).
pub fn source(body: &[u8], bits: u8, group: u16) -> Vec<u8> {
    let mut out = format!("#define WB {bits}\n#define WG {group}\n").into_bytes();
    out.extend_from_slice(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_carries_the_width_defines_first() {
        let got = source(b"op;", 4, 64);
        assert_eq!(got, b"#define WB 4\n#define WG 64\nop;");
    }
}
