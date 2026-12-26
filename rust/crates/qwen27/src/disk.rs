//! The 27B's kernel sources for kept states on disk: host hashing rule for the
//! texts it compiles at run time.
//!
//! Port of `zig/src/families/qwen27/disk.zig` (45 lines). `sourceHash` also
//! walks `qwen_runtime_sources`, the build-generated `kernel_sources` module
//! and `qwen27_qk_cache.source(false/true)`; `kernel_sources` is not generated
//! in this workspace, so only the generic `texts` rule and its test are ported
//! (see [`source_hash`]'s gap note).

use tensorfold_core::wyhash::Wyhash;

/// One top-level declaration as Zig's reflection returns it: a string scalar
/// (`pub const a = "..."`), a list of named file texts (`pub const files =
/// [_]F{...}`), or a type/number/other declaration the hash skips.
/// Upstream: `disk.zig:16  fn texts`.
#[derive(Clone, Copy, Debug)]
pub enum Decl<'a> {
    Text {
        name: &'a str,
        text: &'a str,
    },
    Files {
        name: &'a str,
        files: &'a [(&'a str, &'a str)],
    },
    /// A type or non-text declaration (`T`, numbers, structs): skipped.
    Skipped,
}

/// Every source text a module embeds at its top level: strings, and lists of
/// named files.
/// Upstream: `disk.zig:16  fn texts`.
pub fn texts(h: &mut Wyhash, decls: &[Decl<'_>]) {
    for d in decls {
        match d {
            Decl::Text { name, text } => {
                h.update(name.as_bytes());
                h.update(text.as_bytes());
            }
            Decl::Files { name, files } => {
                h.update(name.as_bytes());
                for (fname, text) in *files {
                    h.update(fname.as_bytes());
                    h.update(text.as_bytes());
                }
            }
            Decl::Skipped => {}
        }
    }
}

/// The 27B's own kernels and the shared sources beside them; a changed source
/// moves every disk state's identity.
/// Upstream: `disk.zig:5  pub fn sourceHash`.
///
/// Gap: the build-generated `kernel_sources` module (and `qwen27_qk_cache`)
/// is absent from the Rust workspace, so this returns `None` instead of
/// guessing an identity. [`texts`] is the ported hashing rule `sourceHash`
/// applies to those modules.
#[must_use]
pub fn source_hash() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `disk.zig:35` — a module's top-level texts and file lists are
    /// hashed, its types skipped.
    #[test]
    fn a_modules_top_level_texts_and_file_lists_are_hashed_its_types_skipped() {
        let m: &[Decl<'_>] = &[
            Decl::Text {
                name: "a",
                text: "kernel a",
            },
            Decl::Files {
                name: "files",
                files: &[("b", "kernel b")],
            },
            Decl::Skipped,
        ];
        let n: &[Decl<'_>] = &[
            Decl::Text {
                name: "a",
                text: "kernel a",
            },
            Decl::Files {
                name: "files",
                files: &[("b", "kernel B")],
            },
        ];
        let mut x = Wyhash::init(0);
        texts(&mut x, m);
        let mut y = Wyhash::init(0);
        texts(&mut y, n);
        assert_ne!(x.final_(), y.final_());
        // port-added: the skipped declaration carries no bytes
        let mut z = Wyhash::init(0);
        texts(&mut z, &[m[0], m[1]]);
        assert_eq!(x.final_(), z.final_());
        assert_eq!(source_hash(), None);
    }
}
