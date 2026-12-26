//! Tree windows in the lone engine's GPU rounds: a root, the head's chain
//! (rows 1..a) and a branch from the root.
//!
//! Port of `zig/src/families/flashnext/tree.zig:1-443`'s host parts: the tree
//! tables, the recorded-kernel patch texts, the feed parser and the three
//! inline tests. The Metal `Tree` pipelines and dispatches (`tree.zig:228-393`)
//! are not launched here.

use crate::sources::MAXR;

/// Ints a row takes in the table: parent (-1 at the root), depth, then its
/// ancestor row at each depth 0..depth (tree.zig:14 STRIDE).
pub const STRIDE: usize = 18;
/// Arena words the tree accept writes: the kept path, then path[keep - 1] + 1,
/// the old cache length and keep (tree.zig:16-19).
pub const AR_PATH: usize = 580;
pub const AR_LAST: usize = 596;
pub const AR_TOLD: usize = 597;
pub const AR_KEEP: usize = 598;
/// A branch draft no reply holds (a vision marker), for rows without a guess
/// (tree.zig:21 NONE).
pub const NONE: u32 = 248_053;

/// The table of a root, a chain of `a` rows from it, then a branch of `b` rows
/// from the root (tree.zig:24 table).
#[must_use]
pub fn table(a: usize, b: usize) -> [i32; MAXR * STRIDE] {
    let mut t = [0i32; MAXR * STRIDE];
    t[0] = -1;
    for r in 1..a + 1 {
        t[r * STRIDE] = (r - 1) as i32;
        t[r * STRIDE + 1] = r as i32;
        for k in 0..r + 1 {
            t[r * STRIDE + 2 + k] = k as i32;
        }
    }
    for k in 1..b + 1 {
        let r = a + k;
        t[r * STRIDE] = if k == 1 { 0 } else { (r - 1) as i32 };
        t[r * STRIDE + 1] = k as i32;
        for j in 1..k + 1 {
            t[r * STRIDE + 2 + j] = (a + j) as i32;
        }
    }
    t
}

/// The table of a root, a chain of `a` rows from it, then `k` siblings of the
/// chain row at each depth 1..a (tree.zig:42 siblingTable).
#[must_use]
pub fn sibling_table(a: usize, k: usize) -> [i32; MAXR * STRIDE] {
    let mut t = table(a, 0);
    for d in 1..a + 1 {
        for i in 1..k + 1 {
            let r = a + (d - 1) * k + i;
            t[r * STRIDE] = (d - 1) as i32;
            t[r * STRIDE + 1] = d as i32;
            for j in 0..d {
                t[r * STRIDE + 2 + j] = j as i32;
            }
            t[r * STRIDE + 2 + d] = r as i32;
        }
    }
    t
}

/// A recorded attention part: window keys read at their row's ancestor slot
/// (tree.zig:203 attn_edits).
pub const ATTN_EDITS: [(&str, &str); 2] = [
    (
        "  device float* PM [[buffer(10)]],\n",
        "  device float* PM [[buffer(10)]],\n  const device int* TREE [[buffer(11)]],\n  const device int* TBASE [[buffer(12)]],\n",
    ),
    (
        "    const size_t key = size_t(sparse ? ids[j] : j) * D;\n",
        "    int kj = sparse ? ids[j] : j;\n    if (kj >= TBASE[0]) kj = TBASE[0] + TREE[r * 18 + 2 + (kj - TBASE[0])];\n    const size_t key = size_t(kj) * D;\n",
    ),
];

/// The recorded PLE conv: tap j of a row at depth d reads the tail
/// (d - 9 + 3 j < 0) or that ancestor's normed row (tree.zig:209 conv_edits).
pub const CONV_EDITS: [(&str, &str); 3] = [
    (
        "[[kernel]]",
        "inline int fz_tree_cin(const device int* T, int r, int j) {\n  const int pos = T[r * 18 + 1] - 9 + 3 * j;\n  return pos < 0 ? 9 + pos : 9 + T[r * 18 + 2 + pos];\n}\n[[kernel]]",
    ),
    (
        "  device bfloat16_t* HOUT [[buffer(4)]],\n",
        "  device bfloat16_t* HOUT [[buffer(4)]],\n  const device int* TREE [[buffer(5)]],\n",
    ),
    (
        "float(CIN[size_t(r + DIL * j) * W + c])",
        "float(CIN[size_t(fz_tree_cin(TREE, r, j)) * W + c])",
    ),
];

/// Why a recorded kernel text refused the tree patch (tree.zig:216's
/// `error.KernelPatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeError {
    KernelPatch,
    BadFeed,
    TreeShape,
}

impl std::fmt::Display for TreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TreeError::KernelPatch => "KernelPatch",
            TreeError::BadFeed => "BadFeed",
            TreeError::TreeShape => "TreeShape",
        })
    }
}

impl std::error::Error for TreeError {}

/// `text` with each edit's old text, present exactly once, replaced
/// (tree.zig:216 patch).
///
/// # Errors
/// [`TreeError::KernelPatch`] when an edit's old text does not occur exactly
/// once in the running text.
pub fn patch(text: &str, edits: &[(&str, &str)]) -> Result<String, TreeError> {
    let mut out = text.to_string();
    for (old, new) in edits {
        if out.matches(old).count() != 1 {
            return Err(TreeError::KernelPatch);
        }
        out = out.replace(old, new);
    }
    Ok(out)
}

/// The guesses for one prompt: the branch's drafts at each reply position
/// (tree.zig:224 Entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub prompt: Vec<u32>,
    pub guesses: Vec<u32>,
}

/// Feed text: the number of prompts, then each prompt's ids and its guesses a
/// reply position, as count-led lists (tree.zig:394 parse).
///
/// # Errors
/// [`TreeError::BadFeed`] on a malformed list or token.
pub fn parse(text: &str) -> Result<Vec<Entry>, TreeError> {
    let mut it = text.split_whitespace();
    let n: usize = it
        .next()
        .ok_or(TreeError::BadFeed)?
        .parse()
        .map_err(|_| TreeError::BadFeed)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut lists: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for list in &mut lists {
            let k: usize = it
                .next()
                .ok_or(TreeError::BadFeed)?
                .parse()
                .map_err(|_| TreeError::BadFeed)?;
            list.reserve(k);
            for _ in 0..k {
                let v: u32 = it
                    .next()
                    .ok_or(TreeError::BadFeed)?
                    .parse()
                    .map_err(|_| TreeError::BadFeed)?;
                list.push(v);
            }
        }
        let [prompt, guesses] = lists;
        out.push(Entry { prompt, guesses });
    }
    Ok(out)
}

/// The shape check `init` applies to a tree of a chain `a` and branch `b`, or
/// `sib` siblings a depth (tree.zig:367).
///
/// # Errors
/// [`TreeError::TreeShape`] for an empty chain or branch, more than [`MAXR`]
/// rows, or an inconsistent sibling count.
pub fn check_shape(a: usize, b: usize, sib: usize) -> Result<(), TreeError> {
    if a == 0 || b == 0 || 1 + a + b > MAXR || (sib > 0 && (b != a * sib || sib > 4)) {
        return Err(TreeError::TreeShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors tree.zig:410.
    #[test]
    fn a_two_branch_tree_the_chains_rows_then_the_branch_from_the_root() {
        let t = table(2, 3);
        assert_eq!(&[-1, 0, 0], &t[..3]);
        assert_eq!(&[1, 2, 0, 1, 2], &t[2 * STRIDE..][..5]); // row 2: chain depth 2
        assert_eq!(&[0, 1, 0, 3], &t[3 * STRIDE..][..4]); // row 3: the branch's first
        assert_eq!(&[4, 3, 0, 3, 4, 5], &t[5 * STRIDE..][..6]); // row 5: its third
    }

    /// Mirrors tree.zig:418.
    #[test]
    fn a_sibling_tree_each_sibling_hangs_off_the_chain_row_one_depth_up_ancestors_the_chains() {
        let t = sibling_table(5, 2);
        assert_eq!(0, t[6 * STRIDE]); // depth 1 siblings hang off the root
        assert_eq!(1, t[6 * STRIDE + 1]);
        assert_eq!(6, t[6 * STRIDE + 3]);
        let r = 5 + 4 * 2 + 2; // depth 5, second sibling
        assert_eq!(4, t[r * STRIDE]);
        assert_eq!(5, t[r * STRIDE + 1]);
        for j in 0..5 {
            assert_eq!(j as i32, t[r * STRIDE + 2 + j]);
        }
        assert_eq!(r as i32, t[r * STRIDE + 7]);
    }

    /// Mirrors tree.zig:430: the tree patches apply once to the recorded
    /// attention and PLE conv texts.
    #[test]
    fn the_tree_patches_apply_once_to_the_recorded_attention_and_ple_conv_texts() {
        let mut seen = 0usize;
        for src in crate::generated_sources::SOURCES {
            let edits: &[(&str, &str)] = if src.name.starts_with("q4_attn_parts") {
                &ATTN_EDITS
            } else if src.name.starts_with("q4_ple_conv") {
                &CONV_EDITS
            } else {
                continue;
            };
            seen += 1;
            let out = patch(src.text, edits).unwrap();
            assert!(out.contains("TREE"));
            assert_eq!(
                Err(TreeError::KernelPatch),
                patch(&out, &edits[edits.len() - 1..])
            );
        }
        assert_eq!(2, seen);
    }
}
