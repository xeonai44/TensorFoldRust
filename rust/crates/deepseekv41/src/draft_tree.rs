//! First-position siblings for DSpark rounds, each its own Markov chain beside
//! the main one; cost model picks the tree.
//!
//! Port of `zig/src/families/deepseek_v41/draft/tree.zig` (206 lines) and its
//! two host tests.

use tensorfold_core::environment_read;
use tensorfold_engine::sampling::{exp, log, pairwise_sum};
use tensorfold_lanes::sampling::{uniform, Sampling};

use crate::draft_dspark::{self, Markov, Params};

/// Upstream: `tree.zig:10  pub const max_siblings`.
pub const MAX_SIBLINGS: usize = 3;
const MAX_NODES: usize = 64;

/// What a sibling costs: `ms` a duplicated pending row; `rows`: duplicates
/// take window rows (shadow slots).
///
/// Upstream: `tree.zig:14  pub const Dup`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dup {
    pub ms: f64,
    pub rows: bool,
}

impl Default for Dup {
    fn default() -> Dup {
        Dup {
            ms: 0.0,
            rows: false,
        }
    }
}

/// Upstream: `tree.zig:16  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub k: usize,
    pub lens: [usize; MAX_SIBLINGS],
    pub ms: f64,
    pub expected: f64,
}

#[derive(Clone, Copy)]
struct Node {
    p: f64,
    kind: u8, // 0 main, 1 sibling root, 2 sibling row
    j: u8,
}

fn likelier(a: Node, b: Node) -> bool {
    a.p > b.p
}

/// Tree maximizing `E - rate (verify[R-1] + dup.ms x siblings)` over likeliest
/// nodes; `qm` main, `sibs`, `cont` chances.
///
/// Upstream: `tree.zig:25  pub fn plan`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn plan(
    qm: &[f64],
    sibs: &[f64],
    cont: &[f64],
    verify: &[f64],
    rate: f64,
    least: usize,
    dup: Dup,
    sib_rows: usize,
    max_rows: usize,
) -> Plan {
    let top = verify.len().min(max_rows);
    let mut nodes = [Node {
        p: 0.0,
        kind: 0,
        j: 0,
    }; MAX_NODES];
    let mut n = 0usize;
    let mut p = 1.0f64;
    for &q in qm.iter().take(MAX_NODES) {
        p *= q;
        nodes[n] = Node { p, kind: 0, j: 0 };
        n += 1;
    }
    for (sp, j) in sibs.iter().take(MAX_SIBLINGS).zip(1u8..) {
        p = *sp;
        for i in 0..sib_rows {
            if i > 0 {
                p *= if i - 1 < cont.len() { cont[i - 1] } else { 0.0 };
            }
            if p <= 0.0 || n == MAX_NODES {
                break;
            }
            nodes[n] = Node {
                p,
                kind: if i == 0 { 1 } else { 2 },
                j,
            };
            n += 1;
        }
    }
    let head = usize::from(!qm.is_empty()); // the main chain's first draft before any sibling
    // insertion sort (stable: parents stay before children)
    for i in (head + 1)..n {
        let x = nodes[i];
        let mut j = i;
        while j > head && likelier(x, nodes[j - 1]) {
            nodes[j] = nodes[j - 1];
            j -= 1;
        }
        nodes[j] = x;
    }
    let mut out = Plan {
        k: 0,
        lens: [0; MAX_SIBLINGS],
        ms: 0.0,
        expected: 0.0,
    };
    let mut best_s = f64::NEG_INFINITY;
    let mut e = 1.0f64;
    let mut dups = 0usize;
    let mut best = 0usize;
    for m in 0..=n {
        if m > 0 {
            e += nodes[m - 1].p;
            dups += usize::from(nodes[m - 1].kind == 1);
        }
        if m + 1 + if dup.rows { dups } else { 0 } > top {
            break;
        }
        if m < least {
            continue;
        }
        let ms = verify[m] + dup.ms * dups as f64;
        let s = e - rate * ms;
        if s > best_s + 1e-12 {
            best = m;
            best_s = s;
            out.expected = e;
            out.ms = ms;
        }
    }
    for x in &nodes[..best] {
        if x.kind == 0 {
            out.k += 1;
        } else {
            out.lens[x.j as usize - 1] += 1;
        }
    }
    out
}

/// `TF_DSV41_TREE` (0 off, 2-4 branches), `_TREE_DUP_MS` (0.4), `_TREE_ROWS`
/// (4 a branch); `_TREE_PC` is refused.
///
/// Upstream: `tree.zig:74  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub siblings: u32,
    pub sib_rows: u32,
    pub dup: Dup,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            siblings: 0,
            sib_rows: 4,
            dup: Dup {
                ms: 0.4,
                rows: true,
            },
        }
    }
}

/// The module's refusal (upstream `error.InvalidEnvironment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for Error {}

fn env_err(_: tensorfold_core::environment::Error) -> Error {
    Error::InvalidEnvironment
}

impl Settings {
    /// Upstream: `tree.zig:79  parse`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed or out-of-range knob.
    pub fn parse(
        tree: Option<&str>,
        dup_ms: Option<&str>,
        rows: Option<&str>,
        pc: Option<&str>,
    ) -> Result<Settings, Error> {
        let b = environment_read::value::<u32>("TF_DSV41_TREE", tree, 0).map_err(env_err)?;
        let ms = environment_read::value::<f64>("TF_DSV41_TREE_DUP_MS", dup_ms, 0.4).map_err(env_err)?;
        let r = environment_read::value::<u32>("TF_DSV41_TREE_ROWS", rows, 4).map_err(env_err)?;
        environment_read::check("TF_DSV41_TREE_PC", pc).map_err(env_err)?;
        Ok(Settings {
            siblings: if b == 0 { 0 } else { b - 1 },
            sib_rows: r,
            dup: Dup { ms, rows: true },
        })
    }

    /// Upstream: `tree.zig:87  fromEnv`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed or out-of-range knob.
    pub fn from_env() -> Result<Settings, Error> {
        let tree = std::env::var("TF_DSV41_TREE").ok();
        let dup_ms = std::env::var("TF_DSV41_TREE_DUP_MS").ok();
        let rows = std::env::var("TF_DSV41_TREE_ROWS").ok();
        let pc = std::env::var("TF_DSV41_TREE_PC").ok();
        Settings::parse(
            tree.as_deref(),
            dup_ms.as_deref(),
            rows.as_deref(),
            pc.as_deref(),
        )
    }
}

/// Upstream: `tree.zig:96  pub const Sibling`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sibling {
    pub token: u32,
    pub p: f64,
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    z: f64,
    id: u32,
    score: f64,
    p: f64,
    at: usize,
}

fn by_z(a: &Cand, b: &Cand) -> std::cmp::Ordering {
    // `a.z > b.z or (a.z == b.z and a.id < b.id)`
    if a.z > b.z {
        std::cmp::Ordering::Less
    } else if a.z < b.z {
        std::cmp::Ordering::Greater
    } else {
        a.id.cmp(&b.id)
    }
}

fn by_score(a: &Cand, b: &Cand) -> std::cmp::Ordering {
    // `a.score > b.score or (a.score == b.score and a.at < b.at)`
    if a.score > b.score {
        std::cmp::Ordering::Less
    } else if a.score < b.score {
        std::cmp::Ordering::Greater
    } else {
        a.at.cmp(&b.at)
    }
}

fn normalize(p: &mut [f64]) {
    let total = pairwise_sum(p);
    for x in p {
        *x /= total;
    }
}

/// The first `out.len` tokens of `z` over `ids` not in `exclude`, in keyed
/// order, with their draft probabilities.
///
/// Upstream: `tree.zig:109  pub fn ranked`.
pub fn ranked(
    ids: &[i32],
    z: &[f32],
    position: u64,
    sampling: Option<Sampling>,
    exclude: &[u32],
    out: &mut [Sibling],
) -> usize {
    let mut c: Vec<Cand> = ids
        .iter()
        .zip(z)
        .filter(|(id, _)| **id >= 0)
        .map(|(&id, &v)| Cand {
            z: f64::from(v),
            id: id as u32,
            score: 0.0,
            p: 0.0,
            at: 0,
        })
        .collect();
    if c.is_empty() || out.is_empty() {
        return 0;
    }
    c.sort_by(by_z);
    let mut keep_len = c.len();
    let mut probs = vec![0.0f64; keep_len];
    if let Some(s) = sampling {
        keep_len = (if s.top_k != 0 {
            s.top_k as usize
        } else {
            keep_len
        })
        .min(keep_len)
        .max(1);
        let t = s.temperature.max(1e-6);
        for x in &mut c[..keep_len] {
            x.z /= t; // z is now the scaled value
        }
        let mut top = c[0].z;
        for x in &c[..keep_len] {
            top = top.max(x.z);
        }
        for (x, q) in c[..keep_len].iter().zip(probs[..keep_len].iter_mut()) {
            *q = exp(x.z - top);
        }
        normalize(&mut probs[..keep_len]);
        if s.top_p > 0.0 && s.top_p < 1.0 {
            let mut cum = 0.0f64;
            let mut below = 0usize;
            for &q in &probs[..keep_len] {
                cum += q;
                below += usize::from(cum < s.top_p);
            }
            keep_len = keep_len.min(below + 1);
        }
        if s.min_p > 0.0 {
            let floor = c[0].z + s.min_log();
            let mut n = 0usize;
            for x in &c[..keep_len] {
                n += usize::from(x.z >= floor);
            }
            keep_len = n;
        }
        normalize(&mut probs[..keep_len]);
        for (i, (x, &q)) in c[..keep_len]
            .iter_mut()
            .zip(probs[..keep_len].iter())
            .enumerate()
        {
            x.p = q;
            x.at = i;
            x.score = x.z - log(-log(uniform(s.seed, position, u64::from(x.id))));
        }
        c[..keep_len].sort_by(by_score);
    } else {
        for (x, q) in c.iter().zip(probs.iter_mut()) {
            *q = exp(x.z - c[0].z);
        }
        normalize(&mut probs[..keep_len]);
        for (x, &q) in c.iter_mut().zip(probs.iter()) {
            x.p = q;
        }
    }
    let mut n = 0usize;
    for x in &c[..keep_len] {
        if exclude.contains(&x.id) {
            continue;
        }
        out[n] = Sibling {
            token: x.id,
            p: x.p,
        };
        n += 1;
        if n == out.len() {
            break;
        }
    }
    n
}

/// The Markov chain behind `first`: the drafts of positions `1 .. rows - 1`
/// (the chain rule keyed at `pos0 + i`).
///
/// Upstream: `tree.zig:169  pub fn continuation`.
///
/// # Errors
/// The sampler's refusal.
#[allow(clippy::too_many_arguments)]
pub fn continuation(
    m: &Markov<'_>,
    ids: &[i32],
    base: &[f32],
    c: usize,
    first: u32,
    rows: usize,
    params: Params,
    out: &mut [u32],
) -> Result<usize, draft_dspark::Error> {
    let mut z = vec![0.0f32; c];
    let n_rows = ids.len() / c;
    let mut prev = first;
    let mut n = 0usize;
    let mut i = 1usize;
    while i < rows.min(n_rows) {
        let row = &ids[i * c..][..c];
        draft_dspark::markov_z(m, row, &base[i * c..][..c], prev, &mut z);
        let Some(tok) = draft_dspark::pick(row, &z, params.pos0 + i as u64, params.sampling())? else {
            break;
        };
        out[n] = tok;
        n += 1;
        prev = tok;
        i += 1;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `tree.zig:187  test "tree settings read as Python's tree.settings"`.
    #[test]
    fn tree_settings_read_as_pythons_tree_settings() {
        let off = Settings::parse(None, None, None, None).unwrap();
        assert_eq!(off.siblings, 0);
        let on = Settings::parse(Some("3"), Some(" 0.5 "), Some("6"), Some("0")).unwrap();
        assert_eq!(on.siblings, 2);
        assert_eq!(on.sib_rows, 6);
        assert!(on.dup.rows && on.dup.ms == 0.5);
        assert_eq!(
            Settings::parse(Some("1"), None, None, None),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            Settings::parse(Some("2"), None, Some("16"), None),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            Settings::parse(Some("2"), None, None, Some("1")),
            Err(Error::InvalidEnvironment)
        );
    }

    /// Mirrors `tree.zig:199  test "a confident main chain takes no sibling; an unsure first draft buys one"`.
    #[test]
    fn a_confident_main_chain_takes_no_sibling_an_unsure_first_draft_buys_one() {
        let mut verify = [0.0f64; 16];
        for (r, v) in verify.iter_mut().enumerate() {
            *v = 21.4 + 4.0 * r as f64;
        }
        let sure = plan(
            &[0.95, 0.95, 0.95],
            &[0.03],
            &[0.95, 0.95],
            &verify,
            0.05,
            1,
            Dup::default(),
            4,
            16,
        );
        assert_eq!(sure.lens[0], 0);
        let unsure = plan(
            &[0.4, 0.9],
            &[0.45],
            &[0.9],
            &verify,
            0.03,
            1,
            Dup::default(),
            4,
            16,
        );
        assert!(unsure.lens[0] >= 1 && unsure.k >= 1);
    }
}
