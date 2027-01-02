//! Host planning of the prefill path: the overlap/TBO/4K knobs, the TBO pair
//! split, the 4K workspace options and the workspace role namespace.
//!
//! Host subset of `zig/src/families/deepseek_v41/forward_prefill.zig`
//! (`pairSplit` `:324`), `forward_prefill_k4.zig` (`K4` `:135`, `k4Options`
//! `:157`, `wsArg` `:179`, `wsPair` `:165`), `block_prefill_emit.zig`
//! (`tbo_min` `:87`, `own_scratch` `:90`, `ownRole` `:93`, `tboRole`
//! `:112`) and the pure reader walks in `pfovl_test.zig`, `pftbo_test.zig`
//! and `pf4k_test.zig`.
//!
//! The CUDA prefill emitters (`block_prefill.emitPrefill`/`emitTbo`/
//! `emitReplay`/`ownCalls`), the buffer plans, `Forward`, `wsArg`/`wsPair`
//! call rewriting and every emitter-driven walk in those three test files
//! stay unported device/emitter gaps. The reader walks for the knobs live in
//! [`crate::serve_knobs`]; the walks here mirror the upstream assertions over
//! those readers plus the pure pair-split and option helpers.

use crate::block::Options;

/// A TBO micro-batch's smallest row count (`block_prefill_emit.zig:87
/// tbo_min`).
pub const TBO_MIN: usize = 512;

/// The 4K prefill segment's rows (`forward_prefill_k4.zig:135 K4.rows`,
/// `serve_knobs.zig:34 pf4k_rows`).
pub const K4_ROWS: u32 = crate::serve_knobs::PF4K_ROWS;

/// The 4K workspace's role tag (`forward_prefill_k4.zig:137 K4.tag`).
pub const K4_TAG: &str = "k4~";

/// Persistent roles a namespace copies (`block_prefill_emit.zig:90
/// own_scratch`).
pub const OWN_SCRATCH: [&str; 6] = [
    "s.ex.",
    "s.pf.xh",
    "s.pf.w",
    "s.router.",
    "s.stage.",
    "s.attn.",
];

/// `pairSplit`'s split of `left` rows ahead at segments of `seg` rows; `None`
/// when one segment runs at a time (`forward_prefill.zig:324  pub fn
/// pairSplit`).
#[must_use]
pub fn pair_split(seg: usize, left: usize) -> Option<[usize; 2]> {
    if left >= 2 * seg {
        return Some([seg, seg]);
    }
    if left < 2 * TBO_MIN {
        return None;
    }
    let na = seg.min((left / 2) / 16 * 16);
    if left - na > seg || na < TBO_MIN {
        return None;
    }
    Some([na, left - na])
}

/// The options a 4,096-row segment emits with: the forward's at 4,096 rows
/// with x3gm one block a segment (`forward_prefill_k4.zig:157  pub fn
/// k4Options`).
#[must_use]
pub fn k4_options(o: Options) -> Options {
    let mut x = o;
    x.prefill_rows = i64::from(K4_ROWS);
    x.pf4k = true;
    x
}

/// A role in namespace `tag`: `w.x` -> `w.<tag>x`, `L.x` -> `L.<tag>x`,
/// scratch `s.x` -> `s.<tag>x`; state keeps its name (`block_prefill_emit.zig:93
/// pub fn ownRole`).
///
/// Labelled adaptation: the upstream allocator and `comptime tag` become an
/// owned `String` and a `&str`.
#[must_use]
pub fn own_role(r: &str, tag: &str) -> String {
    if let Some(rest) = r.strip_prefix("s.") {
        // a role already in a namespace ("s.b~ex.z") is scratch by its bare name
        let mut bare = rest;
        while let Some(i) = bare.find('~') {
            if bare[..i].contains('.') {
                break;
            }
            bare = &bare[i + 1..];
        }
        if OWN_SCRATCH
            .iter()
            .any(|p| bare.starts_with(p.strip_prefix("s.").unwrap_or(p)))
        {
            return format!("s.{tag}{rest}");
        }
        return r.to_owned();
    }
    match r.find('.') {
        None => format!("{tag}{r}"),
        Some(dot) => format!("{}{tag}{}", &r[..=dot], &r[dot + 1..]),
    }
}

/// Micro-batch B's name of a role (`block_prefill_emit.zig:112  pub fn
/// tboRole`).
#[must_use]
pub fn tbo_role(r: &str) -> String {
    own_role(r, "b~")
}

/// A role of a TF_DSV41_PF_TBO pair in the workspace: a `b~` buffer becomes
/// `k4~`-namespaced, everything else stays (`forward_prefill_k4.zig:174
/// wsArg`).
#[must_use]
pub fn ws_arg_owned(x: &crate::block_window::OArg) -> crate::block_window::OArg {
    use crate::block_window::{OArg, ORole};
    match x {
        OArg::T(t) | OArg::OpaqueTable(t) => {
            let ORole::Buf(r) = &t.role else {
                return x.clone();
            };
            if !r.contains("b~") {
                return x.clone();
            }
            let mut u = t.clone();
            u.role = ORole::Buf(own_role(r, "k4~"));
            if matches!(x, OArg::T(_)) {
                OArg::T(u)
            } else {
                OArg::OpaqueTable(u)
            }
        }
        OArg::List(items) => OArg::List(items.iter().map(ws_arg_owned).collect()),
        _ => x.clone(),
    }
}

/// A TF_DSV41_PF_TBO pair's calls with private roles in the workspace (B's
/// always, A's too at 4K): no forward bytes (`forward_prefill_k4.zig:162
/// wsPair`).
#[must_use]
pub fn ws_pair_owned(
    cs: &[crate::block_window::OCall],
    all: bool,
) -> Vec<crate::block_window::OCall> {
    if all {
        return crate::block_prefill_window::own_calls_owned(cs, K4_TAG, None);
    }
    cs.iter()
        .map(|c| {
            let mut x = c.clone();
            x.args = c
                .args
                .iter()
                .map(|y| crate::block_window::ONamed {
                    name: y.name.clone(),
                    arg: ws_arg_owned(&y.arg),
                })
                .collect();
            x
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve_knobs::{
        Error, mhc_site_rows, pf_overlap, pf_overlap_site, pf_tbo, pf_tbo_gm_sms, pf4k,
        prefill_rows,
    };

    fn table<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    /// Mirrors `pfovl_test.zig:20` test "TF_DSV41_PF_OVERLAP: unset / 0 / 1
    /// off, 2-8 row pieces, anything else refused".
    #[test]
    fn tf_dsv41_pf_overlap_reader_matches_upstream() {
        assert_eq!(pf_overlap(&table(&[])), Ok(0));
        for (raw, want) in [("0", 0), ("1", 0), ("2", 2), ("4", 4), ("8", 8)] {
            let pairs = [("TF_DSV41_PF_OVERLAP", raw)];
            assert_eq!(pf_overlap(&table(&pairs)), Ok(want), "{raw}");
        }
        for raw in ["9", "-1", "on"] {
            let pairs = [("TF_DSV41_PF_OVERLAP", raw)];
            assert_eq!(
                pf_overlap(&table(&pairs)),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
    }

    /// Mirrors `pfovl_test.zig:168` test "TF_DSV41_PF_OVERLAP_SITE: unset /
    /// 0 off, 1 on, anything else refused".
    #[test]
    fn tf_dsv41_pf_overlap_site_reader_matches_upstream() {
        assert_eq!(pf_overlap_site(&table(&[])), Ok(false));
        let on = [("TF_DSV41_PF_OVERLAP_SITE", "1")];
        assert_eq!(pf_overlap_site(&table(&on)), Ok(true));
        let off = [("TF_DSV41_PF_OVERLAP_SITE", "0")];
        assert_eq!(pf_overlap_site(&table(&off)), Ok(false));
        for raw in ["2", "on", "-1"] {
            let pairs = [("TF_DSV41_PF_OVERLAP_SITE", raw)];
            assert_eq!(
                pf_overlap_site(&table(&pairs)),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
    }

    /// Mirrors the reader half of `pfovl_test.zig:301` test
    /// "TF_DSV41_MHC_SITE_ROWS: the reader, and every boundary site in row
    /// pieces on the main stream, every other call unchanged".
    #[test]
    fn tf_dsv41_mhc_site_rows_reader_matches_upstream() {
        assert_eq!(mhc_site_rows(&table(&[])), Ok(0));
        let set = [("TF_DSV41_MHC_SITE_ROWS", "512")];
        assert_eq!(mhc_site_rows(&table(&set)), Ok(512));
        for raw in ["128", "520", "8192", "x"] {
            let pairs = [("TF_DSV41_MHC_SITE_ROWS", raw)];
            assert_eq!(
                mhc_site_rows(&table(&pairs)),
                Err(Error::InvalidEnvironment),
                "{raw}"
            );
        }
    }

    /// Mirrors `pftbo_test.zig:21` test "TF_DSV41_PF_TBO and _GM_SMS: 0 / 1;
    /// 0 or 8-48 SMs, 0 (every SM) by default; the pair split".
    #[test]
    fn tf_dsv41_pf_tbo_and_gm_sms_reader_and_pair_split_match_upstream() {
        assert_eq!(pf_tbo(&table(&[])), Ok(false));
        assert_eq!(pf_tbo_gm_sms(&table(&[])), Ok(0));
        let on = [("TF_DSV41_PF_TBO", "1"), ("TF_DSV41_PF_TBO_GM_SMS", "36")];
        assert_eq!(pf_tbo(&table(&on)), Ok(true));
        assert_eq!(pf_tbo_gm_sms(&table(&on)), Ok(36));
        let bad = [("TF_DSV41_PF_TBO", "2"), ("TF_DSV41_PF_TBO_GM_SMS", "4")];
        assert_eq!(pf_tbo(&table(&bad)), Err(Error::InvalidEnvironment));
        assert_eq!(pf_tbo_gm_sms(&table(&bad)), Err(Error::InvalidEnvironment));
        let zero = [("TF_DSV41_PF_TBO_GM_SMS", "0")];
        assert_eq!(pf_tbo_gm_sms(&table(&zero)), Ok(0));
        // two whole segments; a shorter rest halved on the 16-row grid;
        // under 2 x 512 rows one segment at a time
        assert_eq!(pair_split(2048, 9000), Some([2048, 2048]));
        assert_eq!(pair_split(2048, 3008), Some([1504, 1504]));
        assert_eq!(pair_split(2048, 3009), Some([1504, 1505]));
        assert_eq!(pair_split(2048, 1024), Some([512, 512]));
        assert_eq!(pair_split(2048, 1023), None);
        assert_eq!(pair_split(4096, 8192), Some([4096, 4096]));
        assert_eq!(pair_split(4096, 6016), Some([3008, 3008]));
    }

    /// Mirrors `pf4k_test.zig:22` test "TF_DSV41_PF_4K: 0 / 1 only, refused
    /// without TF_DSV41_PF_4K_MEMORY_OK=1, 4,096-row segments (an explicit
    /// other size refused)".
    #[test]
    fn tf_dsv41_pf_4k_reader_matches_upstream() {
        assert_eq!(pf4k(&table(&[])), Ok(false));
        assert_eq!(prefill_rows(&table(&[])), Ok(None));
        let off = [("TF_DSV41_PF_4K", "0")];
        assert_eq!(pf4k(&table(&off)), Ok(false));
        let two = [("TF_DSV41_PF_4K", "2")];
        assert_eq!(pf4k(&table(&two)), Err(Error::InvalidEnvironment));
        let on = [("TF_DSV41_PF_4K", "1")];
        assert_eq!(pf4k(&table(&on)), Err(Error::InvalidEnvironment));
        assert_eq!(prefill_rows(&table(&on)), Err(Error::InvalidEnvironment));
        let no_memory = [("TF_DSV41_PF_4K", "1"), ("TF_DSV41_PF_4K_MEMORY_OK", "0")];
        assert_eq!(pf4k(&table(&no_memory)), Err(Error::InvalidEnvironment));
        let ok = [("TF_DSV41_PF_4K", "1"), ("TF_DSV41_PF_4K_MEMORY_OK", "1")];
        assert_eq!(pf4k(&table(&ok)), Ok(true));
        assert_eq!(prefill_rows(&table(&ok)), Ok(Some(4096)));
        let both_words = [
            ("TF_DSV41_PF_4K", "1"),
            ("TF_DSV41_PF_4K_MEMORY_OK", "1"),
            ("TF_DSV41_PREFILL_CHUNK", "4096"),
            ("TF_DSV41_PREFILL_ROWS", "4096"),
        ];
        assert_eq!(prefill_rows(&table(&both_words)), Ok(Some(4096)));
        // the default words (2,048 both) with 4K on: refused, not 2,048-row
        // segments under a 4K label
        let chunk_2k = [
            ("TF_DSV41_PF_4K", "1"),
            ("TF_DSV41_PF_4K_MEMORY_OK", "1"),
            ("TF_DSV41_PREFILL_CHUNK", "2048"),
        ];
        assert_eq!(
            prefill_rows(&table(&chunk_2k)),
            Err(Error::InvalidEnvironment)
        );
        let rows_2k = [
            ("TF_DSV41_PF_4K", "1"),
            ("TF_DSV41_PF_4K_MEMORY_OK", "1"),
            ("TF_DSV41_PREFILL_ROWS", "2048"),
        ];
        assert_eq!(
            prefill_rows(&table(&rows_2k)),
            Err(Error::InvalidEnvironment)
        );
        let rows_4112 = [
            ("TF_DSV41_PF_4K", "1"),
            ("TF_DSV41_PF_4K_MEMORY_OK", "1"),
            ("TF_DSV41_PREFILL_ROWS", "4112"),
        ];
        assert_eq!(
            prefill_rows(&table(&rows_4112)),
            Err(Error::InvalidEnvironment)
        );
        // without 4K the 2,048 limit stands
        let chunk_4k = [("TF_DSV41_PREFILL_CHUNK", "4096")];
        assert_eq!(
            prefill_rows(&table(&chunk_4k)),
            Err(Error::InvalidEnvironment)
        );
    }

    /// Mirrors the pure option/role assertions of `pf4k_test.zig:230`
    /// (`k4Options` leaves its base alone, `o4.prefill_rows == 4096`,
    /// `o4.pf4k && !base.pf4k && base.prefill_rows == 2048`) and pins
    /// `ownRole`/`tboRole` (`block_prefill_emit.zig:93`, `:112`); the emitter
    /// plan and call-list walks stay blocked on unported emitters.
    #[test]
    fn k4_options_and_workspace_role_renaming_match_upstream() {
        let base = Options {
            limit: 1 << 16,
            index_budget: 64 << 20,
            ..Options::default()
        };
        assert_eq!(base.prefill_rows, 2048);
        assert!(!base.pf4k);
        let o4 = k4_options(base);
        assert_eq!(o4.prefill_rows, 4096);
        assert!(o4.pf4k);
        assert!(!base.pf4k);
        assert_eq!(base.prefill_rows, 2048);
        assert_eq!(o4.limit, base.limit);
        assert_eq!(o4.index_budget, base.index_budget);
        assert_eq!(K4_ROWS, 4096);
        assert_eq!(K4_TAG, "k4~");

        assert_eq!(own_role("w.x", "k4~"), "w.k4~x");
        assert_eq!(own_role("L3.attn.wq", "k4~"), "L3.k4~attn.wq");
        assert_eq!(own_role("wfoo", "k4~"), "k4~wfoo");
        assert_eq!(own_role("s.ex.foo", "k4~"), "s.k4~ex.foo");
        assert_eq!(own_role("s.pf.xh", "k4~"), "s.k4~pf.xh");
        assert_eq!(own_role("s.pf.w", "k4~"), "s.k4~pf.w");
        assert_eq!(own_role("s.router.plan", "k4~"), "s.k4~router.plan");
        assert_eq!(own_role("s.stage.ring", "k4~"), "s.k4~stage.ring");
        assert_eq!(own_role("s.attn.po", "k4~"), "s.k4~attn.po");
        assert_eq!(own_role("s.L1.gm.tg", "k4~"), "s.L1.gm.tg");
        assert_eq!(own_role("s.b~ex.z", "k4~"), "s.k4~b~ex.z");
        assert_eq!(tbo_role("L.part"), "L.b~part");
        assert_eq!(tbo_role("w.recv.attn"), "w.b~recv.attn");
        assert_eq!(tbo_role("s.kv.comp.L1.v"), "s.kv.comp.L1.v");
    }
}
