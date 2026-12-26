//! Host tests for `tensorfold pull --tfq5`: profiles, GiB budgets, TP ranges,
//! mixed-rowblk, and XXH64 checks.
//!
//! Upstream: `zig/src/cli/pull_tfq5_test.zig` (362 lines).

use super::*;
use super::plan::xxh64;
use manifest::{PresetEntry, SCHEMA_VERSION, ShardTensorInput, write_tfp5_shard};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tf-pull-tfq5-{tag}-{}-{serial}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_filled(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 131 + usize::from(seed) * 17 + 7) & 0xFF) as u8)
        .collect()
}

struct FixtureRepo {
    tmp: TempDir,
    root: PathBuf,
    q_r6_words: Vec<u8>,
    d_r6_words: Vec<u8>,
    m_words: Vec<u8>,
}

fn write_file(path: &Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, data).unwrap();
}

/// Builds a synthetic multi-tier TFQ5 repo (rates 4/6/8 + FLAG_PER_ROWBLK_RATE
/// mixed [4,8]) with `tfq_profiles.json`.
fn build_fixture_repo() -> FixtureRepo {
    let tmp = TempDir::new("fixture");
    let root = tmp.0.clone();

    let tables_bytes = make_filled(512, 1);
    write_file(&root.join("pw_v5_tables.bin"), &tables_bytes);
    let cfg_bytes = b"{\"model_type\":\"llama\",\"hidden_size\":256}\n";
    write_file(&root.join("config.json"), cfg_bytes);

    let r: u32 = 256;
    let c: u32 = 256;
    let n_sc = (r as usize / 128) * (c as usize / 128);
    let sc_q = make_filled(n_sc * 2, 11);
    let sc_d = make_filled(n_sc * 2, 12);
    let sc_g = make_filled(n_sc * 2, 13);
    let sc_m = make_filled(n_sc * 2, 14);
    let su_v = make_filled(c as usize * 2, 21);
    let sv_v = make_filled(r as usize * 2, 22);

    let q_r4 = make_filled(n_sc * 256 * 4 * 4, 31);
    let q_r6 = make_filled(n_sc * 256 * 6 * 4, 32);
    let q_r8 = make_filled(n_sc * 256 * 8 * 4, 33);
    let d_r4 = make_filled(n_sc * 256 * 4 * 4, 41);
    let d_r6 = make_filled(n_sc * 256 * 6 * 4, 42);
    let d_r8 = make_filled(n_sc * 256 * 8 * 4, 43);
    let g_r4 = make_filled(n_sc * 256 * 4 * 4, 51);
    let g_r6 = make_filled(n_sc * 256 * 6 * 4, 52);
    let g_r8 = make_filled(n_sc * 256 * 8 * 4, 53);
    let rb_rates = [4u8, 8];
    let m_words = make_filled(2 * 256 * 4 * 4 + 2 * 256 * 8 * 4, 61);

    let write_shard = |name: &str, items: &[ShardTensorInput<'_>]| {
        write_tfp5_shard(&root.join(name), items).unwrap();
    };
    write_shard(
        "tier_2.0b.tffp5",
        &[
            ShardTensorInput {
                name: "layers.0.self_attn.q_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 4,
                snr_db: 14.0,
                scales_bytes: &sc_q,
                words_bytes: &q_r4,
                su_bytes: &su_v,
                sv_bytes: &sv_v,
                rowblk_rates: None,
            },
            ShardTensorInput {
                name: "layers.1.mlp.down_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 4,
                snr_db: 14.0,
                scales_bytes: &sc_d,
                words_bytes: &d_r4,
                su_bytes: &su_v,
                sv_bytes: &sv_v,
                rowblk_rates: None,
            },
            ShardTensorInput {
                name: "layers.1.mlp.gate_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 4,
                snr_db: 14.0,
                scales_bytes: &sc_g,
                words_bytes: &g_r4,
                su_bytes: &[],
                sv_bytes: &[],
                rowblk_rates: None,
            },
        ],
    );
    write_shard(
        "tier_3.0b.tffp5",
        &[
            ShardTensorInput {
                name: "layers.0.self_attn.q_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 6,
                snr_db: 20.0,
                scales_bytes: &sc_q,
                words_bytes: &q_r6,
                su_bytes: &su_v,
                sv_bytes: &sv_v,
                rowblk_rates: None,
            },
            ShardTensorInput {
                name: "layers.1.mlp.down_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 6,
                snr_db: 20.0,
                scales_bytes: &sc_d,
                words_bytes: &d_r6,
                su_bytes: &su_v,
                sv_bytes: &sv_v,
                rowblk_rates: None,
            },
            ShardTensorInput {
                name: "layers.1.mlp.gate_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 6,
                snr_db: 20.0,
                scales_bytes: &sc_g,
                words_bytes: &g_r6,
                su_bytes: &[],
                sv_bytes: &[],
                rowblk_rates: None,
            },
        ],
    );
    write_shard(
        "tier_4.0b.tffp5",
        &[
            ShardTensorInput {
                name: "layers.0.self_attn.q_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 8,
                snr_db: 26.0,
                scales_bytes: &sc_q,
                words_bytes: &q_r8,
                su_bytes: &su_v,
                sv_bytes: &sv_v,
                rowblk_rates: None,
            },
            ShardTensorInput {
                name: "layers.1.mlp.down_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 8,
                snr_db: 26.0,
                scales_bytes: &sc_d,
                words_bytes: &d_r8,
                su_bytes: &su_v,
                sv_bytes: &sv_v,
                rowblk_rates: None,
            },
            ShardTensorInput {
                name: "layers.1.mlp.gate_proj",
                r,
                c,
                orig_r: r,
                orig_c: c,
                rate_x2: 8,
                snr_db: 26.0,
                scales_bytes: &sc_g,
                words_bytes: &g_r8,
                su_bytes: &[],
                sv_bytes: &[],
                rowblk_rates: None,
            },
        ],
    );
    write_shard(
        "tier_mixed.tffp5",
        &[ShardTensorInput {
            name: "layers.0.self_attn.q_proj",
            r,
            c,
            orig_r: r,
            orig_c: c,
            rate_x2: 0,
            snr_db: 21.0,
            scales_bytes: &sc_m,
            words_bytes: &m_words,
            su_bytes: &su_v,
            sv_bytes: &sv_v,
            rowblk_rates: Some(&rb_rates),
        }],
    );

    let json = build_manifest_json(&root, &tables_bytes, cfg_bytes);
    write_file(&root.join("tfq_profiles.json"), json.as_bytes());

    FixtureRepo {
        tmp,
        root,
        q_r6_words: q_r6,
        d_r6_words: d_r6,
        m_words,
    }
}

fn append_rate_json(out: &mut String, root: &Path, rel: &str, idx: usize) {
    let raw = std::fs::read(root.join(rel)).unwrap();
    let parsed =
        tensorfold_core::tfq5_format::validate_tfp5_shard(&raw).expect("fixture shard validates");
    let h = parsed.header();
    let m = &parsed.metas()[idx];
    let nbr = m.r as usize / 128;
    let nbc = m.c as usize / 128;
    let sc_off = h.off_scales + u64::from(m.sc_off) * 2;
    let sc_len = nbr as u64 * nbc as u64 * 2;
    let w_off = h.off_weights + m.word_off * 4;
    let w_len = m.word_count * 4;
    let sc_h = xxh64(&raw[sc_off as usize..][..sc_len as usize]);
    let w_h = xxh64(&raw[w_off as usize..][..w_len as usize]);
    let is_mixed = m.is_mixed();
    let bpw = if is_mixed {
        3.0
    } else {
        f64::from(m.rate_x2) * 0.5
    };
    out.push_str(&format!(
        "\"{}\":{{\"format\":\"tfq5\",\"shard\":\"{}\",\"rate_x2\":{},\"bpw\":{:.2},\"flags\":{},\"per_rowblk_rate\":{},\"snr_db\":{:.2},\"scales_byte_off\":{},\"scales_bytes\":{},\"scales_xxh64\":\"0x{:016x}\",",
        m.rate_x2,
        rel,
        m.rate_x2,
        bpw,
        m.flags,
        if is_mixed { "true" } else { "false" },
        m.snr_db,
        sc_off,
        sc_len,
        sc_h
    ));
    if m.has_su() {
        let off = h.off_su_sv + u64::from(m.su_off) * 2;
        let ln = u64::from(m.c) * 2;
        out.push_str(&format!(
            "\"su_byte_off\":{},\"su_bytes\":{},\"su_xxh64\":\"0x{:016x}\",",
            off,
            ln,
            xxh64(&raw[off as usize..][..ln as usize])
        ));
    } else {
        out.push_str("\"su_byte_off\":null,\"su_bytes\":0,\"su_xxh64\":null,");
    }
    if m.has_sv() {
        let off = h.off_su_sv + u64::from(m.sv_off) * 2;
        let ln = u64::from(m.r) * 2;
        out.push_str(&format!(
            "\"sv_byte_off\":{},\"sv_bytes\":{},\"sv_xxh64\":\"0x{:016x}\",",
            off,
            ln,
            xxh64(&raw[off as usize..][..ln as usize])
        ));
    } else {
        out.push_str("\"sv_byte_off\":null,\"sv_bytes\":0,\"sv_xxh64\":null,");
    }
    out.push_str(&format!(
        "\"words_byte_off\":{},\"words_bytes\":{},\"weight_xxh64\":\"0x{:016x}\",\"block_xxh64\":[",
        w_off, w_len, w_h
    ));
    let rm = parsed.rowblk_meta(m);
    for br in 0..nbr {
        let r2: u64 = if let Some(rm) = &rm {
            u64::from(rm.rates[br])
        } else {
            u64::from(m.rate_x2)
        };
        let blk_b = (256 * r2 * 4) as usize;
        let base = (w_off
            + if let Some(rm) = &rm {
                rm.word_offs[br] * 4
            } else {
                br as u64 * nbc as u64 * blk_b as u64
            }) as usize;
        for bc in 0..nbc {
            if br > 0 || bc > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "\"0x{:016x}\"",
                xxh64(&raw[base + bc * blk_b..][..blk_b])
            ));
        }
    }
    out.push(']');
    if let Some(rm) = rm {
        out.push_str(",\"rowblk_rates\":[");
        for (j, rr) in rm.rates.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&rr.to_string());
        }
        out.push_str("],\"rowblk_word_offs\":[");
        for (j, wo) in rm.word_offs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&wo.to_string());
        }
        out.push(']');
    }
    out.push('}');
}

fn build_manifest_json(root: &Path, tables: &[u8], cfg: &[u8]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{{\"schema\":\"{}\",\"model_name\":\"test-tfq5\",\"num_layers\":2,\"tables\":{{\"filename\":\"pw_v5_tables.bin\",\"bytes\":{},\"xxh64\":\"0x{:016x}\"}},\"residuals\":[{{\"filename\":\"config.json\",\"bytes\":{},\"xxh64\":\"0x{:016x}\"}}],",
        SCHEMA_VERSION,
        tables.len(),
        xxh64(tables),
        cfg.len(),
        xxh64(cfg)
    ));
    out.push_str("\"profiles\":{\"ultra\":{\"default_rate_x2\":8,\"role_rates_x2\":{},\"boundary_boost_x2\":0},\"balanced\":{\"default_rate_x2\":6,\"role_rates_x2\":{\"attn\":8,\"down\":6,\"gate\":4},\"boundary_boost_x2\":0},\"home\":{\"default_rate_x2\":6,\"role_rates_x2\":{\"attn\":8,\"down\":6,\"gate\":4},\"boundary_boost_x2\":0},\"compact\":{\"default_rate_x2\":4,\"role_rates_x2\":{\"attn\":6},\"boundary_boost_x2\":0},\"mixed\":{\"default_rate_x2\":6,\"prefer_mixed\":true,\"role_rates_x2\":{},\"boundary_boost_x2\":0}},\"tensors\":{");

    out.push_str("\"layers.0.self_attn.q_proj\":{\"layer_idx\":0,\"role\":\"attn\",\"tp_dim\":\"col\",\"R\":256,\"C\":256,\"orig_R\":256,\"orig_C\":256,\"rates\":{");
    append_rate_json(&mut out, root, "tier_2.0b.tffp5", 0);
    out.push(',');
    append_rate_json(&mut out, root, "tier_3.0b.tffp5", 0);
    out.push(',');
    append_rate_json(&mut out, root, "tier_4.0b.tffp5", 0);
    out.push(',');
    append_rate_json(&mut out, root, "tier_mixed.tffp5", 0);

    out.push_str("}},\"layers.1.mlp.down_proj\":{\"layer_idx\":1,\"role\":\"down\",\"tp_dim\":\"row\",\"R\":256,\"C\":256,\"orig_R\":256,\"orig_C\":256,\"rates\":{");
    append_rate_json(&mut out, root, "tier_2.0b.tffp5", 1);
    out.push(',');
    append_rate_json(&mut out, root, "tier_3.0b.tffp5", 1);
    out.push(',');
    append_rate_json(&mut out, root, "tier_4.0b.tffp5", 1);

    out.push_str("}},\"layers.1.mlp.gate_proj\":{\"layer_idx\":1,\"role\":\"gate\",\"tp_dim\":\"col\",\"R\":256,\"C\":256,\"orig_R\":256,\"orig_C\":256,\"rates\":{");
    append_rate_json(&mut out, root, "tier_2.0b.tffp5", 2);
    out.push(',');
    append_rate_json(&mut out, root, "tier_3.0b.tffp5", 2);
    out.push(',');
    append_rate_json(&mut out, root, "tier_4.0b.tffp5", 2);
    out.push_str("}}}}");
    out
}

/// Upstream: `pull_tfq5_test.zig:222  test "pull tfq5: flag, profile, node, and XXH64 vectors"`.
#[test]
fn pull_tfq5_flag_profile_node_and_xxh64_vectors() {
    assert_eq!(xxh64(b""), 0xef46db3751d8e999);
    assert_eq!(xxh64(b"abc"), 0x44bc2cf5ad770999);
    assert_eq!(parse_flags(&[]).unwrap(), None);
    assert_eq!(
        parse_flags(&["--exlr8", "home", "--dir", "/tmp/a"]).unwrap(),
        None
    );
    let o = parse_flags(&["--tfq5", "96g", "--node", "1/2", "--dir", "/tmp/out"])
        .unwrap()
        .unwrap();
    assert_eq!(o.profile, "96g");
    assert_eq!(o.node.rank, 1);
    assert_eq!(o.node.world, 2);
    let o_tfq = parse_flags(&["--tfq", "ultra", "--dir", "/tmp/out2"])
        .unwrap()
        .unwrap();
    assert_eq!(o_tfq.profile, "ultra");
    assert_eq!(
        plan::parse_profile_spec("2.5b").unwrap(),
        plan::ProfileSpec::UniformRateX2(5)
    );
    assert_eq!(
        plan::parse_profile_spec("tfq-45").unwrap(),
        plan::ProfileSpec::UniformRateX2(9)
    );
    assert_eq!(
        plan::parse_profile_spec("40").unwrap(),
        plan::ProfileSpec::UniformRateX2(8)
    );
    assert_eq!(
        plan::parse_profile_spec("TFQ-Ultra").unwrap(),
        plan::ProfileSpec::Preset("Ultra".into())
    );
    match plan::parse_profile_spec("96g").unwrap() {
        plan::ProfileSpec::BudgetGib(g) => assert!((g - 96.0).abs() < 1e-6),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        parse_flags(&["--tfq5", "home"]),
        Err(Error::BadFlags)
    );
    assert_eq!(parse_flags(&["--tfq", "ultra"]), Err(Error::BadFlags));
    assert_eq!(
        parse_flags(&["--tfq5", "home", "--node", "2/2", "--dir", "/tmp/x"]),
        Err(Error::BadFlags)
    );
    for bad in ["0g", "6.0b", "16", "tfq-23", "55"] {
        assert_eq!(
            plan::parse_profile_spec(bad),
            Err(Error::BadTfq5Profile),
            "{bad}"
        );
    }
    assert_eq!(
        parse_flags(&["--tfq", "23", "--dir", "/tmp/x"]),
        Err(Error::BadFlags)
    );
}

/// Upstream: `pull_tfq5_test.zig:260  test "pull tfq5: named profiles, GiB budget planning, and sensitivity ordering"`.
#[test]
fn pull_tfq5_named_profiles_gib_budget_planning_and_sensitivity_ordering() {
    let fx = build_fixture_repo();
    let _ = &fx.tmp;
    let raw = std::fs::read(fx.root.join("tfq_profiles.json")).unwrap();
    let m = Manifest::parse(&raw).unwrap();

    let home = resolve_allocation(&m, "home", NodeSpec::default()).unwrap();
    assert_eq!(home.rates[0], 8); // q_proj (attn)
    assert_eq!(home.rates[1], 6); // down_proj (down)
    assert_eq!(home.rates[2], 4); // gate_proj (gate)

    // Tier aliases (`balanced` -> legacy `home`) and codec grade (`30` -> `3.0b`).
    let bal = resolve_allocation(&m, "tfq-balanced", NodeSpec::default()).unwrap();
    assert_eq!(home.rates, bal.rates);
    let g30 = resolve_allocation(&m, "30", NodeSpec::default()).unwrap();
    for r in g30.rates {
        assert_eq!(r, 6);
    }

    // Higher quality tiers must fail closed instead of silently downgrading.
    for profile in ["max", "tfq-max"] {
        assert_eq!(
            resolve_allocation(&m, profile, NodeSpec::default()).err(),
            Some(Error::UnknownTfq5Profile)
        );
    }
    let mut low_only = m.clone();
    low_only.profiles = vec![
        PresetEntry {
            name: "high".into(),
            default_rate_x2: 8,
            ..PresetEntry::default()
        },
        PresetEntry {
            name: "tiny".into(),
            default_rate_x2: 4,
            ..PresetEntry::default()
        },
        PresetEntry {
            name: "home".into(),
            default_rate_x2: 6,
            ..PresetEntry::default()
        },
    ];
    for profile in ["ultra", "tfq-ultra", "compact", "tfq-compact"] {
        assert_eq!(
            resolve_allocation(&low_only, profile, NodeSpec::default()).err(),
            Some(Error::UnknownTfq5Profile)
        );
    }
    let pro = resolve_allocation(&low_only, "pro", NodeSpec::default()).unwrap();
    for r in pro.rates {
        assert_eq!(r, 8);
    }
    let mic = resolve_allocation(&low_only, "micro", NodeSpec::default()).unwrap();
    for r in mic.rates {
        assert_eq!(r, 4);
    }

    let uni = resolve_allocation(&m, "3.0b", NodeSpec::default()).unwrap();
    for r in uni.rates {
        assert_eq!(r, 6);
    }

    let mixed = resolve_allocation(&m, "mixed", NodeSpec::default()).unwrap();
    assert_eq!(mixed.rates[0], 0);

    let min_bytes = resolve_allocation(&m, "2.0b", NodeSpec::default())
        .unwrap()
        .estimated_bytes;
    let step_bytes = 4 * 256 * 2 * 4; // +1.0 bpw on one 256x256 tensor
    let tight_gib = (min_bytes + step_bytes + 128) as f64 / (1u64 << 30) as f64;
    let solved = resolve_allocation(
        &m,
        &format!("{tight_gib:.8}g"),
        NodeSpec::default(),
    )
    .unwrap();
    assert!(!solved.budget_exceeded);
    assert_eq!(solved.rates[0], 6); // attn wins first upgrade
    assert_eq!(solved.rates[2], 4); // gate stays at 4

}

/// Upstream: `pull_tfq5_test.zig:314  test "pull tfq5: --node 0/2 and 1/2 byte-range partitioning and exact shard reconstruction"`.
#[test]
fn pull_tfq5_node_byte_range_partitioning_and_exact_shard_reconstruction() {
    let fx = build_fixture_repo();
    let dir0 = fx.root.join("out_n0");
    let dir1 = fx.root.join("out_n1");
    let st0 = execute_pull(
        None,
        Source::Local(fx.root.clone()),
        &Options {
            profile: "3.0b".into(),
            node: NodeSpec { rank: 0, world: 2 },
            dir: dir0.to_string_lossy().into_owned(),
        },
    )
    .unwrap();
    let st1 = execute_pull(
        None,
        Source::Local(fx.root.clone()),
        &Options {
            profile: "3.0b".into(),
            node: NodeSpec { rank: 1, world: 2 },
            dir: dir1.to_string_lossy().into_owned(),
        },
    )
    .unwrap();
    assert_eq!(st0.tensor_count, 3);
    assert_eq!(st1.tensor_count, 3);
    assert!(st0.range_requests > 0 && st1.range_requests > 0);

    let b0 = std::fs::read(dir0.join("weights.tffp5")).unwrap();
    let b1 = std::fs::read(dir1.join("weights.tffp5")).unwrap();
    let p0 = tensorfold_core::tfq5_format::validate_tfp5_shard(&b0).unwrap();
    let p1 = tensorfold_core::tfq5_format::validate_tfp5_shard(&b1).unwrap();

    // Col-TP q_proj (meta 0): [128x256] + [128x256] concatenates bit-for-bit.
    assert_eq!(p0.metas()[0].r, 128);
    assert_eq!(p0.metas()[0].c, 256);
    let w0_q = p0.tensor_words(&p0.metas()[0]).unwrap();
    let w1_q = p1.tensor_words(&p1.metas()[0]).unwrap();
    assert_eq!(&fx.q_r6_words[..w0_q.len()], w0_q);
    assert_eq!(&fx.q_r6_words[w0_q.len()..], w1_q);

    // Row-TP down_proj (meta 1): [256x128] + [256x128] interleaves per row-block.
    assert_eq!(p0.metas()[1].r, 256);
    assert_eq!(p0.metas()[1].c, 128);
    let blk_b: usize = 256 * 6 * 4;
    let w0_d = p0.tensor_words(&p0.metas()[1]).unwrap();
    let w1_d = p1.tensor_words(&p1.metas()[1]).unwrap();
    assert_eq!(&fx.d_r6_words[..blk_b], &w0_d[..blk_b]);
    assert_eq!(&fx.d_r6_words[blk_b..2 * blk_b], &w1_d[..blk_b]);
    assert_eq!(&fx.d_r6_words[2 * blk_b..3 * blk_b], &w0_d[blk_b..2 * blk_b]);
    assert_eq!(&fx.d_r6_words[3 * blk_b..4 * blk_b], &w1_d[blk_b..2 * blk_b]);

    // Mixed-rowblk pull + Col-TP split: br0 gets rate 4, br1 gets rate 8.
    let dm0 = fx.root.join("out_m0");
    let dm1 = fx.root.join("out_m1");
    execute_pull(
        None,
        Source::Local(fx.root.clone()),
        &Options {
            profile: "mixed".into(),
            node: NodeSpec { rank: 0, world: 2 },
            dir: dm0.to_string_lossy().into_owned(),
        },
    )
    .unwrap();
    execute_pull(
        None,
        Source::Local(fx.root.clone()),
        &Options {
            profile: "mixed".into(),
            node: NodeSpec { rank: 1, world: 2 },
            dir: dm1.to_string_lossy().into_owned(),
        },
    )
    .unwrap();
    let bytes0 = std::fs::read(dm0.join("weights.tffp5")).unwrap();
    let bytes1 = std::fs::read(dm1.join("weights.tffp5")).unwrap();
    let pm0 = tensorfold_core::tfq5_format::validate_tfp5_shard(&bytes0).unwrap();
    let pm1 = tensorfold_core::tfq5_format::validate_tfp5_shard(&bytes1).unwrap();
    assert!(pm0.metas()[0].is_mixed() && pm1.metas()[0].is_mixed());
    let r0 = pm0.rowblk_meta(&pm0.metas()[0]).unwrap();
    let r1 = pm1.rowblk_meta(&pm1.metas()[0]).unwrap();
    assert_eq!(r0.rates.as_slice(), &[4u8]);
    assert_eq!(r1.rates.as_slice(), &[8u8]);
}

/// Upstream: `pull_tfq5_test.zig:339  test "pull tfq5: XXH64 corruption rejection on weights and tables"`.
#[test]
fn pull_tfq5_xxh64_corruption_rejection_on_weights_and_tables() {
    let fx = build_fixture_repo();

    // Flip 1 byte in tier_3.0b.tffp5 weight payload -> must reject with ChecksumMismatch.
    let s6_path = fx.root.join("tier_3.0b.tffp5");
    let mut raw = std::fs::read(&s6_path).unwrap();
    let parsed = tensorfold_core::tfq5_format::validate_tfp5_shard(&raw).unwrap();
    let w_off = parsed.header().off_weights as usize;
    raw[w_off + 7] ^= 0x01;
    std::fs::write(&s6_path, &raw).unwrap();

    let out_bad = fx.root.join("out_bad");
    assert_eq!(
        execute_pull(
            None,
            Source::Local(fx.root.clone()),
            &Options {
                profile: "3.0b".into(),
                node: NodeSpec { rank: 0, world: 2 },
                dir: out_bad.to_string_lossy().into_owned(),
            },
        )
        .err(),
        Some(Error::ChecksumMismatch)
    );

    let _ = &fx.m_words;
    // Flip 1 byte in pw_v5_tables.bin -> must reject on a fresh target dir even on 2.0b.
    let tp = fx.root.join("pw_v5_tables.bin");
    let mut traw = std::fs::read(&tp).unwrap();
    traw[3] ^= 0x80;
    std::fs::write(&tp, &traw).unwrap();
    let out_bad2 = fx.root.join("out_bad2");
    assert_eq!(
        execute_pull(
            None,
            Source::Local(fx.root.clone()),
            &Options {
                profile: "2.0b".into(),
                node: NodeSpec::default(),
                dir: out_bad2.to_string_lossy().into_owned(),
            },
        )
        .err(),
        Some(Error::ChecksumMismatch)
    );
}

/// Port-added: TP byte-range planning covers Col/Row TP, scales/su/sv, mixed
/// row-block rates and run coalescing limits.
#[test]
fn pull_tfq5_range_planning_offsets_totals_and_coalescing() {
    let fx = build_fixture_repo();
    let raw = std::fs::read(fx.root.join("tfq_profiles.json")).unwrap();
    let m = Manifest::parse(&raw).unwrap();
    let q = &m.tensors[0];
    let re = q.find_rate(6).unwrap();

    // Col-TP q_proj on rank 1/2: second row-block, both column blocks.
    let rp = plan_tensor_ranges(q, re, NodeSpec { rank: 1, world: 2 }).unwrap();
    assert_eq!(rp.slice.r_local, 128);
    assert_eq!(rp.slice.c_local, 256);
    assert_eq!(rp.words_total, 2 * 256 * 6 * 4);
    assert_eq!(rp.scales_total, 2 * 2);
    assert_eq!(rp.words.len(), 1);
    assert_eq!(rp.scales.len(), 1);
    assert_eq!(rp.scales[0].len, 4);
    assert_eq!(
        rp.words[0].off,
        re.words_byte_off + 2 * 256 * 6 * 4
    );
    assert_eq!(
        rp.su.as_ref().unwrap().off,
        re.su_byte_off.unwrap()
    );
    assert_eq!(rp.su.as_ref().unwrap().len, 256 * 2);
    assert_eq!(
        rp.sv.as_ref().unwrap().off,
        re.sv_byte_off.unwrap() + 128 * 2
    );
    assert_eq!(rp.sv.as_ref().unwrap().len, 128 * 2);

    // Row-TP down_proj on rank 1/2: one column-block per row-block, so the
    // two row-blocks are not contiguous.
    let down = &m.tensors[1];
    let re_d = down.find_rate(6).unwrap();
    let rpd = plan_tensor_ranges(down, re_d, NodeSpec { rank: 1, world: 2 }).unwrap();
    assert_eq!(rpd.slice.r_local, 256);
    assert_eq!(rpd.slice.c_local, 128);
    assert_eq!(rpd.words_total, 2 * 256 * 6 * 4);
    assert_eq!(rpd.words.len(), 2);
    assert_eq!(rpd.scales.len(), 2);
    let blk = 256 * 6 * 4;
    assert_eq!(rpd.words[0].off, re_d.words_byte_off + blk);
    assert_eq!(rpd.words[1].off, re_d.words_byte_off + 3 * blk);
    assert_eq!(rpd.scales[0].off, re_d.scales_byte_off + 2);
    assert_eq!(rpd.scales[1].off, re_d.scales_byte_off + 6);
    assert_eq!(rpd.su.as_ref().unwrap().off, re_d.su_byte_off.unwrap() + 256);
    assert_eq!(rpd.su.as_ref().unwrap().len, 128 * 2);
    assert_eq!(rpd.sv.as_ref().unwrap().off, re_d.sv_byte_off.unwrap());
    assert_eq!(rpd.sv.as_ref().unwrap().len, 256 * 2);

    // Full slice coalesces all adjacent row-blocks into one range.
    let full = plan_tensor_ranges(q, re, NodeSpec { rank: 0, world: 1 }).unwrap();
    assert!(full.slice.is_full());
    assert_eq!(full.words.len(), 1);
    assert_eq!(full.words[0].len, 4 * 256 * 6 * 4);
    assert_eq!(full.scales.len(), 1);
    assert_eq!(full.scales[0].len, 8);

    // Mixed row-block rate (4, 8) uses each block's own byte length and offset.
    let re_m = q.find_rate(0).unwrap();
    let rpm = plan_tensor_ranges(q, re_m, NodeSpec { rank: 0, world: 1 }).unwrap();
    let mixed_total = 2 * 256 * 4 * 4 + 2 * 256 * 8 * 4;
    assert_eq!(rpm.words_total, mixed_total);
    assert_eq!(
        rpm.words.iter().map(|r| r.len).sum::<u64>(),
        mixed_total
    );
    assert_eq!(rpm.words[0].off, re_m.words_byte_off);
    assert_eq!(rpm.scales_total, 8);
    assert_eq!(
        rpm.su.as_ref().unwrap().off,
        re_m.su_byte_off.unwrap()
    );
    assert_eq!(
        rpm.sv.as_ref().unwrap().off,
        re_m.sv_byte_off.unwrap()
    );

    // Coalescing drops empty ranges, joins adjacent ones within the cap, and
    // splits a run larger than the 16 MiB cap.
    let br = |off: u64, len: u64| plan::ByteRange { off, len };
    let input = [
        br(0, 10),
        br(10, 0),
        br(10, 10),
        br(25, 5),
    ];
    assert_eq!(
        plan::coalesce_ranges(&input, 100),
        vec![br(0, 20), br(25, 5)]
    );
    let cap = plan::MAX_RUN_BYTES;
    let big = [br(0, cap), br(cap, cap)];
    assert_eq!(
        plan::coalesce_ranges(&big, cap),
        vec![br(0, cap), br(cap, cap)]
    );
}

/// Port-added: a resumed valid weight part is counted and not refetched; the
/// parts directory is removed and the receipt records the node.
#[test]
fn pull_tfq5_executor_resumes_parts_and_writes_receipt() {
    let fx = build_fixture_repo();
    let out_dir = fx.root.join("out_resume");
    let parts = out_dir.join(".tfq_pull_parts");
    std::fs::create_dir_all(&parts).unwrap();
    let q_part = parts.join("layers.0.self_attn.q_proj_r6_n0of1.part");
    std::fs::write(&q_part, &fx.q_r6_words).unwrap();
    let o = Options {
        profile: "3.0b".into(),
        node: NodeSpec::default(),
        dir: out_dir.to_string_lossy().into_owned(),
    };
    let stats = execute_pull(None, Source::Local(fx.root.clone()), &o).unwrap();
    // The pre-seeded q_proj part is verified and reused, so its bytes count as
    // resumed and no range request fetches them again.
    let cfg_len = b"{\"model_type\":\"llama\",\"hidden_size\":256}\n".len() as u64;
    assert_eq!(stats.resumed_bytes, fx.q_r6_words.len() as u64);
    assert_eq!(stats.full_requests, 3, "manifest + tables + config");
    assert_eq!(stats.tensor_count, 3);
    assert_eq!(stats.avg_bpw, 3.0);
    assert!(stats.shard_bytes > 0);
    assert!(!parts.exists(), "parts directory removed after success");
    let receipt = std::fs::read_to_string(out_dir.join("pull_receipt.json")).unwrap();
    assert!(receipt.contains("\"profile\":\"3.0b\""), "{receipt}");
    assert!(receipt.contains("\"node\":\"0/1\""), "{receipt}");
    assert!(receipt.contains("\"tensors\":3"), "{receipt}");
    assert!(receipt.contains(&format!("\"shard_bytes\":{}", stats.shard_bytes)));

    // A corrupted part is discarded and refetched; a second run reuses the
    // tables/config and re-fetches weights (their part dir was cleaned).
    let parts2 = out_dir.join(".tfq_pull_parts");
    std::fs::create_dir_all(&parts2).unwrap();
    let mut bad = fx.q_r6_words.clone();
    bad[0] ^= 0xFF;
    std::fs::write(parts2.join("layers.0.self_attn.q_proj_r6_n0of1.part"), &bad).unwrap();
    let again = execute_pull(None, Source::Local(fx.root.clone()), &o).unwrap();
    assert_eq!(again.resumed_bytes, 512 + cfg_len);
    assert_eq!(again.full_requests, 1, "manifest only; tables/config resumed");
    assert!(!parts2.exists());
    let _ = &fx.d_r6_words;
    let _ = &fx.m_words;
}

/// Port-added: manifest/table refusals surface as the named errors before any
/// output shard is written.
#[test]
fn pull_tfq5_refuses_unsafe_snapshot_paths_and_bad_schema() {
    let fx = build_fixture_repo();
    let o = Options {
        profile: "3.0b".into(),
        node: NodeSpec::default(),
        dir: fx.root.join("out_refuse").to_string_lossy().into_owned(),
    };
    let safe_manifest = std::fs::read(fx.root.join("tfq_profiles.json")).unwrap();

    let unsafe_manifest = String::from_utf8_lossy(&safe_manifest).replace(
        "\"filename\":\"pw_v5_tables.bin\"",
        "\"filename\":\"../pw_v5_tables.bin\"",
    );
    std::fs::write(fx.root.join("tfq_profiles.json"), unsafe_manifest.as_bytes()).unwrap();
    assert_eq!(
        execute_pull(None, Source::Local(fx.root.clone()), &o).err(),
        Some(Error::SnapshotPath)
    );

    let bad_schema = String::from_utf8_lossy(&safe_manifest).replace(
        "\"schema\":\"tfq-profiles-v1\"",
        "\"schema\":\"tfq-profiles-v999\"",
    );
    std::fs::write(fx.root.join("tfq_profiles.json"), bad_schema.as_bytes()).unwrap();
    assert_eq!(
        execute_pull(None, Source::Local(fx.root.clone()), &o).err(),
        Some(Error::UnsupportedTfq5Schema)
    );

    std::fs::write(fx.root.join("tfq_profiles.json"), b"not json").unwrap();
    assert_eq!(
        execute_pull(None, Source::Local(fx.root.clone()), &o).err(),
        Some(Error::InvalidTfq5Manifest)
    );
    assert!(!Path::new(&o.dir).join("weights.tffp5").exists());
}


/// Port-added: TFQ5's manifest/table path checks use `pull_file.zig:210
/// snapshotPathOk` (so `.gitattributes` is allowed while TensorFold's own
/// planted names are refused), not a blanket hidden-file ban.
#[test]
fn pull_tfq5_snapshot_paths_allow_portable_dotfiles_and_refuse_tensorfold_names() {
    assert!(crate::pull::snapshot_path_ok(".gitattributes"));
    assert!(crate::pull::snapshot_path_ok("tensorfold/config.json"));
    for bad in [
        ".tensorfold-original/SHA256SUMS",
        ".TENSORFOLD-SAVE-PENDING",
        "config.json.tensorfold-rollback",
        "../pw_v5_tables.bin",
        "a/../b",
    ] {
        assert!(!crate::pull::snapshot_path_ok(bad), "{bad}");
    }
}
