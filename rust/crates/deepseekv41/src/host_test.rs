//! Host tests of the loader side: release config, synthetic pack, 2.8 bpw
//! widths, header dumps (TF_DSV41_HEADERS).
//!
//! Port of `zig/src/families/deepseek_v41/host_test.zig` (407 lines). The
//! release-config test lives in [`crate::config`]'s tests; the real-pack
//! headers test (`TF_DSV41_HEADERS`) is ignored here because its fixture
//! folder is external.

use crate::config::Config;
use crate::pack::Pack;
use crate::plan::{self, Options, Plan};

fn put_json(
    wr: &mut String,
    pos: &mut u64,
    first: &mut bool,
    skip: &str,
    name: &str,
    dtype: &str,
    shape: &[u64],
) {
    if !skip.is_empty() && name == skip {
        return;
    }
    let mut n: u64 = if dtype == "F32" || dtype == "I32" { 4 } else { 2 };
    for &d in shape {
        n *= d;
    }
    wr.push_str(&format!(
        "{}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[",
        if *first { "" } else { "," }
    ));
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            wr.push(',');
        }
        wr.push_str(&d.to_string());
    }
    wr.push_str(&format!("],\"data_offsets\":[{},{}]}}", *pos, *pos + n));
    *pos += n;
    *first = false;
}

#[allow(clippy::too_many_arguments)]
fn put_group(
    wr: &mut String,
    pos: &mut u64,
    first: &mut bool,
    skip: &str,
    p: &str,
    k: u64,
    n: u64,
    words: u64,
) {
    put_json(wr, pos, first, skip, &format!("{p}.trellis"), "I16", &[k / 16, n / 16, words]);
    put_json(wr, pos, first, skip, &format!("{p}.suh"), "F16", &[k]);
    put_json(wr, pos, first, skip, &format!("{p}.svh"), "F16", &[n]);
    put_json(wr, pos, first, skip, &format!("{p}.mul1"), "I32", &[]);
}

/// `tinyPackLen` / `tinyPackWidths`: a header-only pack for `c`, named as the
/// release packs are (`host_test.zig:38`).
pub fn tiny_pack_widths(c: &Config, extra: &str, skip: &str, widths: Option<&[u64]>) -> (String, u64) {
    let mut wr = String::from("{");
    let mut at: u64 = 0;
    let mut first = true;
    let d = u64::from(c.hidden);
    let mut l: u32 = 0;
    while l < c.all_layers() {
        let p = if l < c.layers {
            format!("layers.{l}")
        } else {
            format!("mtp.{}", l - c.layers)
        };
        let e_count: u64 = u64::from(if l < c.layers {
            c.experts
        } else {
            c.dspark_experts
        });
        for s in ["attn_norm.weight", "ffn_norm.weight"] {
            put_json(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.{s}"),
                "BF16",
                &[d],
            );
        }
        for s in ["attn", "ffn"] {
            put_json(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.hc_{s}_fn"),
                "F32",
                &[24, 4 * d],
            );
            put_json(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.hc_{s}_base"),
                "F32",
                &[24],
            );
            put_json(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.hc_{s}_scale"),
                "F32",
                &[3],
            );
        }
        put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.q_norm.weight"), "BF16", &[u64::from(c.q_lora)]);
        put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.kv_norm.weight"), "BF16", &[u64::from(c.head_dim)]);
        put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.attn_sink"), "F32", &[u64::from(c.heads)]);
        put_group(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.wq_a"), d, u64::from(c.q_lora), 64);
        put_group(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.wkv"), d, u64::from(c.head_dim), 80);
        put_group(
            &mut wr,
            &mut at,
            &mut first,
            skip,
            &format!("{p}.attn.wq_b"),
            u64::from(c.q_lora),
            u64::from(c.heads * c.head_dim),
            64,
        );
        for g in 0..c.o_groups {
            put_group(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.attn.wo_a.slice.{g}"),
                u64::from(c.heads / c.o_groups * c.head_dim),
                u64::from(c.o_lora),
                64,
            );
        }
        put_group(
            &mut wr,
            &mut at,
            &mut first,
            skip,
            &format!("{p}.attn.wo_b"),
            u64::from(c.o_groups * c.o_lora),
            d,
            64,
        );
        if l < c.layers && c.kv_sources.contains(&l) {
            put_group(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.compressor.wkv"), d, u64::from(c.head_dim), 80);
            if c.compress_ratio(l) == 2 {
                put_group(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.compressor.wgate"), d, u64::from(c.head_dim), 80);
            }
            put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.compressor.norm.weight"), "BF16", &[u64::from(c.head_dim)]);
            put_group(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.attn.indexer.wk"),
                u64::from(c.head_dim),
                u64::from(c.index_dim),
                128,
            );
            put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.attn.indexer.k_norm.weight"), "BF16", &[u64::from(c.index_dim)]);
        }
        if l < c.layers && c.index_sources.contains(&l) {
            put_group(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.attn.indexer.wq_b"),
                u64::from(c.q_lora),
                u64::from(c.index_heads * c.index_dim),
                80,
            );
            put_json(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.attn.indexer.weights_proj.weight"),
                "BF16",
                &[u64::from(c.index_heads), d],
            );
        }
        if c.engram_layers.contains(&l) {
            put_group(
                &mut wr,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.engram.wkv"),
                u64::from(c.hash_cols() * c.engram_head_dim),
                u64::from(c.engram_max_ngram + 1) * d,
                64,
            );
            put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.engram.q_weight"), "BF16", &[u64::from(c.hc_mult), d]);
            put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.engram.k_weight"), "BF16", &[u64::from(c.hc_mult), d]);
        }
        put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.ffn.gate.weight"), "BF16", &[e_count, d]);
        put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.ffn.gate.bias"), "F32", &[e_count]);
        put_json(&mut wr, &mut at, &mut first, skip, &format!("{p}.ffn.gate.bias_vl"), "F32", &[e_count]);
        for m in ["w1", "w2", "w3"] {
            let kn: [u64; 2] = if m == "w2" {
                [u64::from(c.expert_width), d]
            } else {
                [d, u64::from(c.expert_width)]
            };
            put_group(&mut wr, &mut at, &mut first, skip, &format!("{p}.ffn.shared_experts.{m}"), kn[0], kn[1], 80);
            let mut e: u64 = 0;
            while e < e_count {
                // block 2: expert 1's down projection at 3 bits, expert 3's
                // gate at 3 bits (a gate/up width mismatch)
                let words: u64 = if let Some(ws) = widths {
                    ws[(e as usize) % ws.len()]
                } else if l == 2 && ((e == 1 && m == "w2") || (e == 3 && m == "w1")) {
                    48
                } else {
                    32
                };
                put_group(
                    &mut wr,
                    &mut at,
                    &mut first,
                    skip,
                    &format!("{p}.ffn.experts.{e}.{m}"),
                    kn[0],
                    kn[1],
                    words,
                );
                e += 1;
            }
        }
        l += 1;
    }
    put_json(&mut wr, &mut at, &mut first, skip, "embed.weight", "BF16", &[u64::from(c.vocab), d]);
    put_json(&mut wr, &mut at, &mut first, skip, "norm.weight", "BF16", &[d]);
    put_group(&mut wr, &mut at, &mut first, skip, "head", d, u64::from(c.vocab), 96);
    let last = c.mtp_layers - 1;
    put_group(&mut wr, &mut at, &mut first, skip, &format!("mtp.{last}.main_proj"), 3 * d, d, 64);
    for s in ["main_norm", "norm"] {
        put_json(&mut wr, &mut at, &mut first, skip, &format!("mtp.{last}.{s}.weight"), "BF16", &[d]);
    }
    for s in ["embed", "head"] {
        put_json(
            &mut wr,
            &mut at,
            &mut first,
            skip,
            &format!("mtp.{last}.markov_head.{s}.weight"),
            "BF16",
            &[u64::from(c.vocab), u64::from(c.dspark_markov_rank)],
        );
    }
    put_json(
        &mut wr,
        &mut at,
        &mut first,
        skip,
        &format!("mtp.{last}.confidence_head.proj.weight"),
        "F32",
        &[1, d + u64::from(c.dspark_markov_rank)],
    );
    put_json(&mut wr, &mut at, &mut first, skip, "vision.norm.weight", "BF16", &[d]);
    put_json(&mut wr, &mut at, &mut first, skip, "image_start", "BF16", &[d]);
    if !extra.is_empty() {
        put_json(&mut wr, &mut at, &mut first, skip, extra, "BF16", &[4]);
    }
    wr.push('}');
    (wr, at)
}

pub fn tiny_pack(c: &Config, extra: &str, skip: &str) -> String {
    tiny_pack_widths(c, extra, skip, None).0
}

/// `host_test.zig:153  fn tinyPlanOf`.
pub fn tiny_plan_of(
    c: &Config,
    stored: &Config,
    extra: &str,
    skip: &str,
    rank: u32,
) -> Result<Plan, plan::Error> {
    let json = tiny_pack(stored, extra, skip);
    let mut p = Pack::new();
    p.add_header("model.safetensors", &json, u64::from(u32::MAX))
        .unwrap();
    plan::build(
        c,
        &p,
        &Options {
            rank,
            world: 2,
            ..Options::default()
        },
    )
}

pub fn tiny_plan(c: &Config, extra: &str, skip: &str, rank: u32) -> Result<Plan, plan::Error> {
    tiny_plan_of(c, c, extra, skip, rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Mode;
    use crate::named::{Builder, Kind};
    use crate::names;
    use crate::pack::Spec;
    use std::collections::HashMap;
    use tensorfold_core::exl3_layout::{self, LayoutKind, Split};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-host-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `host_test.zig:164  test "a synthetic pack: both ranks plan
    /// every block, the parts tile the full tensors, nothing is left"`.
    #[test]
    fn a_synthetic_pack_both_ranks_plan_every_block_the_parts_tile_the_full_tensors_nothing_is_left() {
        let c = Config::tiny();
        let r0 = tiny_plan(&c, "", "", 0).unwrap();
        let r1 = tiny_plan(&c, "", "", 1).unwrap();
        assert_eq!(0, r0.leftovers.len());
        assert_eq!(10, r0.layers.len());
        let l2 = &r0.layers[2];
        assert_eq!(Mode::Full, l2.mode);
        assert!(
            l2.experts[1].layout.kind == LayoutKind::Ragged
                && l2.experts[0].layout.kind == LayoutKind::Ragged
                && l2.experts[2].layout.kind == LayoutKind::Stack
        );
        assert_eq!(1, l2.gate_up_mismatch);
        assert_eq!(2, l2.experts[1].layout.widths());
        assert!(r0.layers[3].experts[1].layout.kind == LayoutKind::Stack);
        assert_eq!(4, r0.layers[8].experts[0].layout.count());
        // every split part on the two ranks adds up to the stored tensor
        for (x, y) in r0.layers.iter().zip(r1.layers.iter()) {
            for (g0, g1) in x.groups.iter().zip(y.groups.iter()) {
                if g0.split == Split::Whole {
                    assert_eq!(g0.full.trellis_bytes(), g0.part.trellis.bytes());
                } else {
                    assert_eq!(
                        g0.full.trellis_bytes(),
                        g0.part.trellis.bytes() + g1.part.trellis.bytes()
                    );
                }
            }
        }
        let h0 = r0.head.as_ref().unwrap();
        let h1 = r1.head.as_ref().unwrap();
        assert_eq!(
            h0.full.trellis_bytes(),
            h0.part.trellis.bytes() + h1.part.trellis.bytes()
        );
        assert_eq!(
            "mtp.1.main_proj",
            r0.dspark.as_ref().unwrap().main_proj.prefix
        );
        assert!(r0.dspark.as_ref().unwrap().confidence.is_some());
        assert_eq!(r0.bytes(), r1.bytes());
        // the embedding: half the vocabulary rows on each rank
        assert_eq!(128 * 256 * 2, r0.top[0].bytes);
    }

    /// Mirrors `host_test.zig:194  test "a synthetic pack: unknown names are
    /// leftovers, missing ones and wrong shapes are refused"`.
    #[test]
    fn a_synthetic_pack_unknown_names_are_leftovers_missing_ones_and_wrong_shapes_are_refused() {
        let c = Config::tiny();
        let p = tiny_plan(&c, "layers.3.attn.mystery", "", 0).unwrap();
        assert_eq!(1, p.leftovers.len());
        assert_eq!("layers.3.attn.mystery", p.leftovers[0]);
        assert_eq!(
            Err(plan::Error::MissingTensor),
            tiny_plan(&c, "", "layers.5.ffn.experts.6.w3.svh", 0).map(|_| ())
        );
        assert_eq!(
            Err(plan::Error::MissingTensor),
            tiny_plan(&c, "", "layers.4.attn.indexer.k_norm.weight", 1).map(|_| ())
        );
        let mut wide = c.clone();
        wide.q_lora = 48;
        assert_eq!(
            Err(plan::Error::UnexpectedShape),
            tiny_plan_of(&wide, &c, "", "", 0).map(|_| ())
        );
    }

    /// Mirrors `host_test.zig:208  test "a synthetic pack on disk: every
    /// planned tensor named in the reference loader's form"`.
    #[test]
    fn a_synthetic_pack_on_disk_every_planned_tensor_named_in_the_reference_loaders_form() {
        let c = Config::tiny();
        let (json, n) = tiny_pack_widths(&c, "", "", None);
        let tmp = tmp_dir("disk");
        let mut bytes = Vec::with_capacity(8 + json.len() + n as usize);
        bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
        bytes.extend_from_slice(json.as_bytes());
        bytes.resize(8 + json.len() + n as usize, 0);
        std::fs::write(tmp.join("model.safetensors"), &bytes).unwrap();
        let p = Pack::open(&tmp).unwrap();
        let pl = plan::build(
            &c,
            &p,
            &Options {
                rank: 1,
                world: 2,
                ..Options::default()
            },
        )
        .unwrap();
        let mut b = Builder::new(&p);
        b.all(&pl, c.o_groups).unwrap();
        assert_eq!(Kind::I16, b.find("L2.moe.w2.data").unwrap().kind);
        assert!(b.find("L3.moe.w2.trellis").is_some() && b.find("L3.moe.w2.data").is_none());
        let mut schema = Builder::new(&p);
        schema.metadata_only = true;
        schema.all(&pl, c.o_groups).unwrap();
        assert_eq!(b.out.len(), schema.out.len());
        for (actual, expected) in b.out.iter().zip(schema.out.iter()) {
            assert_eq!(actual.name, expected.name);
            assert_eq!(actual.kind, expected.kind);
            assert_eq!(actual.rank, expected.rank);
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(0, expected.bytes.len());
        }
        assert_eq!(
            &[8usize, 8, 16, 32],
            &b.find("L3.moe.w2.trellis").unwrap().shape[..4]
        );
        let qk = b.find("L1.engram.qk").unwrap();
        assert!(
            qk.kind == Kind::F32
                && qk.bytes.len() == 4 * c.hc_mult as usize * c.hidden as usize
        );
        assert_eq!(Kind::Bf16, b.find("L0.moe.gate").unwrap().kind);
        assert_eq!(Kind::F32, b.find("L2.attn.ix_wp").unwrap().kind);
        // rank 1 of 2: half the heads' sinks, half the vocabulary rows, wo_a's
        // one local group
        assert_eq!(
            4 * c.heads as usize / 2,
            b.find("L4.attn.sink").unwrap().bytes.len()
        );
        assert_eq!(
            2 * c.vocab as usize / 2 * c.hidden as usize,
            b.find("embed").unwrap().bytes.len()
        );
        assert!(
            b.find("L4.attn.wo_a.0.svh").is_some() && b.find("L4.attn.wo_a.1.svh").is_none()
        );
        assert!(b.find("head.trellis").is_some() && b.find("norm").is_some());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Mirrors `host_test.zig:275  test "the 2.8 bpw EXL3 pack: rank 0's routed
    /// and shared trellis bytes of every block match the reference loader's
    /// listing"`.
    #[test]
    fn the_2_8_bpw_exl3_pack_rank_0s_routed_shared_trellis_bytes_of_every_block_match_the_reference_listing() {
        let c = Config::default();
        let text = include_str!("../fixtures/widths-exl3-2p8.txt");
        let mut blocks = 0u32;
        let mut ragged = 0u32;
        for line in text.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let mut f = line.split(' ').filter(|s| !s.is_empty());
            let layer: u32 = f.next().unwrap().parse().unwrap();
            let mut total: u64 = 0;
            let projs = [
                ([c.hidden, c.expert_width], Split::Col),
                ([c.expert_width, c.hidden], Split::Row),
                ([c.hidden, c.expert_width], Split::Col),
            ];
            for (kn, split) in projs {
                let item = f.next().unwrap();
                let mut parts = Vec::new();
                for entry in item.split(',') {
                    let (k2, n) = entry.split_once(':').unwrap();
                    let k2: u32 = k2.parse().unwrap();
                    let n: usize = n.parse().unwrap();
                    let g = exl3_layout::Group::from_shape(&[
                        (kn[0] / 16) as usize,
                        (kn[1] / 16) as usize,
                        8 * k2 as usize,
                    ])
                    .unwrap();
                    let part = g.part(split, 0, 2).unwrap();
                    parts.extend(std::iter::repeat_n(part, n));
                }
                assert_eq!(c.experts_of(layer).0 as usize, parts.len());
                let lay = exl3_layout::Layout::of(&parts).unwrap();
                if lay.kind == LayoutKind::Ragged {
                    ragged += 1;
                }
                total += lay.trellis_bytes();
            }
            let shared = f.next().unwrap();
            for ((kn, split), s) in projs.iter().zip(shared.split(',')) {
                let g = exl3_layout::Group::from_shape(&[
                    (kn[0] / 16) as usize,
                    (kn[1] / 16) as usize,
                    8 * s.parse::<u32>().unwrap() as usize,
                ])
                .unwrap();
                total += g.part(*split, 0, 2).unwrap().trellis.bytes();
            }
            assert_eq!(f.next().unwrap().parse::<u64>().unwrap(), total);
            blocks += 1;
        }
        assert_eq!(43, blocks);
        assert!(ragged > 40);
    }

    /// Mirrors `host_test.zig:308  test "real pack headers (TF_DSV41_HEADERS:
    /// model.safetensors.index.json and <shard>.hdr dumps): planned blocks"`.
    #[test]
    #[ignore = "requires the external TF_DSV41_HEADERS pack header folder"]
    fn real_pack_headers_planned_blocks() {}

    /// Mirrors `host_test.zig:352  test "a synthetic pack: an F16 confidence
    /// head plans and keeps its stored dtype"`.
    #[test]
    fn a_synthetic_pack_an_f16_confidence_head_plans_and_keeps_its_stored_dtype() {
        let c = Config::tiny();
        let name = "mtp.1.confidence_head.proj.weight";
        let (base, len) = tiny_pack_widths(&c, "", name, None);
        let n = c.hidden + c.dspark_markov_rank;
        let json = format!(
            "{},\"{name}\":{{\"dtype\":\"F16\",\"shape\":[1,{n}],\"data_offsets\":[{len},{}]}}}}",
            &base[..base.len() - 1],
            len + 2 * u64::from(n)
        );
        let mut p = Pack::new();
        p.add_header("model.safetensors", &json, u64::from(u32::MAX))
            .unwrap();
        let r = plan::build(
            &c,
            &p,
            &Options {
                rank: 0,
                world: 2,
                ..Options::default()
            },
        )
        .unwrap();
        let conf = r.dspark.as_ref().unwrap().confidence.as_ref().unwrap();
        assert_eq!(tensorfold_core::DType::F16, conf.info.dtype);
        assert_eq!(2 * u64::from(n), conf.bytes);
    }

    /// Mirrors `host_test.zig:371  test "cold native headers preserve expert
    /// identity across three width classes on both ranks"`.
    #[test]
    fn cold_native_headers_preserve_expert_identity_across_three_width_classes_on_both_ranks() {
        let c = Config::tiny();
        let widths = [32u64, 80, 48, 32, 48, 80, 32, 48];
        let (header, bytes) = tiny_pack_widths(&c, "", "", Some(&widths));
        let mut pack = Pack::new();
        pack.add_header("cold.safetensors", &header, bytes).unwrap();
        let r0 = plan::build(
            &c,
            &pack,
            &Options {
                rank: 0,
                world: 2,
                ..Options::default()
            },
        )
        .unwrap();
        let r1 = plan::build(
            &c,
            &pack,
            &Options {
                rank: 1,
                world: 2,
                ..Options::default()
            },
        )
        .unwrap();
        let mut by_name: HashMap<String, u64> = HashMap::new();
        for (k, info) in pack.names() {
            by_name.insert(k.to_owned(), info.nbytes);
        }
        for (l0, l1) in r0.layers.iter().zip(r1.layers.iter()) {
            for (e0, e1) in l0.experts.iter().zip(l1.experts.iter()) {
                assert!(
                    e0.layout.kind == LayoutKind::Ragged && e1.layout.kind == LayoutKind::Ragged
                );
                assert_eq!(3, e0.layout.widths());
                assert_eq!(e0.layout.words, e1.layout.words);
                assert_eq!(e0.layout.offsets, e1.layout.offsets);
                let mut offset: u64 = 0;
                for (id, ((p0, p1), (n0, n1))) in e0
                    .parts
                    .iter()
                    .zip(e1.parts.iter())
                    .zip(e0.prefixes.iter().zip(e1.prefixes.iter()))
                    .enumerate()
                {
                    assert_eq!(n0, n1);
                    assert_eq!(
                        names::expert_name(&l0.prefix, id as u32, e0.proj),
                        *n0
                    );
                    assert_eq!(widths[id % widths.len()] as u32, p0.group.words);
                    assert_eq!(offset, e0.layout.byte_offset(id));
                    let stored = by_name[&format!("{n0}.trellis")];
                    assert_eq!(stored, p0.trellis.bytes() + p1.trellis.bytes());
                    offset += p0.trellis.bytes();
                }
                assert_eq!(offset, e0.layout.trellis_bytes());
            }
        }
        assert_eq!(0, r0.leftovers.len());
        assert_eq!(0, r1.leftovers.len());
    }

    const _: () = {
        let _ = std::mem::size_of::<Spec<'static>>();
    };
}
