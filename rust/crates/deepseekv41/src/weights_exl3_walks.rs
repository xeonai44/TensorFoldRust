//! Host walks for an EXL3 pack's trellis admission.
//!
//! Mirrors the remaining walks of
//! `zig/src/families/deepseek_v41/metal/weights_exl3_test.zig` (`:78`
//! layer group placement and markers, `:108` trellis group over a dense
//! sibling, `:130` admission refusal table, `:213` `bf16_exact` NaN payload
//! and inexact-low-bit checks) over the already-ported host admission
//! modules (`metal_admission_host`, `pack`, `projection`, `names`). The
//! synthetic safetensors image builder mirrors
//! `metal/exl3_fixture.zig:61`-`:101`: groups write a trellis, `suh`/`svh`
//! scales and the codebook's marker tensor; widths cycle over `mcg` 4,
//! `mul1` 5, `3INST` 6 and `mul1` 8 half-bits (`:14`).
//!
//! Labelled adaptations: the fixture writes a real `model.safetensors` in a
//! PID-unique temp directory through an owned byte buffer instead of Zig's
//! `testing.tmpDir`; random fixture words/scales become deterministic zero
//! words and zero f16 scales (the walks never inspect their values), while
//! markers carry their exact little-endian magic; `Pack::open` reads the pack
//! with positional reads instead of mmap; errors are the host module's
//! flattened [`Error`] names.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tensorfold_core::DType;
use tensorfold_core::exl3_format::Codebook;
use tensorfold_core::exl3_layout;

use crate::config::{Config, Format, Ids, List};
use crate::metal_admission_host::*;
use crate::names;
use crate::pack::Pack;
use crate::projection::{self, Projection};

/// The tiny geometry of `weights_exl3_test.zig:17`-`:33`: all linears
/// multiples of 128, layer 1 a ratio-2 KV and index source.
fn config() -> Config {
    Config {
        format: Format::Exl3,
        vocab: 256,
        hidden: 256,
        layers: 2,
        heads: 4,
        q_lora: 128,
        o_lora: 128,
        o_groups: 2,
        experts: 16,
        expert_width: 256,
        compress_ratios: Ids::of(&[0, 2]),
        kv_sources: Ids::of(&[1]),
        index_sources: Ids::of(&[1]),
        candidate_source: 1,
        engram_layers: Ids::of(&[]),
        engram_rows: List::<u64, 8>::of(&[]),
        mtp_layers: 0,
        dspark_targets: Ids::of(&[]),
        ..Config::default()
    }
}

#[derive(Clone, Debug)]
struct Group {
    name: String,
    k: usize,
    n: usize,
    halves: u16,
    book: Codebook,
}

/// The cycled widths of `exl3_fixture.zig:14`.
const WIDTHS: [(u16, Codebook); 4] = [
    (4, Codebook::Mcg),
    (5, Codebook::Mul1),
    (6, Codebook::Inst3),
    (8, Codebook::Mul1),
];

fn add_group(out: &mut Vec<Group>, turn: &mut usize, name: String, k: usize, n: usize) {
    let (halves, book) = WIDTHS[*turn % WIDTHS.len()];
    *turn += 1;
    out.push(Group {
        name,
        k,
        n,
        halves,
        book,
    });
}

/// Every trellis group layer `layer` holds under `block`, in
/// `exl3_fixture.zig:26`-`:50` order with widths cycled from `turn`.
fn groups(c: &Config, block: &str, layer: u32) -> Vec<Group> {
    let mut out = Vec::new();
    let mut turn = 0usize;
    let kg = c.heads / c.o_groups * c.head_dim;
    let w = c.expert_width;
    let dense = [
        ("attn.wq_a", c.hidden, c.q_lora, true),
        ("attn.wkv", c.hidden, c.head_dim, true),
        ("attn.wq_b", c.q_lora, c.heads * c.head_dim, true),
        ("attn.wo_b", c.o_groups * c.o_lora, c.hidden, true),
        (
            "attn.compressor.wkv",
            c.hidden,
            c.head_dim,
            c.is_kv_source(layer),
        ),
        (
            "attn.compressor.wgate",
            c.hidden,
            c.head_dim,
            c.is_kv_source(layer) && c.compress_ratio(layer) > 1,
        ),
        (
            "attn.indexer.wk",
            c.head_dim,
            c.index_dim,
            c.is_kv_source(layer),
        ),
        (
            "attn.indexer.wq_b",
            c.q_lora,
            c.index_heads * c.index_dim,
            c.is_index_source(layer),
        ),
        ("ffn.shared_experts.w1", c.hidden, w, true),
        ("ffn.shared_experts.w2", w, c.hidden, true),
        ("ffn.shared_experts.w3", c.hidden, w, true),
        (
            "engram.wkv",
            c.hash_cols() * c.engram_head_dim,
            (c.hc_mult + 1) * c.hidden,
            c.is_engram(layer),
        ),
    ];
    for (suffix, k, n, present) in dense {
        if present {
            add_group(
                &mut out,
                &mut turn,
                format!("{block}.{suffix}"),
                k as usize,
                n as usize,
            );
        }
    }
    for g in 0..c.o_groups {
        add_group(
            &mut out,
            &mut turn,
            format!("{block}.attn.wo_a.slice.{g}"),
            kg as usize,
            c.o_lora as usize,
        );
    }
    for e in 0..c.experts_of(layer).0 {
        for name in ["w1", "w2", "w3"] {
            let two = name == "w2";
            add_group(
                &mut out,
                &mut turn,
                format!("{block}.ffn.experts.{e}.{name}"),
                if two { w as usize } else { c.hidden as usize },
                if two { c.hidden as usize } else { w as usize },
            );
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fill {
    Words,
    Su,
    Sv,
    Mul1,
    Mcg,
    BadMarker,
}

#[derive(Clone, Debug)]
struct Tensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    fill: Fill,
}

fn one_group(g: &Group) -> Vec<Tensor> {
    let mut out = Vec::new();
    out.push(Tensor {
        name: format!("{}.trellis", g.name),
        dtype: "I16",
        shape: vec![g.k / 16, g.n / 16, 8 * g.halves as usize],
        fill: Fill::Words,
    });
    out.push(Tensor {
        name: format!("{}.suh", g.name),
        dtype: "F16",
        shape: vec![g.k],
        fill: Fill::Su,
    });
    out.push(Tensor {
        name: format!("{}.svh", g.name),
        dtype: "F16",
        shape: vec![g.n],
        fill: Fill::Sv,
    });
    match g.book {
        Codebook::Mul1 => out.push(Tensor {
            name: format!("{}.mul1", g.name),
            dtype: "I32",
            shape: vec![],
            fill: Fill::Mul1,
        }),
        Codebook::Mcg => out.push(Tensor {
            name: format!("{}.mcg", g.name),
            dtype: "I32",
            shape: vec![],
            fill: Fill::Mcg,
        }),
        Codebook::Inst3 => {}
    }
    out
}

fn group_tensors(gs: &[Group]) -> Vec<Tensor> {
    gs.iter().flat_map(one_group).collect()
}

fn nbytes(t: &Tensor) -> usize {
    let mut n = DType::parse(t.dtype).expect("dtype").size();
    for &d in &t.shape {
        n *= d;
    }
    n
}

/// A safetensors image over `ts` with deterministic data and exact marker
/// magic (`exl3_fixture.zig:88  image`).
fn image(ts: &[Tensor]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut head = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at = 0usize;
    for t in ts {
        let n = nbytes(t);
        let shape = t
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        head.push(',');
        write!(
            head,
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            t.name,
            t.dtype,
            shape,
            at,
            at + n
        )
        .expect("header");
        at += n;
    }
    head.push('}');
    let mut out = vec![0u8; 8 + head.len() + at];
    out[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
    out[8..8 + head.len()].copy_from_slice(head.as_bytes());
    let mut pos = 8 + head.len();
    for t in ts {
        let n = nbytes(t);
        let slot = &mut out[pos..pos + n];
        let magic = match t.fill {
            Fill::Mul1 => Some(exl3_layout::MARKER_MUL1),
            Fill::Mcg => Some(exl3_layout::MARKER_MCG),
            Fill::BadMarker => Some(exl3_layout::MARKER_MUL1 ^ 1),
            Fill::Words | Fill::Su | Fill::Sv => None,
        };
        if let Some(m) = magic {
            slot[..4].copy_from_slice(&m.to_le_bytes());
        }
        pos += n;
    }
    out
}

fn temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tensorfold-dsv41-exl3-walks-{tag}-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A pack folder holding `image`, optionally truncated or with one marker
/// poked (`weights_exl3_test.zig:42  Folder.open`).
fn open_folder(tag: &str, img: &[u8]) -> (PathBuf, Pack) {
    let dir = temp_dir(tag);
    std::fs::write(dir.join("model.safetensors"), img).unwrap();
    let pack = Pack::open(&dir).unwrap();
    (dir, pack)
}

fn close_folder(dir: PathBuf, pack: Pack) {
    drop(pack);
    let _ = std::fs::remove_dir_all(&dir);
}

fn f32_words_image(words: &[u32]) -> Vec<u8> {
    let data_len = words.len() * 4;
    let head = format!(
        "{{\"t\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        words.len(),
        data_len
    );
    let mut img = vec![0u8; 8 + head.len() + data_len];
    img[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
    img[8..8 + head.len()].copy_from_slice(head.as_bytes());
    for (i, w) in words.iter().enumerate() {
        let at = 8 + head.len() + 4 * i;
        img[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }
    img
}

/// Mirrors `weights_exl3_test.zig:78` "an EXL3 layer's groups place at the
/// config's shapes, widths and codebooks, markers checked after the fill".
#[test]
fn an_exl3_layers_groups_place_at_the_configs_shapes_widths_and_codebooks() {
    let c = config();
    let block = names::block_prefix(&c, 1);
    let gs = groups(&c, &block, 1);
    let ts = group_tensors(&gs);
    let (dir, pack) = open_folder("place", &image(&ts));
    let mut l = Loader::new(&pack);
    let p = weights_exl3_place(&mut l, &block, &c, 1).expect("layer places");
    assert_eq!(c.experts as usize, p.experts.len());
    for g in &gs {
        let got = weights_exl3_group(&mut l, &g.name, g.k as u32, g.n as u32)
            .expect("group re-reads by name");
        assert_eq!(g.halves, got.halves);
        assert_eq!(g.book, got.book);
    }
    assert!(p.dense.engram_wkv.is_none());
    assert!(p.dense.comp_wgate.is_some());
    assert!(p.dense.ix_wq_b.is_some());
    assert!(p.dense.wo_a[c.o_groups as usize].is_none());
    let mut bytes = vec![0u8; l.size];
    l.fill(&mut bytes).expect("arena fills");
    check_markers(&p, &bytes).expect("markers hold their codebooks");
    close_folder(dir, pack);
}

/// Mirrors `weights_exl3_test.zig:108` "an EXL3 group is the trellis where the
/// pack also keeps a dense sibling".
#[test]
fn an_exl3_group_is_the_trellis_where_the_pack_also_keeps_a_dense_sibling() {
    let g = Group {
        name: "layers.0.attn.wq_a".to_owned(),
        k: 256,
        n: 128,
        halves: 5,
        book: Codebook::Mul1,
    };
    let mut ts = one_group(&g);
    ts.push(Tensor {
        name: "layers.0.attn.wq_a.weight".to_owned(),
        dtype: "BF16",
        shape: vec![128, 256],
        fill: Fill::Words,
    });
    let (dir, pack) = open_folder("sibling", &image(&ts));
    let mut l = Loader::new(&pack);
    let stored = projection::read(&pack, &g.name).expect("projection reads");
    match stored {
        Projection::Dense { k, n, .. } => {
            assert_eq!(256, k);
            assert_eq!(128, n);
        }
        other => panic!("expected dense sibling, got {other:?}"),
    }
    let got = weights_exl3_group(&mut l, &g.name, 256, 128).expect("trellis group");
    assert_eq!(g.halves, got.halves);
    assert_eq!(g.book, got.book);
    assert_eq!(256, got.k);
    assert_eq!(128, got.n);
    close_folder(dir, pack);
}

/// Mirrors `weights_exl3_test.zig:130` "EXL3 admission refusals: wrong format
/// either way, shape, width, marker, truncated shard".
#[test]
fn exl3_admission_refusals_wrong_format_either_way_shape_width_marker_truncated_shard() {
    let g = Group {
        name: "layers.0.attn.wq_a".to_owned(),
        k: 256,
        n: 128,
        halves: 5,
        book: Codebook::Mul1,
    };
    {
        let ts = vec![
            Tensor {
                name: "layers.0.attn.wq_a.weight".to_owned(),
                dtype: "F8_E4M3",
                shape: vec![128, 256],
                fill: Fill::Words,
            },
            Tensor {
                name: "layers.0.attn.wq_a.scale".to_owned(),
                dtype: "F8_E8M0",
                shape: vec![4, 8],
                fill: Fill::Words,
            },
        ];
        let (dir, pack) = open_folder("fp8-as-exl3", &image(&ts));
        let mut l = Loader::new(&pack);
        assert_eq!(
            Err(Error::UnsupportedProjection),
            weights_exl3_group(&mut l, &g.name, 256, 128)
        );
        close_folder(dir, pack);
    }
    {
        let ts = one_group(&g);
        let (dir, pack) = open_folder("exl3-as-fp8", &image(&ts));
        let mut l = Loader::new(&pack);
        assert_eq!(
            Err(Error::UnsupportedProjection),
            l.fp8("layers.0", "attn.wq_a", 256, 128)
        );
        assert_eq!(
            Err(Error::BadProjectionShape),
            weights_exl3_group(&mut l, &g.name, 128, 256)
        );
        close_folder(dir, pack);
    }
    for (halves, book, want) in [
        (9u16, Codebook::Mul1, Error::UnsupportedExl3Width),
        (5, Codebook::Mcg, Error::BadMarker),
    ] {
        let mut gw = g.clone();
        gw.halves = halves;
        gw.book = book;
        let ts = one_group(&gw);
        let (dir, pack) = open_folder("width", &image(&ts));
        let mut l = Loader::new(&pack);
        assert_eq!(Err(want), weights_exl3_group(&mut l, &g.name, 256, 128));
        close_folder(dir, pack);
    }
    {
        let mut ts = one_group(&g);
        ts.push(Tensor {
            name: "layers.0.attn.wq_a.bias".to_owned(),
            dtype: "F16",
            shape: vec![128],
            fill: Fill::Words,
        });
        let (dir, pack) = open_folder("bias", &image(&ts));
        let mut l = Loader::new(&pack);
        assert_eq!(
            Err(Error::UnsupportedBias),
            weights_exl3_group(&mut l, &g.name, 256, 128)
        );
        close_folder(dir, pack);
    }
    {
        let mut ts = one_group(&g);
        ts[0].shape = vec![16, 8, 20];
        let (dir, pack) = open_folder("trellis-shape", &image(&ts));
        let mut l = Loader::new(&pack);
        assert_eq!(
            Err(Error::BadTrellis),
            weights_exl3_group(&mut l, &g.name, 256, 128)
        );
        close_folder(dir, pack);
    }
    {
        let mut ts = one_group(&g);
        ts[3].fill = Fill::BadMarker;
        let (dir, pack) = open_folder("marker", &image(&ts));
        let mut l = Loader::new(&pack);
        let p = weights_exl3_group(&mut l, &g.name, 256, 128).expect("marker queued");
        let mut bytes = vec![0u8; l.size];
        l.fill(&mut bytes).expect("arena fills");
        assert_eq!(Err(Error::BadMarker), check_marker(p, &bytes));
        close_folder(dir, pack);
    }
    {
        let ts = one_group(&g);
        let img = image(&ts);
        let dir = temp_dir("truncated");
        std::fs::write(dir.join("model.safetensors"), &img[..img.len() - 100]).unwrap();
        assert_eq!(
            Err(crate::pack::Error::BadSafetensors),
            Pack::open(&dir).map(|_| ())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Mirrors `weights_exl3_test.zig:213` "bf16_exact loader preserves F32 NaN
/// payload high bits and refuses inexact low bits".
#[test]
fn bf16_exact_loader_preserves_f32_nan_payload_high_bits_and_refuses_inexact_low_bits() {
    let words = [
        0x7fc1_0000u32,
        0x7fc0_0000,
        0xffc1_0000,
        0x8000_0000,
        0x3f80_0000,
    ];
    let want = [0x7fc1u16, 0x7fc0, 0xffc1, 0x8000, 0x3f80];
    {
        let dir = temp_dir("exact");
        std::fs::write(dir.join("model.safetensors"), f32_words_image(&words)).unwrap();
        let p = Pack::open(&dir).expect("f32 pack opens");
        let mut l = Loader::new(&p);
        let placed = l
            .add(p.need("t").unwrap(), IntoMode::Bf16Exact, 8)
            .expect("queues exact");
        let mut out = vec![0u8; l.size];
        l.fill(&mut out).expect("exact high bits fill");
        for (i, expected) in want.iter().enumerate() {
            let got = u16::from_le_bytes(
                out[placed.off + 2 * i..placed.off + 2 * i + 2]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(*expected, got);
        }
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }
    {
        let dir = temp_dir("inexact");
        std::fs::write(
            dir.join("model.safetensors"),
            f32_words_image(&[0x7fc1_0001]),
        )
        .unwrap();
        let p = Pack::open(&dir).expect("bad f32 pack opens");
        let mut l = Loader::new(&p);
        let _ = l
            .add(p.need("t").unwrap(), IntoMode::Bf16Exact, 8)
            .expect("queues exact");
        let mut out = vec![0u8; l.size];
        assert_eq!(Err(Error::InexactNative), l.fill(&mut out));
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// The remaining upstream walk (`weights_exl3_test.zig:242`, backing buffer
// limit seven shards fit, eighth refused) is already mirrored by
// `metal_weights_host::tests::mapped_shard_capacity_includes_the_arena_with_one_excess_shard_negative`
// and `published_admission_walks`; it is not duplicated here.
