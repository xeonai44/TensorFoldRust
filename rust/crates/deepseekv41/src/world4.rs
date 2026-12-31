//! World-four (4-way tensor-parallel) host planning walks from
//! `world4_test.zig`, `world4_stage_test.zig` and `world4_plan_test.zig`.
//!
//! Upstream files:
//! - `zig/src/families/deepseek_v41/world4_test.zig` (102 lines, 5 walks)
//! - `zig/src/families/deepseek_v41/world4_stage_test.zig` (48 lines, 2 walks)
//! - `zig/src/families/deepseek_v41/world4_plan_test.zig` (59 lines, 3 walks)
//!
//! Labelled adaptations:
//! - `calls_check.optionsOf` lives in the not-yet-merged `calls_check` port;
//!   the capture option reader is hosted here as [`options_of`] returning the
//!   host record [`CaptureOptions`] (`world`, `rank`, `r1`), because the
//!   partial `block::Options` in this tree carries only `world`/`rank`.
//!   Malformed JSON or a non-decimal world/rank returns [`Error::BadMeta`]
//!   instead of trapping.
//! - The plan fingerprint writes the same compact JSON as Zig's
//!   `std.json.Stringify.value` over the `{rank, world, layers, top, head,
//!   dspark, leftovers}` record: declaration-order object keys, enum tag
//!   names, `null` optionals and decimal literals. It is a test helper; no
//!   JSON layout is added to the production plan.
//! - `world4_test.zig:75` ("decode and padded prefill widths are local") and
//!   the emitter half of its native-prefill check call the unported
//!   `block.emit` / `block_prefill.emitPrefill` emitters, so only the
//!   `block_admission.nativePrefill` assertions of that walk are mirrored in
//!   [`tests::native_prefill_admits_one_two_and_four_and_refuses_eight`].

/// The capture options `calls_check.optionsOf` reads from `meta.json`
/// (`calls_check.zig:162  pub fn optionsOf`): TP world, TP rank and whether
/// all four R1 knobs were set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureOptions {
    pub world: u32,
    pub rank: u32,
    pub r1: bool,
}

impl Default for CaptureOptions {
    fn default() -> Self {
        CaptureOptions {
            world: 2,
            rank: 0,
            r1: false,
        }
    }
}

/// Why reading `meta.json` failed (`calls_check.zig:162`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMeta,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadMeta => "BadMeta",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The emitter options a capture ran with, from `meta.json`'s `env`
/// (`calls_check.zig:162  pub fn optionsOf`).
///
/// # Errors
/// [`Error::BadMeta`] when the JSON is malformed, `env` is not an object, or
/// `TF_TP_WORLD` / `TF_TP_RANK` is a string that is not a decimal `u32`.
pub fn options_of(meta_json: &str) -> Result<CaptureOptions, Error> {
    let meta: serde_json::Value = serde_json::from_str(meta_json).map_err(|_| Error::BadMeta)?;
    let mut o = CaptureOptions::default();
    let root = meta.as_object().ok_or(Error::BadMeta)?;
    let Some(env) = root.get("env") else {
        return Ok(o);
    };
    let env = env.as_object().ok_or(Error::BadMeta)?;
    if let Some(v) = env.get("TF_TP_WORLD") {
        if let Some(s) = v.as_str() {
            o.world = s.parse::<u32>().map_err(|_| Error::BadMeta)?;
        }
    }
    if let Some(v) = env.get("TF_TP_RANK") {
        if let Some(s) = v.as_str() {
            o.rank = s.parse::<u32>().map_err(|_| Error::BadMeta)?;
        }
    }
    let on = |k: &str| env.get(k).is_some_and(|v| v.as_str() == Some("1"));
    o.r1 = on("TF_DSV41_MHC_DEFER")
        && on("TF_DSV41_RG_PRUNE")
        && on("TF_DSV41_ATTN_ROPE")
        && on("TF_DSV41_RMS_FOLD");
    Ok(o)
}

#[cfg(test)]
mod fingerprint {
    use crate::config::Mode;
    use crate::names::{ExpertProj, Proj, Slice};
    use crate::pack::Info;
    use crate::plan::{Dspark, GroupPlan, LayerPlan, NativePlan, Plan};
    use tensorfold_core::exl3_layout::{Group, Layout, Part, Span, Split};

    // ---- Zig `std.json.Stringify.value`-compatible fingerprint (test helper) ----

    fn json_string(out: &mut String, s: &str) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn json_key(out: &mut String, key: &str) {
        json_string(out, key);
        out.push(':');
    }

    fn split_name(s: Split) -> &'static str {
        match s {
            Split::Whole => "whole",
            Split::Col => "col",
            Split::Row => "row",
        }
    }

    fn proj_name(p: Proj) -> &'static str {
        match p {
            Proj::WqA => "wq_a",
            Proj::Wkv => "wkv",
            Proj::WqB => "wq_b",
            Proj::WoA => "wo_a",
            Proj::WoB => "wo_b",
            Proj::CompWkv => "comp_wkv",
            Proj::CompWgate => "comp_wgate",
            Proj::IxWqB => "ix_wq_b",
            Proj::IxWk => "ix_wk",
            Proj::SharedW1 => "shared_w1",
            Proj::SharedW2 => "shared_w2",
            Proj::SharedW3 => "shared_w3",
            Proj::EngramWkv => "engram_wkv",
        }
    }

    fn expert_proj_name(p: ExpertProj) -> &'static str {
        match p {
            ExpertProj::W1 => "w1",
            ExpertProj::W2 => "w2",
            ExpertProj::W3 => "w3",
        }
    }

    fn slice_name(s: Slice) -> &'static str {
        match s {
            Slice::Whole => "whole",
            Slice::Heads => "heads",
            Slice::VocabRows => "vocab_rows",
        }
    }

    fn mode_name(m: Mode) -> &'static str {
        match m {
            Mode::Swa => "swa",
            Mode::Full => "full",
            Mode::Reindex => "reindex",
            Mode::Reuse => "reuse",
        }
    }

    fn dtype_name(d: tensorfold_core::DType) -> &'static str {
        use tensorfold_core::DType as D;
        match d {
            D::Bool => "bool",
            D::U8 => "u8",
            D::I8 => "i8",
            D::U16 => "u16",
            D::I16 => "i16",
            D::F16 => "f16",
            D::BF16 => "bf16",
            D::U32 => "u32",
            D::I32 => "i32",
            D::F32 => "f32",
            D::U64 => "u64",
            D::I64 => "i64",
            D::F64 => "f64",
            D::F8E4M3 => "f8_e4m3",
            D::F8E5M2 => "f8_e5m2",
            D::F8E8M0 => "f8_e8m0",
        }
    }

    fn write_group(out: &mut String, g: &Group) {
        out.push_str("{\"k_tiles\":");
        out.push_str(&g.k_tiles.to_string());
        out.push_str(",\"n_tiles\":");
        out.push_str(&g.n_tiles.to_string());
        out.push_str(",\"words\":");
        out.push_str(&g.words.to_string());
        out.push('}');
    }

    fn write_span(out: &mut String, s: &Span) {
        out.push_str("{\"offset\":");
        out.push_str(&s.offset.to_string());
        out.push_str(",\"len\":");
        out.push_str(&s.len.to_string());
        out.push_str(",\"stride\":");
        out.push_str(&s.stride.to_string());
        out.push_str(",\"count\":");
        out.push_str(&s.count.to_string());
        out.push('}');
    }

    fn write_part(out: &mut String, p: &Part) {
        out.push_str("{\"group\":");
        write_group(out, &p.group);
        out.push_str(",\"trellis\":");
        write_span(out, &p.trellis);
        out.push_str(",\"suh\":");
        write_span(out, &p.suh);
        out.push_str(",\"svh\":");
        write_span(out, &p.svh);
        out.push('}');
    }

    fn write_group_plan(out: &mut String, g: &GroupPlan) {
        out.push('{');
        json_key(out, "proj");
        json_string(out, proj_name(g.proj));
        out.push(',');
        json_key(out, "prefix");
        json_string(out, &g.prefix);
        out.push(',');
        json_key(out, "split");
        json_string(out, split_name(g.split));
        out.push(',');
        json_key(out, "full");
        write_group(out, &g.full);
        out.push(',');
        json_key(out, "part");
        write_part(out, &g.part);
        out.push(',');
        json_key(out, "marker");
        match &g.marker {
            Some(m) => json_string(out, m),
            None => out.push_str("null"),
        }
        out.push(',');
        json_key(out, "slice");
        out.push_str(&g.slice.to_string());
        out.push('}');
    }

    fn write_info(out: &mut String, i: &Info) {
        out.push('{');
        json_key(out, "file");
        out.push_str(&i.file.to_string());
        out.push(',');
        json_key(out, "dtype");
        json_string(out, dtype_name(i.dtype));
        out.push(',');
        json_key(out, "rank");
        out.push_str(&i.rank.to_string());
        out.push(',');
        json_key(out, "shape");
        out.push('[');
        for (n, d) in i.shape.iter().enumerate() {
            if n > 0 {
                out.push(',');
            }
            out.push_str(&d.to_string());
        }
        out.push_str("],");
        json_key(out, "start");
        out.push_str(&i.start.to_string());
        out.push(',');
        json_key(out, "nbytes");
        out.push_str(&i.nbytes.to_string());
        out.push('}');
    }

    fn write_native_plan(out: &mut String, n: &NativePlan) {
        out.push('{');
        json_key(out, "name");
        json_string(out, &n.name);
        out.push(',');
        json_key(out, "info");
        write_info(out, &n.info);
        out.push(',');
        json_key(out, "slice");
        json_string(out, slice_name(n.slice));
        out.push(',');
        json_key(out, "bytes");
        out.push_str(&n.bytes.to_string());
        out.push('}');
    }

    fn write_layout(out: &mut String, l: &Layout) {
        out.push('{');
        json_key(out, "kind");
        json_string(
            out,
            match l.kind {
                tensorfold_core::exl3_layout::LayoutKind::Stack => "stack",
                tensorfold_core::exl3_layout::LayoutKind::Ragged => "ragged",
            },
        );
        out.push(',');
        json_key(out, "k_tiles");
        out.push_str(&l.k_tiles.to_string());
        out.push(',');
        json_key(out, "n_tiles");
        out.push_str(&l.n_tiles.to_string());
        out.push(',');
        json_key(out, "words");
        out.push('[');
        for (i, w) in l.words.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&w.to_string());
        }
        out.push_str("],");
        json_key(out, "offsets");
        out.push('[');
        for (i, o) in l.offsets.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&o.to_string());
        }
        out.push_str("],");
        json_key(out, "elements");
        out.push_str(&l.elements.to_string());
        out.push('}');
    }

    fn write_layer(out: &mut String, l: &LayerPlan) {
        out.push('{');
        json_key(out, "index");
        out.push_str(&l.index.to_string());
        out.push(',');
        json_key(out, "prefix");
        json_string(out, &l.prefix);
        out.push(',');
        json_key(out, "mode");
        json_string(out, mode_name(l.mode));
        out.push(',');
        json_key(out, "groups");
        out.push('[');
        for (i, g) in l.groups.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_group_plan(out, g);
        }
        out.push_str("],");
        json_key(out, "natives");
        out.push('[');
        for (i, n) in l.natives.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_native_plan(out, n);
        }
        out.push_str("],");
        json_key(out, "experts");
        out.push('[');
        for (i, e) in l.experts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('{');
            json_key(out, "proj");
            json_string(out, expert_proj_name(e.proj));
            out.push(',');
            json_key(out, "parts");
            out.push('[');
            for (j, p) in e.parts.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                write_part(out, p);
            }
            out.push_str("],");
            json_key(out, "prefixes");
            out.push('[');
            for (j, pre) in e.prefixes.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                json_string(out, pre);
            }
            out.push_str("],");
            json_key(out, "layout");
            write_layout(out, &e.layout);
            out.push('}');
        }
        out.push_str("],");
        json_key(out, "gate_up_mismatch");
        out.push_str(&l.gate_up_mismatch.to_string());
        out.push('}');
    }

    fn write_dspark(out: &mut String, d: &Dspark) {
        out.push('{');
        json_key(out, "main_proj");
        write_group_plan(out, &d.main_proj);
        out.push(',');
        json_key(out, "natives");
        out.push('[');
        for (i, n) in d.natives.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_native_plan(out, n);
        }
        out.push_str("],");
        json_key(out, "confidence");
        match &d.confidence {
            Some(c) => write_native_plan(out, c),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// The `{rank, world, layers, top, head, dspark, leftovers}` JSON string Zig's
    /// `std.json.Stringify.value` writes in `world4_plan_test.zig:16 fingerprint`.
    pub(super) fn fingerprint_json(p: &Plan) -> String {
        let mut out = String::new();
        out.push('{');
        json_key(&mut out, "rank");
        out.push_str(&p.rank.to_string());
        out.push(',');
        json_key(&mut out, "world");
        out.push_str(&p.world.to_string());
        out.push(',');
        json_key(&mut out, "layers");
        out.push('[');
        for (i, l) in p.layers.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_layer(&mut out, l);
        }
        out.push_str("],");
        json_key(&mut out, "top");
        out.push('[');
        for (i, n) in p.top.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_native_plan(&mut out, n);
        }
        out.push_str("],");
        json_key(&mut out, "head");
        match &p.head {
            Some(h) => write_group_plan(&mut out, h),
            None => out.push_str("null"),
        }
        out.push(',');
        json_key(&mut out, "dspark");
        match &p.dspark {
            Some(d) => write_dspark(&mut out, d),
            None => out.push_str("null"),
        }
        out.push(',');
        json_key(&mut out, "leftovers");
        out.push('[');
        for (i, s) in p.leftovers.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            json_string(&mut out, s);
        }
        out.push_str("]}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_admission;
    use crate::config::Config;
    use crate::names::Slice;
    use crate::pack::{Pack, Spec, image};
    use crate::partition;
    use crate::plan::{self, NativePlan, Options, Plan};
    use fingerprint::fingerprint_json;
    use sha2::{Digest, Sha256};
    use tensorfold_core::exl3_layout::{Group, Split};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-world4-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn default_pack() -> Pack {
        let cfg = Config::default();
        let header = crate::host_test::tiny_pack(&cfg, "", "");
        let mut p = Pack::new();
        p.add_header("model.safetensors", &header, u64::MAX)
            .unwrap();
        p
    }

    fn plans_digest(worlds: &[u32]) -> String {
        let cfg = Config::default();
        let pack = default_pack();
        let mut hash = Sha256::new();
        for &world in worlds {
            for rank in 0..world {
                let p = plan::build(
                    &cfg,
                    &pack,
                    &Options {
                        rank,
                        world,
                        ..Options::default()
                    },
                )
                .unwrap();
                hash.update(fingerprint_json(&p).as_bytes());
            }
        }
        let digest = hash.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }

    /// Mirrors `world4_test.zig:6  test "world four: the default expert width is admitted"`.
    #[test]
    fn the_default_expert_width_is_admitted() {
        let c = Config::default();
        assert_eq!(
            block_admission::options(
                &c,
                &block_admission::Options {
                    world: 4,
                    rank: 0,
                    ..block_admission::Options::default()
                },
                &[0],
                1
            ),
            Ok(())
        );
        assert_eq!(2304, c.expert_width);
    }

    /// Mirrors `world4_test.zig:12  test "world four: block shares cover each width once in order"`.
    #[test]
    fn block_shares_cover_each_width_once_in_order() {
        for width in [128u32, 256, 512, 2304, 7168, 129280] {
            for world in [1usize, 2, 4] {
                if (width as usize) / 128 < world {
                    continue;
                }
                let mut cursor: u32 = 0;
                let mut previous: u32 = u32::MAX;
                for rank in 0..world {
                    let p = partition::share(width, rank, world).unwrap();
                    assert_eq!(cursor, p.lo);
                    assert!(p.len % 128 == 0 && p.len > 0);
                    assert!(p.len <= previous && previous - p.len <= 128 || rank == 0);
                    previous = p.len;
                    cursor += p.len;
                }
                assert_eq!(width, cursor);
            }
        }
        assert_eq!(
            partition::share(2304, 0, 0),
            Err(partition::Error::SplitNotOnBlocks)
        );
        assert_eq!(
            partition::share(2305, 0, 4),
            Err(partition::Error::SplitNotOnBlocks)
        );
        assert_eq!(
            partition::share(128, 0, 4),
            Err(partition::Error::SplitNotOnBlocks)
        );
        assert_eq!(
            partition::share(2304, 4, 4),
            Err(partition::Error::SplitNotOnBlocks)
        );
    }

    /// Mirrors `world4_test.zig:35  test "world four: default expert and vocabulary shares keep whole blocks"`.
    #[test]
    fn default_expert_and_vocabulary_shares_keep_whole_blocks() {
        let cfg = Config::default();
        for (rank, (expert, vocab)) in
            [(640u32, 32384u32), (640, 32384), (512, 32256), (512, 32256)]
                .into_iter()
                .enumerate()
        {
            assert_eq!(
                expert,
                partition::share(cfg.expert_width, rank, 4).unwrap().len
            );
            assert_eq!(vocab, partition::share(cfg.vocab, rank, 4).unwrap().len);
            assert_eq!(
                block_admission::options(
                    &cfg,
                    &block_admission::Options {
                        world: 4,
                        rank: rank as u32,
                        ..block_admission::Options::default()
                    },
                    &[0],
                    1
                ),
                Ok(())
            );
        }
    }

    /// Mirrors `world4_test.zig:42  test "world four: trellis and scale spans retain all blocks and legacy parts"`.
    #[test]
    fn trellis_and_scale_spans_retain_all_blocks_and_legacy_parts() {
        for g in [
            Group {
                k_tiles: 448,
                n_tiles: 144,
                words: 32,
            },
            Group {
                k_tiles: 144,
                n_tiles: 448,
                words: 48,
            },
            Group {
                k_tiles: 448,
                n_tiles: 8080,
                words: 96,
            },
        ] {
            for split in [Split::Row, Split::Col] {
                for world in [1u32, 2] {
                    for rank in 0..world {
                        assert_eq!(
                            g.part(split, rank, world).unwrap(),
                            partition::group(g, split, rank, world).unwrap()
                        );
                    }
                }
                let mut bytes: u64 = 0;
                let mut scale: u64 = 0;
                for rank in 0..4u32 {
                    let p = partition::group(g, split, rank, 4).unwrap();
                    assert_eq!(bytes, p.trellis.offset);
                    assert_eq!(
                        scale,
                        if split == Split::Row {
                            p.suh.offset
                        } else {
                            p.svh.offset
                        }
                    );
                    bytes += p.trellis.len;
                    scale += if split == Split::Row {
                        p.suh.len
                    } else {
                        p.svh.len
                    };
                }
                assert_eq!(
                    if split == Split::Row {
                        g.trellis_bytes()
                    } else {
                        u64::from(g.n_tiles) * g.tile_bytes()
                    },
                    bytes
                );
                assert_eq!(
                    2 * u64::from(if split == Split::Row { g.k() } else { g.n() }),
                    scale
                );
            }
        }
    }

    /// Mirrors the host half of `world4_test.zig:75` ("decode and padded
    /// prefill widths are local"): the `block_admission.nativePrefill` gate.
    /// The emitter width inspection needs the unported `block.emit` /
    /// `block_prefill.emitPrefill` call lists.
    #[test]
    fn native_prefill_admits_one_two_and_four_and_refuses_eight() {
        let cfg = Config::default();
        for world in [1u32, 2, 4] {
            assert_eq!(block_admission::native_prefill(&cfg, world), Ok(()));
        }
        assert_eq!(
            block_admission::native_prefill(&cfg, 8),
            Err(block_admission::Error::UnsupportedPrefillHeads)
        );
    }

    /// Mirrors `world4_stage_test.zig:6  test "world four: captured programs retain their rank and world"`.
    #[test]
    fn captured_programs_retain_their_rank_and_world() {
        let tmp = tmp_dir("meta");
        std::fs::write(
            tmp.join("meta.json"),
            "{\"env\":{\"TF_TP_WORLD\":\"4\",\"TF_TP_RANK\":\"3\"}}",
        )
        .unwrap();
        let text = std::fs::read_to_string(tmp.join("meta.json")).unwrap();
        let o = options_of(&text).unwrap();
        assert_eq!(4, o.world);
        assert_eq!(3, o.rank);
        assert!(!o.r1);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Port-added: the `meta.json` option reader defaults, R1 conjunction and
    /// malformed inputs.
    #[test]
    fn port_added_capture_options_defaults_r1_and_refusals() {
        assert_eq!(
            options_of("{}").unwrap(),
            CaptureOptions {
                world: 2,
                rank: 0,
                r1: false
            }
        );
        assert_eq!(
            options_of("{\"env\":{}}").unwrap(),
            CaptureOptions::default()
        );
        let all = "{\"env\":{\"TF_DSV41_MHC_DEFER\":\"1\",\"TF_DSV41_RG_PRUNE\":\"1\",\"TF_DSV41_ATTN_ROPE\":\"1\",\"TF_DSV41_RMS_FOLD\":\"1\"}}";
        assert!(options_of(all).unwrap().r1);
        let one_off = "{\"env\":{\"TF_DSV41_MHC_DEFER\":\"1\",\"TF_DSV41_RG_PRUNE\":\"1\",\"TF_DSV41_ATTN_ROPE\":\"1\",\"TF_DSV41_RMS_FOLD\":\"0\"}}";
        assert!(!options_of(one_off).unwrap().r1);
        // non-string world/rank are ignored, as upstream's `.string` check
        assert_eq!(
            options_of("{\"env\":{\"TF_TP_WORLD\":4,\"TF_TP_RANK\":3}}")
                .unwrap()
                .world,
            2
        );
        assert_eq!(options_of("not json"), Err(Error::BadMeta));
        assert_eq!(
            options_of("{\"env\":{\"TF_TP_WORLD\":\"-1\"}}"),
            Err(Error::BadMeta)
        );
        assert_eq!(options_of("{\"env\":\"x\"}"), Err(Error::BadMeta));
    }

    /// Mirrors `world4_stage_test.zig:20  test "world four: embedding shard reads use each rank's global offset"`.
    #[test]
    fn embedding_shard_reads_use_each_ranks_global_offset() {
        let width = 768usize;
        let hidden = 2usize;
        let mut file = image(&[Spec {
            name: "embed.weight",
            dtype: "BF16",
            shape: &[width, hidden],
            fill: 0,
        }])
        .unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        for i in 0..width * hidden {
            file[start + i * 2..start + i * 2 + 2].copy_from_slice(&(i as u16).to_le_bytes());
        }
        let tmp = tmp_dir("embed");
        std::fs::write(tmp.join("model.safetensors"), &file).unwrap();
        let pack = Pack::open(&tmp).unwrap();
        for rank in 0..4u32 {
            let part = partition::share(width as u32, rank as usize, 4).unwrap();
            let info = pack.need("embed.weight").unwrap();
            let plan = Plan {
                rank,
                world: 4,
                layers: Vec::new(),
                top: vec![NativePlan {
                    name: "embed.weight".to_owned(),
                    info,
                    slice: Slice::VocabRows,
                    bytes: u64::from(part.len) * hidden as u64 * 2,
                }],
                head: None,
                dspark: None,
                leftovers: Vec::new(),
            };
            let mut b = crate::named::Builder::new(&pack);
            b.top(&plan).unwrap();
            let embed = b.find("embed").unwrap();
            assert_eq!(part.len as usize, embed.shape[0]);
            assert_eq!(part.len as usize * hidden * 2, embed.bytes.len());
            for i in 0..part.len as usize * hidden {
                let v = u16::from_le_bytes(embed.bytes[i * 2..i * 2 + 2].try_into().unwrap());
                assert_eq!((part.lo * hidden as u32 + i as u32) as u16, v);
            }
        }
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Mirrors `world4_plan_test.zig:34  test "world four: default configuration plans every rank without payload reads"`.
    #[test]
    fn default_configuration_plans_every_rank_without_payload_reads() {
        let cfg = Config::default();
        let pack = default_pack();
        for rank in 0..4u32 {
            let p = plan::build(
                &cfg,
                &pack,
                &Options {
                    rank,
                    world: 4,
                    ..Options::default()
                },
            )
            .unwrap();
            assert_eq!(cfg.all_layers() as usize, p.layers.len());
            assert_eq!(0, p.leftovers.len());
        }
    }

    /// Mirrors `world4_plan_test.zig:48  test "world four: world one and two plans retain their main fingerprint"`.
    #[test]
    fn world_one_and_two_plans_retain_their_main_fingerprint() {
        let hex = plans_digest(&[1, 2]);
        assert_eq!(
            "0b2e082e4d244eec2d631a0da6f4495a5ccf73259f9384faea2167507169b5f5",
            hex
        );
    }

    /// Mirrors `world4_plan_test.zig:53  test "world four: its own plans retain their main fingerprint"`.
    #[test]
    fn its_own_plans_retain_their_main_fingerprint() {
        let hex = plans_digest(&[4]);
        assert_eq!(
            "0e980dd2b1df61f26511b6c993e2e581bd88c38da2882dbaf71585a1ec981b7d",
            hex
        );
    }
}
