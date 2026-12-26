//! Inkling 2 Mini's text checkpoint on one device rank, through the loader
//! CUDA and HIP share (`weights.rs`).
//!
//! Port of `zig/src/families/inkling2/hip_weights.zig` (54 lines) and its
//! eight fixture tests in `hip_weights_test.zig`. The HIP runtime itself is
//! replaced by the [`weights::Device`]/[`weights::Buffer`] seam; the tests'
//! recording mock implements it without a GPU.

use crate::config::Config;
use crate::plan::Plan;
use crate::weights::{self, Buffer, Device, Error, Checkpoint};

pub use crate::weights::{Controller, Layer, Queries, Weights};

/// Load every text tensor into one arena, as `loop_weights.load` does on
/// CUDA.
///
/// Upstream: `hip_weights.zig:30  pub fn load`.
///
/// # Errors
/// The shared loader's refusals.
pub fn load<D: Device>(
    device: &D,
    ck: &mut Checkpoint,
    c: &Config,
    p: Plan,
) -> Result<Weights<D::Buffer>, Error> {
    weights::load(device, ck, c, p)
}

/// A core layer's two cross-pass query rows in each matrix, as the loop's
/// messages read them.
///
/// Upstream: `hip_weights.zig:47  pub fn crossQueries`.
///
/// # Errors
/// [`Error::Inkling2NotCoreLayer`] outside the core or without the loop.
pub fn cross_queries<B: Buffer>(w: &Weights<B>, layer: u32) -> Result<Queries, Error> {
    weights::cross_queries(w, layer)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::cell::RefCell;

    use super::*;
    use crate::config::{self, Quant, Why};
    use crate::names::{self, Header, unfold};
    use crate::plan::{self, Precision};

    const MINI_HEADER: &str = include_str!("../tests/fixtures/mini_model_header.txt");
    const MINI_CONFIG: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    /// The release's 1,244 tensors less the vision tower's 422.
    const TEXT_TENSORS: usize = 822;

    #[derive(Clone, Debug)]
    struct Copy {
        dst: u64,
        src: usize,
        n: usize,
    }

    #[derive(Default)]
    struct DeviceState {
        copies: Vec<Copy>,
        sizes: Vec<usize>,
        frees: usize,
        next: u64,
        fail_alloc: bool,
        fail_src: Option<usize>,
    }

    thread_local! {
        static STATE: RefCell<Option<DeviceState>> = const { RefCell::new(None) };
    }

    fn with_state<T>(f: impl FnOnce(&mut DeviceState) -> T) -> T {
        STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            f(guard.get_or_insert_with(|| DeviceState {
                next: 1 << 40,
                ..DeviceState::default()
            }))
        })
    }

    fn reset() {
        STATE.with(|cell| {
            *cell.borrow_mut() = Some(DeviceState {
                next: 1 << 40,
                ..DeviceState::default()
            });
        });
    }

    struct MockBuffer {
        ptr: u64,
        len: usize,
    }

    impl Buffer for MockBuffer {
        fn base(&self) -> u64 {
            self.ptr
        }

        fn len(&self) -> usize {
            self.len
        }

        fn upload(&self, offset: usize, bytes: &[u8]) -> Result<(), Error> {
            let ptr = self.ptr + offset as u64;
            with_state(|s| {
                s.copies.push(Copy {
                    dst: ptr,
                    src: bytes.as_ptr() as usize,
                    n: bytes.len(),
                });
                if s.fail_src == Some(bytes.as_ptr() as usize) {
                    return Err(Error::HipFailed);
                }
                Ok(())
            })
        }

        fn free(&mut self) {
            with_state(|s| s.frees += 1);
        }
    }

    struct MockDevice;

    impl Device for MockDevice {
        type Buffer = MockBuffer;

        fn alloc(&self, len: usize) -> Result<MockBuffer, Error> {
            with_state(|s| {
                s.sizes.push(len);
                if s.fail_alloc {
                    return Err(Error::HipFailed);
                }
                let ptr = s.next;
                s.next += (len as u64).div_ceil(1 << 21) * (1 << 21);
                Ok(MockBuffer { ptr, len })
            })
        }
    }

    /// The release's model file as one mapped safetensors file: its real
    /// tensor spans over reserved, unread data.
    struct Release {
        entries: Header,
        ck: Checkpoint,
        c: Config,
        p: Plan,
    }

    impl Release {
        fn open() -> Release {
            let mut entries = unfold(MINI_HEADER, "inkling2-mini-model").unwrap();
            let mut end: u64 = 0;
            let mut ordered: Vec<String> = entries.keys().cloned().collect();
            ordered.sort();
            for name in &ordered {
                let entry = entries.get_mut(name).unwrap();
                let mut n = names::dtype_size(entry.dtype) as u64;
                for d in &entry.shape[..entry.rank] {
                    n *= *d as u64;
                }
                entry.begin = end;
                entry.end = end + n;
                end += n;
            }
            let mut ck = Checkpoint::mapped(entries.clone(), end as usize);
            ck.skip("model.visual.");
            let mut why = Why::default();
            let c = config::parse(MINI_CONFIG, &mut why).unwrap();
            let mut prec = [Precision::Nvfp4; 24];
            names::precisions(&entries, c.text.layers, &mut prec).unwrap();
            let p = plan::build(&c.text, &prec).unwrap();
            Release { entries, ck, c, p }
        }

        fn bytes(&self, name: &str) -> &[u8] {
            self.ck.bytes(name).unwrap()
        }
    }

    fn placed_expect(placed: &mut BTreeMap<String, u64>, got: u64, name: &str) {
        let at = placed.get(name).copied().expect("name uploaded");
        assert_eq!(at, got, "{name}");
    }

    /// Mirrors `hip_weights_test.zig:141  test "inkling2 hip weights: every text tensor of Mini's release lands once, 256-aligned, in one arena of the checkpoint's bytes"`.
    #[test]
    fn every_text_tensor_of_minis_release_lands_once_256_aligned_in_one_arena() {
        reset();
        let rel = Release::open();
        let mut ck = rel.ck.clone();
        let mut w = load(&MockDevice, &mut ck, &rel.c, rel.p.clone()).unwrap();
        let mut padded: usize = 0;
        let mut raw: usize = 0;
        let mut count: usize = 0;
        for (name, e) in &rel.entries {
            if name.starts_with("model.llm.") {
                padded += ((e.end - e.begin) as usize).div_ceil(256) * 256;
                raw += (e.end - e.begin) as usize;
                count += 1;
            }
        }
        assert_eq!(TEXT_TENSORS, count);
        let (sizes, copies) = with_state(|s| (s.sizes.clone(), s.copies.clone()));
        assert_eq!(vec![padded], sizes);
        assert_eq!(padded, weights::checkpoint_bytes(&ck).unwrap());
        assert_eq!(raw, w.bytes);
        assert_eq!(0, ck.unused());
        let base = w.buffers[0].base();
        let copied: usize = copies.iter().map(|c| c.n).sum();
        assert_eq!(raw, copied);
        let mut by_src: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, c) in copies.iter().enumerate() {
            by_src.insert(c.src, i);
        }
        let mut placed: BTreeMap<String, u64> = BTreeMap::new();
        let mut spans: Vec<(u64, usize)> = Vec::new();
        let mut layer_names: Vec<String> = rel
            .entries
            .keys()
            .filter(|n| n.starts_with("model.llm."))
            .cloned()
            .collect();
        layer_names.sort();
        for name in layer_names {
            let src = rel.bytes(&name);
            let mut i = *by_src.get(&(src.as_ptr() as usize)).expect("tensor uploaded");
            let dst = copies[i].dst;
            let mut done = 0usize;
            while done < src.len() {
                let c = &copies[i];
                assert_eq!(src.as_ptr() as usize + done, c.src);
                assert_eq!(dst + done as u64, c.dst);
                done += c.n;
                i += 1;
            }
            assert_eq!(src.len(), done);
            assert_eq!(0, (dst - base) % 256);
            assert!(dst >= base && dst + src.len() as u64 <= base + padded as u64);
            placed.insert(name, dst);
            spans.push((dst, src.len()));
        }
        spans.sort_by_key(|s| s.0);
        for pair in spans.windows(2) {
            assert!(pair[1].0 >= pair[0].0 + pair[0].1 as u64);
        }

        placed_expect(&mut placed, w.embed, "model.llm.embed.weight");
        placed_expect(&mut placed, w.embed_norm, "model.llm.embed_norm.weight");
        placed_expect(&mut placed, w.norm, "model.llm.norm.weight");
        placed_expect(&mut placed, w.unembed, "model.llm.unembed.weight");
        placed_expect(&mut placed, w.output_query, "model.llm.attn_res.output_query");
        placed_expect(
            &mut placed,
            w.cross_qm,
            "model.llm.middle_cycle_cross_pass_queries",
        );
        placed_expect(
            &mut placed,
            w.cross_kv,
            "model.llm.middle_cycle_cross_pass_kv_queries",
        );
        assert_eq!(24, w.layers.len());
        for (i, l) in w.layers.iter().enumerate() {
            let global = i % 6 == 5;
            let p = format!("model.llm.layers.{i}.");
            placed_expect(
                &mut placed,
                w.mlp_queries[i],
                &format!("model.llm.attn_res.mlp_queries.{i}"),
            );
            if i == 0 {
                assert_eq!(0, w.attn_queries[0]);
            } else {
                placed_expect(
                    &mut placed,
                    w.attn_queries[i],
                    &format!("model.llm.attn_res.attn_queries.{}", i - 1),
                );
            }
            let a = l.attn;
            placed_expect(&mut placed, a.wq, &format!("{p}attn.wq_du.weight"));
            placed_expect(&mut placed, a.wk, &format!("{p}attn.wk_dv.weight"));
            placed_expect(&mut placed, a.wv, &format!("{p}attn.wv_dv.weight"));
            placed_expect(&mut placed, a.wr, &format!("{p}attn.wr_du.weight"));
            placed_expect(&mut placed, a.wo, &format!("{p}attn.wo_ud.weight"));
            placed_expect(&mut placed, a.gate, &format!("{p}attn.gate_attn.weight"));
            placed_expect(&mut placed, a.sink, &format!("{p}attn.attn_sink_proj.weight"));
            placed_expect(&mut placed, a.q_scale, &format!("{p}attn.q_l2_clip.scale"));
            placed_expect(&mut placed, a.rel_scale, &format!("{p}attn.rel_l2_clip.scale"));
            placed_expect(&mut placed, a.rel_proj, &format!("{p}attn.rel_logits_proj.proj"));
            if global {
                placed_expect(&mut placed, a.k_conv, &format!("{p}attn.k_sconv.static_w"));
                placed_expect(&mut placed, a.v_conv, &format!("{p}attn.v_sconv.static_w"));
                placed_expect(&mut placed, a.k_dynamic, &format!("{p}attn.k_sconv.weight_proj"));
                placed_expect(&mut placed, a.v_dynamic, &format!("{p}attn.v_sconv.weight_proj"));
                placed_expect(&mut placed, a.norms[0], &format!("{p}q_input_norm.weight"));
                placed_expect(&mut placed, a.norms[1], &format!("{p}k_input_norm.weight"));
                placed_expect(&mut placed, a.norms[2], &format!("{p}v_input_norm.weight"));
            } else {
                placed_expect(&mut placed, a.k_conv, &format!("{p}attn.k_sconv.weight"));
                placed_expect(&mut placed, a.v_conv, &format!("{p}attn.v_sconv.weight"));
                assert_eq!([0, 0], [a.k_dynamic, a.v_dynamic]);
                for n in a.norms {
                    placed_expect(&mut placed, n, &format!("{p}attn_norm.weight"));
                }
            }
            placed_expect(&mut placed, l.attn_conv, &format!("{p}attn_sconv.weight"));
            placed_expect(&mut placed, l.mlp_norm, &format!("{p}mlp_norm.weight"));
            placed_expect(&mut placed, l.mlp_conv, &format!("{p}mlp_sconv.weight"));
            placed_expect(&mut placed, l.router, &format!("{p}mlp.gate.weight"));
            placed_expect(&mut placed, l.router_bias, &format!("{p}mlp.gate.bias"));
            let e = l.experts;
            assert_eq!(
                rel.p.layers[i].precision,
                match e.format {
                    crate::modelopt::Format::Nvfp4 => Precision::Nvfp4,
                    crate::modelopt::Format::Mxfp8 => Precision::Mxfp8,
                },
                "layer {i} precision"
            );
            assert_eq!(
                if i < 20 {
                    crate::modelopt::Format::Nvfp4
                } else {
                    crate::modelopt::Format::Mxfp8
                },
                e.format
            );
            assert_eq!(128, e.experts);
            assert_eq!(
                [2304, 2304, 2304, 1152],
                [e.w13.n, e.w13.k, e.w2.n, e.w2.k]
            );
            for (which, proj) in [("w13", e.w13), ("w2", e.w2)] {
                placed_expect(
                    &mut placed,
                    proj.codes,
                    &format!("{p}mlp.experts.{which}_weight"),
                );
                placed_expect(
                    &mut placed,
                    proj.scales,
                    &format!("{p}mlp.experts.{which}_weight_scale"),
                );
                if e.format == crate::modelopt::Format::Nvfp4 {
                    placed_expect(
                        &mut placed,
                        proj.amax,
                        &format!("{p}mlp.experts.{which}_weight_amax"),
                    );
                    placed_expect(
                        &mut placed,
                        proj.denominator,
                        &format!(
                            "{p}mlp.experts.{which}_weight_outer_scale_denominator"
                        ),
                    );
                } else {
                    assert_eq!([0, 0], [proj.amax, proj.denominator]);
                }
            }
            for (g, role) in l
                .controllers
                .iter()
                .zip(["attn", "k", "v", "mlp"])
            {
                if !(6..18).contains(&i) {
                    assert_eq!([0, 0, 0], [g.down, g.forget, g.gain]);
                    continue;
                }
                placed_expect(
                    &mut placed,
                    g.down,
                    &format!("{p}controllers.{role}.down_weight"),
                );
                placed_expect(
                    &mut placed,
                    g.forget,
                    &format!("{p}controllers.{role}.forget_weight"),
                );
                placed_expect(
                    &mut placed,
                    g.gain,
                    &format!("{p}controllers.{role}.gain_weight"),
                );
            }
        }
        assert_eq!(TEXT_TENSORS, placed.len());
        w.deinit();
        assert_eq!(1, with_state(|s| s.frees));
    }

    /// Mirrors `hip_weights_test.zig:275  test "inkling2 hip weights: a core layer's cross-pass queries are rows 2j and 2j + 1 of both matrices, j its place in the core"`.
    #[test]
    fn a_core_layers_cross_pass_queries_are_rows_2j_and_2j_plus_1() {
        reset();
        let rel = Release::open();
        let mut ck = rel.ck.clone();
        let mut w = load(&MockDevice, &mut ck, &rel.c, rel.p.clone()).unwrap();
        for layer in 6..18u32 {
            let q = cross_queries(&w, layer).unwrap();
            let row = 2 * (layer - 6) * 2304 * 4;
            assert_eq!(w.cross_qm + row as u64, q.qm);
            assert_eq!(w.cross_kv + row as u64, q.kv);
        }
        for layer in [0u32, 5, 18, 23] {
            assert_eq!(
                Err(Error::Inkling2NotCoreLayer),
                cross_queries(&w, layer)
            );
        }
        w.deinit();
    }

    /// Mirrors `hip_weights_test.zig:292  test "inkling2 hip weights: a config without the loop is refused before any device allocation"`.
    #[test]
    fn a_config_without_the_loop_is_refused_before_any_device_allocation() {
        reset();
        let rel = Release::open();
        let mut ck = rel.ck.clone();
        let mut c = rel.c;
        c.text.loop_ = None;
        assert_eq!(
            Err(Error::Inkling2LoopRequired),
            load(&MockDevice, &mut ck, &c, rel.p.clone()).map(|mut w| w.deinit())
        );
        with_state(|s| {
            assert!(s.sizes.is_empty());
            assert!(s.copies.is_empty());
        });
    }

    /// Mirrors `hip_weights_test.zig:304  test "inkling2 hip weights: the arena refuses a span past its end and keeps what it handed out"`.
    #[test]
    fn the_arena_refuses_a_span_past_its_end_and_keeps_what_it_handed_out() {
        reset();
        let rel = Release::open();
        let mut w = Weights {
            c: rel.c,
            p: rel.p.clone(),
            embed: 0,
            embed_norm: 0,
            norm: 0,
            unembed: 0,
            output_query: 0,
            attn_queries: Vec::new(),
            mlp_queries: Vec::new(),
            cross_qm: 0,
            cross_kv: 0,
            layers: Vec::new(),
            buffers: Vec::new(),
            bytes: 0,
        };
        let arena = MockDevice.alloc(512).unwrap();
        let mut l = weights::Loader {
            w: &mut w,
            arena,
            used: 0,
        };
        assert_eq!(l.arena.base(), l.alloc(200).unwrap());
        assert_eq!(Err(Error::LoopWeightsOverflow), l.alloc(300));
        assert_eq!(200, l.used);
        assert_eq!(200, l.w.bytes);
        assert_eq!(l.arena.base() + 256, l.alloc(256).unwrap());
        assert_eq!(456, l.w.bytes);
        l.arena.free();
    }

    /// Mirrors `hip_weights_test.zig:318  test "inkling2 hip weights: every visit with messages reads the rows loop_engine reads; other layers and no loop are refused"`.
    #[test]
    fn every_visit_with_messages_reads_the_rows_loop_engine_reads() {
        reset();
        let rel = Release::open();
        let mut ck = rel.ck.clone();
        let mut w = load(&MockDevice, &mut ck, &rel.c, rel.p.clone()).unwrap();
        let lp = w.c.text.loop_.unwrap();
        let h = w.c.text.hidden as usize;
        let mut visits = 0usize;
        for v in &rel.p.visits[..rel.p.n_visits as usize] {
            if v.has_messages() {
                visits += 1;
                let core_j = v.layer - lp.core_start;
                let q = cross_queries(&w, v.layer).unwrap();
                assert_eq!(
                    w.cross_qm + 2 * core_j as u64 * h as u64 * 4,
                    q.qm
                );
                assert_eq!(
                    w.cross_kv + 2 * core_j as u64 * h as u64 * 4,
                    q.kv
                );
            }
        }
        assert_eq!(24, visits);
        assert_eq!(
            Err(Error::Inkling2NotCoreLayer),
            cross_queries(&w, u32::MAX)
        );
        let loop_cfg = w.c.text.loop_;
        w.c.text.loop_ = None;
        assert_eq!(Err(Error::Inkling2NotCoreLayer), cross_queries(&w, 6));
        w.c.text.loop_ = loop_cfg;
        w.deinit();
    }

    /// Mirrors `hip_weights_test.zig:344  test "inkling2 hip weights: a failed allocation uploads nothing and a failed upload frees the arena once"`.
    #[test]
    fn a_failed_allocation_uploads_nothing_and_a_failed_upload_frees_the_arena_once() {
        reset();
        let rel = Release::open();
        with_state(|s| s.fail_alloc = true);
        let mut ck = rel.ck.clone();
        assert_eq!(
            Err(Error::HipFailed),
            load(&MockDevice, &mut ck, &rel.c, rel.p.clone()).map(|mut w| w.deinit())
        );
        with_state(|s| {
            assert!(s.copies.is_empty());
            assert_eq!(0, s.frees);
        });
        reset();
        let again = Release::open();
        let mut ck = again.ck.clone();
        let src = again
            .bytes("model.llm.layers.9.attn.wo_ud.weight")
            .as_ptr() as usize;
        with_state(|s| s.fail_src = Some(src));
        assert_eq!(
            Err(Error::HipFailed),
            load(&MockDevice, &mut ck, &again.c, again.p.clone()).map(|mut w| w.deinit())
        );
        with_state(|s| {
            assert_eq!(1, s.sizes.len());
            assert_eq!(1, s.frees);
        });
    }

    /// Mirrors `hip_weights_test.zig:364  test "inkling2 hip weights: CUDA-only expert formats refuse before allocation"`.
    #[test]
    fn cuda_only_expert_formats_refuse_before_allocation() {
        reset();
        let rel = Release::open();
        for precision in [Precision::Tfq3, Precision::Exl3] {
            let mut changed = rel.p.clone();
            changed.layers[0].precision = precision;
            let mut ck = rel.ck.clone();
            assert_eq!(
                Err(Error::UnsupportedExpertFormat),
                load(&MockDevice, &mut ck, &rel.c, changed).map(|mut w| w.deinit())
            );
            with_state(|s| {
                assert!(s.sizes.is_empty());
                assert!(s.copies.is_empty());
            });
        }
    }

    /// Mirrors `hip_weights_test.zig:379  test "inkling2 hip weights: EXL3 Mini v1 and v2 checkpoints refuse before allocation"`.
    #[test]
    fn exl3_mini_v1_and_v2_checkpoints_refuse_before_allocation() {
        reset();
        let rel = Release::open();
        let mini_json = std::str::from_utf8(MINI_CONFIG).unwrap();
        let from = "  \"quantization_config\": {\n    \"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"\n  }";
        for fmt in ["inkling2-mini-exl3-v1", "inkling2-mini-exl3-v2"] {
            let to = format!(
                "  \"quantization_config\": {{\n    \"quant_method\": \"exl3\",\n    \"format\": \"{fmt}\"\n  }}"
            );
            let edited = mini_json.replace(from, &to);
            let mut why = Why::default();
            let c = config::parse(edited.as_bytes(), &mut why).unwrap();
            assert_eq!(Quant::Exl3MiniV1, c.quant);
            let mut ck = rel.ck.clone();
            assert_eq!(
                Err(Error::UnsupportedQuant),
                load(&MockDevice, &mut ck, &c, rel.p.clone()).map(|mut w| w.deinit())
            );
            with_state(|s| {
                assert!(s.sizes.is_empty());
                assert!(s.copies.is_empty());
            });
        }
    }
}
