//! Execution-slot geometry and text tensor selection on the host.
//! Mirrors `zig/src/families/qwen3_5/loop_geometry_test.zig` (20 host tests;
//! device-only walks are listed in the tranche report).

use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::checkpoint_fixture::{self, Entry};
use tensorfold_core::quant::aggregate;
use tensorfold_qwen35::cuda_draft_config;
use tensorfold_qwen35::cuda_drafter::DrafterSelectError;
use tensorfold_qwen35::cuda_drafter::loop_route;
use tensorfold_qwen35::cuda_geometry as geometry;
use tensorfold_qwen35::cuda_mtp_dense_file as mtp_file;
use tensorfold_qwen35::cuda_mtp_memory::{EngineSizing, EngineTapError};
use tensorfold_qwen35::cuda_reuse::{Format, Layout};
use tensorfold_qwen35::cuda_scratch;
use tensorfold_qwen35::cuda_sm110;
use tensorfold_qwen35::cuda_sm110::{Arith, Geometry, Kinds, Rope, Widths};
use tensorfold_qwen35::loop_config;
use tensorfold_qwen35::loop_weights;
use tensorfold_qwen35::table::Table;
use tensorfold_safetensors::DType;

const SETTINGS: &str = "\"loop_settings\":{\"start\":4,\"end\":28,\"eval_count\":2,\"counts\":[2]},\"mhc\":{\"start\":4,\"end\":28,\"streams\":2,\"iterations\":20,\"fixed_identity\":false},";

fn config(kind: &str, extra: &str) -> String {
    let mut out = format!(
        "{{\"model_type\":\"{kind}\",\"tie_word_embeddings\":false,{extra}\"text_config\":{{"
    );
    out.push_str(
        r#""model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu","head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":32,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":4,"rms_norm_eps":1e-6,"max_position_embeddings":262144,"layer_types":["#,
    );
    for i in 0..32 {
        if i > 0 {
            out.push(',');
        }
        out.push_str(if i % 4 == 3 {
            "\"full_attention\""
        } else {
            "\"linear_attention\""
        });
    }
    out.push_str(
        "],\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}",
    );
    out
}

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> TempDir {
        let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-loop-geometry-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Mirrors `loop_geometry_test.zig:9  test "SenseNova MTP refuses DFlash2, DSpine and unsupported draft bits"`.
/// Adaptation: `cuda_draft_config::declared` takes a text config path and the
/// error words come from `cuda_drafter`; `cuda_decide::explain` has its own
/// module in `cuda_decide` (gap noted).
#[test]
fn sensenova_mtp_refuses_dflash2_dspine_and_unsupported_draft_bits() {
    let tmp = TempDir::new();
    for data in [
        r#"{"dflash_config":{}}"#,
        r#"{"dflash_config":{"selected_prefix_code_bridge":{}}}"#,
    ] {
        std::fs::write(tmp.0.join("config.json"), data).expect("write config");
        let declared = cuda_draft_config::declared(tmp.0.as_path());
        assert_eq!(
            Err(DrafterSelectError::SenseNovaDrafter),
            loop_route(declared, 4)
        );
    }
    assert!(loop_route(false, 0).is_ok());
    assert!(loop_route(false, 4).is_ok());
    assert_eq!(
        Err(DrafterSelectError::DrafterBitsUnsupported),
        loop_route(false, 8)
    );
}

/// Mirrors `loop_geometry_test.zig:35  test "SenseNova loop: geometry counts executions and keeps physical weights"`.
#[test]
fn sensenova_loop_geometry_counts_executions_and_keeps_physical_weights() {
    let bytes = config("sensenova_loop", SETTINGS);
    let g = geometry::parse(bytes.as_bytes()).expect("geometry");
    assert!(g.bf16 && !g.tied && g.loop_.is_some());
    assert_eq!(32, g.layers);
    assert_eq!(24, g.physical_deltas());
    assert_eq!(8, g.physical_attentions());
    assert_eq!(42, g.deltas());
    assert_eq!(14, g.attentions());
    assert_eq!(56, g.schedule().expect("schedule").slice().len());
    assert_eq!(42 * (g.rec_bytes() + g.conv_bytes()), g.state_bytes());
    assert_eq!(14 * 2 * 4 * 128 * 512, g.kv_bytes(128, false));
    assert!(geometry::supported(&g, 1, false, 64));
    let layout = Layout {
        g,
        format: Format::Bf16,
        cap: 128,
        at: 64,
    };
    assert_eq!(1 + 14 * 2 * 4, layout.count());
    assert_eq!(
        g.state_bytes() as u64 + 14 * 2 * 4 * 64 * 512,
        layout.total()
    );
    for loops in 1..5 {
        let overridden = g.with_loops(loops).expect("loops");
        assert_eq!(6 + 18 * loops, overridden.deltas());
        assert_eq!(2 + 6 * loops, overridden.attentions());
    }
    assert_eq!(
        Err(tensorfold_qwen35::Error::BadStageRange),
        g.stage(0, 16, false).map(|_| ())
    );
    assert!(loop_weights::loaded(&g, "lm_head.weight"));
    assert!(loop_weights::loaded(
        &g,
        "model.language_model.layers.4.mhc_attn.weight"
    ));
    assert!(!loop_weights::loaded(
        &g,
        "model.language_model.layers.3.mhc_attn.weight"
    ));
    assert!(!loop_weights::loaded(
        &g,
        "model.language_model.loop_gate.logits"
    ));
    assert!(!loop_weights::loaded(&g, "model.visual.blocks.0.weight"));
    assert!(!loop_weights::loaded(&g, "mtp.fc.weight"));
}

/// Mirrors `loop_geometry_test.zig:72  test "SenseNova loop: Qwen identity state and KV sizes stay physical"`.
#[test]
fn sensenova_loop_qwen_identity_state_and_kv_sizes_stay_physical() {
    let bytes = config("qwen3_5", "");
    let g = geometry::parse(bytes.as_bytes()).expect("geometry");
    assert!(g.loop_.is_none());
    assert_eq!(24, g.deltas());
    assert_eq!(8, g.attentions());
    assert_eq!(
        24 * (32 * 128 * 128 * 4 + 3 * (2 * 16 + 32) * 128 * 2),
        g.state_bytes()
    );
    assert_eq!(8 * 2 * 4 * 128 * 512, g.kv_bytes(128, false));
    let s = g.schedule().expect("schedule");
    for (i, step) in s.slice().iter().enumerate() {
        assert_eq!(i, step.layer);
    }
}

/// Mirrors `loop_geometry_test.zig:87  test "SenseNova loop: in-tree 2B and 27B identity geometry keeps existing state sizes"`.
#[test]
fn sensenova_loop_in_tree_2b_and_27b_identity_geometry_keeps_existing_state_sizes() {
    struct Model {
        layers: usize,
        hidden: usize,
        intermediate: usize,
        values: usize,
        queries: usize,
        kv: usize,
    }
    let models = [
        Model {
            layers: 24,
            hidden: 2048,
            intermediate: 6144,
            values: 16,
            queries: 8,
            kv: 2,
        },
        Model {
            layers: 64,
            hidden: 5120,
            intermediate: 17408,
            values: 48,
            queries: 24,
            kv: 4,
        },
    ];
    for m in models {
        let mut g = Geometry {
            hidden: m.hidden,
            intermediate: m.intermediate,
            layers: m.layers,
            vocab: 248320,
            k_heads: 16,
            v_heads: m.values,
            q_heads: m.queries,
            kv_heads: m.kv,
            eps: 1e-6,
            tied: false,
            context: 262144,
            linear: [false; 128],
            rope_plain: true,
            rope: Rope::Plain,
            arith: Arith::Qwen,
            bits: Widths::default(),
            kinds: Kinds::default(),
            ..Geometry::default()
        };
        for (i, v) in g.linear.iter_mut().enumerate().take(m.layers) {
            *v = i % 4 != 3;
        }
        let delta = m.layers * 3 / 4;
        let attention = m.layers / 4;
        assert_eq!(delta, g.deltas());
        assert_eq!(attention, g.attentions());
        assert_eq!(
            delta * (m.values * 128 * 128 * 4 + 3 * (32 + m.values) * 128 * 2),
            g.state_bytes()
        );
        assert_eq!(attention * 2 * m.kv * 128 * 512, g.kv_bytes(128, false));
    }
}

/// Mirrors `loop_geometry_test.zig:155  test "SenseNova loop: MoE and MTP configurations are refused"`.
#[test]
fn sensenova_loop_moe_and_mtp_configurations_are_refused() {
    let original = config("sensenova_loop", SETTINGS);
    let moe = original.replace(
        "\"intermediate_size\":12288",
        "\"intermediate_size\":12288,\"num_experts\":8",
    );
    assert_eq!(
        Err(tensorfold_qwen35::Error::SenseNovaMoe),
        geometry::parse(moe.as_bytes()).map(|_| ())
    );
    let mtp = original.replace(
        "\"intermediate_size\":12288",
        "\"intermediate_size\":12288,\"mtp_num_hidden_layers\":1",
    );
    assert_eq!(
        Err(tensorfold_qwen35::Error::SenseNovaMtp),
        geometry::parse(mtp.as_bytes()).map(|_| ())
    );
    let pocket = original.replace(
        "\"intermediate_size\":12288",
        "\"intermediate_size\":12288,\"tensorfold_learned_neurons\":64",
    );
    assert_eq!(
        Err(tensorfold_qwen35::Error::SenseNovaPocket),
        geometry::parse(pocket.as_bytes()).map(|_| ())
    );
}

/// Mirrors `loop_geometry_test.zig:171  test "SenseNova loop: checkpoint YaRN settings pass CUDA geometry"`.
#[test]
fn sensenova_loop_checkpoint_yarn_settings_pass_cuda_geometry() {
    let original = config("sensenova_loop", SETTINGS);
    let context = original.replace(
        "\"max_position_embeddings\":262144",
        "\"max_position_embeddings\":524288",
    );
    let yarn = context.replace(
        "\"rope_type\":\"default\"",
        "\"rope_type\":\"yarn\",\"factor\":2.0,\"original_max_position_embeddings\":262144",
    );
    let g = geometry::parse(yarn.as_bytes()).expect("yarn");
    assert_eq!(524288, g.context);
    let Rope::Yarn(y) = g.rope else {
        panic!("yarn");
    };
    assert_eq!(2.0, y.factor);
}

fn engine_sizing(g: Geometry) -> EngineSizing {
    EngineSizing {
        g,
        kv8: false,
        scratch_rows: 0,
        taps: [0; 8],
        n_taps: 0,
        rollback_capable: false,
    }
}

/// Mirrors `loop_geometry_test.zig:183  test "SenseNova loop: taps require one execution of a physical layer"`.
#[test]
fn sensenova_loop_taps_require_one_execution_of_a_physical_layer() {
    let bytes = config("sensenova_loop", SETTINGS);
    let g = geometry::parse(bytes.as_bytes()).expect("geometry");
    let mut e = engine_sizing(g);
    e.set_taps(&[31]).expect("tap");
    assert_eq!(1, e.n_taps);
    assert_eq!(31, e.taps[0]);
    assert_eq!(Err(EngineTapError::LoopTapRepeated), e.set_taps(&[10]));
    assert_eq!(Err(EngineTapError::BadTap), e.set_taps(&[32]));
    e.g.whole = 32;
    assert_eq!(Err(EngineTapError::StageTaps), e.set_taps(&[31]));
}

/// Mirrors `loop_geometry_test.zig:198  test "SenseNova loop: a single-pass mHC tail exposes its exit for taps"`.
/// Adaptation: the `cuda_decide::explain` text check is a documented gap;
/// the tap validation and its refusal are exercised.
#[test]
fn sensenova_loop_a_single_pass_mhc_tail_exposes_its_exit_for_taps() {
    let bytes = config(
        "sensenova_loop",
        "\"loop_settings\":{\"start\":4,\"end\":28,\"eval_count\":2,\"counts\":[2]},\"mhc\":{\"start\":28,\"end\":32,\"streams\":2,\"iterations\":20,\"fixed_identity\":false},",
    );
    let g = geometry::parse(bytes.as_bytes()).expect("geometry");
    assert_eq!(56, g.schedule().expect("schedule").slice().len());
    let mut e = engine_sizing(g);
    e.set_taps(&[0, 31]).expect("exit taps");
    for interior in [28u32, 30] {
        assert_eq!(
            Err(EngineTapError::LoopTapInsideMhc),
            e.set_taps(&[1, interior])
        );
        assert_eq!(&[0, 31], &e.taps[..e.n_taps]);
    }
}

/// Mirrors `loop_geometry_test.zig:216  test "SenseNova MTP file discovery prefers the root and accepts the mtp directory"`.
#[test]
fn sensenova_mtp_file_discovery_prefers_the_root_and_accepts_the_mtp_directory() {
    let tmp = TempDir::new();
    let dir = tmp.0.to_str().expect("utf8");
    assert_eq!(
        Err(tensorfold_qwen35::cuda_mtp_weights::MtpError::NoLoopMtpFile),
        mtp_file::discover(tmp.0.as_path())
    );
    let child = tmp.0.join("mtp");
    std::fs::create_dir(&child).expect("mkdir");
    std::fs::write(child.join("model-00001-of-00001.safetensors"), "").expect("write");
    assert_eq!(
        mtp_file::Location::Child,
        mtp_file::discover(tmp.0.as_path()).expect("child")
    );
    assert_eq!(
        mtp_file::Location::Direct,
        mtp_file::discover(child.as_path()).expect("direct")
    );
    std::fs::write(tmp.0.join("mtp.safetensors"), "").expect("write root");
    assert_eq!(
        mtp_file::Location::Root,
        mtp_file::discover(std::path::Path::new(dir)).expect("root")
    );
}

/// Mirrors `loop_geometry_test.zig:235  test "SenseNova MTP norms shift BF16 and F32 with ties to even"`.
#[test]
fn sensenova_mtp_norms_shift_bf16_and_f32_with_ties_to_even() {
    let f = [0.0f32, 0.00390625, 0.01171875, -0.5];
    let fbytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shape = [4usize];
    let mut out = [0u16; 4];
    assert!(!mtp_file::raw_norm(DType::F32, &shape, 4, true).expect("raw"));
    mtp_file::shift(DType::F32, &fbytes, &mut out).expect("shift f32");
    assert_eq!([0x3f80, 0x3f80, 0x3f82, 0x3f00], out);
    let b = [0u16, 0x3b80, 0x3c40, 0xbf00];
    let bbytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(mtp_file::raw_norm(DType::BF16, &shape, 4, true).expect("raw"));
    assert!(!mtp_file::raw_norm(DType::BF16, &shape, 4, false).expect("raw"));
    mtp_file::shift(DType::BF16, &bbytes, &mut out).expect("shift bf16");
    assert_eq!([0x3f80, 0x3f80, 0x3f82, 0x3f00], out);
    assert_eq!(
        Err(tensorfold_qwen35::cuda_mtp_weights::MtpError::UnexpectedTensor),
        mtp_file::shift(DType::BF16, &bbytes, &mut out[..3])
    );
    assert_eq!(
        Err(tensorfold_qwen35::cuda_mtp_weights::MtpError::UnexpectedTensor),
        mtp_file::shift(DType::F16, &bbytes, &mut out)
    );
}

/// Mirrors `loop_geometry_test.zig:254  test "SenseNova MTP projection requires the BF16 matrix shape"`.
#[test]
fn sensenova_mtp_projection_requires_the_bf16_matrix_shape() {
    assert!(mtp_file::projection(DType::BF16, &[8, 16], 8, 16).is_ok());
    assert_eq!(
        Err(tensorfold_qwen35::cuda_mtp_weights::MtpError::UnexpectedTensor),
        mtp_file::projection(DType::BF16, &[8, 16], 16, 8)
    );
    assert_eq!(
        Err(tensorfold_qwen35::cuda_mtp_weights::MtpError::UnexpectedTensor),
        mtp_file::projection(DType::F32, &[8, 16], 8, 16)
    );
}

/// Mirrors `loop_geometry_test.zig:342  test "SenseNova loop: engine limits on mHC settings are refused"`.
#[test]
fn sensenova_loop_engine_limits_on_mhc_settings_are_refused() {
    let original = config("sensenova_loop", SETTINGS);
    for (from, to) in [
        ("\"streams\":2", "\"streams\":4"),
        ("\"fixed_identity\":false", "\"fixed_identity\":true"),
        ("\"iterations\":20", "\"iterations\":1001"),
        ("\"iterations\":20", "\"iterations\":20,\"pre_scale\":1e39"),
    ] {
        let changed = original.replace(from, to);
        assert_ne!(changed, original, "replacement missed: {from}");
        assert_eq!(
            Err(tensorfold_qwen35::Error::UnsupportedSenseNovaMhc),
            geometry::parse(changed.as_bytes()).map(|_| ()),
            "{to}"
        );
    }
}

/// Mirrors `loop_geometry_test.zig:361  test "SenseNova loop: any iteration count and pre_scale reach the loop configuration"`.
#[test]
fn sensenova_loop_any_iteration_count_and_pre_scale_reach_the_loop_configuration() {
    let original = config("sensenova_loop", SETTINGS);
    let cases = [
        ("1", "1.0", 1usize, 1.0f64),
        ("19", "0.5", 19, 0.5),
        ("1000", "2", 1000, 2.0),
    ];
    for (iterations, scale, want_iterations, want_scale) in cases {
        let text = format!("\"iterations\":{iterations},\"pre_scale\":{scale}");
        let changed = original.replace("\"iterations\":20", &text);
        let g = geometry::parse(changed.as_bytes()).expect("geometry");
        let m = g.loop_.expect("loop").mhc.expect("mhc");
        assert_eq!(want_iterations, m.iterations);
        assert_eq!(want_scale, m.pre_scale);
    }
}

/// Mirrors `loop_geometry_test.zig:379  test "SenseNova loop: use_gate false and unknown loop keys pass, use_gate true is refused"`.
#[test]
fn sensenova_loop_use_gate_false_and_unknown_loop_keys_pass_use_gate_true_is_refused() {
    let original = config("sensenova_loop", SETTINGS);
    for extra in [",\"use_gate\":false", ",\"unknown\":[1]"] {
        let text = format!("\"counts\":[2]{extra}");
        let changed = original.replace("\"counts\":[2]", &text);
        assert_ne!(changed, original);
        geometry::parse(changed.as_bytes()).expect("accepted");
    }
    let gated = original.replace("\"counts\":[2]", "\"counts\":[2],\"use_gate\":true");
    assert_eq!(
        Err(tensorfold_qwen35::Error::BadLoopConfig),
        geometry::parse(gated.as_bytes()).map(|_| ())
    );
}

/// Mirrors `loop_geometry_test.zig:394  test "SenseNova loop: a missing layer_types list falls back to the default pattern"`.
#[test]
fn sensenova_loop_a_missing_layer_types_list_falls_back_to_the_default_pattern() {
    let original = config("sensenova_loop", SETTINGS);
    let start = original.find("\"layer_types\":[").expect("start");
    let stop = original[start..]
        .find("],\"rope_parameters\"")
        .expect("stop")
        + start
        + 2;
    let without = format!("{}{}", &original[..start], &original[stop..]);
    let g = geometry::parse(without.as_bytes()).expect("default pattern");
    assert_eq!(24, g.physical_deltas());
    let short = original.replace(
        "\"linear_attention\",\"full_attention\"]",
        "\"full_attention\"]",
    );
    assert_eq!(
        Err(tensorfold_qwen35::Error::BadLayerTypes),
        geometry::parse(short.as_bytes()).map(|_| ())
    );
}

/// Mirrors `loop_geometry_test.zig:408  test "SenseNova loop: a loop schedule no longer implies SenseNova's arithmetic"`.
#[test]
fn sensenova_loop_a_loop_schedule_no_longer_implies_sensenova_arithmetic() {
    let sn_bytes = config("sensenova_loop", SETTINGS);
    let sn = geometry::parse(sn_bytes.as_bytes()).expect("sensenova");
    assert!(sn.loop_.is_some() && sn.arith == Arith::SenseNova);
    let plain_bytes = config("qwen3_5", "");
    let plain = geometry::parse(plain_bytes.as_bytes()).expect("plain");
    assert!(plain.loop_.is_none() && plain.arith != Arith::SenseNova);
    // A loop schedule on a plain Qwen keeps Qwen's weights: no FP32 dt_bias, no mHC router bytes.
    let mut scheduled = plain;
    scheduled.loop_ = Some(loop_config::Config {
        start: 4,
        end: 28,
        count: 2,
        mhc: None,
    });
    assert!(scheduled.arith != Arith::SenseNova);
    assert_eq!(
        tensorfold_qwen35::cuda_weights::total(&plain),
        tensorfold_qwen35::cuda_weights::total(&scheduled)
    );
    // SenseNova's FP32 dt_bias is sized as before (the 256-byte alignment
    // hides it at 32 value heads: widen both).
    let mut wide = sn;
    wide.v_heads = 256;
    let mut as_qwen = wide;
    as_qwen.arith = Arith::Qwen;
    assert!(
        tensorfold_qwen35::cuda_weights::total(&wide)
            > tensorfold_qwen35::cuda_weights::total(&as_qwen)
    );
    assert_eq!(cuda_sm110::Geometry::default().arith, Arith::Qwen);
}

/// Port-added: `with_loops` refuses a plain geometry with `BadLoops`.
#[test]
fn port_added_with_loops_refuses_a_plain_geometry() {
    let bytes = config("qwen3_5", "");
    let g = geometry::parse(bytes.as_bytes()).expect("geometry");
    assert_eq!(
        Err(tensorfold_qwen35::Error::BadLoops),
        g.with_loops(2).map(|_| ())
    );
    let sink = config("sensenova_loop", SETTINGS);
    let l = geometry::parse(sink.as_bytes()).expect("loop");
    assert_eq!(
        Err(tensorfold_qwen35::Error::BadLoops),
        l.with_loops(0).map(|_| ())
    );
    assert_eq!(
        Err(tensorfold_qwen35::Error::BadLoops),
        l.with_loops(5).map(|_| ())
    );
}

/// Mirrors `loop_geometry_test.zig:127  test "SenseNova loop: FP32 routers
/// check shape and dtype before upload"`.
#[test]
fn sensenova_loop_fp32_routers_check_shape_and_dtype_before_upload() {
    struct MockArena {
        at: u64,
        copies: usize,
    }
    impl loop_weights::RouterArena for MockArena {
        fn hidden(&self) -> usize {
            8
        }
        fn alloc(&mut self, bytes: usize) -> Result<u64, tensorfold_qwen35::Error> {
            let at = self.at;
            self.at += bytes as u64;
            Ok(at)
        }
        fn upload(&mut self, _at: u64, _bytes: &[u8]) -> Result<(), tensorfold_qwen35::Error> {
            self.copies += 1;
            Ok(())
        }
    }

    let tmp = TempDir::new();
    let weight = [0u64; 64];
    let bias = [0u64; 4];
    let wbytes: Vec<u8> = weight.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bbytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
    let entries = [
        Entry {
            name: "model.language_model.layers.4.mhc_attn.weight",
            dtype: "F32",
            shape: &[8, 16],
            bytes: &wbytes,
        },
        Entry {
            name: "model.language_model.layers.4.mhc_attn.bias",
            dtype: "F32",
            shape: &[8],
            bytes: &bbytes,
        },
        Entry {
            name: "model.language_model.layers.4.mhc_ffn.weight",
            dtype: "F32",
            shape: &[8, 16],
            bytes: &wbytes,
        },
        Entry {
            name: "model.language_model.layers.4.mhc_ffn.bias",
            dtype: "F32",
            shape: &[8],
            bytes: &bbytes,
        },
    ];
    let path = tmp.0.join("model.safetensors");
    checkpoint_fixture::write(&path, &entries).expect("write safetensors");
    let ck = Table::open(
        &[path.to_str().expect("utf8").to_owned()],
        "",
        aggregate::Config::Bf16(()),
    )
    .expect("table");
    let mut e = MockArena { at: 0, copies: 0 };
    let result =
        loop_weights::load(&mut e, &ck, "model.language_model.layers.4.").expect("routers");
    assert_eq!(4, e.copies);
    assert_eq!(0, result.attn_weight);
    assert_eq!(512, result.attn_bias);
    assert_eq!(544, result.ffn_weight);
    assert_eq!(1056, result.ffn_bias);
    let weight = ck
        .get("model.language_model.layers.4.mhc_attn.weight")
        .expect("weight");
    assert!(!weight.is(DType::BF16, &[8, 16]));
    assert!(!weight.is(DType::F32, &[8, 18]));
}

/// Mirrors `loop_geometry_test.zig:276  test "SenseNova loop: mHC scratch is
/// persistent and counted by capacity"`. Labelled adaptation: the pure host
/// `scratch_plan` carries the offsets and total instead of a device engine's
/// `scratch(rows, mode)` carve.
#[test]
fn sensenova_loop_mhc_scratch_is_persistent_and_counted_by_capacity() {
    let bytes = config("sensenova_loop", SETTINGS);
    let g = geometry::parse(bytes.as_bytes()).expect("geometry");
    let rows = 17usize;
    let with_mhc = cuda_scratch::scratch_plan(&g, rows).expect("mhc scratch");
    let streams = g.loop_.as_ref().and_then(|c| c.mhc).expect("mhc").streams as usize;
    let post = with_mhc.mhc_post;
    let mix = with_mhc.mhc_mix;
    assert!(post >= with_mhc.mhc_streams + rows * 2 * g.hidden * 2);
    assert!(mix >= post + rows * 2 * 4);
    assert!(with_mhc.total >= mix + rows * 4 * 4);
    let mut plain = g;
    plain.loop_ = None;
    let without = cuda_scratch::scratch_plan(&plain, rows).expect("plain scratch");
    let round_up = |v: usize| (v + 255) & !255;
    assert_eq!(
        round_up(rows * 2 * g.hidden * 2) + round_up(rows * 2 * 4) + round_up(rows * 4 * 4),
        with_mhc.total - without.total
    );
    // The mHC region precedes the shared mixer carve and its size depends on
    // the stream count only through the fixed two-stream layout.
    assert_eq!(2, streams);
}
