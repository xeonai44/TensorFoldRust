//! Remaining host walks of upstream `load_admission_test.zig` over the
//! FlashNext metadata-only admission gates: shape, width, refusal naming,
//! `IncompleteFlashAffine`, `openRefusal` and the human problem mapping.
//!
//! The fixtures live under `crates/flashnext/fixtures/`, byte-identical to
//! upstream's `families/flashnext/fixtures/`.

#![cfg(target_os = "macos")]
use tensorfold_flashnext::config;
use tensorfold_flashnext::index;
use tensorfold_flashnext::load_admission::{self, HostRefusal};

const CHECKED_CONFIG: &str = include_str!("../fixtures/config.json");
const CHECKED_INDEX: &str = include_str!("../fixtures/index.json");
const Q35_CONFIG: &str = include_str!("../fixtures/qwen4_35b_8bit_config.json");
const Q35_INDEX: &str = include_str!("../fixtures/qwen4_35b_8bit_index.json");
const Q35_4BIT_CONFIG: &str = include_str!("../fixtures/qwen4_35b_4bit_config.json");
const Q35_4BIT_INDEX: &str = include_str!("../fixtures/qwen4_35b_4bit_index.json");

fn write_fixture(dir: &std::path::Path, config: &str, index: &str) {
    std::fs::write(dir.join("config.json"), config).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
}

fn with_fixture<T>(
    tag: &str,
    config: &str,
    index: &str,
    run: impl FnOnce(&std::path::Path) -> T,
) -> T {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("flash-adm-gate-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_fixture(&dir, config, index);
    let out = run(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    out
}

fn overridden(path: &str, value: &str) -> String {
    let declaration = format!("\"mode\": \"affine\", \"{path}\": {value}");
    CHECKED_CONFIG.replace("\"mode\": \"affine\"", &declaration)
}

fn is_affine_kernel(e: &load_admission::Error) -> bool {
    matches!(
        e,
        load_admission::Error::Config(config::Error::Affine(
            tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel
        )) | load_admission::Error::Index(index::IndexError::Config(config::Error::Affine(
            tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel
        )))
    )
}

fn is_missing_tensor(e: &load_admission::Error) -> bool {
    matches!(
        e,
        load_admission::Error::Index(index::IndexError::Config(config::Error::MissingFlashTensor))
    )
}

fn is_incomplete_affine(e: &load_admission::Error) -> bool {
    matches!(
        e,
        load_admission::Error::Index(index::IndexError::Config(
            config::Error::IncompleteFlashAffine
        ))
    )
}

fn is_shape_refusal(e: &load_admission::Error) -> bool {
    matches!(e, load_admission::Error::Shape(_))
}

/// Upstream: "a module the device kernels cannot read is refused under its
/// checkpoint tensor name, whatever its key's prefix".
#[test]
fn a_module_the_device_kernels_cannot_read_is_refused_under_its_checkpoint_tensor_name() {
    let bytes = overridden(
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight",
        "{\"bits\":8,\"group_size\":64}",
    );
    with_fixture("tensor-name", &bytes, CHECKED_INDEX, |dir| {
        let mut refusal = index::Refusal::default();
        let err = load_admission::inspect_with(dir.to_str().unwrap(), &mut refusal).unwrap_err();
        assert!(is_affine_kernel(&err), "{err:?}");
        assert_eq!(
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_3",
            refusal.name()
        );
        assert_eq!(8, refusal.width.unwrap().bits);
        assert_eq!(64, refusal.width.unwrap().group);
    });
}

/// Upstream: "an index keeping the MTP head at top-level mtp (oMLX) is
/// admitted as one keeping it under language_model".
#[test]
fn a_top_level_mtp_head_is_admitted_and_a_missing_head_tensor_refuses() {
    let index = CHECKED_INDEX.replace("\"language_model.mtp.", "\"mtp.");
    assert!(index.contains("\"mtp.fc_embedding.weight\""));
    with_fixture("omlx-mtp", CHECKED_CONFIG, &index, |dir| {
        load_admission::check(dir.to_str().unwrap()).unwrap();
    });
    let missing = index.replace("\"mtp.fc_hidden.weight\"", "\"mtp.fc_hidden.other\"");
    with_fixture("omlx-mtp-missing", CHECKED_CONFIG, &missing, |dir| {
        let err = load_admission::check(dir.to_str().unwrap()).unwrap_err();
        assert!(is_missing_tensor(&err), "{err:?}");
    });
}

/// Upstream: "the width and layout refusals past admission map to text a
/// user can act on".
#[test]
fn the_width_and_layout_refusals_past_admission_map_to_text_a_user_can_act_on() {
    use tensorfold_flashnext::{affine, engine_widths, pack, pack_lane};
    for err in [
        load_admission::problem_for(&affine::MetadataError::InvalidAffineShape),
        load_admission::problem_for(&engine_widths::Error::ExpertGateUpWidths),
        load_admission::problem_for(&engine_widths::Error::NgramTableWidths),
        load_admission::problem_for(&pack_lane::PackError::LaneRowsNotFours),
        load_admission::problem_for(&pack_lane::RunError::TooManyLaneMembers),
    ] {
        assert_eq!(Some(load_admission::STORED_PROBLEM), err);
    }
    assert_eq!(
        Some(load_admission::SPEED_UP_PROBLEM),
        load_admission::problem_for(&HostRefusal::SpeedUpNeeds6Bit32)
    );
    // the speed-up gate itself: uniform formats pair, mixed-width ones refuse
    assert_eq!(Ok(()), load_admission::check_speed_up(true, true));
    assert_eq!(Ok(()), load_admission::check_speed_up(false, false));
    assert_eq!(
        Err(HostRefusal::SpeedUpNeeds6Bit32),
        load_admission::check_speed_up(false, true)
    );
    assert_eq!(
        Some(load_admission::SCALE_PROBLEM),
        load_admission::problem_for(&pack::Error::NgramTableScale)
    );
    // config/index width errors share the runtime-format sentence
    assert_eq!(
        Some(load_admission::PROBLEM),
        load_admission::problem_for(&config::Error::UnsupportedAffineMode)
    );
    assert_eq!(
        Some(load_admission::PROBLEM),
        load_admission::problem_for(&config::Error::UnsupportedQuantization)
    );
    // unmapped errors stay silent
    assert_eq!(
        None,
        load_admission::problem_for(&config::Error::InvalidFlashConfig)
    );
    assert_eq!(
        None,
        load_admission::problem_for(&affine::MetadataError::PackedCodeOutOfBounds)
    );
}

/// Upstream: "inspect and check admit the pinned 4-bit 35B metadata as
/// text-only and refuse malformed variants".
#[test]
fn inspect_and_check_admit_the_pinned_4bit_35b_metadata_and_refuse_malformed_variants() {
    let admitted = with_fixture("q35-4bit", Q35_4BIT_CONFIG, Q35_4BIT_INDEX, |dir| {
        let path = dir.to_str().unwrap();
        let mut refusal = index::Refusal::default();
        let admitted = load_admission::inspect_with(path, &mut refusal).unwrap();
        assert_eq!(
            tensorfold_flashnext::shape::Id::Qwen4_35b,
            admitted.shape.id
        );
        assert!(!admitted.has_mtp);
        let checked = load_admission::check_admitted(path).unwrap();
        assert_eq!(admitted.shape.id, checked.shape.id);
        assert_eq!(admitted.has_mtp, checked.has_mtp);
        assert_eq!(admitted.bare_text, checked.bare_text);
        assert_eq!(
            None,
            load_admission::open_refusal(&admitted, false, false, false, None, None)
        );
        assert!(load_admission::open_refusal(&admitted, true, false, false, None, None).is_some());
        assert!(load_admission::open_refusal(&admitted, false, true, false, None, None).is_some());
        assert!(load_admission::open_refusal(&admitted, false, false, true, None, None).is_some());
        assert!(
            load_admission::open_refusal(&admitted, false, false, false, Some(2), None).is_some()
        );
        assert!(
            load_admission::open_refusal(&admitted, false, false, false, None, Some(0.5)).is_some()
        );
        assert!(!dir.join("model-00001-of-00007.safetensors").exists());
        assert!(!dir.join("zig-pack").exists());
        admitted
    });
    assert_eq!(
        tensorfold_flashnext::shape::Id::Qwen4_35b,
        admitted.shape.id
    );

    // Missing n-gram table, partial PLE constants, partial block_inject_weight refuse.
    let missing_head = Q35_4BIT_INDEX.replace(
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.15.weight\"",
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.other\"",
    );
    let partial_ple = Q35_4BIT_INDEX.replace(
        "\"weight_map\": {",
        "\"weight_map\": {\"model.layers.1.ple.ple_embedding.layer_multipliers\": \"model-00001-of-00007.safetensors\",",
    );
    let partial_inject = Q35_4BIT_INDEX.replace(
        "\"weight_map\": {",
        "\"weight_map\": {\"model.layers.0.attn_hyper_connection.block_inject_weight.scales\": \"model-00001-of-00007.safetensors\",",
    );
    for (tag, bad) in [
        ("q35-missing-head", missing_head),
        ("q35-partial-ple", partial_ple),
        ("q35-partial-inject", partial_inject),
    ] {
        with_fixture(tag, Q35_4BIT_CONFIG, &bad, |dir| {
            let err = load_admission::check(dir.to_str().unwrap()).unwrap_err();
            assert!(is_missing_tensor(&err), "{tag}: {err:?}");
        });
    }
    let no_scales = Q35_4BIT_INDEX.replace(
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.scales\"",
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.other_s\"",
    );
    let unquant_ple = no_scales.replace(
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.biases\"",
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.other_b\"",
    );
    with_fixture("q35-unquant-ple", Q35_4BIT_CONFIG, &unquant_ple, |dir| {
        let err = load_admission::check(dir.to_str().unwrap()).unwrap_err();
        assert!(is_incomplete_affine(&err), "{err:?}");
    });
}

/// Upstream: "inspect admits the pinned 35B metadata as text-only without
/// touching any shard or pack directory".
#[test]
fn inspect_admits_the_pinned_35b_metadata_as_text_only() {
    with_fixture("q35-8bit-inspect", Q35_CONFIG, Q35_INDEX, |dir| {
        let admitted = load_admission::inspect(dir.to_str().unwrap()).unwrap();
        assert_eq!(
            tensorfold_flashnext::shape::Id::Qwen4_35b,
            admitted.shape.id
        );
        assert!(!admitted.has_mtp);
        assert!(!dir.join("model-00001-of-00012.safetensors").exists());
        assert!(!dir.join("zig-pack").exists());
    });
}

/// Upstream: "inspect reports the 125B fixture with its MTP head".
#[test]
fn inspect_reports_the_125b_fixture_with_its_mtp_head() {
    with_fixture("125b-inspect", CHECKED_CONFIG, CHECKED_INDEX, |dir| {
        let admitted = load_admission::inspect(dir.to_str().unwrap()).unwrap();
        assert_eq!(
            tensorfold_flashnext::shape::Id::Flashnext125b,
            admitted.shape.id
        );
        assert!(admitted.has_mtp);
    });
}

/// Upstream: "check admits the pinned 35B metadata as text-only without
/// touching any shard or pack directory".
#[test]
fn check_admits_the_pinned_35b_metadata_as_text_only() {
    with_fixture("q35-8bit-check", Q35_CONFIG, Q35_INDEX, |dir| {
        let admitted = load_admission::check_admitted(dir.to_str().unwrap()).unwrap();
        assert_eq!(
            tensorfold_flashnext::shape::Id::Qwen4_35b,
            admitted.shape.id
        );
        assert!(!admitted.has_mtp);
        load_admission::check(dir.to_str().unwrap()).unwrap();
        assert!(!dir.join("model-00001-of-00012.safetensors").exists());
        assert!(!dir.join("zig-pack").exists());
    });
}

/// Upstream: "openRefusal rejects unsupported 35B modes and missing MTP
/// options before load".
#[test]
fn open_refusal_rejects_unsupported_35b_modes_and_missing_mtp_options() {
    let q35 = |has_mtp| load_admission::Admitted {
        shape: tensorfold_flashnext::shape::QWEN4_35B,
        has_mtp,
        bare_text: false,
        widths: Default::default(),
    };
    let s35 = q35(false);
    assert_eq!(
        None,
        load_admission::open_refusal(&s35, false, false, false, None, None)
    );
    assert_eq!(
        None,
        load_admission::open_refusal(&s35, false, false, false, Some(0), None)
    );
    assert!(load_admission::open_refusal(&s35, true, false, false, None, None).is_some());
    assert!(load_admission::open_refusal(&s35, false, true, false, None, None).is_some());
    assert!(load_admission::open_refusal(&s35, false, false, true, None, None).is_some());
    assert!(load_admission::open_refusal(&s35, false, false, false, Some(2), None).is_some());
    assert!(load_admission::open_refusal(&s35, false, false, false, None, Some(0.5)).is_some());
    let s125 = load_admission::Admitted {
        shape: tensorfold_flashnext::shape::FLASHNEXT_125B,
        has_mtp: true,
        bare_text: false,
        widths: Default::default(),
    };
    assert_eq!(
        None,
        load_admission::open_refusal(&s125, true, true, true, Some(2), Some(0.5))
    );
    // a 125B without its MTP head still refuses draft options
    let no_mtp = load_admission::Admitted {
        shape: tensorfold_flashnext::shape::FLASHNEXT_125B,
        has_mtp: false,
        bare_text: false,
        widths: Default::default(),
    };
    assert!(load_admission::open_refusal(&no_mtp, false, false, false, Some(1), None).is_some());
    assert!(load_admission::open_refusal(&no_mtp, true, true, true, None, Some(0.9)).is_some());
}

/// Upstream: "a 35B index with a partial MTP head is refused for the
/// missing tensors".
#[test]
fn a_35b_index_with_a_partial_mtp_head_is_refused_for_the_missing_tensors() {
    let partial = Q35_INDEX.replace(
        "\"weight_map\": {",
        "\"weight_map\": {\"language_model.mtp.fc_embedding.weight\": \"model-00001-of-00012.safetensors\",",
    );
    assert!(partial.len() > Q35_INDEX.len());
    with_fixture("q35-partial-mtp", Q35_CONFIG, &partial, |dir| {
        let mut refusal = index::Refusal::default();
        let err = load_admission::inspect_with(dir.to_str().unwrap(), &mut refusal).unwrap_err();
        assert!(is_missing_tensor(&err), "{err:?}");
    });
}

/// The 125B text config declared with 40 layers, its `layer_types` cut by
/// two 3-linear/1-full groups.
fn forty_layers() -> String {
    let group = "            \"linear_attention\",\n            \"linear_attention\",\n            \"linear_attention\",\n            \"full_attention\"";
    let tail = format!(",\n{group},\n{group}\n        ],\n        \"linear_conv_kernel_dim\"");
    let kept = CHECKED_CONFIG.replace(&tail, "\n        ],\n        \"linear_conv_kernel_dim\"");
    assert!(kept.len() < CHECKED_CONFIG.len());
    kept.replace("\"num_hidden_layers\": 48", "\"num_hidden_layers\": 40")
}

fn expect_shape_refused(config_bytes: &str, index_bytes: &str) {
    with_fixture("shape-refused", config_bytes, index_bytes, |dir| {
        let path = dir.to_str().unwrap();
        let mut refusal = index::Refusal::default();
        let err = load_admission::inspect_with(path, &mut refusal).unwrap_err();
        assert!(is_shape_refusal(&err), "inspect: {err:?}");
        let err = load_admission::check(path).unwrap_err();
        assert!(is_shape_refusal(&err), "check: {err:?}");
    });
}

/// Upstream: "a 125B config declared with 40 layers is refused by both
/// inspect and check".
#[test]
fn a_125b_config_declared_with_40_layers_is_refused_by_inspect_and_check() {
    expect_shape_refused(&forty_layers(), CHECKED_INDEX);
}

/// Upstream: "configs mixing the 125B and 35B geometry are refused by both
/// inspect and check".
#[test]
fn configs_mixing_the_125b_and_35b_geometry_are_refused_by_both() {
    let ple_35b = "\"ple_layer_ids\": [\n            2\n        ]";
    for (base, index_bytes, from, to) in [
        (
            CHECKED_CONFIG,
            CHECKED_INDEX,
            "\"hidden_size\": 2560",
            "\"hidden_size\": 2048",
        ),
        (
            CHECKED_CONFIG,
            CHECKED_INDEX,
            "\"num_experts\": 512",
            "\"num_experts\": 256",
        ),
        (
            Q35_CONFIG,
            Q35_INDEX,
            "\"num_attention_heads\": 16",
            "\"num_attention_heads\": 24",
        ),
        (
            Q35_CONFIG,
            Q35_INDEX,
            "\"linear_num_value_heads\": 32",
            "\"linear_num_value_heads\": 48",
        ),
        (Q35_CONFIG, Q35_INDEX, ple_35b, "\"ple_layer_ids\": [3]"),
    ] {
        assert!(base.contains(from), "fixture has {from}");
        let bytes = base.replace(from, to);
        expect_shape_refused(&bytes, index_bytes);
    }
}

/// Upstream: "the shape refusals map to text a user can act on".
#[test]
fn the_shape_refusals_map_to_text_a_user_can_act_on() {
    assert_eq!(
        Some(load_admission::SHAPE_PROBLEM),
        load_admission::problem_for(&tensorfold_flashnext::shape::UnsupportedFlashShape)
    );
    assert_eq!(
        Some(load_admission::RUNTIME_SHAPE_PROBLEM),
        load_admission::problem_for(&HostRefusal::UnsupportedFlashShapeRuntime)
    );
}

/// Upstream: "normal and dump load paths admit before any engine device or
/// pack work and render the human refusal".
#[test]
fn normal_and_dump_load_paths_admit_before_device_or_pack_work_and_render_the_human_refusal() {
    let engine = include_str!("../../../../zig/src/families/flashnext/engine.zig");
    assert!(engine.contains("pub const loadWith = @import(\"engine_load.zig\").loadWith;"));
    assert!(
        engine.contains("pub const loadConfigured = @import(\"engine_load.zig\").loadConfigured;")
    );
    let source = include_str!("../../../../zig/src/families/flashnext/engine_load.zig");
    let wrapper = entry_body(source, "pub fn loadWith(").unwrap();
    assert!(
        wrapper.starts_with("return loadConfigured(gpa, io, model_dir, dump_dir, speed_up, .{});")
    );
    assert!(admission_first(source));
    let native = include_str!("../../../../zig/src/native/metal.zig");
    let open = native.find("fn openFlashNext(").unwrap();
    assert!(
        native[open..]
            .find("tf.flashnext_engine.quantizationProblem(e)")
            .is_some()
    );
    let problem = load_admission::problem_for(&config::Error::Affine(
        tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel,
    ))
    .unwrap();
    assert!(problem.contains("2- to 8-bit weights in groups of 32, 64 or 128"));
    assert_eq!(
        None,
        load_admission::problem_for(&config::Error::InvalidFlashConfig)
    );
}

/// Upstream: "the Flash Next open path validates the environment before any
/// engine device or pack work".
#[test]
fn the_flash_next_open_path_validates_the_environment_before_device_or_pack_work() {
    let source = include_str!("../../../../zig/src/families/flashnext/cuda_lanes_load.zig");
    let body = entry_body(source, "pub fn open(").unwrap();
    assert!(body.starts_with("try @import(\"env_validate.zig\").startup();"));
}

fn entry_body<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let entry = source.find(name)?;
    let brace = source[entry..].find('{')? + entry;
    Some(source[brace + 1..].trim_start_matches([' ', '\t', '\r', '\n']))
}

fn admission_first(source: &str) -> bool {
    let mut body = match entry_body(source, "pub fn loadConfigured(") {
        Some(body) => body,
        None => return false,
    };
    const STARTUP: &str = "try @import(\"env_validate.zig\").startup();";
    if !body.starts_with(STARTUP) {
        return false;
    }
    body = body[STARTUP.len()..].trim_start_matches([' ', '\t', '\r', '\n']);
    const ADMITTED: &str = "const admitted = try load_admission.checkAdmitted(gpa, io, model_dir);";
    if !body.starts_with(ADMITTED) {
        return false;
    }
    body = body[ADMITTED.len()..].trim_start_matches([' ', '\t', '\r', '\n']);
    const FSR: &str = "try load_admission.checkFsr(admitted, window);";
    if !body.starts_with(FSR) {
        return false;
    }
    body = body[FSR.len()..].trim_start_matches([' ', '\t', '\r', '\n']);
    const PAIRED: &str =
        "const paired = speed_up != null or platform.c.getenv(\"TF_FLASHNEXT_TP\") != null;";
    if !body.starts_with(PAIRED) {
        return false;
    }
    body = body[PAIRED.len()..].trim_start_matches([' ', '\t', '\r', '\n']);
    body.starts_with("try fz.window_config.validateForShape(admitted.shape, window, paired);")
}

/// Upstream's bare-text FSR refusals through `window_config::Settings` and
/// the `problemFor` sentences (the existing Qwen4 walk covers `FsrOptions`
/// itself).
#[test]
fn bare_text_fsr_settings_and_host_refusal_sentences_map() {
    use tensorfold_flashnext::{fsr_layout, load_memory, window_config};
    let admitted = with_fixture("fsr-settings", Q35_4BIT_CONFIG, Q35_4BIT_INDEX, |dir| {
        load_admission::check_admitted(dir.to_str().unwrap()).unwrap()
    });
    assert!(admitted.bare_text);
    let settings = |ple_on_ssd, ssd_experts, fsr_trace| window_config::Settings {
        ple_on_ssd,
        ssd_experts,
        fsr_trace,
        ..window_config::Settings::default()
    };
    load_admission::check_fsr_settings(&admitted, &settings(false, None, None)).unwrap();
    for (s, name) in [
        (settings(true, None, None), "--ple-on-ssd"),
        (settings(false, Some(8 << 30), None), "--ssd-experts"),
        (
            settings(false, None, Some("route.jsonl")),
            "--fsr-route-trace",
        ),
    ] {
        let err = load_admission::check_fsr_settings(&admitted, &s).unwrap_err();
        let problem = load_admission::problem_for(&err).unwrap();
        assert_eq!(err.to_string(), problem);
        assert!(problem.contains(name), "{problem}");
        assert!(problem.contains("bare text tensor layout"), "{problem}");
    }
    assert_eq!(
        Some(
            "FSR SSD residency requires one Metal device; --speed-up and TF_FLASHNEXT_TP are unsupported"
        ),
        load_admission::problem_for(&window_config::WindowError::FsrNeedsSingleMetalDevice)
    );
    assert_eq!(
        Some("--ssd-experts must hold a complete layer union; raise its GiB budget"),
        load_admission::problem_for(&fsr_layout::Error::ExpertPoolTooSmall)
    );
    assert_eq!(
        Some("--ssd-experts must hold a complete layer union; raise its GiB budget"),
        load_admission::problem_for(&HostRefusal::ActiveUnionExceedsPool)
    );
    assert_eq!(
        Some("FSR requires F_NOCACHE; the checkpoint could not enable page-cache-bypassing reads"),
        load_admission::problem_for(&HostRefusal::CacheBypassFailed)
    );
    assert_eq!(
        Some(load_memory::OPTIONS),
        load_admission::problem_for(&load_memory::Error::FlashNextMemoryShortfall)
    );
}
