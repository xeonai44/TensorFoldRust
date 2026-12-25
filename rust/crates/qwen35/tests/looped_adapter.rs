//! The looped Qwen3.8-27B adapter's sidecar, tensors and base-config checks.
//! Mirrors `zig/src/families/qwen3_5/looped_adapter_test.zig` (500 lines, 22
//! tests).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;
use tensorfold_qwen35::looped_adapter::{self as adapter, AdapterHeader, TensorView};
use tensorfold_qwen35::looped_config::{self as config, Adapter};
use tensorfold_qwen35::looped_dims::{self, Dims};

const SIDECAR: &str = concat!(
    "{\"version\":2,\"loop_config\":{\"core_start\":24,\"core_end\":40,\"num_passes\":4,",
    "\"mode\":\"gated_workspace\",\n \"mixer_rank\":128,\"entry_rank\":128,\"lora_rank\":16,",
    "\"lora_alpha\":32.0,\"lora_targets\":\"routing_and_out\",\n \"coda_lora_rank\":16,",
    "\"coda_lora_layers\":12,\"per_pass_conditioning\":true,\"fp32_lora_eval\":false,\n ",
    "\"enable_dflash_bridges\":false,\"deep_supervision\":true,\"grad_checkpoint\":true,",
    "\"max_passes\":8},\n \"step\":200,\"T_max\":4}"
);

// Qwen/Qwen3.8-27B config.json at 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 (Apache-2.0), byte for byte.
const BASE_CONFIG: &[u8] = include_bytes!("fixtures/looped_base_config.json");
const BASE_CONFIG_SHA256: &str = "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab";

fn parse(text: &str) -> serde_json::Value {
    serde_json::from_str(text).expect("json")
}

thread_local! {
    static LOGGED: RefCell<String> = const { RefCell::new(String::new()) };
}

fn capture(msg: &str) {
    LOGGED.with(|l| *l.borrow_mut() = msg.to_string());
}

fn logged() -> String {
    LOGGED.with(|l| l.borrow().clone())
}

static REPORT_LOCK: Mutex<()> = Mutex::new(());

/// Run `f` with the config reporter captured; returns `f`'s value and the last message.
fn with_logged<T>(f: impl FnOnce() -> T) -> (T, String) {
    let _guard = REPORT_LOCK.lock().expect("report lock");
    let sink = config::set_report(capture);
    LOGGED.with(|l| l.borrow_mut().clear());
    let out = f();
    let msg = logged();
    config::set_report(sink);
    (out, msg)
}

fn expect_refusal(want: config::Error, from: &str, to: &str, says: &str) {
    let text = SIDECAR.replace(from, to);
    assert_ne!(text, SIDECAR);
    let value = parse(&text);
    let (result, msg) = with_logged(|| config::parse_adapter(&value));
    assert_eq!(result, Err(want));
    assert_eq!(msg, says);
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = tensorfold_core::runtime_sha256::Hash::init(
        tensorfold_core::runtime_sha256::Backend::Software,
    );
    hash.update(bytes);
    hash.final_result().iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    dtype: &'static str,
    rank: usize,
    shape: [usize; 5],
}

struct Fake {
    map: HashMap<String, Entry>,
}

impl Fake {
    fn new() -> Fake {
        Fake {
            map: HashMap::new(),
        }
    }

    fn peek(&self, name: &str) -> Option<Entry> {
        self.map.get(name).copied()
    }

    fn visit(&mut self, name: &str, shape: &[usize]) {
        let mut e = Entry {
            dtype: "f32",
            rank: shape.len(),
            shape: [1; 5],
        };
        e.shape[..shape.len()].copy_from_slice(shape);
        self.map.insert(name.to_string(), e);
    }
}

impl AdapterHeader for Fake {
    fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let e = self.map.get(name)?;
        Some(TensorView {
            dtype: e.dtype,
            shape: &e.shape[..e.rank],
        })
    }

    fn count(&self) -> usize {
        self.map.len()
    }
}

fn dims_of(text: &str) -> Result<Dims, looped_dims::Error> {
    looped_dims::from_config(&parse(text))
}

fn base() -> Dims {
    pinned_base();
    dims_of(std::str::from_utf8(BASE_CONFIG).unwrap()).expect("the base config")
}

fn pinned_base() {
    assert_eq!(BASE_CONFIG_SHA256, sha256_hex(BASE_CONFIG));
}

/// The real base with exactly one field changed; `from` must occur once, so
/// no other field moves.
fn vary(from: &str, to: &str) -> String {
    pinned_base();
    let text = std::str::from_utf8(BASE_CONFIG).unwrap();
    assert_eq!(1, text.matches(from).count());
    text.replace(from, to)
}

fn published() -> Adapter {
    config::parse_adapter(&parse(SIDECAR)).expect("the published sidecar")
}

/// Upstream: `looped_adapter_test.zig:47`.
#[test]
fn looped_adapter_config_the_published_checkpoints_settings() {
    let a = published();
    assert_eq!(16, a.core_len());
    assert_eq!(128, a.mixer_rank);
    assert_eq!(2.0f32, a.lora_scale());
    for (want, n) in [64usize, 80, 96, 112].into_iter().zip(1usize..) {
        assert_eq!(want, a.logical_layers(n));
    }
}

/// Upstream: `looped_adapter_test.zig:58`.
#[test]
fn looped_adapter_config_loop_count_is_checked_against_the_checkpoint() {
    let a = published();
    for n in 1..5 {
        assert_eq!(Ok(n), config::passes(a, n));
    }
    for bad in [0usize, 5] {
        let (result, _msg) = with_logged(|| config::passes(a, bad));
        assert_eq!(result, Err(config::Error::BadLoopCount));
        if bad == 5 {
            assert_eq!(
                logged(),
                "the loop count is 5; this checkpoint runs 1 to 4"
            );
        }
    }
}

/// Upstream: `looped_adapter_test.zig:71`.
#[test]
fn looped_adapter_config_layouts_and_modes_this_slice_does_not_run_are_refused() {
    use config::Error::{BadAdapterConfig as B, UnsupportedAdapterLayout as L, UnsupportedAdapterMode as M};
    expect_refusal(L, "\"version\":2", "\"version\":1", "version is 1; this engine runs 2");
    expect_refusal(M, "gated_workspace", "plain_workspace", "loop_config.mode is \"plain_workspace\"; this engine runs \"gated_workspace\"");
    expect_refusal(M, "routing_and_out", "all_linear", "loop_config.lora_targets is \"all_linear\"; this engine runs \"routing_and_out\"");
    expect_refusal(M, "\"per_pass_conditioning\":true", "\"per_pass_conditioning\":false", "loop_config.per_pass_conditioning is false; this engine runs true");
    expect_refusal(M, "\"fp32_lora_eval\":false", "\"fp32_lora_eval\":true", "loop_config.fp32_lora_eval is true; this engine runs false");
    expect_refusal(M, "\"enable_dflash_bridges\":false", "\"enable_dflash_bridges\":true", "loop_config.enable_dflash_bridges is true; this engine runs false");
    expect_refusal(L, "\"core_start\":24", "\"core_start\":20", "loop_config.core_start is 20; this engine runs 24");
    expect_refusal(L, "\"core_end\":40", "\"core_end\":36", "loop_config.core_end is 36; this engine runs 40");
    expect_refusal(L, "\"coda_lora_layers\":12", "\"coda_lora_layers\":25", "loop_config.coda_lora_layers is 25; this engine runs at most 24");
    expect_refusal(L, "\"T_max\":4", "\"T_max\":5", "T_max is 5; this engine runs 1 to 4");
    expect_refusal(L, "\"T_max\":4", "\"T_max\":0", "T_max is 0; this engine runs 1 to 4");
    expect_refusal(B, "\"lora_rank\":16", "\"lora_rank\":0", "loop_config.lora_rank is 0; it must be at least 1");
    expect_refusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":-1.0", "loop_config.lora_alpha is -1; it must be above 0");
    expect_refusal(B, "\"mixer_rank\":128", "\"mixer_rank\":\"128\"", "loop_config.mixer_rank is \"128\"; it must be a non-negative integer");
    expect_refusal(B, "\"T_max\":4", "\"T_max\":null", "T_max is null; it must be a non-negative integer");
}

/// Upstream: `looped_adapter_test.zig:92`.
#[test]
fn looped_adapter_config_each_of_the_five_mode_keys_is_required() {
    use config::Error::BadAdapterConfig as B;
    expect_refusal(B, "\"mode\":\"gated_workspace\",", "", "loop_config.mode is missing; the sidecar must carry it");
    expect_refusal(B, "\"lora_targets\":\"routing_and_out\",", "", "loop_config.lora_targets is missing; the sidecar must carry it");
    expect_refusal(B, "\"per_pass_conditioning\":true,", "", "loop_config.per_pass_conditioning is missing; the sidecar must carry it");
    expect_refusal(B, "\"fp32_lora_eval\":false,", "", "loop_config.fp32_lora_eval is missing; the sidecar must carry it");
    expect_refusal(B, "\"enable_dflash_bridges\":false,", "", "loop_config.enable_dflash_bridges is missing; the sidecar must carry it");
}

/// Upstream: `looped_adapter_test.zig:101`.
#[test]
fn looped_adapter_config_a_lora_alpha_above_0_as_f64_but_not_a_normal_f32_is_refused() {
    use config::Error::BadAdapterConfig as B;
    let suffix = "; it must be a normal f32, 1.1754944e-38 to 3.4028235e38";
    expect_refusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e-100", &format!("loop_config.lora_alpha is 1e-100{suffix}"));
    expect_refusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e39", &format!("loop_config.lora_alpha is 1e39{suffix}"));
    expect_refusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e-40", &format!("loop_config.lora_alpha is 1e-40{suffix}"));
}

/// Upstream: `looped_adapter_test.zig:110`.
#[test]
fn looped_adapter_config_a_missing_field_and_a_non_object_are_refused() {
    let _guard = REPORT_LOCK.lock().expect("report lock");
    for text in ["[]", "{}", "{\"version\":2}", "{\"version\":2,\"loop_config\":[],\"T_max\":4}"] {
        let value = parse(text);
        assert_eq!(
            config::parse_adapter(&value),
            Err(config::Error::BadAdapterConfig),
            "{text}"
        );
    }
}

/// Upstream: `looped_adapter_test.zig:175`.
#[test]
fn looped_adapter_tensors_the_published_checkpoints_682_names_and_shapes_pass() {
    let a = published();
    let mut f = Fake::new();
    adapter::expected(a, base(), |name, shape| f.visit(name, shape));
    assert_eq!(682, f.count());
    adapter::check(a, base(), &f).expect("the published header");
}

/// Upstream: `looped_adapter_test.zig:184`.
#[test]
fn looped_adapter_tensors_a_missing_mis_shaped_mistyped_or_extra_tensor_is_refused() {
    let a = published();
    let mut f = Fake::new();
    adapter::expected(a, base(), |name, shape| f.visit(name, shape));
    let _guard = REPORT_LOCK.lock().expect("report lock");
    let name = "core_steps.3.layer.self_attn.q_proj.lora_b";
    let original = f.peek(name).expect("present");
    f.map.remove(name);
    assert_eq!(
        adapter::check(a, base(), &f),
        Err(adapter::Error::MissingAdapterTensor)
    );
    let mut wrong = original;
    wrong.shape[0] = 12287;
    f.map.insert(name.to_string(), wrong);
    assert_eq!(
        adapter::check(a, base(), &f),
        Err(adapter::Error::WrongAdapterTensor)
    );
    let mut wrong = original;
    wrong.dtype = "bf16";
    *f.map.get_mut(name).unwrap() = wrong;
    assert_eq!(
        adapter::check(a, base(), &f),
        Err(adapter::Error::WrongAdapterTensor)
    );
    let mut wrong = original;
    wrong.rank = 1;
    *f.map.get_mut(name).unwrap() = wrong;
    assert_eq!(
        adapter::check(a, base(), &f),
        Err(adapter::Error::WrongAdapterTensor)
    );
    *f.map.get_mut(name).unwrap() = original;
    adapter::check(a, base(), &f).expect("restored");
    f.map.insert("core_steps.16.mixer.gamma".to_string(), original);
    assert_eq!(
        adapter::check(a, base(), &f),
        Err(adapter::Error::UnexpectedAdapterTensor)
    );
}

/// Upstream: `looped_adapter_test.zig:215`.
#[test]
fn looped_adapter_tensors_the_layer_kinds_follow_qwens_3_linear_to_1_full_attention_cadence() {
    let a = published();
    let mut f = Fake::new();
    adapter::expected(a, base(), |name, shape| f.visit(name, shape));
    for i in 0..16 {
        let attn = format!("core_steps.{i}.layer.self_attn.q_proj.lora_a");
        assert_eq!(i % 4 == 3, f.peek(&attn).is_some());
        let lin = format!("core_steps.{i}.layer.linear_attn.in_proj_qkv.lora_a");
        assert_eq!(i % 4 != 3, f.peek(&lin).is_some());
    }
    assert!(f.peek("coda.11.self_attn.o_proj.lora_a").is_some());
    assert!(f.peek("coda.12.mlp.up_proj.lora_a").is_none());
}

// The real checkpoint's header, sliderforthewin/Looped-Qwen3.8-27B v3.1:
// name, dtype, shape, `@begin end` offsets.
const REAL: &str = include_str!("fixtures/looped_adapter_tensors.txt");

#[derive(Clone, Copy, Debug)]
struct Row<'a> {
    name: &'a str,
    entry: Entry,
    begin: usize,
    end: usize,
}

fn row(line: &str) -> Row<'_> {
    let mut it = line.split_whitespace();
    let name = it.next().unwrap();
    let dtype = if it.next().unwrap() == "F32" { "f32" } else { "bf16" };
    let mut r = Row {
        name,
        entry: Entry {
            dtype,
            rank: 0,
            shape: [1; 5],
        },
        begin: 0,
        end: 0,
    };
    while let Some(d) = it.next() {
        if let Some(rest) = d.strip_prefix('@') {
            r.begin = rest.parse().unwrap();
            r.end = it.next().unwrap().parse().unwrap();
            break;
        }
        r.entry.shape[r.entry.rank] = d.parse().unwrap();
        r.entry.rank += 1;
    }
    r
}

fn fixture_header(f: &mut Fake, text: &'static str) {
    for line in text.lines().filter(|l| !l.is_empty()) {
        let r = row(line);
        f.map.insert(r.name.to_string(), r.entry);
    }
}

/// Upstream: `looped_adapter_test.zig:262`.
#[test]
fn looped_adapter_tensors_the_published_adapter_header_is_accepted_against_the_real_base_config() {
    let mut f = Fake::new();
    fixture_header(&mut f, REAL);
    assert_eq!(682, f.count());
    adapter::check(published(), base(), &f).expect("the published adapter header");
}

// The published file's 8-byte length and JSON at 8ffad8cf, rebuilt from the
// fixture; only length and SHA-256 are kept.
const PINNED_JSON_LEN: usize = 75350;
const PINNED_SHA256: &str = "83611076664772384d92bf592bd529b038eca03f078d2011534018c55189b824";

#[derive(Debug, PartialEq, Eq)]
enum HeaderError {
    HeaderTruncated,
    HeaderChanged,
}

fn pin(bytes: &[u8]) -> Result<(), HeaderError> {
    if bytes.len() < 8 {
        return Err(HeaderError::HeaderTruncated);
    }
    let declared = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if declared > bytes.len() - 8 {
        return Err(HeaderError::HeaderTruncated);
    }
    if declared != PINNED_JSON_LEN
        || bytes.len() != 8 + PINNED_JSON_LEN
        || sha256_hex(bytes) != PINNED_SHA256
    {
        return Err(HeaderError::HeaderChanged);
    }
    Ok(())
}

fn rebuilt(text: &str) -> Vec<u8> {
    let mut json = String::from("\0\0\0\0\0\0\0\0{\"__metadata__\":null");
    for line in text.lines().filter(|l| !l.is_empty()) {
        let r = row(line);
        json.push_str(&format!(
            ",\"{}\":{{\"data_offsets\":[{},{}],\"dtype\":\"F32\",\"shape\":[",
            r.name, r.begin, r.end
        ));
        for (i, d) in r.entry.shape[..r.entry.rank].iter().enumerate() {
            json.push_str(&format!("{}{d}", if i == 0 { "" } else { "," }));
        }
        json.push_str("]}");
    }
    json.push('}');
    let mut bytes = json.into_bytes();
    let len = (bytes.len() - 8) as u64;
    bytes[..8].copy_from_slice(&len.to_le_bytes());
    bytes
}

/// Upstream: `looped_adapter_test.zig:303`.
#[test]
fn looped_adapter_tensors_the_fixture_rebuilds_the_published_headers_length_and_sha256() {
    let bytes = rebuilt(REAL);
    assert_eq!(8 + PINNED_JSON_LEN, bytes.len());
    assert_eq!(Ok(()), pin(&bytes));
}

/// Upstream: `looped_adapter_test.zig:310`.
#[test]
fn looped_adapter_tensors_a_changed_header_is_refused() {
    let mut bytes = rebuilt(REAL);
    bytes[8 + 5000] ^= 1;
    assert_eq!(Err(HeaderError::HeaderChanged), pin(&bytes));
    bytes[8 + 5000] ^= 1;
    assert_eq!(Ok(()), pin(&bytes));
    bytes[..8].copy_from_slice(&((PINNED_JSON_LEN - 1) as u64).to_le_bytes());
    assert_eq!(Err(HeaderError::HeaderChanged), pin(&bytes));
    let drift = REAL.replace(
        "coda.0.mlp.up_proj.lora_a F32 16 5120",
        "coda.0.mlp.up_proj.lora_a F32 16 5121",
    );
    // the fixture itself drifting: one dimension of one tensor
    let other = rebuilt(&drift);
    assert_eq!(Err(HeaderError::HeaderChanged), pin(&other));
}

/// Upstream: `looped_adapter_test.zig:329`.
#[test]
fn looped_adapter_tensors_a_truncated_header_is_refused() {
    let bytes = rebuilt(REAL);
    assert_eq!(Err(HeaderError::HeaderTruncated), pin(&bytes[..bytes.len() - 1]));
    assert_eq!(Err(HeaderError::HeaderTruncated), pin(&bytes[..bytes.len() / 2]));
    assert_eq!(Err(HeaderError::HeaderTruncated), pin(&bytes[..8]));
    assert_eq!(Err(HeaderError::HeaderTruncated), pin(&bytes[..3]));
    assert_eq!(Err(HeaderError::HeaderTruncated), pin(b""));
}

// Every tensor `expected` lists as F32 with real offsets, plus a stray one if
// asked; returns the data length.
fn header_json(f: &Fake, stray: bool) -> (String, usize) {
    let mut w = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at: usize = 0;
    for (name, value) in &f.map {
        let mut n: usize = 4;
        w.push_str(&format!(",\"{name}\":{{\"dtype\":\"F32\",\"shape\":["));
        for (i, d) in value.shape[..value.rank].iter().enumerate() {
            w.push_str(&format!("{}{d}", if i == 0 { "" } else { "," }));
            n *= d;
        }
        w.push_str(&format!("],\"data_offsets\":[{at},{}]}}", at + n));
        at += n;
    }
    if stray {
        w.push_str(&format!(
            ",\"stray\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{at},{}]}}",
            at + 4
        ));
        at += 4;
    }
    w.push('}');
    (w, at)
}

/// Upstream: `looped_adapter_test.zig:362`.
#[test]
fn looped_adapter_tensors_check_runs_on_cores_parsed_safetensors_header() {
    let a = published();
    let mut f = Fake::new();
    adapter::expected(a, base(), |name, shape| f.visit(name, shape));
    let _guard = REPORT_LOCK.lock().expect("report lock");
    let (json, data_len) = header_json(&f, false);
    let header = tensorfold_safetensors::parse_header(&json, data_len).expect("parsed header");
    assert_eq!(682, header.len());
    adapter::check(a, base(), &header).expect("parsed header matches");

    let (json, stray_len) = header_json(&f, true);
    let with_stray = tensorfold_safetensors::parse_header(&json, stray_len).expect("stray header");
    assert_eq!(
        adapter::check(a, base(), &with_stray),
        Err(adapter::Error::UnexpectedAdapterTensor)
    );
    let small = tensorfold_safetensors::parse_header(
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
        8,
    )
    .expect("tiny header");
    assert_eq!(
        adapter::check(a, base(), &small),
        Err(adapter::Error::MissingAdapterTensor)
    );
}

/// Upstream: `looped_adapter_test.zig:389`.
#[test]
fn looped_adapter_config_the_loop_count_is_accepted_up_to_t_max_and_refused_one_past_it() {
    for t_max in 1..=config::MAX_PASSES {
        let to = format!("\"T_max\":{t_max}");
        let text = SIDECAR.replace("\"T_max\":4", &to);
        let a = config::parse_adapter(&parse(&text)).expect("sidecar");
        assert_eq!(t_max, a.t_max);
        assert_eq!(Ok(t_max), config::passes(a, t_max));
        let (result, msg) = with_logged(|| config::passes(a, t_max + 1));
        assert_eq!(result, Err(config::Error::BadLoopCount));
        assert_eq!(
            msg,
            format!("the loop count is {}; this checkpoint runs 1 to {t_max}", t_max + 1)
        );
    }
}

/// Upstream: `looped_adapter_test.zig:410`.
#[test]
fn looped_adapter_config_a_sidecar_t_max_past_the_familys_max_passes_is_refused() {
    expect_refusal(
        config::Error::UnsupportedAdapterLayout,
        "\"T_max\":4",
        "\"T_max\":5",
        "T_max is 5; this engine runs 1 to 4",
    );
    expect_refusal(
        config::Error::BadAdapterConfig,
        ",\"T_max\":4",
        "",
        "T_max is missing; the sidecar must carry it",
    );
}

/// Upstream: `looped_adapter_test.zig:415`.
#[test]
fn looped_adapter_dims_the_published_base_config_gives_the_widths_the_adapter_was_built_for() {
    let d = base();
    assert_eq!(5120, d.hidden);
    assert_eq!(17408, d.intermediate);
    assert_eq!(12288, d.q_out);
    assert_eq!(1024, d.kv_out);
    assert_eq!(6144, d.attn_in);
    assert_eq!(6144, d.lin_in);
    assert_eq!(10240, d.qkv_out);
    assert_eq!(48, d.gate_out);
}

/// Upstream: `looped_adapter_test.zig:427`.
#[test]
fn looped_adapter_dims_a_base_config_that_is_missing_a_width_or_not_64_layers_is_refused() {
    use looped_dims::Error::{BadBaseConfig as B, UnsupportedAdapterLayout as L};
    let cases = [
        (
            "\"hidden_size\": 5120",
            "\"hidden_size_\": 5120",
            B,
            "the base config.json text_config.hidden_size is missing",
        ),
        (
            "\"head_dim\": 256",
            "\"head_dim\": 0",
            B,
            "the base config.json text_config.head_dim is 0; it must be a positive integer",
        ),
        (
            "\"num_hidden_layers\": 64",
            "\"num_hidden_layers\": 40",
            L,
            "the base config.json has 40 layers; the adapter's 24..40 core is for 64",
        ),
        (
            "\"text_config\"",
            "\"other\"",
            B,
            "the base config.json has no text_config object",
        ),
    ];
    for (from, to, err, says) in cases {
        let text = vary(from, to);
        let (result, msg) = with_logged(|| dims_of(&text));
        assert_eq!(result, Err(err));
        assert_eq!(msg, says);
    }
}

/// Upstream: `looped_adapter_test.zig:455`.
fn expect_overflow(from: &str, to: &str, says: &str) {
    let text = vary(from, to);
    let (result, msg) = with_logged(|| dims_of(&text));
    assert_eq!(result, Err(looped_dims::Error::BadBaseConfig));
    assert_eq!(msg, says);
}

/// Upstream: `looped_adapter_test.zig:458`.
#[test]
fn looped_adapter_dims_a_head_dim_whose_product_overflows_is_refused() {
    expect_overflow(
        "\"head_dim\": 256",
        "\"head_dim\": 9223372036854775807",
        "the base config.json text_config num_attention_heads * head_dim overflows",
    );
}

/// Upstream: `looped_adapter_test.zig:462`.
#[test]
fn looped_adapter_dims_a_linear_value_head_dim_whose_product_overflows_is_refused() {
    expect_overflow(
        "\"linear_value_head_dim\": 128",
        "\"linear_value_head_dim\": 9223372036854775807",
        "the base config.json text_config linear_num_value_heads * linear_value_head_dim overflows",
    );
}

/// Upstream: `looped_adapter_test.zig:466`.
#[test]
fn looped_adapter_dims_a_linear_value_head_dim_whose_product_fits_but_whose_qkv_sum_overflows_is_refused() {
    expect_overflow(
        "\"linear_value_head_dim\": 128",
        "\"linear_value_head_dim\": 384307168202282325",
        "the base config.json text_config 2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim overflows",
    );
}

/// Upstream: `looped_adapter_test.zig:471`.
#[test]
fn looped_adapter_tensors_a_base_of_another_width_refuses_the_published_adapter_naming_the_tensor_and_both_shapes() {
    let a = published();
    let mut f = Fake::new();
    fixture_header(&mut f, REAL);

    let narrow = vary("\"hidden_size\": 5120", "\"hidden_size\": 4096");
    let d = dims_of(&narrow).unwrap();
    let (result, msg) = with_logged(|| adapter::check(a, d, &f));
    assert_eq!(result, Err(adapter::Error::WrongAdapterTensor));
    assert_eq!(
        msg,
        "adapter tensor workspace_entry.entry_a has shape [128, 10240]; the base checkpoint needs [128, 8192]"
    );

    let slim = vary("\"intermediate_size\": 17408", "\"intermediate_size\": 12288");
    let d = dims_of(&slim).unwrap();
    let (result, msg) = with_logged(|| adapter::check(a, d, &f));
    assert_eq!(result, Err(adapter::Error::WrongAdapterTensor));
    assert_eq!(
        msg,
        "adapter tensor core_steps.0.layer.mlp.up_proj.lora_b has shape [17408, 16]; the base checkpoint needs [12288, 16]"
    );

    let heads = vary("\"linear_num_value_heads\": 48", "\"linear_num_value_heads\": 32");
    let d = dims_of(&heads).unwrap();
    let (result, msg) = with_logged(|| adapter::check(a, d, &f));
    assert_eq!(result, Err(adapter::Error::WrongAdapterTensor));
    assert_eq!(
        msg,
        "adapter tensor core_steps.0.layer.linear_attn.in_proj_qkv.lora_b has shape [10240, 16]; the base checkpoint needs [8192, 16]"
    );
}
