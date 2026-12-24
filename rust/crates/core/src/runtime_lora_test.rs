//! Deterministic host tests for runtime loading, immutable identities, exact
//! overlay arithmetic and refusal.
//!
//! Port of `zig/src/core/runtime_lora_test.zig` (342 lines); each walk names
//! its upstream test and line.

use crate::runtime_lora::*;
use crate::checkpoint_fixture::{image, Entry as FixtureEntry};
use crate::runtime_lora_config::Error as ConfigError;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use tensorfold_safetensors::{DType, Tensor};

const MODULE: &str = "model.layers.0.self_attn.q_proj";
const A_NAME: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
const B_NAME: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";

fn source(byte: u8) -> [u8; 32] {
    [byte; 32]
}

fn config(rank: usize, alpha: f64) -> Config {
    Config {
        rank,
        alpha,
        scale: alpha / rank as f64,
        target_modules: None,
    }
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// An owned tensor fixture; `named()` borrows its fields into the production
/// `NamedTensor`/`Tensor` shape.
#[derive(Clone, Debug)]
struct TensorFixture {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl TensorFixture {
    fn raw(name: &str, dtype: DType, shape: &[usize], data: &[u8]) -> Self {
        TensorFixture {
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    fn f32(name: &str, shape: &[usize], values: &[f32]) -> Self {
        TensorFixture::raw(name, DType::F32, shape, &bytes_of_f32(values))
    }

    fn named(&self) -> NamedTensor<'_> {
        NamedTensor {
            name: &self.name,
            tensor: Tensor {
                dtype: self.dtype,
                shape: &self.shape,
                data: &self.data,
            },
        }
    }
}

fn named_tensors(fixtures: &[TensorFixture]) -> Vec<NamedTensor<'_>> {
    fixtures.iter().map(TensorFixture::named).collect()
}

fn pair(a: &[f32], b: &[f32], k: usize, n: usize, r: usize) -> [TensorFixture; 2] {
    [
        TensorFixture::f32(A_NAME, &[r, k], a),
        TensorFixture::f32(B_NAME, &[n, r], b),
    ]
}

fn target(n: usize, k: usize) -> Target<'static> {
    Target {
        module: MODULE,
        n,
        k,
        rank: 2,
        storage: Storage::Dense(DType::F32),
    }
}

#[allow(clippy::too_many_arguments)]
fn oracle(
    x: &[f64],
    xs: usize,
    y: &mut [f64],
    ys: usize,
    rows: usize,
    a: &[f32],
    b: &[f32],
    n: usize,
    k: usize,
    r: usize,
    scale: f64,
    latent: &mut [f64],
) {
    for row in 0..rows {
        for j in 0..r {
            latent[j] = 0.0;
            for c in 0..k {
                latent[j] += x[row * xs + c] * f64::from(a[j * k + c]);
            }
        }
        for column in 0..n {
            let mut dot = 0.0f64;
            for j in 0..r {
                dot += latent[j] * f64::from(b[column * r + j]);
            }
            if dot * scale != 0.0 {
                y[row * ys + column] += dot * scale;
            }
        }
    }
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// Upstream: `runtime_lora_test.zig:53  test "runtime overlays match an
/// independent scalar oracle over ragged rows"`.
#[test]
fn runtime_overlays_match_an_independent_scalar_oracle_over_ragged_rows() {
    let a = [1.0f32, -2.0, 0.5, 3.0, -1.0, 4.0, 2.0, -3.0];
    let b = [2.0f32, 1.0, -1.0, 0.5, 3.0, -2.0];
    let mut factors = pair(&a, &b, 4, 3, 2);
    let cfg = config(2, 3.0);
    let prepared = {
        let tensors = named_tensors(&factors);
        prepare(
            BaseIdentity::from_digest(source(1)),
            AdapterIdentity::from_bytes(b"cfg", b"weights"),
            &cfg,
            &tensors,
            &[target(3, 4)],
        )
        .expect("valid factors")
    };
    factors[0].data.fill(99);
    factors[1].data.fill(99);
    let x = [
        1.0f64, 2.0, -1.0, 0.5, 91.0, 92.0, -2.0, 3.0, 4.0, -3.0, 93.0, 94.0,
    ];
    let mut actual = [5.0f64, -7.0, 11.0, 81.0, 82.0, -1.0, 2.0, 13.0];
    let mut expected = actual;
    let mut oracle_work = [0.0f64; 2];
    oracle(
        &x,
        6,
        &mut expected,
        5,
        2,
        &a,
        &b,
        3,
        4,
        2,
        1.5,
        &mut oracle_work,
    );
    let mut work = [0.0f64; 4];
    prepared
        .apply(MODULE, &x, 6, &mut actual, 5, 2, &mut work)
        .expect("valid batch");
    assert!(same_bits(&expected, &actual));
    assert_eq!(actual[3], 81.0);
    assert_eq!(actual[4], 82.0);
    assert!(matches!(
        prepared.apply(MODULE, &x, 3, &mut actual, 5, 2, &mut work),
        Err(Error::InvalidBatchStride)
    ));
    assert!(matches!(
        prepared.apply(MODULE, &x[..9], 6, &mut actual, 5, 2, &mut work),
        Err(Error::InvalidBatchStorage)
    ));
    assert!(matches!(
        prepared.apply(
            "model.layers.0.v_proj",
            &x,
            6,
            &mut actual,
            5,
            2,
            &mut work
        ),
        Err(Error::MissingOverlay)
    ));
    let empty_x: [f64; 0] = [];
    let mut none_y: [f64; 0] = [];
    let mut none_work: [f64; 0] = [];
    prepared
        .apply(MODULE, &empty_x, 0, &mut none_y, 0, 0, &mut none_work)
        .expect("zero rows");
}

/// Upstream: `runtime_lora_test.zig:80  test "zero and negative-zero
/// adapters leave every output bit unchanged"`.
#[test]
fn zero_and_negative_zero_adapters_leave_every_output_bit_unchanged() {
    let a = [1.0f32, 2.0, 3.0];
    let zeros = [-0.0f32, 0.0];
    let factors = pair(&a, &zeros, 3, 2, 1);
    let tensors = named_tensors(&factors);
    let negative = prepare(
        BaseIdentity::from_digest(source(2)),
        AdapterIdentity::from_bytes(b"cfg", b"negative-zero"),
        &config(1, 2.0),
        &tensors,
        &[target(2, 3)],
    )
    .expect("valid negative-zero adapter");
    let mut y = [0.0f64, -0.0];
    let original = y;
    let mut work = [0.0f64; 1];
    negative
        .apply(MODULE, &[1.0, 2.0, 3.0], 3, &mut y, 2, 1, &mut work)
        .expect("apply");
    assert!(same_bits(&original, &y));
    let zero_alpha = prepare(
        BaseIdentity::from_digest(source(2)),
        AdapterIdentity::from_bytes(b"cfg", b"zero-alpha"),
        &config(1, 0.0),
        &tensors,
        &[target(2, 3)],
    )
    .expect("valid zero-alpha adapter");
    zero_alpha
        .apply(MODULE, &[1.0, 2.0, 3.0], 3, &mut y, 2, 1, &mut work)
        .expect("apply");
    assert!(same_bits(&original, &y));
    let negative_alpha = prepare(
        BaseIdentity::from_digest(source(2)),
        AdapterIdentity::from_bytes(b"cfg", b"negative-zero-alpha"),
        &config(1, -0.0),
        &tensors,
        &[target(2, 3)],
    )
    .expect("valid negative-zero-alpha adapter");
    assert!(negative_alpha.scale.is_sign_negative());
    negative_alpha
        .apply(MODULE, &[1.0, 2.0, 3.0], 3, &mut y, 2, 1, &mut work)
        .expect("apply");
    assert!(same_bits(&original, &y));
}

/// Upstream: `runtime_lora_test.zig:102  test "f16 and BF16 adapter factors
/// retain exact converted values"`.
#[test]
fn f16_and_bf16_adapter_factors_retain_exact_converted_values() {
    let half = TensorFixture::raw(A_NAME, DType::F16, &[1, 2], &[0x00, 0x3c, 0x00, 0xc0]);
    let bf16 = TensorFixture::raw(B_NAME, DType::BF16, &[1, 1], &[0x00, 0x40]);
    let fixtures = [half, bf16];
    let tensors = named_tensors(&fixtures);
    let prepared = prepare(
        BaseIdentity::from_digest(source(11)),
        AdapterIdentity::from_bytes(b"cfg", b"f16-bf16"),
        &config(1, 1.0),
        &tensors,
        &[target(1, 2)],
    )
    .expect("valid f16/bf16 adapter");
    assert_eq!(prepared.overlays[0].a[1], -2.0);
    assert_eq!(prepared.overlays[0].b[0], 2.0);
    let mut y = [5.0f64];
    let mut work = [0.0f64; 1];
    prepared
        .apply(MODULE, &[1.0, 2.0], 2, &mut y, 1, 1, &mut work)
        .expect("apply");
    assert_eq!(y[0], -1.0);
}

/// Upstream: `runtime_lora_test.zig:119  test "rank one and rank three
/// prepare with exact factor shapes"`.
#[test]
fn rank_one_and_rank_three_prepare_with_exact_factor_shapes() {
    for rank in [1usize, 3] {
        let a = [
            1.0f32, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0,
        ];
        let b = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let factors = pair(&a[..rank * 2], &b[..2 * rank], 2, 2, rank);
        let tensors = named_tensors(&factors);
        let prepared = prepare(
            BaseIdentity::from_digest(source(3)),
            AdapterIdentity::from_bytes(b"cfg", b"ranks"),
            &config(rank, rank as f64),
            &tensors,
            &[target(2, 2)],
        )
        .expect("valid rank");
        assert_eq!(prepared.rank, rank);
        assert_eq!(prepared.overlays[0].a.len(), rank * 2);
        assert_eq!(prepared.overlays[0].b.len(), 2 * rank);
    }
}

fn assert_prepare_error(
    expected: Error,
    cfg: &Config,
    fixtures: &[TensorFixture],
    targets: &[Target<'_>],
) {
    let tensors = named_tensors(fixtures);
    let got = prepare(
        BaseIdentity::from_digest(source(4)),
        AdapterIdentity::from_bytes(b"bad", b"adapter"),
        cfg,
        &tensors,
        targets,
    )
    .expect_err("preparation must be refused");
    assert_eq!(
        std::mem::discriminant(&got),
        std::mem::discriminant(&expected),
        "expected {expected:?}, got {got:?}"
    );
}

/// Upstream: `runtime_lora_test.zig:136  test "malformed names, missing
/// pairs, duplicate factors and target rules are refused"`.
#[test]
fn malformed_names_missing_pairs_duplicate_factors_and_target_rules_are_refused() {
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [3.0f32, 4.0];
    let factors = pair(&a, &b[..2], 2, 1, 2);
    let cfg = config(2, 2.0);
    let mut malformed = factors.clone();
    malformed[0].name = "model.q_proj.lora_A.weight".to_string();
    assert_prepare_error(
        Error::MalformedAdapterName,
        &cfg,
        &malformed,
        &[target(1, 2)],
    );
    assert_prepare_error(Error::MissingFactor, &cfg, &factors[..1], &[target(1, 2)]);
    let mut duplicate = vec![
        factors[0].clone(),
        factors[1].clone(),
        factors[0].clone(),
        factors[1].clone(),
    ];
    duplicate[3].name = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight"
        .to_string();
    assert_prepare_error(Error::DuplicateFactor, &cfg, &duplicate, &[target(1, 2)]);
    let mut other = factors.clone();
    other[0].name = "base_model.model.model.layers.0.v_proj.lora_A.weight".to_string();
    other[1].name = "base_model.model.model.layers.0.v_proj.lora_B.weight".to_string();
    assert_prepare_error(Error::UntargetedModule, &cfg, &other, &[target(1, 2)]);
    let mut denied = config(2, 2.0);
    denied.target_modules = Some(vec!["v_proj".to_string()]);
    assert_prepare_error(
        Error::TargetModuleNotAllowed,
        &denied,
        &factors,
        &[target(1, 2)],
    );
    let mut suffix = config(2, 2.0);
    suffix.target_modules = Some(vec!["q_proj".to_string()]);
    {
        let tensors = named_tensors(&factors);
        prepare(
            BaseIdentity::from_digest(source(4)),
            AdapterIdentity::from_bytes(b"cfg", b"suffix"),
            &suffix,
            &tensors,
            &[target(1, 2)],
        )
        .expect("suffix target accepts q_proj");
    }
    suffix.target_modules = Some(vec!["q_proj".to_string(), "v_proj".to_string()]);
    let mut second = target(1, 2);
    second.module = "model.layers.0.self_attn.v_proj";
    assert_prepare_error(
        Error::MissingTargetFactors,
        &suffix,
        &factors,
        &[target(1, 2), second],
    );
}

/// Upstream: `runtime_lora_test.zig:164  test "mismatched rank, ragged
/// tensors, bad payloads and unsupported factors are refused"`.
#[test]
fn mismatched_rank_ragged_tensors_bad_payloads_and_unsupported_factors_are_refused() {
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let cfg = config(2, 2.0);
    let mut factors = pair(&values, &values[..2], 2, 1, 2);
    factors[0] = TensorFixture::f32(A_NAME, &[1, 2], &values);
    assert_prepare_error(
        Error::MismatchedTensorShape,
        &cfg,
        &factors,
        &[target(1, 2)],
    );
    factors = pair(&values, &values[..2], 2, 1, 2);
    factors[0] = TensorFixture::f32(A_NAME, &[2, 1, 2], &values);
    assert_prepare_error(
        Error::MismatchedTensorShape,
        &cfg,
        &factors,
        &[target(1, 2)],
    );
    factors = pair(&values, &values[..2], 2, 1, 2);
    factors[1].shape = vec![1, 1];
    assert_prepare_error(
        Error::MismatchedTensorShape,
        &cfg,
        &factors,
        &[target(1, 2)],
    );
    factors = pair(&values, &values[..2], 2, 1, 2);
    factors[0].data.truncate(12);
    assert_prepare_error(
        Error::MismatchedTensorShape,
        &cfg,
        &factors,
        &[target(1, 2)],
    );
    factors = pair(&values, &values[..2], 2, 1, 2);
    let wide = [1.0f64, 2.0, 3.0, 4.0];
    let mut wide_bytes = Vec::with_capacity(32);
    for value in wide {
        wide_bytes.extend_from_slice(&value.to_le_bytes());
    }
    factors[0] = TensorFixture::raw(A_NAME, DType::F64, &[2, 2], &wide_bytes);
    assert_prepare_error(
        Error::UnsupportedAdapterDType,
        &cfg,
        &factors,
        &[target(1, 2)],
    );
    let nonfinite = [f32::NAN, 2.0, 3.0, 4.0];
    factors = pair(&nonfinite, &values[..2], 2, 1, 2);
    assert_prepare_error(
        Error::NonFiniteAdapter,
        &cfg,
        &factors,
        &[target(1, 2)],
    );
}

/// Upstream: `runtime_lora_test.zig:187  test "unsupported base
/// quantization and geometry never prepare an overlay"`.
#[test]
fn unsupported_base_quantization_and_geometry_never_prepare_an_overlay() {
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let factors = pair(&values, &values, 2, 1, 2);
    let cfg = config(2, 2.0);
    let mut bad = target(1, 2);
    bad.storage = Storage::Unsupported;
    assert_prepare_error(
        Error::UnsupportedQuantization,
        &cfg,
        &factors,
        &[bad],
    );
    bad.storage = Storage::Affine(Affine {
        bits: 8,
        group: 32,
    });
    bad.k = 32;
    assert_prepare_error(
        Error::UnsupportedQuantization,
        &cfg,
        &factors,
        &[bad],
    );
    bad.storage = Storage::Affine(Affine {
        bits: 4,
        group: 64,
    });
    assert_prepare_error(
        Error::UnsupportedGeometry,
        &cfg,
        &factors,
        &[bad],
    );
    bad = target(1, 2);
    bad.rank = 3;
    assert_prepare_error(
        Error::UnsupportedGeometry,
        &cfg,
        &factors,
        &[bad],
    );
    bad = target(1, 2);
    bad.storage = Storage::Dense(DType::F64);
    assert_prepare_error(
        Error::UnsupportedQuantization,
        &cfg,
        &factors,
        &[bad],
    );
}

/// Upstream: `runtime_lora_test.zig:212  test "every preparation allocation
/// failure rolls back all ownership"`.
///
/// Adaptation: upstream drives `prepare` with Zig's `FailingAllocator` for
/// each fail index and asserts `allocated_bytes == freed_bytes` after every
/// `OutOfMemory`. Rust's `Vec`/`String` allocations take no allocator
/// argument and are infallible here, so an induced-allocation loop would
/// require a custom `#[global_allocator]` and unsafe code outside this
/// port's constraints. This walk instead pins the observable rollback and
/// ownership invariants: each refusal after partial setup drops all owned
/// state (RAII), leaves the borrowed sources bit-for-bit unchanged, and a
/// later valid preparation still produces the same canonical overlays and
/// cache key across drop/reprepare cycles.
#[test]
fn every_preparation_allocation_failure_rolls_back_all_ownership() {
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [5.0f32, 6.0, 7.0, 8.0];
    let factors = pair(&a, &b, 2, 2, 2);
    let a_before = bytes_of_f32(&a);
    let b_before = bytes_of_f32(&b);
    let cfg = config(2, 4.0);
    let base = BaseIdentity::from_digest(source(5));
    let adapter = AdapterIdentity::from_bytes(b"cfg", b"rollback");
    let nonfinite = [f32::NAN, 2.0, 3.0, 4.0];
    let bad_factors = pair(&nonfinite, &b, 2, 2, 2);
    {
        let tensors = named_tensors(&bad_factors);
        let err = prepare(base, adapter, &cfg, &tensors, &[target(2, 2)])
            .expect_err("nonfinite refused");
        assert!(matches!(err, Error::NonFiniteAdapter));
    }
    {
        let tensors = named_tensors(&factors[..1]);
        let err = prepare(base, adapter, &cfg, &tensors, &[target(2, 2)])
            .expect_err("missing pair refused");
        assert!(matches!(err, Error::MissingFactor));
    }
    assert_eq!(factors[0].data, a_before);
    assert_eq!(factors[1].data, b_before);
    let mut digests = Vec::new();
    for _ in 0..3 {
        let tensors = named_tensors(&factors);
        let prepared = prepare(base, adapter, &cfg, &tensors, &[target(2, 2)])
            .expect("valid preparation");
        assert_eq!(prepared.overlays.len(), 1);
        assert_eq!(prepared.overlays[0].a.as_slice(), &a);
        assert_eq!(prepared.overlays[0].b.as_slice(), &b);
        digests.push(prepared.cache_key.digest);
        drop(prepared);
    }
    assert!(digests.windows(2).all(|window| window[0] == window[1]));
    assert_eq!(factors[0].data, a_before);
    assert_eq!(factors[1].data, b_before);
}

/// Upstream: `runtime_lora_test.zig:232  test "cache identity binds base,
/// adapter, canonical overlays and a separate namespace"`.
#[test]
fn cache_identity_binds_base_adapter_canonical_overlays_and_a_separate_namespace() {
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [3.0f32, 4.0];
    let factors = pair(&a, &b[..2], 2, 1, 2);
    let base = BaseIdentity::from_digest(source(6));
    let adapter = AdapterIdentity::from_bytes(b"cfg", b"weights-a");
    let cfg = config(2, 2.0);
    let tensors = named_tensors(&factors);
    let first = prepare(base, adapter, &cfg, &tensors, &[target(1, 2)]).expect("first");
    let same = prepare(base, adapter, &cfg, &tensors, &[target(1, 2)]).expect("same");
    assert_eq!(first.cache_key.digest, same.cache_key.digest);
    assert_eq!(base.digest, first.cache_key.base.digest);
    assert_eq!(adapter.digest, first.cache_key.adapter.digest);
    let other_base = prepare(
        BaseIdentity::from_digest(source(7)),
        adapter,
        &cfg,
        &tensors,
        &[target(1, 2)],
    )
    .expect("other base");
    assert_ne!(first.cache_key.digest, other_base.cache_key.digest);
    let other_adapter = prepare(
        base,
        AdapterIdentity::from_bytes(b"cfg", b"weights-b"),
        &cfg,
        &tensors,
        &[target(1, 2)],
    )
    .expect("other adapter");
    assert_ne!(first.cache_key.digest, other_adapter.cache_key.digest);
    let mut affine_target = target(1, 2);
    affine_target.storage = Storage::Affine(Affine {
        bits: 4,
        group: 32,
    });
    affine_target.k = 32;
    let a32 = [1.0f32; 64];
    let affine_factors = pair(&a32, &b, 32, 1, 2);
    let affine_tensors = named_tensors(&affine_factors);
    let other_layout = prepare(base, adapter, &cfg, &affine_tensors, &[affine_target])
        .expect("affine layout");
    assert_ne!(first.cache_key.digest, other_layout.cache_key.digest);
    let base_key = base_projection_key(base);
    assert_ne!(first.cache_key.digest, base_key);
    assert_ne!(CACHE_NAMESPACE, BASE_PROJECTION_NAMESPACE);
    let changed_config = AdapterIdentity::from_bytes(b"changed", b"weights-a");
    let changed_weights = AdapterIdentity::from_bytes(b"cfg", b"weights-b");
    assert_ne!(adapter.digest, changed_config.digest);
    assert_ne!(adapter.digest, changed_weights.digest);
}

/// Upstream: `runtime_lora_test.zig:268  test "adapter config validates
/// rank, alpha, variants and target-module declarations"`.
#[test]
fn adapter_config_validates_rank_alpha_variants_and_target_module_declarations() {
    let good = parse_config(
        br#"{"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["q_proj","v_proj"]}"#,
    )
    .expect("released adapter config");
    assert_eq!(good.rank, 4);
    assert_eq!(good.scale, 2.0);
    assert!(good.targets("model.layers.0.q_proj"));
    assert!(!good.targets("model.layers.0.notq_proj"));
    for json in [
        br#"{}"#.as_slice(),
        br#"{"r":0,"lora_alpha":1}"#,
        br#"{"r":1.5,"lora_alpha":1}"#,
    ] {
        assert!(matches!(
            parse_config(json),
            Err(ConfigError::InvalidRank)
        ));
    }
    assert!(matches!(
        parse_config(br#"{"r":2,"lora_alpha":-1}"#),
        Err(ConfigError::InvalidAlpha)
    ));
    assert!(matches!(
        parse_config(br#"{"r":2}"#),
        Err(ConfigError::InvalidAlpha)
    ));
    assert!(matches!(
        parse_config(br#"{"peft_type":"IA3","r":2,"lora_alpha":2}"#),
        Err(ConfigError::UnsupportedAdapterType)
    ));
    assert!(matches!(
        parse_config(br#"{"r":2,"lora_alpha":2,"use_dora":true}"#),
        Err(ConfigError::UnsupportedLoRAVariant)
    ));
    assert!(matches!(
        parse_config(br#"{"r":2,"lora_alpha":2,"target_modules":[]}"#),
        Err(ConfigError::InvalidTargetModules)
    ));
    assert!(matches!(
        parse_config(br#"{"r":2,"lora_alpha":2,"target_modules":["all-linear"]}"#),
        Err(ConfigError::UnsupportedTargetModules)
    ));
}

/// Upstream: `runtime_lora_test.zig:286  test "target enumeration order
/// cannot change overlay cache identity"`.
#[test]
fn target_enumeration_order_cannot_change_overlay_cache_identity() {
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [3.0f32, 4.0];
    let q = pair(&a, &b[..2], 2, 1, 2);
    let mut v = q.clone();
    v[0].name = "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight".to_string();
    v[1].name = "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight".to_string();
    let q_target = target(1, 2);
    let mut v_target = q_target;
    v_target.module = "model.layers.0.self_attn.v_proj";
    let fixtures = [q[0].clone(), q[1].clone(), v[0].clone(), v[1].clone()];
    let tensors = named_tensors(&fixtures);
    let base = BaseIdentity::from_digest(source(10));
    let adapter = AdapterIdentity::from_bytes(b"cfg", b"ordered");
    let cfg = config(2, 2.0);
    let forward = prepare(base, adapter, &cfg, &tensors, &[q_target, v_target])
        .expect("forward target order");
    let backward = prepare(base, adapter, &cfg, &tensors, &[v_target, q_target])
        .expect("backward target order");
    assert_eq!(forward.cache_key.digest, backward.cache_key.digest);
    assert_eq!(forward.overlays[0].module, MODULE);
}

/// Upstream: `runtime_lora_test.zig:304  test "a real PEFT directory loads
/// into detached owned factors"`.
#[test]
fn a_real_peft_directory_loads_into_detached_owned_factors() {
    let scratch = Scratch::new("load");
    let adapter_dir = make_adapter(&scratch);
    let prepared = load(
        BaseIdentity::from_digest(source(8)),
        &adapter_dir,
        &[target(2, 64)],
    )
    .expect("real adapter loads");
    assert_eq!(prepared.overlays.len(), 1);
    assert_eq!(prepared.rank, 2);
    let cfg_bytes = scratch.read("adapter", "adapter_config.json");
    let weights_bytes = scratch.read("adapter", "adapter_model.safetensors");
    assert_eq!(
        AdapterIdentity::from_bytes(&cfg_bytes, &weights_bytes).digest,
        prepared.adapter.digest
    );
    let mut y = [1.0f64, 2.0];
    let mut work = [0.0f64; 2];
    let zeros = [0.0f64; 64];
    prepared
        .apply(MODULE, &zeros, 64, &mut y, 2, 1, &mut work)
        .expect("apply");
    assert_eq!(y[0], 1.0);
    assert_eq!(y[1], 2.0);
}

/// Upstream: `runtime_lora_test.zig:323  test "real file loading balances
/// every induced allocation failure"`.
///
/// Adaptation: upstream drives `load` under Zig's `FailingAllocator` for
/// fail indices 0..200 until a trial succeeds, asserting the induced error
/// was `OutOfMemory` and `allocated_bytes == freed_bytes`. Rust's
/// allocations take no allocator argument and a custom global allocator
/// would require unsafe code outside this port's constraints. This walk is
/// adapted to observable ownership and refusal invariants over the same
/// real PEFT directory: refusals at each load stage (missing config,
/// malformed config, missing weights, malformed weights) own nothing and
/// leave the folder bytes unchanged; repeated load/drop cycles then succeed
/// with identical detached identity and no leftover files.
#[test]
fn real_file_loading_balances_every_induced_allocation_failure() {
    let scratch = Scratch::new("rollback");
    let adapter_dir = make_adapter(&scratch);
    let base = BaseIdentity::from_digest(source(9));
    let targets = [target(2, 64)];
    let config_path = scratch.path(&["adapter", "adapter_config.json"]);
    let weights_path = scratch.path(&["adapter", "adapter_model.safetensors"]);
    let config_bytes = fs::read(&config_path).expect("config present");
    let weights_bytes = fs::read(&weights_path).expect("weights present");
    fs::remove_file(&config_path).expect("remove config");
    assert!(matches!(
        load(base, &adapter_dir, &targets),
        Err(Error::Io(_))
    ));
    fs::write(&config_path, &config_bytes).expect("restore config");
    fs::write(&config_path, b"{}").expect("malformed config");
    assert!(matches!(
        load(base, &adapter_dir, &targets),
        Err(Error::InvalidRank)
    ));
    fs::write(&config_path, &config_bytes).expect("restore config");
    fs::remove_file(&weights_path).expect("remove weights");
    assert!(matches!(
        load(base, &adapter_dir, &targets),
        Err(Error::Io(_))
    ));
    fs::write(&weights_path, &weights_bytes).expect("restore weights");
    fs::write(&weights_path, b"not safetensors").expect("malformed weights");
    assert!(matches!(
        load(base, &adapter_dir, &targets),
        Err(Error::Safetensors(_))
    ));
    fs::write(&weights_path, &weights_bytes).expect("restore weights");
    let mut digests = Vec::new();
    for _ in 0..3 {
        let prepared = load(base, &adapter_dir, &targets).expect("load after refusals");
        assert_eq!(prepared.overlays.len(), 1);
        assert_eq!(prepared.rank, 2);
        digests.push(prepared.cache_key.digest);
        drop(prepared);
    }
    assert!(digests.windows(2).all(|window| window[0] == window[1]));
    assert_eq!(
        scratch.list("adapter"),
        vec![
            "adapter_config.json".to_string(),
            "adapter_model.safetensors".to_string()
        ]
    );
    assert_eq!(fs::read(&config_path).expect("config bytes"), config_bytes);
    assert_eq!(
        fs::read(&weights_path).expect("weights bytes"),
        weights_bytes
    );
}

/// Test-only PEFT directory fixture, adapted from `zig/src/core/lora_fixture.zig`
/// (227 lines): a unique scratch directory holding one adapter folder with
/// `adapter_config.json` and `adapter_model.safetensors` (the two files the
/// runtime loader reads), removed on drop.
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tf-runtime-lora-{}-{tag}-{serial}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("scratch root");
        Scratch { root }
    }

    fn path(&self, parts: &[&str]) -> PathBuf {
        let mut path = self.root.clone();
        for part in parts {
            path.push(part);
        }
        path
    }

    fn read(&self, folder: &str, name: &str) -> Vec<u8> {
        fs::read(self.path(&[folder, name])).expect("scratch read")
    }

    fn write(&self, folder: &str, name: &str, data: &[u8]) {
        let path = self.path(&[folder, name]);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("scratch folder");
        }
        fs::write(path, data).expect("scratch write");
    }

    fn list(&self, folder: &str) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(self.path(&[folder]))
            .expect("scratch folder")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn pseudo_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 40) as f32) / 16_777_216.0;
        out.push((unit - 0.5) * 0.1);
    }
    out
}

/// The PEFT fixture of `lora_fixture.zig:167 makeAdapter` for a single
/// rank-2, n=2, k=64 projection with `alpha=4`.
fn make_adapter(scratch: &Scratch) -> PathBuf {
    let folder = scratch.path(&["adapter"]);
    fs::create_dir_all(&folder).expect("adapter folder");
    let r = 2usize;
    let n = 2usize;
    let k = 64usize;
    let a_values = pseudo_values(r * k, 5);
    let b_values = pseudo_values(n * r, 6);
    let a_bytes = bytes_of_f32(&a_values);
    let b_bytes = bytes_of_f32(&b_values);
    let a_name = format!("base_model.model.{MODULE}.lora_A.weight");
    let b_name = format!("base_model.model.{MODULE}.lora_B.weight");
    let a_shape = [r, k];
    let b_shape = [n, r];
    let entries = [
        FixtureEntry {
            name: a_name.as_str(),
            dtype: "F32",
            shape: a_shape.as_slice(),
            bytes: a_bytes.as_slice(),
        },
        FixtureEntry {
            name: b_name.as_str(),
            dtype: "F32",
            shape: b_shape.as_slice(),
            bytes: b_bytes.as_slice(),
        },
    ];
    scratch.write("adapter", "adapter_model.safetensors", &image(&entries));
    scratch.write(
        "adapter",
        "adapter_config.json",
        br#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
    );
    folder
}
