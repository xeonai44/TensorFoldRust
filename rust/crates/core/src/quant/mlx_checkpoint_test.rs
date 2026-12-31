//! File-backed projections and expert planes through the shared quantized
//! loader, without GPU execution.
//!
//! Port of `zig/src/core/quant/mlx_checkpoint_test.zig` (156 lines, 5 test
//! declarations / 16 check_pair configurations).

use super::aggregate::{self, Registry};
use super::convert;
use super::experts::{self, Experts};
use super::mlx_dequant;
use super::mlx_widths;
use super::types;
use crate::checkpoint::Checkpoint;
use crate::checkpoint_fixture::{self, Entry};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use tensorfold_safetensors::{DType, Tensor};

struct Table<'a> {
    ck: &'a Checkpoint,
}

impl Registry for Table<'_> {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
        self.ck.get(key).map_err(|_| types::Error::UnexpectedTensor)
    }
    fn has(&self, key: &str) -> bool {
        self.ck.has(key)
    }
    fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
        Ok(mlx_widths::Width { bits: 4, group: 32 })
    }
}

/// Upstream: `mlx_checkpoint_test.zig:23  fn floatBytes`.
fn float_bytes(dtype: DType, bytes: &mut [u8], value: f32) {
    for i in 0..bytes.len() / dtype.size() {
        match dtype {
            DType::F32 => bytes[i * 4..][..4].copy_from_slice(&value.to_le_bytes()),
            DType::BF16 => {
                let half = (value.to_bits() >> 16) as u16;
                bytes[i * 2..][..2].copy_from_slice(&half.to_le_bytes());
            }
            DType::F16 => {
                let half = crate::exl3_format::f64_of_f16_rounded(f64::from(value));
                bytes[i * 2..][..2].copy_from_slice(&half.to_le_bytes());
            }
            DType::F64 => {
                // Exact F64 midpoints round to even F32 values 2 and -1; the
                // expected byte tables encode those directly.
                let wide = if value == 2.0 {
                    2.0_f64 + 1.0 / 8_388_608.0
                } else {
                    -1.0_f64 - 1.0 / 16_777_216.0
                };
                bytes[i * 8..][..8].copy_from_slice(&wide.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
}

/// One synthesized tensor plane (upstream's fixture.Entry with owned bytes).
struct Plane {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn entries(planes: &[Plane]) -> Vec<Entry<'_>> {
    planes
        .iter()
        .map(|p| Entry {
            name: &p.name,
            dtype: p.dtype,
            shape: &p.shape,
            bytes: &p.bytes,
        })
        .collect()
}

/// Upstream: `mlx_checkpoint_test.zig:34  fn planes`.
fn planes(out: &mut Vec<Plane>, key: &str, count: Option<usize>, code: u8, table_dtype: DType) {
    let experts = count.unwrap_or(1);
    for suffix in ["weight", "scales", "biases"] {
        let words = suffix == "weight";
        let dtype = if words { DType::U32 } else { table_dtype };
        let columns: usize = if words { 4 } else { 1 };
        let shape = if count.is_some() {
            vec![experts, 2, columns]
        } else {
            vec![2, columns]
        };
        let mut bytes = vec![0u8; experts * 2 * columns * dtype.size()];
        let expert_len = bytes.len() / experts;
        for expert in 0..experts {
            let row = &mut bytes[expert * expert_len..][..expert_len];
            if words {
                let value = code + expert as u8;
                row.fill(value | (value << 4));
            } else {
                float_bytes(dtype, row, if suffix == "scales" { 2.0 } else { -1.0 });
            }
        }
        let dtype_name = match dtype {
            DType::U32 => "U32",
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::F32 => "F32",
            DType::F64 => "F64",
            _ => unreachable!(),
        };
        out.push(Plane {
            name: format!("{key}.{suffix}"),
            dtype: dtype_name,
            shape,
            bytes,
        });
    }
}

/// Upstream: `mlx_checkpoint_test.zig:68  fn device`.
fn device(h: &mlx_dequant::Host<'_>) -> mlx_dequant::Device {
    let buf = |t: &Tensor<'_>| {
        let mut shape = [1usize; tensorfold_safetensors::MAX_RANK];
        shape[..t.shape.len()].copy_from_slice(t.shape);
        types::Buf {
            ptr: t.data.as_ptr() as u64,
            len: t.data.len(),
            dtype: t.dtype,
            rank: t.shape.len() as u8,
            shape,
        }
    };
    mlx_dequant::Device {
        words: buf(&h.words),
        scales: buf(&h.scales),
        biases: buf(&h.biases),
        bits: h.bits,
        group: h.group,
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn expect_mlx_planes(h: &mlx_dequant::Host<'_>, expected_type: DType) {
    let mut scales = vec![0u8; h.scales.data.len()];
    let mut biases = vec![0u8; h.biases.data.len()];
    float_bytes(expected_type, &mut scales, 2.0);
    float_bytes(expected_type, &mut biases, -1.0);
    assert_eq!(h.scales.dtype, expected_type);
    assert_eq!(h.biases.dtype, expected_type);
    assert_eq!(scales.as_slice(), h.scales.data);
    assert_eq!(biases.as_slice(), h.biases.data);
}

fn expect_fused(h: &mlx_dequant::Host<'_>, expected_type: DType, values: &[f64]) {
    expect_mlx_planes(h, expected_type);
    let mut got = vec![0f64; 3 * 4 * 32];
    mlx_dequant::reference(h, &mut got).unwrap();
    for (i, (value, want)) in got.iter().zip(values.iter()).enumerate() {
        assert_eq!(value, want, "i {i}");
    }
}

/// Upstream: `mlx_checkpoint_test.zig:77  fn checkPair`.
fn check_pair(routed_type: DType, shared_type: DType) {
    let dir = TempDir::new("mlx-checkpoint");
    let mut routed_planes = Vec::new();
    let mut shared_planes = Vec::new();
    planes(&mut routed_planes, "projection", None, 1, routed_type);
    for name in ["gate_proj", "up_proj", "down_proj"] {
        planes(
            &mut routed_planes,
            &format!("mlp.switch_mlp.{name}"),
            Some(2),
            1,
            routed_type,
        );
        planes(
            &mut shared_planes,
            &format!("mlp.shared_expert.{name}"),
            None,
            3,
            shared_type,
        );
    }
    checkpoint_fixture::write(
        &dir.0.join("model-01.safetensors"),
        &entries(&routed_planes),
    )
    .unwrap();
    checkpoint_fixture::write(
        &dir.0.join("model-02.safetensors"),
        &entries(&shared_planes),
    )
    .unwrap();
    let ck = Checkpoint::open(&dir.0).unwrap();
    let table = Table { ck: &ck };
    let projection = aggregate::read(&table, "projection").unwrap();
    let aggregate::Host::Mlx(projection) = projection else {
        panic!("projection is not MLX");
    };
    assert_eq!(routed_planes[0].bytes.as_slice(), projection.words.data);
    let projection_host = projection.host();
    let mut projection_values = [0f64; 64];
    mlx_dequant::reference(&projection_host, &mut projection_values).unwrap();
    for value in projection_values {
        assert_eq!(value, 1.0);
    }
    let pv = mlx_dequant::view(&device(&projection_host), false).unwrap();
    assert_eq!(pv.n, 2);
    assert_eq!(pv.k, 32);
    let ex: Experts<'_> = experts::experts(&table, "mlp.").unwrap();
    assert_eq!(ex.count, 3);
    assert!(ex.gated);
    let aggregate::Host::Mlx(fused) = &ex.fused else {
        panic!("fused experts are not MLX");
    };
    let fused_host = fused.host();
    let ev = mlx_dequant::view(&device(&fused_host), true).unwrap();
    assert_eq!(ev.n, 4);
    assert_eq!(ev.k, 32);
    let expected_type = if routed_type == shared_type && convert::table_dtype(routed_type) {
        routed_type
    } else {
        DType::F32
    };
    assert_eq!(fused_host.scales.dtype, expected_type);
    let aggregate::Host::Mlx(down) = &ex.down else {
        panic!("down experts are not MLX");
    };
    let down_host = down.host();
    expect_mlx_planes(&fused_host, expected_type);
    expect_mlx_planes(&down_host, expected_type);
    let values: Vec<f64> = (0..3 * 4 * 32)
        .map(|i| 2.0 * (i / 128) as f64 + 1.0)
        .collect();
    expect_fused(&fused_host, expected_type, &values);
    assert_eq!(ck.unused(), 0);
    drop(ck);
}

/// Upstream: `mlx_checkpoint_test.zig:127`.
#[test]
fn affine_geometry_file_backed_homogeneous_bf16_projection_and_expert_planes_keep_every_byte() {
    check_pair(DType::BF16, DType::BF16);
}

/// Upstream: `mlx_checkpoint_test.zig:131`.
#[test]
fn affine_geometry_file_backed_f32_routed_and_bf16_shared_experts_convert_their_own_planes_exactly()
{
    check_pair(DType::F32, DType::BF16);
}

/// Upstream: `mlx_checkpoint_test.zig:135`.
#[test]
fn affine_geometry_file_backed_bf16_routed_and_f32_shared_experts_convert_their_own_planes_exactly()
{
    check_pair(DType::BF16, DType::F32);
}

/// Upstream: `mlx_checkpoint_test.zig:139`.
#[test]
fn affine_geometry_file_backed_f16_planes_work_in_both_mixed_directions_and_homogeneous_table_dtypes()
 {
    check_pair(DType::F16, DType::BF16);
    check_pair(DType::BF16, DType::F16);
    check_pair(DType::F16, DType::F32);
    check_pair(DType::F32, DType::F16);
    check_pair(DType::F16, DType::F16);
    check_pair(DType::F32, DType::F32);
}

/// Upstream: `mlx_checkpoint_test.zig:148`.
#[test]
fn affine_geometry_file_backed_f64_planes_narrow_through_the_existing_conversion_with_exact_midpoint_rounding()
 {
    check_pair(DType::F64, DType::F64);
    check_pair(DType::F64, DType::BF16);
    check_pair(DType::BF16, DType::F64);
    check_pair(DType::F64, DType::F16);
    check_pair(DType::F16, DType::F64);
    check_pair(DType::F64, DType::F32);
    check_pair(DType::F32, DType::F64);
}
