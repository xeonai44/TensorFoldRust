//! The shared MLX affine module reader: shape checks without storage, and
//! file-backed views of every family's form.
//!
//! Port of `zig/src/core/quant/mlx_affine_test.zig` (141 lines; 5 walks).
//! Labelled adaptations: the no-storage tensor metadata is a local `Meta`
//! implementing the port's `Storage` trait; the file-backed walk reads a
//! temp `model.safetensors` through the ported `Checkpoint` behind a `Store`
//! adapter (upstream's `checkpoint.Checkpoint` has `get` with its own error
//! set) and compares stored bytes directly instead of Wyhash digests; the
//! synthetic payload stream is a deterministic xorshift PRNG in place of
//! `std.Random.DefaultPrng` with the same seeds.

use super::fp8::Store;
use super::mlx_affine::{self, UnexpectedAffineTensor, Want};
use super::mlx_geometry::Storage;
use super::types::{DType, Tensor};
use crate::checkpoint::Checkpoint;
use crate::checkpoint_fixture::{self, Entry};

/// A tensor as the Metal checkpoint describes one: dtype, rank, shape and a
/// byte count, no storage (`mlx_affine_test.zig:11`).
#[derive(Clone)]
struct Meta {
    dtype: DType,
    rank: usize,
    shape: [usize; 5],
    bytes: usize,
}

fn meta(dtype: DType, dims: &[usize]) -> Meta {
    let mut shape = [1usize; 5];
    let mut bytes = dtype.size();
    for (i, &n) in dims.iter().enumerate() {
        shape[i] = n;
        bytes *= n;
    }
    Meta {
        dtype,
        rank: dims.len(),
        shape,
        bytes,
    }
}

impl Storage for Meta {
    fn rank(&self) -> usize {
        self.rank
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn length(&self) -> usize {
        self.bytes
    }
    fn exact_length(&self) -> bool {
        true
    }
}

fn accept(
    w: Meta,
    s: Meta,
    b: Meta,
    stack: usize,
    n: usize,
    k: usize,
) -> Result<(), UnexpectedAffineTensor> {
    mlx_affine::check(
        w,
        s,
        b,
        Want {
            stack,
            n,
            k,
            bits: None,
            group: None,
        },
    )
    .map(|_| ())
}

/// Upstream: `mlx_affine_test.zig:28  test "affine module: expert axes cannot be replaced by equal element counts"`.
#[test]
fn expert_axes_cannot_be_replaced_by_equal_element_counts() {
    let w = meta(DType::U32, &[4, 16, 8]);
    let s = meta(DType::BF16, &[4, 16, 1]);
    accept(w.clone(), s.clone(), s.clone(), 4, 16, 128).unwrap();
    assert_eq!(
        accept(
            meta(DType::U32, &[2, 32, 8]),
            s.clone(),
            s.clone(),
            4,
            16,
            128
        ),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        accept(
            w.clone(),
            meta(DType::BF16, &[2, 32, 1]),
            s.clone(),
            4,
            16,
            128
        ),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        accept(
            w.clone(),
            s.clone(),
            meta(DType::BF16, &[2, 32, 1]),
            4,
            16,
            128
        ),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        accept(w, meta(DType::BF16, &[64, 1]), s, 4, 16, 128),
        Err(UnexpectedAffineTensor)
    );
}

/// Upstream: `mlx_affine_test.zig:39  test "affine module: invalid rank, bytes and packed widths return the named error without traps"`.
#[test]
fn invalid_rank_bytes_and_packed_widths_return_the_named_error_without_traps() {
    let mut w = meta(DType::U32, &[4, 16, 8]);
    let s = meta(DType::BF16, &[4, 16, 1]);
    for rank in [0usize, 1, 2, 4, usize::MAX] {
        w.rank = rank;
        assert_eq!(
            accept(w.clone(), s.clone(), s.clone(), 4, 16, 128),
            Err(UnexpectedAffineTensor)
        );
    }
    w = meta(DType::U32, &[4, 16, 8]);
    w.bytes += 1;
    assert_eq!(
        accept(w, s.clone(), s.clone(), 4, 16, 128),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        accept(
            meta(DType::U32, &[4, 16, 4096]),
            s.clone(),
            s.clone(),
            4,
            16,
            128
        ),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        accept(
            meta(DType::U32, &[1, 8, 16]),
            meta(DType::BF16, &[8, 1]),
            meta(DType::BF16, &[8, 1]),
            1,
            8,
            64
        ),
        Err(UnexpectedAffineTensor)
    );
    let dense = mlx_affine::check(
        meta(DType::U32, &[8, 16]),
        meta(DType::BF16, &[8, 1]),
        meta(DType::BF16, &[8, 1]),
        Want::new(8, 64),
    )
    .unwrap();
    assert_eq!(dense.bits, 8);
    assert_eq!(dense.group, 64);
}

/// Upstream: `mlx_affine_test.zig:58  test "affine module: a fixed width refuses shapes of another, a table off by one group, and fp16 tables"`.
#[test]
fn a_fixed_width_refuses_shapes_of_another_a_table_off_by_one_group_and_fp16_tables() {
    let w = meta(DType::U32, &[8, 16]);
    let s = meta(DType::BF16, &[8, 2]);
    let fixed = |bits: Option<u8>, group: Option<usize>| Want {
        stack: 1,
        n: 8,
        k: 128,
        bits,
        group,
    };
    mlx_affine::check(w.clone(), s.clone(), s.clone(), fixed(Some(4), Some(64))).unwrap();
    assert_eq!(
        mlx_affine::check(w.clone(), s.clone(), s.clone(), fixed(Some(8), Some(64))).err(),
        Some(UnexpectedAffineTensor)
    );
    assert_eq!(
        mlx_affine::check(w.clone(), s.clone(), s.clone(), fixed(Some(4), Some(32))).err(),
        Some(UnexpectedAffineTensor)
    );
    let extra = meta(DType::BF16, &[8, 3]);
    assert_eq!(
        mlx_affine::check(
            w.clone(),
            extra.clone(),
            extra.clone(),
            fixed(Some(4), Some(64))
        )
        .err(),
        Some(UnexpectedAffineTensor)
    );
    assert_eq!(
        mlx_affine::check(w.clone(), extra.clone(), extra.clone(), fixed(None, None)).err(),
        Some(UnexpectedAffineTensor)
    );
    let half = meta(DType::F16, &[8, 2]);
    assert_eq!(
        mlx_affine::check(w.clone(), half.clone(), s.clone(), fixed(None, None)).err(),
        Some(UnexpectedAffineTensor)
    );
    assert_eq!(
        mlx_affine::check(w, s, half, fixed(Some(4), Some(64))).err(),
        Some(UnexpectedAffineTensor)
    );
}

/// Upstream: `mlx_affine_test.zig:74  test "affine module: dims are the stored shapes, a stack of one is rank 2, uneven K is refused"`.
#[test]
fn dims_are_the_stored_shapes_a_stack_of_one_is_rank_2_uneven_k_is_refused() {
    let one = mlx_affine::dims(Want::new(6, 192), 3, 64).unwrap();
    assert_eq!(one.rank, 2);
    assert_eq!(&one.words[..2], &[6, 18]);
    assert_eq!(&one.tables[..2], &[6, 3]);
    let stack = mlx_affine::dims(
        Want {
            stack: 5,
            ..Want::new(6, 128)
        },
        8,
        32,
    )
    .unwrap();
    assert_eq!(&stack.words[..3], &[5, 6, 32]);
    assert_eq!(&stack.tables[..3], &[5, 6, 4]);
    assert_eq!(
        mlx_affine::dims(Want::new(6, 96), 4, 64),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        mlx_affine::dims(Want::new(6, 40), 3, 8),
        Err(UnexpectedAffineTensor)
    );
    assert_eq!(
        mlx_affine::dims(
            Want {
                stack: 0,
                ..Want::new(6, 64)
            },
            4,
            64
        ),
        Err(UnexpectedAffineTensor)
    );
}

/// One family's module form: its name, stack, [n, k], the width the file
/// stores and the width the family fixes (`mlx_affine_test.zig:88`).
struct Form {
    name: &'static str,
    stack: usize,
    n: usize,
    k: usize,
    bits: u8,
    group: usize,
    fixed: bool,
}

const FORMS: [Form; 7] = [
    Form {
        name: "language_model.model.layers.0.mlp.gate_proj",
        stack: 1,
        n: 8,
        k: 128,
        bits: 4,
        group: 64,
        fixed: true,
    }, // qwen3_5
    Form {
        name: "model.layers.1.feed_forward.switch_mlp.up_proj",
        stack: 4,
        n: 8,
        k: 128,
        bits: 6,
        group: 64,
        fixed: true,
    }, // lfm2_moe
    Form {
        name: "model.layers.2.self_attn.gate_proj",
        stack: 1,
        n: 16,
        k: 64,
        bits: 8,
        group: 32,
        fixed: true,
    }, // lfm3
    Form {
        name: "model.layers.3.mlp.switch_mlp.gate_up_proj",
        stack: 8,
        n: 16,
        k: 256,
        bits: 2,
        group: 128,
        fixed: false,
    }, // minimax_m3
    Form {
        name: "model.layers.4.moe.down_proj",
        stack: 1,
        n: 8,
        k: 192,
        bits: 3,
        group: 64,
        fixed: false,
    }, // step5
    Form {
        name: "model.layers.5.eh_proj",
        stack: 1,
        n: 8,
        k: 320,
        bits: 5,
        group: 64,
        fixed: false,
    }, // step5 mtp
    Form {
        name: "model.layers.6.self_attn.o_proj",
        stack: 1,
        n: 8,
        k: 256,
        bits: 8,
        group: 64,
        fixed: true,
    }, // spark25
];

fn payload(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in &mut out {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 32) as u8;
    }
    out
}

struct Ck<'a>(&'a Checkpoint);

impl Store for Ck<'_> {
    fn get(&self, name: &str) -> Result<Tensor<'_>, super::types::Error> {
        self.0
            .get(name)
            .map_err(|_| super::types::Error::UnexpectedTensor)
    }
}

/// Upstream: `mlx_affine_test.zig:121  test "affine module: file-backed views of each family's form keep the stored bytes, shapes and dtypes"`.
#[test]
fn file_backed_views_of_each_familys_form_keep_the_stored_bytes_shapes_and_dtypes() {
    let mut names: Vec<String> = Vec::new();
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for (i, f) in FORMS.iter().enumerate() {
        let d = mlx_affine::dims(
            Want {
                stack: f.stack,
                n: f.n,
                k: f.k,
                bits: None,
                group: None,
            },
            f.bits as usize,
            f.group,
        )
        .unwrap();
        for (j, suffix) in ["weight", "scales", "biases"].iter().enumerate() {
            let words = j == 0;
            let shape = if words {
                d.words[..d.rank].to_vec()
            } else {
                d.tables[..d.rank].to_vec()
            };
            let mut len: usize = if words { 4 } else { 2 };
            for n in &shape {
                len *= n;
            }
            names.push(format!("{}.{}", f.name, suffix));
            shapes.push(shape);
            payloads.push(payload(len, (3 * i + j) as u64));
        }
    }
    let entries: Vec<Entry<'_>> = (0..names.len())
        .map(|k| Entry {
            name: &names[k],
            dtype: if k % 3 == 0 { "U32" } else { "BF16" },
            shape: &shapes[k],
            bytes: &payloads[k],
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("tf-mlx-affine-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    checkpoint_fixture::write(&path, &entries).unwrap();
    let ck = Checkpoint::open(&dir).unwrap();
    for (i, f) in FORMS.iter().enumerate() {
        let want = if f.fixed {
            Want {
                stack: f.stack,
                n: f.n,
                k: f.k,
                bits: Some(f.bits),
                group: Some(f.group),
            }
        } else {
            Want {
                stack: f.stack,
                n: f.n,
                k: f.k,
                bits: None,
                group: None,
            }
        };
        let store = Ck(&ck);
        let t = mlx_affine::read(&store, f.name, want).unwrap();
        assert_eq!(f.bits, t.bits);
        assert_eq!(f.group, t.group);
        let tensors = [t.weight, t.scales, t.biases];
        for (j, tensor) in tensors.iter().enumerate() {
            let written = 3 * i + j;
            assert_eq!(payloads[written].as_slice(), tensor.data);
            assert_eq!(shapes[written].as_slice(), tensor.shape);
            assert_eq!(if j == 0 { DType::U32 } else { DType::BF16 }, tensor.dtype);
        }
    }
    let _ = ck;
    let _ = std::fs::remove_dir_all(&dir);
}
