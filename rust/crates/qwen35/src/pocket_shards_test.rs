//! The pocket in a Qwen3.5-shaped folder: the first write widens every dense
//! MLP, a later one lands in place, and the widened reader reads it back.
//!
//! Port of `zig/src/families/qwen3_5/pocket_shards_test.zig:75` (1 walk).

use std::fs;
use std::path::{Path, PathBuf};

use tensorfold_core::checkpoint::{Checkpoint, OpenError};
use tensorfold_core::safetensors::{DType, SafeTensors};
use tensorfold_core::save_guard;
use tensorfold_core::shard_edit::{self, New, Replacement};
use tensorfold_living::affine;
use tensorfold_living::families::QWEN3_5;
use tensorfold_living::family::{Layers, Layout, Quant};
use tensorfold_living::neuron;
use tensorfold_living::pocket_round;
use tensorfold_living::shards::{self, HostCore, ShardCore, WriteError};

use crate::cuda_wide;

const D: usize = 64; // hidden
const OWN: usize = 128; // two group-64 chunks
const NEURONS: usize = 64;
const WIDE: usize = OWN + NEURONS;
const LAYERS: usize = 3;
const BITS: usize = 4;
const GROUP: usize = 64;

fn temp_dir() -> PathBuf {
    let base = std::env::temp_dir();
    let unique = format!(
        "tf-qwen35-pocket-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = base.join(unique);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn float(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.float().max(f32::MIN_POSITIVE);
        let u2 = self.float();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

struct Expert {
    w: [Vec<u32>; 3],
    s: [Vec<u16>; 3],
    b: [Vec<u16>; 3],
}

impl Expert {
    fn init(r: &mut Rng) -> Expert {
        let values = OWN * D;
        let mut e = Expert {
            w: [Vec::new(), Vec::new(), Vec::new()],
            s: [Vec::new(), Vec::new(), Vec::new()],
            b: [Vec::new(), Vec::new(), Vec::new()],
        };
        for p in 0..3 {
            e.w[p] = (0..values * BITS / 32).map(|_| r.next() as u32).collect();
            e.s[p] = (0..values / GROUP)
                .map(|_| affine::bf16of(0.01 + r.float() * 0.01))
                .collect();
            e.b[p] = vec![affine::bf16of(-0.08); values / GROUP];
        }
        e
    }

    fn tensors(&self, base: &str, out: &mut Vec<OwnedTensor>) {
        let projs = ["gate_proj", "up_proj", "down_proj"];
        for (p, proj) in projs.iter().enumerate() {
            let rows = if p < 2 { OWN } else { D };
            let cols = if p < 2 { D } else { OWN };
            out.push(OwnedTensor {
                name: format!("{base}{proj}.weight"),
                dtype: DType::U32,
                shape: vec![rows, cols * BITS / 32],
                bytes: u32_bytes(&self.w[p]),
            });
            out.push(OwnedTensor {
                name: format!("{base}{proj}.scales"),
                dtype: DType::BF16,
                shape: vec![rows, cols / GROUP],
                bytes: u16_bytes(&self.s[p]),
            });
            out.push(OwnedTensor {
                name: format!("{base}{proj}.biases"),
                dtype: DType::BF16,
                shape: vec![rows, cols / GROUP],
                bytes: u16_bytes(&self.b[p]),
            });
        }
    }
}

struct OwnedTensor {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u16_bytes(xs: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn row_of(file: &SafeTensors<'_>, name: &str, r: usize, cols: usize, out: &mut [f32]) {
    let w = file.get(&format!("{name}.weight")).unwrap();
    let s = file.get(&format!("{name}.scales")).unwrap();
    let b = file.get(&format!("{name}.biases")).unwrap();
    let nw = cols * BITS / 32;
    let ng = cols / GROUP;
    let wa: Vec<u32> = w.data[r * nw * 4..][..nw * 4]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let sa: Vec<u16> = s.data[r * ng * 2..][..ng * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let ba: Vec<u16> = b.data[r * ng * 2..][..ng * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    affine::dequantize(Quant { bits: 4, group: 64 }, &wa, &sa, &ba, out);
}

struct PartialCore;

impl ShardCore for PartialCore {
    fn config_int_in(
        dir: &Path,
        scope: Option<&str>,
        key: &str,
    ) -> Result<Option<i64>, WriteError> {
        HostCore::config_int_in(dir, scope, key)
    }
    fn set_config_in(
        dir: &Path,
        scope: Option<&str>,
        ints: &[(&str, i64)],
    ) -> Result<(), WriteError> {
        HostCore::set_config_in(dir, scope, ints)
    }
    fn grow(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), WriteError> {
        HostCore::grow(dir, edits)?;
        Err(WriteError::Core("InjectedPartialWrite".to_string()))
    }
    fn overwrite(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), WriteError> {
        HostCore::overwrite(dir, &edits[..3])?;
        Err(WriteError::Core("InjectedPartialWrite".to_string()))
    }
    fn rewrite(path: &Path, edits: &[Replacement<'_>]) -> Result<i64, WriteError> {
        HostCore::rewrite(path, edits)
    }
    fn save_guard_begin(dir: &Path) -> Result<(), WriteError> {
        HostCore::save_guard_begin(dir)
    }
    fn save_guard_finish(dir: &Path) -> Result<(), WriteError> {
        HostCore::save_guard_finish(dir)
    }
}

/// Upstream: `pocket_shards_test.zig:75  test "Trainer admission: dense
/// group-64 save reopen preserves base bytes and exactly the judged gate up
/// down rows"`.
#[test]
fn trainer_admission_dense_group_64_save_reopen_preserves_base_bytes_and_judged_rows() {
    let dir = temp_dir();
    let mut prng = Rng(11);
    let r = &mut prng;
    let experts: Vec<Expert> = (0..LAYERS).map(|_| Expert::init(r)).collect();
    let gate_w: Vec<u32> = (0..D * BITS / 32)
        .map(|i| 0x1234_5678u32.wrapping_add((i as u32).wrapping_mul(0x9e37_79b9)))
        .collect();
    let one = vec![affine::bf16of(0.5); D / GROUP];
    let mut lists: [Vec<OwnedTensor>; 2] = [Vec::new(), Vec::new()];
    let mut index = String::from(r#"{"metadata":{"total_size":1},"weight_map":{"#);
    let mut first = true;
    for (l, expert) in experts.iter().enumerate() {
        let shard = usize::from(l >= 2);
        let base = QWEN3_5.expert_base(l);
        expert.tensors(&base, &mut lists[shard]);
        let gate_name = format!(
            "{}shared_expert_gate",
            &base[..base.len() - "mlp.".len()]
        );
        lists[shard].push(OwnedTensor {
            name: format!("{gate_name}.weight"),
            dtype: DType::U32,
            shape: vec![1, D * BITS / 32],
            bytes: u32_bytes(&gate_w),
        });
        lists[shard].push(OwnedTensor {
            name: format!("{gate_name}.scales"),
            dtype: DType::BF16,
            shape: vec![1, D / GROUP],
            bytes: u16_bytes(&one),
        });
    }
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    for (name, list) in names.iter().zip(lists.iter()) {
        let news: Vec<New<'_>> = list
            .iter()
            .map(|t| New {
                name: &t.name,
                dtype: t.dtype,
                shape: &t.shape,
                bytes: &t.bytes,
            })
            .collect();
        shard_edit::create(&dir.join(name), &[("format", "mlx")], &news).unwrap();
        for t in list {
            if !first {
                index.push(',');
            }
            first = false;
            index.push_str(&format!(r#""{}":"{}""#, t.name, name));
        }
    }
    index.push_str("}}");
    fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    fs::write(
        dir.join("config.json"),
        concat!(
            r#"{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"#,
            r#""text_config":{"hidden_size":64,"num_hidden_layers":3,"intermediate_size":128}}"#,
        ),
    )
    .unwrap();
    let _text_value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let f = QWEN3_5;
    let mut all = Layers::empty();
    for l in 0..LAYERS {
        all.set(l);
    }
    let lay = Layout::from_experts(D, OWN, LAYERS, all);
    assert_eq!(lay.width, OWN);
    assert_eq!(lay.list(lay.learn), vec![0, 1]);
    let n = NEURONS * D;
    let mut gate = vec![0f32; 2 * n];
    let mut up = vec![0f32; 2 * n];
    let mut down = vec![0f32; 2 * n];
    for j in 0..2 {
        let u: Vec<f32> = (0..D).map(|_| r.normal() * 0.05).collect();
        neuron::gate_row(f.neuron.sharp, &u, &mut gate[j * n..][..D]);
        neuron::up_row(f.neuron.sharp, &u, &mut up[j * n..][..D]);
        for v in &mut down[j * n..][..D] {
            *v = r.normal() * 0.2;
        }
    }
    let asked_up = up.clone();
    for j in 0..2 {
        let (g, u, d) = (
            &mut gate[j * n..][..n],
            &mut up[j * n..][..n],
            &mut down[j * n..][..n],
        );
        pocket_round::layer(&f, D, NEURONS, g, u, d).unwrap();
    }
    let judged_gate = gate.clone();
    let judged_up = up.clone();
    let judged_down = down.clone();
    let _ = shards::Io::<HostCore>::write(
        &dir,
        &f,
        lay,
        &[0, 1],
        NEURONS,
        &mut [&mut gate, &mut up],
        &mut down,
    )
    .unwrap();
    assert_eq!(judged_gate, gate);
    assert_eq!(judged_up, up);
    assert_eq!(judged_down, down);
    assert_eq!(
        shard_edit::config_int_in(&dir, Some("text_config"), "intermediate_size").unwrap(),
        Some(WIDE as i64)
    );
    assert_eq!(
        shard_edit::config_int_in(&dir, Some("text_config"), "tensorfold_learned_neurons")
            .unwrap(),
        Some(NEURONS as i64)
    );
    assert_eq!(
        shard_edit::config_int(&dir, "tensorfold_learned_neurons").unwrap(),
        None
    );
    assert_eq!(shard_edit::config_int(&dir, "intermediate_size").unwrap(), None);
    for (got, want) in up.iter().zip(asked_up.iter()) {
        assert!((got - want).abs() <= 0.01);
    }
    let mut row = vec![0f32; WIDE];
    let mut sizes = [0u64; 2];
    for (i, name) in names.iter().enumerate() {
        let bytes = fs::read(dir.join(name)).unwrap();
        sizes[i] = bytes.len() as u64;
        let file = SafeTensors::parse(&bytes).unwrap();
        for l in 0..LAYERS {
            if (l < 2) != (i == 0) {
                continue;
            }
            let base = QWEN3_5.expert_base(l);
            let e = &experts[l];
            for (p, proj) in ["gate_proj", "up_proj"].iter().enumerate() {
                let name_p = format!("{base}{proj}");
                let w = file.get(&format!("{name_p}.weight")).unwrap();
                assert!(w.is(DType::U32, &[WIDE, D * BITS / 32]));
                assert!(file
                    .get(&format!("{name_p}.scales"))
                    .unwrap()
                    .is(DType::BF16, &[WIDE, D / GROUP]));
                let e_bytes = u32_bytes(&e.w[p]);
                assert_eq!(&e_bytes[..OWN * D * BITS / 8], &w.data[..OWN * D * BITS / 8]);
                for k in 0..NEURONS {
                    row_of(&file, &name_p, OWN + k, D, &mut row[..D]);
                    let zero = vec![0f32; D];
                    let want: &[f32] = if l < 2 {
                        let source = if p == 0 { &gate } else { &up };
                        &source[l * n + k * D..][..D]
                    } else {
                        &zero
                    };
                    assert_eq!(want, &row[..D]);
                }
            }
            let name_d = format!("{base}down_proj");
            let dw = file.get(&format!("{name_d}.weight")).unwrap();
            assert!(dw.is(DType::U32, &[D, WIDE * BITS / 32]));
            let e_bytes = u32_bytes(&e.w[2]);
            for o in 0..D {
                assert_eq!(
                    &e_bytes[o * OWN * BITS / 8..][..OWN * BITS / 8],
                    &dw.data[o * WIDE * BITS / 8..][..OWN * BITS / 8]
                );
                row_of(&file, &name_d, o, WIDE, &mut row);
                for k in 0..NEURONS {
                    let want = if l < 2 { down[l * n + k * D + o] } else { 0.0 };
                    assert_eq!(want, row[OWN + k]);
                }
            }
            let gate_name = format!(
                "{}shared_expert_gate",
                &base[..base.len() - "mlp.".len()]
            );
            let g = file.get(&format!("{gate_name}.weight")).unwrap();
            assert_eq!(u32_bytes(&gate_w), g.data);
        }
    }
    // The owned loader reads the saved gate/up rows and transposed down
    // columns exactly as judged.
    {
        let ck = Checkpoint::open(&dir).unwrap();
        let mut restored = vec![0f32; NEURONS * D];
        for layer in 0..2 {
            let base = QWEN3_5.expert_base(layer);
            for (projection, name) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let (rows, cols) = if projection < 2 { (OWN, D) } else { (D, OWN) };
                cuda_wide::read(&ck, &base, name, rows, cols, &mut restored).unwrap();
                let expected: &[f32] = if projection == 0 {
                    &judged_gate[layer * n..][..n]
                } else if projection == 1 {
                    &judged_up[layer * n..][..n]
                } else {
                    &judged_down[layer * n..][..n]
                };
                assert_eq!(expected, &restored[..]);
            }
        }
    }
    // a second neuron at layer 1: written in place, nothing grows, the first
    // neurons stay
    let u_next: Vec<f32> = (0..D).map(|_| r.normal() * 0.05).collect();
    neuron::gate_row(f.neuron.sharp, &u_next, &mut gate[n + D..][..D]);
    neuron::up_row(f.neuron.sharp, &u_next, &mut up[n + D..][..D]);
    for v in &mut down[n + D..][..D] {
        *v = r.normal() * 0.2;
    }
    let first_gate: Vec<f32> = gate[n..][..D].to_vec();
    let _ = shards::Io::<HostCore>::write(
        &dir,
        &f,
        lay,
        &[0, 1],
        NEURONS,
        &mut [&mut gate, &mut up],
        &mut down,
    )
    .unwrap();
    for (name, size) in names.iter().zip(sizes) {
        assert_eq!(size, fs::metadata(dir.join(name)).unwrap().len());
    }
    assert_eq!(first_gate, &gate[n..][..D]);
    {
        let bytes = fs::read(dir.join(names[0])).unwrap();
        let file = SafeTensors::parse(&bytes).unwrap();
        row_of(
            &file,
            "language_model.model.layers.1.mlp.up_proj",
            OWN + 1,
            D,
            &mut row[..D],
        );
        assert_eq!(&up[n + D..][..D], &row[..D]);
    }
    // a pocket of another width is refused
    let err = shards::Io::<HostCore>::write(
        &dir,
        &f,
        lay,
        &[0, 1],
        2 * NEURONS,
        &mut [&mut gate, &mut up],
        &mut down,
    );
    assert!(matches!(err, Err(WriteError::PocketOfAnotherSize)), "{err:?}");
    // An actual in-place shard write succeeds before the writer throws; a new
    // load must remain closed.
    let before_partial = fs::read(dir.join(names[0])).unwrap();
    gate[0] += 1.0;
    let partial = shards::Io::<PartialCore>::write(
        &dir,
        &f,
        lay,
        &[0, 1],
        NEURONS,
        &mut [&mut gate, &mut up],
        &mut down,
    );
    assert!(
        matches!(&partial, Err(WriteError::Core(m)) if m == "InjectedPartialWrite"),
        "{partial:?}"
    );
    let after_partial = fs::read(dir.join(names[0])).unwrap();
    assert_ne!(before_partial, after_partial);
    assert!(dir.join(save_guard::NAME).exists());
    assert!(matches!(
        Checkpoint::open(&dir),
        Err(OpenError::CheckpointSaveUncertain)
    ));
    let _ = shards::Io::<HostCore>::write_pending(
        &dir,
        &f,
        lay,
        &[0, 1],
        NEURONS,
        &mut [&mut gate, &mut up],
        &mut down,
    )
    .unwrap();
    assert!(matches!(
        Checkpoint::open(&dir),
        Err(OpenError::CheckpointSaveUncertain)
    ));
    save_guard::finish(&dir).unwrap();
    let reopened = Checkpoint::open(&dir).unwrap();
    drop(reopened);
    let _ = fs::remove_dir_all(&dir);
}
