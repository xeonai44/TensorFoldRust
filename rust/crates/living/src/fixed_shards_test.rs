//! Learned offset groups stay bit-exact through the real affine shard
//! writer, reopening and another save.
//!
//! Port of `zig/src/living_fixed_shards_test.zig` (102 lines) and the
//! affine-writer parity walk of `zig/src/living_shards_test.zig` (36 lines).

use crate::affine;
use crate::families;
use crate::family::{Family, Layers, Layout};
use crate::pocket_round;
use crate::restart_fixture::TempDir;
use crate::shards::{HostCore, Io};
use tensorfold_core::shard_edit::New;
use tensorfold_core::{DType, SafeTensors};

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn word_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn half_bytes(halves: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(halves.len() * 2);
    for h in halves {
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn read_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// Upstream `living_fixed_shards_test.zig:11  fn check`.
fn check(f: Family) {
    let tmp = TempDir::new("living-fixed-shards");
    let dir = tmp.path().to_path_buf();
    let dir = dir.as_path();
    let path = dir.join("model.safetensors");
    let d = f.quant.group;
    let own = d;
    let n = f.neurons * d;
    let base = f.expert_base(0);
    let mut projs: Vec<&str> = f.names.inputs.to_vec();
    projs.push(f.names.output);

    let words = vec![0x7654_3210u32; own * d / 8];
    let scales = vec![0x3b80u16; own];
    let biases = vec![0xbb80u16; own];
    let word_bytes = word_bytes(&words);
    let scale_bytes = half_bytes(&scales);
    let bias_bytes = half_bytes(&biases);
    let shape_weight = [own, d / 8];
    let shape_affine = [own, 1];
    let mut names: Vec<String> = Vec::new();
    let mut shapes: Vec<[usize; 2]> = Vec::new();
    let mut datas: Vec<&[u8]> = Vec::new();
    for proj in &projs {
        names.push(format!("{base}{proj}.weight"));
        shapes.push(shape_weight);
        datas.push(&word_bytes);
        names.push(format!("{base}{proj}.scales"));
        shapes.push(shape_affine);
        datas.push(&scale_bytes);
        names.push(format!("{base}{proj}.biases"));
        shapes.push(shape_affine);
        datas.push(&bias_bytes);
    }
    let tensors: Vec<New<'_>> = (0..names.len())
        .map(|i| New {
            name: &names[i],
            dtype: if i % 3 == 0 { DType::U32 } else { DType::BF16 },
            shape: &shapes[i],
            bytes: datas[i],
        })
        .collect();
    tensorfold_core::shard_edit::create(&path, &[], &tensors).expect("create shard");

    let config = format!("{{\"{}\":{own}}}", f.keys.width);
    let text = match f.keys.scope {
        Some(scope) => format!("{{\"{scope}\":{config}}}"),
        None => config,
    };
    std::fs::write(dir.join("config.json"), text).expect("config");

    let mut down = vec![0f32; n];
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for p in 0..f.names.inputs.len() {
        let mut x = vec![0f32; n];
        for (i, v) in x.iter_mut().enumerate() {
            let base_v = -1499.9329f32 + 47.0843f32 * ((i % d) as f32) / ((d - 1) as f32);
            *v = base_v * if p == 0 { 1.0 } else { -1.0 };
        }
        inputs.push(x);
    }
    for (i, v) in down.iter_mut().enumerate() {
        *v = 1499.9329f32 - 47.0843f32 * (((i / d) % d) as f32) / ((d - 1) as f32);
    }
    if f.neuron.inputs() == 2 {
        let (gate, rest) = inputs.split_at_mut(1);
        pocket_round::layer(&f, d, f.neurons, &mut gate[0], &mut rest[0], &mut down)
            .expect("round layer");
    } else {
        pocket_round::layer(&f, d, f.neurons, &mut [], &mut inputs[0], &mut down)
            .expect("round layer");
    }
    let expected: Vec<Vec<f32>> = inputs.clone();
    let down0 = down.clone();
    let mut has = Layers::empty();
    has.set(0);
    let layout = Layout::from_experts(d, own, 1, has);
    {
        let mut refs: Vec<&mut [f32]> = inputs.iter_mut().map(Vec::as_mut_slice).collect();
        Io::<HostCore>::write(dir, &f, layout, &[0], f.neurons, &mut refs, &mut down)
            .expect("write");
    }
    for (x, want) in inputs.iter().zip(&expected) {
        assert!(bits_eq(x, want), "{base}: input changed");
    }
    assert!(bits_eq(&down, &down0), "{base}: down changed");

    {
        let bytes = std::fs::read(&path).expect("read shard");
        let st = SafeTensors::parse(&bytes).expect("parse shard");
        for (p, proj) in projs.iter().enumerate() {
            let wt = st
                .get(&format!("{base}{proj}.weight"))
                .expect("weight tensor");
            let st_ = st
                .get(&format!("{base}{proj}.scales"))
                .expect("scales tensor");
            let bt = st
                .get(&format!("{base}{proj}.biases"))
                .expect("biases tensor");
            let w = read_words(wt.data);
            let s = read_u16s(st_.data);
            let b = read_u16s(bt.data);
            let input = p < inputs.len();
            let cols = if input { d } else { own + f.neurons };
            let rows = if input { own + f.neurons } else { d };
            for r in 0..rows {
                let mut ws = vec![0u32; cols / 8];
                let mut ss = vec![0u16; cols / d];
                let mut bs = vec![0u16; cols / d];
                let w_at = r * cols / 2;
                let g_at = r * (cols / d) * 2;
                ws.copy_from_slice(&w[w_at / 4..][..cols / 8]);
                ss.copy_from_slice(&s[g_at / 2..][..cols / d]);
                bs.copy_from_slice(&b[g_at / 2..][..cols / d]);
                // The original expert's every word and BF16 pair is preserved.
                if !input || r < own {
                    let count = if input { cols / 8 } else { own / 8 };
                    assert_eq!(&words[..count], &ws[..count], "{base}: words row {r}");
                    let groups = if input { cols / d } else { own / d };
                    assert_eq!(&scales[..groups], &ss[..groups], "{base}: scales row {r}");
                    assert_eq!(&biases[..groups], &bs[..groups], "{base}: biases row {r}");
                }
                let mut row = vec![0f32; cols];
                affine::dequantize(f.quant, &ws, &ss, &bs, &mut row);
                if input && r >= own {
                    assert!(
                        bits_eq(&row[..d], &expected[p][(r - own) * d..][..d]),
                        "{base}: learned input row {r}"
                    );
                } else if !input {
                    for (k, v) in row[own..].iter().enumerate() {
                        assert_eq!(
                            down0[k * d + r].to_bits(),
                            v.to_bits(),
                            "{base}: output col {k} row {r}"
                        );
                    }
                }
            }
        }
    }
    let first = std::fs::read(&path).expect("first");
    {
        let mut refs: Vec<&mut [f32]> = inputs.iter_mut().map(Vec::as_mut_slice).collect();
        Io::<HostCore>::write(dir, &f, layout, &[0], f.neurons, &mut refs, &mut down)
            .expect("write again");
    }
    let again = std::fs::read(&path).expect("again");
    assert_eq!(first, again, "{base}: save not a fixed point");
}

/// Upstream: `living_fixed_shards_test.zig:95  test "learned fixed point:
/// every descriptor's offset groups survive save reopen and save with
/// original bytes intact"`.
#[test]
fn learned_fixed_point_every_descriptors_offset_groups_survive_save_reopen_and_save_with_original_bytes_intact()
 {
    for f in families::ALL {
        check(f);
    }
}

/// A deterministic stand-in for Zig's seeded `Random.DefaultPrng`.
struct Rng(u64);

impl Rng {
    fn float(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.float().max(f32::MIN_POSITIVE);
        let u2 = self.float();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// Upstream: `living_shards_test.zig:13  test "living's affine writer at 4
/// bits in groups of 64 writes the very codes, scales and biases
/// affine4_host does"`.
#[test]
fn livings_affine_writer_at_4_bits_in_groups_of_64_writes_the_very_codes_scales_and_biases_affine4_host_does()
 {
    let q = crate::family::Quant { bits: 4, group: 64 };
    let mut rng = Rng(3);
    let mut values = [0f32; 8 * 64];
    for (i, v) in values.iter_mut().enumerate() {
        *v = if i / 64 == 5 {
            0.125
        } else {
            rng.normal() * 0.07
        };
    }
    let mut w1 = [0u32; 8 * 64 / 8];
    let mut w2 = [0u32; 8 * 64 / 8];
    let mut s1 = [0u16; 8];
    let mut s2 = [0u16; 8];
    let mut b1 = [0u16; 8];
    let mut b2 = [0u16; 8];
    tensorfold_core::affine4_host::quantize(&values, &mut w1, &mut s1, &mut b1);
    affine::quantize(q, &values, &mut w2, &mut s2, &mut b2);
    assert_eq!(&w1[..], &w2[..]);
    assert_eq!(&s1[..], &s2[..]);
    assert_eq!(&b1[..], &b2[..]);
    let mut o1 = [0f32; 8 * 64];
    let mut o2 = [0f32; 8 * 64];
    tensorfold_core::affine4_host::dequantize(&w1, &s1, &b1, &mut o1);
    affine::dequantize(q, &w2, &s2, &b2, &mut o2);
    assert_eq!(
        o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        o2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}
