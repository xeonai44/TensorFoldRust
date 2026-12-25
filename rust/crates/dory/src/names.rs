//! Dory's checkpoint tensors by name, each checked for dtype and shape before
//! any upload; nothing may be left over.
//!
//! Port of `zig/src/families/dory/names.zig` (275 lines). The test-only
//! safetensors writer mirrors the upstream helper over a temporary directory.

use crate::config::{Config, Kind, Quant};
use std::collections::HashSet;
use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::modelopt::Why;
use tensorfold_core::modelopt_part::{self, Act, Kind as PartKind, Scalars, Want};
use tensorfold_safetensors::{DType, Tensor};

/// A projection [n, k] as stored: NVFP4 codes a 2 and scales a 16, MXFP8 codes
/// with u8 scales a 32, or bf16.
#[derive(Clone, Debug)]
pub struct Proj<'a> {
    pub w: Tensor<'a>,
    pub blocks: Option<Tensor<'a>>, // NVFP4's or MXFP8's weight_scale
    pub scale: f32,                 // NVFP4's weight_scale_2; 1 for MXFP8 and bf16
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Debug)]
pub struct Attn<'a> {
    pub alpha: Tensor<'a>,
    pub q: Proj<'a>,
    pub k: Proj<'a>,
    pub v: Proj<'a>,
    pub g: Proj<'a>,
    pub o: Proj<'a>,
    pub sqk: Tensor<'a>,
    pub s_gate: Tensor<'a>,
}

#[derive(Clone, Debug)]
pub struct Mlp<'a> {
    pub alpha: Tensor<'a>,
    pub gate: Proj<'a>,
    pub up: Proj<'a>,
    pub down: Proj<'a>,
    pub suv_gate: Tensor<'a>,
    pub suv_up: Tensor<'a>,
}

#[derive(Clone, Debug)]
pub enum Sub<'a> {
    Attn(Box<Attn<'a>>),
    Mlp(Box<Mlp<'a>>),
}

#[derive(Clone, Debug)]
pub struct Map<'a> {
    pub embed: Tensor<'a>,       // bf16 [V, D]
    pub head: Tensor<'a>,        // bf16 [V, D]
    pub logit_scale: Tensor<'a>, // bf16 [V]
    pub subs: Vec<Sub<'a>>,
}

/// Why the map refused (`names.zig`'s errors plus the checkpoint's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedShapes,
    MissingTensor,
    UnexpectedTensor,
    UnusedTensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedShapes => "UnsupportedShapes",
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnusedTensors => "UnusedTensors",
        })
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        match e {
            CheckpointError::MissingTensor(_) => Error::MissingTensor,
            _ => Error::UnexpectedTensor,
        }
    }
}

impl From<modelopt_part::Error> for Error {
    fn from(e: modelopt_part::Error) -> Error {
        match e {
            modelopt_part::Error::MissingTensor => Error::MissingTensor,
            modelopt_part::Error::UnexpectedTensor => Error::UnexpectedTensor,
        }
    }
}

fn expect_bf16<'a>(
    ck: &'a Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Tensor<'a>, Error> {
    Ok(ck.expect(name, DType::BF16, shape)?)
}

fn proj<'a>(
    ck: &'a Checkpoint,
    quant: Quant,
    n: usize,
    k: usize,
    module: &str,
    why: Option<&mut Why>,
) -> Result<Proj<'a>, Error> {
    if quant == Quant::Mxfp8 {
        let w = ck.expect(&format!("{module}.weight"), DType::F8E4M3, &[n, k])?;
        let b = ck.expect(
            &format!("{module}.weight_scale"),
            DType::U8,
            &[n, k / 32],
        )?;
        return Ok(Proj {
            w,
            blocks: Some(b),
            scale: 1.0,
            n,
            k,
        });
    }
    // NVFP4 (W4A16: no input_scale, an unused one refuses the map) or bf16: core's ModelOpt part reader
    let kind = if quant == Quant::Bf16 {
        PartKind::Bf16
    } else {
        PartKind::Nvfp4
    };
    // Dory's own rules: weight_scale_2 positive and of shape [] only, input_scale left to the unused check
    let want = Want {
        kind: Some(kind),
        n: Some(n),
        k: Some(k),
        act: Act::Skip,
        positive: true,
        scalars: Scalars::Rank0,
    };
    let p = match why {
        Some(w) => modelopt_part::read_why(ck, module, want, w)?,
        None => modelopt_part::read(ck, module, want)?,
    };
    Ok(Proj {
        w: p.weight,
        blocks: p.blocks,
        scale: p.scale,
        n,
        k,
    })
}

/// Every tensor the loader reads, sublayer by sublayer; a missing, mistyped or
/// leftover tensor refuses the checkpoint.
///
/// Upstream: `names.zig:100  pub fn map`.
///
/// # Errors
/// The map refusals.
pub fn map<'a>(ck: &'a Checkpoint, c: &Config) -> Result<Map<'a>, Error> {
    map_why(ck, c, None)
}

/// `map`, a part's refusal or the first leftover tensor kept in `why` instead
/// of the log (tests read it).
///
/// Upstream: `names.zig:106  fn mapWhy`.
///
/// # Errors
/// The map refusals.
pub fn map_why<'a>(
    ck: &'a Checkpoint,
    c: &Config,
    mut why: Option<&mut Why>,
) -> Result<Map<'a>, Error> {
    let g = if c.quant == Quant::Mxfp8 { 32 } else { 16 };
    if c.hidden % g != 0 || c.intermediate % g != 0 || c.q_dim() % g != 0 {
        return Err(Error::UnsupportedShapes);
    }
    let d = c.hidden;
    let f = c.intermediate;
    let q = c.q_dim();
    let kv = c.kv_dim();
    let mut expected = HashSet::new();
    let mut note = |name: String| {
        expected.insert(name);
    };
    let embed = expect_bf16(ck, "backbone.embeddings.weight", &[c.vocab, d])?;
    note("backbone.embeddings.weight".to_owned());
    let mut subs = Vec::with_capacity(c.sublayers);
    for i in 0..c.sublayers {
        let pre = format!("backbone.layers.{i}.");
        let s = if c.kinds[i] == Kind::Mlp {
            let alpha_name = format!("{pre}mlp_alpha");
            let alpha = expect_bf16(ck, &alpha_name, &[d])?;
            note(alpha_name);
            let gate = proj(ck, c.quant, f, d, &format!("{pre}mixer.gate_proj"), why.as_deref_mut())?;
            note(format!("{pre}mixer.gate_proj.weight"));
            if c.quant == Quant::Mxfp8 {
                note(format!("{pre}mixer.gate_proj.weight_scale"));
            }
            let up = proj(ck, c.quant, f, d, &format!("{pre}mixer.up_proj"), why.as_deref_mut())?;
            note(format!("{pre}mixer.up_proj.weight"));
            if c.quant == Quant::Mxfp8 {
                note(format!("{pre}mixer.up_proj.weight_scale"));
            }
            let down = proj(ck, c.quant, d, f, &format!("{pre}mixer.down_proj"), why.as_deref_mut())?;
            note(format!("{pre}mixer.down_proj.weight"));
            if c.quant == Quant::Mxfp8 {
                note(format!("{pre}mixer.down_proj.weight_scale"));
            } else if c.quant == Quant::Nvfp4 {
                note(format!("{pre}mixer.down_proj.weight_scale"));
                note(format!("{pre}mixer.down_proj.weight_scale_2"));
            }
            if c.quant == Quant::Nvfp4 {
                note(format!("{pre}mixer.gate_proj.weight_scale"));
                note(format!("{pre}mixer.gate_proj.weight_scale_2"));
                note(format!("{pre}mixer.up_proj.weight_scale"));
                note(format!("{pre}mixer.up_proj.weight_scale_2"));
            }
            let suv_gate_name = format!("{pre}mixer.suv_gate");
            let suv_up_name = format!("{pre}mixer.suv_up");
            let suv_gate = expect_bf16(ck, &suv_gate_name, &[f])?;
            let suv_up = expect_bf16(ck, &suv_up_name, &[f])?;
            note(suv_gate_name);
            note(suv_up_name);
            Sub::Mlp(Box::new(Mlp {
                alpha,
                gate,
                up,
                down,
                suv_gate,
                suv_up,
            }))
        } else {
            let alpha_name = format!("{pre}attn_alpha");
            let alpha = expect_bf16(ck, &alpha_name, &[d])?;
            note(alpha_name);
            let qp = proj(ck, c.quant, q, d, &format!("{pre}mixer.q_proj"), why.as_deref_mut())?;
            let kp = proj(ck, c.quant, kv, d, &format!("{pre}mixer.k_proj"), why.as_deref_mut())?;
            let vp = proj(ck, c.quant, kv, d, &format!("{pre}mixer.v_proj"), why.as_deref_mut())?;
            let gp = proj(ck, c.quant, q, d, &format!("{pre}mixer.g_proj"), why.as_deref_mut())?;
            let op = proj(ck, c.quant, d, q, &format!("{pre}mixer.o_proj"), why.as_deref_mut())?;
            for (name, n, k) in [
                ("q_proj", q, d),
                ("k_proj", kv, d),
                ("v_proj", kv, d),
                ("g_proj", q, d),
                ("o_proj", d, q),
            ] {
                note(format!("{pre}mixer.{name}.weight"));
                if c.quant == Quant::Mxfp8 {
                    note(format!("{pre}mixer.{name}.weight_scale"));
                } else if c.quant == Quant::Nvfp4 {
                    let _ = (n, k);
                    note(format!("{pre}mixer.{name}.weight_scale"));
                    note(format!("{pre}mixer.{name}.weight_scale_2"));
                }
            }
            if c.quant == Quant::Bf16 {
                // bf16 parts have no scale tensors
            }
            let sqk_name = format!("{pre}mixer.sqk");
            let s_gate_name = format!("{pre}mixer.s_gate");
            let sqk = expect_bf16(ck, &sqk_name, &[q])?;
            let s_gate = expect_bf16(ck, &s_gate_name, &[q])?;
            note(sqk_name);
            note(s_gate_name);
            Sub::Attn(Box::new(Attn {
                alpha,
                q: qp,
                k: kp,
                v: vp,
                g: gp,
                o: op,
                sqk,
                s_gate,
            }))
        };
        subs.push(s);
    }
    let head = expect_bf16(ck, "lm_head.weight", &[c.vocab, d])?;
    let logit_scale = expect_bf16(ck, "lm_head.logit_scale", &[c.vocab])?;
    note("lm_head.weight".to_owned());
    note("lm_head.logit_scale".to_owned());
    drop(note);
    if let Some(w) = why {
        for key in ck.names() {
            if !expected.contains(key) {
                w.set(format!("unused checkpoint tensor {key}"));
                return Err(Error::UnusedTensors);
            }
        }
    }
    if ck.unused() != 0 {
        return Err(Error::UnusedTensors);
    }
    Ok(Map {
        embed,
        head,
        logit_scale,
        subs,
    })
}

#[cfg(test)]
pub mod test_support {
    use super::*;
    use crate::config::{MAX_EOS, MAX_SUBLAYERS};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A tiny Dory: 2 input, 4 recurrent and 2 output sublayers, attention and
    /// MLP alternating, one of each full.
    pub fn tiny() -> Config {
        let mut c = Config {
            hidden: 64,
            intermediate: 96,
            vocab: 32,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            sublayers: 8,
            input: 2,
            recurrent: 4,
            output: 2,
            loops: 2,
            kinds: [Kind::Mlp; MAX_SUBLAYERS],
            window: 3,
            theta_sliding: 1e4,
            theta_full: 1e6,
            std: 0.0177,
            alpha_init: 0.05,
            gate_init: 8.0,
            positions: 64,
            quant: Quant::Nvfp4,
            eos: [0; MAX_EOS],
            eos_count: 0,
        };
        for (i, k) in c.kinds.iter_mut().take(8).enumerate() {
            *k = if i % 2 == 1 {
                Kind::Mlp
            } else if i == 4 {
                Kind::Full
            } else {
                Kind::Sliding
            };
        }
        c
    }

    /// What a test plants in an NVFP4 file: every weight_scale_2's value and
    /// shape, an input_scale beside each.
    #[derive(Clone, Copy, Debug)]
    pub struct Fault {
        pub scale_2: f32,
        pub scale_2_shape: &'static [usize],
        pub input_scale: bool,
    }

    impl Default for Fault {
        fn default() -> Fault {
            Fault {
                scale_2: 1.0,
                scale_2_shape: &[],
                input_scale: false,
            }
        }
    }

    pub fn write_file(dir: &Path, c: &Config) -> Result<(), std::io::Error> {
        write_faulty(dir, c, Fault::default())
    }

    pub fn write_faulty(dir: &Path, c: &Config, fault: Fault) -> Result<(), std::io::Error> {
        struct E {
            name: String,
            dtype: &'static str,
            shape: Vec<usize>,
        }
        let mut entries: Vec<E> = Vec::new();
        fn bf(entries: &mut Vec<E>, name: String, shape: &[usize]) {
            entries.push(E {
                name,
                dtype: "BF16",
                shape: shape.to_vec(),
            });
        }
        fn proj_entries(
            entries: &mut Vec<E>,
            cc: &Config,
            plant: Fault,
            pre: &str,
            n: usize,
            k: usize,
        ) {
            if cc.quant == Quant::Bf16 {
                bf(entries, format!("{pre}.weight"), &[n, k]);
                return;
            }
            if cc.quant == Quant::Mxfp8 {
                entries.push(E {
                    name: format!("{pre}.weight"),
                    dtype: "F8_E4M3",
                    shape: vec![n, k],
                });
                entries.push(E {
                    name: format!("{pre}.weight_scale"),
                    dtype: "U8",
                    shape: vec![n, k / 32],
                });
                return;
            }
            entries.push(E {
                name: format!("{pre}.weight"),
                dtype: "U8",
                shape: vec![n, k / 2],
            });
            entries.push(E {
                name: format!("{pre}.weight_scale"),
                dtype: "F8_E4M3",
                shape: vec![n, k / 16],
            });
            entries.push(E {
                name: format!("{pre}.weight_scale_2"),
                dtype: "F32",
                shape: plant.scale_2_shape.to_vec(),
            });
            if plant.input_scale {
                entries.push(E {
                    name: format!("{pre}.input_scale"),
                    dtype: "F32",
                    shape: vec![],
                });
            }
        }
        let d = c.hidden;
        bf(&mut entries, "backbone.embeddings.weight".to_owned(), &[c.vocab, d]);
        bf(&mut entries, "lm_head.weight".to_owned(), &[c.vocab, d]);
        bf(&mut entries, "lm_head.logit_scale".to_owned(), &[c.vocab]);
        for i in 0..c.sublayers {
            let p = format!("backbone.layers.{i}.");
            if c.kinds[i] == Kind::Mlp {
                bf(&mut entries, format!("{p}mlp_alpha"), &[d]);
                for n in ["gate_proj", "up_proj"] {
                    proj_entries(&mut entries, c, fault, &format!("{p}mixer.{n}"), c.intermediate, d);
                }
                proj_entries(&mut entries, c, fault, &format!("{p}mixer.down_proj"), d, c.intermediate);
                for n in ["suv_gate", "suv_up"] {
                    bf(&mut entries, format!("{p}mixer.{n}"), &[c.intermediate]);
                }
            } else {
                bf(&mut entries, format!("{p}attn_alpha"), &[d]);
                for n in ["q_proj", "g_proj"] {
                    proj_entries(&mut entries, c, fault, &format!("{p}mixer.{n}"), c.q_dim(), d);
                }
                for n in ["k_proj", "v_proj"] {
                    proj_entries(&mut entries, c, fault, &format!("{p}mixer.{n}"), c.kv_dim(), d);
                }
                proj_entries(&mut entries, c, fault, &format!("{p}mixer.o_proj"), d, c.q_dim());
                for n in ["sqk", "s_gate"] {
                    bf(&mut entries, format!("{p}mixer.{n}"), &[c.q_dim()]);
                }
            }
        }
        let mut header = String::from("{");
        let mut at: usize = 0;
        for (j, e) in entries.iter().enumerate() {
            let mut n: usize = match e.dtype.as_bytes()[0] {
                b'B' => 2,
                _ if e.dtype.as_bytes()[1] == b'3' => 4,
                _ => 1,
            };
            for &x in &e.shape {
                n *= x;
            }
            header.push_str(&format!(
                "{}\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
                if j == 0 { "" } else { "," },
                e.name,
                e.dtype
            ));
            for (i, &x) in e.shape.iter().enumerate() {
                header.push_str(&format!("{}{}", if i == 0 { "" } else { "," }, x));
            }
            header.push_str(&format!("],\"data_offsets\":[{},{}]}}", at, at + n));
            at += n;
        }
        header.push('}');
        let h = header.as_bytes();
        let mut file = vec![0u8; 8 + h.len() + at];
        file[..8].copy_from_slice(&(h.len() as u64).to_le_bytes());
        file[8..8 + h.len()].copy_from_slice(h);
        let mut off: usize = 0;
        for e in &entries {
            let mut n: usize = match e.dtype.as_bytes()[0] {
                b'B' => 2,
                _ if e.dtype.as_bytes()[1] == b'3' => 4,
                _ => 1,
            };
            for &x in &e.shape {
                n *= x;
            }
            if e.name.ends_with("weight_scale_2") {
                file[8 + h.len() + off..][..4]
                    .copy_from_slice(&fault.scale_2.to_bits().to_le_bytes());
            }
            off += n;
        }
        fs::create_dir_all(dir)?;
        fs::write(dir.join("model.safetensors"), file)
    }

    static NEXT: AtomicU64 = AtomicU64::new(0);

    pub struct TempDir(PathBuf);

    impl TempDir {
        pub fn new() -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tensorfold-dory-test-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("temp dir");
            TempDir(path)
        }
        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Default for TempDir {
        fn default() -> TempDir {
            TempDir::new()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{Fault, TempDir, tiny, write_file};
    use super::*;

    /// Mirrors names.zig:202.
    #[test]
    fn every_tensor_of_a_tiny_nvfp4_mxfp8_and_bf16_checkpoint_maps() {
        for quant in [Quant::Nvfp4, Quant::Mxfp8, Quant::Bf16] {
            let mut c = tiny();
            c.quant = quant;
            let tmp = TempDir::new();
            write_file(tmp.path(), &c).unwrap();
            let ck = Checkpoint::open(tmp.path()).unwrap();
            let m = map(&ck, &c).unwrap();
            assert_eq!(8, m.subs.len());
            assert!(matches!(m.subs[1], Sub::Mlp(_)) && matches!(m.subs[4], Sub::Attn(_)));
            if let Sub::Attn(a) = &m.subs[4] {
                let o = &a.o;
                assert_eq!(64, o.n);
                assert_eq!(64, o.k);
                assert_eq!(quant != Quant::Bf16, o.blocks.is_some());
            } else {
                panic!("sublayer 4 is attention");
            }
        }
    }

    fn refuses(fault: Fault, err: Error, head: &str, tail: &str) {
        let tmp = TempDir::new();
        let c = tiny();
        super::test_support::write_faulty(tmp.path(), &c, fault).unwrap();
        let ck = Checkpoint::open(tmp.path()).unwrap();
        let mut why = Why::default();
        assert_eq!(map_why(&ck, &c, Some(&mut why)).unwrap_err(), err);
        assert!(
            why.text().starts_with(head),
            "why {:?} does not start with {head:?}",
            why.text()
        );
        assert!(
            why.text().ends_with(tail),
            "why {:?} does not end with {tail:?}",
            why.text()
        );
    }

    /// Mirrors names.zig:265.
    #[test]
    fn dory_map_a_zero_negative_or_nan_weight_scale_2_is_refused_by_name() {
        for v in [0.0f32, -1.0, f32::NAN] {
            refuses(
                Fault {
                    scale_2: v,
                    ..Fault::default()
                },
                Error::UnexpectedTensor,
                "backbone.layers.0.mixer.q_proj.weight_scale_2: ",
                " is not a positive finite scale",
            );
        }
    }

    /// Mirrors names.zig:269.
    #[test]
    fn dory_map_a_weight_scale_2_of_shape_1_or_1_1_is_refused_by_name_as_before_the_shared_reader() {
        for shape in [&[1usize][..], &[1, 1][..]] {
            refuses(
                Fault {
                    scale_2_shape: shape,
                    ..Fault::default()
                },
                Error::UnexpectedTensor,
                "backbone.layers.0.mixer.q_proj.weight_scale_2: f32 ",
                "expected an F32 scalar of shape []",
            );
        }
    }

    /// Mirrors names.zig:273.
    #[test]
    fn dory_map_an_nvfp4_checkpoint_with_an_input_scale_left_over_is_refused_w4a16_reads_none() {
        refuses(
            Fault {
                input_scale: true,
                ..Fault::default()
            },
            Error::UnusedTensors,
            "unused checkpoint tensor backbone.layers.",
            ".input_scale",
        );
    }

    /// The env-gated pinned checkpoint walks (names.zig:238/242/246) skip
    /// when their directories are unset, as upstream's `SkipZigTest` does.
    #[test]
    fn dory_map_pinned_checkpoints_skip_without_a_directory() {
        for env in ["TF_DORY_DIR", "TF_DORY_MXFP8_DIR", "TF_DORY_BF16_DIR"] {
            if std::env::var_os(env).is_none() {
                continue;
            }
            let dir = std::env::var(env).unwrap();
            let c = crate::config::parse(
                &std::fs::read_to_string(std::path::Path::new(&dir).join("config.json")).unwrap(),
                &mut crate::config::Why::default(),
            )
            .unwrap();
            let ck = Checkpoint::open(std::path::Path::new(&dir)).unwrap();
            let m = map(&ck, &c).unwrap();
            assert_eq!(72, m.subs.len());
            assert!(matches!(m.subs[71], Sub::Mlp(_)) && matches!(m.subs[70], Sub::Attn(_)));
        }
    }
}
