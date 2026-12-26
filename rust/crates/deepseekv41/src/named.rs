//! A rank's weights as named host tensors in the reference loader's forms,
//! named as the reference capture names them.
//!
//! Port of `zig/src/families/deepseek_v41/named.zig` (409 lines) and its six
//! host tests. Owned `Vec<u8>` tensors replace the zig allocator; the
//! allocation-failure tests use Zig's `checkAllAllocationFailures` and are
//! kept as ignored mirrors with port-added ownership checks.

use tensorfold_core::exl3_layout::Split;
use tensorfold_core::{bf16_round, DType};

use crate::config::Config;
use crate::pack::{Pack, Span};
use crate::partition;
use crate::plan::{self, LayerPlan, Plan};
use crate::stage;

/// Upstream: `named.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    Bf16,
    F16,
    I16,
}

/// One tensor the forward holds: its name (`L2.attn.wq_a.trellis`, `embed`),
/// element kind, shape and bytes (`named.zig:11  pub const Named`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    pub name: String,
    pub kind: Kind,
    pub shape: [usize; 4],
    pub rank: u8,
    pub bytes: Vec<u8>,
}

/// `named.zig:20  const Out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Out {
    F32,
    Bf16,
    F32ViaBf16,
    Qk,
}

#[derive(Clone, Copy, Debug)]
struct Rule {
    name: &'static str,
    out: Out,
}

fn rule_for(suffix: &str) -> Option<Rule> {
    let r = |name, out| Some(Rule { name, out });
    match suffix {
        "attn_norm.weight" => r("attn_norm", Out::F32),
        "ffn_norm.weight" => r("ffn_norm", Out::F32),
        "hc_attn_fn" => r("hc_attn.fn", Out::F32),
        "hc_attn_base" => r("hc_attn.base", Out::F32),
        "hc_attn_scale" => r("hc_attn.scale", Out::F32),
        "hc_ffn_fn" => r("hc_ffn.fn", Out::F32),
        "hc_ffn_base" => r("hc_ffn.base", Out::F32),
        "hc_ffn_scale" => r("hc_ffn.scale", Out::F32),
        "attn.q_norm.weight" => r("attn.q_norm", Out::F32),
        "attn.kv_norm.weight" => r("attn.kv_norm", Out::F32),
        "attn.attn_sink" => r("attn.sink", Out::F32),
        "attn.compressor.norm.weight" => r("attn.comp_norm", Out::F32),
        "attn.indexer.k_norm.weight" => r("attn.ix_knorm", Out::F32),
        "attn.indexer.weights_proj.weight" => r("attn.ix_wp", Out::F32ViaBf16),
        "attn.wq_a.weight" => r("attn.wq_a.plain", Out::F32ViaBf16),
        "attn.compressor.wkv.weight" => r("attn.comp_wkv.plain", Out::F32ViaBf16),
        "attn.compressor.wgate.weight" => r("attn.comp_wgate.plain", Out::F32ViaBf16),
        "attn.indexer.wk.weight" => r("attn.ix_wk.plain", Out::F32ViaBf16),
        "attn.indexer.wq_b.weight" => r("attn.ix_wq_b.plain", Out::F32ViaBf16),
        "ffn.gate.weight" => r("moe.gate", Out::Bf16),
        "ffn.gate.bias" => r("moe.bias", Out::F32),
        "engram.q_weight" => r("engram.qk", Out::Qk),
        "engram.k_weight" => r("engram.qk", Out::Qk),
        _ => None,
    }
}

/// The capture's name of a block group (AttnW / MoEW / EngramW fields)
/// (`named.zig:59  fn groupField`).
fn group_field(g: &plan::GroupPlan, first_group: u32) -> String {
    match g.proj {
        crate::names::Proj::WqA => "attn.wq_a".to_owned(),
        crate::names::Proj::Wkv => "attn.wkv".to_owned(),
        crate::names::Proj::WqB => "attn.wq_b".to_owned(),
        crate::names::Proj::WoA => format!("attn.wo_a.{}", g.slice - first_group),
        crate::names::Proj::WoB => "attn.wo_b".to_owned(),
        crate::names::Proj::CompWkv => "attn.comp_wkv".to_owned(),
        crate::names::Proj::CompWgate => "attn.comp_wgate".to_owned(),
        crate::names::Proj::IxWqB => "attn.ix_wq_b".to_owned(),
        crate::names::Proj::IxWk => "attn.ix_wk".to_owned(),
        crate::names::Proj::SharedW1 => "moe.shared.0.w1".to_owned(),
        crate::names::Proj::SharedW2 => "moe.shared.0.w2".to_owned(),
        crate::names::Proj::SharedW3 => "moe.shared.0.w3".to_owned(),
        crate::names::Proj::EngramWkv => "engram.wkv".to_owned(),
    }
}

/// fp32 -> bf16, round to nearest even (`named.zig:94  pub const bf16Round`).
#[must_use]
pub fn bf16_round_bits(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// `named.zig:96  pub fn bf16Widen`.
#[must_use]
pub fn bf16_widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// One stored element as fp32 (bf16, fp16 and fp32 storage)
/// (`named.zig:101  fn load`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for any other dtype.
pub fn load(dtype: DType, src: &[u8], i: usize) -> Result<f32, Error> {
    match dtype {
        DType::F32 => {
            let b: [u8; 4] = src[4 * i..4 * i + 4].try_into().map_err(|_| Error::UnexpectedTensor)?;
            Ok(f32::from_bits(u32::from_le_bytes(b)))
        }
        DType::BF16 => {
            let b: [u8; 2] = src[2 * i..2 * i + 2].try_into().map_err(|_| Error::UnexpectedTensor)?;
            Ok(bf16_widen(u16::from_le_bytes(b)))
        }
        DType::F16 => {
            let b: [u8; 2] = src[2 * i..2 * i + 2].try_into().map_err(|_| Error::UnexpectedTensor)?;
            Ok(tensorfold_core::exl3_format::f64_of_f16_bits(u16::from_le_bytes(b)) as f32)
        }
        _ => Err(Error::UnexpectedTensor),
    }
}

/// The module's refusals (upstream error names plus pack/partition).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnnamedNative,
    EngramHalf,
    SplitNotOnBlocks,
    SplitNotOnGroups,
    ConfigListTooLong,
    Pack(crate::pack::Error),
    Stage(stage::Error),
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnnamedNative => "UnnamedNative",
            Error::EngramHalf => "EngramHalf",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::SplitNotOnGroups => "SplitNotOnGroups",
            Error::ConfigListTooLong => "ConfigListTooLong",
            Error::Pack(e) => e.name(),
            Error::Stage(e) => e.name(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<crate::pack::Error> for Error {
    fn from(e: crate::pack::Error) -> Self {
        match e {
            crate::pack::Error::MissingTensor => Error::UnexpectedTensor,
            other => Error::Pack(other),
        }
    }
}

impl From<stage::Error> for Error {
    fn from(e: stage::Error) -> Self {
        match e {
            stage::Error::MissingTensor => Error::UnexpectedTensor,
            other => Error::Stage(other),
        }
    }
}

impl From<partition::Error> for Error {
    fn from(e: partition::Error) -> Self {
        match e {
            partition::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            partition::Error::SplitNotOnGroups => Error::SplitNotOnGroups,
        }
    }
}

impl From<crate::names::Error> for Error {
    fn from(e: crate::names::Error) -> Self {
        match e {
            crate::names::Error::ConfigListTooLong => Error::ConfigListTooLong,
            crate::names::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            crate::names::Error::SplitNotOnGroups => Error::SplitNotOnGroups,
            crate::names::Error::NoExpert => Error::UnexpectedTensor,
        }
    }
}

/// Upstream: `named.zig:112  pub const Builder`.
#[derive(Debug)]
pub struct Builder<'a> {
    pub pack: &'a Pack,
    pub out: Vec<Named>,
    pub metadata_only: bool,
}

impl<'a> Builder<'a> {
    #[must_use]
    pub fn new(pack: &'a Pack) -> Builder<'a> {
        Builder {
            pack,
            out: Vec::new(),
            metadata_only: false,
        }
    }

    fn put(
        &mut self,
        name: &str,
        kind: Kind,
        shape: &[usize],
        bytes: Vec<u8>,
    ) -> Result<(), Error> {
        if shape.len() > 4 {
            return Err(Error::UnexpectedTensor);
        }
        let mut n = Named {
            name: name.to_owned(),
            kind,
            shape: [1; 4],
            rank: shape.len() as u8,
            bytes,
        };
        n.shape[..shape.len()].copy_from_slice(shape);
        self.out.push(n);
        Ok(())
    }

    /// A group's part as `<base>.trellis`, `.suh`, `.svh`
    /// (`named.zig:152  fn group`).
    fn group(&mut self, base: &str, g: &plan::GroupPlan) -> Result<(), Error> {
        let img = if self.metadata_only {
            stage::GroupImage::default()
        } else {
            stage::group(self.pack, g)?
        };
        let p = g.part.group;
        self.put(
            &format!("{base}.trellis"),
            Kind::I16,
            &[p.k_tiles as usize, p.n_tiles as usize, p.words as usize],
            img.trellis,
        )?;
        self.put(
            &format!("{base}.suh"),
            Kind::F16,
            &[p.k() as usize],
            img.suh,
        )?;
        self.put(
            &format!("{base}.svh"),
            Kind::F16,
            &[p.n() as usize],
            img.svh,
        )?;
        Ok(())
    }

    /// A routed projection: `.trellis` [E, kt, nt, words] (stack) or `.data`
    /// (ragged), `.suh` [E, K], `.svh` [E, N] (`named.zig:167  fn experts`).
    fn experts(&mut self, base: &str, x: &plan::ExpertsPlan) -> Result<(), Error> {
        let img = if self.metadata_only {
            stage::ExpertsImage {
                k2: vec![0; 0],
                offsets: vec![0; 0],
                ..stage::ExpertsImage::default()
            }
        } else {
            stage::experts(self.pack, x)?
        };
        let l = &x.layout;
        let e = l.count();
        if l.kind == tensorfold_core::exl3_layout::LayoutKind::Stack {
            self.put(
                &format!("{base}.trellis"),
                Kind::I16,
                &[e, l.k_tiles as usize, l.n_tiles as usize, l.words[0] as usize],
                img.trellis,
            )?;
        } else {
            self.put(
                &format!("{base}.data"),
                Kind::I16,
                &[l.elements as usize],
                img.trellis,
            )?;
        }
        self.put(
            &format!("{base}.suh"),
            Kind::F16,
            &[e, 16 * l.k_tiles as usize],
            img.suh,
        )?;
        self.put(
            &format!("{base}.svh"),
            Kind::F16,
            &[e, 16 * l.n_tiles as usize],
            img.svh,
        )?;
        Ok(())
    }

    /// The rank's slice of a native tensor, as stored
    /// (`named.zig:188  fn raw`).
    fn raw(
        &self,
        v: &plan::NativePlan,
        rank: u32,
        world: u32,
        heads: Option<partition::Share>,
    ) -> Result<Vec<u8>, Error> {
        let s = if v.slice == crate::names::Slice::VocabRows {
            Some(partition::share(v.info.shape[0] as u32, rank as usize, world as usize)?)
        } else {
            heads
        };
        let per_row = v.info.nbytes / v.info.shape[0] as u64;
        let len = if let Some(part) = s {
            per_row * u64::from(part.len)
        } else {
            v.info.nbytes
        };
        let offset = if let Some(part) = s {
            per_row * u64::from(part.lo)
        } else {
            0
        };
        let mut bytes = vec![0u8; len as usize];
        self.pack.read(
            v.info,
            Span {
                offset,
                len,
                stride: 0,
                count: 1,
            },
            &mut bytes,
        )?;
        Ok(bytes)
    }

    /// A native tensor in its forward form; Engram's q waits for its k
    /// (`named.zig:199  fn native`).
    #[allow(clippy::too_many_arguments)]
    fn native(
        &mut self,
        name: &str,
        rule: Rule,
        v: &plan::NativePlan,
        rank: u32,
        world: u32,
        heads: Option<partition::Share>,
        pending: &mut Option<Vec<f32>>,
    ) -> Result<(), Error> {
        if (v.slice == crate::names::Slice::Heads) != heads.is_some() {
            return Err(Error::UnexpectedTensor);
        }
        let mut shape = [1usize; 4];
        let dims = v.info.dims();
        shape[..dims.len()].copy_from_slice(dims);
        if v.slice == crate::names::Slice::VocabRows {
            shape[0] = partition::share(shape[0] as u32, rank as usize, world as usize)?.len as usize;
        } else if let Some(s) = heads {
            shape[0] = s.len as usize;
        }
        if !matches!(v.info.dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error::UnexpectedTensor);
        }
        if self.metadata_only {
            if rule.out == Out::Qk && v.name.ends_with("q_weight") {
                return Ok(());
            }
            return self.put(
                name,
                if rule.out == Out::Bf16 { Kind::Bf16 } else { Kind::F32 },
                &shape[..dims.len()],
                Vec::new(),
            );
        }
        let bytes = self.raw(v, rank, world, heads)?;
        let count = bytes.len() / v.info.dtype.size();
        match rule.out {
            Out::Bf16 => {
                let mut out = vec![0u8; 2 * count];
                for i in 0..count {
                    let word = bf16_round::bits(load(v.info.dtype, &bytes, i)?);
                    out[2 * i..2 * i + 2].copy_from_slice(&word.to_le_bytes());
                }
                self.put(name, Kind::Bf16, &shape[..dims.len()], out)
            }
            Out::F32 | Out::F32ViaBf16 => {
                let mut out = vec![0u8; 4 * count];
                for i in 0..count {
                    let x = load(v.info.dtype, &bytes, i)?;
                    let y = if rule.out == Out::F32 {
                        x
                    } else {
                        bf16_widen(bf16_round::bits(x))
                    };
                    out[4 * i..4 * i + 4].copy_from_slice(&y.to_bits().to_le_bytes());
                }
                self.put(name, Kind::F32, &shape[..dims.len()], out)
            }
            Out::Qk => {
                let mut vals = Vec::with_capacity(count);
                for i in 0..count {
                    vals.push(load(v.info.dtype, &bytes, i)?);
                }
                if let Some(q) = pending.take() {
                    if q.len() != vals.len() {
                        return Err(Error::UnexpectedTensor);
                    }
                    let mut out = vec![0u8; 4 * count];
                    for i in 0..count {
                        let y = q[i] * vals[i];
                        out[4 * i..4 * i + 4].copy_from_slice(&y.to_bits().to_le_bytes());
                    }
                    self.put(name, Kind::F32, &shape[..dims.len()], out)
                } else {
                    *pending = Some(vals);
                    Ok(())
                }
            }
        }
    }

    /// Upstream: `named.zig:244  pub fn layer`.
    ///
    /// # Errors
    /// [`Error::UnexpectedTensor`], [`Error::UnnamedNative`],
    /// [`Error::EngramHalf`] or a stage/pack refusal.
    pub fn layer(
        &mut self,
        l: &LayerPlan,
        o_groups: u32,
        rank: u32,
        world: u32,
    ) -> Result<(), Error> {
        let first_group = partition::output_groups(o_groups, rank as usize, world as usize)?.lo;
        for g in &l.groups {
            let base = format!("L{}.{}", l.index, group_field(g, first_group));
            self.group(&base, g)?;
        }
        let mut pending: Option<Vec<f32>> = None;
        for v in &l.natives {
            let suffix = v
                .name
                .strip_prefix(&format!("{}.", l.prefix))
                .ok_or(Error::UnnamedNative)?;
            let rule = rule_for(suffix).ok_or(Error::UnnamedNative)?;
            let heads = if v.slice == crate::names::Slice::Heads {
                Some(partition::output_share(
                    v.info.shape[0] as u32,
                    o_groups,
                    rank as usize,
                    world as usize,
                )?)
            } else {
                None
            };
            self.native(
                &format!("L{}.{}", l.index, rule.name),
                rule,
                v,
                rank,
                world,
                heads,
                &mut pending,
            )?;
        }
        if pending.is_some() {
            return Err(Error::EngramHalf);
        }
        for (x, w) in l.experts.iter().zip(["w1", "w2", "w3"]) {
            self.experts(&format!("L{}.moe.{w}", l.index), x)?;
        }
        Ok(())
    }

    /// The vocabulary rows (bf16), the final norm (fp32) and the head's part
    /// (`named.zig:268  pub fn top`).
    ///
    /// # Errors
    /// Any native/group refusal.
    pub fn top(&mut self, p: &Plan) -> Result<(), Error> {
        let mut none: Option<Vec<f32>> = None;
        for v in &p.top {
            let is_embed = v.name == "embed.weight";
            let rule = if is_embed {
                Rule {
                    name: "embed",
                    out: Out::Bf16,
                }
            } else {
                Rule {
                    name: "norm",
                    out: Out::F32,
                }
            };
            self.native(rule.name, rule, v, p.rank, p.world, None, &mut none)?;
        }
        if let Some(h) = &p.head {
            self.group("head", h)?;
        }
        Ok(())
    }

    /// DSpark's heads (`named.zig:279  pub fn dspark`).
    ///
    /// # Errors
    /// Any native/group refusal.
    pub fn dspark(&mut self, p: &Plan) -> Result<(), Error> {
        let Some(d) = &p.dspark else {
            return Ok(());
        };
        let mut none: Option<Vec<f32>> = None;
        self.group("dspark.main_proj", &d.main_proj)?;
        let out_names = [
            "dspark.main_norm",
            "dspark.norm",
            "dspark.markov.w1",
            "dspark.markov.w2",
        ];
        let outs = [Out::F32, Out::F32, Out::Bf16, Out::Bf16];
        for (i, v) in d.natives.iter().enumerate() {
            let nm = out_names.get(i).copied().ok_or(Error::UnexpectedTensor)?;
            self.native(
                nm,
                Rule {
                    name: nm,
                    out: outs[i],
                },
                v,
                p.rank,
                p.world,
                None,
                &mut none,
            )?;
        }
        if let Some(c) = &d.confidence {
            self.native(
                "dspark.conf",
                Rule {
                    name: "dspark.conf",
                    out: Out::F32,
                },
                c,
                p.rank,
                p.world,
                None,
                &mut none,
            )?;
        }
        Ok(())
    }

    /// Every planned block, then the model-level tensors
    /// (`named.zig:293  pub fn all`).
    ///
    /// # Errors
    /// Any layer/top/dspark refusal.
    pub fn all(&mut self, p: &Plan, o_groups: u32) -> Result<(), Error> {
        for l in &p.layers {
            self.layer(l, o_groups, p.rank, p.world)?;
        }
        self.top(p)?;
        self.dspark(p)?;
        Ok(())
    }

    #[must_use]
    pub fn find(&self, name: &str) -> Option<&Named> {
        self.out.iter().find(|n| n.name == name)
    }
}

const _: () = {
    let _ = Config::default;
    let _ = Split::Whole;
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{image, Pack, Spec};
    use crate::plan::{NativePlan, Options};
    use crate::names::Slice;
    use tensorfold_core::exl3_layout::Split;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-named-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `named.zig:266  test "the loader's conversions: bf16 round to
    /// nearest even, widening, fp16 storage"`.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn the_loaders_conversions_bf16_round_to_nearest_even_widening_fp16_storage() {
        assert_eq!(0x3f80, bf16_round_bits(1.0));
        // 1 + 2^-8 is a tie between 1.0 and 1 + 2^-7: even keeps 1.0; 1 + 3 *
        // 2^-8 rounds up
        assert_eq!(0x3f80, bf16_round_bits(1.00390625));
        assert_eq!(0x3f82, bf16_round_bits(1.01171875));
        assert_eq!(-2.5, bf16_widen(bf16_round_bits(-2.5)));
        let h = 0x3555u16.to_le_bytes();
        assert_eq!(0.333251953125, load(DType::F16, &h, 0).unwrap());
    }

    /// Mirrors `named.zig:276  test "named image publication consumes its owned
    /// input on every allocation failure"`.
    #[test]
    #[ignore = "upstream uses Zig's checkAllAllocationFailures; Rust allocation failure aborts"]
    fn named_image_publication_consumes_its_owned_input_on_every_allocation_failure() {}

    /// Port-added: a pushed image keeps its name, shape and bytes (the owned
    /// input's Rust equivalent of the allocation-failure control).
    #[test]
    fn port_added_put_keeps_name_shape_and_bytes() {
        let p = Pack::new();
        let mut b = Builder::new(&p);
        b.put("owned", Kind::Bf16, &[8], vec![1; 16]).unwrap();
        let n = b.find("owned").unwrap();
        assert_eq!(Kind::Bf16, n.kind);
        assert_eq!(1, n.rank);
        assert_eq!([8, 1, 1, 1], n.shape);
        assert_eq!(16, n.bytes.len());
    }

    /// Mirrors `named.zig:288  test "Engram native qk partial allocation has
    /// one pending owner"`.
    #[test]
    #[ignore = "upstream uses Zig's checkAllAllocationFailures; Rust allocation failure aborts"]
    fn engram_native_qk_partial_allocation_has_one_pending_owner() {}

    /// Port-added: a second Engram qk without its pair leaves one pending
    /// owner and a mismatched pair clears it.
    #[test]
    fn port_added_engram_qk_pending_owner_is_single_and_cleared_on_error() {
        let dir = tmp_dir("qk");
        let data = image(&[Spec {
            name: "q",
            dtype: "F32",
            shape: &[4],
            fill: 0,
        }])
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), &data).unwrap();
        let p = Pack::open(&dir).unwrap();
        let mut b = Builder::new(&p);
        let mut pending: Option<Vec<f32>> = None;
        let tensor = NativePlan {
            name: "q".to_owned(),
            info: p.get("q").unwrap(),
            slice: Slice::Whole,
            bytes: 16,
        };
        let rule = Rule {
            name: "qk",
            out: Out::Qk,
        };
        b.native("qk", rule, &tensor, 0, 1, None, &mut pending).unwrap();
        assert!(pending.is_some());
        b.native("qk", rule, &tensor, 0, 1, None, &mut pending).unwrap();
        assert!(pending.is_none());
        assert_eq!(1, b.out.len());
        let shorter = NativePlan {
            info: p.get("q").unwrap(),
            ..tensor
        };
        // a second pending qk with a mismatched shape clears the pending owner
        let missing = image(&[Spec {
            name: "q",
            dtype: "F32",
            shape: &[2],
            fill: 0,
        }])
        .unwrap();
        let dir2 = tmp_dir("qk2");
        std::fs::write(dir2.join("model.safetensors"), &missing).unwrap();
        let p2 = Pack::open(&dir2).unwrap();
        let mut b2 = Builder::new(&p2);
        let t2 = NativePlan {
            name: "q".to_owned(),
            info: p2.get("q").unwrap(),
            slice: Slice::Whole,
            bytes: 8,
        };
        pending = Some(vec![0.0; 4]);
        assert_eq!(
            Err(Error::UnexpectedTensor),
            b2.native("qk", rule, &t2, 0, 1, None, &mut pending)
        );
        assert!(pending.is_none());
        let _ = shorter;
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&dir2).unwrap();
    }

    /// Mirrors `named.zig:313  test "Engram qk decodes stored F32 BF16 F16
    /// before an independently widened product"`.
    #[test]
    fn engram_qk_decodes_stored_f32_bf16_f16_before_an_independently_widened_product() {
        for dtype in ["F32", "BF16", "F16"] {
            let dir = tmp_dir(dtype);
            let mut data = image(&[Spec {
                name: "q",
                dtype,
                shape: &[1],
                fill: 0,
            }])
            .unwrap();
            let value: f32 = 1.001;
            let size = match dtype {
                "F32" => 4,
                _ => 2,
            };
            let expected: f64 = if size == 4 {
                f64::from(value)
            } else if dtype == "BF16" {
                f64::from(bf16_widen(bf16_round::bits(value)))
            } else {
                tensorfold_core::exl3_format::f64_of_f16_bits(0x3c01)
            };
            if size == 4 {
                let at = data.len() - 4;
                data[at..at + 4].copy_from_slice(&value.to_bits().to_le_bytes());
            } else {
                let bits = if dtype == "BF16" {
                    bf16_round::bits(value)
                } else {
                    0x3c01u16
                };
                let at = data.len() - 2;
                data[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
            std::fs::write(dir.join("model.safetensors"), &data).unwrap();
            let p = Pack::open(&dir).unwrap();
            let mut b = Builder::new(&p);
            let mut pending: Option<Vec<f32>> = None;
            let tensor = NativePlan {
                name: "q".to_owned(),
                info: p.get("q").unwrap(),
                slice: Slice::Whole,
                bytes: size,
            };
            let rule = Rule {
                name: "qk",
                out: Out::Qk,
            };
            b.native("qk", rule, &tensor, 0, 1, None, &mut pending).unwrap();
            b.native("qk", rule, &tensor, 0, 1, None, &mut pending).unwrap();
            let got = f32::from_bits(u32::from_le_bytes(
                b.out[0].bytes[0..4].try_into().unwrap(),
            ));
            // Independent scalar FP64 gate reference: RMS-normalized h=2, k=3,
            // D=1, value=5, residual=2.
            let norm: f64 = 1.0 / (4.0f64 + 1e-6).sqrt() / (9.0f64 + 1e-6).sqrt();
            let ideal_gate = 1.0 / (1.0 + (-(6.0 * expected * expected * norm).sqrt()).exp());
            let image_gate = 1.0 / (1.0 + (-(6.0 * f64::from(got) * norm).sqrt()).exp());
            assert!((2.0 + 5.0 * ideal_gate - (2.0 + 5.0 * image_gate)).abs() < 1e-6);
            if size == 4 {
                let old_weight = bf16_widen(bf16_round::bits(value)) * bf16_widen(bf16_round::bits(value));
                let old_gate = 1.0 / (1.0 + (-(6.0 * f64::from(old_weight) * norm).sqrt()).exp());
                assert!((ideal_gate - old_gate).abs() > 1e-5);
            }
            assert_eq!((expected * expected) as f32, got);
            if size == 4 {
                assert_ne!(
                    got,
                    bf16_widen(bf16_round::bits(value)) * bf16_widen(bf16_round::bits(value))
                );
            }
            let mut other = Some(vec![0.0f32; 2]);
            assert_eq!(
                Err(Error::UnexpectedTensor),
                b.native("qk", rule, &tensor, 0, 1, None, &mut other)
            );
            assert!(other.is_none());
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// Mirrors `named.zig:355  test "an F16 router bias and confidence head
    /// reach the forward as exactly widened fp32"`.
    #[test]
    fn an_f16_router_bias_and_confidence_head_reach_the_forward_as_exactly_widened_fp32() {
        let bits = [0x3555u16, 0x4100, 0x7bff, 0x0001, 0x8000];
        let dir = tmp_dir("f16bias");
        let mut data = image(&[Spec {
            name: "b",
            dtype: "F16",
            shape: &[bits.len()],
            fill: 0,
        }])
        .unwrap();
        for (i, v) in bits.iter().enumerate() {
            let at = data.len() - 2 * bits.len() + 2 * i;
            data[at..at + 2].copy_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dir.join("model.safetensors"), &data).unwrap();
        let p = Pack::open(&dir).unwrap();
        let mut b = Builder::new(&p);
        let mut none: Option<Vec<f32>> = None;
        let tensor = NativePlan {
            name: "b".to_owned(),
            info: p.get("b").unwrap(),
            slice: Slice::Whole,
            bytes: 2 * bits.len() as u64,
        };
        let bias = rule_for("ffn.gate.bias").unwrap();
        b.native("L0.moe.bias", bias, &tensor, 0, 1, None, &mut none)
            .unwrap();
        b.native(
            "dspark.conf",
            Rule {
                name: "dspark.conf",
                out: Out::F32,
            },
            &tensor,
            0,
            1,
            None,
            &mut none,
        )
        .unwrap();
        for n in &b.out {
            assert_eq!(Kind::F32, n.kind);
            for (i, v) in bits.iter().enumerate() {
                let want = tensorfold_core::exl3_format::f64_of_f16_bits(*v) as f32;
                let got = f32::from_bits(u32::from_le_bytes(
                    n.bytes[4 * i..4 * i + 4].try_into().unwrap(),
                ));
                assert_eq!(want.to_bits(), got.to_bits());
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Mirrors `named.zig:380  test "a float projection loads as fp32 holding
    /// bf16 values, twice its stored bytes"`.
    #[test]
    fn a_float_projection_loads_as_fp32_holding_bf16_values_twice_its_stored_bytes() {
        let dir = tmp_dir("floatproj");
        let data = image(&[
            Spec {
                name: "b",
                dtype: "BF16",
                shape: &[2, 8],
                fill: 0x3f,
            },
            Spec {
                name: "h",
                dtype: "F16",
                shape: &[2, 8],
                fill: 0x3c,
            },
        ])
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), &data).unwrap();
        let p = Pack::open(&dir).unwrap();
        for (stored, bits) in [("b", 0x3f3f0000u32), ("h", 0x3f880000u32)] {
            let tensor = NativePlan {
                name: stored.to_owned(),
                info: p.get(stored).unwrap(),
                slice: Slice::Whole,
                bytes: 32,
            };
            for suffix in [
                "attn.wq_a.weight",
                "attn.compressor.wkv.weight",
                "attn.compressor.wgate.weight",
                "attn.indexer.wk.weight",
                "attn.indexer.wq_b.weight",
            ] {
                let rule = rule_for(suffix).unwrap();
                let mut b = Builder::new(&p);
                let mut none: Option<Vec<f32>> = None;
                b.native(rule.name, rule, &tensor, 0, 1, None, &mut none)
                    .unwrap();
                let n = b.find(rule.name).unwrap();
                assert!(n.name.ends_with(".plain") && n.kind == Kind::F32);
                assert_eq!(2 * tensor.info.nbytes, n.bytes.len() as u64);
                for i in 0..16 {
                    assert_eq!(
                        bits,
                        u32::from_le_bytes(n.bytes[4 * i..4 * i + 4].try_into().unwrap())
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    const _: () = {
        let _ = Split::Whole;
        let _ = Options::default;
        let _ = Config::default;
    };
}
