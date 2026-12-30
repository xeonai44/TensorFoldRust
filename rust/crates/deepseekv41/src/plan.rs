//! A rank's weights planned from the pack's headers alone: group TP parts,
//! routed layouts, byte totals, coverage.
//!
//! Port of `zig/src/families/deepseek_v41/plan.zig` (464 lines) and its four
//! host tests (the two float-linear tests are the last two below; the checkpoint
//! plan is the shared-storage owner used by `projection.zig`'s tests).

use std::collections::HashSet;

use tensorfold_core::exl3_layout::{self, Group, Layout, Part, Split};

use crate::config::{Config, Mode};
use crate::names::{self, ExpertProj, GroupSpec, NativeSpec, Proj, Slice};
use crate::pack::{Info, Pack};
use crate::partition;
use crate::projection::Projection;

/// The plan's refusals (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadWorld,
    LayerOutOfBounds,
    MissingTensor,
    UnexpectedShape,
    UnexpectedTensor,
    SplitNotEven,
    CodebooksDiffer,
    SplitNotOnBlocks,
    SplitNotOnGroups,
    BadTrellis,
    UnknownCodebookMarker,
    BadMarker,
    AmbiguousScales,
    BadScales,
    UnsupportedProjection,
    UnsupportedDenseProjection,
    UnsupportedPackedScales,
    UnsupportedBias,
    ConfigListTooLong,
    NoExperts,
    ExpertShapesDiffer,
    BadSafetensors,
    DuplicateTensor,
    HeaderOnlyPack,
    BadSpan,
    ShortRead,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadWorld => "BadWorld",
            Error::LayerOutOfBounds => "LayerOutOfBounds",
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedShape => "UnexpectedShape",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::SplitNotEven => "SplitNotEven",
            Error::CodebooksDiffer => "CodebooksDiffer",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::SplitNotOnGroups => "SplitNotOnGroups",
            Error::BadTrellis => "BadTrellis",
            Error::UnknownCodebookMarker => "UnknownCodebookMarker",
            Error::BadMarker => "BadMarker",
            Error::AmbiguousScales => "AmbiguousScales",
            Error::BadScales => "BadScales",
            Error::UnsupportedProjection => "UnsupportedProjection",
            Error::UnsupportedDenseProjection => "UnsupportedDenseProjection",
            Error::UnsupportedPackedScales => "UnsupportedPackedScales",
            Error::UnsupportedBias => "UnsupportedBias",
            Error::ConfigListTooLong => "ConfigListTooLong",
            Error::NoExperts => "NoExperts",
            Error::ExpertShapesDiffer => "ExpertShapesDiffer",
            Error::BadSafetensors => "BadSafetensors",
            Error::DuplicateTensor => "DuplicateTensor",
            Error::HeaderOnlyPack => "HeaderOnlyPack",
            Error::BadSpan => "BadSpan",
            Error::ShortRead => "ShortRead",
            Error::Io => "Io",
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
        use crate::pack::Error as P;
        match e {
            P::BadSafetensors => Error::BadSafetensors,
            P::NoSafetensors => Error::BadSafetensors,
            P::BadIndex => Error::BadSafetensors,
            P::DuplicateTensor => Error::DuplicateTensor,
            P::MissingTensor => Error::MissingTensor,
            P::BadSpan => Error::BadSpan,
            P::HeaderOnlyPack => Error::HeaderOnlyPack,
            P::ShortRead => Error::ShortRead,
            P::BadMarker => Error::BadMarker,
            P::UnsupportedDType => Error::UnexpectedTensor,
            P::BadTrellis => Error::BadTrellis,
            P::UnknownCodebookMarker => Error::UnknownCodebookMarker,
            P::AmbiguousScales => Error::AmbiguousScales,
            P::BadScales => Error::BadScales,
            P::UnsupportedProjection => Error::UnsupportedProjection,
            P::UnsupportedDenseProjection => Error::UnsupportedDenseProjection,
            P::UnsupportedPackedScales => Error::UnsupportedPackedScales,
            P::UnsupportedBias => Error::UnsupportedBias,
            P::Io => Error::Io,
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

impl From<exl3_layout::Error> for Error {
    fn from(e: exl3_layout::Error) -> Self {
        match e {
            exl3_layout::Error::BadTrellis => Error::BadTrellis,
            exl3_layout::Error::UnknownCodebookMarker => Error::UnknownCodebookMarker,
            exl3_layout::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            exl3_layout::Error::NoExperts => Error::NoExperts,
            exl3_layout::Error::ExpertShapesDiffer => Error::ExpertShapesDiffer,
        }
    }
}

impl From<names::Error> for Error {
    fn from(e: names::Error) -> Self {
        match e {
            names::Error::ConfigListTooLong => Error::ConfigListTooLong,
            names::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            names::Error::SplitNotOnGroups => Error::SplitNotOnGroups,
            names::Error::NoExpert => Error::MissingTensor,
        }
    }
}

/// One EXL3 group of the rank: its stored name and the rank's part
/// (`plan.zig:14  pub const GroupPlan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupPlan {
    pub proj: Proj,
    pub prefix: String,
    pub split: Split,
    pub full: Group,
    pub part: Part,
    /// marker tensor (mul1 / mcg) whose value picks the codebook at load
    pub marker: Option<String>,
    /// wo_a: the global group index this slice is
    pub slice: u32,
}

/// `plan.zig:26  pub const NativePlan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativePlan {
    pub name: String,
    pub info: Info,
    pub slice: Slice,
    /// bytes of the rank's slice as stored
    pub bytes: u64,
}

/// One routed projection: each expert's group part, their layout on the
/// device, and the stored prefixes (`plan.zig:35  pub const ExpertsPlan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertsPlan {
    pub proj: ExpertProj,
    pub parts: Vec<Part>,
    pub prefixes: Vec<String>,
    pub layout: Layout,
}

/// `plan.zig:43  pub const LayerPlan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    pub index: u32,
    pub prefix: String,
    pub mode: Mode,
    pub groups: Vec<GroupPlan>,
    pub natives: Vec<NativePlan>,
    pub experts: [ExpertsPlan; 3],
    /// experts whose gate (w1) and up (w3) widths differ
    pub gate_up_mismatch: u32,
}

impl LayerPlan {
    /// Routed trellis bytes plus the shared expert's
    /// (`plan.zig:55  pub fn expertBytes`).
    #[must_use]
    pub fn expert_bytes(&self) -> u64 {
        let mut n: u64 = 0;
        for e in &self.experts {
            n += e.layout.trellis_bytes();
        }
        for g in &self.groups {
            match g.proj {
                Proj::SharedW1 | Proj::SharedW2 | Proj::SharedW3 => n += g.part.trellis.bytes(),
                _ => {}
            }
        }
        n
    }

    /// Everything the rank holds for the block as stored
    /// (`plan.zig:66  pub fn bytes`).
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let mut n: u64 = 0;
        for g in &self.groups {
            n += g.part.bytes();
        }
        for v in &self.natives {
            n += v.bytes;
        }
        for e in &self.experts {
            n += e.layout.trellis_bytes();
            for p in &e.parts {
                n += p.suh.bytes() + p.svh.bytes();
            }
        }
        n
    }
}

/// `plan.zig:82  pub const Dspark`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dspark {
    pub main_proj: GroupPlan,
    pub natives: Vec<NativePlan>,
    pub confidence: Option<NativePlan>,
}

/// `plan.zig:88  pub const Plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub rank: u32,
    pub world: u32,
    pub layers: Vec<LayerPlan>,
    pub top: Vec<NativePlan>,
    /// `None` when only some blocks were planned
    pub head: Option<GroupPlan>,
    pub dspark: Option<Dspark>,
    /// stored names neither planned nor on the ignore list
    pub leftovers: Vec<String>,
}

impl Plan {
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let mut n: u64 = self.head.as_ref().map_or(0, |h| h.part.bytes());
        for v in &self.top {
            n += v.bytes;
        }
        for l in &self.layers {
            n += l.bytes();
        }
        if let Some(d) = &self.dspark {
            n += d.main_proj.part.bytes();
            for v in &d.natives {
                n += v.bytes;
            }
            if let Some(c) = &d.confidence {
                n += c.bytes;
            }
        }
        n
    }
}

/// `plan.zig:110  pub const Options`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub rank: u32,
    pub world: u32,
    /// plan only these blocks (single-layer runs, header dumps)
    pub blocks: Option<Vec<u32>>,
    /// with `blocks`: also the vocabulary rows, the final norm and the head
    pub top: bool,
    /// with `blocks` and `top`: also DSpark's heads
    pub dspark: bool,
    /// TF_DSV41_FLOAT_LINEAR: a float-only backbone projection plans as a
    /// native matrix
    pub float_linear: bool,
}

struct Builder<'a> {
    c: &'a Config,
    pack: &'a Pack,
    o: &'a Options,
    used: HashSet<String>,
}

impl Builder<'_> {
    fn mark(&mut self, name: &str) -> Result<(), Error> {
        if !self.pack.has(name) {
            return Err(Error::MissingTensor);
        }
        self.used.insert(name.to_owned());
        Ok(())
    }

    fn group(
        &mut self,
        proj: Proj,
        prefix: &str,
        split: Split,
        k: u32,
        n: u32,
    ) -> Result<GroupPlan, Error> {
        let g = self.pack.group(prefix)?;
        if (k != 0 && g.k() != k) || (n != 0 && g.n() != n) {
            return Err(Error::UnexpectedShape);
        }
        for part in ["trellis", "suh", "svh"] {
            self.mark(&format!("{prefix}.{part}"))?;
        }
        let marker = self.pack.marker(prefix)?;
        if let Some(m) = &marker {
            self.mark(m)?;
        }
        let part = self.part_of(proj, g, split)?;
        Ok(GroupPlan {
            proj,
            prefix: prefix.to_owned(),
            split,
            full: g,
            part,
            marker,
            slice: 0,
        })
    }

    fn part_of(&self, proj: Proj, g: Group, split: Split) -> Result<Part, Error> {
        if proj == Proj::WqB || proj == Proj::WoB {
            return Ok(partition::output_group(
                g,
                split,
                self.c.o_groups,
                self.o.rank,
                self.o.world,
            )?);
        }
        Ok(partition::group(g, split, self.o.rank, self.o.world)?)
    }

    fn native(&mut self, name: &str, spec: &NativeSpec) -> Result<NativePlan, Error> {
        let info = self.pack.need(name)?;
        let want = spec.dims();
        let mut ok = spec.store.accepts(info.dtype) && info.rank as usize == want.len();
        if ok {
            for (w, d) in want.iter().zip(info.dims()) {
                ok = ok && *w as usize == *d;
            }
        }
        if !ok {
            return Err(Error::UnexpectedTensor);
        }
        self.mark(name)?;
        let bytes = match spec.slice {
            Slice::Whole => info.nbytes,
            Slice::VocabRows => {
                let share = partition::share(
                    info.shape[0] as u32,
                    self.o.rank as usize,
                    self.o.world as usize,
                )?;
                info.nbytes / info.shape[0] as u64 * u64::from(share.len)
            }
            Slice::Heads => {
                let s = partition::output_share(
                    info.shape[0] as u32,
                    self.c.o_groups,
                    self.o.rank as usize,
                    self.o.world as usize,
                )
                .map_err(|_| Error::SplitNotEven)?;
                info.nbytes / info.shape[0] as u64 * u64::from(s.len)
            }
        };
        Ok(NativePlan {
            name: name.to_owned(),
            info,
            slice: spec.slice,
            bytes,
        })
    }

    fn experts(
        &mut self,
        block: &str,
        index: u32,
        proj: ExpertProj,
    ) -> Result<ExpertsPlan, Error> {
        let (count, _) = self.c.experts_of(index);
        let mut parts = Vec::with_capacity(count as usize);
        let mut prefixes = Vec::with_capacity(count as usize);
        let kn = proj.kn(self.c);
        let mut codebook_marker: Option<bool> = None;
        for e in 0..count {
            let name = names::expert_name(block, e, proj);
            let g = self.group(Proj::WqA, &name, proj.split(), kn[0], kn[1])?;
            let has = g.marker.is_some();
            if let Some(m) = codebook_marker {
                if m != has {
                    return Err(Error::CodebooksDiffer);
                }
            }
            codebook_marker = Some(has);
            parts.push(g.part);
            prefixes.push(g.prefix);
        }
        let layout = Layout::of(&parts)?;
        Ok(ExpertsPlan {
            proj,
            parts,
            prefixes,
            layout,
        })
    }

    /// Whether the pack stores `prefix` as a float `.weight` alone
    /// (`plan.zig:229  fn plainOnly`).
    fn plain_only(&self, prefix: &str) -> bool {
        for part in ["trellis", "suh", "svh", "su", "sv"] {
            if self.pack.has(&format!("{prefix}.{part}")) {
                return false;
            }
        }
        self.pack.has(&format!("{prefix}.weight"))
    }

    fn plain_spec(
        &self,
        s: GroupSpec,
        index: u32,
        name: &str,
    ) -> Result<Option<NativeSpec>, Error> {
        if !self.o.float_linear || !self.c.is_backbone(index) {
            return Ok(None);
        }
        let Some(spec) = names::plain_of(s) else {
            return Ok(None);
        };
        if self.plain_only(name) {
            Ok(Some(spec))
        } else {
            Ok(None)
        }
    }

    fn layer(&mut self, index: u32) -> Result<LayerPlan, Error> {
        let block = names::block_prefix(self.c, index);
        let has_shared = self
            .pack
            .has(&format!("{block}.ffn.shared_experts.w1.trellis"));
        let specs = names::block_groups(self.c, index, self.o.rank, self.o.world, has_shared)?;
        let mut nspecs: Vec<NativeSpec> = names::block_natives(self.c, index)?.items().to_vec();
        let mut kept: Vec<GroupPlan> = Vec::with_capacity(specs.len());
        for s in specs.items() {
            let name = names::group_name(*s, &block);
            if let Some(spec) = self.plain_spec(*s, index, &name)? {
                nspecs.push(spec);
                continue;
            }
            let mut g = self.group(s.proj, &name, s.split, s.k, s.n)?;
            g.slice = s.slice;
            kept.push(g);
        }
        let mut natives = Vec::with_capacity(nspecs.len());
        for s in &nspecs {
            let name = format!("{block}.{}", s.suffix);
            natives.push(self.native(&name, s)?);
        }
        // the other ranks' wo_a groups are theirs to read: mark them so
        // coverage holds on every rank
        for g in 0..self.c.o_groups {
            let pre = format!("{block}.attn.wo_a.slice.{g}");
            for part in ["trellis", "suh", "svh"] {
                self.mark(&format!("{pre}.{part}"))?;
            }
            if let Some(m) = self.pack.marker(&pre)? {
                self.mark(&m)?;
            }
        }
        let e1 = self.experts(&block, index, ExpertProj::W1)?;
        let e2 = self.experts(&block, index, ExpertProj::W2)?;
        let e3 = self.experts(&block, index, ExpertProj::W3)?;
        let mut gate_up_mismatch = 0u32;
        for (w1, w3) in e1.layout.words.iter().zip(e3.layout.words.iter()) {
            if w1 != w3 {
                gate_up_mismatch += 1;
            }
        }
        Ok(LayerPlan {
            index,
            prefix: block,
            mode: self.c.mode(index),
            groups: kept,
            natives,
            experts: [e1, e2, e3],
            gate_up_mismatch,
        })
    }

    /// The latest mtp.i holding `suffix` (as a tensor, a group or a .weight)
    /// (`plan.zig:284  fn findDspark`).
    fn find_dspark(&self, suffix: &str) -> Option<String> {
        let mut i = self.c.mtp_layers;
        while i > 0 {
            i -= 1;
            let base = format!("mtp.{i}.{suffix}");
            for ext in ["", ".trellis", ".weight"] {
                if self.pack.has(&format!("{base}{ext}")) {
                    return Some(base);
                }
            }
        }
        None
    }

    fn dspark(&mut self) -> Result<Option<Dspark>, Error> {
        if self.c.mtp_layers == 0 {
            return Ok(None);
        }
        let Some(mp) = self.find_dspark(names::DSPARK_MAIN_PROJ) else {
            return Ok(None);
        };
        let main_proj = self.group(
            Proj::WqA,
            &mp,
            Split::Whole,
            3 * self.c.hidden,
            self.c.hidden,
        )?;
        let specs = names::dspark_natives(self.c)?;
        let mut natives = Vec::with_capacity(specs.len());
        for s in specs.items() {
            let stem = s
                .suffix
                .strip_suffix(".weight")
                .unwrap_or(s.suffix);
            let base = self.find_dspark(stem).ok_or(Error::MissingTensor)?;
            natives.push(self.native(&format!("{base}.weight"), s)?);
        }
        let mut confidence = None;
        if let Some(base) = self.find_dspark("confidence_head.proj") {
            let name = format!("{base}.weight");
            let info = self.pack.need(&name)?;
            let mut n: u64 = 1;
            for &d in info.dims() {
                n *= d as u64;
            }
            if !matches!(
                info.dtype,
                tensorfold_core::DType::F32
                    | tensorfold_core::DType::BF16
                    | tensorfold_core::DType::F16
            ) || n != u64::from(self.c.hidden + self.c.dspark_markov_rank)
            {
                return Err(Error::UnexpectedTensor);
            }
            self.mark(&name)?;
            confidence = Some(NativePlan {
                name,
                info,
                slice: Slice::Whole,
                bytes: info.nbytes,
            });
        }
        Ok(Some(Dspark {
            main_proj,
            natives,
            confidence,
        }))
    }
}

/// Heads split by whole output groups; expert and vocabulary slices keep
/// whole 128-column blocks (`plan.zig:325  pub fn build`).
///
/// # Errors
/// [`Error::BadWorld`], [`Error::LayerOutOfBounds`] or any plan refusal.
pub fn build(c: &Config, pack: &Pack, o: &Options) -> Result<Plan, Error> {
    if o.world == 0 || o.rank >= o.world {
        return Err(Error::BadWorld);
    }
    if o.world != 3
        && (c.heads % o.world != 0 || c.o_groups % o.world != 0)
    {
        return Err(Error::BadWorld);
    }
    if partition::output_groups(c.o_groups, o.rank as usize, o.world as usize).is_err()
        || partition::share(c.vocab, o.rank as usize, o.world as usize).is_err()
        || partition::share(c.expert_width, o.rank as usize, o.world as usize).is_err()
    {
        return Err(Error::BadWorld);
    }
    let mut b = Builder {
        c,
        pack,
        o,
        used: HashSet::new(),
    };
    let full = o.blocks.is_none();
    let indices: Vec<u32> = match &o.blocks {
        Some(bl) => bl.clone(),
        None => (0..c.all_layers()).collect(),
    };
    let mut layers = Vec::with_capacity(indices.len());
    for index in indices {
        if index >= c.all_layers() {
            return Err(Error::LayerOutOfBounds);
        }
        layers.push(b.layer(index)?);
    }
    let mut top: Vec<NativePlan> = Vec::new();
    let mut head: Option<GroupPlan> = None;
    let mut ds: Option<Dspark> = None;
    if full || o.top {
        let tspecs = names::top_natives(c)?;
        for s in tspecs.items() {
            top.push(b.native(s.suffix, s)?);
        }
        head = Some(b.group(
            Proj::WqA,
            names::HEAD.suffix,
            Split::Col,
            c.hidden,
            c.vocab,
        )?);
        if full || o.dspark {
            ds = b.dspark()?;
        }
    }
    let mut leftovers = Vec::new();
    if full {
        for (k, _) in pack.names() {
            if b.used.contains(k) || names::ignored(k, |s| pack.has(s)) {
                continue;
            }
            leftovers.push(k.to_owned());
        }
    }
    Ok(Plan {
        rank: o.rank,
        world: o.world,
        layers,
        top,
        head,
        dspark: ds,
        leftovers,
    })
}

/// Shared storage owners borrow the Pack; the plan owns its list and prefixes
/// (`plan.zig:375  pub const CheckpointPlan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointPlan {
    pub projections: Vec<Item>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub prefix: String,
    pub storage: Projection,
}

impl CheckpointPlan {
    /// Upstream: `plan.zig:379  pub fn init`.
    ///
    /// # Errors
    /// Any projection refusal.
    pub fn init(pack: &Pack, prefixes: &[&str]) -> Result<CheckpointPlan, Error> {
        let mut projections = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            projections.push(Item {
                prefix: (*prefix).to_owned(),
                storage: pack.projection(prefix)?,
            });
        }
        Ok(CheckpointPlan { projections })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::DType;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-plan-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `plan.zig:352  test "an F16 router bias plans as its stored
    /// slice; an F16 sink is still refused"`.
    #[test]
    fn an_f16_router_bias_plans_as_its_stored_slice_an_f16_sink_is_still_refused() {
        let c = Config::default();
        let (count, _) = c.experts_of(42);
        let data = crate::pack::image(&[
            crate::pack::Spec {
                name: "mtp.0.ffn.gate.bias",
                dtype: "F16",
                shape: &[count as usize],
                fill: 0,
            },
            crate::pack::Spec {
                name: "mtp.0.attn.attn_sink",
                dtype: "F16",
                shape: &[c.heads as usize],
                fill: 0,
            },
        ])
        .unwrap();
        let tmp = tmp_dir("bias");
        std::fs::write(tmp.join("model.safetensors"), &data).unwrap();
        let p = Pack::open(&tmp).unwrap();
        let o = Options {
            rank: 0,
            world: 1,
            ..Options::default()
        };
        let mut b = Builder {
            c: &c,
            pack: &p,
            o: &o,
            used: HashSet::new(),
        };
        let mut bias: Option<NativeSpec> = None;
        let mut sink: Option<NativeSpec> = None;
        for s in names::block_natives(&c, 42).unwrap().items() {
            if s.suffix == "ffn.gate.bias" {
                bias = Some(*s);
            }
            if s.suffix == "attn.attn_sink" {
                sink = Some(*s);
            }
        }
        let v = b.native("mtp.0.ffn.gate.bias", &bias.unwrap()).unwrap();
        assert_eq!(2 * u64::from(count), v.bytes);
        assert_eq!(
            Err(Error::UnexpectedTensor),
            b.native("mtp.0.attn.attn_sink", &sink.unwrap())
        );
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Mirrors `plan.zig:382  test "CUDA rank planning selects EXL3 over a kept
    /// dense sibling from headers alone"`.
    #[test]
    fn cuda_rank_planning_selects_exl3_over_a_kept_dense_sibling_from_headers_alone() {
        let prefix = "layers.2.attn.compressor.wkv";
        let mut p = Pack::new();
        let dense = "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}}";
        let quant = "{\"layers.2.attn.compressor.wkv.trellis\":{\"dtype\":\"I16\",\"shape\":[320,32,80],\"data_offsets\":[0,1638400]},\"layers.2.attn.compressor.wkv.suh\":{\"dtype\":\"F16\",\"shape\":[5120],\"data_offsets\":[1638400,1648640]},\"layers.2.attn.compressor.wkv.svh\":{\"dtype\":\"F16\",\"shape\":[512],\"data_offsets\":[1648640,1649664]}}";
        p.add_header("native.safetensors", dense, 5242880).unwrap();
        p.add_header("layer-02.safetensors", quant, 1649664).unwrap();
        let c = Config::default();
        for rank in [0u32, 1] {
            let o = Options {
                rank,
                world: 2,
                ..Options::default()
            };
            let mut b = Builder {
                c: &c,
                pack: &p,
                o: &o,
                used: HashSet::new(),
            };
            let g = b
                .group(Proj::WqA, prefix, Split::Whole, 5120, 512)
                .unwrap();
            assert_eq!(10, g.full.k2());
            assert_eq!(1638400, g.part.trellis.bytes());
            assert!(!b.used.contains("layers.2.attn.compressor.wkv.weight"));
            assert!(names::ignored("layers.2.attn.compressor.wkv.weight", |s| p.has(s)));
        }
        assert!(matches!(
            p.projection(prefix).unwrap(),
            Projection::Dense { .. }
        ));
        let mut reversed = Pack::new();
        reversed
            .add_header("layer-02.safetensors", quant, 1649664)
            .unwrap();
        reversed
            .add_header("native.safetensors", dense, 5242880)
            .unwrap();
        assert_eq!(10, reversed.group(prefix).unwrap().k2());
        assert!(reversed.set_dtype("layers.2.attn.compressor.wkv.trellis", DType::F16));
        assert_eq!(Err(Error::BadTrellis), reversed.group(prefix).map_err(Error::from));
        p.remove_tensor("layers.2.attn.compressor.wkv.weight");
        assert_eq!(10, p.group(prefix).unwrap().k2());
        p.remove_tensor("layers.2.attn.compressor.wkv.trellis");
        assert_eq!(Err(Error::MissingTensor), p.group(prefix).map_err(Error::from));
        p.add_header("dense-only.safetensors", dense, 5242880).unwrap();
        assert_eq!(Err(Error::UnsupportedDenseProjection), p.group(prefix).map_err(Error::from));
    }

    /// Mirrors `plan.zig:421  test "TF_DSV41_FLOAT_LINEAR off refuses a
    /// float-only projection; on, it plans as a native matrix"`.
    #[test]
    fn float_linear_off_refuses_a_float_only_projection_on_it_plans_as_a_native_matrix() {
        let prefix = "layers.2.attn.compressor.wkv";
        let c = Config::default();
        let mut p = Pack::new();
        p.add_header(
            "float.safetensors",
            "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}}",
            5242880,
        )
        .unwrap();
        let spec = GroupSpec {
            proj: Proj::CompWkv,
            suffix: "attn.compressor.wkv",
            slice: 0,
            split: Split::Whole,
            k: c.hidden,
            n: c.head_dim,
        };
        let o_off = Options {
            rank: 1,
            world: 2,
            ..Options::default()
        };
        let mut off = Builder {
            c: &c,
            pack: &p,
            o: &o_off,
            used: HashSet::new(),
        };
        assert_eq!(None, off.plain_spec(spec, 2, prefix).unwrap());
        assert_eq!(
            Err(Error::MissingTensor),
            off.group(spec.proj, prefix, spec.split, spec.k, spec.n)
        );
        let o_on = Options {
            rank: 1,
            world: 2,
            float_linear: true,
            ..Options::default()
        };
        let mut on = Builder {
            c: &c,
            pack: &p,
            o: &o_on,
            used: HashSet::new(),
        };
        let ns = on.plain_spec(spec, 2, prefix).unwrap().unwrap();
        let v = on.native("layers.2.attn.compressor.wkv.weight", &ns).unwrap();
        assert_eq!(5242880, v.bytes);
        assert!(on.used.contains("layers.2.attn.compressor.wkv.weight"));
        // these keep their group: a DSpark block, a rank-split or unlisted
        // projection, one also stored as EXL3
        assert_eq!(None, on.plain_spec(spec, c.layers, prefix).unwrap());
        assert_eq!(
            None,
            names::plain_of(GroupSpec { split: Split::Col, ..spec })
        );
        assert_eq!(
            None,
            names::plain_of(GroupSpec {
                proj: Proj::Wkv,
                suffix: "attn.wkv",
                ..spec
            })
        );
        let on_used = on.used.clone();
        drop(on);
        p.add_header(
            "layer-02.safetensors",
            "{\"layers.2.attn.compressor.wkv.trellis\":{\"dtype\":\"I16\",\"shape\":[320,32,80],\"data_offsets\":[0,1638400]}}",
            1638400,
        )
        .unwrap();
        let on = Builder {
            c: &c,
            pack: &p,
            o: &o_on,
            used: on_used,
        };
        assert_eq!(None, on.plain_spec(spec, 2, prefix).unwrap());
    }

    /// Mirrors `plan.zig:447  test "TF_DSV41_FLOAT_LINEAR leaves a dense
    /// projection with rotation scales refused, on or off"`.
    #[test]
    fn float_linear_leaves_a_dense_projection_with_rotation_scales_refused_on_or_off() {
        let prefix = "layers.2.attn.compressor.wkv";
        let c = Config::default();
        let mut p = Pack::new();
        p.add_header(
            "dense.safetensors",
            "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]},\"layers.2.attn.compressor.wkv.suh\":{\"dtype\":\"F16\",\"shape\":[5120],\"data_offsets\":[5242880,5253120]},\"layers.2.attn.compressor.wkv.svh\":{\"dtype\":\"F16\",\"shape\":[512],\"data_offsets\":[5253120,5254144]}}",
            5254144,
        )
        .unwrap();
        let spec = GroupSpec {
            proj: Proj::CompWkv,
            suffix: "attn.compressor.wkv",
            slice: 0,
            split: Split::Whole,
            k: c.hidden,
            n: c.head_dim,
        };
        for on in [false, true] {
            let o = Options {
                rank: 1,
                world: 2,
                float_linear: on,
                ..Options::default()
            };
            let mut b = Builder {
                c: &c,
                pack: &p,
                o: &o,
                used: HashSet::new(),
            };
            assert_eq!(None, b.plain_spec(spec, 2, prefix).unwrap());
            assert_eq!(
                Err(Error::UnsupportedDenseProjection),
                b.group(spec.proj, prefix, spec.split, spec.k, spec.n)
            );
        }
    }

    const DSQ_PUBLIC_CONFIG: &str = include_str!("../fixtures/flash1017-dsq-config.json");

    /// `dsq_storage_test.zig:13` `groupImage`: a synthetic trellis group image.
    fn dsq_group_image(words: usize, output_scale: usize, marker: bool) -> Vec<u8> {
        let trellis = [8, 8, words];
        let suh = [128];
        let svh = [output_scale];
        let mut specs = vec![
            crate::pack::Spec { name: "p.trellis", dtype: "I16", shape: &trellis, fill: 7 },
            crate::pack::Spec { name: "p.suh", dtype: "F16", shape: &suh, fill: 0 },
            crate::pack::Spec { name: "p.svh", dtype: "F16", shape: &svh, fill: 0 },
        ];
        if marker {
            specs.push(crate::pack::Spec { name: "p.mul1", dtype: "I32", shape: &[], fill: 0 });
        }
        crate::pack::image(&specs).unwrap()
    }

    /// Mirrors `dsq_storage_test.zig:23` "dsq admission: config does not waive
    /// native trellis, scale, header or marker checks".
    #[test]
    fn dsq_admission_config_does_not_waive_trellis_scale_header_or_marker_checks() {
        Config::parse(DSQ_PUBLIC_CONFIG).unwrap();

        let bad_shape = dsq_group_image(8, 128, true);
        let mut shapes = Pack::init();
        shapes.add_header_dump("shape", &bad_shape).unwrap();
        assert_eq!(CheckpointPlan::init(&shapes, &["p"]), Err(Error::BadTrellis));

        let bad_scale = dsq_group_image(32, 64, true);
        let mut scales = Pack::init();
        scales.add_header_dump("scale", &bad_scale).unwrap();
        assert_eq!(CheckpointPlan::init(&scales, &["p"]), Err(Error::BadScales));

        let odd = dsq_group_image(24, 128, false);
        let mut missing_marker = Pack::init();
        missing_marker.add_header_dump("odd", &odd).unwrap();
        assert_eq!(CheckpointPlan::init(&missing_marker, &["p"]), Err(Error::BadMarker));

        let mm_trellis = [8, 8, 32];
        let mm_scale = [128];
        let mm_marker = [1];
        let malformed_marker = crate::pack::image(&[
            crate::pack::Spec { name: "p.trellis", dtype: "I16", shape: &mm_trellis, fill: 0 },
            crate::pack::Spec { name: "p.suh", dtype: "F16", shape: &mm_scale, fill: 0 },
            crate::pack::Spec { name: "p.svh", dtype: "F16", shape: &mm_scale, fill: 0 },
            crate::pack::Spec { name: "p.mul1", dtype: "I32", shape: &mm_marker, fill: 0 },
        ])
        .unwrap();
        let mut markers = Pack::init();
        markers.add_header_dump("marker", &malformed_marker).unwrap();
        assert_eq!(CheckpointPlan::init(&markers, &["p"]), Err(Error::BadMarker));
        assert_eq!(exl3_layout::from_marker(0), Err(exl3_layout::Error::UnknownCodebookMarker));

        let mut truncated = Pack::init();
        assert_eq!(
            truncated.add_header_dump("truncated", &[1, 2, 3]),
            Err(crate::pack::Error::BadSafetensors)
        );
    }

    /// Mirrors `dsq_storage_test.zig:58` "dsq admission: native file bytes
    /// select mul1 and invalid magic is refused without changing storage".
    #[test]
    fn dsq_admission_native_bytes_select_mul1_and_invalid_magic_is_refused() {
        use std::io::{Seek, SeekFrom, Write};

        Config::parse(DSQ_PUBLIC_CONFIG).unwrap();
        let mut image = dsq_group_image(32, 128, true);
        let n = image.len();
        image[n - 4..].copy_from_slice(&exl3_layout::MARKER_MUL1.to_le_bytes());
        let dir = tmp_dir("dsq-native");
        let path = dir.join("model.safetensors");
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.write_all(&image).unwrap();
        file.flush().unwrap();

        let pack = Pack::open(&dir).unwrap();
        let pl = CheckpointPlan::init(&pack, &["p"]).unwrap();
        assert_eq!(pack.codebook("p").unwrap(), exl3_layout::Codebook::Mul1);
        let Projection::Exl3 { geometry, .. } = pl.projections[0].storage else {
            panic!("expected exl3 storage");
        };
        assert_eq!(geometry.k2(), 4);
        let info = pack.get("p.trellis").unwrap();
        let mut bytes = vec![0u8; info.nbytes as usize];
        pack.read(
            info,
            crate::pack::Span { offset: 0, len: info.nbytes, stride: 0, count: 1 },
            &mut bytes,
        )
        .unwrap();
        assert!(bytes.iter().all(|&b| b == 7));

        file.seek(SeekFrom::End(-4)).unwrap();
        file.write_all(&[0, 0, 0, 0]).unwrap();
        file.flush().unwrap();
        assert_eq!(pack.codebook("p"), Err(crate::pack::Error::UnknownCodebookMarker));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
