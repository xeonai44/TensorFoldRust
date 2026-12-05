//! The placement planner: every tensor to ranks under one layout
//! (pipeline x tensor, experts spread or split), deterministically.
//!
//! Port of `zig/src/cluster/plan.zig` (274 lines). The placements ride
//! the port's owned Vecs where upstream slices an arena; the digest is
//! the incremental Wyhash over the layout, the options and the
//! canonically ordered placements (file, then offset), so tensor order
//! never matters.

use crate::canon;
use crate::checkpoint;
use crate::model;
use crate::node;
use crate::roles;
use tensorfold_core::wyhash::Wyhash;

/// Converged: one lane round spans every node, prompt rows and decode
/// rows together. Disaggregated: prefill and decode sets (upstream
/// plan.zig:13 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Converged,
    Disaggregated,
}

/// Degrees; 0 means the planner chooses. nodes = pipeline x tensor;
/// expert divides tensor (1: every expert split by TP) (upstream
/// plan.zig:16 Layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub tensor: u32,
    pub pipeline: u32,
    pub expert: u32,
}

/// The MLA latent input's split (upstream plan.zig:22 LatentIn).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentIn {
    Replicate,
    Column,
}

/// MLA attention by heads (the latent cache replicated on every rank) or
/// by streams (weights replicated, caches split) (upstream plan.zig:25
/// MlaSplit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaSplit {
    Heads,
    Streams,
}

/// The planner's options (upstream plan.zig:27 Options — the defaults as
/// `Default`).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub mode: Mode,
    pub layout: Layout,
    /// Canonical reduction slices for every tensor-parallel sum (a power
    /// of two dividing the heads).
    pub slices: u32,
    /// Canonical expert groups for the routed sum (a power of two
    /// dividing the experts).
    pub groups: u32,
    /// Column split costs one more step a MoE layer and saves every rank
    /// three quarters of the latent input reads.
    pub latent_in: LatentIn,
    pub mla: MlaSplit,
    pub streams: u32,
    pub context: u64,
    pub rows: u32,
    pub chunk: u32,
    pub drafter_bytes: u64,
    /// The drafter reads the target's whole LM head on the leader.
    pub drafter_head: bool,
    pub vision: bool,
    pub margin: u64,
    pub os_floor: u64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            mode: Mode::Converged,
            layout: Layout::default(),
            slices: 8,
            groups: 8,
            latent_in: LatentIn::Column,
            mla: MlaSplit::Heads,
            streams: 1,
            context: 131072,
            rows: 16,
            chunk: 512,
            drafter_bytes: 0,
            drafter_head: true,
            vision: false,
            margin: 4 * node::GIB,
            os_floor: 16 * node::GIB,
        }
    }
}

/// The placement kinds (upstream plan.zig:49 Kind — the u3 backing as
/// the port's u8 discriminants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Replicate = 0,
    Column = 1,
    Row = 2,
    Expert = 3,
    Single = 4,
    Skip = 5,
}

/// One tensor's place: its stage, and for experts the EP block that
/// holds it, for singles the rank (upstream plan.zig:52 Place — the
/// packed u32: kind u3, stage u8, owner u12, rest zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub kind: Kind,
    pub stage: u8,
    pub owner: u16,
}

impl Place {
    const fn new(kind: Kind, stage: u8, owner: u16) -> Place {
        Place { kind, stage, owner }
    }
}

/// One pipeline stage's shape (upstream plan.zig:54 Stage).
#[derive(Clone, Debug)]
pub struct Stage {
    pub layers: canon::Range,
    /// Ranks [first, first + tensor).
    pub first: u32,
    pub tensor: u32,
    pub expert: u32,
    pub slices: Vec<canon::Range>,
    /// Expert groups per EP block.
    pub groups: Vec<canon::Range>,
}

/// The plan over one checkpoint (upstream plan.zig:65 Plan — the port's
/// owned Vecs make the shallow copy a clone, the admission's fits-at
/// walk needing it).
#[derive(Clone)]
pub struct Plan {
    pub opts: Options,
    pub nodes: Vec<node::Inventory>,
    pub layout: Layout,
    pub stages: Vec<Stage>,
    pub stage_of: Vec<u8>,
    pub place: Vec<Place>,
    pub digest: u64,
}

impl Plan {
    pub fn ranks(&self) -> u32 {
        self.nodes.len() as u32
    }

    /// The rank that runs a stream's MLA attention when it is split by
    /// streams (the leader picks slots to balance) (upstream plan.zig:79
    /// streamOwner).
    pub fn stream_owner(&self, stage: u32, slot: u32) -> u32 {
        let st = &self.stages[stage as usize];
        st.first + slot % st.tensor
    }

    pub fn stage_of_rank(&self, r: u32) -> u32 {
        for (i, s) in self.stages.iter().enumerate() {
            if r >= s.first && r < s.first + s.tensor {
                return i as u32;
            }
        }
        panic!("rank {r} belongs to no stage")
    }

    /// The bytes of tensor `t` that rank `r` holds (upstream plan.zig:90
    /// bytesOn).
    pub fn bytes_on(&self, t: &checkpoint::Tensor, i: usize, r: u32) -> u64 {
        let pl = self.place[i];
        let st = &self.stages[pl.stage as usize];
        match pl.kind {
            Kind::Skip => 0,
            Kind::Single => {
                if pl.owner as u32 == r {
                    t.bytes
                } else {
                    0
                }
            }
            _ => {
                if r < st.first || r >= st.first + st.tensor {
                    return 0;
                }
                let local = (r - st.first) as usize;
                match pl.kind {
                    Kind::Replicate => t.bytes,
                    Kind::Column | Kind::Row => {
                        share(t.bytes, st.slices[local], self.opts.slices)
                    }
                    Kind::Expert => {
                        let per = st.tensor / st.expert;
                        if local as u32 / per != pl.owner as u32 {
                            0
                        } else if per == 1 {
                            t.bytes
                        } else {
                            t.bytes / per as u64
                        }
                    }
                    Kind::Skip | Kind::Single => unreachable!(),
                }
            }
        }
    }
}

/// A rank's share of a tensor's bytes over its slice (upstream plan.zig:110
/// share).
pub fn share(bytes: u64, r: canon::Range, units: u32) -> u64 {
    (bytes as u128 * r.len() as u128 / units as u128) as u64
}

/// The planner's failures (upstream plan.zig:114 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    NoNodes,
    BadLayout,
    BadSlices,
    BadGroups,
    TooManyStages,
}

/// The layout the planner chooses when a degree is 0: one stage with
/// tensor parallelism over every node, experts spread over all (upstream
/// plan.zig:117 resolve).
pub fn resolve(s: &model::Shape, n: u32, want: Layout) -> Result<Layout, PlanError> {
    if n == 0 {
        return Err(PlanError::NoNodes);
    }
    let mut l = want;
    if l.pipeline == 0 && l.tensor == 0 {
        l.pipeline = 1;
    }
    if l.pipeline == 0 {
        l.pipeline = n / l.tensor;
    }
    if l.tensor == 0 {
        l.tensor = n / l.pipeline;
    }
    if l.pipeline * l.tensor != n {
        return Err(PlanError::BadLayout);
    }
    if l.expert == 0 {
        l.expert = if s.experts > 0 { l.tensor } else { 1 };
    }
    if l.tensor % l.expert != 0 || l.pipeline > s.layers || l.pipeline > 255 {
        return Err(PlanError::BadLayout);
    }
    Ok(l)
}

/// Plan `c` over `nodes` (in id order; rank = index, rank 0 leads)
/// (upstream plan.zig:130 plan).
pub fn plan(
    c: &checkpoint::Checkpoint,
    s: &model::Shape,
    nodes: &[node::Inventory],
    opts: Options,
) -> Result<Plan, PlanError> {
    if !opts.slices.is_power_of_two() || (s.heads > 0 && s.heads % opts.slices != 0) {
        return Err(PlanError::BadSlices);
    }
    if s.experts > 0
        && (!opts.groups.is_power_of_two() || s.experts % opts.groups != 0)
    {
        return Err(PlanError::BadGroups);
    }
    let n = nodes.len() as u32;
    let layout = resolve(s, n, opts.layout)?;
    let mut p = Plan {
        opts,
        nodes: nodes.to_vec(),
        layout,
        stages: Vec::new(),
        stage_of: vec![0; s.layers as usize],
        place: Vec::with_capacity(c.tensors.len()),
        digest: 0,
    };
    build_stages(&mut p, c, s);
    for t in &c.tensors {
        p.place.push(place_of(&p, s, t));
    }
    p.digest = digest_of(&p, c);
    Ok(p)
}

fn weight(inv: &node::Inventory) -> u64 {
    if inv.bandwidth > 0 {
        inv.bandwidth
    } else {
        inv.gpu_limit.max(1)
    }
}

fn build_stages(p: &mut Plan, c: &checkpoint::Checkpoint, s: &model::Shape) {
    let l = p.layout;
    let mut layer_bytes = vec![0u64; s.layers as usize];
    for t in &c.tensors {
        if let Some(x) = t.class.layer {
            if (x as usize) < s.layers as usize {
                layer_bytes[x as usize] += t.bytes;
            }
        }
    }
    let mut stage_weight = vec![0u64; l.pipeline as usize];
    for (i, w) in stage_weight.iter_mut().enumerate() {
        *w = p.nodes[i * l.tensor as usize..(i + 1) * l.tensor as usize]
            .iter()
            .map(|inv| inv.gpu_limit.max(1) / node::GIB)
            .sum();
    }
    let mut layer_ranges = vec![canon::Range::default(); l.pipeline as usize];
    split_layers(&layer_bytes, &stage_weight, &mut layer_ranges);
    for (i, r) in layer_ranges.iter().enumerate() {
        let mut st = Stage {
            layers: *r,
            first: (i as u32) * l.tensor,
            tensor: l.tensor,
            expert: l.expert,
            slices: Vec::with_capacity(l.tensor as usize),
            groups: Vec::with_capacity(l.expert as usize),
        };
        let ws: Vec<u64> = p.nodes[st.first as usize..(st.first + l.tensor) as usize]
            .iter()
            .map(weight)
            .collect();
        st.slices = vec![canon::Range::default(); l.tensor as usize];
        canon::partition(p.opts.slices, &ws, &mut st.slices);
        let per = (l.tensor / l.expert) as usize;
        let mut bw = vec![0u64; l.expert as usize];
        for (b, w) in bw.iter_mut().enumerate() {
            *w = ws[b * per..(b + 1) * per].iter().sum();
        }
        if s.experts > 0 {
            st.groups = vec![canon::Range::default(); l.expert as usize];
            canon::partition(p.opts.groups, &bw, &mut st.groups);
        } else {
            st.groups = vec![canon::Range::default(); l.expert as usize];
        }
        for x in st.layers.begin..st.layers.end {
            p.stage_of[x as usize] = i as u8;
        }
        p.stages.push(st);
    }
}

/// Contiguous layer ranges with each stage's bytes in proportion to its
/// weight (greedy on the running sum, deterministic) (upstream plan.zig:177
/// splitLayers).
fn split_layers(bytes: &[u64], weights: &[u64], out: &mut [canon::Range]) {
    let total: u128 = bytes.iter().map(|b| *b as u128).sum();
    let wsum: u128 = weights.iter().map(|w| *w as u128).sum();
    let mut at = 0u32;
    let mut run: u128 = 0;
    let mut wrun: u128 = 0;
    let out_len = out.len();
    for (i, r) in out.iter_mut().enumerate() {
        wrun += weights[i] as u128;
        // upstream's zero-weight total keeps the target at the whole
        let target = total.checked_mul(wrun).and_then(|x| x.checked_div(wsum)).unwrap_or(total);
        let left_stages = (out_len - i - 1) as u32;
        let begin = at;
        while at < (bytes.len() as u32).saturating_sub(left_stages)
            && (run + bytes[at as usize] as u128 <= target
                || at == begin
                || i == out_len - 1)
        {
            run += bytes[at as usize] as u128;
            at += 1;
        }
        r.begin = begin;
        r.end = at;
    }
}

fn place_of(p: &Plan, s: &model::Shape, t: &checkpoint::Tensor) -> Place {
    let role = t.class.role;
    let layer = t.class.layer;
    let stage: u8 = match layer {
        Some(x) => {
            if (x as usize) < s.layers as usize {
                p.stage_of[x as usize]
            } else {
                0
            }
        }
        None => match role {
            roles::Role::Head | roles::Role::FinalNorm => (p.stages.len() - 1) as u8,
            _ => 0,
        },
    };
    if let Some(x) = layer {
        if x as usize >= s.layers as usize {
            return Place::new(Kind::Single, 0, 0);
        }
    }
    let by_streams = p.opts.mla == MlaSplit::Streams
        && layer.is_some()
        && s.kind(layer.unwrap()) == model::Attention::Mla;
    match role {
        roles::Role::AttnCol | roles::Role::AttnRow | roles::Role::AttnRep => {
            if by_streams {
                return Place::new(Kind::Replicate, stage, 0);
            }
        }
        roles::Role::Vision => {
            return Place::new(
                if p.opts.vision { Kind::Single } else { Kind::Skip },
                0,
                0,
            )
        }
        roles::Role::Draft => return Place::new(Kind::Single, 0, 0),
        roles::Role::Expert => {
            let Some(e) = t.class.expert else {
                return Place::new(Kind::Replicate, stage, 0);
            };
            let st = &p.stages[stage as usize];
            let group = (e as u64 * p.opts.groups as u64 / s.experts as u64) as u32;
            return Place::new(Kind::Expert, stage, canon::owner(&st.groups, group) as u16);
        }
        roles::Role::LatentIn => {
            return Place::new(
                if p.opts.latent_in == LatentIn::Column {
                    Kind::Column
                } else {
                    Kind::Replicate
                },
                stage,
                0,
            )
        }
        roles::Role::LatentOut => return Place::new(Kind::Row, stage, 0),
        _ => {}
    }
    let kind = match roles::split(role) {
        roles::Split::Column => Kind::Column,
        roles::Split::Row => Kind::Row,
        _ => Kind::Replicate,
    };
    if kind == Kind::Replicate || p.stages[stage as usize].tensor == 1 {
        return Place::new(Kind::Replicate, stage, 0);
    }
    let dim = if kind == Kind::Row {
        t.shape[t.rank.saturating_sub(1) as usize]
    } else {
        t.shape[0]
    };
    if t.rank == 0 || dim % p.opts.slices as u64 != 0 {
        return Place::new(Kind::Replicate, stage, 0);
    }
    Place::new(kind, stage, 0)
}

/// Hash the layout and every placement in canonical order (file, then
/// offset), so tensor order never matters (upstream plan.zig:233
/// digestOf — the seed is "PLAN").
fn digest_of(p: &Plan, c: &checkpoint::Checkpoint) -> u64 {
    const SEED: u64 = 0x504c414e;
    let mut h = Wyhash::init(SEED);
    // the layout's three u32s (upstream hashes the struct's bytes)
    for v in [p.layout.tensor, p.layout.pipeline, p.layout.expert] {
        h.update(&v.to_le_bytes());
    }
    h.update(&p.opts.slices.to_le_bytes());
    h.update(&p.opts.groups.to_le_bytes());
    // the mode, latent_in and mla enums' discriminants
    h.update(&[(p.opts.mode == Mode::Disaggregated) as u8]);
    h.update(&[(p.opts.latent_in == LatentIn::Column) as u8]);
    h.update(&[match p.opts.mla {
        MlaSplit::Heads => 0u8,
        MlaSplit::Streams => 1,
    }]);
    for n in &p.nodes {
        h.update(&n.id.to_le_bytes());
    }
    for st in &p.stages {
        h.update(&st.layers.begin.to_le_bytes());
        h.update(&st.layers.end.to_le_bytes());
        for r in &st.slices {
            h.update(&r.begin.to_le_bytes());
            h.update(&r.end.to_le_bytes());
        }
        for r in &st.groups {
            h.update(&r.begin.to_le_bytes());
            h.update(&r.end.to_le_bytes());
        }
    }
    let mut order: Vec<u32> = (0..c.tensors.len() as u32).collect();
    order.sort_by(|x, y| {
        let tx = &c.tensors[*x as usize];
        let ty = &c.tensors[*y as usize];
        let fx = &c.files[tx.file as usize].name;
        let fy = &c.files[ty.file as usize].name;
        fx.cmp(fy).then(tx.start.cmp(&ty.start))
    });
    for i in order {
        let t = &c.tensors[i as usize];
        h.update(c.files[t.file as usize].name.as_bytes());
        h.update(&t.start.to_le_bytes());
        let pl = &p.place[i as usize];
        // the place's three fields (upstream hashes the packed u32)
        h.update(&[pl.kind as u8]);
        h.update(&pl.stage.to_le_bytes());
        h.update(&pl.owner.to_le_bytes());
    }
    h.final_()
}

/// The test fixtures other modules' tests ride (upstream's plan_test.zig
/// pub fns; this module compiles under test only).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::budget;
    use crate::checkpoint::{Checkpoint, File};
    use crate::estimate;
    use crate::model::Attention;

    /// One fake Mac Studio (upstream plan_test.zig:12 studio).
    pub(crate) fn studio(i: usize, memory: u64, wired_mb: u64) -> node::Inventory {
        node::Inventory {
            id: 1000 + i as u64,
            name: node::Name::of(&format!("studio{}", i + 1)),
            chip: node::Name::of("Apple M3 Ultra"),
            gpu_cores: 80,
            memory,
            wired_limit_mb: wired_mb,
            gpu_limit: node::gpu_limit_for(memory, wired_mb),
            bandwidth: node::bandwidth_of(b"Apple M3 Ultra"),
            free: memory / 2,
            disk_free: 2 << 40,
            ..node::Inventory::default()
        }
    }

    /// K3's tensor table from its literal shape and real shard sizes
    /// (TF_K3_DIR's files.tsv when set) (upstream plan_test.zig:29 k3).
    pub(crate) fn k3() -> Checkpoint {
        let s = model::k3();
        let mut files: Vec<File> = (0..s.layers as usize + 3)
            .map(|i| {
                let kda = i < s.layers as usize
                    && s.kind(i as u32) == Attention::Linear;
                let size: u64 = if i == 0 {
                    2_341_216_112
                } else if i < s.layers as usize {
                    if kda { 16_990_911_504 } else { 16_567_501_776 }
                } else if i == s.layers as usize {
                    4_697_664_072
                } else if i == s.layers as usize + 1 {
                    92_289_328
                } else {
                    802_448_352
                };
                File {
                    name: format!(
                        "model-{:0>5}-of-{:0>6}.safetensors",
                        i + 1,
                        s.layers as usize + 3
                    ),
                    size,
                    sha256: None,
                }
            })
            .collect();
        if let Ok(dir) = std::env::var("TF_K3_DIR") {
            if let Ok(text) = std::fs::read_to_string(format!("{dir}/files.tsv")) {
                files = estimate::manifest(&text).unwrap();
            }
        }
        estimate::kimi(&s, &files).unwrap()
    }

    pub(crate) fn four(memory: u64, wired_mb: [u64; 4]) -> [node::Inventory; 4] {
        core::array::from_fn(|i| studio(i, memory, wired_mb[i]))
    }

    #[test]
    fn k3s_default_plan_on_four_studios_tensor_4_expert_4_a_quarter_of_every_expert_byte_each_all_fit_by_default() {
        // upstream plan_test.zig:50's test
        let c = k3();
        let s = model::k3();
        let nodes = four(512 * node::GIB, [0; 4]);
        let p = plan(
            &c,
            &s,
            &nodes,
            Options {
                drafter_bytes: 4 * node::GIB,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(
            p.layout,
            Layout {
                tensor: 4,
                pipeline: 1,
                expert: 4
            }
        );
        let ns = budget::needs(&p, &c, &s);
        let experts: u64 = c
            .tensors
            .iter()
            .filter(|t| t.class.role == roles::Role::Expert)
            .map(|t| t.bytes)
            .sum();
        for n in &ns {
            assert_eq!(n.of(budget::Category::Experts), experts / 4);
        }
        for n in &ns {
            let w = budget::gb(n.weight_bytes());
            assert!(w > 365.0 && w < 368.0, "weights {w}");
        }
        assert_eq!(
            ns[1].of(budget::Category::Attention),
            ns[3].of(budget::Category::Attention)
        );
        assert!(ns[0].drafter > 4 * node::GIB);
        let fs = budget::fits(&p, &ns);
        assert!(budget::all_fit(&fs));
        let same = plan(
            &c,
            &s,
            &nodes,
            Options {
                layout: Layout { tensor: 4, expert: 4, ..Layout::default() },
                drafter_bytes: 4 * node::GIB,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(p.digest, same.digest);
        // the shuffled tensor table plans the same digest
        let mut shuffled = c.tensors.clone();
        // the splitmix stand-in for upstream's prng shuffle
        let mut state: u64 = 3;
        for i in (1..shuffled.len()).rev() {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let j = ((z ^ (z >> 31)) as usize) % (i + 1);
            shuffled.swap(i, j);
        }
        let again = plan(
            &Checkpoint {
                files: c.files.clone(),
                tensors: shuffled,
            },
            &s,
            &nodes,
            Options {
                drafter_bytes: 4 * node::GIB,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(p.digest, again.digest);
        let other = plan(
            &c,
            &s,
            &nodes,
            Options {
                slices: 16,
                ..Options::default()
            },
        )
        .unwrap();
        assert_ne!(other.digest, p.digest);
    }

    #[test]
    fn k3_as_four_pipeline_stages_and_with_every_expert_split_four_ways() {
        // upstream plan_test.zig:79's test
        let c = k3();
        let s = model::k3();
        let nodes = four(512 * node::GIB, [0; 4]);
        let pp = plan(
            &c,
            &s,
            &nodes,
            Options {
                layout: Layout { pipeline: 4, ..Layout::default() },
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(pp.layout.pipeline, 4);
        let mut covered = 0u32;
        for st in &pp.stages {
            assert_eq!(covered, st.layers.begin);
            covered = st.layers.end;
        }
        assert_eq!(covered, 93);
        let ns = budget::needs(&pp, &c, &s);
        for n in &ns {
            let w = budget::gb(n.weight_bytes());
            assert!(w > 330.0 && w < 400.0, "weights {w}");
        }
        assert!(
            ns[0].of(budget::Category::Embed) > 0
                && ns[3].of(budget::Category::Embed) == 0
                && ns[3].of(budget::Category::Head) > 0
        );
        let tp = plan(
            &c,
            &s,
            &nodes,
            Options {
                layout: Layout { tensor: 4, expert: 1, ..Layout::default() },
                ..Options::default()
            },
        )
        .unwrap();
        let nt = budget::needs(&tp, &c, &s);
        assert_eq!(
            nt[0].of(budget::Category::Experts),
            nt[3].of(budget::Category::Experts)
        );
    }

    #[test]
    fn a_node_whose_wired_limit_is_too_low_is_refused_with_the_exact_raise_128_gib_nodes_cannot_fit_at_all() {
        // upstream plan_test.zig:102's test
        let c = k3();
        let s = model::k3();
        let low = four(512 * node::GIB, [0, 0, 0, 360_000]);
        let p = plan(&c, &s, &low, Options::default()).unwrap();
        let fs = budget::fits(&p, &budget::needs(&p, &c, &s));
        assert!(fs[0].ok && !fs[3].ok && fs[3].possible);
        assert!(fs[3].raise_mb > 360_000 && fs[3].raise_mb * (1 << 20) >= fs[3].need);
        let text = budget::refusal(&p, &fs);
        assert!(text.contains("sudo sysctl iogpu.wired_limit_mb="));
        // upstream's test asserts "node-d" while its own studio fixture
        // names the nodes studio1..4 — the port asserts on the name the
        // fixture produces (a deviation, cited in the map doc)
        assert!(text.contains("studio4"));
        let small = four(128 * node::GIB, [0; 4]);
        let q = plan(&c, &s, &small, Options::default()).unwrap();
        let gs = budget::fits(&q, &budget::needs(&q, &c, &s));
        for g in &gs {
            assert!(!g.ok && !g.possible);
        }
        let text = budget::refusal(&q, &gs);
        assert!(text.contains("add nodes"));
        assert!(matches!(
            plan(
                &c,
                &s,
                &low,
                Options {
                    layout: Layout { tensor: 3, ..Layout::default() },
                    ..Options::default()
                },
            ),
            Err(PlanError::BadLayout)
        ));
        assert!(matches!(
            plan(
                &c,
                &s,
                &low,
                Options {
                    slices: 7,
                    ..Options::default()
                },
            ),
            Err(PlanError::BadSlices)
        ));
    }
}
