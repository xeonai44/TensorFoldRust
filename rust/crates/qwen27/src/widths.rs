//! Affine widths of the modules the engine loads, admitted against the
//! projection kernels this chip runs.
//!
//! Port of `zig/src/families/qwen27/widths.zig` (584 lines): the width
//! tables, MLX affine / looped AWQ / BF16 resolution, admission against the
//! lane and row kernel contracts, the routed block checks, `routerRows`, the
//! timed-window `costShape`, and all 15 upstream inline walks.
//!
//! Labelled adaptations: the projection `lane.Layout` and `row.Weights`
//! validators are host-only pure checks here (the core Rust types are
//! Metal-buffer-backed and macOS-gated); the Zig error union is the `Error`
//! enum, and the looped AWQ error is mapped to `Error::BadConfig`.

use tensorfold_core::wyhash::Wyhash;

use crate::affine;
use crate::config::{self, Config};
use crate::glue;
use crate::projection;

/// Affine or native/AWQ width of one module.
///
/// Upstream: `widths.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Affine,
    Bf16,
    Awq,
}

impl Kind {
    pub fn backing(self) -> u8 {
        match self {
            Kind::Affine => 0,
            Kind::Bf16 => 1,
            Kind::Awq => 2,
        }
    }
}

/// Upstream: `widths.zig:9  pub const Width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
    pub kind: Kind,
}

impl Default for Width {
    fn default() -> Width {
        UNIFORM
    }
}

impl Width {
    pub fn new(bits: u8, group: u16, kind: Kind) -> Width {
        Width { bits, group, kind }
    }
}

/// The qualified format: today's kernels and launches, unchanged.
pub const UNIFORM: Width = Width {
    bits: 4,
    group: 64,
    kind: Kind::Affine,
};

/// Upstream: `widths.zig:13  pub fn isUniform`.
pub fn is_uniform(w: Width) -> bool {
    w.kind == Kind::Affine && w.bits == UNIFORM.bits && w.group == UNIFORM.group
}

/// A layer's projections; a layer stores entries for both mixers and uses those of its kind.
///
/// Upstream: `widths.zig:19  pub const Member`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Member {
    Gate = 0,
    Up = 1,
    Down = 2,
    Qkv = 3,
    Z = 4,
    B = 5,
    A = 6,
    Out = 7,
    Q = 8,
    K = 9,
    V = 10,
    O = 11,
    Router = 12,
    SharedGate = 13,
    Egate = 14,
    Eup = 15,
    Edown = 16,
}

pub const MEMBERS: usize = Member::Edown as usize + 1;
/// The routed block's members: the router, the shared expert's gate and the stacked experts.
pub const ROUTED: [Member; 5] = [
    Member::Router,
    Member::SharedGate,
    Member::Egate,
    Member::Eup,
    Member::Edown,
];
/// The widths the kernel contract checks the routed block's kernels at, in groups of `routed_group`.
pub const ROUTED_BITS: [u8; 2] = [4, 8];
pub const ROUTED_GROUP: u16 = 64;

/// A member's module under its layer; with experts, `gate`, `up` and `down` are the shared expert's.
///
/// Upstream: `widths.zig:25  pub fn leaf`.
pub fn leaf(c: &Config, m: Member) -> &'static str {
    let moe = c.experts > 0;
    match m {
        Member::Gate => {
            if moe {
                "mlp.shared_expert.gate_proj"
            } else {
                "mlp.gate_proj"
            }
        }
        Member::Up => {
            if moe {
                "mlp.shared_expert.up_proj"
            } else {
                "mlp.up_proj"
            }
        }
        Member::Down => {
            if moe {
                "mlp.shared_expert.down_proj"
            } else {
                "mlp.down_proj"
            }
        }
        Member::Router => "mlp.gate",
        Member::SharedGate => "mlp.shared_expert_gate",
        Member::Egate => "mlp.switch_mlp.gate_proj",
        Member::Eup => "mlp.switch_mlp.up_proj",
        Member::Edown => "mlp.switch_mlp.down_proj",
        Member::Qkv => "linear_attn.in_proj_qkv",
        Member::Z => "linear_attn.in_proj_z",
        Member::B => "linear_attn.in_proj_b",
        Member::A => "linear_attn.in_proj_a",
        Member::Out => "linear_attn.out_proj",
        Member::Q => "self_attn.q_proj",
        Member::K => "self_attn.k_proj",
        Member::V => "self_attn.v_proj",
        Member::O => "self_attn.o_proj",
    }
}

/// Output rows and input width of a member (one expert's, for the stacked experts).
///
/// Upstream: `widths.zig:50  pub fn shape`.
pub fn shape(c: &Config, m: Member) -> [usize; 2] {
    match m {
        Member::Gate | Member::Up => [c.intermediate, c.hidden],
        Member::Down => [c.hidden, c.intermediate],
        Member::Router => [c.experts, c.hidden],
        Member::SharedGate => [1, c.hidden],
        Member::Egate | Member::Eup => [c.moe_intermediate, c.hidden],
        Member::Edown => [c.hidden, c.moe_intermediate],
        Member::Qkv => [c.gdn_qkv_dim(), c.hidden],
        Member::Z => [c.gdn_value_dim(), c.hidden],
        Member::B | Member::A => [c.v_heads, c.hidden],
        Member::Out => [c.hidden, c.gdn_value_dim()],
        Member::Q => [c.q_dim(), c.hidden],
        Member::K | Member::V => [c.kv_dim(), c.hidden],
        Member::O => [c.hidden, c.heads * c.head_dim],
    }
}

/// The device matrices of a layer: members fused into one output, in output-row order.
///
/// Upstream: `widths.zig:73  pub fn stacks`.
pub fn stacks(kind: config::Kind) -> &'static [&'static [Member]] {
    const LINEAR: &[&[Member]] = &[
        &[Member::Gate, Member::Up],
        &[Member::Down],
        &[Member::Qkv],
        &[Member::Z, Member::B, Member::A],
        &[Member::Out],
    ];
    const ATTENTION: &[&[Member]] = &[
        &[Member::Gate, Member::Up],
        &[Member::Down],
        &[Member::Q],
        &[Member::K, Member::V],
        &[Member::O],
    ];
    match kind {
        config::Kind::Linear => LINEAR,
        config::Kind::Attention => ATTENTION,
    }
}

/// A stack's products as [first, count]: one for a stack of one width, else one a member, as the reference runs them.
///
/// Upstream: `widths.zig:81  pub fn runs`.
pub fn runs(ws: &[Width], out: &mut [[usize; 2]]) -> Vec<[usize; 2]> {
    if ws[1..].iter().any(|w| *w != ws[0]) {
        let v: Vec<[usize; 2]> = (0..ws.len()).map(|i| [i, 1]).collect();
        out[..ws.len()].copy_from_slice(&v);
        return v;
    }
    out[0] = [0, ws.len()];
    vec![out[0]]
}

/// The widths' refusals (widths.zig's error names plus affine's, glue's,
/// projection's and the row/lane validators').
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    None,
    MissingAffineFormat,
    UnsupportedLoopedWidths,
    BadConfig,
    UnqualifiedQwenFormat,
    NotAffine,
    BadAffine,
    ConflictingAliases,
    BadProjectionShape,
    UnsupportedLaneGroup,
    UnsupportedRowBits,
    UnsupportedRowShape,
    UnsupportedBits,
    UnsupportedGroup,
    InvalidShape,
    UnsupportedRegFormat,
    UnsupportedExpertShape,
    BadEmbedding,
    UncheckedRoutedWidth,
    SharedGateWidth,
    SharedExpertWidth,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::None => "None",
            Error::MissingAffineFormat => "MissingAffineFormat",
            Error::UnsupportedLoopedWidths => "UnsupportedLoopedWidths",
            Error::BadConfig => "BadConfig",
            Error::UnqualifiedQwenFormat => "UnqualifiedQwenFormat",
            Error::NotAffine => "NotAffine",
            Error::BadAffine => "BadAffine",
            Error::ConflictingAliases => "ConflictingAliases",
            Error::BadProjectionShape => "BadProjectionShape",
            Error::UnsupportedLaneGroup => "UnsupportedLaneGroup",
            Error::UnsupportedRowBits => "UnsupportedRowBits",
            Error::UnsupportedRowShape => "UnsupportedRowShape",
            Error::UnsupportedBits => "UnsupportedBits",
            Error::UnsupportedGroup => "UnsupportedGroup",
            Error::InvalidShape => "InvalidShape",
            Error::UnsupportedRegFormat => "UnsupportedRegFormat",
            Error::UnsupportedExpertShape => "UnsupportedExpertShape",
            Error::BadEmbedding => "BadEmbedding",
            Error::UncheckedRoutedWidth => "UncheckedRoutedWidth",
            Error::SharedGateWidth => "SharedGateWidth",
            Error::SharedExpertWidth => "SharedExpertWidth",
        })
    }
}

impl std::error::Error for Error {}

impl From<affine::Error> for Error {
    fn from(e: affine::Error) -> Error {
        match e {
            affine::Error::BadAffine => Error::BadAffine,
            affine::Error::NotAffine => Error::NotAffine,
            affine::Error::ConflictingAliases => Error::ConflictingAliases,
        }
    }
}

/// Upstream: `widths.zig:88  pub const Widths`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Widths {
    pub layers: Vec<[Width; MEMBERS]>,
    pub embed: Width,
    pub head: Width,
}

impl Widths {
    /// Resolves only loaded modules, so draft-head (MTP) and vision overrides never decide admission.
    ///
    /// Upstream: `widths.zig:95  pub fn resolve`.
    pub fn resolve(f: &affine::Formats, c: Config) -> Result<Widths, Error> {
        if f.resolve(None)?.is_none() {
            return Err(Error::MissingAffineFormat);
        }
        let n = c.physical_layers();
        let mut layers = vec![[UNIFORM; MEMBERS]; n];
        for (i, l) in layers.iter_mut().enumerate() {
            let k = if c.looped { c.phys_kind(i) } else { c.kind(i) };
            for stack in stacks(k) {
                for &m in *stack {
                    let name = format!("model.layers.{i}.{}", leaf(&c, m));
                    l[m as usize] = one(f, &name)?;
                }
            }
            if c.moe() {
                for m in ROUTED {
                    let name = format!("model.layers.{i}.{}", leaf(&c, m));
                    l[m as usize] = one(f, &name)?;
                }
            }
        }
        let embed = if let Some(s) = f.resolve(Some("model.embed_tokens"))? {
            Width {
                bits: s.bits,
                group: s.group_size as u16,
                kind: Kind::Affine,
            }
        } else if c.looped {
            Width {
                bits: 16,
                group: 0,
                kind: Kind::Bf16,
            }
        } else {
            return Err(Error::UnqualifiedQwenFormat);
        };
        let head = if c.tied_head {
            embed
        } else {
            one(f, "lm_head")?
        };
        Ok(Widths {
            layers,
            embed,
            head,
        })
    }

    /// Resolve native BF16 or AWQ w4g128 on looped models, or MLX affine everywhere else.
    ///
    /// Upstream: `widths.zig:126  pub fn resolveModel`.
    pub fn resolve_model(json: &str, c: Config) -> Result<Widths, Error> {
        if !c.looped {
            let formats = affine::Formats::init(json.as_bytes())?;
            return Widths::resolve(&formats, c);
        }
        let parsed: serde_json::Value = serde_json::from_str(json).map_err(|_| Error::BadConfig)?;
        if !parsed.is_object() {
            return Err(Error::BadConfig);
        }
        if let Some(ac) =
            tensorfold_sensenova::awq::parse_config(&parsed).map_err(|_| Error::BadConfig)?
        {
            let bf16 = Width {
                bits: 16,
                group: 0,
                kind: Kind::Bf16,
            };
            let w4 = Width {
                bits: ac.bits,
                group: ac.group_size as u16,
                kind: Kind::Awq,
            };
            let mut layers = vec![[bf16; MEMBERS]; c.physical_layers()];
            for (i, l) in layers.iter_mut().enumerate() {
                for stack in stacks(c.phys_kind(i)) {
                    for &m in *stack {
                        let p = format!("model.language_model.layers.{i}.{}", leaf(&c, m));
                        l[m as usize] = if ac.is_quantized(&p) { w4 } else { bf16 };
                    }
                }
            }
            if ac.is_quantized("model.language_model.embed_tokens") {
                return Err(Error::UnqualifiedQwenFormat);
            }
            return Ok(Widths {
                layers,
                embed: bf16,
                head: if ac.is_quantized("lm_head") { w4 } else { bf16 },
            });
        }
        let formats = match affine::Formats::init(json.as_bytes()) {
            Ok(f) => f,
            Err(affine::Error::NotAffine) => return Err(Error::UnqualifiedQwenFormat),
            Err(e) => return Err(e.into()),
        };
        if formats.quant.is_some() {
            return Widths::resolve(&formats, c);
        }
        let bf16 = Width {
            bits: 16,
            group: 0,
            kind: Kind::Bf16,
        };
        let layers = vec![[bf16; MEMBERS]; c.physical_layers()];
        Ok(Widths {
            layers,
            embed: bf16,
            head: bf16,
        })
    }

    /// Every module 4-bit g64, for synthetic graphs.
    ///
    /// Upstream: `widths.zig:160  pub fn uniformAll`.
    pub fn uniform_all(layers: usize) -> Widths {
        Widths {
            layers: vec![[UNIFORM; MEMBERS]; layers],
            embed: UNIFORM,
            head: UNIFORM,
        }
    }

    pub fn of(&self, layer: usize, m: Member) -> Width {
        self.layers[layer][m as usize]
    }

    /// 0 when every module is 4-bit g64, else a nonzero hash of every module's width.
    ///
    /// Upstream: `widths.zig:172  pub fn tag`.
    pub fn tag(&self) -> u64 {
        let mut h = Wyhash::init(0x27);
        let mut mixed = false;
        let mut feed = |x: Width| {
            mixed = mixed || !is_uniform(x);
            if x.kind != Kind::Affine {
                h.update(&[x.kind.backing()]);
            }
            h.update(&[x.bits, x.group as u8, (x.group >> 8) as u8]);
        };
        for l in &self.layers {
            for &x in l {
                feed(x);
            }
        }
        for x in [self.embed, self.head] {
            feed(x);
        }
        if mixed { h.final_() | 1 } else { 0 }
    }
}

fn one(f: &affine::Formats, path: &str) -> Result<Width, Error> {
    let s = f.resolve(Some(path))?.ok_or(Error::UnqualifiedQwenFormat)?;
    Ok(Width {
        bits: s.bits,
        group: s.group_size as u16,
        kind: Kind::Affine,
    })
}

/// The timed window costs' model shape; mixed widths add their tag, so checkpoints of one shape keep their own costs.
///
/// Upstream: `widths.zig:202  pub fn costShape`.
///
/// # Errors
/// [`Error::BadProjectionShape`] if the formatted shape fills `buf`.
pub fn cost_shape<'a>(
    c: &Config,
    tag: u64,
    buf: &'a mut [u8],
    rows: usize,
    drafted: bool,
) -> Result<&'a str, Error> {
    let mut text = format!(
        "{}/{}/{}/{}/{}/{}",
        c.layers,
        c.hidden,
        c.intermediate,
        c.vocab,
        rows,
        usize::from(drafted)
    );
    if tag == 0 && !c.looped {
        return write_cost_buf(buf, &text);
    }
    if tag != 0 {
        text.push_str(&format!("/w{tag:016x}"));
    }
    if c.looped {
        text.push_str("/sn2");
    }
    write_cost_buf(buf, &text)
}

fn write_cost_buf<'a>(buf: &'a mut [u8], text: &str) -> Result<&'a str, Error> {
    if text.len() > buf.len() {
        return Err(Error::BadProjectionShape);
    }
    buf[..text.len()].copy_from_slice(text.as_bytes());
    std::str::from_utf8(&buf[..text.len()]).map_err(|_| Error::BadProjectionShape)
}

/// What the chip's projection kernels run: lane kernels on tensor units for whole 32-row tiles, else the row kernels.
///
/// Upstream: `widths.zig:210  pub const Chip`.
#[derive(Clone, Copy, Debug)]
pub struct Chip<'a> {
    pub tensor_units: bool,
    pub row_bits: &'a [u8],
}

/// The row kernels' code widths (`core/row_cutover.zig:5 bit_widths`).
pub const ALL_ROW_BITS: [u8; 6] = [2, 3, 4, 5, 6, 8];

impl Default for Chip<'static> {
    fn default() -> Chip<'static> {
        Chip {
            tensor_units: false,
            row_bits: &ALL_ROW_BITS,
        }
    }
}

/// The first module admission refused, for the load's error message.
///
/// Upstream: `widths.zig:212  pub const Why`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Why {
    pub layer: Option<usize>,
    pub module: &'static str,
    pub width: Width,
    pub reason: Error,
}

impl Default for Why {
    fn default() -> Why {
        Why {
            layer: None,
            module: "",
            width: UNIFORM,
            reason: Error::None,
        }
    }
}

/// Admit the widths against the chip's lane and row kernels.
///
/// Upstream: `widths.zig:214  pub fn admit`.
///
/// # Errors
/// [`Error::UnqualifiedQwenFormat`] after filling `why`.
pub fn admit(w: &Widths, c: &Config, chip: Chip<'_>, why: &mut Why) -> Result<(), Error> {
    let mut buf = [[0usize; 2]; 3];
    for i in 0..w.layers.len() {
        let k = if c.looped { c.phys_kind(i) } else { c.kind(i) };
        for stack in stacks(k) {
            let mut ws = [UNIFORM; 3];
            for (j, &m) in stack.iter().enumerate() {
                ws[j] = w.of(i, m);
            }
            let list = runs(&ws[..stack.len()], &mut buf);
            if list.len() == 1 && is_uniform(ws[0]) {
                continue;
            }
            for r in list {
                let mut n = 0usize;
                for &m in &stack[r[0]..][..r[1]] {
                    n += shape(c, m)[0];
                }
                if let Err(err) = check(chip, n, shape(c, stack[r[0]])[1], ws[r[0]]) {
                    *why = Why {
                        layer: Some(i),
                        module: leaf(c, stack[r[0]]),
                        width: ws[r[0]],
                        reason: err,
                    };
                    return Err(Error::UnqualifiedQwenFormat);
                }
            }
        }
    }
    if c.moe() {
        for i in 0..c.layers {
            for m in ROUTED {
                let x = w.of(i, m);
                if let Err(err) = check_routed(c, chip, m, x) {
                    *why = Why {
                        layer: Some(i),
                        module: leaf(c, m),
                        width: x,
                        reason: err,
                    };
                    return Err(Error::UnqualifiedQwenFormat);
                }
            }
            // the router matrix stacks the shared gate's row under the experts': one width for both
            let r = w.of(i, Member::Router);
            let g = w.of(i, Member::SharedGate);
            if r.bits != g.bits || r.group != g.group {
                *why = Why {
                    layer: Some(i),
                    module: leaf(c, Member::SharedGate),
                    width: g,
                    reason: Error::SharedGateWidth,
                };
                return Err(Error::UnqualifiedQwenFormat);
            }
            // decode runs the shared expert as the experts' extra slot: one width for each pair
            for pair in [
                (Member::Gate, Member::Egate),
                (Member::Up, Member::Eup),
                (Member::Down, Member::Edown),
            ] {
                let x = w.of(i, pair.0);
                let e = w.of(i, pair.1);
                if x.bits != e.bits || x.group != e.group {
                    *why = Why {
                        layer: Some(i),
                        module: leaf(c, pair.0),
                        width: x,
                        reason: Error::SharedExpertWidth,
                    };
                    return Err(Error::UnqualifiedQwenFormat);
                }
            }
        }
    }
    if w.embed.kind == Kind::Bf16 {
        if c.hidden == 0 || c.vocab == 0 {
            *why = Why {
                layer: None,
                module: "embed_tokens",
                width: w.embed,
                reason: Error::BadEmbedding,
            };
            return Err(Error::UnqualifiedQwenFormat);
        }
    } else {
        let embed = glue::Embed {
            width: c.hidden as u32,
            rows: 1,
            vocab: c.vocab as u32,
            bits: w.embed.bits as u32,
            group: w.embed.group as u32,
            metadata: glue::Float::Bf16,
        };
        if let Err(err) = glue::check_embed(&embed) {
            *why = Why {
                layer: None,
                module: "embed_tokens",
                width: w.embed,
                reason: match err {
                    glue::Error::BadAffine => Error::BadAffine,
                    glue::Error::BadEmbedding => Error::BadEmbedding,
                    _ => Error::BadEmbedding,
                },
            };
            return Err(Error::UnqualifiedQwenFormat);
        }
    }
    if !is_uniform(w.head) {
        if let Err(err) = check(chip, c.vocab, c.hidden, w.head) {
            *why = Why {
                layer: None,
                module: "lm_head",
                width: w.head,
                reason: err,
            };
            return Err(Error::UnqualifiedQwenFormat);
        }
    }
    Ok(())
}

/// One run's kernel: 4-, 5-, 6- and 8-bit g64 take reg lanes; other widths take non-reg lanes or row kernels.
///
/// Upstream: `widths.zig:262  fn check`.
fn check(chip: Chip<'_>, n: usize, k: usize, w: Width) -> Result<(), Error> {
    if w.kind == Kind::Bf16 {
        if n == 0 || k == 0 || k % 8 != 0 {
            return Err(Error::BadProjectionShape);
        }
        return Ok(());
    }
    if w.kind == Kind::Awq {
        if w.bits != 4 || w.group != 128 || n == 0 || k == 0 || n % 8 != 0 || k % 128 != 0 {
            return Err(Error::UnsupportedLaneGroup);
        }
        return Ok(());
    }
    projection::split(n, k).map_err(|_| Error::BadProjectionShape)?;
    // The lane sums and odd word counts assume group 64 off the 4-bit kernel.
    if chip.tensor_units && w.bits != 4 && w.group != 64 {
        return Err(Error::UnsupportedLaneGroup);
    }
    let reg = matches!(w.bits, 4 | 5 | 6 | 8) && w.group == 64;
    if chip.tensor_units && n % 32 == 0 {
        return validate_lane(n, k, w.bits, w.group as usize, reg);
    }
    if is_uniform(w) && n % 8 == 0 {
        return Ok(());
    }
    if !chip.row_bits.contains(&w.bits) {
        return Err(Error::UnsupportedRowBits);
    }
    validate_row(n, k, w.group as usize, w.bits)
}

/// The routed block's kernels: the router's row matrix; the experts' row kernels and (tensor units) affine_mm gathers.
///
/// Upstream: `widths.zig:279  fn checkRouted`.
fn check_routed(c: &Config, chip: Chip<'_>, m: Member, w: Width) -> Result<(), Error> {
    let s = shape(c, m);
    if !ROUTED_BITS.contains(&w.bits) || w.group != ROUTED_GROUP {
        return Err(Error::UncheckedRoutedWidth);
    }
    if !chip.row_bits.contains(&w.bits) {
        return Err(Error::UnsupportedRowBits);
    }
    let n = if m == Member::Router || m == Member::SharedGate {
        router_rows(c.experts)
    } else {
        s[0]
    };
    validate_row(n, s[1], w.group as usize, w.bits)?;
    if matches!(m, Member::Egate | Member::Eup | Member::Edown)
        && chip.tensor_units
        && (s[0] % 64 != 0 || s[1] % 64 != 0)
    {
        return Err(Error::UnsupportedExpertShape);
    }
    Ok(())
}

/// The router matrix's rows: the experts, the shared gate, then zero rows to a multiple of 64 (whole weight tiles).
///
/// Upstream: `widths.zig:293  pub fn routerRows`.
pub fn router_rows(experts: usize) -> usize {
    (experts + 1).div_ceil(64) * 64
}

/// Host-only mirror of `core/lane_projection.zig:39 Layout.validate` for the
/// shape widths builds (default SK/PF/ranges, no cooperation, group cut whole).
/// Labelled adaptation: the core Rust Layout is Metal-bound and macOS-gated.
fn validate_lane(n: usize, k: usize, bits: u8, group: usize, reg: bool) -> Result<(), Error> {
    if !(2..=8).contains(&bits) || bits == 7 {
        return Err(Error::UnsupportedBits);
    }
    if group != 32 && group != 64 && group != 128 {
        return Err(Error::UnsupportedGroup);
    }
    let reg_bits = matches!(bits, 4 | 5 | 6 | 8);
    if reg && (!reg_bits || group != 64) {
        return Err(Error::UnsupportedRegFormat);
    }
    if reg && n % 32 != 0 {
        return Err(Error::InvalidShape);
    }
    if n == 0 || n % 16 != 0 || k == 0 || k % group != 0 {
        return Err(Error::InvalidShape);
    }
    if n > i32::MAX as usize / 16 || k > i32::MAX as usize / 16 {
        return Err(Error::InvalidShape);
    }
    if n.checked_mul(k).is_none() {
        return Err(Error::InvalidShape);
    }
    if k / group == 0 {
        return Err(Error::InvalidShape);
    }
    Ok(())
}

/// Host-only mirror of `core/row_projection.zig:49 Weights.validate`. Labelled
/// adaptation: the core Rust Weights carries Metal buffers and is macOS-gated.
fn validate_row(n: usize, k: usize, group: usize, bits: u8) -> Result<(), Error> {
    if n == 0
        || n % 8 != 0
        || k == 0
        || k % 16 != 0
        || group < 16
        || group % 16 != 0
        || k % group != 0
        || 512 % group != 0
        || (k * (bits as usize)) % 32 != 0
    {
        return Err(Error::UnsupportedRowShape);
    }
    if !ALL_ROW_BITS.contains(&bits) {
        return Err(Error::UnsupportedRowBits);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":96,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11],"quantization":{"bits":4,"group_size":32,"layers.0.in_proj_a":false}}"#;
    // (the JSON above keeps the original ported test's sloppy key; upstream tests use their own text)

    #[test]
    fn a_tied_head_takes_the_embeddings_width_not_the_format_an_lm_head_key_would_name() {
        // upstream weights_test.zig:203
        let text = r#"{"quantization":{"group_size":32,"bits":4,"model.embed_tokens":{"group_size":32,"bits":8},"lm_head":{"group_size":32,"bits":4}}}"#;
        let fmt = affine::Formats::init(text.as_bytes()).unwrap();
        let mut c = config::parse(JSON.as_bytes(), None).unwrap();
        let untied = Widths::resolve(&fmt, c.clone()).unwrap();
        assert_eq!(4, untied.head.bits);
        c.tied_head = true;
        let tied = Widths::resolve(&fmt, c).unwrap();
        assert_eq!(tied.embed, tied.head);
        assert_eq!(8, tied.head.bits);
    }

    #[test]
    fn member_leaves_shapes_stacks_runs_and_tags_follow_the_upstream_tables() {
        // port-added: covers widths.zig tables
        let c = config::parse(JSON.as_bytes(), None).unwrap();
        assert_eq!("mlp.gate_proj", leaf(&c, Member::Gate));
        assert_eq!("linear_attn.in_proj_qkv", leaf(&c, Member::Qkv));
        assert_eq!([128, 64], shape(&c, Member::Gate));
        assert_eq!([64, 128], shape(&c, Member::Down));
        assert_eq!(5, stacks(config::Kind::Linear).len());
        assert_eq!(5, stacks(config::Kind::Attention).len());
        let mut out = [[0usize; 2]; 8];
        let same = runs(&[UNIFORM, UNIFORM], &mut out);
        assert_eq!(vec![[0, 2]], same);
        let mixed = runs(
            &[
                UNIFORM,
                Width {
                    bits: 8,
                    group: 64,
                    kind: Kind::Affine,
                },
            ],
            &mut out,
        );
        assert_eq!(vec![[0, 1], [1, 1]], mixed);
        assert_eq!(0, Widths::uniform_all(2).tag());
        let mut w = Widths::uniform_all(2);
        w.embed.bits = 8;
        assert_ne!(0, w.tag());
        let bf16 = Width {
            bits: 16,
            group: 0,
            kind: Kind::Bf16,
        };
        let looped = Widths::resolve_model(r#"{"model_type":"qwen3_5"}"#, {
            let mut c = config::parse(JSON.as_bytes(), None).unwrap();
            c.looped = true;
            c
        })
        .unwrap();
        assert_eq!(bf16, looped.embed);
    }

    fn test_config(quantization: &str) -> String {
        format!(
            r#"{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":5120,"intermediate_size":17408,
"num_hidden_layers":64,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,
"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}},"quantization":{quantization}}}"#
        )
    }

    fn test_admit(quantization: &str, chip: Chip<'_>, why: &mut Why) -> Result<(), Error> {
        let text = test_config(quantization);
        let c = config::parse(text.as_bytes(), None).map_err(|_| Error::BadConfig)?;
        let f = affine::Formats::init(text.as_bytes())?;
        let w = Widths::resolve(&f, c.clone())?;
        admit(&w, &c, chip, why)
    }

    fn test_admit_routed(quantization: &str, why: &mut Why) -> Result<(), Error> {
        let text = format!(
            r#"{{"model_type":"qwen3_5_moe","text_config":{{"model_type":"qwen3_5_moe_text","hidden_size":3072,"intermediate_size":1024,
"moe_intermediate_size":1024,"shared_expert_intermediate_size":1024,"num_experts":256,"num_experts_per_tok":8,
"num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
"linear_num_key_heads":16,"linear_num_value_heads":64,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}},"quantization":{quantization}}}"#
        );
        let c = config::parse(text.as_bytes(), None).map_err(|_| Error::BadConfig)?;
        let f = affine::Formats::init(text.as_bytes())?;
        let w = Widths::resolve(&f, c.clone())?;
        let chip = Chip {
            tensor_units: true,
            ..Chip::default()
        };
        admit(&w, &c, chip, why)
    }

    fn test_admit_a3b(quantization: &str, units: bool, why: &mut Why) -> Result<(), Error> {
        let text = format!(
            r#"{{"model_type":"qwen3_5_moe","text_config":{{"model_type":"qwen3_5_moe_text","hidden_size":2048,
"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,"num_experts_per_tok":8,
"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}},"quantization":{quantization}}}"#
        );
        let c = config::parse(text.as_bytes(), None).map_err(|_| Error::BadConfig)?;
        let f = affine::Formats::init(text.as_bytes())?;
        let w = Widths::resolve(&f, c.clone())?;
        let chip = Chip {
            tensor_units: units,
            ..Chip::default()
        };
        admit(&w, &c, chip, why)
    }

    // TensorFold/Qwen3.8-27B-oQ4 override shapes (upstream widths.zig:370).
    const OQ4: &str = r#"{"group_size":64,"bits":4,"mode":"affine",
"language_model.model.layers.37.linear_attn.in_proj_a":{"group_size":64,"bits":5},
"language_model.model.layers.36.linear_attn.in_proj_b":{"group_size":64,"bits":5},
"language_model.model.layers.26.linear_attn.in_proj_z":{"group_size":64,"bits":5},
"language_model.model.layers.62.linear_attn.out_proj":{"group_size":64,"bits":5},
"language_model.model.layers.25.mlp.down_proj":{"group_size":64,"bits":5},
"language_model.model.layers.27.self_attn.k_proj":{"group_size":64,"bits":5},
"language_model.model.layers.27.self_attn.o_proj":{"group_size":64,"bits":5},
"language_model.model.layers.27.self_attn.v_proj":{"group_size":64,"bits":6}}"#;

    // TensorFold/Qwen3.8-27B-oQ2 override shapes (upstream widths.zig:384).
    const OQ2: &str = r#"{"group_size":64,"bits":2,"mode":"affine",
"language_model.model.embed_tokens":{"group_size":64,"bits":8},
"language_model.model.layers.50.linear_attn.in_proj_a":{"group_size":64,"bits":3},
"language_model.model.layers.44.linear_attn.in_proj_a":{"group_size":64,"bits":5},
"language_model.model.layers.42.linear_attn.in_proj_b":{"group_size":64,"bits":5},
"language_model.model.layers.12.linear_attn.in_proj_z":{"group_size":64,"bits":5},
"language_model.model.layers.10.mlp.down_proj":{"group_size":64,"bits":5},
"language_model.model.layers.35.self_attn.k_proj":{"group_size":64,"bits":5},
"language_model.model.layers.35.self_attn.v_proj":{"group_size":64,"bits":6}}"#;

    /// Upstream widths.zig:395.
    #[test]
    fn uniform_4_bit_g64_admits_on_both_chip_kinds_and_ignores_draft_and_vision_overrides() {
        let mut why = Why::default();
        let q = r#"{"bits":4,"group_size":64,"mtp.layers.0.mlp.gate_proj":{"bits":8,"group_size":64},"vision_tower.blocks.0.attn.qkv":false}"#;
        let chip = Chip {
            tensor_units: false,
            ..Chip::default()
        };
        test_admit(q, chip, &mut why).unwrap();
        let chip = Chip {
            tensor_units: true,
            ..Chip::default()
        };
        test_admit(q, chip, &mut why).unwrap();
    }

    /// Upstream widths.zig:402.
    #[test]
    fn oq4_and_oq2_formats_admit_once_the_row_kernels_unpack_every_declared_width() {
        let mut why = Why::default();
        let chip = Chip {
            tensor_units: false,
            row_bits: &ALL_ROW_BITS,
        };
        test_admit(OQ4, chip, &mut why).unwrap();
        test_admit(OQ2, chip, &mut why).unwrap();
    }

    /// Upstream widths.zig:408.
    #[test]
    fn on_tensor_units_a_non_whole_32_row_run_takes_the_row_kernels() {
        let mut why = Why::default();
        let chip = Chip {
            tensor_units: true,
            ..Chip::default()
        };
        test_admit(OQ4, chip, &mut why).unwrap();
        test_admit(OQ2, chip, &mut why).unwrap();
    }

    /// Upstream widths.zig:414.
    #[test]
    fn a_width_the_row_kernels_do_not_unpack_refuses_naming_the_module() {
        let mut why = Why::default();
        let chip = Chip {
            tensor_units: false,
            row_bits: &[2, 4, 6, 8],
        };
        assert_eq!(
            test_admit(OQ4, chip, &mut why),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(Some(25), why.layer);
        assert_eq!("mlp.down_proj", why.module);
        assert_eq!(Width::new(5, 64, Kind::Affine), why.width);
        assert_eq!(
            test_admit(OQ2, chip, &mut why),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(5, why.width.bits);
    }

    /// Upstream widths.zig:424.
    #[test]
    fn a_dense_projection_and_an_unsupported_global_group_refuse() {
        let mut why = Why::default();
        let chip = Chip {
            tensor_units: false,
            ..Chip::default()
        };
        assert_eq!(
            test_admit(
                r#"{"bits":4,"group_size":64,"model.layers.3.self_attn.q_proj":false}"#,
                chip,
                &mut why,
            ),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(
            test_admit(r#"{"bits":4,"group_size":16}"#, chip, &mut why),
            Err(Error::BadAffine)
        );
    }

    /// Upstream widths.zig:430.
    #[test]
    fn a_4_64_run_off_the_32_row_lanes_takes_the_row_kernels_on_tensor_units() {
        let chip = Chip {
            tensor_units: true,
            ..Chip::default()
        };
        check(chip, 48, 5120, UNIFORM).unwrap();
        check(chip, 64, 5120, UNIFORM).unwrap();
    }

    /// Upstream widths.zig:435.
    #[test]
    fn a_mixed_stack_runs_every_member_alone_even_beside_its_own_width() {
        let mut buf = [[0usize; 2]; 3];
        let four = UNIFORM;
        let five = Width::new(5, 64, Kind::Affine);
        assert_eq!(vec![[0, 3]], runs(&[four, four, four], &mut buf));
        assert_eq!(
            vec![[0, 1], [1, 1], [2, 1]],
            runs(&[five, four, four], &mut buf)
        );
        assert_eq!(
            vec![[0, 1], [1, 1], [2, 1]],
            runs(&[four, five, four], &mut buf)
        );
    }

    /// Upstream widths.zig:444.
    #[test]
    fn timed_costs_keep_a_uniform_checkpoints_shape_and_give_each_mixed_one_its_own() {
        let mut tags = [0u64; 3];
        for (quantization, t) in [r#"{"bits":4,"group_size":64}"#, OQ4, OQ2]
            .into_iter()
            .zip(tags.iter_mut())
        {
            let text = test_config(quantization);
            let c = config::parse(text.as_bytes(), None).unwrap();
            let f = affine::Formats::init(text.as_bytes()).unwrap();
            let w = Widths::resolve(&f, c.clone()).unwrap();
            *t = w.tag();
            let mut buf = [0u8; 96];
            let got = cost_shape(&c, *t, &mut buf, 16, true).unwrap();
            assert_eq!(*t == 0, got == "64/5120/17408/248320/16/1");
        }
        assert_eq!(0, tags[0]);
        assert!(tags[1] != 0 && tags[2] != 0 && tags[1] != tags[2]);
    }

    /// Upstream widths.zig:464.
    #[test]
    fn resolved_widths_follow_overrides_under_any_checkpoint_prefix() {
        let text = test_config(OQ4);
        let c = config::parse(text.as_bytes(), None).unwrap();
        let f = affine::Formats::init(text.as_bytes()).unwrap();
        let w = Widths::resolve(&f, c).unwrap();
        assert_eq!(Width::new(6, 64, Kind::Affine), w.of(27, Member::V));
        assert_eq!(Width::new(5, 64, Kind::Affine), w.of(27, Member::K));
        assert_eq!(UNIFORM, w.of(27, Member::Q));
        assert_eq!(UNIFORM, w.head);
    }

    /// Upstream widths.zig:479.
    #[test]
    fn the_routed_block_admits_publishers_widths_and_refuses_unchecked_ones() {
        let mut why = Why::default();
        let published = r#"{"group_size":64,"bits":4,"mode":"affine",
"language_model.model.layers.0.mlp.gate":{"group_size":64,"bits":8},
"language_model.model.layers.0.mlp.shared_expert_gate":{"group_size":64,"bits":8}}"#;
        test_admit_routed(published, &mut why).unwrap();
        test_admit_routed(r#"{"group_size":64,"bits":8,"mode":"affine"}"#, &mut why).unwrap();
        assert_eq!(
            test_admit_routed(r#"{"group_size":32,"bits":4,"mode":"affine"}"#, &mut why),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(Error::UncheckedRoutedWidth, why.reason);
        let five = r#"{"group_size":64,"bits":4,"mode":"affine",
"language_model.model.layers.3.mlp.switch_mlp.up_proj":{"group_size":64,"bits":5}}"#;
        assert_eq!(
            test_admit_routed(five, &mut why),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(Error::UncheckedRoutedWidth, why.reason);
    }

    /// Upstream widths.zig:499.
    #[test]
    fn a_shared_expert_whose_width_differs_from_the_experts_is_refused_at_admission() {
        let mut why = Why::default();
        let mixed = r#"{"group_size":64,"bits":4,"mode":"affine",
"language_model.model.layers.5.mlp.shared_expert.down_proj":{"group_size":64,"bits":8}}"#;
        assert_eq!(
            test_admit_routed(mixed, &mut why),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(Error::SharedExpertWidth, why.reason);
        assert_eq!("mlp.shared_expert.down_proj", why.module);
    }

    /// Upstream widths.zig:510.
    #[test]
    fn qwen36_35b_a3b_published_widths_are_admitted_with_and_without_tensor_units() {
        let mut why = Why::default();
        let published = r#"{"group_size":64,"bits":4,"mode":"affine",
"language_model.model.layers.0.mlp.gate":{"group_size":64,"bits":8},
"language_model.model.layers.0.mlp.shared_expert_gate":{"group_size":64,"bits":8},
"language_model.model.layers.39.mlp.gate":{"group_size":64,"bits":8},
"language_model.model.layers.39.mlp.shared_expert_gate":{"group_size":64,"bits":8}}"#;
        for units in [true, false] {
            test_admit_a3b(published, units, &mut why).unwrap();
        }
        let split_gate = r#"{"group_size":64,"bits":4,"mode":"affine",
"language_model.model.layers.0.mlp.gate":{"group_size":64,"bits":8}}"#;
        assert_eq!(
            test_admit_a3b(split_gate, false, &mut why),
            Err(Error::UnqualifiedQwenFormat)
        );
        assert_eq!(Error::SharedGateWidth, why.reason);
    }

    /// Upstream widths.zig:530.
    #[test]
    fn looped_cost_shape_appends_cache_busting_tag_without_altering_qwen_shapes() {
        let text = test_config(r#"{"bits":4,"group_size":64}"#);
        let mut c = config::parse(text.as_bytes(), None).unwrap();
        let mut buf = [0u8; 96];
        assert_eq!(
            "64/5120/17408/248320/16/1",
            cost_shape(&c, 0, &mut buf, 16, true).unwrap()
        );
        c.looped = true;
        assert_eq!(
            "64/5120/17408/248320/16/1/sn2",
            cost_shape(&c, 0, &mut buf, 16, true).unwrap()
        );
        assert_eq!(
            "64/5120/17408/248320/16/0/w000000000000002a/sn2",
            cost_shape(&c, 0x2a, &mut buf, 16, false).unwrap()
        );
    }

    /// Upstream widths.zig:542.
    #[test]
    fn affine_widths_tag_keeps_mains_three_byte_key_and_non_affine_kinds_hash_distinctly() {
        let mut w = Widths::uniform_all(1);
        w.layers[0][0] = Width::new(8, 64, Kind::Affine);
        let mut want_hash = Wyhash::init(0x27);
        for l in &w.layers {
            for x in l {
                want_hash.update(&[x.bits, x.group as u8, (x.group >> 8) as u8]);
            }
        }
        for x in [w.embed, w.head] {
            want_hash.update(&[x.bits, x.group as u8, (x.group >> 8) as u8]);
        }
        assert_eq!(want_hash.final_() | 1, w.tag());
        w.layers[0][0] = Width::new(4, 128, Kind::Awq);
        assert_ne!(want_hash.final_() | 1, w.tag());
    }

    /// Upstream widths.zig:555.
    #[test]
    fn looped_affine_resolves_explicit_unquantized_embeddings_as_bf16_with_strict_heads_and_layers()
    {
        let base_text = test_config(r#"{"bits":4,"group_size":64}"#);
        let mut c_loop = config::parse(base_text.as_bytes(), None).unwrap();
        c_loop.looped = true;
        let c_plain = config::parse(base_text.as_bytes(), None).unwrap();

        for ov in [
            r#"{"bits":4,"group_size":64,"mode":"affine","model.embed_tokens":false}"#,
            r#"{"bits":4,"group_size":64,"mode":"affine","model.embed_tokens":{}}"#,
        ] {
            let text = test_config(ov);
            let w = Widths::resolve_model(&text, c_loop.clone()).unwrap();
            assert_eq!(Width::new(16, 0, Kind::Bf16), w.embed);
            assert_eq!(UNIFORM, w.head);
            assert_eq!(UNIFORM, w.layers[0][0]);
            let mut why = Why::default();
            let chip = Chip {
                tensor_units: true,
                ..Chip::default()
            };
            admit(&w, &c_loop, chip, &mut why).unwrap();
            // Non-looped checkpoints still refuse unquantized affine embeddings.
            assert_eq!(
                Widths::resolve_model(&text, c_plain.clone()),
                Err(Error::UnqualifiedQwenFormat)
            );
        }

        let bad_head = test_config(
            r#"{"bits":4,"group_size":64,"mode":"affine","model.embed_tokens":false,"lm_head":false}"#,
        );
        assert_eq!(
            Widths::resolve_model(&bad_head, c_loop),
            Err(Error::UnqualifiedQwenFormat)
        );
    }
}
