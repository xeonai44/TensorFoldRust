//! Host planning of `block.zig`'s decode emitter region.
//!
//! Host subset of `zig/src/families/deepseek_v41/block.zig` (550 lines):
//! the `emit` admission gate (`:531`-`:541`), the projection group metadata
//! `xGroup`/`qGroup`/`rankHeads`/`rankGroups` (`:408`-`:454`), the streams
//! and trellis metadata helpers (`:289`-`:313`), and the call-attribute state
//! machine of `Emitter.push`/`lateCoef` (`:215`-`:249`: scope `begin`,
//! branch `side`/`fork`/`join`/`mark`/`wait`, deferred `defer_side`/
//! `defer_join`, and TF_DSV41_COEF_LATE's deferred-coefficient reorder).
//!
//! Device/emitter gaps: `Emitter.window`/`fused`/`fusedNorm`/`upstream`/
//! `matmul` call emission, `block_moe`/`block_attn`/`block_index`/
//! `block_prefetch`/`float_linear`/`dsv41_kernels` launches, and
//! `append_last`'s borrowed-slice append (Rust `Call.args` is a shared
//! `&'a [Named<'a>]`, so growing it needs an owning call arena that this
//! host port does not introduce) stay documented gaps.
//!
//! Labelled adaptations: upstream `std.ArrayList(Call)` becomes `Vec<Call>`
//! owned by [`EmitState`]; `Emitter.lateCoef`'s `debug.assert` on the moved
//! call becomes [`Error::LateCoefInvariant`]; `cfg.validate()`'s config error
//! keeps its upstream name through [`EmitError::Config`].

use crate::block::Options;
use crate::block_admission;
use crate::block_calls::{Begin, Call, Dt};
use crate::config::{Config, ConfigError, Mode};
use crate::partition;

/// A dense projection group: weight prefixes, K and N
/// (`block.zig:408  const Group`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub ws: Vec<String>,
    pub ks: Vec<i64>,
    pub ns: Vec<i64>,
}

/// Why `block.emit` refuses a window (`block.zig:531`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitError {
    /// `InvalidBlock`: out-of-range world/rank/rows/positions, partition or
    /// admission refusal.
    InvalidBlock,
    /// `cfg.validate()`'s error (upstream propagates it unchanged).
    Config(ConfigError),
}

impl EmitError {
    /// The upstream error's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            EmitError::InvalidBlock => "InvalidBlock",
            EmitError::Config(e) => e.name(),
        }
    }
}

impl std::fmt::Display for EmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for EmitError {}

/// Why [`EmitState::push`] refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// TF_DSV41_COEF_LATE's moved call was not a deferred side call without a
    /// scope start (`block.zig:247` `debug.assert`).
    LateCoefInvariant,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LateCoefInvariant")
    }
}

impl std::error::Error for Error {}

/// The host admission gate of `emit` (`block.zig:531`-`:537`).
///
/// # Errors
/// [`EmitError::Config`] when `cfg.validate()` refuses, [`EmitError::InvalidBlock`]
/// for the world/rank/rows/position bounds, a refused output-group partition
/// or `block_admission.options`.
pub fn emit_gate(
    cfg: &Config,
    o: &Options,
    layers: &[u32],
    n: i64,
    start: i64,
) -> Result<(), EmitError> {
    cfg.validate().map_err(EmitError::Config)?;
    let world = o.world;
    if world == 0
        || world > 8
        || (world != 3 && (cfg.heads % world != 0 || cfg.o_groups % world != 0))
        || !(1..=64).contains(&n)
        || start < 0
        || o.limit < n
        || start > o.limit - n
        || o.rope_rows < n
        || start > o.rope_rows - n
    {
        return Err(EmitError::InvalidBlock);
    }
    partition::output_groups(cfg.o_groups, o.rank as usize, world as usize)
        .map_err(|_| EmitError::InvalidBlock)?;
    block_admission::options(cfg, &block_admission::Options::from_block(*o), layers, n)
        .map_err(|_| EmitError::InvalidBlock)?;
    Ok(())
}

/// This rank's attention heads, in whole output groups
/// (`block.zig:428  Emitter.rankHeads`).
///
/// # Errors
/// [`partition::Error::SplitNotOnGroups`] when the rank/world split is refused.
pub fn rank_heads(cfg: &Config, o: &Options) -> Result<u32, partition::Error> {
    Ok(partition::output_share(cfg.heads, cfg.o_groups, o.rank as usize, o.world as usize)?.len)
}

/// This rank's output groups (`block.zig:433  Emitter.rankGroups`).
///
/// # Errors
/// [`partition::Error::SplitNotOnGroups`] when the rank/world split is refused.
pub fn rank_groups(cfg: &Config, o: &Options) -> Result<u32, partition::Error> {
    Ok(partition::output_groups(cfg.o_groups, o.rank as usize, o.world as usize)?.len)
}

/// The x group: `wq_a`, `wkv`, then a KV source's compressor projections
/// (`block.zig:411  Emitter.xGroup`).
#[must_use]
pub fn x_group(cfg: &Config, layer: u32) -> Group {
    let d = i64::from(cfg.hidden);
    let ratio = cfg.compress_ratio(layer);
    let comp: usize = if cfg.is_kv_source(layer) {
        if ratio == 2 { 2 } else { 1 }
    } else {
        0
    };
    let names = ["wq_a", "wkv", "comp_wkv", "comp_wgate"];
    let count = 2 + comp;
    let mut ws = Vec::with_capacity(count);
    let mut ns = Vec::with_capacity(count);
    for (i, name) in names.iter().take(count).enumerate() {
        ws.push(format!("L{layer}.attn.{name}"));
        ns.push(if i == 0 {
            i64::from(cfg.q_lora)
        } else {
            i64::from(cfg.head_dim)
        });
    }
    let ks = vec![d; count];
    Group { ws, ks, ns }
}

/// The q group: `wq_b`, and an indexer's `ix_wq_b`
/// (`block.zig:438  Emitter.qGroup`).
///
/// # Errors
/// [`partition::Error::SplitNotOnGroups`] when the rank head split is refused.
pub fn q_group(cfg: &Config, o: &Options, layer: u32) -> Result<Group, partition::Error> {
    let ix = matches!(cfg.mode(layer), Mode::Full | Mode::Reindex);
    let count = if ix { 2 } else { 1 };
    let mut ws = Vec::with_capacity(count);
    let mut ns = Vec::with_capacity(count);
    ws.push(format!("L{layer}.attn.wq_b"));
    ns.push(i64::from(rank_heads(cfg, o)?) * i64::from(cfg.head_dim));
    if ix {
        ws.push(format!("L{layer}.attn.ix_wq_b"));
        ns.push(i64::from(cfg.index_heads) * i64::from(cfg.index_dim));
    }
    let ks = vec![i64::from(cfg.q_lora); count];
    Ok(Group { ws, ks, ns })
}

/// A per-row/per-window buffer role's metadata (the emitter's `buf`/`t`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufMeta {
    pub role: String,
    pub dt: Dt,
    pub shape: Vec<i64>,
}

/// The current stream buffer `w.x{cur}` (`block.zig:289  Emitter.streams`).
#[must_use]
pub fn streams_meta(cur: u8, n: i64, hidden: u32) -> BufMeta {
    BufMeta {
        role: format!("w.x{}", u32::from(cur)),
        dt: Dt::Bf16,
        shape: vec![n, 4 * i64::from(hidden)],
    }
}

/// The spare stream buffer `w.x{1 - cur}` (`block.zig:293  Emitter.spare`).
#[must_use]
pub fn spare_meta(cur: u8, n: i64, hidden: u32) -> BufMeta {
    BufMeta {
        role: format!("w.x{}", u32::from(1 - cur)),
        dt: Dt::Bf16,
        shape: vec![n, 4 * i64::from(hidden)],
    }
}

/// Positions after this window: the last row's + 1 (`block.zig:285  Emitter.end`).
#[must_use]
pub fn end(start: i64, n: i64) -> i64 {
    start + n
}

/// A trellis's run-time words shape `[N/128, K/16, 8, 4 K2]` (`block.zig:304
/// Emitter.words`), or `None` when a dimension is not divisible.
#[must_use]
pub fn words_shape(k: i64, n: i64, k2: i64) -> Option<[i64; 4]> {
    if k <= 0 || n <= 0 || k2 < 0 || k % 16 != 0 || n % 128 != 0 {
        return None;
    }
    Some([n / 128, k / 16, 8, 4 * k2])
}

/// Bytes of a group's trellis `(K/16 * N/16) * 8 * K2 * 2`
/// (`block.zig:310  Emitter.trellisBytes`), or `None` when not divisible or
/// the product overflows.
#[must_use]
pub fn trellis_bytes(k: i64, n: i64, k2: i64) -> Option<u64> {
    if k <= 0 || n <= 0 || k2 < 0 || k % 16 != 0 || n % 16 != 0 {
        return None;
    }
    let cells = u64::try_from(k / 16)
        .ok()?
        .checked_mul(u64::try_from(n / 16).ok()?)?;
    cells
        .checked_mul(8)?
        .checked_mul(u64::try_from(k2).ok()?)?
        .checked_mul(2)
}

/// The host state of `block.zig:146 Emitter` that selects each call's
/// attributes and applies TF_DSV41_COEF_LATE (`:215`-`:249`).
#[derive(Clone, Debug)]
pub struct EmitState<'a> {
    pub begin: Begin,
    pub cur: u8,
    pub coef: u8,
    pub br_side: bool,
    pub br_fork: bool,
    pub br_join: bool,
    pub br_mark: u8,
    pub br_wait: u8,
    pub df_side: bool,
    pub df_join: bool,
    pub df_pending: bool,
    /// Index of the deferred coefficient launch not joined yet.
    pub df_at: Option<usize>,
    /// TF_DSV41_COEF_LATE (`Options.coef_late`).
    pub coef_late: bool,
    /// `e.marks != null`: a TBO/prefill marked program disables `lateCoef`.
    pub has_marks: bool,
    pub out: Vec<Call<'a>>,
}

impl Default for EmitState<'_> {
    fn default() -> Self {
        EmitState {
            begin: Begin::Window,
            cur: 0,
            coef: 0,
            br_side: false,
            br_fork: false,
            br_join: false,
            br_mark: 0,
            br_wait: 0,
            df_side: false,
            df_join: false,
            df_pending: false,
            df_at: None,
            coef_late: false,
            has_marks: false,
            out: Vec::new(),
        }
    }
}

impl<'a> EmitState<'a> {
    /// `Emitter.push` (`block.zig:215`): stamps the pending scope/branch/
    /// deferred attributes on `c`, clears the one-shot flags, optionally runs
    /// `lateCoef`, then appends the call.
    ///
    /// # Errors
    /// [`Error::LateCoefInvariant`] when a deferred call recorded by
    /// `lateCoef` was not a deferred side call without a scope start.
    pub fn push(&mut self, mut c: Call<'a>) -> Result<(), Error> {
        c.begin = self.begin;
        self.begin = Begin::None;
        c.side = self.br_side;
        c.fork = self.br_fork;
        c.join = self.br_join;
        c.mark = self.br_mark;
        c.wait = self.br_wait;
        self.br_fork = false;
        self.br_join = false;
        self.br_mark = 0;
        self.br_wait = 0;
        c.defer_side = self.df_side;
        c.defer_join = self.df_join;
        self.df_side = false;
        self.df_join = false;
        if self.coef_late && !self.has_marks {
            self.late_coef(&c)?;
        }
        self.out.push(c);
        Ok(())
    }

    /// TF_DSV41_COEF_LATE: a deferred coef launch moves to just before the
    /// next exchange of its fork region; same data (`block.zig:237`).
    fn late_coef(&mut self, x: &Call<'_>) -> Result<(), Error> {
        if x.defer_join {
            self.df_at = None;
        }
        if x.defer_side {
            self.df_at = Some(self.out.len());
            return Ok(());
        }
        let Some(at) = self.df_at else {
            return Ok(());
        };
        if !(x.glue && x.name.starts_with("glue.exchange")) {
            return Ok(());
        }
        self.df_at = None;
        if at >= self.out.len() {
            return Err(Error::LateCoefInvariant);
        }
        let moved = self.out.remove(at);
        if !(moved.defer_side && moved.begin == Begin::None) {
            return Err(Error::LateCoefInvariant);
        }
        self.out.push(moved);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Arg, Named, Role, Tensor};

    fn coef_call() -> Call<'static> {
        Call {
            name: "tf_dsv41_mhc_cuda_v1.coef",
            ..Call::default()
        }
    }

    fn exchange_call() -> Call<'static> {
        Call {
            glue: true,
            name: "glue.exchange",
            ..Call::default()
        }
    }

    fn plain_call(name: &'static str) -> Call<'static> {
        Call {
            name,
            ..Call::default()
        }
    }

    /// Mirrors `block_test.zig:11` "decode emitter rejects zero world before
    /// divisions" and `:19` "decode emitter rejects empty row windows"
    /// (`block.zig:531`-`:537`).
    #[test]
    fn emit_gate_rejects_zero_world_and_empty_row_windows() {
        let cfg = Config::default();
        let layers = [0u32];
        assert_eq!(
            emit_gate(
                &cfg,
                &Options {
                    world: 0,
                    ..Options::default()
                },
                &layers,
                1,
                0
            ),
            Err(EmitError::InvalidBlock)
        );
        assert_eq!(
            emit_gate(&cfg, &Options::default(), &layers, 0, 0),
            Err(EmitError::InvalidBlock)
        );
    }

    /// Mirrors `block_test.zig:48` "expert scratch admission covers backbone
    /// and DSpark windows" (`block.zig:537` -> `block_admission.options`).
    #[test]
    fn emit_gate_mirrors_expert_scratch_admission() {
        let cfg = Config::default();
        assert_eq!(
            emit_gate(
                &cfg,
                &Options {
                    expert_rows: 1,
                    expert_topp: None,
                    ..Options::default()
                },
                &[0],
                8,
                0
            ),
            Err(EmitError::InvalidBlock)
        );
        assert_eq!(
            emit_gate(
                &cfg,
                &Options {
                    dspark_rows: 7,
                    ..Options::default()
                },
                &[40],
                8,
                0
            ),
            Err(EmitError::InvalidBlock)
        );
        for o in [
            Options {
                expert_rows: -1,
                ..Options::default()
            },
            Options {
                dspark_rows: -1,
                ..Options::default()
            },
            Options {
                branch_rows: -1,
                ..Options::default()
            },
            Options {
                expert_rows: i64::MAX,
                ..Options::default()
            },
            Options {
                dspark_rows: i64::MAX,
                ..Options::default()
            },
        ] {
            assert_eq!(
                emit_gate(&cfg, &o, &[0], 8, 0),
                Err(EmitError::InvalidBlock)
            );
        }
        let ok = Options {
            expert_rows: 8,
            dspark_rows: 8,
            expert_topp: None,
            ..Options::default()
        };
        assert_eq!(emit_gate(&cfg, &ok, &[0], 8, 0), Ok(()));
        assert_eq!(emit_gate(&cfg, &ok, &[40], 8, 0), Ok(()));
    }

    /// Port-added: the remaining `emit` window bounds (`block.zig:533`-`:535`):
    /// world 0..8 with world 3 exempt from the divisibility rule, rows 1..64,
    /// start/limit/rope bounds, output-group partition and config validation.
    #[test]
    fn emit_gate_checks_window_bounds_worlds_and_config() {
        let cfg = Config::default();
        let o = Options::default();
        assert_eq!(emit_gate(&cfg, &o, &[0], 16, 0), Ok(()));
        // world 3 is allowed although 64 % 3 != 0; world > 8 refused; world 5 refused
        assert_eq!(
            emit_gate(&cfg, &Options { world: 3, ..o }, &[0], 16, 0),
            Ok(())
        );
        assert_eq!(
            emit_gate(&cfg, &Options { world: 9, ..o }, &[0], 16, 0),
            Err(EmitError::InvalidBlock)
        );
        assert_eq!(
            emit_gate(&cfg, &Options { world: 5, ..o }, &[0], 16, 0),
            Err(EmitError::InvalidBlock)
        );
        assert_eq!(
            emit_gate(&cfg, &o, &[0], 65, 0),
            Err(EmitError::InvalidBlock)
        );
        assert_eq!(
            emit_gate(&cfg, &o, &[0], 16, -1),
            Err(EmitError::InvalidBlock)
        );
        // start > limit - n and rope_rows < n / start > rope_rows - n
        assert_eq!(
            emit_gate(&cfg, &o, &[0], 16, 4081),
            Err(EmitError::InvalidBlock)
        );
        assert_eq!(emit_gate(&cfg, &o, &[0], 16, 4080), Ok(()));
        let short_rope = Options { rope_rows: 16, ..o };
        assert_eq!(emit_gate(&cfg, &short_rope, &[0], 16, 0), Ok(()));
        assert_eq!(
            emit_gate(&cfg, &short_rope, &[0], 16, 1),
            Err(EmitError::InvalidBlock)
        );
        // out-of-range rank refused by outputGroups
        assert_eq!(
            emit_gate(
                &cfg,
                &Options {
                    rank: 2,
                    world: 2,
                    ..o
                },
                &[0],
                16,
                0
            ),
            Err(EmitError::InvalidBlock)
        );
        // a layer past all_layers is refused by admission
        assert_eq!(
            emit_gate(&cfg, &o, &[cfg.all_layers()], 16, 0),
            Err(EmitError::InvalidBlock)
        );
        // config validation error keeps its own name
        let bad = Config {
            hidden: 0,
            ..Config::default()
        };
        assert_eq!(
            emit_gate(&bad, &o, &[0], 16, 0),
            Err(EmitError::Config(ConfigError::BadConfig))
        );
    }

    /// Mirrors `world3_emit_test.zig:108` "world three: prefetch sources read
    /// each rank's own wq_b and wo_a groups" (`qGroup` ns[0]) and pins
    /// `xGroup`'s compressor expansion (`block.zig:411`, `:438`).
    #[test]
    fn groups_follow_rank_heads_and_kv_source_ratios() {
        let cfg = Config::default();
        let heads = [24u32, 24, 16];
        let groups = [3u32, 3, 2];
        for rank in 0..3usize {
            let o = Options {
                world: 3,
                rank: rank as u32,
                ..Options::default()
            };
            assert_eq!(rank_heads(&cfg, &o), Ok(heads[rank]));
            assert_eq!(rank_groups(&cfg, &o), Ok(groups[rank]));
            let q = q_group(&cfg, &o, 0).unwrap();
            assert_eq!(q.ws, vec!["L0.attn.wq_b".to_owned()]);
            assert_eq!(q.ks, vec![1280]);
            assert_eq!(q.ns, vec![i64::from(heads[rank]) * 512]);
        }
        // world 4: 16 real heads a rank, two output groups, q32 padded to 32
        let o4 = Options {
            world: 4,
            rank: 0,
            ..Options::default()
        };
        assert_eq!(rank_heads(&cfg, &o4), Ok(16));
        assert_eq!(rank_groups(&cfg, &o4), Ok(2));
        // layer 0: SWA, no compressor; layer 2: ratio-2 KV source -> 2
        // compressor projections; layer 20: ratio-1 source -> 1; layer 1: no
        let x0 = x_group(&cfg, 0);
        assert_eq!(x0.ws, vec!["L0.attn.wq_a", "L0.attn.wkv"]);
        assert_eq!(x0.ks, vec![5120, 5120]);
        assert_eq!(x0.ns, vec![1280, 512]);
        let x2 = x_group(&cfg, 2);
        assert_eq!(
            x2.ws,
            vec![
                "L2.attn.wq_a",
                "L2.attn.wkv",
                "L2.attn.comp_wkv",
                "L2.attn.comp_wgate"
            ]
        );
        assert_eq!(x2.ks, vec![5120; 4]);
        assert_eq!(x2.ns, vec![1280, 512, 512, 512]);
        let x20 = x_group(&cfg, 20);
        assert_eq!(
            x20.ws,
            vec!["L20.attn.wq_a", "L20.attn.wkv", "L20.attn.comp_wkv"]
        );
        // layer 2 is Full (kv source) so q_group adds ix_wq_b with the
        // indexer's shape; layer 20 is not an index source either -> Full;
        // layer 1 is SWA -> one projection; layer 3 ratio 2 Reuse? not source
        let q2 = q_group(&cfg, &o4, 2).unwrap();
        assert_eq!(q2.ws, vec!["L2.attn.wq_b", "L2.attn.ix_wq_b"]);
        assert_eq!(q2.ks, vec![1280, 1280]);
        assert_eq!(q2.ns, vec![16 * 512, 32 * 128]);
        let q1 = q_group(&cfg, &o4, 1).unwrap();
        assert_eq!(q1.ws, vec!["L1.attn.wq_b"]);
        assert_eq!(q1.ks, vec![1280]);
    }

    /// Port-added: the stream/trellis metadata helpers (`block.zig:285`-`:313`).
    #[test]
    fn stream_and_trellis_metadata_match_the_emitter_helpers() {
        let s = streams_meta(0, 17, 5120);
        assert_eq!(s.role, "w.x0");
        assert_eq!(s.dt, Dt::Bf16);
        assert_eq!(s.shape, vec![17, 20_480]);
        let sp = spare_meta(0, 17, 5120);
        assert_eq!(sp.role, "w.x1");
        assert_eq!(sp.shape, vec![17, 20_480]);
        assert_eq!(spare_meta(1, 4, 5120).role, "w.x0");
        assert_eq!(end(4000, 24), 4024);
        assert_eq!(words_shape(512, 128, 8), Some([1, 32, 8, 32]));
        assert_eq!(words_shape(512, 512, 10), Some([4, 32, 8, 40]));
        assert_eq!(words_shape(513, 128, 8), None);
        assert_eq!(words_shape(512, 129, 8), None);
        // (K/16 * N/16) * 8 * K2 * 2
        assert_eq!(trellis_bytes(512, 128, 8), Some(32 * 8 * 8 * 8 * 2));
        assert_eq!(trellis_bytes(512, 128, 10), Some(32 * 8 * 8 * 10 * 2));
        assert_eq!(trellis_bytes(0, 128, 8), None);
        assert_eq!(trellis_bytes(i64::MAX, i64::MAX, i64::MAX), None);
    }

    /// Port-added: `Emitter.push`/`lateCoef` (`block.zig:215`-`:249`). Scope
    /// begin, branch and deferred flags are one-shot; TF_DSV41_COEF_LATE moves
    /// a deferred coefficient launch to just before the next `glue.exchange`
    /// (after the calls between), keeps it when a deferred join arrives first,
    /// and is disabled when marks are present (TBO/prefill).
    #[test]
    fn push_stamps_attributes_and_late_coef_reorders_before_the_next_exchange() {
        // attribute stamping and one-shot clearing
        let args = [Named {
            name: "x",
            arg: Arg::T(Tensor {
                role: Role::Buf("L.a"),
                dt: Dt::Bf16,
                shape: &[1],
                stride: &[1],
                offset: 0,
            }),
        }];
        let mut st = EmitState {
            br_side: true,
            br_fork: true,
            br_mark: 3,
            br_wait: 2,
            df_join: true,
            ..EmitState::default()
        };
        st.push(Call {
            name: "k.a",
            args: &args,
            ..Call::default()
        })
        .unwrap();
        let first = st.out[0];
        assert_eq!(first.begin, Begin::Window);
        assert!(first.side && first.fork && first.defer_join);
        assert_eq!((first.mark, first.wait), (3, 2));
        assert!(!st.br_fork && !st.br_join && st.br_mark == 0 && st.br_wait == 0);
        assert!(!st.df_side && !st.df_join);
        assert!(st.br_side, "side stays until the emitter turns it off");
        st.br_side = false;
        st.begin = Begin::Layer;
        st.push(plain_call("k.b")).unwrap();
        let second = st.out[1];
        assert_eq!(second.begin, Begin::Layer);
        assert!(!second.side && !second.fork && !second.join && second.mark == 0);
        assert_eq!(st.begin, Begin::None);

        // coef_late: normal, deferred coef, between, exchange -> the deferred
        // call moves after `between`, just before the exchange.
        let mut st = EmitState {
            coef_late: true,
            begin: Begin::None,
            ..EmitState::default()
        };
        st.push(plain_call("k.before")).unwrap();
        st.df_side = true;
        st.push(coef_call()).unwrap();
        st.push(plain_call("k.between")).unwrap();
        st.push(exchange_call()).unwrap();
        let names: Vec<&str> = st.out.iter().map(|c| c.name).collect();
        assert_eq!(
            names,
            vec![
                "k.before",
                "k.between",
                "tf_dsv41_mhc_cuda_v1.coef",
                "glue.exchange"
            ]
        );
        let moved = st.out[2];
        assert!(moved.defer_side && moved.begin == Begin::None);
        assert_eq!(st.df_at, None);

        // a deferred join clears the pending move: the exchange does not move it
        let mut st = EmitState {
            coef_late: true,
            begin: Begin::None,
            ..EmitState::default()
        };
        st.df_side = true;
        st.push(coef_call()).unwrap();
        st.df_join = true;
        st.push(plain_call("k.reader")).unwrap();
        st.push(exchange_call()).unwrap();
        let names: Vec<&str> = st.out.iter().map(|c| c.name).collect();
        assert_eq!(
            names,
            vec!["tf_dsv41_mhc_cuda_v1.coef", "k.reader", "glue.exchange"]
        );
        assert!(st.out[1].defer_join);
        assert!(st.out[0].defer_side);

        // marks != null (TBO / emitTbo) disables lateCoef entirely
        let mut st = EmitState {
            coef_late: true,
            has_marks: true,
            begin: Begin::None,
            ..EmitState::default()
        };
        st.df_side = true;
        st.push(coef_call()).unwrap();
        st.push(plain_call("k.between")).unwrap();
        st.push(exchange_call()).unwrap();
        let names: Vec<&str> = st.out.iter().map(|c| c.name).collect();
        assert_eq!(
            names,
            vec!["tf_dsv41_mhc_cuda_v1.coef", "k.between", "glue.exchange"]
        );

        // coef_late off keeps the deferred call where it was pushed
        let mut st = EmitState {
            begin: Begin::None,
            ..EmitState::default()
        };
        st.df_side = true;
        st.push(coef_call()).unwrap();
        st.push(plain_call("k.between")).unwrap();
        st.push(exchange_call()).unwrap();
        assert_eq!(st.out[0].name, "tf_dsv41_mhc_cuda_v1.coef");
    }

    /// Port-added: `lateCoef`'s moved-call invariant (`block.zig:247`).
    #[test]
    fn late_coef_refuses_a_moved_call_without_the_deferred_side_flag() {
        let mut st = EmitState {
            coef_late: true,
            begin: Begin::None,
            ..EmitState::default()
        };
        st.df_side = true;
        st.push(plain_call("coef")).unwrap();
        // tamper: the recorded call is no longer defer_side
        st.out[0].defer_side = false;
        assert_eq!(st.push(exchange_call()), Err(Error::LateCoefInvariant));
    }
}
