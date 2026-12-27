//! Nemotron-H's bytes on one HIP rank: the weights as tensor parallelism
//! cuts them, a token's keys, a stream's state.
//!
//! Port of `zig/src/families/nemotron/hip/plan.zig` (277 lines) and its five
//! tests.

use crate::config::{Config, Kind, Width};

/// Stored: the checkpoint's bytes. Device: as the loader places them, its
/// bf16 vectors widened to fp32 (upstream `plan.zig:8  pub const Mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Stored,
    Device,
}

/// The MTP head rank 0 holds: none, the head alone at its file's `width`, or
/// with `drafts` rows of the vocabulary head (upstream `plan.zig:11  pub const Head`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Head {
    pub mtp: bool,
    pub drafts: usize,
    pub width: Width,
}

/// Where a checkpoint's weights live on a rank of `world`
/// (upstream `plan.zig:14  pub const Weights`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    /// On every rank: the embedding, the norms, the routers.
    pub replicated: u64,
    /// This rank's share: Mamba and attention heads, routed experts, vocabulary rows of the head.
    pub split: u64,
    /// Rank 0 alone: the shared experts.
    pub shared: u64,
    /// Rank 0 alone: the MTP head, whole, and its draft rows.
    pub head: u64,
}

impl Weights {
    #[must_use]
    pub fn device(&self, rank: u32) -> u64 {
        self.replicated + self.split + if rank == 0 { self.shared + self.head } else { 0 }
    }

    #[must_use]
    pub fn total(&self, world: u32) -> u64 {
        let w = u64::from(world);
        self.replicated * w + self.split * w + self.shared + self.head
    }
}

/// Bytes of an MLX affine matrix at width `w`: packed codes, then a bf16
/// scale and bias a group (upstream `plan.zig:34  pub fn affine`).
#[must_use]
pub fn affine(w: Width, n: u64, k: u64) -> u64 {
    n * k * u64::from(w.bits) / 8 + 4 * n * (k / u64::from(w.group))
}

/// The token table's bytes: bf16 as stored when config.json says so, else an
/// affine matrix at its width (upstream `plan.zig:39  pub fn embedBytes`).
#[must_use]
pub fn embed_bytes(c: &Config) -> u64 {
    let d = c.hidden as u64;
    if c.embed_bf16 {
        c.vocab as u64 * d * 2
    } else {
        affine(c.embed_width, c.vocab as u64, d)
    }
}

/// Why a tensor-parallel dimension would not split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnevenSplit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnevenSplit")
    }
}

impl std::error::Error for Error {}

fn even(n: u64, world: u32) -> Result<u64, Error> {
    if world == 0 || n % u64::from(world) != 0 {
        return Err(Error::UnevenSplit);
    }
    Ok(n / u64::from(world))
}

/// Key and value heads a rank holds: its share, one head shared by
/// `world / kv_heads` ranks past that (upstream `plan.zig:49  kvHeads`).
///
/// # Errors
/// [`Error::UnevenSplit`] when the heads do not cut over the ranks.
pub fn kv_heads(c: &Config, world: u32) -> Result<u64, Error> {
    if world as usize > c.kv_heads {
        if world as usize % c.kv_heads != 0 {
            return Err(Error::UnevenSplit);
        }
        return Ok(1);
    }
    even(c.kv_heads as u64, world)
}

/// A stored bf16 vector's bytes in `mode`.
fn float(mode: Mode, n: u64) -> u64 {
    n * if mode == Mode::Device { 4 } else { 2 }
}

/// A mixer's bytes into `w`, its matrices at `ws` (members(kind) order);
/// `whole` keeps it uncut (the MTP head's) (upstream `plan.zig:60  mixer`).
fn mixer(
    c: &Config,
    kind: Kind,
    ws: [Width; 4],
    world: u32,
    mode: Mode,
    whole: bool,
    w: &mut Weights,
) -> Result<(), Error> {
    let d = c.hidden as u64;
    let cuts: u32 = if whole { 1 } else { world };
    let mut cut: u64 = 0;
    let mut mine: u64 = 0;
    match kind {
        Kind::Mamba => {
            let heads = even(c.mamba_heads as u64, cuts)?;
            let inner = heads * c.mamba_head_dim as u64;
            let groups = even(c.groups as u64, cuts)?;
            let conv = inner + 2 * groups * c.state as u64;
            cut += affine(ws[0], inner + conv + heads, d) + affine(ws[1], d, inner);
            cut += float(mode, conv * c.conv_kernel as u64 + conv + 3 * heads + inner);
        }
        Kind::Attention => {
            let heads = even(c.heads as u64, cuts)?;
            let kv = if whole {
                c.kv_heads as u64
            } else {
                kv_heads(c, world)?
            };
            cut += affine(ws[0], heads * c.head_dim as u64, d)
                + affine(ws[1], kv * c.head_dim as u64, d)
                + affine(ws[2], kv * c.head_dim as u64, d)
                + affine(ws[3], d, heads * c.head_dim as u64);
        }
        Kind::Moe => {
            mine += float(mode, c.experts as u64 * d) + c.experts as u64 * 4;
            cut += even(c.experts as u64, cuts)?
                * (affine(ws[0], c.expert_width as u64, d)
                    + affine(ws[1], d, c.expert_width as u64));
            let shared = affine(ws[2], c.shared_width as u64, d)
                + affine(ws[3], d, c.shared_width as u64);
            if whole {
                cut += shared;
            } else {
                w.shared += shared;
            }
        }
    }
    if whole {
        w.head += cut + mine;
    } else {
        w.split += cut;
        w.replicated += mine;
    }
    Ok(())
}

/// The weights of `c` on one rank of `world`, the MTP head as `head` says
/// (upstream `plan.zig:96  pub fn weights`).
///
/// # Errors
/// [`Error::UnevenSplit`] when a tensor-parallel dimension does not split.
pub fn weights(c: &Config, world: u32, mode: Mode, head: Head) -> Result<Weights, Error> {
    let mut w = Weights::default();
    let d = c.hidden as u64;
    w.replicated += embed_bytes(c) + float(mode, d);
    w.split += affine(
        c.head_width,
        even(c.vocab as u64, world)?,
        d,
    );
    for i in 0..c.layers {
        w.replicated += float(mode, d);
        mixer(c, c.kinds[i], c.widths[i], world, mode, false, &mut w)?;
    }
    if head.mtp {
        let hw = [head.width; 4];
        w.head += affine(head.width, d, 2 * d) + float(mode, 5 * d);
        mixer(c, Kind::Attention, hw, world, mode, true, &mut w)?;
        mixer(c, Kind::Moe, hw, world, mode, true, &mut w)?;
        // the draft rows are the vocabulary head's own, at its width
        if mode == Mode::Device && head.drafts > 0 {
            w.head += affine(c.head_width, head.drafts as u64, d) + head.drafts as u64 * 4;
        }
    }
    Ok(w)
}

/// Attention layers a stream's keys and values fill: the model's, and the MTP
/// head's one (upstream `plan.zig:124  pub fn attentionLayers`).
#[must_use]
pub fn attention_layers(c: &Config, mtp: bool) -> u64 {
    c.count(Kind::Attention) as u64 + u64::from(mtp)
}

/// A position's cache bytes on one rank: keys and values of every attention
/// layer, the MTP head's whole (upstream `plan.zig:129  pub fn tokenBytes`).
///
/// # Errors
/// [`Error::UnevenSplit`] when the kv heads do not split.
pub fn token_bytes(c: &Config, world: u32, act: u64, mtp: bool) -> Result<u64, Error> {
    let heads = c.count(Kind::Attention) as u64 * kv_heads(c, world)?
        + if mtp { c.kv_heads as u64 } else { 0 };
    Ok(heads * 2 * c.head_dim as u64 * act)
}

/// One Mamba layer's per-stream state on a rank: the conv tail (kernel - 1
/// rows, act) and the SSM state (fp32) (upstream `plan.zig:137  pub const MambaState`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MambaState {
    pub conv: u64,
    pub ssm: u64,
}

impl MambaState {
    /// Upstream: `plan.zig:141  pub fn of`.
    ///
    /// # Errors
    /// [`Error::UnevenSplit`] when the Mamba heads or groups do not split.
    pub fn of(c: &Config, world: u32, act: u64) -> Result<MambaState, Error> {
        let heads = even(c.mamba_heads as u64, world)?;
        let conv = heads * c.mamba_head_dim as u64
            + 2 * even(c.groups as u64, world)? * c.state as u64;
        Ok(MambaState {
            conv: (c.conv_kernel as u64 - 1) * conv * act,
            ssm: heads * c.mamba_head_dim as u64 * c.state as u64 * 4,
        })
    }
}

/// A stream's Mamba state on one rank, at any length
/// (upstream `plan.zig:151  pub fn streamBytes`).
///
/// # Errors
/// [`Error::UnevenSplit`] when the Mamba heads or groups do not split.
pub fn stream_bytes(c: &Config, world: u32, act: u64) -> Result<u64, Error> {
    let s = MambaState::of(c, world, act)?;
    Ok(c.count(Kind::Mamba) as u64 * (s.conv + s.ssm))
}

/// Positions one stream may hold in what the weights and `scratch` leave of
/// `room`, or 0 (upstream `plan.zig:157  pub fn window`).
///
pub fn window(room: u64, weights_bytes: u64, scratch: u64, token: u64, stream: u64) -> u64 {
    let fixed = weights_bytes + scratch + stream;
    if fixed >= room { 0 } else { (room - fixed) / token }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Why;

    const STOCK: &[u8] = include_bytes!("../fixtures/config.json");

    fn lightning() -> Config {
        let mut why = Why::default();
        crate::config::parse(STOCK, &mut why).expect("the stock Lightning config")
    }

    /// Mirrors `plan.zig:165` test "the plan counts every byte of the stock checkpoint and its MTP head, and splits them without loss".
    #[test]
    fn plan_counts_stock_checkpoint_and_splits_without_loss() {
        let c = lightning();
        // the stock safetensors headers: four text shards, then mtp-4bit.safetensors
        let text: u64 =
            5118606464 + 5291542144 + 5291542144 + 2073648640;
        let mtp: u64 = 751635200;
        let one = weights(&c, 1, Mode::Stored, Head::default()).unwrap();
        assert_eq!(text, one.total(1));
        let with_head = weights(
            &c,
            1,
            Mode::Stored,
            Head {
                mtp: true,
                ..Head::default()
            },
        )
        .unwrap();
        assert_eq!(text + mtp, with_head.total(1));
        for world in [2u32, 4, 8] {
            let w = weights(&c, world, Mode::Stored, Head::default()).unwrap();
            // every cut part sums back; only the replicated parts and the kv heads past two ranks add
            let extra = if world > 2 {
                (u64::from(world) - 2) * 6 * 2 * affine(Width::default(), 128, 2688)
            } else {
                0
            };
            assert_eq!(one.split, w.split * u64::from(world) - extra);
            assert_eq!(one.shared, w.shared);
            assert_eq!(one.replicated, w.replicated);
        }
        assert_eq!(
            Err(Error::UnevenSplit),
            weights(&c, 3, Mode::Stored, Head::default())
        );
        assert_eq!(
            Err(Error::UnevenSplit),
            weights(&c, 16, Mode::Stored, Head::default())
        );
    }

    /// The stock config at `bits`, with `eights` modules and every MoE layer's
    /// shared expert at 8-bit, oQ's layout (upstream `plan.zig:187` oq).
    fn oq(bits: u8, eights: &[&str]) -> Config {
        let stock = std::str::from_utf8(STOCK).unwrap();
        let c = lightning();
        let mut entries = format!("\"bits\": {bits}");
        for m in eights {
            entries.push_str(&format!(", \"{m}\": {{\"bits\": 8}}"));
        }
        for (i, kind) in c.kinds.iter().take(c.layers).enumerate() {
            if *kind == Kind::Moe {
                for p in ["up", "down"] {
                    entries.push_str(&format!(
                        ", \"backbone.layers.{i}.mixer.shared_experts.{p}_proj\": {{\"bits\": 8}}"
                    ));
                }
            }
        }
        let text = stock.replacen("\"bits\": 4", &entries, 1);
        let mut why = Why::default();
        crate::config::parse(text.as_bytes(), &mut why).expect("the oQ config")
    }

    /// Mirrors `plan.zig:204` test "the plan counts every byte of oQ6 and oQ8 checkpoints at each matrix's own width".
    #[test]
    fn plan_counts_oq6_and_oq8_at_each_width() {
        // the tensors of TensorFold's oQ6 (embedding, head, layer 42's attention and shared experts at 8-bit) and oQ8
        let six = oq(
            6,
            &[
                "backbone.embeddings",
                "lm_head",
                "backbone.layers.42.mixer.q_proj",
                "backbone.layers.42.mixer.k_proj",
                "backbone.layers.42.mixer.v_proj",
                "backbone.layers.42.mixer.o_proj",
            ],
        );
        assert_eq!(
            25964363648,
            weights(&six, 1, Mode::Stored, Head::default())
                .unwrap()
                .total(1)
        );
        let eight = oq(8, &[]);
        assert_eq!(
            33559877504,
            weights(&eight, 1, Mode::Stored, Head::default())
                .unwrap()
                .total(1)
        );
        // the head file at its own width beside an 8-bit model: the stock head's bytes, the draft rows at the head's width
        let head = weights(
            &eight,
            1,
            Mode::Stored,
            Head {
                mtp: true,
                ..Head::default()
            },
        )
        .unwrap();
        assert_eq!(33559877504 + 751635200, head.total(1));
    }

    /// Mirrors `plan.zig:222` test "device bytes: the bf16 vectors widened, the draft rows of the head on rank 0".
    #[test]
    fn device_bytes_widen_vectors_and_add_draft_rows() {
        let c = lightning();
        let stored = weights(
            &c,
            1,
            Mode::Stored,
            Head {
                mtp: true,
                ..Head::default()
            },
        )
        .unwrap();
        let draft_head = Head {
            mtp: true,
            drafts: 49152,
            ..Head::default()
        };
        let device = weights(&c, 1, Mode::Device, draft_head).unwrap();
        // 52 block norms, norm_f, 23 Mamba layers' vectors, 24 routers and the head's 5 norms, each 2 bytes more a value
        let widened = 2
            * (53 * 2688
                + 23 * (6144 * 4 + 6144 + 3 * 64 + 4096)
                + 24 * 128 * 2688
                + 5 * 2688);
        assert_eq!(
            stored.total(1) + widened + 49152 * (1344 + 168) + 49152 * 4,
            device.total(1)
        );
        let two = weights(&c, 2, Mode::Device, draft_head).unwrap();
        assert!(two.device(0) > two.device(1));
        assert_eq!(two.device(0) - two.device(1), two.shared + two.head);
    }

    /// Mirrors `plan.zig:236` test "a token's keys and values, a stream's Mamba state, and the window a V620 leaves".
    #[test]
    fn token_stream_and_window_bytes() {
        let c = lightning();
        // 6 attention layers and the MTP head's, 2 kv heads of 128, 16-bit; a rank's head keeps every kv head
        assert_eq!(7 * 2 * 2 * 128 * 2, token_bytes(&c, 1, 2, true).unwrap());
        // past two ranks one kv head a layer is shared: 6 layers' one head, plus the MTP head's two
        assert_eq!(
            (6 + 2) * 2 * 128 * 2,
            token_bytes(&c, 2, 2, true).unwrap()
        );
        assert_eq!(
            (6 + 2) * 2 * 128 * 2,
            token_bytes(&c, 4, 2, true).unwrap()
        );
        assert_eq!(6 * 2 * 128 * 2, token_bytes(&c, 2, 2, false).unwrap());
        // 23 Mamba layers: 3 conv rows of 6144 channels (16-bit), 64 heads of 64 x 128 fp32
        assert_eq!(
            23 * (3 * 6144 * 2 + 64 * 64 * 128 * 4),
            stream_bytes(&c, 1, 2).unwrap()
        );
        assert_eq!(
            stream_bytes(&c, 1, 2).unwrap(),
            2 * stream_bytes(&c, 2, 2).unwrap()
        );
        let gib: u64 = 1 << 30;
        let w = weights(
            &c,
            1,
            Mode::Device,
            Head {
                mtp: true,
                drafts: 49152,
                ..Head::default()
            },
        )
        .unwrap()
        .device(0);
        let most = window(
            30 * gib,
            w,
            2 * gib,
            token_bytes(&c, 1, 2, true).unwrap(),
            stream_bytes(&c, 1, 2).unwrap(),
        );
        assert!(most >= 262144);
        assert_eq!(0, window(16 * gib, w, 2 * gib, 7168, 1 << 20));
    }

    /// The bytes a safetensors header gives its one tensor: the end of its
    /// `data_offsets` (upstream `plan.zig:267` headerBytes).
    fn header_bytes(image: &[u8]) -> u64 {
        let len = u64::from_le_bytes(image[..8].try_into().unwrap()) as usize;
        let doc: serde_json::Value = serde_json::from_slice(&image[8..8 + len]).unwrap();
        let offsets = doc["backbone.embeddings.weight"]["data_offsets"]
            .as_array()
            .unwrap();
        let end = offsets[1].as_u64().unwrap();
        let start = offsets[0].as_u64().unwrap();
        end - start
    }

    /// Mirrors `plan.zig:271` test "the plan counts a bf16 token table at the bytes its header gives, in both modes and on every rank".
    #[test]
    fn plan_counts_bf16_token_table_from_header() {
        use tensorfold_core::checkpoint_fixture::{self, Entry};
        let mut c = lightning();
        c.vocab = 1032;
        let table = vec![0x3fu8; c.vocab * c.hidden * 2];
        let image = checkpoint_fixture::image(&[Entry {
            name: "backbone.embeddings.weight",
            dtype: "BF16",
            shape: &[c.vocab, c.hidden],
            bytes: &table,
        }]);
        let stored = header_bytes(&image);
        assert_eq!(1032 * 2688 * 2, stored);
        let mut bf = c.clone();
        bf.embed_bf16 = true;
        assert_eq!(stored, embed_bytes(&bf));
        assert_eq!(affine(Width::default(), 1032, 2688), embed_bytes(&c));
        for mode in [Mode::Stored, Mode::Device] {
            for world in [1u32, 2] {
                let with = weights(&bf, world, mode, Head::default()).unwrap();
                let without = weights(&c, world, mode, Head::default()).unwrap();
                assert_eq!(
                    stored - affine(Width::default(), 1032, 2688),
                    with.device(1 % world) - without.device(1 % world)
                );
                assert_eq!(
                    with.total(world) - without.total(world),
                    u64::from(world) * (stored - affine(Width::default(), 1032, 2688))
                );
            }
        }
    }
}
