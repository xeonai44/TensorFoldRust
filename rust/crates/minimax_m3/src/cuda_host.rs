//! Host metadata of MiniMax-M3.1-Flash's CUDA runtime files: cache arithmetic,
//! DSpark's TP split/tap slots, the TP step header layout and the graph key.
//!
//! Pure host slices of `zig/src/families/minimax_m3`:
//! - `cuda_state.zig` (`:7`–`:25`, `:33`–`:36`, `:80` fields) — [`cuda_state`]
//! - `cuda_dspark.zig` (`:94`–`:104`, `:179`–`:185`) — [`cuda_dspark`]
//! - `cuda_follow.zig` (`:9`–`:32`) — [`cuda_follow`]
//! - `cuda_graphs.zig` (`:11`–`:19`) — [`cuda_graphs`]
//!
//! Device buffers, CUDA launches, NCCL broadcasts and graph capture need a
//! driver and stay unported. The mirrored walks at the bottom also hold the
//! `cuda_shard_decl_test.zig:43` declaration-equivalence walk: it compares
//! `cuda_shard::Share::of` with the already-ported cluster mesh declarations
//! (`tensorfold_cluster::mesh_shard`, `zig/src/fabric/mesh/shard.zig`).

/// Host slices of `cuda_state.zig`: this file is the CUDA rank's cache layout
/// (the Metal `state.zig` in `crate::state` is a different cache: it includes
/// index rings and a vocabulary row).
pub mod cuda_state {
    use crate::config::Config;

    /// Rows one stream's verify window takes at most.
    ///
    /// Upstream: `cuda_state.zig:7  pub const window_rows`.
    pub const WINDOW_ROWS: usize = 16;
    /// Rows a shared forward takes at most.
    ///
    /// Upstream: `cuda_state.zig:9  pub const batch_rows`.
    pub const BATCH_ROWS: usize = 32;
    /// Rows a prompt chunk takes at most.
    ///
    /// Upstream: `cuda_state.zig:11  pub const prompt_rows`.
    pub const PROMPT_ROWS: usize = 2048;
    /// Sub-allocations of one device allocation, aligned like the driver's own.
    ///
    /// Upstream: `cuda_state.zig:14  const Arena.take` (256-byte alignment).
    pub const ARENA_ALIGN: usize = 256;

    /// The names of a `Buffers`' fields that live in its arena, in allocation
    /// order.
    ///
    /// Upstream: `cuda_state.zig:80  const fields`.
    pub const BUFFER_FIELDS: [&str; 30] = [
        "ids", "resid", "x", "qkv", "q", "iq", "o", "gathered", "gu", "act", "sy", "logits32",
        "pick", "wts", "members", "items", "counts", "rank", "hist", "eact", "ey", "part",
        "scores", "sel", "bits", "fnormed", "logits", "top_v", "top_i", "taps",
    ];

    /// `std.mem.alignForward(usize, n, align)`.
    #[must_use]
    pub fn align_forward(n: usize, align: usize) -> usize {
        n.next_multiple_of(align)
    }

    /// Total bytes of an arena holding `sizes`, each rounded to 256 bytes, at
    /// least one 256-byte block.
    ///
    /// Upstream: `cuda_state.zig:28  fn arenaBytes`.
    #[must_use]
    pub fn arena_bytes(sizes: &[usize]) -> usize {
        let mut total = 0usize;
        for n in sizes {
            total += align_forward(*n, ARENA_ALIGN);
        }
        total.max(ARENA_ALIGN)
    }

    /// Slots of a layer's caches for `capacity` positions: whole index blocks.
    ///
    /// Upstream: `cuda_state.zig:47  pub fn slots`.
    #[must_use]
    pub fn slots(c: &Config, capacity: usize) -> usize {
        align_forward(capacity, c.block as usize)
    }

    /// Bytes one position takes in one layer on this rank: its key and value
    /// heads and the shared index key, bf16.
    ///
    /// Upstream: `cuda_state.zig:52  pub fn rowBytes`.
    #[must_use]
    pub fn row_bytes(c: &Config, kv_heads: usize) -> usize {
        (2 * kv_heads * c.head_dim as usize + c.index_dim as usize) * 2
    }

    /// Bytes a stream of `capacity` positions holds on this rank.
    ///
    /// Upstream: `cuda_state.zig:57  pub fn cacheBytes`.
    #[must_use]
    pub fn cache_bytes(c: &Config, kv_heads: usize, capacity: usize) -> usize {
        arena_bytes(&[c.layers as usize * slots(c, capacity) * row_bytes(c, kv_heads)])
    }
}

/// Host slices of `cuda_dspark.zig`: the DSpark drafter's TP input cut, tap
/// slots and draft-cache bytes.
pub mod cuda_dspark {
    use crate::weights::WeightError;

    /// The checkpoint's DSpark tensors sit under this prefix.
    ///
    /// Upstream: `cuda_dspark.zig:13  const prefix`.
    pub const PREFIX: &str = "language_model.model.dspark.";
    /// The five tapped target layers, in order.
    ///
    /// Upstream: `cuda_dspark.zig:180  tapAt` caller `Config.taps`.
    pub const TAPS: [u32; 5] = [3, 17, 31, 45, 59];
    /// A rank's (value, id) in the picks' gather, padded to 16-byte rows.
    ///
    /// Upstream: `cuda_dspark.zig:183  const pick_stride`.
    pub const PICK_STRIDE: usize = 16;
    /// Blocks a pass may hold (a decode window's rows).
    ///
    /// Upstream: `cuda_dspark.zig:185  const max_blocks`.
    pub const MAX_BLOCKS: usize = super::cuda_state::WINDOW_ROWS;
    /// One block's picks: up to 8 ranks' (value, id), then its walk i32[17],
    /// padded to 256 bytes for aligned gathers.
    ///
    /// Upstream: `cuda_dspark.zig:187  const pick_set`.
    pub const PICK_SET: usize = 256;

    /// `fc`'s input columns a rank takes: `5 * hidden` cut evenly, in whole
    /// 64-input groups (`qmmf.packBf16`'s k).
    ///
    /// Upstream: `cuda_dspark.zig:100  pub fn fcCut`.
    ///
    /// # Errors
    /// [`WeightError::UnexpectedMiniMaxTensor`] for a zero world, an uneven
    /// cut or a share off the 64-input groups.
    pub fn fc_cut(hidden: usize, world: usize) -> Result<usize, WeightError> {
        let taps_in = 5 * hidden;
        if world == 0 || taps_in % world != 0 || (taps_in / world) % 64 != 0 {
            return Err(WeightError::UnexpectedMiniMaxTensor);
        }
        Ok(taps_in / world)
    }

    /// Bytes of this rank's draft caches for `layers` draft layers.
    ///
    /// Upstream: `cuda_dspark.zig:94  Caches.bytes`.
    #[must_use]
    pub fn caches_bytes(layers: usize, kv_heads: usize, capacity: usize) -> usize {
        layers * capacity * kv_heads * 128 * 2 * 2
    }

    /// The target layers' tap slots: each tapped layer's index among the
    /// five, else -1.
    ///
    /// Upstream: `cuda_dspark.zig:179  pub fn tapAt` (the target `Config`'s
    /// `taps` field is passed explicitly as the host slice).
    pub fn tap_at(taps: &[u32], layers: usize, out: &mut [i32]) {
        for x in &mut out[..layers] {
            *x = -1;
        }
        for (i, t) in taps.iter().enumerate() {
            let t = *t as usize;
            if t < layers {
                out[t] = i as i32;
            }
        }
    }
}

/// Host slices of `cuda_follow.zig`: the 64-byte TP step header and its word
/// buffer.
pub mod cuda_follow {
    /// The step kind in the header.
    ///
    /// Upstream: `cuda_follow.zig:9  pub const Kind`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Kind {
        Begin = 1,
        Chunk,
        Verify,
        Shared,
        Keep,
        Release,
        Idle,
        End,
        Block,
        Save,
        Drop,
        Image,
        Redraw,
    }

    impl Kind {
        /// The wire value (`@backingInt(Kind)`).
        #[must_use]
        pub fn as_u32(self) -> u32 {
            self as u32
        }
    }

    /// One step as it crosses: 64 bytes, then `n` u32 ids.
    ///
    /// Upstream: `cuda_follow.zig:12  pub const Header`.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Header {
        pub kind: u32,
        pub n: u32,
        pub depth: u32,
        pub flags: u32,
        pub a: u64,
        pub seed: u64,
        pub temperature: f64,
        pub top_p: f64,
        pub min_p: f64,
        pub top_k: u32,
        pub slot: u32,
    }

    /// The header's 64-byte little-endian wire image in field order.
    ///
    /// Upstream: `cuda_follow.zig:12` `extern struct` layout (`:27` assert
    /// `@sizeOf(Header) == 64`); Rust writes the bytes explicitly instead of
    /// reinterpreting the struct.
    #[must_use]
    pub fn header_bytes(h: &Header) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&h.kind.to_le_bytes());
        out[4..8].copy_from_slice(&h.n.to_le_bytes());
        out[8..12].copy_from_slice(&h.depth.to_le_bytes());
        out[12..16].copy_from_slice(&h.flags.to_le_bytes());
        out[16..24].copy_from_slice(&h.a.to_le_bytes());
        out[24..32].copy_from_slice(&h.seed.to_le_bytes());
        out[32..40].copy_from_slice(&h.temperature.to_le_bytes());
        out[40..48].copy_from_slice(&h.top_p.to_le_bytes());
        out[48..56].copy_from_slice(&h.min_p.to_le_bytes());
        out[56..60].copy_from_slice(&h.top_k.to_le_bytes());
        out[60..64].copy_from_slice(&h.slot.to_le_bytes());
        out
    }

    /// Read a header from its 64-byte little-endian wire image.
    #[must_use]
    pub fn header_from_bytes(bytes: &[u8; 64]) -> Header {
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4"));
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8"));
        let f64_at = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().expect("8"));
        Header {
            kind: u32_at(0),
            n: u32_at(4),
            depth: u32_at(8),
            flags: u32_at(12),
            a: u64_at(16),
            seed: u64_at(24),
            temperature: f64_at(32),
            top_p: f64_at(40),
            min_p: f64_at(48),
            top_k: u32_at(56),
            slot: u32_at(60),
        }
    }

    /// `tf_mm3_put_words`' argument: a step's header (16 words) and up to
    /// `PUT_IDS` ids.
    ///
    /// Upstream: `cuda_follow.zig:30  pub const Words`.
    pub const WORD_COUNT: usize = 96;
    /// Ids one `Words` buffer carries beside the header.
    ///
    /// Upstream: `cuda_follow.zig:31  pub const put_ids`.
    pub const PUT_IDS: usize = WORD_COUNT - 16;

    /// Build the kernel's word buffer for `h` and `ids`, or `None` when the
    /// ids do not fit (upstream's `TooManyIds`).
    ///
    /// Upstream: `cuda_follow.zig:64  Link.send` (the `ids.len <= put_ids`
    /// kernel path).
    #[must_use]
    pub fn words_for(h: &Header, ids: &[u32]) -> Option<[u32; WORD_COUNT]> {
        if ids.len() > PUT_IDS {
            return None;
        }
        let mut w = [0u32; WORD_COUNT];
        let bytes = header_bytes(h);
        for i in 0..16 {
            w[i] = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4"));
        }
        for (i, id) in ids.iter().enumerate() {
            w[16 + i] = *id;
        }
        Some(w)
    }
}

/// Host slices of `cuda_graphs.zig`: the decode-verify graph key.
pub mod cuda_graphs {
    /// A window's launches, beside the arguments each refresh takes again:
    /// rows, sparse attention (index blocks), taps.
    ///
    /// Upstream: `cuda_graphs.zig:14  pub const Key`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Key {
        pub rows: u32,
        pub sparse: bool,
        pub taps: bool,
    }

    /// The graph key for a window with `rows` rows, `sparse` attention and
    /// `taps`.
    ///
    /// Upstream: `cuda_graphs.zig:22  pub fn keyOf` (its `Forward`/`Seg`
    /// arguments become the three host facts).
    #[must_use]
    pub fn key_of(rows: usize, sparse: bool, taps: bool) -> Key {
        Key {
            rows: rows as u32,
            sparse,
            taps,
        }
    }

    /// A window a graph may hold: one decode segment, no prompt chunk,
    /// images, layer hook or tail cut.
    ///
    /// Upstream: `cuda_graphs.zig:18  pub fn eligible` (its `Forward` fields
    /// become [`Window`]).
    #[must_use]
    pub fn eligible(w: &Window) -> bool {
        w.segments == 1 && !w.prefill && !w.images && !w.watch && !w.tail
    }

    /// The host facts `eligible` reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Window {
        pub segments: usize,
        pub prefill: bool,
        pub images: bool,
        pub watch: bool,
        pub tail: bool,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::cuda_shard::{self as ms, ShardError, Share, Span};

    /// Mirrors `cuda_state.zig:195  test "a position's bytes in a layer on a
    /// rank with two key heads, slots by whole blocks, the cache's bytes"`.
    /// The final `fields.len == Buffers field_names - 5` reflection assertion
    /// becomes a port-added length/order pin on `BUFFER_FIELDS` (Rust has no
    /// struct field reflection over the device buffer struct).
    #[test]
    fn a_positions_bytes_in_a_layer_on_a_rank_with_two_key_heads_slots_by_whole_blocks_the_caches_bytes()
     {
        let c = Config::default();
        assert_eq!((2 * 2 * 128 + 128) * 2, cuda_state::row_bytes(&c, 2));
        assert_eq!(256, cuda_state::slots(&c, 129));
        assert_eq!(60 * 128 * 1280, cuda_state::cache_bytes(&c, 2, 100));
        assert_eq!(30, cuda_state::BUFFER_FIELDS.len());
        assert_eq!("ids", cuda_state::BUFFER_FIELDS[0]);
        assert_eq!("taps", cuda_state::BUFFER_FIELDS[29]);
        assert_eq!(256, cuda_state::arena_bytes(&[]));
        assert_eq!(512, cuda_state::arena_bytes(&[1, 256]));
    }

    /// Mirrors `cuda_dspark.zig:326  test "fc cut: MiniMax-M3.1-Flash's 6144
    /// cuts at every admitted world; a cut off the 64-input group is refused"`.
    #[test]
    fn fc_cut_6144_cuts_at_every_admitted_world_and_a_cut_off_the_64_input_group_is_refused() {
        for world in [1usize, 2, 3, 4, 5, 6, 8] {
            assert_eq!(5 * 6144 / world, cuda_dspark::fc_cut(6144, world).unwrap());
        }
        assert_eq!(
            Err(crate::weights::WeightError::UnexpectedMiniMaxTensor),
            cuda_dspark::fc_cut(6144, 7)
        );
        assert_eq!(
            Err(crate::weights::WeightError::UnexpectedMiniMaxTensor),
            cuda_dspark::fc_cut(768, 8)
        );
    }

    /// Mirrors `cuda_dspark.zig:332  test "tap slots: the five tapped layers
    /// in order, -1 elsewhere"`.
    #[test]
    fn tap_slots_the_five_tapped_layers_in_order_minus_one_elsewhere() {
        let mut at = [0i32; 60];
        cuda_dspark::tap_at(&cuda_dspark::TAPS, 60, &mut at);
        assert_eq!(0, at[3]);
        assert_eq!(4, at[59]);
        assert_eq!(-1, at[4]);
        assert_eq!(
            5 * 32896 * 2 * 128 * 2 * 2,
            cuda_dspark::caches_bytes(5, 2, 32896)
        );
        const {
            assert!(8 * cuda_dspark::PICK_STRIDE + 17 * 4 <= cuda_dspark::PICK_SET);
        }
        assert_eq!(16, cuda_dspark::PICK_STRIDE);
        assert_eq!(16, cuda_dspark::MAX_BLOCKS);
        assert_eq!("language_model.model.dspark.", cuda_dspark::PREFIX);
    }

    /// Mirrors `cuda_follow.zig:328  test "a step's header is 64 bytes and
    /// keeps its fields"` (explicit little-endian byte image replaces
    /// `std.mem.asBytes`).
    #[test]
    fn a_steps_header_is_64_bytes_and_keeps_its_fields() {
        let h = cuda_follow::Header {
            kind: cuda_follow::Kind::Verify.as_u32(),
            n: 3,
            depth: 2,
            flags: 1,
            a: 7,
            seed: 1 << 62,
            temperature: 0.6,
            top_p: 0.95,
            min_p: 0.0,
            top_k: 20,
            slot: 0,
        };
        let bytes = cuda_follow::header_bytes(&h);
        assert_eq!(64, bytes.len());
        let back = cuda_follow::header_from_bytes(&bytes);
        assert_eq!(h, back);
        // Field offsets in the extern struct's 64-byte image.
        assert_eq!(&3u32.to_le_bytes(), &bytes[0..4]);
        assert_eq!(&7u64.to_le_bytes(), &bytes[16..24]);
        assert_eq!(&0u16.to_le_bytes(), &bytes[60..62]);
        // The kernel word path carries a header plus up to PUT_IDS ids.
        assert_eq!(80, cuda_follow::PUT_IDS);
        let ids: Vec<u32> = (0..cuda_follow::PUT_IDS as u32).collect();
        let w = cuda_follow::words_for(&h, &ids).unwrap();
        assert_eq!(96, w.len());
        assert_eq!(3, w[0]);
        assert_eq!(0, w[16]);
        assert_eq!(79, w[95]);
        assert!(cuda_follow::words_for(&h, &vec![0u32; 81]).is_none());
        for (k, kind) in [
            cuda_follow::Kind::Begin,
            cuda_follow::Kind::Chunk,
            cuda_follow::Kind::Verify,
            cuda_follow::Kind::Shared,
            cuda_follow::Kind::Keep,
            cuda_follow::Kind::Release,
            cuda_follow::Kind::Idle,
            cuda_follow::Kind::End,
            cuda_follow::Kind::Block,
            cuda_follow::Kind::Save,
            cuda_follow::Kind::Drop,
            cuda_follow::Kind::Image,
            cuda_follow::Kind::Redraw,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!((k + 1) as u32, kind.as_u32());
        }
    }

    /// Mirrors `cuda_graphs.zig:99  test "MiniMax graphs: the key separates
    /// rows, sparse attention and taps; the same launches share one"`.
    #[test]
    fn minimax_graphs_the_key_separates_rows_sparse_attention_and_taps_the_same_launches_share_one()
    {
        let keys = [
            cuda_graphs::Key {
                rows: 1,
                sparse: false,
                taps: false,
            },
            cuda_graphs::Key {
                rows: 4,
                sparse: false,
                taps: false,
            },
            cuda_graphs::Key {
                rows: 4,
                sparse: true,
                taps: false,
            },
            cuda_graphs::Key {
                rows: 4,
                sparse: true,
                taps: true,
            },
            cuda_graphs::Key {
                rows: 8,
                sparse: true,
                taps: true,
            },
        ];
        for (i, a) in keys.iter().enumerate() {
            for (j, b) in keys.iter().enumerate() {
                assert_eq!(i == j, a == b);
            }
        }
        assert_eq!(
            cuda_graphs::Key {
                rows: 4,
                sparse: true,
                taps: false
            },
            cuda_graphs::key_of(4, true, false)
        );
        let ok = cuda_graphs::Window {
            segments: 1,
            prefill: false,
            images: false,
            watch: false,
            tail: false,
        };
        assert!(cuda_graphs::eligible(&ok));
        assert!(!cuda_graphs::eligible(&cuda_graphs::Window {
            segments: 2,
            ..ok
        }));
        assert!(!cuda_graphs::eligible(&cuda_graphs::Window {
            prefill: true,
            ..ok
        }));
        assert!(!cuda_graphs::eligible(&cuda_graphs::Window {
            images: true,
            ..ok
        }));
        assert!(!cuda_graphs::eligible(&cuda_graphs::Window {
            watch: true,
            ..ok
        }));
        assert!(!cuda_graphs::eligible(&cuda_graphs::Window {
            tail: true,
            ..ok
        }));
    }

    fn group(rank: usize, world: usize) -> tensorfold_fabric::mesh::Group {
        tensorfold_fabric::mesh::tensor_group(rank as u32, world as u32)
    }

    /// MiniMax's cut declared (`worlds` to `shard.max_world` = 256): every
    /// rank refused once units are below world (`.any`).
    ///
    /// Mirrors `cuda_shard_decl_test.zig:10  fn span`.
    fn span(total: usize, per: usize, rank: usize, world: usize) -> Result<Span, ShardError> {
        let d = tensorfold_cluster::mesh_shard::Decl {
            kind: tensorfold_cluster::mesh_shard::Kind::Column,
            unit: per as u64,
            rule: tensorfold_cluster::mesh_shard::Rule::Canon,
            empty: tensorfold_cluster::mesh_shard::Empty::Any,
            ..tensorfold_cluster::mesh_shard::Decl::default()
        };
        match tensorfold_cluster::mesh_shard::range(d, total as u64, group(rank, world)) {
            Ok(r) => Ok(Span {
                lo: r.lo as usize,
                hi: r.hi as usize,
            }),
            Err(tensorfold_cluster::mesh_shard::Error::EmptyShare) => Err(ShardError::EmptyShare),
            Err(_) => Err(ShardError::BadSplit),
        }
    }

    /// The same `Share` declared through mesh shards.
    ///
    /// Mirrors `cuda_shard_decl_test.zig:22  fn declaredOf`.
    fn declared_of(c: &Config, rank: usize, world: usize) -> Result<Share, ShardError> {
        if world == 0 || rank >= world {
            return Err(ShardError::BadRank);
        }
        Ok(Share {
            rank,
            world,
            kv: span(c.kv_heads as usize, 1, rank, world)?,
            dense: span(c.dense_intermediate as usize, ms::UNIT, rank, world)?,
            moe: span(c.moe_intermediate as usize, ms::UNIT, rank, world)?,
            shared: span(c.shared_intermediate as usize, ms::UNIT, rank, world)?,
            vocab: span(c.vocab as usize, ms::UNIT, rank, world)?,
        })
    }

    /// Mirrors `cuda_shard_decl_test.zig:40  fn expectSame`.
    fn expect_same(c: &Config, rank: usize, world: usize) {
        let want = Share::of(c, rank, world);
        let got = declared_of(c, rank, world);
        match want {
            Ok(w) => {
                let g = got.expect("declared share");
                assert_eq!(w, g);
                let kv = tensorfold_cluster::mesh_shard::Range {
                    lo: g.kv.lo as u64,
                    hi: g.kv.hi as u64,
                };
                let q =
                    tensorfold_cluster::mesh_shard::derived(kv, c.heads as u64, c.kv_heads as u64);
                assert_eq!(
                    w.queries(c),
                    Span {
                        lo: q.lo as usize,
                        hi: q.hi as usize
                    }
                );
            }
            Err(e) => assert_eq!(Err(e), got),
        }
    }

    /// Mirrors `cuda_shard_decl_test.zig:43  test "the declared shares equal
    /// Share.of at every world to 16, its refusals and their order included"`.
    #[test]
    fn the_declared_shares_equal_share_of_at_every_world_to_16_its_refusals_and_their_order_included()
     {
        let mut configs: [Config; 6] = std::array::from_fn(|_| Config::default());
        configs[1].kv_heads = 2;
        configs[1].heads = 32;
        configs[2].dense_intermediate = 100;
        configs[3].kv_heads = 3;
        configs[3].heads = 48;
        configs[3].vocab = 1000;
        configs[4].heads = configs[4].kv_heads;
        configs[5].heads = 8 * configs[5].kv_heads;
        for c in &configs {
            for world in 1..17usize {
                for rank in 0..world {
                    expect_same(c, rank, world);
                }
            }
            expect_same(c, 0, 0);
            expect_same(c, 2, 2);
        }
    }
}
