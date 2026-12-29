//! Absolute key tiles and ancestor paths preserve a row's attention
//! independently of siblings and stream packing.
//!
//! Port of `zig/src/families/qwen27/attention_plan.zig` (216 lines) — the
//! metadata words, the tile/row maps, the ancestor paths, the physical
//! lookup, the workspace bytes, and the keep rows.

/// Why a plan or keep refused (upstream attention_plan.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TargetAttentionShape,
    AttentionStreams,
    AttentionCapacity,
    AttentionParents,
    AttentionRows,
    AttentionKeep,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::TargetAttentionShape => "the attention shape is not the target's",
            Error::AttentionStreams => "the stream count is outside 1..=8",
            Error::AttentionCapacity => "the window's rows pass the capacity",
            Error::AttentionParents => "the parents are malformed",
            Error::AttentionRows => "the rows pass the plan's own count",
            Error::AttentionKeep => "the keep path is malformed",
            Error::Overflow => "the byte count overflows",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

pub const MAX_STREAMS: usize = 128;
pub const MAX_ROWS: usize = 128;
pub const PATH_WIDTH: usize = 128;
pub const GLOBAL_WORDS: usize = 8;
pub const STREAM_WORDS: usize = 12;
pub const CHUNK: usize = 512;
/// A row's node words: its depth, its stream, its key chunk and the prefix
/// chunks its merge reads (attention_plan.zig:10).
pub const NODE_WORDS: usize = 4;
/// Keys a decode chunk scores below [`FINE_UNTIL`]: a lone row's keys spread
/// over threadgroups rather than 512 a group (attention_plan.zig:13-14).
pub const FINE_CHUNK: usize = 128;
pub const FINE_UNTIL: usize = 8192;
/// A row's key chunk by its own position alone (attention_plan.zig:17).
pub fn chunk_for(position: u32) -> u32 {
    if position < FINE_UNTIL as u32 {
        FINE_CHUNK as u32
    } else {
        CHUNK as u32
    }
}
pub const TILE: usize = 64;

/// One stream's attention window (upstream attention_plan.zig:11  Window).
pub struct Window<'a> {
    pub parents: &'a [i32],
    pub start: u32,
    pub capacity: u32,
}

/// The keep's gather row (upstream attention_plan.zig:13  KeepRow).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct KeepRow {
    pub stream: u32,
    pub source: u32,
    pub destination: u32,
    pub row: u32,
}

/// The attention geometry (upstream attention_plan.zig:14  Geometry; the
/// 27B target's shape pinned).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub rotary: u32,
    pub shared_prefix: bool,
    /// Chains of rows take the prefix kernel to their last key (a test turns
    /// this off to compare with the tail kernel) (attention_plan.zig:32).
    pub fuse_chain: bool,
    /// One chain of prompt rows may use the prompt kernel beyond a tree
    /// round's row bound (attention_plan.zig:34).
    pub solo_prompt: bool,
    /// SenseNova-Loop's single-chain 2,048-row prompt chunks when
    /// `shared_prefix` is false (attention_plan.zig:36).
    pub wide_prompt: bool,
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            rotary: 64,
            shared_prefix: true,
            fuse_chain: true,
            solo_prompt: false,
            wide_prompt: false,
        }
    }
}

impl Geometry {
    /// Read the target's attention geometry; the current kernel
    /// qualification still applies (attention_plan.zig:40 fromConfig).
    pub fn from_config(c: &crate::config::Config, shared_prefix: bool) -> Result<Geometry, Error> {
        let geometry = Geometry {
            heads: u32::try_from(c.heads).map_err(|_| Error::TargetAttentionShape)?,
            kv_heads: u32::try_from(c.kv_heads).map_err(|_| Error::TargetAttentionShape)?,
            dim: u32::try_from(c.head_dim).map_err(|_| Error::TargetAttentionShape)?,
            rotary: u32::try_from(c.rope_dims).map_err(|_| Error::TargetAttentionShape)?,
            shared_prefix,
            wide_prompt: c.looped,
            ..Geometry::default()
        };
        geometry.check()?;
        Ok(geometry)
    }

    /// The numeric shape comparison (attention_plan.zig:49 sameShape).
    pub fn same_shape(&self, other: Geometry) -> bool {
        self.heads == other.heads
            && self.kv_heads == other.kv_heads
            && self.dim == other.dim
            && self.rotary == other.rotary
    }

    pub fn check(&self) -> Result<(), Error> {
        // The GQA group is a shader constant: 6 (24/4, 12/2 on a rank), or on
        // one Mac 16 (32/2), 4 (16/4) or 8 (16/2) (attention_plan.zig:55 check).
        if self.dim != 256
            || self.rotary != 64
            || self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
        {
            return Err(Error::TargetAttentionShape);
        }
        let one_mac = (self.heads == 32 && self.kv_heads == 2)
            || (self.heads == 16 && self.kv_heads == 4)
            || (self.heads == 16 && self.kv_heads == 2);
        if self.heads / self.kv_heads != 6 && !one_mac {
            return Err(Error::TargetAttentionShape);
        }
        Ok(())
    }

    pub fn group(&self) -> u32 {
        self.heads / self.kv_heads
    }

    /// The prompt rows a round may take: a chain's up to the frame's, else the
    /// tree round's (attention_plan.zig:61 promptRows).
    pub fn prompt_rows(&self, requested: u32) -> u32 {
        let limit = if (self.shared_prefix && self.fuse_chain)
            || self.solo_prompt
            || (self.fuse_chain && self.wide_prompt)
        {
            crate::gpu_frame::MAX_ROWS as u32
        } else {
            MAX_ROWS as u32
        };
        requested.min(limit)
    }
}

/// A stream's share group (0: none) and the keys from 0 it holds in the
/// same memory as its group's others (attention_plan.zig:23 Share).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Share {
    pub group: u32,
    pub keys: u32,
}

/// The flattened attention plan (upstream attention_plan.zig:70  Plan).
pub struct Plan {
    pub geometry: Geometry,
    pub streams: u32,
    pub rows: u32,
    pub tiles: u32,
    pub prefix_chunks: u32,
    pub tail_chunks: u32,
    /// Every stream is a chain of rows: the prefix kernel reads each row's own
    /// keys itself, so no tail kernel runs (attention_plan.zig:79).
    pub fused: bool,
    /// the global words then MAX_STREAMS * STREAM_WORDS per stream
    pub meta: [i32; GLOBAL_WORDS + MAX_STREAMS * STREAM_WORDS],
    pub tile_stream: Vec<i32>,
    pub q_rows: Vec<i32>,
    /// (depth, stream) a row
    pub nodes: Vec<i32>,
    /// the ancestor's logical key per depth, PATH_WIDTH a row
    pub paths: Vec<i32>,
    pub positions: Vec<i32>,
    /// The tail's pairs (Q27_JOIN), three words a row: its mate, its joint
    /// chunks and its part (1 lead, 2 rider) (attention_plan.zig:87).
    pub mates: Vec<i32>,
    pub pairs: u32,
}

impl Plan {
    pub fn init(windows: &[Window<'_>], geometry: Geometry) -> Result<Plan, Error> {
        geometry.check()?;
        if windows.is_empty() || windows.len() > MAX_STREAMS {
            return Err(Error::AttentionStreams);
        }
        let mut meta = [0i32; GLOBAL_WORDS + MAX_STREAMS * STREAM_WORDS];
        let mut row_count: u32 = 0;
        let mut tile_count: u32 = 0;
        let mut ca_max: u32 = 0;
        let mut cb_max: u32 = 0;
        let mut chain = true;
        for w in windows {
            for (r, &p) in w.parents.iter().enumerate() {
                if r > 0 && p != r as i32 - 1 {
                    chain = false;
                }
            }
        }
        let fused = geometry.shared_prefix && geometry.fuse_chain && chain;
        let solo = (geometry.solo_prompt || (geometry.wide_prompt && geometry.fuse_chain))
            && windows.len() == 1
            && chain;
        let row_limit: usize = if fused || solo {
            crate::gpu_frame::MAX_ROWS
        } else {
            MAX_ROWS
        };
        for (st, w) in windows.iter().enumerate() {
            if w.parents.is_empty()
                || w.parents.len() > row_limit
                || w.start > w.capacity
                || w.start as u64 + w.parents.len() as u64 > w.capacity as u64
                || w.capacity as u64 > i32::MAX as u64 / geometry.dim as u64
            {
                return Err(Error::AttentionCapacity);
            }
            if w.parents[0] != -1 {
                return Err(Error::AttentionParents);
            }
            let mut depths = [0u32; crate::gpu_frame::MAX_ROWS];
            for (r, &p) in w.parents.iter().enumerate() {
                // the first row's parent must be -1; a later row's parent is
                // -1 (no parent) or a local index before it
                if p < -1 || (p >= 0 && p as usize >= r) {
                    return Err(Error::AttentionParents);
                }
                depths[r] = if p < 0 { 0 } else { depths[p as usize] + 1 };
            }
            let pt = if geometry.shared_prefix {
                w.start / TILE as u32 * TILE as u32
            } else {
                0
            };
            // a chain's prefix kernel runs to its last row's key, any other
            // round stops at the tile before its own keys
            let limit: u32 = if fused {
                w.start + w.parents.len() as u32
            } else {
                pt
            };
            // the stream's chunk counts are its rows' widest, each row's in
            // its own chunk
            let mut ca: u32 = 0;
            let mut cb: u32 = 0;
            for depth in &depths[..w.parents.len()] {
                let ck = chunk_for(w.start + depth);
                ca = ca.max(if fused {
                    (w.start + depth + ck) / ck
                } else {
                    pt.div_ceil(ck)
                });
                if !fused {
                    cb = cb.max((w.start + depth) / ck - pt / ck + 1);
                }
            }
            let count = (geometry.group() as usize * w.parents.len()).div_ceil(16) as u32;
            let at = GLOBAL_WORDS + st * STREAM_WORDS;
            meta[at] = pt as i32;
            meta[at + 1] = ca as i32;
            meta[at + 2] = w.parents.len() as i32;
            meta[at + 3] = tile_count as i32;
            meta[at + 4] = w.start as i32;
            meta[at + 5] = cb as i32;
            meta[at + 6] = row_count as i32;
            meta[at + 7] = (w.capacity * geometry.dim) as i32;
            meta[at + 8] = meta[at + 7];
            meta[at + 9] = limit as i32;
            // words 10 and 11 are spare: a row's chunk and the prefix chunks
            // it merges are its node words 2 and 3
            row_count = row_count
                .checked_add(w.parents.len() as u32)
                .ok_or(Error::Overflow)?;
            tile_count += count;
            ca_max = ca_max.max(ca);
            cb_max = cb_max.max(cb);
        }
        if row_count as usize > row_limit {
            return Err(Error::AttentionRows);
        }
        meta[0] = windows.len() as i32;
        meta[1] = ca_max as i32;
        meta[2] = tile_count as i32;
        meta[3] = cb_max as i32;
        meta[4] = row_count as i32;
        meta[5] = (tile_count * 16) as i32;
        meta[6] = ca_max as i32;
        let mut ts = vec![0i32; tile_count as usize];
        let mut qr = vec![0i32; tile_count as usize * 16];
        let mut nodes = vec![0i32; row_count as usize * NODE_WORDS];
        let mates = vec![0i32; row_count as usize * 3];
        let mut paths = vec![0i32; row_count as usize * PATH_WIDTH];
        let mut positions = vec![0i32; row_count as usize];
        for (st, w) in windows.iter().enumerate() {
            let at = GLOBAL_WORDS + st * STREAM_WORDS;
            let first = meta[at + 6] as usize;
            let first_tile = meta[at + 3] as usize;
            let count = (geometry.group() as usize * w.parents.len()).div_ceil(16);
            for i in 0..count {
                ts[first_tile + i] = st as i32;
            }
            for i in 0..count * 16 {
                qr[first_tile * 16 + i] = (first * geometry.group() as usize
                    + if i < w.parents.len() * geometry.group() as usize {
                        i
                    } else {
                        0
                    }) as i32;
            }
            let pt = meta[at] as u32;
            for (r, &parent) in w.parents.iter().enumerate() {
                let node = first + r;
                let depth: usize = if parent < 0 {
                    0
                } else {
                    nodes[(first + parent as usize) * NODE_WORDS] as usize + 1
                };
                let position: u32 = w.start + depth as u32;
                let ck = chunk_for(position);
                nodes[node * NODE_WORDS] = depth as i32;
                nodes[node * NODE_WORDS + 1] = st as i32;
                nodes[node * NODE_WORDS + 2] = ck as i32;
                // a chain's merge reads every chunk up to its own key,
                // another round's the whole ones before its tail
                nodes[node * NODE_WORDS + 3] = if fused {
                    ((position + ck) / ck) as i32
                } else {
                    (pt / ck) as i32
                };
                positions[node] = position as i32;
                if depth >= PATH_WIDTH {
                    continue; // prompt chains place rows by position
                }
                if parent >= 0 {
                    let src = (first + parent as usize) * PATH_WIDTH;
                    paths.copy_within(src..src + depth, node * PATH_WIDTH);
                }
                paths[node * PATH_WIDTH + depth] = r as i32;
            }
        }
        Ok(Plan {
            geometry,
            streams: windows.len() as u32,
            rows: row_count,
            tiles: tile_count,
            prefix_chunks: ca_max,
            tail_chunks: cb_max,
            fused,
            meta,
            tile_stream: ts,
            q_rows: qr,
            nodes,
            paths,
            positions,
            mates,
            pairs: 0,
        })
    }

    /// Pairs rows on keys they hold alike: a stream's rows below its window,
    /// a group's below its keys (none: empty) (attention_plan.zig:199 pair).
    pub fn pair(&mut self, share: &[Share]) {
        self.mates.fill(0);
        self.pairs = 0;
        // the tail's joint chunks: rows on one key chunk width, two 8-line
        // halves a tile, no prefix kernel's partials
        if self.geometry.shared_prefix
            || self.fused
            || self.geometry.group() > 8
            || (!share.is_empty() && share.len() != self.streams as usize)
        {
            return;
        }
        let mut spare: [Option<u32>; MAX_STREAMS] = [None; MAX_STREAMS];
        for st in 0..self.streams as usize {
            let at = GLOBAL_WORDS + st * STREAM_WORDS;
            let first = self.meta[at + 6] as u32;
            let rows = self.meta[at + 2] as u32;
            let start = self.meta[at + 4] as u32;
            let mut r: u32 = 0;
            while r + 1 < rows {
                self.join(first + r, first + r + 1, start);
                r += 2;
            }
            let group = if share.is_empty() { 0 } else { share[st].group };
            if r == rows || group == 0 || group >= MAX_STREAMS as u32 {
                continue;
            }
            match spare[group as usize] {
                Some(other) => {
                    let os = self.nodes[other as usize * NODE_WORDS + 1] as usize;
                    let keys = start
                        .min(share[st].keys)
                        .min(self.meta[GLOBAL_WORDS + os * STREAM_WORDS + 4] as u32)
                        .min(share[os].keys);
                    self.join(other, first + r, keys);
                    spare[group as usize] = None;
                }
                None => spare[group as usize] = Some(first + r),
            }
        }
    }

    /// Rows a and b share the tail's chunks wholly below `keys` when both read
    /// them at one width (attention_plan.zig:223 join).
    fn join(&mut self, a: u32, b: u32, keys: u32) {
        let ck = chunk_for(self.positions[a as usize] as u32);
        if ck != chunk_for(self.positions[b as usize] as u32) || keys / ck == 0 {
            return;
        }
        let chunks = (keys / ck) as i32;
        let a3 = a as usize * 3;
        let b3 = b as usize * 3;
        self.mates[a3..a3 + 3].copy_from_slice(&[b as i32, chunks, 1]);
        self.mates[b3..b3 + 3].copy_from_slice(&[a as i32, chunks, 2]);
        self.pairs += 1;
    }

    /// The logical key's physical row for this node's own ancestors; a key
    /// before the window's start is shared, a key past the row's position
    /// is not visible (upstream attention_plan.zig:131  physical).
    pub fn physical(&self, node: usize, logical: u32) -> Result<Option<u32>, Error> {
        if node >= self.rows as usize {
            return Err(Error::AttentionRows);
        }
        let stream = self.nodes[node * NODE_WORDS + 1] as usize;
        let start = self.meta[GLOBAL_WORDS + stream * STREAM_WORDS + 4] as u32;
        let depth = self.nodes[node * NODE_WORDS] as u32;
        if logical < start {
            return Ok(Some(logical));
        }
        if logical > start + depth {
            return Ok(None);
        }
        Ok(Some(
            start + self.paths[node * PATH_WIDTH + (logical - start) as usize] as u32,
        ))
    }

    /// The workspace bytes the kernels need (upstream attention_plan.zig:145
    /// workspaceBytes).
    pub fn workspace_bytes(&self) -> Result<usize, Error> {
        let rp = self.tiles as usize * 16;
        let hk = self.geometry.kv_heads as usize;
        let d = self.geometry.dim as usize;
        let a = hk
            .checked_mul(self.prefix_chunks as usize)
            .and_then(|h| h.checked_mul(rp))
            .ok_or(Error::Overflow)?;
        let b = hk
            .checked_mul(self.tail_chunks as usize)
            .and_then(|h| h.checked_mul(self.rows as usize * 16))
            .ok_or(Error::Overflow)?;
        let keys = hk
            .checked_mul(rp + self.rows as usize * 16)
            .and_then(|k| k.checked_mul(d))
            .and_then(|k| k.checked_mul(2))
            .ok_or(Error::Overflow)?;
        (a + b)
            .checked_mul((d + 2) * 4)
            .and_then(|w| w.checked_add(keys))
            .ok_or(Error::Overflow)
    }

    /// The keep's two-pass gather rows: (stream, source, destination, row)
    /// for each kept token, validated against the plan's own paths
    /// (upstream attention_plan.zig:158  keepRows).
    pub fn keep_rows(&self, kept: &[&[u32]]) -> Result<Vec<KeepRow>, Error> {
        if kept.len() != self.streams as usize {
            return Err(Error::AttentionStreams);
        }
        let mut count = 0usize;
        for (st, path) in kept.iter().enumerate() {
            let at = GLOBAL_WORDS + st * STREAM_WORDS;
            let first = self.meta[at + 6] as usize;
            let width = self.meta[at + 2] as usize;
            if path.len() > width {
                return Err(Error::AttentionKeep);
            }
            if !path.is_empty() {
                let last = path[path.len() - 1];
                if last as usize >= width
                    || self.nodes[(first + last as usize) * NODE_WORDS] as usize + 1 != path.len()
                {
                    return Err(Error::AttentionKeep);
                }
                for (depth, &r) in path.iter().enumerate() {
                    if r as usize >= width
                        || self.paths[(first + last as usize) * PATH_WIDTH + depth] != r as i32
                    {
                        return Err(Error::AttentionKeep);
                    }
                }
            }
            count += path.len();
        }
        let mut rows = Vec::with_capacity(count);
        for (st, path) in kept.iter().enumerate() {
            for (depth, &r) in path.iter().enumerate() {
                rows.push(KeepRow {
                    stream: st as u32,
                    source: r,
                    destination: depth as u32,
                    row: rows.len() as u32,
                });
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Siblings at one absolute position see only their own ancestors and
    /// committed keys (upstream's first test).
    #[test]
    fn the_siblings_see_their_own_ancestors() {
        let p = Plan::init(
            &[Window {
                parents: &[-1, 0, 0, 1, 2],
                start: 600,
                capacity: 1024,
            }],
            Geometry::default(),
        )
        .unwrap();
        assert_eq!(&[600i32, 601, 601, 602, 602], &p.positions[..]);
        assert_eq!(Some(602), p.physical(4, 601).unwrap());
        assert_eq!(Some(604), p.physical(4, 602).unwrap());
        assert_eq!(None, p.physical(4, 603).unwrap());
        assert_eq!(576, p.meta[8]);
        assert_eq!(
            ((576 + chunk_for(600) - 1) / chunk_for(600)) as i32,
            p.meta[9]
        );
        assert_eq!(1, p.meta[13]);
    }

    /// Absolute/tile/chunk boundaries retain prefix continuation without
    /// sibling padding (upstream's second test).
    #[test]
    fn the_boundaries_pin() {
        for start in [0u32, 63, 64, 511, 512, 600] {
            let p = Plan::init(
                &[Window {
                    parents: &[-1, 0],
                    start,
                    capacity: 2048,
                }],
                Geometry::default(),
            )
            .unwrap();
            assert_eq!(start / 64 * 64, p.meta[8] as u32);
            assert_eq!(start + 1, p.positions[1] as u32);
            assert!(p.workspace_bytes().unwrap() > 0);
        }
    }

    /// Mixed streams keep distinct physical windows and reject capacity and
    /// parent defects (upstream's third test).
    #[test]
    fn the_mixed_streams_pin() {
        let p = Plan::init(
            &[
                Window {
                    parents: &[-1, 0, 0],
                    start: 63,
                    capacity: 512,
                },
                Window {
                    parents: &[-1, 0],
                    start: 511,
                    capacity: 1024,
                },
            ],
            Geometry::default(),
        )
        .unwrap();
        assert_eq!(5, p.rows);
        assert_eq!(Some(512), p.physical(4, 512).unwrap());
        assert!(matches!(
            Plan::init(
                &[Window {
                    parents: &[-1, 2],
                    start: 0,
                    capacity: 8
                }],
                Geometry::default()
            ),
            Err(Error::AttentionParents)
        ));
        assert!(matches!(
            Plan::init(
                &[Window {
                    parents: &[-1, 0],
                    start: 7,
                    capacity: 8
                }],
                Geometry::default()
            ),
            Err(Error::AttentionCapacity)
        ));
    }

    /// Nonprefix keep uses two-pass gather rows rather than clobbering a
    /// later source (upstream's fourth test).
    #[test]
    fn the_nonprefix_keep_pins() {
        let p = Plan::init(
            &[Window {
                parents: &[-1, 0, 0, 1, 2],
                start: 600,
                capacity: 1024,
            }],
            Geometry::default(),
        )
        .unwrap();
        let rows = p.keep_rows(&[&[0, 2, 4]]).unwrap();
        assert_eq!(2, rows[1].source);
        assert_eq!(1, rows[1].destination);
        assert_eq!(2, rows[2].destination);
        assert!(matches!(
            p.keep_rows(&[&[0, 1, 4]]),
            Err(Error::AttentionKeep)
        ));
    }

    /// Canonical tail keeps the same causal and ancestor map across
    /// multiple key chunks (upstream's fifth test).
    #[test]
    fn the_canonical_tail_pins() {
        let windows = [Window {
            parents: &[-1, 0, 0, 2],
            start: 513,
            capacity: 1024,
        }];
        let ordinary = Plan::init(&windows, Geometry::default()).unwrap();
        let canonical = Plan::init(
            &windows,
            Geometry {
                shared_prefix: false,
                ..Geometry::default()
            },
        )
        .unwrap();
        let ck = chunk_for(513);
        assert_eq!(0, canonical.prefix_chunks);
        assert_eq!((513 + 2) / ck + 1, canonical.tail_chunks);
        assert_eq!(512u32.div_ceil(ck), ordinary.prefix_chunks);
        assert_eq!(ordinary.positions, canonical.positions);
        for row in 0..canonical.rows as usize {
            for key in 0..518u32 {
                assert_eq!(
                    ordinary.physical(row, key).unwrap(),
                    canonical.physical(row, key).unwrap()
                );
            }
        }
    }

    /// Two rows of one stream pair on their shared chunks when the tail runs
    /// them (upstream attention_plan.zig:199 pair).
    #[test]
    fn two_rows_pair_on_their_shared_chunks() {
        let windows = [Window {
            parents: &[-1, 0],
            start: 300,
            capacity: 1024,
        }];
        let mut p = Plan::init(
            &windows,
            Geometry {
                shared_prefix: false,
                ..Geometry::default()
            },
        )
        .unwrap();
        p.pair(&[]);
        assert_eq!(p.pairs, 1);
        assert_eq!(&p.mates[..3], &[1, 2, 1]);
        assert_eq!(&p.mates[3..6], &[0, 2, 2]);
        // a window too near the start has no whole chunk to share
        let mut p = Plan::init(
            &[Window {
                parents: &[-1, 0],
                start: 10,
                capacity: 1024,
            }],
            Geometry {
                shared_prefix: false,
                ..Geometry::default()
            },
        )
        .unwrap();
        p.pair(&[]);
        assert_eq!(p.pairs, 0);
    }
}
