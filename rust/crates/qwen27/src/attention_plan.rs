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

pub const MAX_STREAMS: usize = 8;
pub const MAX_ROWS: usize = 128;
pub const PATH_WIDTH: usize = 128;
pub const GLOBAL_WORDS: usize = 8;
pub const STREAM_WORDS: usize = 12;
pub const CHUNK: usize = 512;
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
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry { heads: 24, kv_heads: 4, dim: 256, rotary: 64, shared_prefix: true }
    }
}

impl Geometry {
    pub fn check(&self) -> Result<(), Error> {
        if self.heads != 24 || self.kv_heads != 4 || self.dim != 256 || self.rotary != 64 {
            return Err(Error::TargetAttentionShape);
        }
        Ok(())
    }

    pub fn group(&self) -> u32 {
        self.heads / self.kv_heads
    }
}

/// The flattened attention plan (upstream attention_plan.zig:21  Plan).
pub struct Plan {
    pub geometry: Geometry,
    pub streams: u32,
    pub rows: u32,
    pub tiles: u32,
    pub prefix_chunks: u32,
    pub tail_chunks: u32,
    /// the global words then MAX_STREAMS * STREAM_WORDS per stream
    pub meta: [i32; GLOBAL_WORDS + MAX_STREAMS * STREAM_WORDS],
    pub tile_stream: Vec<i32>,
    pub q_rows: Vec<i32>,
    /// (depth, stream) a row
    pub nodes: Vec<i32>,
    /// the ancestor's logical key per depth, PATH_WIDTH a row
    pub paths: Vec<i32>,
    pub positions: Vec<i32>,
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
        for (st, w) in windows.iter().enumerate() {
            if w.parents.is_empty()
                || w.parents.len() > MAX_ROWS
                || w.start > w.capacity
                || w.start as u64 + w.parents.len() as u64 > w.capacity as u64
                || w.capacity as u64 > i32::MAX as u64 / geometry.dim as u64
            {
                return Err(Error::AttentionCapacity);
            }
            if w.parents[0] != -1 {
                return Err(Error::AttentionParents);
            }
            let mut depths = [0u32; MAX_ROWS];
            let mut deepest: u32 = 0;
            for (r, &p) in w.parents.iter().enumerate() {
                // the first row's parent must be -1; a later row's parent is
                // -1 (no parent) or a local index before it
                if p < -1 || (p >= 0 && p as usize >= r) {
                    return Err(Error::AttentionParents);
                }
                depths[r] = if p < 0 { 0 } else { depths[p as usize] + 1 };
                deepest = deepest.max(depths[r]);
            }
            let pt = if geometry.shared_prefix { w.start / TILE as u32 * TILE as u32 } else { 0 };
            let ca = (pt as usize).div_ceil(CHUNK) as u32;
            let cb = ((w.start + deepest) as usize / CHUNK - pt as usize / CHUNK + 1) as u32;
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
            row_count = row_count.checked_add(w.parents.len() as u32).ok_or(Error::Overflow)?;
            tile_count += count;
            ca_max = ca_max.max(ca);
            cb_max = cb_max.max(cb);
        }
        if row_count as usize > MAX_ROWS {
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
        let mut nodes = vec![0i32; row_count as usize * 2];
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
            for (r, &parent) in w.parents.iter().enumerate() {
                let node = first + r;
                let depth: usize = if parent < 0 {
                    0
                } else {
                    nodes[(first + parent as usize) * 2] as usize + 1
                };
                nodes[node * 2] = depth as i32;
                nodes[node * 2 + 1] = st as i32;
                positions[node] = (w.start as usize + depth) as i32;
                if parent >= 0 {
                    let src = (first + parent as usize) * PATH_WIDTH;
                    let ancestor: Vec<i32> = paths[src..src + depth].to_vec();
                    paths[node * PATH_WIDTH..node * PATH_WIDTH + depth]
                        .copy_from_slice(&ancestor);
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
            meta,
            tile_stream: ts,
            q_rows: qr,
            nodes,
            paths,
            positions,
        })
    }

    /// The logical key's physical row for this node's own ancestors; a key
    /// before the window's start is shared, a key past the row's position
    /// is not visible (upstream attention_plan.zig:131  physical).
    pub fn physical(&self, node: usize, logical: u32) -> Result<Option<u32>, Error> {
        if node >= self.rows as usize {
            return Err(Error::AttentionRows);
        }
        let stream = self.nodes[node * 2 + 1] as usize;
        let start = self.meta[GLOBAL_WORDS + stream * STREAM_WORDS + 4] as u32;
        let depth = self.nodes[node * 2] as u32;
        if logical < start {
            return Ok(Some(logical));
        }
        if logical > start + depth {
            return Ok(None);
        }
        Ok(Some(start + self.paths[node * PATH_WIDTH + (logical - start) as usize] as u32))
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
                    || self.nodes[(first + last as usize) * 2] as usize + 1 != path.len()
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
            &[Window { parents: &[-1, 0, 0, 1, 2], start: 600, capacity: 1024 }],
            Geometry::default(),
        )
        .unwrap();
        assert_eq!(&[600i32, 601, 601, 602, 602], &p.positions[..]);
        assert_eq!(Some(602), p.physical(4, 601).unwrap());
        assert_eq!(Some(604), p.physical(4, 602).unwrap());
        assert_eq!(None, p.physical(4, 603).unwrap());
        assert_eq!(576, p.meta[8]);
        assert_eq!(2, p.meta[9]);
        assert_eq!(1, p.meta[13]);
    }

    /// Absolute/tile/chunk boundaries retain prefix continuation without
    /// sibling padding (upstream's second test).
    #[test]
    fn the_boundaries_pin() {
        for start in [0u32, 63, 64, 511, 512, 600] {
            let p = Plan::init(
                &[Window { parents: &[-1, 0], start, capacity: 2048 }],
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
                Window { parents: &[-1, 0, 0], start: 63, capacity: 512 },
                Window { parents: &[-1, 0], start: 511, capacity: 1024 },
            ],
            Geometry::default(),
        )
        .unwrap();
        assert_eq!(5, p.rows);
        assert_eq!(Some(512), p.physical(4, 512).unwrap());
        assert!(matches!(
            Plan::init(
                &[Window { parents: &[-1, 2], start: 0, capacity: 8 }],
                Geometry::default()
            ),
            Err(Error::AttentionParents)
        ));
        assert!(matches!(
            Plan::init(
                &[Window { parents: &[-1, 0], start: 7, capacity: 8 }],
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
            &[Window { parents: &[-1, 0, 0, 1, 2], start: 600, capacity: 1024 }],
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
        let windows = [Window { parents: &[-1, 0, 0, 2], start: 513, capacity: 1024 }];
        let ordinary = Plan::init(&windows, Geometry::default()).unwrap();
        let canonical = Plan::init(
            &windows,
            Geometry { shared_prefix: false, ..Geometry::default() },
        )
        .unwrap();
        assert_eq!(0, canonical.prefix_chunks);
        assert_eq!(2, canonical.tail_chunks);
        assert_eq!(1, ordinary.prefix_chunks);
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
}
