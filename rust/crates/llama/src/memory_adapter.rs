//! Memory adapter host planning for pure-attention Llama (`num_rec == 0`):
//! the architecture spec, capacity rounding, prompt chunking, stage bytes and
//! the KV transpose between `RawState` and the private cache layout.
//!
//! Port of the host sizing/adapters of `zig/src/families/llama/memory_adapter.zig`
//! (263 lines). The Metal cache, upload/download blits and forward runs stay
//! device-bound gaps.

use crate::config::{self, Config};
use crate::state;

/// The family tag of the memory backend's architecture spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Llama,
}

impl Family {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Family::Llama => "llama",
        }
    }
}

/// The family's architecture spec as `living.memory.ArchSpec` reads it
/// (memory_adapter.zig:31 `archSpec`). The same fields in the same order as
/// the living record; `family` is the llama tag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArchSpec {
    pub family: Family,
    pub hidden: usize,
    pub num_layers: usize,
    pub layer_lex: usize,
    pub layer_sem: usize,
    pub num_attn: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    /// Pure-attention transformer -> ZERO recurrent overhead
    /// (memory_adapter.zig:44).
    pub num_rec: usize,
    pub rec_heads: usize,
    pub rec_rows: usize,
    pub rec_cols: usize,
    pub conv_elems: usize,
}

/// The adapter's architecture spec for `c` (memory_adapter.zig:31).
#[must_use]
pub fn arch_spec(c: &Config) -> ArchSpec {
    ArchSpec {
        family: Family::Llama,
        hidden: c.hidden,
        num_layers: c.layers,
        layer_lex: 1,
        layer_sem: (2 * c.layers) / 3,
        num_attn: c.layers,
        kv_heads: c.kv_heads,
        head_dim: config::HEAD_DIM,
        rotary_dim: config::HEAD_DIM, // full-head RoPE
        rope_theta: c.theta,
        num_rec: 0,
        rec_heads: 0,
        rec_rows: 0,
        rec_cols: 0,
        conv_elems: 0,
    }
}

/// Why a layout operation refused (port-added explicit shape checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LayoutMismatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LayoutMismatch")
    }
}

impl std::error::Error for Error {}

/// The private cache capacity for a state of `len` positions: `len + 16`
/// rounded up to a whole 64-position block (memory_adapter.zig:82,122,151
/// `alignForward(n + 16, 64)`).
#[must_use]
pub fn cache_capacity(len: usize) -> usize {
    len.saturating_add(16).div_ceil(64) * 64
}

/// The next forward chunk's rows: at most one prompt chunk
/// (memory_adapter.zig:93,134 `@min(st.prompt_rows, remaining)`).
#[must_use]
pub fn prompt_step(remaining: usize) -> usize {
    state::PROMPT_ROWS.min(remaining)
}

/// The prompt chunk rows, in order, for `n` positions
/// (memory_adapter.zig:91-106,132-138).
#[must_use]
pub fn prompt_chunks(n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < n {
        let step = prompt_step(n - pos);
        out.push(step);
        pos += step;
    }
    out
}

/// Bytes the staging buffer holds for `len` positions: both keys and values
/// of every layer, bf16 (memory_adapter.zig:185-186,227-228 `stage_bytes`).
#[must_use]
pub fn stage_bytes(c: &Config, len: usize) -> usize {
    let layer_elems = len.saturating_mul(c.kv_width());
    c.layers
        .saturating_mul(2)
        .saturating_mul(layer_elems)
        .saturating_mul(2)
}

/// The staging buffer's allocated bytes: at least 16
/// (memory_adapter.zig:187,229 `@max(stage_bytes, 16)`).
#[must_use]
pub fn stage_buffer_bytes(c: &Config, len: usize) -> usize {
    stage_bytes(c, len).max(16)
}

/// The stage byte offsets of `layer`'s keys and values: `(2*l)*bytes_each`
/// and `(2*l+1)*bytes_each` (memory_adapter.zig:209-211).
#[must_use]
pub fn upload_stage_offsets(c: &Config, layer: usize, len: usize) -> (usize, usize) {
    let bytes_each = len * c.kv_width() * 2;
    (2 * layer * bytes_each, (2 * layer + 1) * bytes_each)
}

/// The download stage byte offsets of `layer`'s keys and values
/// (memory_adapter.zig:238-240).
#[must_use]
pub fn download_stage_offsets(c: &Config, layer: usize, count: usize) -> (usize, usize) {
    upload_stage_offsets(c, layer, count)
}

/// Upload one layer's `src_k`/`src_v` (`[kv_heads, len, head_dim]`) into the
/// private cache layout `dst_k`/`dst_v` (`[len, kv_heads, head_dim]`), the
/// host side of `uploadRawToCache`'s staging loop (memory_adapter.zig:190-202).
///
/// # Errors
/// [`Error::LayoutMismatch`] when a slice's length does not match the shape.
pub fn upload_layer(
    src_k: &[u16],
    src_v: &[u16],
    dst_k: &mut [u16],
    dst_v: &mut [u16],
    len: usize,
    kv_heads: usize,
) -> Result<(), Error> {
    let hd = config::HEAD_DIM;
    let kv_w = kv_heads * hd;
    let total = len * kv_w;
    if src_k.len() != total
        || src_v.len() != total
        || dst_k.len() != total
        || dst_v.len() != total
    {
        return Err(Error::LayoutMismatch);
    }
    if len == 0 {
        return Ok(());
    }
    for t in 0..len {
        for h in 0..kv_heads {
            let s_off = (h * len + t) * hd;
            let d_off = t * kv_w + h * hd;
            dst_k[d_off..d_off + hd].copy_from_slice(&src_k[s_off..s_off + hd]);
            dst_v[d_off..d_off + hd].copy_from_slice(&src_v[s_off..s_off + hd]);
        }
    }
    Ok(())
}

/// Download one layer's KV positions `start .. start + count` from the
/// private cache layout `[count, kv_heads, head_dim]` into the `RawState`
/// layout `[kv_heads, count, head_dim]`, the host side of
/// `downloadCacheSliceToRaw`'s staging loop (memory_adapter.zig:250-262).
///
/// # Errors
/// [`Error::LayoutMismatch`] when a slice's length does not match the shape.
pub fn download_layer(
    src_k: &[u16],
    src_v: &[u16],
    dst_k: &mut [u16],
    dst_v: &mut [u16],
    count: usize,
    kv_heads: usize,
) -> Result<(), Error> {
    let hd = config::HEAD_DIM;
    let kv_w = kv_heads * hd;
    let total = count * kv_w;
    if src_k.len() != total
        || src_v.len() != total
        || dst_k.len() != total
        || dst_v.len() != total
    {
        return Err(Error::LayoutMismatch);
    }
    if count == 0 {
        return Ok(());
    }
    for t in 0..count {
        for h in 0..kv_heads {
            let s_off = t * kv_w + h * hd;
            let d_off = (h * count + t) * hd;
            dst_k[d_off..d_off + hd].copy_from_slice(&src_k[s_off..s_off + hd]);
            dst_v[d_off..d_off + hd].copy_from_slice(&src_v[s_off..s_off + hd]);
        }
    }
    Ok(())
}

/// The cache capacity `buildSnap` uses for `composed.len + suffix_ids.len`
/// (memory_adapter.zig:150-151).
#[must_use]
pub fn snapshot_capacity(composed_len: usize, suffix_len: usize) -> usize {
    cache_capacity(composed_len.saturating_add(suffix_len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    const CONFIG: &str = include_str!("../fixtures/config.json");

    /// Port-added: the architecture spec is pure-attention with full-head
    /// RoPE and no recurrent overhead, on Nanbeige4.3-33B's geometry
    /// (memory_adapter.zig:31).
    #[test]
    fn port_added_arch_spec_is_pure_attention_with_full_head_rope() {
        let c = config::parse(CONFIG.as_bytes()).unwrap();
        let s = arch_spec(&c);
        assert_eq!(s.family, Family::Llama);
        assert_eq!(s.family.as_str(), "llama");
        assert_eq!(s.hidden, 7168);
        assert_eq!(s.num_layers, 52);
        assert_eq!(s.layer_lex, 1);
        assert_eq!(s.layer_sem, 34);
        assert_eq!(s.num_attn, 52);
        assert_eq!(s.kv_heads, 8);
        assert_eq!(s.head_dim, 128);
        assert_eq!(s.rotary_dim, 128);
        assert_eq!(s.rope_theta, 120_000_000.0);
        assert_eq!(s.num_rec, 0);
        assert_eq!((s.rec_heads, s.rec_rows, s.rec_cols, s.conv_elems), (0, 0, 0, 0));
    }

    /// Port-added: capacity rounding, prompt chunking, stage bytes and the
    /// snapshot capacity follow the adapter's arithmetic
    /// (memory_adapter.zig:82,91,150,185).
    #[test]
    fn port_added_capacity_prompt_chunks_and_stage_bytes_follow_the_adapter() {
        let c = config::parse(CONFIG.as_bytes()).unwrap();
        assert_eq!(cache_capacity(0), 64);
        assert_eq!(cache_capacity(48), 64);
        assert_eq!(cache_capacity(49), 128);
        assert_eq!(cache_capacity(1000), 1024);
        assert_eq!(snapshot_capacity(1000, 24), 1088);
        assert_eq!(prompt_step(5000), 2048);
        assert_eq!(prompt_step(10), 10);
        assert_eq!(prompt_chunks(0), Vec::<usize>::new());
        assert_eq!(prompt_chunks(2048), vec![2048]);
        assert_eq!(prompt_chunks(4100), vec![2048, 2048, 4]);
        // 52 layers, keys and values, 10 positions, 8 kv heads x 128 dim, bf16
        let len = 10;
        assert_eq!(stage_bytes(&c, len), 52 * 2 * len * 1024 * 2);
        assert_eq!(stage_buffer_bytes(&c, 0), 16);
        assert_eq!(stage_buffer_bytes(&c, len), stage_bytes(&c, len));
        let (k, v) = upload_stage_offsets(&c, 3, len);
        let bytes_each = len * 1024 * 2;
        assert_eq!((k, v), (6 * bytes_each, 7 * bytes_each));
        assert_eq!(upload_stage_offsets(&c, 0, len), (0, bytes_each));
        assert_eq!(download_stage_offsets(&c, 3, len), (k, v));
    }

    /// Port-added: the upload transpose maps `[kv_heads, len, head_dim]` to
    /// `[len, kv_heads, head_dim]` and the download transpose maps back,
    /// preserving every element (memory_adapter.zig:190-202,250-262).
    #[test]
    fn port_added_kv_transposes_between_raw_state_and_cache_layouts_round_trip() {
        let len = 3usize;
        let heads = 2usize;
        let hd = config::HEAD_DIM;
        let total = len * heads * hd;
        let src_k: Vec<u16> = (0..total).map(|i| (i % 4096) as u16).collect();
        let src_v: Vec<u16> = (0..total).map(|i| (i % 4096) as u16 ^ 0x55).collect();
        let mut cache_k = vec![0u16; total];
        let mut cache_v = vec![0u16; total];
        upload_layer(&src_k, &src_v, &mut cache_k, &mut cache_v, len, heads).unwrap();
        // first position's head 1 comes from raw head 1's first position
        let raw = len * hd;
        let cache = hd;
        assert_eq!(cache_k[cache..cache + hd], src_k[raw..raw + hd]);
        assert_eq!(cache_v[cache..cache + hd], src_v[raw..raw + hd]);
        // raw head 0's last position lands at cache row 2's head 0
        let raw = 2 * hd;
        let cache = 2 * heads * hd;
        assert_eq!(cache_k[cache..cache + hd], src_k[raw..raw + hd]);

        let mut back_k = vec![0u16; total];
        let mut back_v = vec![0u16; total];
        download_layer(&cache_k, &cache_v, &mut back_k, &mut back_v, len, heads).unwrap();
        assert_eq!(back_k, src_k);
        assert_eq!(back_v, src_v);
        // zero positions leave both buffers untouched and refuse wrong shapes
        upload_layer(&src_k[..0], &src_v[..0], &mut [], &mut [], 0, heads).unwrap();
        assert_eq!(
            upload_layer(&src_k[..total - 1], &src_v, &mut cache_k, &mut cache_v, len, heads),
            Err(Error::LayoutMismatch)
        );
        assert_eq!(
            download_layer(&cache_k, &cache_v, &mut back_k[..total - 1], &mut back_v, len, heads),
            Err(Error::LayoutMismatch)
        );
    }
}
