//! AOTriton 0.11.1's version-1 forward ABI, from upstream d34f3b6c, without
//! a libtorch or Python dependency.
//!
//! Port of `zig/src/hip/attention_aotriton.zig` (168 lines): the version-1
//! view and parameter layouts, shape/overflow/alias validation and the
//! token-major view helper. The dynamic library loading and launch stay with
//! the recorded device walks.

/// Why an AOTriton view or call cannot be taken.
///
/// Upstream: `attention_aotriton.zig:8  Error`'s `BadAttentionShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadAttentionShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bad attention shape")
    }
}

impl std::error::Error for Error {}

/// A rank-r view: data pointer, sizes, strides and AOTriton's dtype code.
///
/// Upstream: `attention_aotriton.zig:9  pub fn View`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View<const RANK: usize> {
    pub data: u64,
    pub sizes: [u64; RANK],
    pub strides: [u64; RANK],
    pub dtype: i32,
}

impl<const RANK: usize> Default for View<RANK> {
    fn default() -> View<RANK> {
        View {
            data: 0,
            sizes: [0; RANK],
            strides: [0; RANK],
            dtype: 0,
        }
    }
}

/// Upstream: `attention_aotriton.zig:17  pub const T4`.
pub type T4 = View<4>;
/// Upstream: `attention_aotriton.zig:18  pub const T2`.
pub type T2 = View<2>;
pub type T1 = View<1>;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct T0 {
    pub data: u64,
    pub dtype: i32,
}

/// Upstream: `attention_aotriton.zig:22  const Params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    pub q: T4,
    pub k: T4,
    pub v: T4,
    pub b: T4,
    pub a: T2,
    pub scale: f32,
    pub lse: T2,
    pub out: T4,
    pub cu_q: T1,
    pub cu_k: T1,
    pub max_q: i32,
    pub max_k: i32,
    pub dropout: f32,
    pub seed: T0,
    pub offset1: T0,
    pub offset2: u64,
    pub seed_out: T0,
    pub offset_out: T0,
    pub encoded: T4,
    pub counter: T0,
    pub causal: i8,
    pub varlen: i8,
    pub left: i32,
    pub right: i32,
}

fn overlap(a: u64, an: u64, b: u64, bn: u64) -> bool {
    let (Some(ae), Some(be)) = (a.checked_add(an), b.checked_add(bn)) else {
        return true;
    };
    a < be && b < ae
}

fn range(t: T4) -> Result<(u64, u64), Error> {
    if t.data == 0
        || t.data % 2 != 0
        || t.dtype != 3
        || t.sizes[0] != 1
        || t.sizes[1] == 0
        || t.sizes[1] > 64
        || t.sizes[2] == 0
        || t.sizes[2] > 131072
        || (t.sizes[3] != 64 && t.sizes[3] != 128)
        || t.strides[3] != 1
    {
        return Err(Error::BadAttentionShape);
    }
    let mut last: u64 = 0;
    for (dim, stride) in t.sizes.iter().zip(t.strides.iter()) {
        let offset = (dim - 1)
            .checked_mul(*stride)
            .ok_or(Error::BadAttentionShape)?;
        last = last.checked_add(offset).ok_or(Error::BadAttentionShape)?;
    }
    let count = last.checked_add(1).ok_or(Error::BadAttentionShape)?;
    let bytes = count
        .checked_mul(2)
        .ok_or(Error::BadAttentionShape)?;
    t.data
        .checked_add(bytes)
        .ok_or(Error::BadAttentionShape)?;
    Ok((t.data, bytes))
}

/// Upstream: `attention_aotriton.zig:127  fn validate`.
fn validate(q: T4, k: T4, v: T4, out: T4) -> Result<[(u64, u64); 4], Error> {
    let views = [q, k, v, out];
    let mut spans = [(0u64, 0u64); 4];
    for (t, r) in views.into_iter().zip(spans.iter_mut()) {
        *r = range(t)?;
    }
    if q.sizes != out.sizes
        || k.sizes != v.sizes
        || q.sizes[3] != k.sizes[3]
        || q.sizes[1] % k.sizes[1] != 0
        || q.sizes[2] > k.sizes[2]
    {
        return Err(Error::BadAttentionShape);
    }
    let token_major =
        out.strides[1] == out.sizes[3] && out.strides[2] >= out.sizes[1] * out.sizes[3];
    let head_major =
        out.strides[2] == out.sizes[3] && out.strides[1] >= out.sizes[2] * out.sizes[3];
    if !token_major && !head_major {
        return Err(Error::BadAttentionShape);
    }
    for s in &spans[..3] {
        if overlap(s.0, s.1, spans[3].0, spans[3].1) {
            return Err(Error::BadAttentionShape);
        }
    }
    Ok(spans)
}

/// Dense token-major head rows as a head-major view, without a physical
/// transpose.
///
/// Upstream: `attention_aotriton.zig:145  pub fn rows`.
pub fn rows(data: u64, heads: usize, tokens: usize, dim: usize) -> T4 {
    T4 {
        data,
        sizes: [1, heads as u64, tokens as u64, dim as u64],
        strides: [
            (tokens * heads * dim) as u64,
            dim as u64,
            (heads * dim) as u64,
            1,
        ],
        dtype: 3,
    }
}

/// The forward call's shape and scratch-alias checks before any GPU call.
///
/// Upstream: `attention_aotriton.zig:82  Library.forward` (its validation
/// prefix).
pub fn check_forward(
    q: T4,
    k: T4,
    v: T4,
    out: T4,
    lse: u64,
    counter: u64,
) -> Result<[(u64, u64); 4], Error> {
    let span = validate(q, k, v, out)?;
    if lse == 0 || counter == 0 || lse % 4 != 0 || counter % 4 != 0 {
        return Err(Error::BadAttentionShape);
    }
    let lse_size = q.sizes[1] * q.sizes[2] * 4;
    for region in span {
        if overlap(region.0, region.1, lse, lse_size)
            || overlap(region.0, region.1, counter, 4)
        {
            return Err(Error::BadAttentionShape);
        }
    }
    if overlap(lse, lse_size, counter, 4) {
        return Err(Error::BadAttentionShape);
    }
    Ok(span)
}

const _: () = assert!(std::mem::size_of::<T4>() == 80);
const _: () = assert!(std::mem::size_of::<Params>() == 768);
const _: () = assert!(std::mem::offset_of!(Params, scale) == 368);
const _: () = assert!(std::mem::offset_of!(Params, out) == 424);
const _: () = assert!(std::mem::offset_of!(Params, counter) == 736);
const _: () = assert!(std::mem::offset_of!(Params, left) == 756);

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors attention_aotriton.zig:150: pinned ABI sizes and public member
    /// offsets match the C++ header.
    #[test]
    fn hip_aotriton_pinned_abi_sizes_and_public_member_offsets_match_the_cpp_header() {
        assert_eq!(std::mem::size_of::<T4>(), 80);
        assert_eq!(std::mem::size_of::<Params>(), 768);
        assert_eq!(std::mem::offset_of!(Params, scale), 368);
        assert_eq!(std::mem::offset_of!(Params, out), 424);
        assert_eq!(std::mem::offset_of!(Params, counter), 736);
        assert_eq!(std::mem::offset_of!(Params, left), 756);
    }

    /// Mirrors attention_aotriton.zig:159: malformed views, overflow and
    /// output aliases are refused without runtime calls.
    #[test]
    fn hip_aotriton_malformed_views_overflow_and_output_aliases_are_refused_without_runtime_calls() {
        let q = rows(0x1000, 16, 4, 64);
        let k = rows(0x10000, 8, 4, 64);
        let v = rows(0x20000, 8, 4, 64);
        validate(q, k, v, rows(0x30000, 16, 4, 64)).expect("valid");
        assert_eq!(
            validate(q, k, v, q),
            Err(Error::BadAttentionShape)
        );
        let mut bad = q;
        bad.strides[2] = u64::MAX;
        assert_eq!(
            validate(bad, k, v, rows(0x30000, 16, 4, 64)),
            Err(Error::BadAttentionShape)
        );
    }

    /// Port-added: the forward prefix checks the LSE/counter alignment and
    /// aliasing the same way as the launch path.
    #[test]
    fn port_added_forward_prefix_checks_lse_and_counter_alignment_and_aliases() {
        let q = rows(0x1000, 16, 4, 64);
        let k = rows(0x10000, 8, 4, 64);
        let v = rows(0x20000, 8, 4, 64);
        let out = rows(0x30000, 16, 4, 64);
        assert!(check_forward(q, k, v, out, 0x40000, 0x50000).is_ok());
        assert_eq!(
            check_forward(q, k, v, out, 0x40002, 0x50000),
            Err(Error::BadAttentionShape)
        );
        assert_eq!(
            check_forward(q, k, v, out, 0x30000, 0x50000),
            Err(Error::BadAttentionShape)
        );
    }
}
