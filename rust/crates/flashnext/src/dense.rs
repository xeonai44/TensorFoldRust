//! Flash Next's dense lane projections on core/lane_projection: the recorded sums, so rows keep their bits.
//!
//! Port of `zig/src/families/flashnext/dense.zig` — the adapters over the
//! port's `core::lane_projection` (the same kernel text and packing, ADR-005's
//! runtime registry standing for upstream's per-family compile).

#![cfg(target_os = "macos")]

use tensorfold_metal::{Encoder, Pipeline};

use crate::replay::{Buf, Lane, Run};
use tensorfold_core::lane_projection as core;
use tensorfold_core::wyhash::Wyhash;

/// A projection's layout: n by k in sk K slices, its tiles and input-group
/// cut, and groups read ahead (upstream dense.zig:9  Layout).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub n: usize,
    pub k: usize,
    pub sk: usize,
    pub ranges: &'static [(usize, usize)],
    pub groups: Option<(usize, usize)>,
    pub pf: usize,
}

pub const KERNEL_NAME: &str = "tf_lane";

/// The core layout Flash Next's recorded bits ride (upstream dense.zig:14
/// coreLayout).
pub fn core_layout(l: Layout) -> core::Layout<'static> {
    core::Layout {
        n: l.n,
        k: l.k,
        sk: l.sk,
        pf: l.pf,
        format: core::Format { bits: 6, group: 32 },
        ranges: l.ranges,
        groups: l.groups,
        output: if l.groups.is_some() { core::Output::F32 } else { core::Output::Bf16 },
        ..Default::default()
    }
}

/// The layout's pipeline, compiled once per key (upstream dense.zig:19
/// pipeline; the cache rides the Run's RefCells, so a shared Run suffices).
pub fn pipeline(r: &Run, l: Layout) -> Result<Pipeline, crate::replay::Error> {
    let layout = core_layout(l);
    layout.validate().map_err(|_| crate::replay::Error::LanePatch)?;
    let mut h = Wyhash::init(0x1a9e);
    for v in [l.n, l.k, l.sk, l.pf] {
        h.update(&v.to_le_bytes());
    }
    for c in l.ranges {
        h.update(&c.0.to_le_bytes());
        h.update(&c.1.to_le_bytes());
    }
    if let Some(g) = l.groups {
        h.update(&g.0.to_le_bytes());
        h.update(&g.1.to_le_bytes());
    }
    let key = h.final_();
    if let Some(p) = r.lane_pipes.borrow().get(&key) {
        return Ok(p.clone());
    }
    let projection =
        core::Projection::init(r.device(), &layout).map_err(|_| crate::replay::Error::LanePatch)?;
    r.lane_pipes
        .borrow_mut()
        .insert(key, projection.pipe().clone());
    Ok(projection.pipe().clone())
}

/// The core source with Flash Next's existing tiled code words, bf16
/// scale/bias pairs and recorded schedule (upstream dense.zig:35  source).
pub fn source(l: Layout) -> Result<String, crate::replay::Error> {
    core::source(&core_layout(l)).map_err(|_| crate::replay::Error::LanePatch)
}

/// The tiles a layout runs (upstream dense.zig:41  tiles).
pub fn tiles(l: Layout) -> usize {
    if l.ranges.is_empty() {
        return l.n / 32;
    }
    l.ranges.iter().map(|c| c.1).sum()
}

/// The recorded lane kernel's shape for `role`: its source's N, K and SK
/// (upstream dense.zig:47  recorded).
pub fn recorded(r: &Run, role: &str) -> Result<(usize, usize, usize), crate::replay::Error> {
    let s = r
        .roles
        .get(&format!("{role}|1"))
        .ok_or_else(|| crate::replay::Error::NoSite(format!("{role}|1")))?;
    if let Some(v) = r.lane_shape.borrow().get(&s.v.name) {
        return Ok((v[0], v[1], v[2]));
    }
    let text = &s.v.text;
    let mut v = [0usize; 3];
    for (i, name) in
        ["constexpr int N = ", "constexpr int K = ", "constexpr int SK = "].iter().enumerate()
    {
        let at = text.find(name).ok_or(crate::replay::Error::LanePatch)? + name.len();
        let end = at + text[at..].find(';').ok_or(crate::replay::Error::LanePatch)?;
        v[i] = text[at..end].parse().map_err(|_| crate::replay::Error::LanePatch)?;
    }
    r.lane_shape.borrow_mut().insert(s.v.name.clone(), v);
    Ok((v[0], v[1], v[2]))
}

/// y = x W over the layout's tiles, for the rows `mdims` holds (upstream
/// dense.zig:66  project).
pub fn project(
    r: &Run,
    enc: &Encoder<'_>,
    l: Layout,
    x: &Buf,
    w: &Lane,
    mdims: &Buf,
    y: &Buf,
) -> Result<(), crate::replay::Error> {
    let pipe = pipeline(r, l)?;
    enc.set_pipeline(&pipe);
    for (j, b) in [x, &w.wq, &w.sbt, mdims, y].iter().enumerate() {
        enc.set_buffer(&b.b, b.off, j);
    }
    enc.dispatch(((tiles(l) * 32 * l.sk) as u64, 1, 1), ((32 * l.sk) as u64, 1, 1));
    if !r.serial {
        enc.barrier();
    }
    Ok(())
}

/// A target lane projection on the core kernel at the recorded kernel's
/// shape and K slices (upstream dense.zig:78  lane).
pub fn lane(
    r: &Run,
    enc: &Encoder<'_>,
    role: &str,
    x: &Buf,
    w: &Lane,
    mdims: &Buf,
    y: &Buf,
) -> Result<(), crate::replay::Error> {
    if r.skip & Run::class(role) != 0 {
        return Ok(());
    }
    let (n, k, sk) = recorded(r, role)?;
    project(
        r,
        enc,
        Layout { n, k, sk, ranges: &[], groups: None, pf: r.lane_pf },
        x,
        w,
        mdims,
        y,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flash Next adapters preserve the core format, cuts and tile map
    /// (upstream's test).
    #[test]
    fn the_adapters_preserve_the_core_format() {
        let l = Layout {
            n: 96,
            k: 224,
            sk: 4,
            pf: 2,
            ranges: &[(1, 1)],
            groups: Some((1, 3)),
        };
        let mapped = core_layout(l);
        mapped.validate().unwrap();
        assert_eq!(6, mapped.format.bits);
        assert_eq!(32, mapped.format.group);
        assert!(matches!(mapped.output, core::Output::F32));
        assert_eq!(l.ranges, mapped.ranges);
        assert_eq!(l.groups, mapped.groups);
        let adapted = source(l).unwrap();
        let direct = core::source(&mapped).unwrap();
        assert_eq!(direct, adapted);
        assert_eq!(1, tiles(l));
        let full = core_layout(Layout { n: 64, k: 224, sk: 2, pf: 1, ranges: &[], groups: None });
        assert!(matches!(full.output, core::Output::Bf16));
    }
}
