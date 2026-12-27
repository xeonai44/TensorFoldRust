//! LightOnOCR's Pixtral vision tower on HIP: patch grids, scratch arena and
//! output ranges checked on the host before any device work.
//!
//! Host-planning subset of `zig/src/families/lighton_ocr/backend/hip/tower.zig`.
//! The HIP runtime, weight arena, kernel launcher and encode path stay
//! device-bound gaps.

use crate::config::Config;

/// The largest encoder grid side (`tower.zig:11  pub const max_grid`).
pub const MAX_GRID: u32 = 110;
/// The largest encoder patch grid (`tower.zig:12  pub const max_patches`).
pub const MAX_PATCHES: usize = (MAX_GRID * MAX_GRID) as usize;

/// Why a tower grid, scratch or output range was refused (`tower.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImageGrid,
    BadImagePatches,
    UnsupportedLightOnGeometry,
    RowShape,
    Aliasing,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ImageGrid => "ImageGrid",
            Error::BadImagePatches => "BadImagePatches",
            Error::UnsupportedLightOnGeometry => "UnsupportedLightOnGeometry",
            Error::RowShape => "RowShape",
            Error::Aliasing => "Aliasing",
        })
    }
}

impl std::error::Error for Error {}

fn geometry(c: &Config) -> Result<(), Error> {
    if c.vision.hidden != 1024
        || c.vision.heads != 16
        || c.vision.head_dim != 64
        || c.vision.intermediate != 4096
        || c.vision.layers != 24
        || c.vision.patch != 14
        || c.vision.side != 1540
        || c.hidden != 1024
        || c.merge != 2
    {
        return Err(Error::UnsupportedLightOnGeometry);
    }
    Ok(())
}

/// An image grid's patches and merged tokens (`tower.zig:14  pub const Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub tokens: usize,
    pub h: u32,
    pub w: u32,
}

impl Shape {
    /// Upstream: `tower.zig:20  pub fn init`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLightOnGeometry`], [`Error::ImageGrid`] or
    /// [`Error::BadImagePatches`].
    pub fn init(c: &Config, gh: u32, gw: u32, pixel_count: usize) -> Result<Shape, Error> {
        geometry(c)?;
        if gh == 0 || gw == 0 || gh > MAX_GRID || gw > MAX_GRID {
            return Err(Error::ImageGrid);
        }
        let rows = (gh * gw) as usize;
        let tokens = ((gh / 2) * (gw / 2)) as usize;
        if tokens == 0 || pixel_count != rows * c.patch_width() as usize {
            return Err(Error::BadImagePatches);
        }
        Ok(Shape {
            rows,
            tokens,
            h: gh,
            w: gw,
        })
    }
}

/// Q storage becomes channel-first unfold storage after the encoder has
/// finished every patch, including odd edges (`tower.zig:37  pub const Scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scratch {
    pub inv: usize,
    pub pixels: usize,
    pub x: usize,
    pub norm: usize,
    pub q: usize,
    pub key: usize,
    pub value: usize,
    pub qr: usize,
    pub kr: usize,
    pub vr: usize,
    pub attention: usize,
    pub branch: usize,
    pub gate: usize,
    pub up: usize,
    pub cosine: usize,
    pub sine: usize,
    pub bytes: usize,
}

fn take(at: &mut usize, bytes: usize) -> usize {
    let offset = (*at + 255) & !255usize;
    *at = (offset + bytes + 255) & !255usize;
    offset
}

impl Scratch {
    /// Upstream: `tower.zig:58  pub fn init`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLightOnGeometry`] or [`Error::BadImagePatches`].
    pub fn init(c: &Config, rows: usize) -> Result<Scratch, Error> {
        geometry(c)?;
        if rows == 0 || rows > MAX_PATCHES {
            return Err(Error::BadImagePatches);
        }
        let mut at: usize = 0;
        let row_bytes = rows * c.vision.hidden as usize * 2;
        let mid_bytes = rows * c.vision.intermediate as usize * 2;
        let table_bytes = rows * (c.vision.head_dim as usize / 2) * 2;
        let inv = take(&mut at, c.vision.head_dim as usize / 2 * 4);
        let pixels = take(&mut at, rows * c.patch_width() as usize * 2);
        let x = take(&mut at, row_bytes);
        let norm = take(&mut at, row_bytes);
        let q = take(&mut at, row_bytes);
        let key = take(&mut at, row_bytes);
        let value = take(&mut at, row_bytes);
        let qr = take(&mut at, row_bytes);
        let kr = take(&mut at, row_bytes);
        let vr = take(&mut at, row_bytes);
        let attention = take(&mut at, row_bytes);
        let branch = take(&mut at, row_bytes);
        let gate = take(&mut at, mid_bytes);
        let up = take(&mut at, mid_bytes);
        let cosine = take(&mut at, table_bytes);
        let sine = take(&mut at, table_bytes);
        Ok(Scratch {
            inv,
            pixels,
            x,
            norm,
            q,
            key,
            value,
            qr,
            kr,
            vr,
            attention,
            branch,
            gate,
            up,
            cosine,
            sine,
            bytes: at,
        })
    }
}

/// Bytes the largest served grid's scratch needs (`tower.zig:99  pub fn scratchBytes`).
///
/// # Errors
/// [`Error::UnsupportedLightOnGeometry`] when the config's vision geometry differs.
pub fn scratch_bytes(c: &Config) -> Result<usize, Error> {
    Ok(Scratch::init(c, MAX_PATCHES)?.bytes)
}

/// Refuses an output range overlapping the scratch or the weights, or whose
/// end overflows (`tower.zig:228  pub fn outputRange`).
///
/// # Errors
/// [`Error::RowShape`] for an unaligned or overflowing range,
/// [`Error::Aliasing`] for an overlap.
pub fn output_range(
    scratch: u64,
    scratch_len: usize,
    base: u64,
    weight_len: usize,
    out: u64,
    bytes: usize,
) -> Result<(), Error> {
    if out == 0 || out % 2 != 0 || bytes == 0 {
        return Err(Error::RowShape);
    }
    let Some(end) = out.checked_add(bytes as u64) else {
        return Err(Error::RowShape);
    };
    let Some(scratch_end) = scratch.checked_add(scratch_len as u64) else {
        return Err(Error::RowShape);
    };
    let Some(weight_end) = base.checked_add(weight_len as u64) else {
        return Err(Error::RowShape);
    };
    if (out < scratch_end && scratch < end) || (out < weight_end && base < end) {
        return Err(Error::Aliasing);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SAMPLE;

    fn cfg() -> Config {
        Config::parse(SAMPLE.as_bytes()).unwrap()
    }

    /// Mirrors `tower_test.zig:15` test "HIP LightOn tower retains odd encoder grids and merges only complete groups".
    #[test]
    fn lighton_hip_tower_retains_odd_grids_and_merges_complete_groups() {
        let c = cfg();
        let odd = Shape::init(&c, 55, 110, 55 * 110 * 588).unwrap();
        assert_eq!(6050, odd.rows);
        assert_eq!(1485, odd.tokens);
        let full = Shape::init(&c, 110, 110, 110 * 110 * 588).unwrap();
        assert_eq!(3025, full.tokens);
        assert_eq!(
            Err(Error::BadImagePatches),
            Shape::init(&c, 55, 110, 55 * 110 * 588 - 1)
        );
        assert_eq!(
            Err(Error::BadImagePatches),
            Shape::init(&c, 1, 110, 110 * 588)
        );
        assert_eq!(
            Err(Error::ImageGrid),
            Shape::init(&c, 111, 110, 111 * 110 * 588)
        );
    }

    /// Mirrors `tower_test.zig:28` test "HIP LightOn tower scratch holds every simultaneously live tensor at the largest served grid".
    #[test]
    fn lighton_hip_tower_scratch_holds_every_live_tensor() {
        let c = cfg();
        let capacity = scratch_bytes(&c).unwrap();
        for rows in [4usize, 9, 6050, MAX_PATCHES] {
            let p = Scratch::init(&c, rows).unwrap();
            let starts = [
                p.inv,
                p.pixels,
                p.x,
                p.norm,
                p.q,
                p.key,
                p.value,
                p.qr,
                p.kr,
                p.vr,
                p.attention,
                p.branch,
                p.gate,
                p.up,
                p.cosine,
                p.sine,
                p.bytes,
            ];
            let sizes = [
                128,
                rows * 588 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 1024 * 2,
                rows * 4096 * 2,
                rows * 4096 * 2,
                rows * 32 * 2,
                rows * 32 * 2,
            ];
            for offset in starts {
                assert_eq!(0, offset % 256);
            }
            for (i, bytes) in sizes.iter().enumerate() {
                assert!(starts[i] + bytes <= starts[i + 1]);
            }
            assert!(p.bytes <= capacity);
            assert!(rows / 4 * 4096 * 2 <= rows * 1024 * 2);
        }
        assert_eq!(Err(Error::BadImagePatches), Scratch::init(&c, 0));
        assert_eq!(
            Err(Error::BadImagePatches),
            Scratch::init(&c, MAX_PATCHES + 1)
        );
    }

    /// Mirrors `tower_test.zig:44` test "HIP LightOn tower refuses output overlap and address overflow before device work".
    #[test]
    fn lighton_hip_tower_refuses_output_overlap_and_overflow() {
        output_range(0x1000, 0x1000, 0x4000, 0x4000, 0x9000, 0x400).unwrap();
        assert_eq!(
            Err(Error::Aliasing),
            output_range(0x1000, 0x1000, 0x4000, 0x4000, 0x1ffe, 4)
        );
        assert_eq!(
            Err(Error::Aliasing),
            output_range(0x1000, 0x1000, 0x4000, 0x4000, 0x3ffe, 4)
        );
        assert_eq!(
            Err(Error::Aliasing),
            output_range(0x1000, 0x1000, 0x4000, 0x4000, 0x7ffe, 4)
        );
        assert_eq!(
            Err(Error::RowShape),
            output_range(0x1000, 0x1000, 0x4000, 0x4000, 0, 4)
        );
        assert_eq!(
            Err(Error::RowShape),
            output_range(0x1000, 0x1000, 0x4000, 0x4000, 0x9001, 4)
        );
        assert_eq!(
            Err(Error::RowShape),
            output_range(0x1000, 0x1000, 0x4000, 0x4000, u64::MAX - 1, 4)
        );
    }
}
