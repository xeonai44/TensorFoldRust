//! A rank's EXL3 bytes read into host images the device buffers copy as is:
//! group parts and ragged routed experts.
//!
//! Port of `zig/src/families/deepseek_v41/stage.zig` (126 lines) and its
//! host test. Owned `Vec<u8>` images replace the zig allocator arguments.

use crate::pack::{Error as PackError, Pack};
use crate::plan::{ExpertsPlan, GroupPlan};

/// The staged-image refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    BadSpan,
    HeaderOnlyPack,
    ShortRead,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::MissingTensor => "MissingTensor",
            Error::BadSpan => "BadSpan",
            Error::HeaderOnlyPack => "HeaderOnlyPack",
            Error::ShortRead => "ShortRead",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<PackError> for Error {
    fn from(e: PackError) -> Self {
        match e {
            PackError::MissingTensor => Error::MissingTensor,
            PackError::BadSpan => Error::BadSpan,
            PackError::HeaderOnlyPack => Error::HeaderOnlyPack,
            PackError::ShortRead => Error::ShortRead,
            _ => Error::Io,
        }
    }
}

/// One group's part: trellis int16 [kt, nt, words], suh fp16 [K part], svh
/// fp16 [N part] (`stage.zig:9  pub const GroupImage`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupImage {
    pub trellis: Vec<u8>,
    pub suh: Vec<u8>,
    pub svh: Vec<u8>,
}

/// Upstream: `stage.zig:22  pub fn group`.
///
/// # Errors
/// [`Error::MissingTensor`], [`Error::BadSpan`], [`Error::HeaderOnlyPack`],
/// [`Error::ShortRead`] or [`Error::Io`] from the pack reads.
pub fn group(pack: &Pack, g: &GroupPlan) -> Result<GroupImage, Error> {
    let mut trellis = vec![0u8; g.part.trellis.bytes() as usize];
    pack.read(
        pack.need(&format!("{}.trellis", g.prefix))?,
        g.part.trellis,
        &mut trellis,
    )?;
    let mut suh = vec![0u8; g.part.suh.bytes() as usize];
    pack.read(
        pack.need(&format!("{}.suh", g.prefix))?,
        g.part.suh,
        &mut suh,
    )?;
    let mut svh = vec![0u8; g.part.svh.bytes() as usize];
    pack.read(
        pack.need(&format!("{}.svh", g.prefix))?,
        g.part.svh,
        &mut svh,
    )?;
    Ok(GroupImage { trellis, suh, svh })
}

/// A routed projection: experts' trellises back to back, suh [E, K part] and
/// svh [E, N part] stacked, K2 per expert
/// (`stage.zig:38  pub const ExpertsImage`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertsImage {
    pub trellis: Vec<u8>,
    pub suh: Vec<u8>,
    pub svh: Vec<u8>,
    /// the kernels' int32 K2 table
    pub k2: Vec<i32>,
    /// byte offset of each expert's trellis in `trellis`
    pub offsets: Vec<u64>,
}

/// Upstream: `stage.zig:54  pub fn experts`.
///
/// # Errors
/// As [`group`].
pub fn experts(pack: &Pack, x: &ExpertsPlan) -> Result<ExpertsImage, Error> {
    let n = x.layout.count();
    let kpart = 2 * u64::from(x.layout.k_tiles) * 16;
    let npart = 2 * u64::from(x.layout.n_tiles) * 16;
    let mut out = ExpertsImage {
        trellis: vec![0u8; x.layout.trellis_bytes() as usize],
        suh: vec![0u8; (n as u64 * kpart) as usize],
        svh: vec![0u8; (n as u64 * npart) as usize],
        k2: vec![0i32; n],
        offsets: vec![0u64; n],
    };
    for ((p, pre), e) in x.parts.iter().zip(x.prefixes.iter()).zip(0..n) {
        let at = x.layout.byte_offset(e);
        out.offsets[e] = at;
        out.k2[e] = p.group.k2() as i32;
        let tstart = at as usize;
        let tlen = p.trellis.bytes() as usize;
        pack.read(
            pack.need(&format!("{pre}.trellis"))?,
            p.trellis,
            &mut out.trellis[tstart..tstart + tlen],
        )?;
        let ss = (e as u64 * kpart) as usize;
        pack.read(
            pack.need(&format!("{pre}.suh"))?,
            p.suh,
            &mut out.suh[ss..ss + kpart as usize],
        )?;
        let vs = (e as u64 * npart) as usize;
        pack.read(
            pack.need(&format!("{pre}.svh"))?,
            p.svh,
            &mut out.svh[vs..vs + npart as usize],
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::names::ExpertProj;
    use crate::pack::{image, Pack, Spec};
    use crate::plan::{ExpertsPlan, GroupPlan};
    use tensorfold_core::exl3_layout::{Layout, Split};

    /// Mirrors `stage.zig:126  test "staged images: a column part's runs,
    /// ragged experts back to back, stacked scales"`.
    #[test]
    fn staged_images_a_column_parts_runs_ragged_experts_back_to_back_stacked_scales() {
        let tmp = std::env::temp_dir().join(format!(
            "tf-dsv41-stage-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        // three experts of a gate projection (K 32, N 256): expert 1 at 3
        // bits, the others at 2
        let words = [32usize, 48, 32];
        let mut names = Vec::new();
        for e in 0..3 {
            for suffix in ["trellis", "suh", "svh", "mul1"] {
                names.push(format!("layers.0.ffn.experts.{e}.w1.{suffix}"));
            }
        }
        let shapes = [
            [2usize, 16, words[0]],
            [2, 16, words[1]],
            [2, 16, words[2]],
        ];
        let mut specs = Vec::new();
        for (e, shape) in shapes.iter().enumerate() {
            let base = e * 4;
            specs.push(Spec {
                name: &names[base],
                dtype: "I16",
                shape,
                fill: 0,
            });
            specs.push(Spec {
                name: &names[base + 1],
                dtype: "F16",
                shape: &[32],
                fill: 0,
            });
            specs.push(Spec {
                name: &names[base + 2],
                dtype: "F16",
                shape: &[256],
                fill: 0,
            });
            specs.push(Spec {
                name: &names[base + 3],
                dtype: "I32",
                shape: &[],
                fill: 0,
            });
        }
        let mut file = image(&specs).unwrap();
        // every byte of expert e's tensors: trellis tile (kt, nt) = 64 e + 16
        // kt + nt; svh element j's low byte = j
        let hl = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let mut pos = 8 + hl;
        for (e, &word) in words.iter().enumerate() {
            let tile = 2 * word;
            for kt in 0..2 {
                for nt in 0..16 {
                    let at = pos + (kt * 16 + nt) * tile;
                    file[at..at + tile].fill((64 * e + 16 * kt + nt) as u8);
                }
            }
            pos += 2 * 16 * tile;
            file[pos..pos + 64].fill((200 + e) as u8);
            pos += 64;
            for j in 0..256 {
                file[pos + 2 * j] = j as u8;
            }
            pos += 512 + 4;
        }
        std::fs::write(tmp.join("x.safetensors"), &file).unwrap();
        let pack = Pack::open(&tmp).unwrap();
        let mut parts = Vec::new();
        let mut prefixes = Vec::new();
        for e in 0..3 {
            let pre = format!("layers.0.ffn.experts.{e}.w1");
            let g = pack.group(&pre).unwrap();
            parts.push(g.part(Split::Col, 1, 2).unwrap());
            prefixes.push(pre);
        }
        let layout = Layout::of(&parts).unwrap();
        let x = ExpertsPlan {
            proj: ExpertProj::W1,
            parts,
            prefixes,
            layout,
        };
        let img = experts(&pack, &x).unwrap();
        assert_eq!(&[4i32, 6, 4], &img.k2[..]);
        assert_eq!(
            &[0u64, 2 * 8 * 64, 2 * 8 * 64 + 2 * 8 * 96],
            &img.offsets[..]
        );
        // rank 1's N tiles are 8..15 of each K-tile row
        for (e, &word) in words.iter().enumerate() {
            let tile = 2 * word;
            for kt in 0..2 {
                for j in 0..8 {
                    assert_eq!(
                        (64 * e + 16 * kt + 8 + j) as u8,
                        img.trellis[(img.offsets[e] as usize) + (kt * 8 + j) * tile]
                    );
                }
            }
        }
        // suh whole (a column split keeps K), svh this rank's 128 columns
        assert_eq!(201, img.suh[64]);
        assert_eq!(128, img.svh[0]);
        assert_eq!(128, img.svh[256]);
        assert_eq!(3 * 256, img.svh.len());
        let prefix = "layers.0.ffn.experts.1.w1".to_owned();
        let full = pack.group(&prefix).unwrap();
        let gp = GroupPlan {
            proj: crate::names::Proj::WqA,
            prefix,
            split: Split::Row,
            full,
            part: full.part(Split::Whole, 0, 2).unwrap(),
            marker: None,
            slice: 0,
        };
        let gi = group(&pack, &gp).unwrap();
        assert_eq!(64 + 16 + 15, gi.trellis[(16 + 15) * 96]);
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
