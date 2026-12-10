//! Core-packed Qwen4 unit bytes become immutable projection templates; only
//! row membership is chosen on the GPU.
//!
//! Port of `families/qwen4/exlr8_pack.zig` (91 lines).

use tensorfold_core::exlr8_experts::Proj;
use tensorfold_core::exlr8_job::Job;
use tensorfold_core::exlr8_pack::{Half, Pack};

use crate::exlr8_experts::Source;

pub const HIDDEN: usize = 2048;
pub const INTERMEDIATE: usize = 512;
pub const UNITS: usize = 4;
pub const TOP: usize = 8;
pub const WINDOW: usize = 16;

/// One expert's job record: the gate/up halves and down blocks with the scale
/// offsets (exlr8_pack.zig:12 Descriptor).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub gu: [Job; 2 * UNITS],
    pub down: [Job; HIDDEN / 128],
    pub suh: u32,
    pub sv: u32,
}

impl Default for Descriptor {
    fn default() -> Self {
        Descriptor {
            gu: [Job::default(); 2 * UNITS],
            down: [Job::default(); HIDDEN / 128],
            suh: 0,
            sv: 0,
        }
    }
}

impl Descriptor {
    /// The record's bytes in the kernels' ABI order, every word
    /// native-endian (the port's safe shape of upstream's
    /// `sliceAsBytes(descriptors)`).
    pub fn as_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(std::mem::size_of::<Descriptor>());
        for j in self.gu.iter().chain(&self.down) {
            for word in [
                j.k,
                j.blocks,
                j.base,
                j.in_scale,
                j.out_scale,
                j.out_sign,
                j.out_block,
                j.x_col,
                j.y_col,
                j.raw,
                j.members,
                j.count,
            ] {
                out.extend_from_slice(&word.to_ne_bytes());
            }
        }
        out.extend_from_slice(&self.suh.to_ne_bytes());
        out.extend_from_slice(&self.sv.to_ne_bytes());
        out
    }
}

/// The pack's refusals (its own over the dense and codebook sets).
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Qwen4Exlr8DownWidth,
    Qwen4Exlr8Rows,
    Qwen4Exlr8Expert,
    Dense(tensorfold_core::exlr8_dense::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Qwen4Exlr8DownWidth => f.write_str("Qwen4Exlr8DownWidth"),
            Error::Qwen4Exlr8Rows => f.write_str("Qwen4Exlr8Rows"),
            Error::Qwen4Exlr8Expert => f.write_str("Qwen4Exlr8Expert"),
            Error::Dense(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::exlr8_dense::Error> for Error {
    fn from(e: tensorfold_core::exlr8_dense::Error) -> Self {
        Error::Dense(e)
    }
}

impl From<tensorfold_core::exlr8_codebooks::Error> for Error {
    fn from(_: tensorfold_core::exlr8_codebooks::Error) -> Self {
        Error::Dense(tensorfold_core::exlr8_dense::Error::Widths)
    }
}

/// One layer's packed templates (exlr8_pack.zig:13 Layer).
pub struct Layer {
    pub pack: Pack,
    pub descriptors: Vec<Descriptor>,
    pub signs: u32,
}

impl Layer {
    /// The layer's templates from the source's halves and signs
    /// (exlr8_pack.zig:17 init).
    ///
    /// # Errors
    /// A dense pack refusal or a down width disagreement.
    pub fn init(s: &Source, layer: usize) -> Result<Layer, Error> {
        let mut out = Layer {
            pack: Pack::init(),
            descriptors: vec![Descriptor::default(); s.experts],
            signs: 0,
        };
        let signs = s.signs(layer);
        out.signs = out.pack.signs.len() as u32;
        out.pack.signs.extend_from_slice(signs.0);
        out.pack.signs.extend_from_slice(signs.1);
        for (e, d) in out.descriptors.iter_mut().enumerate() {
            let mut halves = [[Half::default(); UNITS]; 3];
            let mut tiles = [[0usize; UNITS]; 3];
            for (p, proj) in [Proj::Gate, Proj::Up, Proj::Down].into_iter().enumerate() {
                for u in 0..UNITS {
                    let h = s.half(layer, e, proj, u);
                    halves[p][u] = out.pack.half(&h)?;
                    tiles[p][u] =
                        tensorfold_core::exlr8_codebooks::Trellis::init(h.half_width, h.book)?
                            .tile_bytes();
                }
            }
            for p in 0..2 {
                for u in 0..UNITS {
                    let h = halves[p][u];
                    let base = out.pack.bases.len() as u32;
                    for b in 0..HIDDEN / 128 {
                        out.pack.bases.push(h.at + (b * 64 * tiles[p][u]) as u64);
                    }
                    d.gu[p * UNITS + u] = Job {
                        k: h.k,
                        blocks: (HIDDEN / 128) as u32,
                        base,
                        in_scale: h.block,
                        out_scale: h.chan,
                        y_col: (u * 128) as u32,
                        ..Job::default()
                    };
                }
            }
            d.suh = out.pack.halves.len() as u32;
            d.sv = halves[2][0].block;
            for h in halves[2] {
                let chan = out.pack.halves[h.chan as usize..][..128].to_vec();
                out.pack.halves.extend_from_slice(&chan);
            }
            for (block, down_job) in d.down.iter_mut().enumerate() {
                let base = out.pack.bases.len() as u32;
                for u in 0..UNITS {
                    let h = halves[2][u];
                    if h.k != halves[2][0].k {
                        return Err(Error::Qwen4Exlr8DownWidth);
                    }
                    out.pack
                        .bases
                        .push(h.at + (block * 64 * tiles[2][u]) as u64);
                }
                *down_job = Job {
                    k: halves[2][0].k,
                    blocks: UNITS as u32,
                    base,
                    raw: 1,
                    y_col: (block * 128) as u32,
                    ..Job::default()
                };
            }
        }
        Ok(out)
    }

    /// The bytes the pack holds (exlr8_pack.zig:61 bytes).
    pub fn bytes(&self) -> usize {
        self.pack.bytes.len()
            + self.pack.halves.len() * 2
            + self.pack.signs.len()
            + self.pack.bases.len() * 8
            + self.descriptors.len() * std::mem::size_of::<Descriptor>()
    }
}

/// The same member and descriptor selections as the small backend
/// job-building kernel (exlr8_pack.zig:66 jobs).
///
/// # Errors
/// [`Error::Qwen4Exlr8Rows`] for a bad shape, [`Error::Qwen4Exlr8Expert`] for
/// an id past the descriptors.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors upstream exlr8_pack.zig:66 jobs"
)]
pub fn jobs(
    descriptors: &[Descriptor],
    picks: &[i32],
    rows: usize,
    gu: &mut [Job],
    down: &mut [Job],
    members: &mut [u32],
    suh: &mut [u32],
    sv: &mut [u32],
) -> Result<(), Error> {
    let slots = rows * TOP;
    if rows == 0
        || rows > WINDOW
        || picks.len() != slots
        || gu.len() != slots * 2 * UNITS
        || down.len() != slots * (HIDDEN / 128)
        || members.len() != 2 * slots
        || suh.len() != slots
        || sv.len() != slots
    {
        return Err(Error::Qwen4Exlr8Rows);
    }
    for (slot, id) in picks.iter().enumerate() {
        if *id < 0 || *id as usize >= descriptors.len() {
            return Err(Error::Qwen4Exlr8Expert);
        }
        let d = descriptors[*id as usize];
        let row = slot / TOP;
        members[slot] = ((row << 16) | slot) as u32;
        members[slots + slot] = ((slot << 16) | slot) as u32;
        suh[slot] = d.suh;
        sv[slot] = d.sv;
        for (i, t) in d.gu.iter().enumerate() {
            let mut j = *t;
            j.members = slot as u32;
            j.count = 1;
            if i >= UNITS {
                j.y_col += (slots * INTERMEDIATE) as u32;
            }
            gu[slot * 2 * UNITS + i] = j;
        }
        for (i, t) in d.down.iter().enumerate() {
            let mut j = *t;
            j.members = (slots + slot) as u32;
            j.count = 1;
            down[slot * (HIDDEN / 128) + i] = j;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The descriptor's bytes are its words in order, the record's own size
    /// (exlr8_pack.zig:12).
    #[test]
    fn the_descriptor_writes_its_words() {
        let mut d = Descriptor {
            suh: 3,
            sv: 4,
            ..Descriptor::default()
        };
        d.gu[0].k = 5;
        d.gu[0].y_col = 6;
        d.down[1].base = 7;
        let bytes = d.as_bytes();
        assert_eq!(bytes.len(), std::mem::size_of::<Descriptor>());
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
            .collect();
        // the first job's first words, and the record's last two
        assert_eq!(words[0], 5);
        assert_eq!(words[8], 6);
        assert_eq!(words[(2 * UNITS + 1) * 12 + 2], 7);
        assert_eq!(&words[words.len() - 2..], &[3, 4]);
    }

    /// Each slot takes its picked expert's descriptor: the members name the
    /// row and slot, the scales its suh/sv, and the up half's jobs shift
    /// past the gate's columns (exlr8_pack.zig:66).
    #[test]
    fn the_jobs_follow_the_picks() {
        let mut a = Descriptor {
            suh: 7,
            sv: 9,
            ..Descriptor::default()
        };
        a.gu[0].k = 3;
        a.gu[UNITS].y_col = 5;
        a.down[0].k = 4;
        let b = Descriptor {
            suh: 11,
            sv: 13,
            ..Descriptor::default()
        };
        let descriptors = [a, b];
        // one row of eight slots, alternating the two experts
        let picks: Vec<i32> = (0..TOP as i32).map(|i| i % 2).collect();
        let slots = TOP;
        let mut gu = vec![Job::default(); slots * 2 * UNITS];
        let mut down = vec![Job::default(); slots * (HIDDEN / 128)];
        let mut members = vec![0u32; 2 * slots];
        let mut suh = vec![0u32; slots];
        let mut sv = vec![0u32; slots];
        jobs(
            &descriptors,
            &picks,
            1,
            &mut gu,
            &mut down,
            &mut members,
            &mut suh,
            &mut sv,
        )
        .unwrap();
        assert_eq!(suh, [7, 11, 7, 11, 7, 11, 7, 11]);
        assert_eq!(sv, [9, 13, 9, 13, 9, 13, 9, 13]);
        assert_eq!(members[0], 0);
        assert_eq!(members[1], 1);
        // the down members are the slots past the row's gu ones
        assert_eq!(members[slots], 0);
        assert_eq!(members[slots + 3], (3 << 16) | 3);
        // the gate's jobs are the first units, the up's shifted past them
        assert_eq!(gu[0].k, 3);
        assert_eq!(gu[0].members, 0);
        assert_eq!(gu[0].y_col, 0);
        assert_eq!(gu[UNITS].y_col, 5 + (slots * INTERMEDIATE) as u32);
        assert_eq!(down[0].k, 4);
        assert_eq!(down[0].members, slots as u32);
        // a bad shape and a bad expert refuse
        assert_eq!(
            jobs(
                &descriptors,
                &picks,
                0,
                &mut gu,
                &mut down,
                &mut members,
                &mut suh,
                &mut sv
            )
            .err(),
            Some(Error::Qwen4Exlr8Rows)
        );
        let mut bad = picks.clone();
        bad[0] = 2;
        assert_eq!(
            jobs(
                &descriptors,
                &bad,
                1,
                &mut gu,
                &mut down,
                &mut members,
                &mut suh,
                &mut sv
            )
            .err(),
            Some(Error::Qwen4Exlr8Expert)
        );
    }

    /// The layer's templates take the source's halves in order: the signs first,
    /// then each expert's gu and down descriptors over its packed tiles
    /// (exlr8_pack.zig:17).
    #[test]
    fn the_layer_templates_follow_the_source() {
        use crate::exlr8_experts::{Owner, Source, Unit};
        use tensorfold_core::exlr8_codebooks::Codebook;
        use tensorfold_core::exlr8_experts::Half;
        use tensorfold_core::exlr8_fixture::view;
        use tensorfold_core::exlr8_metadata::Geometry;
        use tensorfold_core::xxhash64;

        let dims = 128usize;
        let trellis = vec![0u8; 2048];
        let chan = vec![0x3C00u16; 128];
        let block = vec![0x3C00u16; 1];
        let signs = vec![1i8; dims];
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(&trellis);
        hasher.update(
            &chan
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        hasher.update(
            &block
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let checksum = hasher.final_();
        // the owner keeps the halves for the process, so their slices are too
        let trellis: &'static [u8] = Box::leak(trellis.into_boxed_slice());
        let chan: &'static [u16] = Box::leak(chan.into_boxed_slice());
        let block: &'static [u16] = Box::leak(block.into_boxed_slice());
        let signs: &'static [i8] = Box::leak(signs.into_boxed_slice());
        let half = Half {
            k: 1,
            half_width: 2,
            book: Codebook::Mcg,
            dims,
            codebook_id: None,
            proj: Proj::Gate,
            trellis,
            chan,
            block,
            signs,
            checksum,
            base_verified: true,
        };
        let metadata = serde_json::json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let v = view(&metadata, &[]).unwrap();
        let layer = Box::leak(Box::new(tensorfold_core::exlr8_layer::Layer {
            number: 0,
            index: v.clone(),
            view: v,
            shape: Geometry::default(),
            shared_units: 16,
            projections: 3,
            files: std::array::from_fn(|_| None),
            views: std::array::from_fn(|_| None),
            selections: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| None))
            }),
            widths: [false; 15],
            shared_widths: [false; 15],
            signs_in: signs.to_vec(),
            signs_out: signs.to_vec(),
        }));
        let owner = Owner {
            profile: None,
            layers: vec![layer],
            halves: vec![half; 12],
            table: vec![
                Unit {
                    twice_k: 2,
                    codebook: "mcg"
                };
                12
            ],
        };
        let source = Source {
            manifest: "m".to_owned(),
            bytes: 0,
            experts: 1,
            units: 4,
            table: owner.table.clone(),
            owner: Some(Box::new(owner)),
            identity: [0; 32],
        };
        let packed = Layer::init(&source, 0).unwrap();
        // the layer's signs go in once, then both directions
        assert_eq!(packed.signs, 0);
        assert_eq!(packed.pack.signs.len(), 2 * dims);
        let d = packed.descriptors[0];
        // four gate and four up descriptors at their columns
        for u in 0..UNITS {
            assert_eq!(d.gu[u].y_col, (u * 128) as u32);
            assert_eq!(d.gu[UNITS + u].y_col, (u * 128) as u32);
        }
        // a down descriptor a block, raw, one job a unit
        assert_eq!(d.down[0].raw, 1);
        assert_eq!(d.down[0].blocks, UNITS as u32);
        // every half's trellis is packed and its channel scales copied
        assert_eq!(packed.pack.bytes.len(), 12 * 2048);
        assert!(packed.bytes() > 12 * 2048);
    }
}
