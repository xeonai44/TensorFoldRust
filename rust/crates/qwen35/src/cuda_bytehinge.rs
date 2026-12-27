//! ByteHinge stores Qwen's BF16 embedding by row, preserving sign, exponent,
//! mantissa and exceptional bit patterns.
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_bytehinge.zig` (224 lines):
//! constants, `Descriptor`, `Choice`, `staging`, `supported`, `choose`,
//! `row_choice`, `Plan` (`bytes`/`release`/host `init`/`upload_check`) and all
//! five host tests. Device allocation, arena upload, pack/restore/equal
//! kernels and `Storage.gather` stay device gaps.

use crate::cuda_modelopt;
use crate::cuda_sm110::{Arith, Geometry};

const WIDTH: usize = 5120;
pub const VOCAB: usize = 248_320;
const GROUPS: usize = WIDTH / 8;
const ROW_BYTES: usize = WIDTH * 2;
pub const RAW_BYTES: usize = VOCAB * ROW_BYTES;
/// Upstream: `cuda_bytehinge.zig:15  const Descriptor` (`extern struct`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub offset16: u32,
    pub info: u32,
}
pub const DIRECTORY_BYTES: usize = VOCAB * std::mem::size_of::<Descriptor>();

/// Row encoding choice (`cuda_bytehinge.zig:16  const Choice`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    /// `u2` upstream: 0 raw, 1 three-bit, 2 four-bit (the public fields
    /// keep the widened `u8` representation; only these three tags are
    /// produced by [`choose`]).
    pub tag: u8,
    pub exceptions: u32,
    pub bytes: usize,
}

/// The staging stage's rows and the restored half's offset
/// (`cuda_bytehinge.zig:19  fn staging`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Staging {
    pub rows: usize,
    pub restore_offset: usize,
}

/// Why a ByteHinge plan or upload was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RowShape,
    ByteHingeNeedsUntiedQwen27ModelOptNvfp4,
    ByteHingeNeedsDeviceEmbedding,
    TableMissing,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::RowShape => "RowShape",
            Error::ByteHingeNeedsUntiedQwen27ModelOptNvfp4 => {
                "ByteHingeNeedsUntiedQwen27ModelOptNvfp4"
            }
            Error::ByteHingeNeedsDeviceEmbedding => "ByteHingeNeedsDeviceEmbedding",
            Error::TableMissing => "TableMissing",
        })
    }
}

impl std::error::Error for Error {}

fn align_forward(x: usize, to: usize) -> usize {
    let rem = x % to;
    if rem == 0 { x } else { x + (to - rem) }
}

/// Upstream: `cuda_bytehinge.zig:19  fn staging`.
///
/// # Errors
/// [`Error::RowShape`] when the stage cannot hold even one raw and one
/// restored row.
pub fn staging(stage_bytes: usize) -> Result<Staging, Error> {
    let rows = 4096usize.min(stage_bytes / (2 * ROW_BYTES));
    if rows == 0 {
        return Err(Error::RowShape);
    }
    Ok(Staging {
        rows,
        restore_offset: rows * ROW_BYTES,
    })
}

/// Upstream: `cuda_bytehinge.zig:25  pub fn supported`.
#[must_use]
pub fn supported(g: &Geometry) -> bool {
    g.whole == 0
        && g.arith == Arith::Qwen
        && g.loop_.is_none()
        && g.embeds
        && !g.tied
        && g.dense27()
        && g.vocab == VOCAB
        && g.bits.embed == 16
        && g.kinds.modelopt
        && !g.kinds.ct
        && cuda_modelopt::has_nvfp4(g)
}

/// Upstream: `cuda_bytehinge.zig:30  fn choose`.
#[must_use]
pub fn choose(bad3: u32, bad4: u32) -> Choice {
    let mut best = Choice {
        tag: 0,
        exceptions: 0,
        bytes: ROW_BYTES,
    };
    for (exceptions, bits) in [(bad3, 3usize), (bad4, 4usize)] {
        let bytes = align_forward(
            WIDTH + GROUPS * bits + 4 * exceptions as usize,
            16,
        );
        if bytes < best.bytes {
            best = Choice {
                tag: (bits - 2) as u8,
                exceptions,
                bytes,
            };
        }
    }
    best
}

/// Upstream: `cuda_bytehinge.zig:40  fn rowChoice`.
///
/// # Panics
/// When `words.len() < WIDTH` (upstream slices a fixed 5120-word row).
fn row_choice_from(words: impl Iterator<Item = u16>) -> Choice {
    let mut bad3 = 0u32;
    let mut bad4 = 0u32;
    for word in words {
        let exponent = (word >> 7) & 0xff;
        if exponent.wrapping_sub(115) >= 8 {
            bad3 += 1;
        }
        if exponent.wrapping_sub(108) >= 16 {
            bad4 += 1;
        }
    }
    choose(bad3, bad4)
}

#[must_use]
pub fn row_choice(words: &[u16]) -> Choice {
    assert!(words.len() >= WIDTH, "a ByteHinge row is {WIDTH} u16 words");
    row_choice_from(words[..WIDTH].iter().copied())
}

fn row_choice_bytes(bytes: &[u8]) -> Choice {
    debug_assert_eq!(bytes.len(), WIDTH * 2);
    row_choice_from(
        bytes[..WIDTH * 2]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])),
    )
}

/// A packed directory and heap (`cuda_bytehinge.zig:51  pub const Plan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub directory: Vec<Descriptor>,
    pub heap_bytes: usize,
}

impl Plan {
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.heap_bytes + DIRECTORY_BYTES
    }

    /// Upstream: `cuda_bytehinge.zig:63  pub fn release`; Rust releases the
    /// directory by dropping the `Option`'s value.
    pub fn release(plan: &mut Option<Plan>) {
        *plan = None;
    }

    /// Host planning from an already-read BF16 table (`cuda_bytehinge.zig:68
    /// pub fn init`; upstream reads the table through `Checkpoint.expect`,
    /// here the caller supplies its bytes after shape/dtype validation).
    ///
    /// # Errors
    /// [`Error::ByteHingeNeedsUntiedQwen27ModelOptNvfp4`],
    /// [`Error::ByteHingeNeedsDeviceEmbedding`], [`Error::RowShape`] or
    /// [`Error::TableMissing`].
    pub fn init(
        g: &Geometry,
        table: Option<&[u8]>,
        host: bool,
        enabled: bool,
    ) -> Result<Option<Plan>, Error> {
        if !enabled {
            return Ok(None);
        }
        if !supported(g) {
            return Err(Error::ByteHingeNeedsUntiedQwen27ModelOptNvfp4);
        }
        if host {
            return Err(Error::ByteHingeNeedsDeviceEmbedding);
        }
        let table = table.ok_or(Error::TableMissing)?;
        if table.len() != VOCAB * WIDTH * 2 {
            return Err(Error::RowShape);
        }
        let mut directory = Vec::with_capacity(VOCAB);
        let mut offset: usize = 0;
        for i in 0..VOCAB {
            let row = row_choice_bytes(&table[i * WIDTH * 2..][..WIDTH * 2]);
            directory.push(Descriptor {
                offset16: u32::try_from(offset / 16).expect("ByteHinge directory offset fits u32"),
                info: ((row.tag as u32) << 30) | row.exceptions,
            });
            offset += row.bytes;
        }
        let p = Plan {
            directory,
            heap_bytes: align_forward(offset, 256),
        };
        if p.bytes() >= RAW_BYTES {
            return Ok(None);
        }
        Ok(Some(p))
    }

    /// Upstream: `cuda_bytehinge.zig:91  pub fn upload`'s host validation:
    /// staging and raw-row checks happen before the device allocation/kernel
    /// path (which remains unported, so no allocation counter is exercised).
    ///
    /// # Errors
    /// [`Error::RowShape`] when the stage is too small or `raw` is not
    /// [`RAW_BYTES`].
    pub fn upload_check(&self, raw: &[u8], stage_bytes: usize) -> Result<Staging, Error> {
        let scratch = staging(stage_bytes)?;
        if raw.len() != RAW_BYTES {
            return Err(Error::RowShape);
        }
        Ok(scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Kind, Kinds, Widths};

    fn sample_geometry() -> Geometry {
        Geometry {
            hidden: WIDTH,
            intermediate: 17408,
            layers: 64,
            vocab: VOCAB,
            k_heads: 16,
            v_heads: 48,
            q_heads: 24,
            kv_heads: 4,
            eps: 1e-6,
            tied: false,
            context: 131072,
            linear: [false; 128],
            bits: Widths {
                embed: 16,
                ..Widths::default()
            },
            kinds: Kinds {
                modelopt: true,
                head: Kind::Nvfp4,
                ..Kinds::default()
            },
            ..Geometry::default()
        }
    }

    /// Mirrors `cuda_bytehinge.zig:140` test "format coexistence: ByteHinge
    /// chooses raw, four-bit or three-bit exponent rows without losing
    /// exceptions".
    #[test]
    fn format_coexistence_choose_and_row_choice() {
        assert_eq!(0, choose(WIDTH as u32, WIDTH as u32).tag);
        assert_eq!(2, choose(WIDTH as u32, 0).tag);
        let mut words = [0x3c83u16; WIDTH];
        words[5] = 0xffff;
        words[343] = 0x8000;
        words[2151] = 0x0080;
        let row = row_choice(&words);
        assert_eq!(
            Choice {
                tag: 1,
                exceptions: 3,
                bytes: 7056
            },
            row
        );
    }

    /// Mirrors `cuda_bytehinge.zig:151` test "format coexistence: ByteHinge
    /// releases a pending directory once across load and arena cleanup".
    #[test]
    fn format_coexistence_release_once() {
        let mut pending = Some(Plan {
            directory: vec![Descriptor { offset16: 0, info: 0 }; 2],
            heap_bytes: 256,
        });
        Plan::release(&mut pending);
        assert!(pending.is_none());
        Plan::release(&mut pending);
        assert!(pending.is_none());
    }

    /// Mirrors `cuda_bytehinge.zig:159` test "format coexistence: ByteHinge
    /// staging fits disjoint raw and restored halves down to one row each".
    #[test]
    fn format_coexistence_staging_halves() {
        for capacity in [0usize, ROW_BYTES, 2 * ROW_BYTES - 1] {
            assert_eq!(Err(Error::RowShape), staging(capacity));
        }
        let cases = [
            (2 * ROW_BYTES, 1usize),
            (4 * ROW_BYTES - 1, 1),
            (4 * ROW_BYTES, 2),
            (4096 * 2 * ROW_BYTES, 4096),
            (usize::MAX, 4096),
        ];
        for (capacity, rows) in cases {
            let scratch = staging(capacity).unwrap();
            assert_eq!(rows, scratch.rows);
            for n in [scratch.rows, 1] {
                assert!(n * ROW_BYTES <= scratch.restore_offset);
                assert!(scratch.restore_offset + n * ROW_BYTES <= capacity);
            }
        }
    }

    /// Mirrors `cuda_bytehinge.zig:177` test "format coexistence: an invalid
    /// ByteHinge upload stops before allocating table bytes" (host validation
    /// path: staging and raw checks return RowShape; the device allocation
    /// counter is a device-path gap).
    #[test]
    fn format_coexistence_invalid_upload_stops_early() {
        let plan = Plan {
            directory: Vec::new(),
            heap_bytes: 0,
        };
        for capacity in [ROW_BYTES, 2 * ROW_BYTES] {
            assert_eq!(Err(Error::RowShape), plan.upload_check(&[], capacity));
            assert!(plan.directory.is_empty() && plan.heap_bytes == 0);
        }
    }

    /// Mirrors `cuda_bytehinge.zig:190` test "format coexistence: ByteHinge
    /// refuses a tied head, a staged model and a different stored format".
    #[test]
    fn format_coexistence_refusals() {
        let mut g = sample_geometry();
        assert!(supported(&g));
        assert_eq!(
            Err(Error::ByteHingeNeedsDeviceEmbedding),
            Plan::init(&g, None, true, true)
        );
        g.tied = true;
        assert!(!supported(&g));
        assert_eq!(
            Err(Error::ByteHingeNeedsUntiedQwen27ModelOptNvfp4),
            Plan::init(&g, None, false, true)
        );
        assert_eq!(Ok(None), Plan::init(&g, None, true, false));
        g.tied = false;
        g.whole = 64;
        assert!(!supported(&g));
        g.whole = 0;
        g.kinds.ct = true;
        assert!(!supported(&g));
        g.kinds.ct = false;
        g.kinds.head = Kind::Bf16;
        assert!(!supported(&g));
    }

    /// Port-added: a uniform benign table plans a three-bit directory whose
    /// heap plus directory is smaller than the raw BF16 table; an all-zero
    /// table keeps raw rows and exceeds the raw budget, returning None.
    #[test]
    fn benign_table_plans_three_bit_and_raw_table_is_declined() {
        let g = sample_geometry();
        let mut table = vec![0u8; VOCAB * WIDTH * 2];
        let good_word = 0x3c83u16.to_le_bytes();
        for chunk in table.chunks_exact_mut(2) {
            chunk.copy_from_slice(&good_word);
        }
        let plan = Plan::init(&g, Some(&table), false, true)
            .unwrap()
            .expect("benign rows pack smaller than raw");
        assert_eq!(VOCAB, plan.directory.len());
        assert_eq!(1, plan.directory[0].info >> 30);
        assert_eq!(0, plan.directory[0].info & 0x3fff_ffff);
        assert_eq!(0, plan.directory[0].offset16);
        assert!(plan.bytes() < RAW_BYTES);
        assert!(plan.heap_bytes % 256 == 0);
        for pair in table.chunks_exact_mut(2) {
            pair.copy_from_slice(&0u16.to_le_bytes());
        }
        assert_eq!(Ok(None), Plan::init(&g, Some(&table), false, true));
        assert_eq!(Err(Error::RowShape), Plan::init(&g, Some(&table[..2]), false, true));
    }
}
