//! Host segment tables and compressed-key counting of the DeepSeek V4.1
//! Metal multi-slot launches.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/segs.zig` (118 lines):
//! the 72-byte [`Seg`] kernel record with its size assertion (`:13`–`:32`),
//! [`many`] (`:35`), the layer table planning and validation of `table`
//! (`:65`–`:90`: `BadRows` past `max_rows`, `SlotTwice` for a repeated slot,
//! each slot's region addresses and source-region compressed rows, base,
//! rows, `nkeys` and `start`), [`row_slots`] (`:93`), and [`key_count`]
//! (`:98`). The inline walk `:103` is mirrored; port-added walks cover the
//! host record layout, `many`, `row_slots` and `table`.
//!
//! Labelled adaptations: `mtl.Buffer.gpuAddress()` becomes the host address
//! `u64` of [`Region`], so `addr` computes `base + offset` or 0 for a missing
//! buffer. `Seg` slot pointers become host slot indices into the supplied
//! `slots` slice. `table` returns the planned [`Table`] (`at` place plus
//! records) instead of writing through `Scratch.bytes`; a missing slot,
//! missing region or a KV source without its pool is refused with
//! `SlotRange`/`MissingRegion`/`NoPoolBuffer` (upstream's unchecked pointer
//! index and `r.pool.?` trap).
//!
//! Device blocker: `declare` (`:44`–`:62`) calls `ComputeEncoder.useResources`
//! on Metal resource ids and stays out of this host module.

use crate::config::Config;
use crate::metal_ctx::{Ctx, MAX_ROWS, Ref, SEG_BYTES};

/// Meta index of the row-to-slot map (`scratch.zig:25  Meta.rowseg`,
/// `9 * R + 16 * R + R`).
pub const ROWSEG: usize = 26 * MAX_ROWS;

/// The kernels' TfDsv41Seg: a slot's buffers at one layer (GPU addresses, 0
/// for none), then its rows from `base` (`segs.zig:13  pub const Seg`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub window: u64,
    pub pool: u64,
    pub keys: u64,
    pub carry: u64,
    pub inputs: u64,
    /// The rows the attention reads after the window: the KV source's
    /// compressed rows, else the window.
    pub comp: u64,
    /// The index keys of the layer's KV source.
    pub ikeys: u64,
    pub base: u32,
    pub rows: u32,
    /// Keys the slot's last row reaches at the layer's compress ratio, and
    /// its first position plus one.
    pub nkeys: u32,
    pub start: u32,
}

const _: () = assert!(std::mem::size_of::<Seg>() == SEG_BYTES);

/// One layer's buffers of a slot, by host GPU address (`kv.zig:16  pub const
/// Region`, without ownership/drop state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub window: u64,
    pub pool: Option<u64>,
    pub keys: Option<u64>,
    pub pool_off: usize,
    pub keys_off: usize,
    pub carry: Option<u64>,
    pub inputs: Option<u64>,
}

impl Region {
    /// The KV source region a layer's compressed attention reads
    /// (`kv.zig:168  Slot.source`): the latest KV source at or before
    /// `layer`, or none for a sliding-window layer.
    #[must_use]
    pub fn source<'a>(regions: &'a [Region], cfg: &Config, layer: u32) -> Option<&'a Region> {
        let src = cfg.kv_source(layer)?;
        regions.get(src as usize)
    }
}

/// A slot's per-layer regions by host slot index (`kv.zig:70  pub const Slot`
/// without its device allocations and taps).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub regions: Vec<Region>,
}

/// The host table planner's refusals (`segs.zig` error names plus the labelled
/// safe-index refusals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRows,
    SlotTwice,
    SlotRange,
    MissingRegion,
    NoPoolBuffer,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadRows => "BadRows",
            Error::SlotTwice => "SlotTwice",
            Error::SlotRange => "SlotRange",
            Error::MissingRegion => "MissingRegion",
            Error::NoPoolBuffer => "NoPoolBuffer",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One layer's planned table: its place in `Scratch.segs` and one [`Seg`] per
/// launch segment (`segs.zig:64  pub fn table`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub at: Ref,
    pub rows: Vec<Seg>,
}

/// Whether a launch takes the slot kernels: rows of more than one slot
/// (`segs.zig:35  pub fn many`).
#[must_use]
pub fn many(x: &Ctx<'_>) -> bool {
    x.segs.len() > 1
}

fn addr(b: Option<u64>, off: usize) -> u64 {
    match b {
        Some(base) => base + off as u64,
        None => 0,
    }
}

/// Layer `layer`'s table of the launch's slots (each slot once)
/// (`segs.zig:65  pub fn table`).
///
/// # Errors
/// [`Error::BadRows`] past [`MAX_ROWS`] segments; [`Error::SlotTwice`] when a
/// slot repeats; [`Error::SlotRange`] for a slot index outside `slots`;
/// [`Error::MissingRegion`] for a layer without a region; [`Error::NoPoolBuffer`]
/// when a KV source region has no pool buffer.
pub fn table(x: &Ctx<'_>, slots: &[Slot], layer: u32) -> Result<Table, Error> {
    if x.segs.len() > MAX_ROWS {
        return Err(Error::BadRows);
    }
    let ratio = x.cfg.compress_ratio(layer);
    let at = Ref {
        off: x.segs_base + layer as usize * MAX_ROWS * SEG_BYTES,
    };
    let mut rows = Vec::with_capacity(x.segs.len());
    for (j, sg) in x.segs.iter().enumerate() {
        for prev in &x.segs[..j] {
            if prev.slot == sg.slot {
                return Err(Error::SlotTwice);
            }
        }
        let slot = slots.get(sg.slot as usize).ok_or(Error::SlotRange)?;
        let region = slot
            .regions
            .get(layer as usize)
            .ok_or(Error::MissingRegion)?;
        let src = Region::source(&slot.regions, x.cfg, layer);
        let (comp, ikeys) = match src {
            Some(r) => {
                let pool = r.pool.ok_or(Error::NoPoolBuffer)?;
                (pool + r.pool_off as u64, addr(r.keys, r.keys_off))
            }
            None => (region.window, 0),
        };
        rows.push(Seg {
            window: region.window,
            pool: addr(region.pool, region.pool_off),
            keys: addr(region.keys, region.keys_off),
            carry: addr(region.carry, 0),
            inputs: addr(region.inputs, 0),
            comp,
            ikeys,
            base: sg.r0,
            rows: sg.n,
            nkeys: if ratio > 0 {
                key_count(sg.p0, sg.n, ratio)
            } else {
                0
            },
            start: sg.p0 + 1,
        });
    }
    Ok(Table { at, rows })
}

/// The row -> slot map of the launch (`Meta.rowseg`, written with the row
/// records) (`segs.zig:93  pub fn rowSlots`).
#[must_use]
pub fn row_slots(x: &Ctx<'_>) -> Ref {
    x.meta_at(ROWSEG)
}

/// Only completed ratio groups publish a key; an unfinished group remains in
/// the compressor's carry (`segs.zig:98  pub fn keyCount`).
///
/// # Panics
/// When `n == 0` or `ratio == 0` (upstream's `std.debug.assert`).
#[must_use]
pub fn key_count(p0: u32, n: u32, ratio: u32) -> u32 {
    assert!(n > 0 && ratio > 0);
    (p0 + n) / ratio
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_ctx::Seg as CtxSeg;

    fn region(window: u64) -> Region {
        Region {
            window,
            ..Region::default()
        }
    }

    /// Mirrors `segs.zig:103`: compressed key contract at non-multiple segment
    /// boundaries.
    #[test]
    fn compressed_key_contract_at_non_multiple_segment_boundaries() {
        let cases = [
            (0u32, 1u32, 0u32),
            (253, 3, 128),
            (255, 2, 128),
            (256, 1, 128),
            (257, 2, 129),
        ];
        for (p0, n, keys) in cases {
            let mut published = p0 / 2;
            for pos in p0..p0 + n {
                published += u32::from((pos + 1) % 2 == 0);
            }
            assert_eq!(keys, published);
            assert_eq!(published, key_count(p0, n, 2));
        }
    }

    /// Port-added: the host record matches the 72-byte TfDsv41Seg layout.
    #[test]
    fn port_added_segment_layout_is_72_bytes() {
        assert_eq!(72, SEG_BYTES);
        assert_eq!(72, std::mem::size_of::<Seg>());
        assert_eq!(0, std::mem::offset_of!(Seg, window));
        assert_eq!(8, std::mem::offset_of!(Seg, pool));
        assert_eq!(16, std::mem::offset_of!(Seg, keys));
        assert_eq!(24, std::mem::offset_of!(Seg, carry));
        assert_eq!(32, std::mem::offset_of!(Seg, inputs));
        assert_eq!(40, std::mem::offset_of!(Seg, comp));
        assert_eq!(48, std::mem::offset_of!(Seg, ikeys));
        assert_eq!(56, std::mem::offset_of!(Seg, base));
        assert_eq!(60, std::mem::offset_of!(Seg, rows));
        assert_eq!(64, std::mem::offset_of!(Seg, nkeys));
        assert_eq!(68, std::mem::offset_of!(Seg, start));
        assert_eq!(26 * MAX_ROWS, ROWSEG);
    }

    /// Port-added: `many`, `row_slots` and the table's address/nkeys plan.
    #[test]
    fn port_added_many_row_slots_and_table_plan() {
        let c = Config::default();
        let mut slot0_regions = vec![region(0x100), region(0x110), region(0x120)];
        slot0_regions[2] = Region {
            window: 0x120,
            pool: Some(0x10_000),
            keys: Some(0x20_000),
            pool_off: 64,
            keys_off: 128,
            carry: Some(0x30_000),
            inputs: Some(0x40_000),
        };
        let mut slot1_regions = vec![region(0x200), region(0x210), region(0x220)];
        slot1_regions[2] = Region {
            window: 0x220,
            pool: Some(0x50_000),
            keys: Some(0x60_000),
            pool_off: 32,
            keys_off: 16,
            carry: Some(0x70_000),
            inputs: Some(0x80_000),
        };
        let slots = [
            Slot {
                regions: slot0_regions,
            },
            Slot {
                regions: slot1_regions,
            },
        ];
        let segs = [
            CtxSeg {
                slot: 0,
                p0: 253,
                r0: 0,
                n: 3,
            },
            CtxSeg {
                slot: 1,
                p0: 10,
                r0: 3,
                n: 2,
            },
        ];
        let x = Ctx {
            cfg: &c,
            slot: 0,
            p0: 253,
            rows: 5,
            segs: &segs,
            r0: 0,
            meta_base: 1000,
            segs_base: 5000,
        };
        assert!(many(&x));
        let one = Ctx {
            segs: &segs[..1],
            ..x
        };
        assert!(!many(&one));
        assert_eq!(
            Ref {
                off: 1000 + 4 * ROWSEG
            },
            row_slots(&x)
        );

        // Layer 2 is the first ratio-2 KV source: its own region 2 is the source.
        let t = table(&x, &slots, 2).unwrap();
        assert_eq!(
            Ref {
                off: 5000 + 2 * MAX_ROWS * SEG_BYTES
            },
            t.at
        );
        assert_eq!(2, t.rows.len());
        assert_eq!(
            Seg {
                window: 0x120,
                pool: 0x10_000 + 64,
                keys: 0x20_000 + 128,
                carry: 0x30_000,
                inputs: 0x40_000,
                comp: 0x10_000 + 64,
                ikeys: 0x20_000 + 128,
                base: 0,
                rows: 3,
                nkeys: 128,
                start: 254,
            },
            t.rows[0]
        );
        assert_eq!(
            Seg {
                window: 0x220,
                pool: 0x50_000 + 32,
                keys: 0x60_000 + 16,
                carry: 0x70_000,
                inputs: 0x80_000,
                comp: 0x50_000 + 32,
                ikeys: 0x60_000 + 16,
                base: 3,
                rows: 2,
                nkeys: 6,
                start: 11,
            },
            t.rows[1]
        );

        // Layer 0 is sliding-window: no source, comp is the slot window.
        let swa = table(&x, &slots, 0).unwrap();
        assert_eq!(0x100, swa.rows[0].comp);
        assert_eq!(0, swa.rows[0].ikeys);
        assert_eq!(0, swa.rows[0].nkeys);
        assert_eq!(254, swa.rows[0].start);
        assert_eq!(0x200, swa.rows[1].comp);
        assert_eq!(0, swa.rows[1].ikeys);
        assert_eq!(0, swa.rows[1].nkeys);
        assert_eq!(11, swa.rows[1].start);
    }

    /// Port-added: the table's refusals.
    #[test]
    fn port_added_table_refusals() {
        let c = Config::default();
        let slots = [Slot {
            regions: vec![region(0x100), region(0x110), region(0x120)],
        }];
        let too_many: Vec<CtxSeg> = (0..17)
            .map(|i| CtxSeg {
                slot: i as u32,
                p0: 0,
                r0: i as u32,
                n: 1,
            })
            .collect();
        let x = Ctx {
            cfg: &c,
            slot: 0,
            p0: 0,
            rows: 17,
            segs: &too_many,
            r0: 0,
            meta_base: 0,
            segs_base: 0,
        };
        assert_eq!(Err(Error::BadRows), table(&x, &slots, 0).map(|_| ()));

        let same = [
            CtxSeg {
                slot: 0,
                p0: 0,
                r0: 0,
                n: 1,
            },
            CtxSeg {
                slot: 0,
                p0: 1,
                r0: 1,
                n: 1,
            },
        ];
        let x = Ctx {
            segs: &same,
            rows: 2,
            ..x
        };
        assert_eq!(Err(Error::SlotTwice), table(&x, &slots, 0).map(|_| ()));

        let missing = [CtxSeg {
            slot: 1,
            p0: 0,
            r0: 0,
            n: 1,
        }];
        let x = Ctx {
            segs: &missing,
            rows: 1,
            ..x
        };
        assert_eq!(Err(Error::SlotRange), table(&x, &slots, 0).map(|_| ()));

        let one = [CtxSeg {
            slot: 0,
            p0: 253,
            r0: 0,
            n: 3,
        }];
        let x = Ctx {
            segs: &one,
            rows: 3,
            ..x
        };
        assert_eq!(Err(Error::MissingRegion), table(&x, &slots, 5).map(|_| ()));
        // Layer 2 is a KV source whose region has no pool buffer.
        assert_eq!(Err(Error::NoPoolBuffer), table(&x, &slots, 2).map(|_| ()));
        assert_eq!("NoPoolBuffer", Error::NoPoolBuffer.name());
    }
}
