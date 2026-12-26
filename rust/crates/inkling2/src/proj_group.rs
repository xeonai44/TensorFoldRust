//! A visit's narrow projections (q, gate, r, k, v) as one rotation launch and
//! one linear launch, each member's bits.
//!
//! Port of `zig/src/families/inkling2/proj_group.zig` (183 lines). The host
//! eligibility check (`fits`), the kernel ABI records and the buffer-growth
//! transaction (`grown`, exercised through a fake device) are ported. The CUDA
//! `Group`/`run` launches stay a documented GPU/runtime gap; `reserve`'s host
//! size arithmetic mirrors upstream.

/// The most members and rows a group launch takes (linear_body's one-pass
/// rows) (upstream `proj_group.zig:9-10`).
pub const MAX_MEMBERS: usize = 5;
pub const MAX_ROWS: usize = 16;
/// Halves: 4, 5 and 6 bits, mul1 (upstream `proj_group.zig:11`).
pub const WIDTHS: [u32; 3] = [8, 10, 12];

/// The three codebooks (`exl3.zig:21  pub const Codebook`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Codebook {
    #[default]
    Inst3,
    Mcg,
    Mul1,
}

/// x's and y's element types (`exl3.zig:12  pub const DType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    Bf16,
    F32,
}

/// The host half of `exl3.zig:115  pub const Weight`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weight {
    pub trellis: u64,
    pub suh: u64,
    pub svh: u64,
    pub bias: u64,
    pub k: u32,
    pub n: u32,
    pub halves: u32,
    pub codebook: Codebook,
    pub stride_k: u64,
    pub stride_nb: u64,
    pub sk: u32,
    pub wk: u32,
}

const WIDE_BLOCKS: usize = 64;

/// `exl3.zig:91  pub fn plan` (ordinary shapes).
#[must_use]
pub fn plan(k: usize, n: usize, blocks: usize, min_tiles: usize) -> (u32, u32) {
    let kt = k / 16;
    let nb = n / 128;
    let mut sk: usize = 1;
    let mut wk: usize = if nb >= WIDE_BLOCKS { 8 } else { 4 };
    if nb < WIDE_BLOCKS {
        while nb * sk < blocks && sk < 64 {
            sk *= 2;
        }
    }
    while (wk > 4 || sk > 1) && (kt % (sk * wk) != 0 || kt / (sk * wk) < min_tiles) {
        if wk > 4 {
            wk = 4;
        } else if sk > 1 {
            sk /= 2;
        } else {
            break;
        }
    }
    (sk as u32, wk as u32)
}

/// `exl3.zig:153  pub fn planOf`.
#[must_use]
pub fn plan_of(w: Weight) -> (u32, u32) {
    if w.sk != 0 {
        return (w.sk, w.wk);
    }
    plan(w.k as usize, w.n as usize, 192, 8)
}

/// exl3_linear.cu's LinearArgs as the kernel reads it
/// (upstream `proj_group.zig:14`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinearArgsC {
    pub xh: u64,
    pub t: u64,
    pub stride_k: i64,
    pub stride_nb: i64,
    pub svh: u64,
    pub bias: u64,
    pub y: u64,
    pub z: u64,
    pub counters: u64,
    pub y_dtype: i32,
    pub n: i32,
    pub sk: i32,
    pub m: i32,
    pub k: i32,
}

/// exl3_linear.cu's GroupArgs5 (upstream `proj_group.zig:15`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupC {
    pub l: [LinearArgsC; MAX_MEMBERS],
    pub ends: [i32; MAX_MEMBERS],
}

impl Default for GroupC {
    fn default() -> Self {
        GroupC {
            l: [LinearArgsC::default(); MAX_MEMBERS],
            ends: [0; MAX_MEMBERS],
        }
    }
}

/// exl3_linear.cu's RotGroup5Args (upstream `proj_group.zig:16`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotC {
    pub x: [u64; MAX_MEMBERS],
    pub suh: [u64; MAX_MEMBERS],
    pub xh: [u64; MAX_MEMBERS],
    pub x_dtype: i32,
    pub m: i32,
    pub k: i32,
}

/// One member: its weight, input rows (bf16) and output (y_dtype)
/// (upstream `proj_group.zig:19  pub const Member`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub w: Weight,
    pub x: u64,
    pub y: u64,
    pub dt: DType,
}

/// Why a projection group was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Exl3Group,
    NotReady,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Exl3Group => "Exl3Group",
            Error::NotReady => "NotReady",
        })
    }
}

impl std::error::Error for Error {}

/// An owned device buffer slot as the host bookkeeping sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub ptr: u64,
    pub len: usize,
}

/// The device calls buffer growth makes: allocation, free and the initial
/// zero fill of counters (upstream `cuda.DeviceBuffer` + `fill8`).
pub trait GrowDevice {
    fn alloc(&mut self, len: usize) -> Result<u64, Error>;
    fn free(&mut self, ptr: u64);
    fn fill8(&mut self, ptr: u64, value: u8, bytes: usize) -> Result<(), Error>;
}

/// Whether one launch takes these members at `rows`: one K, width and warp
/// count, whole 128-column blocks (upstream `proj_group.zig:57  Group.fits`).
#[must_use]
pub fn fits(ms: &[Member], rows: usize) -> bool {
    if !(2..=MAX_MEMBERS).contains(&ms.len()) || !(1..=MAX_ROWS).contains(&rows) {
        return false;
    }
    let w0 = ms[0].w;
    let (_, wk) = plan_of(w0);
    if (wk != 4 && wk != 8) || !WIDTHS.contains(&w0.halves) {
        return false;
    }
    for m in ms {
        let w = m.w;
        let (sk, p_wk) = plan_of(w);
        if w.halves != w0.halves
            || w.codebook != Codebook::Mul1
            || w.k != w0.k
            || p_wk != wk
            || m.dt == DType::F16
        {
            return false;
        }
        if w.k % 128 != 0 || w.n % 128 != 0 || (w.k / 16) % (sk * p_wk) != 0 {
            return false;
        }
    }
    true
}

/// The host buffer-growth transaction (`proj_group.zig:74  Group.grown`): a
/// refused fill frees the new buffer and keeps the old slot; counters start at
/// zero before use.
///
/// # Errors
/// The device's allocation or fill refusal.
pub fn grown<D: GrowDevice + ?Sized>(
    slot: &mut Option<Slot>,
    dev: &mut D,
    bytes: usize,
    zero: bool,
) -> Result<u64, Error> {
    if let Some(b) = slot {
        if b.len >= bytes {
            return Ok(b.ptr);
        }
    }
    let ptr = dev.alloc(bytes)?;
    let outcome = if zero {
        dev.fill8(ptr, 0, bytes)
    } else {
        Ok(())
    };
    if let Err(e) = outcome {
        dev.free(ptr);
        return Err(e);
    }
    if let Some(old) = slot.take() {
        dev.free(old.ptr);
    }
    *slot = Some(Slot { ptr, len: bytes });
    Ok(ptr)
}

/// The host-owned buffers of a projection group (upstream `proj_group.zig:22
/// Group`'s `xh`, `z`, `counters`; the CUDA `Driver`/functions and `run`
/// launches are the GPU gap).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Group {
    pub pdl: bool,
    pub xh: Option<Slot>,
    pub z: Option<Slot>,
    pub counters: Option<Slot>,
}

impl Group {
    /// Free the host-owned slots (upstream `proj_group.zig:39  Group.deinit`).
    pub fn deinit<D: GrowDevice + ?Sized>(&mut self, dev: &mut D) {
        for slot in [&mut self.xh, &mut self.z, &mut self.counters] {
            if let Some(b) = slot.take() {
                dev.free(b.ptr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `proj_group.zig:123  test "proj_group: members of one width, K and warps fit; others do not"`.
    #[test]
    fn members_of_one_width_k_and_warps_fit() {
        let w = Weight {
            k: 2304,
            n: 1536,
            halves: 12,
            codebook: Codebook::Mul1,
            ..Weight::default()
        };
        let r = Weight { n: 384, ..w };
        let ms = [
            Member {
                w,
                x: 0,
                y: 0,
                dt: DType::Bf16,
            },
            Member {
                w: r,
                x: 0,
                y: 0,
                dt: DType::F32,
            },
        ];
        assert!(fits(&ms, 1));
        assert!(fits(&ms, 16));
        assert!(!fits(&ms, 17));
        let mut odd = ms;
        odd[1].w.halves = 8;
        assert!(!fits(&odd, 1));
        assert_eq!(136, std::mem::size_of::<RotC>());
        assert_eq!(504, std::mem::size_of::<GroupC>());
    }

    /// A host-only driver whose first `fail` stream fills are refused before
    /// they queue (upstream `proj_group.zig:138  const FillFault`).
    #[derive(Default)]
    struct FillFault {
        next: u64,
        live: usize,
        fail: usize,
        filled: Option<u64>,
    }

    impl FillFault {
        fn new() -> FillFault {
            FillFault {
                next: 0x1000,
                ..FillFault::default()
            }
        }
    }

    impl GrowDevice for FillFault {
        fn alloc(&mut self, _len: usize) -> Result<u64, Error> {
            let p = self.next;
            self.next += 0x1000;
            self.live += 1;
            Ok(p)
        }

        fn free(&mut self, _ptr: u64) {
            self.live -= 1;
        }

        fn fill8(&mut self, ptr: u64, _value: u8, _bytes: usize) -> Result<(), Error> {
            if self.fail > 0 {
                self.fail -= 1;
                return Err(Error::NotReady);
            }
            self.filled = Some(ptr);
            Ok(())
        }
    }

    /// Mirrors `proj_group.zig:164  test "proj_group: a refused counter fill keeps the old buffer, and the retry zeroes the new one before use"`.
    #[test]
    fn a_refused_counter_fill_keeps_the_old_buffer() {
        let mut dev = FillFault::new();
        let mut g = Group::default();
        let old = grown(&mut g.counters, &mut dev, 256, true).unwrap();
        dev.fail = 1;
        assert_eq!(
            Err(Error::NotReady),
            grown(&mut g.counters, &mut dev, 1024, true)
        );
        let kept = g.counters.unwrap();
        assert_eq!(old, kept.ptr);
        assert_eq!(256, kept.len);
        assert_eq!(1, dev.live);
        let new = grown(&mut g.counters, &mut dev, 1024, true).unwrap();
        assert_ne!(old, new);
        assert_eq!(Some(new), dev.filled);
        assert_eq!(new, g.counters.unwrap().ptr);
        assert_eq!(1, dev.live);
        g.deinit(&mut dev);
        assert_eq!(0, dev.live);
    }
}
