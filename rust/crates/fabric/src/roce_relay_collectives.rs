//! Host consumers of a completed relay frame; the production multirank GPU
//! ABI remains gather-only.
//!
//! Port of `zig/src/fabric/tp/roce_relay_collectives.zig` (44 lines).

use crate::roce_multi_guard as guard;
use crate::roce_relay::Region;
use std::fmt;

/// How a completed relay frame is consumed.
///
/// Upstream: `roce_relay_collectives.zig:5  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Gather,
    SumF32,
    SumBf16,
    Exchange,
}

/// The consumer's refusal (upstream `error.BadCollective`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadCollective,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BadCollective")
    }
}

impl std::error::Error for Error {}

fn input(region: &Region, l: guard::Layout, me: u32, src: u32, seq: u32, n: usize) -> &[u8] {
    let at = if src == me {
        l.send_at(seq & 1)
    } else {
        l.recv_at(src, seq & 1)
    } as usize;
    &region.bytes()[at..at + n]
}

/// The caller has acquired every source's two flags and retains custody
/// until this function returns.
///
/// Upstream: `roce_relay_collectives.zig:10  pub fn consume`.
pub fn consume(
    region: &Region,
    l: guard::Layout,
    me: u32,
    seq: u32,
    n: usize,
    mode: Mode,
    out: &mut [u8],
) -> Result<(), Error> {
    let width = match mode {
        Mode::Gather => 4,
        Mode::SumF32 | Mode::Exchange => 1,
        Mode::SumBf16 => 1,
    };
    if l.world != 4
        || me >= 4
        || l.slot > u64::from(guard::MAX_WRITE)
        || (region.len() as u64) < l.len
        || n as u64 > l.slot
        || (n & 3) != 0
        || out.len() != n * width
    {
        return Err(Error::BadCollective);
    }
    match mode {
        Mode::Gather => {
            for src in 0..4u32 {
                out[src as usize * n..][..n].copy_from_slice(input(region, l, me, src, seq, n));
            }
        }
        Mode::Exchange => {
            out.copy_from_slice(input(region, l, me, (me + 2) % 4, seq, n));
        }
        Mode::SumF32 | Mode::SumBf16 => {
            let elem = if mode == Mode::SumF32 { 4 } else { 2 };
            for i in 0..n / elem {
                let mut sum: f32 = 0.0;
                for src in 0..4u32 {
                    let bytes = input(region, l, me, src, seq, n);
                    let value: f32 = if mode == Mode::SumF32 {
                        f32::from_bits(u32::from_le_bytes(
                            bytes[i * 4..][..4].try_into().expect("4 bytes"),
                        ))
                    } else {
                        f32::from_bits(
                            (u16::from_le_bytes(bytes[i * 2..][..2].try_into().expect("2 bytes"))
                                as u32)
                                << 16,
                        )
                    };
                    sum = if src == 0 { value } else { sum + value };
                }
                if mode == Mode::SumF32 {
                    out[i * 4..][..4].copy_from_slice(&sum.to_bits().to_le_bytes());
                } else {
                    out[i * 2..][..2]
                        .copy_from_slice(&tensorfold_core::bf16_round::bits(sum).to_le_bytes());
                }
            }
        }
    }
    Ok(())
}
