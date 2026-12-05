//! Prompt convolution and packed-state contracts refuse unsupported shape
//! or storage before dispatch.
//!
//! Port of `zig/src/families/qwen27/prompt_state.zig` (60 lines) — the
//! prompt chain's ABI records, the bounds checks, and the strict-fp32 fold
//! contracts the Metal reductions must reproduce.

/// Why a prompt chain record refused (upstream prompt_state.zig's error
/// set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadPromptConv,
    BadPromptRecurrence,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadPromptConv => "the prompt convolution's shape is unsupported",
            Error::BadPromptRecurrence => "the prompt recurrence's shape is unsupported",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The convolution's record (upstream prompt_state.zig:5  Conv).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Conv {
    pub rows: u32,
    pub channels: u32,
    pub taps: u32,
    pub streams: u32,
}

/// The recurrence's record (upstream prompt_state.zig:6  Recur).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[derive(Default)]
pub struct Recur {
    pub rows: u32,
    pub nk: u32,
    pub nv: u32,
    pub dv: u32,
    pub streams: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

/// The convolution's bounds (upstream prompt_state.zig:8  checkConv).
pub fn check_conv(a: Conv) -> Result<(), Error> {
    if a.rows == 0
        || a.rows > 2048
        || a.channels == 0
        || a.channels > 65536
        || !(2..=8).contains(&a.taps)
        || a.streams == 0
        || a.streams > 64
        || a.rows as u64 * a.channels as u64 * a.streams as u64 > u32::MAX as u64
    {
        return Err(Error::BadPromptConv);
    }
    Ok(())
}

/// The recurrence's bounds (upstream prompt_state.zig:12  checkRecur).
pub fn check_recur(a: Recur) -> Result<(), Error> {
    if a.rows == 0
        || a.rows > 2048
        || a.nk == 0
        || a.nk > 128
        || a.nv == 0
        || a.nv > 128
        || a.nv % a.nk != 0
        || a.dv < 8
        || a.dv > 256
        || a.dv % 8 != 0
        || a.streams == 0
        || a.streams > 64
        || a.pad0 != 0
        || a.pad1 != 0
        || a.pad2 != 0
    {
        return Err(Error::BadPromptRecurrence);
    }
    Ok(())
}

/// The canonical fp32 fold: a full binary tree over 32 partials, left to
/// right (upstream prompt_state.zig:16  canonical).
pub fn canonical(partials: [f32; 32]) -> f32 {
    let mut values = partials;
    let mut stride = 1usize;
    while stride < values.len() {
        let mut at = 0usize;
        while at < values.len() {
            values[at] += values[at + stride];
            at += 2 * stride;
        }
        stride *= 2;
    }
    values[0]
}

/// The packed lanes' fold: each 8-lane group folds its own tree, then the
/// four roots pair up (upstream prompt_state.zig:25  packedFold) — without
/// reassociation, the same bits as `canonical`.
pub fn packed_fold(partials: [f32; 32]) -> f32 {
    let mut values = partials;
    let mut roots = [0f32; 4];
    for lane in 0..4 {
        let mut stride = 1usize;
        while stride < 8 {
            let mut at = 0usize;
            while at < 8 {
                values[lane * 8 + at] += values[lane * 8 + at + stride];
                at += 2 * stride;
            }
            stride *= 2;
        }
        roots[lane] = values[lane * 8];
    }
    (roots[0] + roots[1]) + (roots[2] + roots[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packed local folds preserve the canonical FP32 tree without
    /// reassociation (upstream prompt_state.zig's first test, all 64
    /// seeds).
    #[test]
    fn packed_local_folds_preserve_the_canonical_f32_tree() {
        for seed in 0..64usize {
            let mut values = [0f32; 32];
            for (index, v) in values.iter_mut().enumerate() {
                let bits: u32 = ((seed * 7919 + index * 65537) & 0x7fffff) as u32;
                *v = f32::from_bits(
                    (if (seed + index) % 3 == 0 { 1 << 31 } else { 0 })
                        | (120 + (index % 16) as u32) << 23
                        | bits,
                );
            }
            assert_eq!(
                canonical(values).to_bits(),
                packed_fold(values).to_bits(),
                "seed {seed} refolds differently"
            );
        }
    }

    /// Prompt recurrence and convolution ABI and row bounds are explicit
    /// (upstream prompt_state.zig's second test).
    #[test]
    fn prompt_recurrence_and_convolution_abi_and_row_bounds_are_explicit() {
        assert_eq!(16, std::mem::size_of::<Conv>());
        assert_eq!(32, std::mem::size_of::<Recur>());
        check_conv(Conv { rows: 35, channels: 10240, taps: 4, streams: 1 }).unwrap();
        check_recur(Recur {
            rows: 128,
            nk: 16,
            nv: 48,
            dv: 128,
            streams: 1,
            ..Recur::default()
        })
        .unwrap();
        assert_eq!(
            Err(Error::BadPromptRecurrence),
            check_recur(Recur {
                rows: 128,
                nk: 16,
                nv: 47,
                dv: 128,
                streams: 1,
                ..Recur::default()
            })
        );
        assert_eq!(
            Err(Error::BadPromptConv),
            check_conv(Conv { rows: 2049, channels: 10240, taps: 4, streams: 1 })
        );
    }
}
