//! The fresh-prompt packet used by both CUDA ranks, checked before entering
//! collectives.
//!
//! Port of `zig/src/families/glm/cuda_prompt_wire.zig` (30 lines):
//! `words` (:3), `encode` (:4) and `decode` (:18). Upstream carries no inline
//! test; the port-added walk below pins the round trip and both validations.

use crate::cuda_prompts::{self, MAX_TOGETHER, PREFILL_ROWS, Prompt};

/// `engine.prompt_rows + 2 * engine.max_together` (`cuda_prompt_wire.zig:3`).
pub const WORDS: usize = PREFILL_ROWS + 2 * MAX_TOGETHER;

/// Why a prompt packet was refused (`cuda_prompt_wire.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPrompts,
    BadStep,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadPrompts => "BadPrompts",
            Error::BadStep => "BadStep",
        })
    }
}

impl std::error::Error for Error {}

/// Encodes `parts` as `(slot, len)` pairs followed by every prompt's ids.
///
/// Upstream: `cuda_prompt_wire.zig:4  pub fn encode`.
///
/// # Errors
/// [`Error::BadPrompts`] when `cuda_prompts::fits` refuses the batch, or
/// [`Error::BadStep`] when `buf` cannot hold the packet.
pub fn encode<'a>(
    parts: &[Prompt<'_>],
    capacity: usize,
    buf: &'a mut [u32],
) -> Result<&'a [u32], Error> {
    if !cuda_prompts::fits(parts, capacity) {
        return Err(Error::BadPrompts);
    }
    let mut n = 2 * parts.len();
    for p in parts {
        n = n.checked_add(p.ids.len()).ok_or(Error::BadStep)?;
    }
    if buf.len() < n {
        return Err(Error::BadStep);
    }
    let mut at = 2 * parts.len();
    for (i, p) in parts.iter().enumerate() {
        buf[2 * i] = p.slot;
        buf[2 * i + 1] = u32::try_from(p.ids.len()).map_err(|_| Error::BadStep)?;
        buf[at..at + p.ids.len()].copy_from_slice(p.ids);
        at += p.ids.len();
    }
    Ok(&buf[..n])
}

/// Decodes `count` prompts from a packet, validating the whole packet.
///
/// Upstream: `cuda_prompt_wire.zig:18  pub fn decode`.
///
/// # Errors
/// [`Error::BadStep`] for a bad count/length, a truncated prompt or trailing
/// words, or a batch `cuda_prompts::fits` refuses.
pub fn decode<'a, 'o>(
    ids: &'a [u32],
    count: usize,
    capacity: usize,
    out: &'o mut [Prompt<'a>],
) -> Result<&'o [Prompt<'a>], Error> {
    if count == 0 || count > out.len() || ids.len() < 2 * count {
        return Err(Error::BadStep);
    }
    let mut at = 2 * count;
    for i in 0..count {
        let n = ids[2 * i + 1] as usize;
        if n > ids.len() - at {
            return Err(Error::BadStep);
        }
        out[i] = Prompt {
            slot: ids[2 * i],
            ids: &ids[at..at + n],
        };
        at += n;
    }
    if at != ids.len() || !cuda_prompts::fits(&out[..count], capacity) {
        return Err(Error::BadStep);
    }
    Ok(&out[..count])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream `cuda_prompt_wire.zig` has no inline test; pins
    /// the packet layout, round trip and the BadPrompts/BadStep refusals.
    #[test]
    fn prompt_wire_round_trips_slots_and_ids_and_refuses_bad_batches_or_lengths() {
        assert_eq!(2080, WORDS);
        let a = [10u32, 11, 12];
        let b = [20u32, 21];
        let parts = [Prompt { slot: 3, ids: &a }, Prompt { slot: 7, ids: &b }];
        let mut buf = [0u32; WORDS];
        let packet: Vec<u32> = encode(&parts, 64, &mut buf).unwrap().to_vec();
        assert_eq!(packet, [3, 3, 7, 2, 10, 11, 12, 20, 21]);

        let mut out: [Prompt<'_>; MAX_TOGETHER] =
            std::array::from_fn(|_| Prompt { slot: 0, ids: &[] });
        let got = decode(&packet, 2, 64, &mut out).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].slot, 3);
        assert_eq!(got[0].ids, &a);
        assert_eq!(got[1].slot, 7);
        assert_eq!(got[1].ids, &b);

        // encode: fits first (empty batch, duplicate slots, capacity), then buffer length
        assert_eq!(encode(&[], 64, &mut buf), Err(Error::BadPrompts));
        let dup = [Prompt { slot: 3, ids: &a }, Prompt { slot: 3, ids: &b }];
        assert_eq!(encode(&dup, 64, &mut buf), Err(Error::BadPrompts));
        assert_eq!(encode(&parts, 10, &mut buf), Err(Error::BadPrompts));
        let mut short = [0u32; 8];
        assert_eq!(encode(&parts, 64, &mut short), Err(Error::BadStep));

        // decode: count, short ids, truncated prompt, trailing word, fits refusal
        assert_eq!(decode(&packet, 0, 64, &mut out), Err(Error::BadStep));
        let mut one: [Prompt<'_>; 1] = [Prompt { slot: 0, ids: &[] }];
        assert_eq!(decode(&packet, 2, 64, &mut one), Err(Error::BadStep));
        assert_eq!(decode(&packet[..3], 1, 64, &mut out), Err(Error::BadStep));
        assert_eq!(decode(&[3, 3, 7], 1, 64, &mut out), Err(Error::BadStep));
        assert_eq!(decode(&[3, 5, 1, 2], 1, 64, &mut out), Err(Error::BadStep));
        assert_eq!(
            decode(&[3, 3, 7, 2, 10, 11, 12, 20, 21], 2, 9, &mut out),
            Err(Error::BadStep)
        );
    }
}
