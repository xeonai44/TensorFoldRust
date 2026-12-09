//! TF_FLASHNEXT_SCALE_INDEX: the 4/32 expert projections' scales and biases
//! as index and table buffers (scale_pairs).
//!
//! Port of `zig/src/families/flashnext/scale_index.zig`'s bind half: the key,
//! the routed projections, and the shared projections' slot binding. The
//! build's worker queue waits on the run's runtime model (ADR-036).

use crate::replay::{Buf, Run};

/// A projection's codes buffer: the key of its index and table
/// (scale_index.zig:11 Key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub id: usize,
    pub off: usize,
}

/// The key of `codes` (scale_index.zig:13 keyOf).
pub fn key_of(codes: &Buf) -> Key {
    Key {
        id: codes.b.id() as usize,
        off: codes.off,
    }
}

/// The projections only expert kernels read (routed gate, up, down): their
/// stored scales and biases are released (scale_index.zig:18 routed).
pub fn routed(j: usize) -> bool {
    j == 0 || j == 1 || j == 4
}

/// Why a binding refused (scale_index.zig:110).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleIndexError {
    NoScaleIndex,
}

impl std::fmt::Display for ScaleIndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScaleIndexError::NoScaleIndex => "NoScaleIndex",
        })
    }
}

impl std::error::Error for ScaleIndexError {}

/// `e` as the indexed kernels take it: the shared projections' index and table
/// in their scales' and biases' slots (scale_index.zig:107 bind).
///
/// # Errors
/// [`ScaleIndexError::NoScaleIndex`] when a needed projection was never
/// indexed.
pub fn bind(r: &Run, e: &mut [Buf; 18], gate_up: bool, down: bool) -> Result<(), ScaleIndexError> {
    for j in 0..6 {
        if routed(j) || !(if j < 4 { gate_up } else { down }) {
            continue;
        }
        let pair = r
            .sbix
            .get(&key_of(&e[j * 3]))
            .ok_or(ScaleIndexError::NoScaleIndex)?;
        e[j * 3 + 1] = pair[0].clone();
        e[j * 3 + 2] = pair[1].clone();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's walk (upstream has no host walk for bind): the shared
    /// projections take the map's index and table, the routed ones stay, and
    /// a missing entry refuses.
    #[test]
    fn bind_puts_the_shared_projections_index_and_table_in_their_slots() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let mut e: [Buf; 18] = std::array::from_fn(|_| Buf {
            b: r.gpu.buffer_with_len(4),
            off: 0,
        });
        let routed_before: Vec<usize> = [0usize, 1, 4]
            .iter()
            .map(|j| e[j * 3 + 1].b.id() as usize)
            .collect();
        let mut want = Vec::new();
        for j in [2usize, 3, 5] {
            let ix = Buf {
                b: r.gpu.buffer_with_len(8),
                off: 0,
            };
            let table = Buf {
                b: r.gpu.buffer_with_len(16),
                off: 4,
            };
            want.push((j, ix.b.id() as usize, table.b.id() as usize));
            r.sbix.insert(key_of(&e[j * 3]), [ix, table]);
        }
        bind(&r, &mut e, true, true).unwrap();
        for (j, ix, table) in want {
            assert_eq!(e[j * 3 + 1].b.id() as usize, ix, "j {j}");
            assert_eq!(e[j * 3 + 2].b.id() as usize, table, "j {j}");
            assert_eq!(e[j * 3 + 2].off, 4, "j {j}");
        }
        for (n, j) in [0usize, 1, 4].into_iter().enumerate() {
            assert_eq!(e[j * 3 + 1].b.id() as usize, routed_before[n]);
        }
        // the gate/up switch leaves the down alone, and a missing entry refuses
        bind(&r, &mut e, false, true).unwrap();
        let mut other: [Buf; 18] = std::array::from_fn(|_| Buf {
            b: r.gpu.buffer_with_len(4),
            off: 0,
        });
        assert_eq!(
            bind(&r, &mut other, true, true),
            Err(ScaleIndexError::NoScaleIndex)
        );
    }
}
