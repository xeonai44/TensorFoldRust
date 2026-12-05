//! A stream window's tree, conv lookup and accepted-path commit, shared by
//! native recurrent and KV state owners.
//!
//! Port of `zig/src/families/qwen27/state.zig` (117 lines).

use crate::config::Config;

/// Why a window or commit refused (upstream state.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadWindow,
    BadParents,
    BadPath,
    ContextFull,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadWindow => "bad window",
            Error::BadParents => "bad parents",
            Error::BadPath => "bad accepted path",
            Error::ContextFull => "the context is full",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The state shapes a stream owns (upstream state.zig:8  Shape).
#[derive(Clone, Debug)]
pub struct Shape {
    pub conv_elements: usize,
    pub recurrent_elements: usize,
    pub kv_elements_per_token: usize,
}

impl Shape {
    pub fn init(c: &Config) -> Result<Shape, Error> {
        Ok(Shape {
            conv_elements: (c.conv_kernel - 1)
                .checked_mul(c.gdn_qkv_dim())
                .ok_or(Error::BadWindow)?,
            recurrent_elements: c
                .gdn_value_dim()
                .checked_mul(c.dk)
                .ok_or(Error::BadWindow)?,
            kv_elements_per_token: c.kv_dim().checked_mul(2).ok_or(Error::BadWindow)?,
        })
    }
}

/// The accepted-path commit (upstream state.zig:80  Commit).
#[derive(Clone, Debug, PartialEq)]
pub struct Commit<'a> {
    pub length: u32,
    pub replay_rows: &'a [u32],
    pub conv_tail_row: Option<u32>,
}

/// A stream window's tree, conv lookup and commit (upstream state.zig:25
/// Window).
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    pub start: u32,
    pub parents: Vec<i32>,
    pub depths: Vec<u32>,
    /// taps entries a row, the conv lookups (local when past the start,
    /// absolute otherwise)
    pub conv: Vec<u32>,
    pub taps: u32,
}

impl Window {
    /// The tree from the parents, the depths and the conv lookups (upstream
    /// state.zig:31  init).
    pub fn init(start: u32, parents: &[i32], taps: u32, capacity: u32) -> Result<Window, Error> {
        if parents.is_empty() || parents.len() > 128 || !(1..=16).contains(&taps) || start > capacity {
            return Err(Error::BadWindow);
        }
        if parents[0] != -1 {
            return Err(Error::BadParents);
        }
        let mut depths = vec![0u32; parents.len()];
        let mut conv = vec![0u32; parents.len() * taps as usize];
        for (row, &parent) in parents.iter().enumerate() {
            if row > 0 && (parent < 0 || parent as usize >= row) {
                return Err(Error::BadParents);
            }
            depths[row] = if parent < 0 { 0 } else { depths[parent as usize] + 1 };
            if start as u64 + depths[row] as u64 >= capacity as u64 {
                return Err(Error::ContextFull);
            }
            let mut path = [0u32; 128];
            let mut at: i32 = row as i32;
            let mut n = 0usize;
            while at >= 0 {
                path[n] = at as u32;
                n += 1;
                at = parents[at as usize];
            }
            for j in 0..taps as usize {
                let behind = taps as usize - 1 - j;
                conv[row * taps as usize + j] = if behind < n {
                    taps as usize - 1 + path[behind] as usize
                } else {
                    (taps as usize - 1).saturating_sub(behind - n + 1)
                } as u32;
            }
        }
        Ok(Window {
            start,
            parents: parents.to_vec(),
            depths,
            conv,
            taps,
        })
    }

    /// The absolute position a row's depth gives (upstream state.zig:63
    /// position).
    pub fn position(&self, row: usize) -> u32 {
        self.start + self.depths[row]
    }

    /// The accepted path's commit: the exact recurrence replay rows and the
    /// final conv row (upstream state.zig:67  keep).
    pub fn keep<'a>(&'a self, path: &'a [u32]) -> Result<Commit<'a>, Error> {
        if path.len() > self.parents.len() {
            return Err(Error::BadPath);
        }
        let mut previous: i32 = -1;
        for &row in path {
            if row as usize >= self.parents.len() || self.parents[row as usize] != previous {
                return Err(Error::BadPath);
            }
            previous = row as i32;
        }
        Ok(Commit {
            length: self.start + path.len() as u32,
            replay_rows: path,
            conv_tail_row: path.last().copied(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tree conv windows and positions follow ancestors rather than row
    /// offsets (upstream's first test).
    #[test]
    fn the_tree_conv_and_positions_pin() {
        let w = Window::init(17, &[-1, 0, 0, 1, 2], 4, 64).unwrap();
        assert_eq!(&[0u32, 1, 1, 2, 2], &w.depths[..]);
        assert_eq!(&[0u32, 1, 2, 3], &w.conv[0..4]);
        assert_eq!(&[1u32, 2, 3, 5], &w.conv[8..12]);
        assert_eq!(&[2u32, 3, 5, 7], &w.conv[16..20]);
        assert_eq!(19, w.position(4));
    }

    /// Non-prefix keep names exact recurrence replay and final conv row
    /// (upstream's second test).
    #[test]
    fn the_keep_pins() {
        let w = Window::init(17, &[-1, 0, 0, 1, 2], 4, 64).unwrap();
        let commit = w.keep(&[0, 2, 4]).unwrap();
        assert_eq!(20, commit.length);
        assert_eq!(Some(4), commit.conv_tail_row);
        assert_eq!(&[0u32, 2, 4], commit.replay_rows);
        let empty = w.keep(&[]).unwrap();
        assert_eq!(17, empty.length);
        assert_eq!(None, empty.conv_tail_row);
        assert!(matches!(w.keep(&[0, 1, 4]), Err(Error::BadPath)));
        assert!(matches!(w.keep(&[2]), Err(Error::BadPath)));
    }

    /// Invalid parents and context overflow refuse before state mutation
    /// (upstream's third test).
    #[test]
    fn the_invalid_parents_refuse() {
        assert!(matches!(Window::init(0, &[-1, 2], 4, 64), Err(Error::BadParents)));
        assert!(matches!(Window::init(0, &[-1, -1], 4, 64), Err(Error::BadParents)));
        assert!(matches!(Window::init(63, &[-1, 0], 4, 64), Err(Error::ContextFull)));
    }
}
