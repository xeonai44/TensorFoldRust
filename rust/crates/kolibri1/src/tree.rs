//! The host side of cuda/tree_attention for serial chains: each row's stream,
//! each stream's table row, the parents.
//!
//! Port of `zig/src/families/kolibri1/tree.zig` (66 lines).

/// The longest chain a stream's window may hold (cuda/tree_attention's path
/// limit).
pub const MAX_ROWS: usize = 128;

/// A stream's window: its rows and the keys it has committed before them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub rows: usize,
    pub committed: usize,
}

/// int32 lists in one buffer: `row_stream [n]`, `streams [s][4]` (first row,
/// rows, committed, 0), `parents [n]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub flat: Vec<i32>,
    pub rows: usize,
    pub streams: usize,
}

impl Plan {
    /// Byte offsets of the three lists inside `flat`.
    ///
    /// Upstream: `tree.zig:16  pub fn streamsAt`.
    #[must_use]
    pub fn streams_at(&self) -> usize {
        self.rows * 4
    }

    /// Upstream: `tree.zig:20  pub fn parentsAt`.
    #[must_use]
    pub fn parents_at(&self) -> usize {
        (self.rows + 4 * self.streams) * 4
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeError {
    WindowWidth,
}

impl std::fmt::Display for TreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WindowWidth")
    }
}

impl std::error::Error for TreeError {}

/// The plan of `windows`, each a chain (row 0's parent -1, row r's r - 1,
/// global rows).
///
/// Upstream: `tree.zig:24  pub fn build`.
///
/// # Errors
/// [`TreeError::WindowWidth`] when a window is empty or past [`MAX_ROWS`].
pub fn build(windows: &[Window]) -> Result<Plan, TreeError> {
    let mut n: usize = 0;
    for w in windows {
        if w.rows < 1 || w.rows > MAX_ROWS {
            return Err(TreeError::WindowWidth);
        }
        n += w.rows;
    }
    let mut flat = vec![0i32; 2 * n + 4 * windows.len()];
    let mut start: usize = 0;
    for (s, w) in windows.iter().enumerate() {
        for r in 0..w.rows {
            flat[start + r] = s as i32;
            flat[n + 4 * windows.len() + start + r] = if r == 0 {
                -1
            } else {
                (start + r - 1) as i32
            };
        }
        for (k, v) in [start, w.rows, w.committed, 0].into_iter().enumerate() {
            flat[n + 4 * s + k] = v as i32;
        }
        start += w.rows;
    }
    Ok(Plan {
        flat,
        rows: n,
        streams: windows.len(),
    })
}

/// The stream row a one-row step writes before its graph replays: first row 0,
/// one row, `committed` keys.
///
/// Upstream: `tree.zig:63  pub fn stepRow`.
#[must_use]
pub fn step_row(committed: usize) -> [i32; 4] {
    [0, 1, committed as i32, 0]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tree.zig:51  test "two chains: rows' streams, the streams' table and global parents"`.
    #[test]
    fn two_chains_rows_streams_the_streams_table_and_global_parents() {
        let p = build(&[
            Window {
                rows: 2,
                committed: 600,
            },
            Window {
                rows: 1,
                committed: 40,
            },
        ])
        .unwrap();
        let want = [0, 0, 1, 0, 2, 600, 0, 2, 1, 40, 0, -1, 0, -1];
        assert_eq!(p.flat, want);
        assert_eq!(p.streams_at(), 12);
        assert_eq!(p.parents_at(), 44);
    }

    /// Upstream: `tree.zig:61  test "a window past the path limit, or an empty one, is refused"`.
    #[test]
    fn a_window_past_the_path_limit_or_an_empty_one_is_refused() {
        assert_eq!(
            build(&[Window {
                rows: MAX_ROWS + 1,
                committed: 0
            }]),
            Err(TreeError::WindowWidth)
        );
        assert_eq!(
            build(&[Window {
                rows: 0,
                committed: 0
            }]),
            Err(TreeError::WindowWidth)
        );
        assert_eq!(step_row(77), [0, 1, 77, 0]);
    }
}
