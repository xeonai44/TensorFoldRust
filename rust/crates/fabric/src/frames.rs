//! How a handoff's page rows split into DATA frames, and how a frame's
//! rows are gathered from a cache tensor.
//!
//! Port of `zig/src/fabric/frames.zig` (66 lines). export.py's
//! `plan_frames`: each layer's rows in order, as many whole rows a frame
//! as the reply half's capacity holds; and a cache tensor's `gather`
//! (`index_select(block_dim, rows[start..start+count]).contiguous()`).

/// One DATA frame: rows [row_start, row_start + rows) of the export's
/// layer at `position` (upstream frames.zig:7 Frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub position: u32,
    pub row_start: u64,
    pub rows: u64,
}

/// A layer's exported rows and one row's bytes (upstream frames.zig:9
/// LayerRows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRows {
    pub rows: u64,
    pub row_bytes: u64,
}

/// The plan's failures (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramesError {
    RowTooLarge,
    FrameTooLarge,
    RowOutOfRange,
}

impl std::fmt::Display for FramesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FramesError::RowTooLarge => write!(f, "a page row is wider than the reply half"),
            FramesError::FrameTooLarge => write!(f, "the frame does not fit the reply"),
            FramesError::RowOutOfRange => write!(f, "a block row is out of the tensor's range"),
        }
    }
}

impl std::error::Error for FramesError {}

/// Each layer's rows in order, as many whole rows a frame as `capacity`
/// holds (upstream frames.zig:12 plan — a row wider than the capacity
/// refuses).
pub fn plan(layers: &[LayerRows], capacity: u64) -> Result<Vec<Frame>, FramesError> {
    let mut out = Vec::new();
    for (position, l) in layers.iter().enumerate() {
        let per_frame = capacity / l.row_bytes;
        if per_frame < 1 {
            return Err(FramesError::RowTooLarge);
        }
        let mut start: u64 = 0;
        while start < l.rows {
            out.push(Frame {
                position: position as u32,
                row_start: start,
                rows: per_frame.min(l.rows - start),
            });
            start += per_frame;
        }
    }
    Ok(out)
}

/// A cache tensor in host-visible memory (a unified-memory Metal buffer,
/// or mapped host memory) and its exported rows (upstream frames.zig:29
/// Source).
pub struct Source<'a> {
    pub bytes: &'a [u8],
    pub shape: &'a [u64],
    /// the dimension the rows index
    pub block_dim: usize,
    /// one element's bytes
    pub elem: u64,
    /// the exported block rows, in the producer's chosen order
    pub rows: &'a [u64],
}

impl<'a> Source<'a> {
    /// Bytes of one block row: the dimensions after the block one
    /// (upstream frames.zig:34 inner).
    fn inner(&self) -> u64 {
        let mut n = self.elem;
        for d in &self.shape[self.block_dim + 1..] {
            n *= d;
        }
        n
    }

    /// The dimensions before the block one (upstream frames.zig:40
    /// outer).
    fn outer(&self) -> u64 {
        let mut n: u64 = 1;
        for d in &self.shape[..self.block_dim] {
            n *= d;
        }
        n
    }

    /// Bytes `gather` writes for `count` rows (upstream frames.zig:47
    /// frameBytes).
    pub fn frame_bytes(&self, count: u64) -> u64 {
        self.outer() * count * self.inner()
    }

    /// `index_select(block_dim, rows[start..start+count]).contiguous()`,
    /// as the producer's fill copies it; returns the bytes written
    /// (upstream frames.zig:50 gather).
    pub fn gather(&self, start: u64, count: u64, out: &mut [u8]) -> Result<u64, FramesError> {
        let inner_bytes = self.inner();
        let outer_n = self.outer();
        let blocks = self.shape[self.block_dim];
        let need = outer_n * count * inner_bytes;
        if need > out.len() as u64 || start + count > self.rows.len() as u64 {
            return Err(FramesError::FrameTooLarge);
        }
        let mut at: usize = 0;
        for o in 0..outer_n as usize {
            for &r in &self.rows[start as usize..(start + count) as usize] {
                if r >= blocks {
                    return Err(FramesError::RowOutOfRange);
                }
                let from = (o as u64 * blocks + r) as usize * inner_bytes as usize;
                let n = inner_bytes as usize;
                out[at..at + n].copy_from_slice(&self.bytes[from..from + n]);
                at += n;
            }
        }
        Ok(need)
    }
}


/// A cache tensor owning its bytes, shape and exported rows: the
/// export's storage shape (upstream's caller-owned slices; the port's
/// owned form keeps the export self-contained).
pub struct OwnedSource {
    pub bytes: Vec<u8>,
    pub shape: Vec<u64>,
    pub block_dim: usize,
    pub elem: u64,
    pub rows: Vec<u64>,
}

impl OwnedSource {
    /// The borrowed source the gather walks read (upstream's
    /// `&frames.Source`).
    pub fn source(&self) -> Source<'_> {
        Source {
            bytes: &self.bytes,
            shape: &self.shape,
            block_dim: self.block_dim,
            elem: self.elem,
            rows: &self.rows,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_split_layers_to_fit_the_reply_half_as_plan_frames_does() {
        // upstream frames.zig's test
        let got = plan(
            &[
                LayerRows { rows: 5, row_bytes: 100 },
                LayerRows { rows: 2, row_bytes: 100 },
            ],
            250,
        )
        .unwrap();
        let want = [
            Frame { position: 0, row_start: 0, rows: 2 },
            Frame { position: 0, row_start: 2, rows: 2 },
            Frame { position: 0, row_start: 4, rows: 1 },
            Frame { position: 1, row_start: 0, rows: 2 },
        ];
        assert_eq!(got, want);
        assert_eq!(
            plan(&[LayerRows { rows: 1, row_bytes: 300 }], 250),
            Err(FramesError::RowTooLarge)
        );
    }

    #[test]
    fn gather_selects_block_rows_along_any_dimension_c_contiguous() {
        // upstream frames.zig's test
        let mut data = [0u8; 2 * 4 * 3];
        for (i, b) in data.iter_mut().enumerate() {
            *b = i as u8;
        }
        let s = Source {
            bytes: &data,
            shape: &[2, 4, 3],
            block_dim: 1,
            elem: 1,
            rows: &[3, 1],
        };
        let mut out = [0u8; 12];
        assert_eq!(s.gather(0, 2, &mut out).unwrap(), 12);
        assert_eq!(
            &out,
            &[9, 10, 11, 3, 4, 5, 21, 22, 23, 15, 16, 17]
        );
        assert_eq!(s.gather(1, 1, &mut out).unwrap(), 6);
        assert_eq!(&out[..6], &[3, 4, 5, 15, 16, 17]);
    }
}
