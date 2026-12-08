//! A shared round packs independent stream windows; only their stateful
//! mixers split at stream boundaries.
//!
//! Port of `zig/src/families/qwen4/batch_state.zig` (54 lines). The state
//! is the [`StreamState`] trait (upstream's `comptime S: type` and the
//! methods it calls), whose error joins the batch's own refusals.

/// One stream's state the batch drives (upstream's `S`).
pub trait StreamState {
    type Error: From<BatchError>;

    /// May a round of `rows` begin here.
    fn can_begin(&mut self, rows: usize) -> Result<(), Self::Error>;
    /// Begin the round.
    fn begin(&mut self, rows: usize) -> Result<(), Self::Error>;
    /// The layout's layer count.
    fn layers(&self) -> usize;
    /// Room for `rows` more positions, or the refusal.
    fn admit(&mut self, rows: usize) -> Result<(), Self::Error>;
    /// A write may be queued: later uses are invalid.
    fn poison(&mut self);
    /// One layer's state was captured.
    fn captured(&mut self, layer: usize) -> Result<(), Self::Error>;
    /// The tokens committed.
    fn advanced(&mut self, tokens: &[u32]) -> Result<(), Self::Error>;
}

/// The batch's own refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchError {
    Qwen4EmptyBatch,
    Qwen4BatchWindow,
    Qwen4DuplicateStream,
    Qwen4BatchRows,
    Qwen4BatchLayers,
    Qwen4BatchTokens,
}

impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BatchError::Qwen4EmptyBatch => "Qwen4EmptyBatch",
            BatchError::Qwen4BatchWindow => "Qwen4BatchWindow",
            BatchError::Qwen4DuplicateStream => "Qwen4DuplicateStream",
            BatchError::Qwen4BatchRows => "Qwen4BatchRows",
            BatchError::Qwen4BatchLayers => "Qwen4BatchLayers",
            BatchError::Qwen4BatchTokens => "Qwen4BatchTokens",
        })
    }
}

impl std::error::Error for BatchError {}

/// One stream's window in the round (upstream batch_state.zig:5
/// Segment).
pub struct Segment<'a, S> {
    pub state: &'a mut S,
    pub tokens: &'a [u32],
}

/// The round over independent stream windows (upstream
/// batch_state.zig:3 Batch).
pub struct Batch<'a, S> {
    pub items: &'a mut [Segment<'a, S>],
}

impl<'a, S: StreamState> Batch<'a, S> {
    pub fn segments(&self) -> &[Segment<'a, S>] {
        self.items
    }

    /// The round's whole rows: no empty batch, 1-16 tokens a stream, no
    /// stream twice, 128 rows at most (upstream batch_state.zig:11
    /// count).
    pub fn count(&self) -> Result<usize, BatchError> {
        if self.items.is_empty() {
            return Err(BatchError::Qwen4EmptyBatch);
        }
        let mut total: usize = 0;
        for (i, item) in self.items.iter().enumerate() {
            if item.tokens.is_empty() || item.tokens.len() > 16 {
                return Err(BatchError::Qwen4BatchWindow);
            }
            for prior in &self.items[..i] {
                // the same state object twice: its address
                if std::ptr::eq(prior.state as *const S, item.state as *const S) {
                    return Err(BatchError::Qwen4DuplicateStream);
                }
            }
            total = total
                .checked_add(item.tokens.len())
                .ok_or(BatchError::Qwen4BatchRows)?;
        }
        if total > 128 {
            return Err(BatchError::Qwen4BatchRows);
        }
        Ok(total)
    }

    /// Begin every stream's round; a failure half-way poisons the batch
    /// (upstream batch_state.zig:25 begin).
    pub fn begin(&mut self) -> Result<(), S::Error> {
        self.count()?;
        for item in self.items.iter_mut() {
            item.state.can_begin(item.tokens.len())?;
        }
        for item in self.items.iter_mut() {
            if let Err(e) = item.state.begin(item.tokens.len()) {
                self.poison();
                return Err(e);
            }
        }
        Ok(())
    }

    pub fn layers(&self) -> usize {
        if self.items.is_empty() {
            0
        } else {
            self.items[0].state.layers()
        }
    }

    /// Admit `rows` across the streams, every stream's layout equal
    /// (upstream batch_state.zig:31 admit).
    pub fn admit(&self, rows: usize) -> Result<(), S::Error> {
        if self.count()? != rows {
            return Err(BatchError::Qwen4BatchRows.into());
        }
        for item in self.items.iter() {
            if item.state.layers() != self.layers() {
                return Err(BatchError::Qwen4BatchLayers.into());
            }
        }
        // the states are addressed once each (the duplicate check ran)
        for item in self.items.iter() {
            // SAFETY: the segment's state pointer is unique in the round
            // (count refused duplicates), and this walk runs alone.
            let state = unsafe { &mut *(item.state as *const S as *mut S) };
            state.admit(item.tokens.len())?;
        }
        Ok(())
    }

    pub fn poison(&mut self) {
        for item in self.items.iter_mut() {
            item.state.poison();
        }
    }

    pub fn captured(&mut self, layer: usize) -> Result<(), S::Error> {
        for item in self.items.iter_mut() {
            item.state.captured(layer)?;
        }
        Ok(())
    }

    /// The round's tokens must be exactly the streams' windows in order
    /// (upstream batch_state.zig:44 advanced).
    pub fn advanced(&mut self, tokens: &[u32]) -> Result<(), S::Error> {
        self.admit(tokens.len())?;
        let mut off: usize = 0;
        for item in self.items.iter() {
            if item.tokens != &tokens[off..][..item.tokens.len()] {
                return Err(BatchError::Qwen4BatchTokens.into());
            }
            off += item.tokens.len();
        }
        for item in self.items.iter_mut() {
            item.state.advanced(item.tokens)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream state that records its calls.
    #[derive(Default)]
    struct Fake {
        layers: usize,
        begun: usize,
        poisoned: bool,
        advanced: usize,
        cap: usize,
    }

    impl StreamState for Fake {
        type Error = BatchError;

        fn can_begin(&mut self, _rows: usize) -> Result<(), BatchError> {
            Ok(())
        }
        fn begin(&mut self, rows: usize) -> Result<(), BatchError> {
            self.begun += rows;
            Ok(())
        }
        fn layers(&self) -> usize {
            self.layers
        }
        fn admit(&mut self, rows: usize) -> Result<(), BatchError> {
            if rows > self.cap {
                return Err(BatchError::Qwen4BatchRows);
            }
            Ok(())
        }
        fn poison(&mut self) {
            self.poisoned = true;
        }
        fn captured(&mut self, _layer: usize) -> Result<(), BatchError> {
            Ok(())
        }
        fn advanced(&mut self, tokens: &[u32]) -> Result<(), BatchError> {
            self.advanced += tokens.len();
            Ok(())
        }
    }

    #[test]
    fn the_rows_validate_and_begin_and_advance_the_streams() {
        // upstream carries no test in the file; the walk pins the contract
        let mut f = [
            Fake { cap: 16, ..Fake::default() },
            Fake { cap: 16, ..Fake::default() },
        ];
        let a = [1u32, 2];
        let b = [3u32];
        {
            let (f0, rest) = f.split_at_mut(1);
            let mut segments = vec![
                Segment { state: &mut f0[0], tokens: &a },
                Segment { state: &mut rest[0], tokens: &b },
            ];
            let mut batch = Batch { items: &mut segments };
            assert_eq!(batch.count(), Ok(3));
            batch.begin().unwrap();
            batch.admit(3).unwrap();
            batch.advanced(&[1, 2, 3]).unwrap();
            assert_eq!(batch.advanced(&[1, 9, 3]), Err(BatchError::Qwen4BatchTokens));
        }
        // a layout mismatch refuses
        f[1].layers = 1;
        {
            let (f0, rest) = f.split_at_mut(1);
            let mut segments = vec![
                Segment { state: &mut f0[0], tokens: &a },
                Segment { state: &mut rest[0], tokens: &b },
            ];
            let batch = Batch { items: &mut segments };
            assert_eq!(batch.admit(3), Err(BatchError::Qwen4BatchLayers));
        }
        assert_eq!(f[0].begun, 2); // its own segment only
        assert_eq!(f[0].advanced, 2); // its own segment only
    }

    #[test]
    fn the_batch_refuses_empty_overwindow_and_overrows_inputs() {
        let mut f = [Fake::default(), Fake::default()];
        let a = [1u32];
        {
            let mut segments: Vec<Segment<'_, Fake>> = Vec::new();
            let batch = Batch { items: &mut segments };
            assert_eq!(batch.count(), Err(BatchError::Qwen4EmptyBatch));
        }
        {
            let empty: [u32; 0] = [];
            let (f0, rest) = f.split_at_mut(1);
            let mut segments = vec![
                Segment { state: &mut f0[0], tokens: &a },
                Segment { state: &mut rest[0], tokens: &empty },
            ];
            let batch = Batch { items: &mut segments };
            assert_eq!(batch.count(), Err(BatchError::Qwen4BatchWindow));
        }
        {
            let long = [0u32; 17];
            let mut segments = vec![Segment { state: &mut f[0], tokens: &long }];
            let batch = Batch { items: &mut segments };
            assert_eq!(batch.count(), Err(BatchError::Qwen4BatchWindow));
        }
        // 129 rows: nine streams of sixteen
        let w = [0u32; 16];
        let mut many: Vec<Fake> = (0..9).map(|_| Fake::default()).collect();
        let mut segments: Vec<Segment<'_, Fake>> = many
            .iter_mut()
            .map(|state| Segment { state, tokens: &w })
            .collect();
        let batch = Batch { items: &mut segments };
        assert_eq!(batch.count(), Err(BatchError::Qwen4BatchRows));
        // the duplicate-state refusal guards an erased caller: the safe
        // &mut API cannot even build two segments over one state, which
        // is the stronger guarantee the port keeps.
    }
}
