//! Prompt-cache marks are relative rows in one completed prompt call, with
//! four physical destinations per layer.
//!
//! Port of `zig/src/families/qwen27/prompt_marks.zig` (92 lines).

/// The physical destinations a layer has.
pub const LIMIT: usize = 4;

/// The selected marks: the chunk's end and four relative rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    pub end: u32,
    pub rows: [u32; LIMIT],
    pub count: usize,
}

/// The prompt-mark refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkError {
    BadPromptMarks,
    Overflow,
}

impl std::fmt::Display for MarkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MarkError::BadPromptMarks => "BadPromptMarks",
            MarkError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for MarkError {}

/// Keep four interior marks, sorted and deduplicated; a fifth becomes the
/// chunk end and uses the ordinary completed-state save (upstream
/// prompt_marks.zig:7 select).
pub fn select(start: u32, end: u32, marks: &[u32]) -> Result<Selection, MarkError> {
    if end <= start {
        return Err(MarkError::BadPromptMarks);
    }
    let mut next = [u32::MAX; LIMIT + 1];
    let mut count: usize = 0;
    for mark in marks {
        if *mark <= start || *mark >= end {
            continue;
        }
        let mut at: usize = 0;
        while at < count && next[at] < *mark {
            at += 1;
        }
        if (at < count && next[at] == *mark) || at == next.len() {
            continue;
        }
        let last = count.min(next.len() - 1);
        let mut i = last;
        while i > at {
            next[i] = next[i - 1];
            i -= 1;
        }
        next[at] = *mark;
        count = (count + 1).min(next.len());
    }
    let mut out = Selection {
        end: if count > LIMIT { next[LIMIT] } else { end },
        count: count.min(LIMIT),
        rows: [0; LIMIT],
    };
    for (i, row) in out.rows.iter_mut().enumerate().take(out.count) {
        *row = next[i] - start;
    }
    Ok(out)
}

/// One layer's four copies' byte layout (upstream prompt_marks.zig:32
/// Layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub state: usize,
    pub conv: usize,
    pub total: usize,
}

/// The copies' bytes: four per layer of the state words and two of the conv
/// words, after the 16-byte header (upstream prompt_marks.zig:33 layout).
pub fn layout(layers: usize, state_words: usize, conv_words: usize) -> Result<Layout, MarkError> {
    if layers == 0 || state_words == 0 || conv_words == 0 {
        return Err(MarkError::BadPromptMarks);
    }
    let copies = layers
        .checked_mul(LIMIT)
        .ok_or(MarkError::Overflow)?;
    let state = state_words
        .checked_mul(4)
        .and_then(|n| n.checked_mul(copies))
        .ok_or(MarkError::Overflow)?;
    let conv = conv_words
        .checked_mul(2)
        .and_then(|n| n.checked_mul(copies))
        .ok_or(MarkError::Overflow)?;
    Ok(Layout {
        state,
        conv,
        total: 16usize
            .checked_add(state)
            .and_then(|v| v.checked_add(conv))
            .ok_or(MarkError::Overflow)?,
    })
}

/// One published position: its slot, span and rows (upstream
/// prompt_marks.zig:47 Position).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Position {
    pub slot: u32,
    pub start: u32,
    pub end: u32,
    pub rows: [u32; LIMIT],
    pub ready: bool,
}

impl Position {
    /// A position whose rows are strictly increasing positive offsets after
    /// any unused slot (upstream prompt_marks.zig:54 init).
    pub fn init(slot: u32, start: u32, end: u32, rows: [u32; LIMIT]) -> Result<Position, MarkError> {
        if end <= start {
            return Err(MarkError::BadPromptMarks);
        }
        let mut previous: u32 = 0;
        let mut unused = false;
        for row in rows {
            if row == 0 {
                unused = true;
                continue;
            }
            if unused || row <= previous || row > end - start {
                return Err(MarkError::BadPromptMarks);
            }
            previous = row;
        }
        if previous == 0 {
            return Err(MarkError::BadPromptMarks);
        }
        Ok(Position {
            slot,
            start,
            end,
            rows,
            ready: false,
        })
    }

    /// The row index at `at` for this slot and completed end, when ready
    /// (upstream prompt_marks.zig:68 index).
    pub fn index(&self, slot: u32, at: u32, stands: u32) -> Option<usize> {
        if !self.ready || slot != self.slot || stands != self.end || at <= self.start || at > self.end {
            return None;
        }
        self.rows
            .iter()
            .position(|row| *row != 0 && at - self.start == *row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_interior_destinations_and_a_fifth_endpoint_survive_unordered_duplicate_and_outside_marks() {
        // upstream prompt_marks.zig:78's test
        let s = select(10, 40, &[39, 11, 0, 13, 12, 13, 18, 19, 41, 10, 40]).unwrap();
        assert_eq!(s.end, 19);
        assert_eq!(s.rows, [1, 2, 3, 8]);
        assert_eq!(s.count, 4);
        let empty = select(10, 40, &[0, 10, 40, 41]).unwrap();
        assert_eq!(empty.count, 0);
        assert_eq!(empty.end, 40);
    }

    #[test]
    fn uncompleted_or_reused_mark_storage_cannot_publish_a_different_position_or_slot() {
        // upstream prompt_marks.zig:88's test
        let mut p = Position::init(3, 10, 40, [1, 2, 20, 0]).unwrap();
        assert_eq!(p.index(3, 11, 40), None);
        p.ready = true;
        assert_eq!(p.index(3, 11, 40), Some(0));
        assert_eq!(p.index(2, 11, 40), None);
        assert_eq!(p.index(3, 11, 41), None);
        assert_eq!(p.index(3, 13, 40), None);
        assert_eq!(Position::init(0, 10, 40, [2, 0, 3, 0]).err(), Some(MarkError::BadPromptMarks));
        assert_eq!(Position::init(0, 10, 40, [2, 2, 0, 0]).err(), Some(MarkError::BadPromptMarks));
    }

    #[test]
    fn all_four_physical_slots_are_charged_even_when_just_one_mark_is_used_and_products_cannot_wrap() {
        // upstream prompt_marks.zig:100's test
        let l = layout(3, 8, 6).unwrap();
        assert_eq!(l.total, 16 + 12 * (32 + 12));
        assert_eq!(layout(usize::MAX, 8, 6), Err(MarkError::Overflow));
    }
}
