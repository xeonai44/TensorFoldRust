//! What a family's prompt-cache states depend on beyond their position.
//!
//! Port of `zig/src/core/prompt_rules.zig` (41 lines): the Rules record
//! with upstream's field defaults.

/// The warm-pass policy (upstream's inline enum).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Warm {
    #[default]
    Off,
    On,
    Waits,
}

/// A family's prompt-cache rules (upstream prompt_rules.zig:2 Rules).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Tokens past the position a state read (Flash Next's MTP head keys
    /// row at-1 with token at: 1).
    pub lookahead: u32,
    /// Prompt kernels that change arithmetic with a chunk's rows: resume
    /// and keep only at the request's chunk starts.
    pub planned: bool,
    /// A planned family's own zero-anchored chunk rows, its starts when a
    /// request names none (0: none).
    pub grid: u32,
    /// A mark other than the history's is kept only this far from every
    /// other mark and the resume point.
    pub min_gap: u32,
    /// Shorter prompts keep only the history's mark, at a chunk end
    /// (`chunk`); a planned family's marks add no call.
    pub min_prompt: u32,
    /// Rows an unplanned pass's chunk runs from its resume point or last
    /// cut (1: any row; 0: short prompts keep none).
    pub chunk: u32,
    /// Unplanned passes also cut at Request.chunks and decoded-span edges
    /// (false: only their own grid and marks).
    pub chunk_starts: bool,
    /// Marks always end chunks; false when a backend may capture them
    /// inside a chunk without splitting it.
    pub chunk_marks: bool,
    /// Background reply passes kept at their end: `On` drops a history mark
    /// near the resume point, `Waits` keeps it.
    pub warm: Warm,
    /// A warm pass keeps its end only where `usable` resumes it; its marks
    /// still keep (false: any end, as before).
    pub warm_usable: bool,
    /// A paged store: the tokens a page holds, where its marks and resumes
    /// sit (0: not paged).
    pub page: u32,
    /// Keep the prompt's last page for a later turn whose history it did not
    /// name (unpaged: last chunk, none named).
    pub tail: bool,
    /// Repeated raw prompts keep near their end; only families that allow
    /// any-row cuts opt in (0: off).
    pub repeat_min: u32,
    /// Image and keyed prompts also count as repeats, under the key lookups
    /// and saves use (false: raw prompts only).
    pub repeat_keyed: bool,
    /// Keep one before where the prompt parts from the one it resumed (a
    /// miss: the longest kept one), however near.
    pub fork: bool,
    /// Spacing of a bounded ladder of checkpoints under the history (0: off;
    /// only chunk-invariant families opt in).
    pub intermediate: u32,
    /// Checkpoints kept from the ladder at most, the largest positions
    /// first.
    pub intermediate_most: u8,
    /// Prompts shorter than this, and ladder positions before it, keep
    /// none.
    pub intermediate_min: u32,
    /// Message starts a request keeps states at, latest first; the rewind
    /// moves to its message's start (0: off).
    pub message_starts: u8,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules {
            lookahead: 0,
            planned: false,
            grid: 0,
            min_gap: 256,
            min_prompt: 4096,
            chunk: 0,
            chunk_starts: true,
            chunk_marks: true,
            warm: Warm::Off,
            warm_usable: false,
            page: 0,
            tail: false,
            repeat_min: 0,
            repeat_keyed: false,
            fork: false,
            intermediate: 0,
            intermediate_most: 0,
            intermediate_min: 32768,
            message_starts: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_upstreams() {
        let r = Rules::default();
        assert_eq!(r.min_gap, 256);
        assert_eq!(r.min_prompt, 4096);
        assert_eq!(r.intermediate_min, 32768);
        assert!(r.chunk_starts && r.chunk_marks);
        assert_eq!(r.warm, Warm::Off);
    }
}
