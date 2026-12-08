//! Host queue records shared by the pair owner and its startup memory
//! budget.
//!
//! Port of `zig/src/families/flashnext/tp_job.zig` (15 lines): the write
//! and job records.

/// Bytes the host copies into the peer's window once the GPU has posted
/// the job's sequence (upstream tp_job.zig:4 Write).
#[derive(Clone, Copy, Debug)]
pub struct Write {
    pub src: *const u8,
    pub len: usize,
    pub dst: usize,
}

/// What a posted sequence does (upstream tp_job.zig:7 Kind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    Exchange,
    Reduce,
    Pick,
    #[default]
    Send,
}

/// A posted sequence's work: a decode exchange, or prefill writes and
/// their flag (upstream tp_job.zig:8 Job).
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub kind: Kind,
    pub writes: [Write; 8],
    pub n: usize,
    pub flag: usize,
    pub value: u64,
    /// decode: the message's send and receive slot
    pub slot: u32,
    /// decode: its size, fixed when queued (the GPU's post word may already
    /// be a later message's)
    pub bytes: usize,
}
