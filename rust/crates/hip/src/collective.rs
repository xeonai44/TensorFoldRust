//! What a tensor-parallel engine asks of its ranks: collectives on its
//! streams, and rank 0's words to the others.
//!
//! Port of `zig/src/hip/collective.zig` (host-visible traits, types and the
//! comm-forwarding witness). The RCCL/RoCE group implementation stays with
//! the recorded device walks; mock traits stand in for it.

pub use crate::agree::{tally, Field, Fault, How, Identity, Step, Verdict, Vote};

/// Upstream: `collective.zig:8  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    CollectiveFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CollectiveFailed")
    }
}

impl std::error::Error for Error {}

/// Why a link call failed.
///
/// Upstream: `collective.zig:9  pub const LinkError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkError {
    LinkFailed,
    OutOfMemory,
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LinkError::LinkFailed => "LinkFailed",
            LinkError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for LinkError {}

/// The element types the forward moves, in RCCL's numbering.
///
/// Upstream: `collective.zig:43  pub const Dtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Dtype {
    U8 = 1,
    I32 = 2,
    I64 = 4,
    F16 = 6,
    F32 = 7,
    Bf16 = 9,
}

/// A stream handle: `None` is upstream's null stream.
pub type Stream = Option<u64>;

/// One rank's communicator. A collective queues on its stream and waits for
/// every rank's matching call.
///
/// Upstream: `collective.zig:47  pub const Comm` (vtable ported to a trait).
pub trait Comm {
    fn rank(&self) -> usize;
    fn world(&self) -> usize;

    /// `recv` = the ranks' `send` summed, `n` values of `dtype`.
    fn all_reduce(
        &self,
        send: u64,
        recv: u64,
        n: usize,
        dtype: Dtype,
        stream: Stream,
    ) -> Result<(), Error>;

    /// `recv` (world * n values) = every rank's `send` (n values) in rank order.
    fn all_gather(
        &self,
        send: u64,
        recv: u64,
        n: usize,
        dtype: Dtype,
        stream: Stream,
    ) -> Result<(), Error>;

    /// `root`'s `send` into every rank's `recv`, `n` values.
    fn broadcast(
        &self,
        send: u64,
        recv: u64,
        n: usize,
        dtype: Dtype,
        root: usize,
        stream: Stream,
    ) -> Result<(), Error>;

    fn close(&self);
}

/// Rank 0's channel to the others: it sends each step, a follower takes them
/// in order.
///
/// Upstream: `collective.zig:86  pub const Link` (vtable ported to a trait).
pub trait Link {
    /// Rank 0: `words` to every follower.
    fn send(&self, words: &[u32]) -> Result<(), LinkError>;

    /// A follower: rank 0's next message into `out` (cleared first).
    fn recv(&self, out: &mut Vec<u32>) -> Result<(), LinkError>;

    /// A startup step every rank takes: this rank's outcome in, every rank's
    /// verdict out (a closed link refuses).
    fn agree(&self, mine: Step, how: How) -> Result<Verdict, LinkError>;
}

/// Whether `mine` and every other rank's went through, as one step over
/// `link` (None: this rank's alone; lost: no).
///
/// Upstream: `collective.zig:119  pub fn everyRank`.
pub fn every_rank(link: Option<&dyn Link>, mine: Result<(), &str>) -> bool {
    let step: Step = match mine {
        Ok(()) => Step::ok([1, 0]),
        Err(err) => Step::refuse(err.as_bytes()),
    };
    let Some(l) = link else {
        return step.refused == 0;
    };
    match l.agree(step, How::First) {
        Ok(v) => v.refused == 0,
        Err(_) => false,
    }
}

/// What a rank holds once it joined its group: the link, and its communicator
/// opened when the engine's GPU is current.
///
/// Upstream: `collective.zig:128  pub const Group` (vtable ported to a trait).
pub trait Group {
    fn link(&self) -> &dyn Link;
    fn open(&self) -> Result<Box<dyn Comm>, Error>;
    fn close(&self);
}

impl Link for crate::comm::link::Link {
    fn send(&self, words: &[u32]) -> Result<(), LinkError> {
        crate::comm::link::Link::send(self, words).map_err(|_| LinkError::LinkFailed)
    }

    fn recv(&self, out: &mut Vec<u32>) -> Result<(), LinkError> {
        crate::comm::link::Link::recv(self, out).map_err(|_| LinkError::LinkFailed)
    }

    fn agree(&self, mine: Step, how: How) -> Result<Verdict, LinkError> {
        crate::comm::link::Link::agree(self, mine, how).map_err(|_| LinkError::LinkFailed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    struct Fake {
        calls: RefCell<[usize; 3]>,
        closed: Cell<bool>,
    }

    impl Comm for Fake {
        fn rank(&self) -> usize {
            1
        }
        fn world(&self) -> usize {
            2
        }
        fn all_reduce(
            &self,
            _: u64,
            _: u64,
            _: usize,
            _: Dtype,
            _: Stream,
        ) -> Result<(), Error> {
            self.calls.borrow_mut()[0] += 1;
            Ok(())
        }
        fn all_gather(
            &self,
            _: u64,
            _: u64,
            _: usize,
            _: Dtype,
            _: Stream,
        ) -> Result<(), Error> {
            self.calls.borrow_mut()[1] += 1;
            Ok(())
        }
        fn broadcast(
            &self,
            _: u64,
            _: u64,
            _: usize,
            _: Dtype,
            _: usize,
            _: Stream,
        ) -> Result<(), Error> {
            self.calls.borrow_mut()[2] += 1;
            Ok(())
        }
        fn close(&self) {
            self.closed.set(true);
        }
    }

    /// Upstream: `collective.zig:149  test "a comm forwards each collective to its implementation"`.
    #[test]
    fn a_comm_forwards_each_collective_to_its_implementation() {
        let f = Fake {
            calls: RefCell::new([0, 0, 0]),
            closed: Cell::new(false),
        };
        f.all_reduce(0, 0, 1, Dtype::F32, None).unwrap();
        f.all_gather(0, 0, 1, Dtype::Bf16, None).unwrap();
        f.all_gather(0, 0, 1, Dtype::Bf16, None).unwrap();
        f.broadcast(0, 0, 1, Dtype::I32, 0, None).unwrap();
        f.close();
        assert_eq!([1, 2, 1], *f.calls.borrow());
        assert!(f.closed.get());
    }

    /// Port-added: `every_rank` with no link follows this rank's own outcome.
    #[test]
    fn port_added_every_rank_alone_passes_or_refuses_by_its_own_outcome() {
        assert!(every_rank(None, Ok(())));
        assert!(!every_rank(None, Err("OutOfMemory")));
    }
}
