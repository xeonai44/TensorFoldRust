//! What the control plane needs from a link layer: ordered messages per
//! RDMA link, and each link's state; never TCP.
//!
//! Port of `zig/src/cluster/transport.zig` (48 lines). Upstream's
//! ctx-pointer `Transport` becomes the port's trait; MCDMA implements it
//! with one mailbox pair per link direction, the tests with fake_net's
//! queues.

/// A local port index; messages are addressed to links, and membership
/// learns who is at the other end (upstream transport.zig:6 LinkId).
pub type LinkId = u8;

/// The links one node's transport carries (upstream transport.zig:7
/// max_links).
pub const MAX_LINKS: usize = 16;

/// The transport's failures (upstream transport.zig:9 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportError {
    LinkDown,
    TooLarge,
}

/// One link's state (upstream transport.zig:11 Link).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub id: LinkId,
    pub up: bool,
    pub kind: crate::node::LinkKind,
    pub gbps: u32,
}

impl Default for Link {
    /// Upstream's field defaults (tb5, zeroed).
    fn default() -> Link {
        Link {
            id: 0,
            up: false,
            kind: crate::node::LinkKind::Tb5,
            gbps: 0,
        }
    }
}

/// One received message's provenance (upstream transport.zig:18
/// Received).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Received {
    pub link: LinkId,
    pub len: usize,
}

/// The link layer the control plane rides (upstream transport.zig:21
/// Transport — the port's trait, the ctx pointer is `self`).
pub trait Transport {
    /// Queue `bytes` for the node at the other end of `link`; messages
    /// on one link arrive in order or not at all.
    fn send(&mut self, link: LinkId, bytes: &[u8]) -> Result<(), TransportError>;

    /// The next message from any link, copied into `buf`; None when none
    /// waits.
    fn recv(&mut self, buf: &mut [u8]) -> Option<Received>;

    /// Every local link with its state.
    fn links(&self, out: &mut [Link]) -> usize;

    /// The largest message a link carries (the mailbox payload).
    fn limit(&self) -> usize;
}
