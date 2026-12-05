//! What each fabric primitive costs per link kind: a write's latency,
//! bandwidth, and the GPU handoff around a step.
//!
//! Port of `zig/src/fabric/cost.zig` (85 lines). The constants are the
//! model's published numbers, each carrying where it came from; the
//! estimate is the same closed form over a link, a handoff and a shape.

use crate::rdma::LinkKind;

/// Where a constant comes from: MCDMA's published docs, our own link
/// measurements or probes, or an assumption (upstream cost.zig:6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Documented,
    Measured,
    Probed,
    Assumed,
}

/// One link kind's costs (upstream cost.zig:8 Link).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub kind: LinkKind,
    /// One small message, one way: posted until the peer can use it.
    pub latency_ns: f64,
    /// Sustained payload bytes a second, one way, on one link.
    pub bandwidth: f64,
    /// A node's ceiling over all its links of this kind when they share
    /// one bottleneck; None when each link is its own (upstream's
    /// `?f64` default null).
    pub node_bandwidth: Option<f64>,
    pub source: Source,
}

impl Link {
    const fn new(
        kind: LinkKind,
        latency_ns: f64,
        bandwidth: f64,
        node_bandwidth: Option<f64>,
        source: Source,
    ) -> Link {
        Link {
            kind,
            latency_ns,
            bandwidth,
            node_bandwidth,
            source,
        }
    }
}

/// MCDMA's published CX5 tables: 4 KiB queue-depth-one write latency and
/// sustained 4 MiB host-buffer bandwidth (upstream cost.zig:20).
pub const CX5_MAC_TO_CUDA: Link = Link::new(
    LinkKind::Cx5,
    7_625.0,
    29.4e9 / 8.0,
    Some(30.8e9 / 8.0),
    Source::Documented,
);

/// The other CX5 direction's published numbers (upstream cost.zig:21).
pub const CX5_CUDA_TO_MAC: Link = Link::new(
    LinkKind::Cx5,
    3_680.0,
    51.0e9 / 8.0,
    Some(51.2e9 / 8.0),
    Source::Documented,
);

/// Thunderbolt 5 between two M3 Ultras: half the 8 B-4 KiB ping-pong
/// round trip, and streaming SENDs of 16 KiB-4 MiB (upstream cost.zig:23).
pub const TB5: Link = Link::new(LinkKind::Tb5, 3_500.0, 9.38e9, None, Source::Measured);

/// A same-node copy through unified memory (upstream cost.zig:25).
pub const LOCAL: Link = Link::new(LinkKind::Local, 1_000.0, 400e9, None, Source::Assumed);

/// The handoff between the GPU and the posting CPU around one step, both
/// ways (upstream cost.zig:28 Handoff).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handoff {
    pub gpu_to_host_ns: f64,
    pub host_to_gpu_ns: f64,
    pub source: Source,
}

impl Handoff {
    const fn new(gpu_to_host_ns: f64, host_to_gpu_ns: f64, source: Source) -> Handoff {
        Handoff {
            gpu_to_host_ns,
            host_to_gpu_ns,
            source,
        }
    }
}

/// A command buffer signals a shared event the host waits on, and the
/// host's signal wakes the next one (our M5 wake time; upstream
/// cost.zig:35 event_handoff).
pub const EVENT_HANDOFF: Handoff =
    Handoff::new(10_000.0, 100_000.0, Source::Probed);

/// A resident kernel polls flag words the NIC writes into a shared
/// buffer; unverified on Apple GPUs (upstream cost.zig:37
/// polled_handoff).
pub const POLLED_HANDOFF: Handoff = Handoff::new(2_000.0, 3_000.0, Source::Assumed);

/// The network alone, for the floor (upstream cost.zig:39 no_handoff).
pub const NO_HANDOFF: Handoff = Handoff::new(0.0, 0.0, Source::Assumed);

/// The fabric's primitives (upstream cost.zig:41).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    Send,
    Barrier,
    Broadcast,
    AllReduce,
    AllToAll,
    Gather,
    Bulk,
}

/// The shape of one call: ranks taking part, payload bytes each rank
/// sends to each peer, and whether peers have their own links (upstream
/// cost.zig:44 Shape).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub ranks: u32,
    pub bytes: u64,
    pub mesh: bool,
    /// Bandwidth the GPU reads partials at for the local sum (an
    /// all-reduce's last stage).
    pub local_bandwidth: f64,
}

impl Default for Shape {
    /// Upstream's field defaults: mesh true, the local read at 400 GB/s.
    fn default() -> Shape {
        Shape {
            ranks: 0,
            bytes: 0,
            mesh: true,
            local_bandwidth: 400e9,
        }
    }
}

/// Estimated nanoseconds for one call of `p`; one-shot over a full mesh
/// unless `shape.mesh` is false (upstream cost.zig:53 estimateNs).
pub fn estimate_ns(p: Primitive, link: Link, h: Handoff, s: Shape) -> f64 {
    let peers = (s.ranks.max(1) - 1) as f64;
    let b = s.bytes as f64;
    let per_link = if s.mesh { b } else { peers * b };
    let mut wire = per_link / link.bandwidth;
    if let Some(node) = link.node_bandwidth {
        wire = wire.max(peers * b / node);
    }
    let sync = h.gpu_to_host_ns + h.host_to_gpu_ns;
    match p {
        Primitive::Bulk => link.latency_ns + b / link.bandwidth * 1e9,
        Primitive::Barrier => sync + link.latency_ns,
        Primitive::Send => sync + link.latency_ns + b / link.bandwidth * 1e9,
        Primitive::Broadcast | Primitive::AllToAll | Primitive::Gather => {
            sync + link.latency_ns + wire * 1e9
        }
        Primitive::AllReduce => {
            sync + link.latency_ns + wire * 1e9
                + (peers + 1.0) * b / s.local_bandwidth * 1e9
        }
    }
}

/// One lane round's communication: `steps` collectives of `p`, each
/// moving `rows` rows of `row_bytes` (upstream cost.zig:70 roundNs).
pub fn round_ns(
    p: Primitive,
    steps: u32,
    rows: u32,
    row_bytes: u64,
    link: Link,
    h: Handoff,
    ranks: u32,
) -> f64 {
    let one = estimate_ns(
        p,
        link,
        h,
        Shape {
            ranks,
            bytes: rows as u64 * row_bytes,
            ..Shape::default()
        },
    );
    steps as f64 * one
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn costs_grow_with_bytes_and_handoff_and_a_shared_bottleneck_caps_fan_out() {
        // upstream cost.zig:75's test
        let small = estimate_ns(
            Primitive::AllReduce,
            TB5,
            NO_HANDOFF,
            Shape {
                ranks: 4,
                bytes: 14_336,
                ..Shape::default()
            },
        );
        let big = estimate_ns(
            Primitive::AllReduce,
            TB5,
            NO_HANDOFF,
            Shape {
                ranks: 4,
                bytes: 64 * 14_336,
                ..Shape::default()
            },
        );
        assert!(big > small && small > TB5.latency_ns);
        let evented = estimate_ns(
            Primitive::AllReduce,
            TB5,
            EVENT_HANDOFF,
            Shape {
                ranks: 4,
                bytes: 14_336,
                ..Shape::default()
            },
        );
        assert!((small + 110_000.0 - evented).abs() <= 1.0);
        let fan = estimate_ns(
            Primitive::Broadcast,
            CX5_CUDA_TO_MAC,
            NO_HANDOFF,
            Shape {
                ranks: 3,
                bytes: 1 << 20,
                ..Shape::default()
            },
        );
        let lone = estimate_ns(
            Primitive::Broadcast,
            CX5_CUDA_TO_MAC,
            NO_HANDOFF,
            Shape {
                ranks: 2,
                bytes: 1 << 20,
                ..Shape::default()
            },
        );
        assert!(fan > lone);
        let rounded = round_ns(Primitive::AllReduce, 186, 1, 14_336, TB5, NO_HANDOFF, 4);
        assert!((186.0 * small - rounded).abs() <= 186.0 * small * 1e-9);
    }
}
