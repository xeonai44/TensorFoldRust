//! The room the streams are planned in: the device's, and a family's planes kept in a carveout for the first window.
//!
//! Port of `zig/src/native/cuda_kv_room.zig` (45 lines) — the carved-plane
//! arithmetic over the pool and stream cache-room helpers.

use crate::cuda_ledger;

/// What `loaded` exposes for the stream room (upstream's comptime field probes).
pub trait RoomLoaded {
    /// Bytes a family keeps in a carveout for its first window (0: none).
    fn carved_bytes(&self) -> u64 {
        0
    }

    /// Streams the engine already holds in its own sequence.
    fn free_streams(&self) -> u32 {
        0
    }
}

/// `room` plus the bytes a family keeps in a carveout for its first window (0 for a family without one).
///
/// Upstream: `cuda_kv_room.zig:8  pub fn streamsRoom`.
#[must_use]
pub fn streams_room<L: RoomLoaded>(loaded: &L, room: u64) -> u64 {
    room.saturating_add(loaded.carved_bytes())
}

/// The streams' count's inputs the host cache room reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Count {
    pub streams: u32,
    pub extra_device: u64,
    pub ledger: Option<cuda_ledger::Plan>,
}

/// The host prompt cache's room beside the streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheRoom {
    pub room: u64,
    pub streams: u64,
}

/// A host cache sits beside every admitted full window, including a request ledger's declared scratch.
///
/// Upstream: `cuda_streams.zig:37  pub fn cacheRoom`.
#[must_use]
pub fn streams_cache_room(room: u64, stream_bytes: u64, free: u32, counted: Count) -> CacheRoom {
    if let Some(p) = counted.ledger {
        return CacheRoom {
            room: room.saturating_sub(p.cost.each.scratch),
            streams: p
                .one_full
                .saturating_mul(u64::from(counted.streams.saturating_sub(p.standing.streams))),
        };
    }
    CacheRoom {
        room: room.saturating_sub(counted.extra_device),
        streams: stream_bytes.saturating_mul(u64::from(counted.streams.saturating_sub(free))),
    }
}

/// The host prompt cache's room beside the streams, in the streams' room: carved planes are not device memory.
///
/// Upstream: `cuda_kv_room.zig:14  pub fn cacheRoom`.
#[must_use]
pub fn cache_room<L: RoomLoaded>(
    loaded: &L,
    room: u64,
    stream_bytes: u64,
    counted: Count,
) -> CacheRoom {
    streams_cache_room(
        streams_room(loaded, room),
        stream_bytes,
        loaded.free_streams(),
        counted,
    )
}

/// The pool's KV layout for the test's fixture.
#[cfg(test)]
fn layout(fixed_bytes: u64, token_bytes: u64, page_tokens: u32) -> crate::kv_pool::Layout {
    crate::kv_pool::Layout {
        fixed_bytes,
        token_bytes,
        page_tokens,
        snap_bytes: 0,
        run_bytes: 0,
        full_layers: 1,
        window: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_kv_pool;
    use crate::kv_pool;

    struct Loaded {
        carved_bytes: u64,
        free_streams: u32,
    }
    impl RoomLoaded for Loaded {
        fn carved_bytes(&self) -> u64 {
            self.carved_bytes
        }
        fn free_streams(&self) -> u32 {
            self.free_streams
        }
    }

    /// Upstream: `cuda_kv_room.zig` "a first window's carved planes: the pool gains their whole pages while the prompt cache is at its budget".
    #[test]
    fn a_first_windows_carved_planes_the_pool_gains_their_whole_pages_while_the_prompt_cache_is_at_its_budget() {
        assert_eq!(streams_room(&Loaded { carved_bytes: 500, free_streams: 0 }, 1000), 1500);
        assert_eq!(streams_room(&Loaded { carved_bytes: 0, free_streams: 0 }, 1000), 1000);
        // flashnext's bf16 caches with the MTP head (30,784 bytes a token), pages of 512 rows, five streams
        let l = layout(1 << 20, 30784, 512);
        let window: u64 = 262144 + 32;
        let first: u64 = 8 << 30;
        let carved: u64 = 2032 << 20;
        let mut pages = [0usize; 2];
        for (i, c) in [0u64, carved].into_iter().enumerate() {
            let s = cuda_kv_pool::served(
                Some(l),
                0,
                first,
                first,
                streams_room(&Loaded { carved_bytes: c, free_streams: 0 }, 30 << 30),
            );
            let p = kv_pool::plan(
                &s.layout.unwrap(),
                &kv_pool::Budget {
                    room: s.room,
                    engine: 0,
                    lanes: 5,
                    fixed: true,
                    cache: 16 << 30,
                    window,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p.copied, 16 << 30); // the cache whole in both
            pages[i] = p.pages;
        }
        assert_eq!(pages[1] - pages[0], 135); // floor((left + carved) / page) - floor(left / page)
        let tokens = ((pages[1] - pages[0]) as u64) * l.page_tokens as u64;
        let expected = carved / l.token_bytes;
        assert!(tokens.abs_diff(expected) < l.page_tokens as u64);
    }

    /// Upstream: `cuda_kv_room.zig` "the host prompt cache's room is the device's left after the streams, with a first window's planes carved".
    #[test]
    fn the_host_prompt_caches_room_is_the_devices_left_after_the_streams_with_a_first_windows_planes_carved() {
        let stream_bytes: u64 = 9 << 30;
        let carved: u64 = 2032 << 20;
        let counted = Count { streams: 3, extra_device: 0, ledger: None };
        let off = cache_room(
            &Loaded { carved_bytes: 0, free_streams: 0 },
            40 << 30,
            stream_bytes,
            counted,
        );
        let on = cache_room(
            &Loaded { carved_bytes: carved, free_streams: 0 },
            40 << 30,
            stream_bytes,
            counted,
        );
        assert_eq!(off.streams, on.streams); // the streams' bytes are a full window each, carved or not
        assert_eq!(off.room - off.streams + carved, on.room - on.streams);
    }

    /// Upstream: `cuda_streams.zig` "CUDA cache default uses the declared request ledger windows and scratch".
    #[test]
    fn cuda_cache_default_uses_the_declared_request_ledger_windows_and_scratch() {
        const GIB: u64 = 1 << 30;
        let mut counted = Count { streams: 8, extra_device: 0, ledger: None };
        let whole = streams_cache_room(88 * GIB, 5 * GIB, 1, counted);
        assert_eq!(whole.streams, 35 * GIB);
        counted.ledger = Some(cuda_ledger::Plan {
            total: 88 * GIB,
            kept: cuda_kv_pool::Kept::default(),
            one_full: 6 * GIB,
            standing: crate::kv_ledger::Standing { streams: 1, each: 6 * GIB },
            cost: cuda_ledger::Cost {
                context: 1,
                each: kv_pool::PerRequest {
                    layout: layout(0, 1, 1),
                    lookahead: 0,
                    scratch: 2 * GIB,
                },
            },
        });
        let actual = streams_cache_room(88 * GIB, 5 * GIB, 1, counted);
        assert_eq!(actual.room, 86 * GIB);
        assert_eq!(actual.streams, 42 * GIB);
    }
}
